"""Common-budget PR/TSQE evaluation and paired bootstrap from archived predictions."""

import argparse
from collections import defaultdict
import contextlib
import json
from pathlib import Path
import sys

import numpy as np

# Molab's safe-path mode can omit the script directory from sys.path.
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from table5_followup import FULL_RUNS, TABLE5_SOURCE, table_rows
from prawn_ablation import auth, evaluation_setup
from prawn_ablation_control import restore_control
from prawn_ablation_eval import FIXED, official_scores, with_f1
from prawn_results_viewer import Store, generator, quality_matches
from reranking.cache import atomic_json, sha
from reranking.core import select
from reranking.pipeline import signature, write_table


def restore_no_pr(drive, dataset, work):
    """Accept only the linked generator/head that supplied the Table 5 no-PR row."""
    store = Store(drive, work)
    expected_work = f"/marimo/MAPS_Table5_{dataset}/train_no_pr"
    metrics = ("CIDEr", "METEOR", "Bleu_4", "soda_c", "Precision", "Recall")
    report = table_rows(drive.call(
        "cat", drive.path(f"analysis/maps_table5/{dataset}/summary.tsv"), quiet=True))
    expected = next(r for r in report if r["method"] == "+ caption-aware matching")
    heads = [s for s in store.snapshots("prawn_loo_no_pr_quality", dataset)
             if s["ready"].get("source_commit") == TABLE5_SOURCE
             and s["ready"].get("base_work") == expected_work]
    for snap in store.snapshots("prawn_loo_no_pr_generator", dataset):
        if snap["ready"].get("source_commit") != TABLE5_SOURCE or snap["ready"].get("work") != expected_work:
            continue
        try:
            g = generator(store, snap)
        except (ValueError, KeyError):
            continue
        cfg = g["cfg"]
        if (cfg.get("prawn_ablation_variant") != "no_pr" or cfg.get("learned_proposal_mask") is not False
                or not cfg.get("caption_match_enabled") or cfg.get("caption_match_weight") != .5):
            raise ValueError("Unexpected no-PR model configuration")
        for head in heads:
            folder = f"runs/{dataset}"
            paths = [f"{folder}/evaluation/{mode}{suffix}"
                     for mode in ("baseline_softnms", "reranker_softnms") for suffix in (".json", ".metrics.json")]
            if any(p not in head["ready"]["files"] for p in (*paths, f"{folder}/manifest.json")):
                continue
            if not quality_matches(g, store.get(head, f"{folder}/manifest.json")):
                continue
            off, off_metrics, on, _ = [store.get(head, p) for p in paths]
            actual = with_f1(off_metrics["scores"])
            if any(abs(actual[k] - float(expected[k])) > 1e-7 for k in metrics):
                continue
            if int(expected["events"]) != sum(map(len, off["results"].values())):
                continue
            if float(on["selection"]["beta"]) != FIXED[dataset]:
                raise ValueError("No-PR TSQE did not use the fixed paper beta")
            identity = dict(generator_run_id=snap["ready"]["run_id"], quality_run_id=head["ready"]["run_id"],
                            generator_checkpoint_sha256=g["checkpoint"], generator_raw_sha256=g["raw_sha"],
                            selection_sha256=[head["ready"]["files"][p]["sha256"] for p in paths[::2]])
            return g, off["results"], on["results"], identity
    raise FileNotFoundError("No matched no-PR generator/head from this Table 5 run")


def prefix(raw, archived, budget, beta):
    """Replay the greedy prefix using only winners and their saved initial scores."""
    by_id = {r["query_id"]: r for r in archived}
    rows = [r for r in raw if r["query_id"] in by_id]
    if len(rows) != len(archived) or not 0 < budget <= len(rows):
        raise ValueError("Invalid candidate IDs or common event budget")
    for row in rows:
        saved = by_id[row["query_id"]]
        if (row["timestamp"], row["sentence"]) != (saved["timestamp"], saved["sentence"]):
            raise ValueError("Archived timestamps/captions differ from raw")
    qualities = [float(by_id[r["query_id"]]["reranker_quality"]) if beta else 0. for r in rows]
    return select(rows, budget, qualities, beta)


def official_video_scores(work, name, rows, cfg):
    prediction = work / f"{name}.json"
    atomic_json(prediction, dict(results=rows, version="VERSION 1.0", external_data={}))
    key = signature(dict(prediction=sha(prediction), version="ddvc2018-soda-video-observer-v1",
        refs=[sha(p) for p in cfg["gt_file_for_eval"] + cfg["gt_file_for_para_eval"]]))
    receipt = work / f"{name}.scores.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text(encoding="utf8"))
        if saved["signature"] == key:
            return saved["scores"], saved["videos"]
    observed = defaultdict(list)

    def collect(metric, video_scores):
        observed[metric].append({k: float(v) for k, v in video_scores.items()})

    print("MATCHED_OFFICIAL_SCORING", name, flush=True)
    with (work / "scorer.log").open("a", encoding="utf8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        scores = official_scores(prediction, cfg["gt_file_for_eval"], cfg["gt_file_for_para_eval"],
                                 video_observer=collect)
    for metric, count in (("CIDEr", 4), ("Precision", 4), ("Recall", 4), ("soda_c", len(cfg["gt_file_for_eval"]))):
        groups = observed[metric]
        mean = 100 * np.mean([np.mean(list(g.values())) for g in groups])
        if len(groups) != count or abs(mean - scores[metric]) > 1e-8:
            raise ValueError(f"Cannot reproduce official aggregation for {name}/{metric}")
    atomic_json(receipt, dict(signature=key, scores=scores, videos=dict(observed)))
    return scores, observed


def paired_bootstrap(left, right, point, seed, n_resamples):
    ids = sorted(left["CIDEr"][0])
    columns = {vid: i for i, vid in enumerate(ids)}

    def vector(groups):
        result = np.zeros((len(groups), len(ids)))
        mask = np.zeros_like(result)
        for j, values in enumerate(groups):
            for vid, value in values.items():
                i = columns[vid]
                result[j, i] = value
                mask[j, i] = 1.
        return result, mask

    def pack(data):
        return {m: vector(data[m]) for m in ("CIDEr", "soda_c", "Precision", "Recall")}

    def aggregate(weights, packed):
        scores = {m: np.mean((weights @ values.T) / (weights @ mask.T), axis=1) * 100
                  for m, (values, mask) in packed.items()}
        p, r = scores["Precision"], scores["Recall"]
        scores["F1"] = np.divide(2*p*r, p+r, out=np.zeros_like(p), where=p+r>0)
        return scores

    lmat, rmat = pack(left), pack(right)
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for start in range(0, n_resamples, 64):
        weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)),
                                  size=min(64, n_resamples-start))
        a, b = aggregate(weights, lmat), aggregate(weights, rmat)
        for metric in ("CIDEr", "soda_c", "F1"):
            samples[metric].extend(a[metric]-b[metric])
    return [dict(metric=m, delta=point[m], ci95_low=float(np.quantile(v, .025)),
                 ci95_high=float(np.quantile(v, .975)), videos=len(ids), resamples=n_resamples, seed=seed)
            for m, v in samples.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(FULL_RUNS))
    args = parser.parse_args()
    dataset = args.dataset
    work = ROOT.parent
    cache, output = work / "matched_cache" / dataset, work / "matched_results" / dataset
    output.mkdir(parents=True, exist_ok=True)
    drive = auth()
    full = restore_control(drive, dataset, work / "cache" / dataset / "full", run_ids=FULL_RUNS[dataset])
    no_pr, no_pr_off, no_pr_on, no_pr_identity = restore_no_pr(drive, dataset, cache / "no_pr")
    full_off = full["policies"]["baseline_softnms"]["predictions"]
    full_on = full["policies"]["reranker_softnms"]["predictions"]
    if full["g"]["refs"] != no_pr["refs"] or any(set(p) != set(full_off) for p in (
            no_pr_off, no_pr_on, full_on, full["g"]["raw"], no_pr["raw"])):
        raise ValueError("Full and no-PR validation IDs/references differ")
    if any(len(full_off[v]) != len(full_on[v]) or len(no_pr_off[v]) != len(no_pr_on[v]) for v in full_off):
        raise ValueError("TSQE changed the archived per-video event budget")
    budget = {v: min(len(full_off[v]), len(no_pr_off[v])) for v in full_off}
    policies = (
        ("no_pr_no_tsqe", no_pr["raw"], no_pr_off, 0.),
        ("no_pr_tsqe", no_pr["raw"], no_pr_on, FIXED[dataset]),
        ("pr_no_tsqe", full["g"]["raw"], full_off, 0.),
        ("pr_tsqe", full["g"]["raw"], full_on, FIXED[dataset]),
        ("native_pr_no_tsqe", full["g"]["raw"], full_off, 0.),
        ("native_pr_tsqe", full["g"]["raw"], full_on, FIXED[dataset]),
    )
    remote = drive.path(f"analysis/maps_table5_matched/{dataset}")

    def sync():
        drive.call("copy", str(output), remote, quiet=True)
        drive.call("check", str(output), remote, "--one-way", quiet=True)

    atomic_json(output / "protocol.json", dict(full=full["identity"], no_pr=no_pr_identity,
        beta=FIXED[dataset], common_budget="min of the two native selected counts per video",
        native_budget="full generator counter", bootstrap="paired resampling of videos, 95% percentile CI",
        metrics="official macro CIDEr, macro SODA-c per reference, F1 from resampled mean P/R"))
    atomic_json(output / "common_budget.json", budget)
    evaluation_setup()
    stats, per_video = {}, {}
    rows = []
    for name, raw, archived, beta in policies:
        predictions = archived if name.startswith("native_") else {
            v: prefix(raw[v], r, budget[v], beta) for v, r in archived.items()}
        scores, video_scores = official_video_scores(cache, name, predictions, full["cfg"])
        if name.startswith("native_"):
            mode = "baseline_softnms" if beta == 0. else "reranker_softnms"
            expected = full["policies"][mode]["scores"]
            if any(abs(scores[k]-expected[k]) > 1e-4 for k in ("CIDEr", "soda_c", "F1")):
                raise ValueError(f"Native Full scoring does not reproduce Table 5 for {name}")
        stats[name], per_video[name] = scores, video_scores
        rows.append(dict(method=name, beta=beta, events=sum(map(len, predictions.values())), **scores))
        write_table(output / "summary.tsv", rows)
        sync()
    intervals = []
    for left, right in (("pr_tsqe", "no_pr_tsqe"), ("pr_no_tsqe", "no_pr_no_tsqe"),
                        ("pr_tsqe", "pr_no_tsqe"), ("native_pr_tsqe", "native_pr_no_tsqe")):
        point = {m: stats[left][m]-stats[right][m] for m in ("CIDEr", "soda_c", "F1")}
        intervals.extend(dict(comparison=f"{left} minus {right}", **r) for r in
                         paired_bootstrap(per_video[left], per_video[right], point, 777, 2000))
    write_table(output / "paired_bootstrap.tsv", intervals)
    sync()
    print("MATCHED_BOOTSTRAP_COMPLETE", dataset, remote, flush=True)


if __name__ == "__main__":
    main()
