"""Evaluate the locked Table 5 checkpoints and candidate caches without training."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "densevid_eval3")]

from densevid_eval3.eval_dvc import eval_dvc
from misc.proposal_selection import select_proposals
from prawn_ablation import auth, evaluation_setup
from prawn_ablation_control import fetch_binary, restore_control
from prawn_ablation_eval import FIXED, score
from prawn_results_viewer import Store, generator
from reranking.cache import atomic_json, read_shard, sha
from reranking.core import dev_reward, select, targets
from reranking.head import JointQualityHead
from reranking.pipeline import signature, write_table
from table5_report import FULL_RUNS


BASELINE_RUNS = {"yc2": "20261204T092738Z_60b6e9253ec8",
                 "anet": "20261204T091742Z_5635cdb064d6"}
TABLE5_SOURCE = "804972ff3e116021a4c5df9a7cfb8ab68a3e4fbc"
BETAS = (0., .25, .5, 1., 2., 4., 6., 8., 16., 32.)
THRESHOLDS = (.3, .5, .7, .9)


def table_rows(text):
    return list(csv.DictReader(text.lstrip("\ufeff").splitlines(), delimiter="\t"))


def record_table5(drive, dataset, output):
    def read(relative):
        return table_rows(drive.call("cat", drive.path(relative), quiet=True))

    table = read(f"analysis/maps_table5/{dataset}/summary.tsv")
    if sum(r["state"] == "AVAILABLE" for r in table) != 6:
        raise ValueError("Table 5 is incomplete")
    no_pr = {r["method"]: r for r in read(f"analysis/prawn_loo/{dataset}/no-pr/{TABLE5_SOURCE}/summary.tsv")}
    by_method = {r["method"]: r for r in table}
    row = by_method["+ caption-aware matching"]
    metrics = ("CIDEr", "METEOR", "Bleu_4", "soda_c", "Recall", "Precision", "F1")
    if any(abs(float(row[k]) - float(no_pr["baseline_softnms"][k])) > 1e-7 for k in metrics):
        raise ValueError("No-PR result differs from the Table 5 matching row")
    variants = (("PR off / TSQE off", row), ("PR off / TSQE on", no_pr["reranker_softnms"]),
                ("PR on / TSQE off", by_method["+ PR"]), ("PR on / TSQE on", by_method["+ TSQE (MAPS-DVC)"]))
    for (_, off), (_, on) in zip(variants[::2], variants[1::2]):
        if int(off["events"]) != int(on["events"]) or float(on["beta"]) != FIXED[dataset]:
            raise ValueError("Mismatched TSQE-on score or event count")
    write_table(output / "a1_pr_tsqe_native.tsv", [
        dict(method=name, events=int(r["events"]), **{k: float(r[k]) for k in ("beta", *metrics)})
        for name, r in variants])
    atomic_json(output / "a1_protocol.json", dict(dataset=dataset,
        baseline_generator_run=BASELINE_RUNS[dataset], full_generator_run=FULL_RUNS[dataset][0],
        full_quality_run=FULL_RUNS[dataset][1], no_pr_source=TABLE5_SOURCE,
        event_budget="native generator counter, unchanged within each TSQE on/off pair"))


def selected(raw, method):
    return {vid: select_proposals(rows, int(rows[0]["pred_event_count"]), method=method)
            for vid, rows in raw.items()}


def localization_rows(output, name, predictions, references):
    input_file = output / (name + ".json")
    atomic_json(input_file, dict(results=predictions, version="VERSION 1.0", external_data={}))
    metrics = eval_dvc(input_file, references, no_lang_eval=True, version="2018")
    lengths = [r["timestamp"][1] - r["timestamp"][0] for rows in predictions.values() for r in rows]
    result = []
    for threshold, precision, recall in zip(THRESHOLDS, metrics["Precision"], metrics["Recall"], strict=True):
        result.append(dict(method=name, tIoU=threshold, events=len(lengths),
            Precision=100*precision, Recall=100*recall,
            F1=200*precision*recall/(precision+recall) if precision+recall else 0.,
            duration_p25_s=float(np.quantile(lengths, .25)),
            duration_median_s=float(np.median(lengths)), duration_p75_s=float(np.quantile(lengths, .75))))
    return result


def localization(drive, dataset, control, cache, output):
    store = Store(drive, cache / "baseline")
    snapshots = store.snapshots("ddvc_baseline", dataset, run_id=BASELINE_RUNS[dataset])
    if not snapshots:
        raise FileNotFoundError(f"Missing recovery for baseline {BASELINE_RUNS[dataset]}")
    baseline = generator(store, snapshots[0])
    if baseline["cfg"]["epoch"] != (15 if dataset == "yc2" else 6):
        raise ValueError("Wrong Table 5 baseline budget")
    raw = baseline["raw"]
    refs = control["cfg"]["gt_file_for_eval"]
    if [json.loads(Path(p).read_text(encoding="utf8")) for p in refs] != baseline["refs"]:
        raise ValueError("Baseline and Full validation references differ")
    if set(raw) != set(control["g"]["raw"]):
        raise ValueError("Baseline and Full validation videos differ")
    configurations = {
        "ddvc_ra_topn": selected(raw, "topk"),
        "ddvc_ra_softnms": selected(raw, "softnms"),
        "full_topn": selected(control["g"]["raw"], "topk"),
        "full_softnms": control["policies"]["baseline_softnms"]["predictions"],
        "full_tsqe_softnms": control["policies"]["reranker_softnms"]["predictions"],
    }
    rows = []
    archived = {
        "ddvc_ra_softnms": {k: 100*baseline["final"][k] for k in ("Precision", "Recall")},
        "full_softnms": control["policies"]["baseline_softnms"]["scores"],
        "full_tsqe_softnms": control["policies"]["reranker_softnms"]["scores"],
    }
    for name, predictions in configurations.items():
        result = localization_rows(cache, name, predictions, refs)
        if name in archived and any(
                abs(np.mean([row[k] for row in result])-archived[name][k]) > 1e-4
                for k in ("Precision", "Recall")):
            raise ValueError(f"Official threshold means do not reproduce archived P/R for {name}")
        rows.extend(result)
        print("LOCALIZATION_DONE", name, flush=True)
    write_table(output / "a6_official_pr_by_tiou.tsv", rows)
    atomic_json(output / "a6_protocol.json", dict(full=control["identity"], baseline_run=BASELINE_RUNS[dataset],
        baseline_checkpoint_sha256=baseline["checkpoint"], evaluator="DDVC 2018", thresholds=THRESHOLDS))


def shards(control, dataset, cache, split):
    snap = control["qs"]
    prefix = f"runs/{dataset}/cache/{split}/"
    names = sorted(n for n in snap["ready"]["files"] if n.startswith(prefix) and n.endswith(".npz"))
    if not names:
        raise FileNotFoundError(f"Saved {split} feature cache is missing in the pinned head recovery")
    print("CACHE_SIZE_MIB", split, round(sum(snap["ready"]["files"][n]["bytes"] for n in names)/2**20, 1),
          flush=True)
    for name in names:
        drive = control["store"].drive
        path = fetch_binary(drive, snap, name, cache, split=split)
        fetch_binary(drive, snap, str(PurePosixPath(name).with_suffix(".json")), cache, split=split)
        yield from read_shard(path, control["qm"]["signature"], split)


def distribution(name, samples):
    labels = np.concatenate([y for y, _ in samples])
    scores = np.concatenate([q for _, q in samples])
    error = scores-labels
    return dict(split=name, videos=len(samples), candidates=len(labels),
                target_mean=float(labels.mean()), target_p50=float(np.median(labels)),
                target_p90=float(np.quantile(labels, .9)), target_ge_0p3=float(np.mean(labels >= .3)),
                quality_mean=float(scores.mean()), MAE=float(np.abs(error).mean()),
                RMSE=float(np.sqrt(np.square(error).mean())),
                video_macro_MAE=float(np.mean([np.abs(q-y).mean() for y, q in samples])))


def validate_folds(manifest, train_ids, val_ids):
    fit, dev = set(manifest["fit_ids"]), set(manifest["dev_ids"])
    if not fit or not dev or fit & dev or (fit | dev) != train_ids or (fit | dev) & val_ids:
        raise ValueError("Head split does not match archived disjoint TRAIN and VAL IDs")
    return fit, dev


def frozen_quality(control, dataset, cache, output, remote, sync):
    store, snap, manifest = control["store"], control["qs"], control["qm"]
    head_file = fetch_binary(store.drive, snap, f"runs/{dataset}/head-best.pt", cache)
    checkpoint = torch.load(head_file, map_location="cpu", weights_only=True)
    if checkpoint["signature"] != manifest["signature"] or checkpoint["beta"] != FIXED[dataset]:
        raise ValueError("Frozen head does not match the paper checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.cuda.matmul.allow_tf32 = False
    model = JointQualityHead().to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)

    @torch.inference_mode()
    def predict(video):
        return model(torch.as_tensor(video["features"].astype(np.float32), device=device)).sigmoid().cpu().numpy()

    g = control["g"]
    original_work = PurePosixPath(g["snapshot"]["ready"]["work"])
    train, val = [store.get(g["snapshot"], str(PurePosixPath(g["cfg"][key]).relative_to(original_work)))
                  for key in ("train_caption_file", "val_caption_file")]
    fit_ids, dev_ids = validate_folds(manifest, set(train), set(val))
    idf = store.get(snap, f"runs/{dataset}/fit_idf.json")
    if signature(idf) != manifest["idf_sha256"]:
        raise ValueError("Fit-only IDF differs from the quality manifest")

    samples = {name: [] for name in ("head_fit", "head_dev", "validation")}
    dev_scores = {beta: [] for beta in BETAS}
    seen = set()
    for video in shards(control, dataset, cache, "train"):
        vid = video["video_id"]
        if vid in seen or vid not in train:
            raise ValueError("Unexpected TRAIN cache video")
        seen.add(vid)
        fold = "head_dev" if vid in dev_ids else "head_fit"
        if video["fold"] != fold:
            raise ValueError("TRAIN cache fold differs from the signed manifest")
        q = predict(video)
        samples[fold].append((video["quality"], q))
        if vid in dev_ids:
            rows, n = video["rows"], video["N"]
            for beta in BETAS:
                dev_scores[beta].append(dev_reward(rows, select(rows, n, q.tolist(), beta), video["reward"]))
    if seen != (fit_ids | dev_ids):
        raise ValueError("TRAIN cache is incomplete")
    results = [dict(beta=beta, head_dev_reward=float(np.mean(values))) for beta, values in dev_scores.items()]
    best_reward = max(row["head_dev_reward"] for row in results)
    chosen = next(row["beta"] for row in results if best_reward-row["head_dev_reward"] <= 1e-8)
    write_table(output / "a2_head_dev.tsv", results)
    identity = dict(control["identity"], head_sha256=sha(head_file))
    atomic_json(output / "a2_selection.json", dict(identity=identity, beta=chosen,
        criterion="head-dev mean one-to-one temporal-lexical reward, ties within 1e-8 use the smaller beta",
        paper_beta=FIXED[dataset], shared_beta=4., n_fit=len(fit_ids), n_dev=len(dev_ids)))
    sync()

    qualities = {}
    raw = g["raw"]
    for video in shards(control, dataset, cache, "val"):
        vid = video["video_id"]
        if vid in qualities or vid not in val or video["rows"] != raw[vid]:
            raise ValueError("VAL cache differs from the locked candidate pool")
        q = predict(video)
        qualities[vid] = q.tolist()
        y, _ = targets(raw[vid], val[vid], idf)
        samples["validation"].append((y, q))
    if set(qualities) != set(raw) or set(val) != set(raw):
        raise ValueError("VAL cache is incomplete")
    write_table(output / "a4_quality_generalization.tsv", [distribution(k, v) for k, v in samples.items()])
    atomic_json(output / "a4_protocol.json", dict(identity=identity, target=manifest["target"],
        validation_annotation="archived primary VAL annotation used by the generator loader",
        caveat="Generator was trained on both head-fit and head-dev; validation is out of generator training."))
    sync()

    evaluation_setup()
    scored = []
    official = cache / "official"
    reports = output / "scoring"
    reports.mkdir(exist_ok=True)
    has_receipts = "scoring/" in store.drive.call(
        "lsf", remote, "--dirs-only", "--max-depth", "1", quiet=True).splitlines()
    for beta in (*BETAS, None):
        name = "q_only" if beta is None else "beta_" + format(beta, "g").replace(".", "p")
        receipt = name + ".metrics.json"
        stored = store.drive.optional_json(f"{remote}/scoring/{receipt}") if has_receipts else None
        if stored:
            atomic_json(official / receipt, stored)
        predictions = {vid: select(rows, int(rows[0]["pred_event_count"]), qualities[vid],
                                   0. if beta is None else beta, quality_only=beta is None)
                       for vid, rows in raw.items()}
        if beta in (0., FIXED[dataset]):
            policy = "baseline_softnms" if beta == 0. else "reranker_softnms"
            original = control["policies"][policy]["predictions"]
            if any([r["query_id"] for r in rows] != [r["query_id"] for r in original[vid]]
                   for vid, rows in predictions.items()):
                raise ValueError("Failed to reproduce the archived Full selection")
        scored.append(score(official, name, predictions, control["cfg"],
                            dict(identity, initial_score="quality_only" if beta is None else "base_plus_beta_q"), beta))
        atomic_json(reports / receipt, json.loads((official / receipt).read_text(encoding="utf8")))
        write_table(output / "a2_validation.tsv", scored)
        sync()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(FULL_RUNS))
    parser.add_argument("stage", choices=("a1", "a6", "reports", "quality", "all"), nargs="?", default="all")
    args = parser.parse_args()
    dataset = args.dataset
    work = ROOT.parent
    output = work / "results" / dataset
    output.mkdir(parents=True, exist_ok=True)
    cache = work / "cache" / dataset
    drive = auth()
    remote = drive.path(f"analysis/maps_table5_followup/{dataset}")

    def sync():
        drive.call("copy", str(output), remote, "--transfers", "2", quiet=True)
        drive.call("check", str(output), remote, "--one-way", quiet=True)
        print("FOLLOWUP_BACKUP_VERIFIED", remote, flush=True)

    if args.stage in ("a1", "reports", "all"):
        record_table5(drive, dataset, output)
        sync()
    if args.stage == "a1":
        print("FOLLOWUP_COMPLETE", dataset, args.stage, output, flush=True)
        return
    control = restore_control(drive, dataset, cache / "full", run_ids=FULL_RUNS[dataset])
    if args.stage in ("a6", "reports", "all"):
        localization(drive, dataset, control, cache, output)
        sync()
    if args.stage in ("quality", "all"):
        frozen_quality(control, dataset, cache, output, remote, sync)
    print("FOLLOWUP_COMPLETE", dataset, args.stage, output, flush=True)


if __name__ == "__main__":
    main()
