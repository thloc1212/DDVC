"""Re-score saved DDVC baseline validation candidates, with no model downloads."""

import argparse
import contextlib
import csv
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from prawn_results_viewer import Store
from c1_rclone import Drive

BASELINE = "8fa01529ac88ca14fc083e4c48acd2b374ca6261"
FIELDS = ("CIDEr", "METEOR", "Bleu_4", "soda_c", "Recall", "Precision", "F1", "MetaScore")


def choose_snapshot(snapshots, run_id, work):
    expected = str(work / "ddvc_ra")
    eligible = [
        snap for snap in snapshots
        if snap["ready"].get("source_commit") == BASELINE
        and snap["ready"].get("variant") == "baseline_quality"
        and (snap["ready"]["run_id"] == run_id if run_id else snap["ready"].get("work") == expected)
    ]
    if not eligible:
        raise FileNotFoundError("No matching Table 5 backup. Pass --run-id for your generator run.")
    return max(eligible, key=lambda snap: (
        snap["ready"]["run_id"], int(snap["ready"].get("created_ns", 0))))


def fetch_references(store, snap, cfg):
    origin = PurePosixPath(snap["ready"]["work"])
    paths = {}
    versions = {}
    for key in ("gt_file_for_eval", "gt_file_for_para_eval"):
        paths[key] = []
        for origin_path in cfg[key]:
            relative = PurePosixPath(origin_path).relative_to(origin).as_posix()
            store.get(snap, relative)
            paths[key].append(str(store.output / "artifacts" / snap["remote"] / relative))
            versions[relative] = snap["ready"]["files"][relative]["sha256"]
    return paths, versions


def score_epoch(raw, select, alpha, output, references, score):
    predictions = {}
    for vid, rows in raw["results"].items():
        if not rows:
            predictions[vid] = []
            continue
        budgets = {int(item["pred_event_count"]) for item in rows}
        if len(budgets) != 1:
            raise ValueError(f"Inconsistent event budget in {vid}")
        budget = budgets.pop()
        predictions[vid] = select(rows, budget, method="topk", alpha=alpha, temperature=2.0)
    temporary = output / "prediction.tmp.json"
    temporary.write_text(json.dumps({"version": "VERSION 1.0", "external_data": {},
                                     "results": predictions}, allow_nan=False), encoding="utf-8")
    try:
        with (output / "scorer.log").open("a", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                scores = score(temporary, references)
    finally:
        temporary.unlink(missing_ok=True)
    return scores, sum(map(len, predictions.values()))


def evaluate(path, references):
    import numpy as np
    from densevid_eval3.eval_dvc import eval_dvc
    from densevid_eval3.eval_soda import eval_soda
    from densevid_eval3.eval_para import eval_para

    spans = references["gt_file_for_eval"]
    scores = {k: float(np.mean(v)) for k, v in eval_dvc(
        str(path), spans, version="2018", infer_mode=True).items()}
    scores.update(eval_soda(str(path), ref_list=spans))
    scores.update(eval_para(str(path), referneces=references["gt_file_for_para_eval"]))
    scores = {key: 100 * float(scores[key]) for key in FIELDS if key not in ("F1", "MetaScore")}
    precision, recall = scores["Precision"], scores["Recall"]
    scores["F1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    scores["MetaScore"] = scores["METEOR"] + scores["soda_c"]
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Non-finite evaluation score")
    return scores


def write_summary(path, records):
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ("epoch", "saved_best", "events", *FIELDS), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)
    os.replace(path.with_suffix(".tmp"), path)


def run(args):
    drive = Drive(args.config, "kltnbackup", "KLTNRUNS")
    work = args.work.resolve()
    root = work / "results" / args.dataset / "topn_epoch_audit"
    store = Store(drive, root, budget_mb=384)
    snap = choose_snapshot(store.snapshots("ddvc_baseline", args.dataset), args.run_id, work)
    ready = snap["ready"]
    files = ready["files"]
    run = f"{args.dataset}_baseline_e{15 if args.dataset == 'yc2' else 6}_b1"
    info = store.get(snap, f"runs/{run}/info.json")
    expected = store.get(snap, f"prepared/{run}/c1_manifest.json")["expected_config"]
    if (expected.get("dataset") != args.dataset or expected.get("able_ret") is not True
            or expected.get("learned_proposal_mask") is not False
            or expected.get("eval_selection_method") != "softnms"):
        raise ValueError("Saved run does not match the Table 5 RA baseline")
    alpha = float(expected["ec_alpha"])
    saved = int(info["best"]["epoch"])
    last = int(info["last"]["epoch"])
    raw_paths = {}
    for name in files:
        match = re.fullmatch(rf"runs/{run}/prediction/num\d+_epoch(\d+)\.raw\.json", name)
        if match and int(match[1]) <= last:
            epoch = int(match[1])
            if epoch in raw_paths:
                raise ValueError(f"Duplicate raw predictions for epoch {epoch + 1}")
            raw_paths[epoch] = name
    if saved not in raw_paths:
        raise FileNotFoundError("Raw predictions for the originally selected checkpoint are missing")
    references, hashes = fetch_references(store, snap, expected)
    output = root / ready["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    evaluator = args.evaluator.resolve()
    sys.path[:0] = [str(evaluator), str(evaluator / "densevid_eval3"), str(evaluator / "densevid_eval3/SODA")]
    from misc.proposal_selection import select_proposals

    missing = sorted(set(range(last + 1)) - raw_paths.keys())
    print("AUDIT_RUN", ready["run_id"], "slot", ready["slot"], "saved Soft-NMS epoch", saved + 1, flush=True)
    print("AVAILABLE_EPOCHS", [n + 1 for n in sorted(raw_paths)],
          "MISSING_EPOCHS", [n + 1 for n in missing], flush=True)
    rows = []
    for epoch, relative in sorted(raw_paths.items()):
        receipt = output / f"epoch-{epoch + 1:02d}.json"
        identity = dict(raw=files[relative]["sha256"], refs=hashes, alpha=alpha,
                        temperature=2.0, evaluator=BASELINE, protocol="ddvc-2018-infer-mode-v1")
        cached = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
        if cached.get("identity") != identity:
            raw = store.get(snap, relative)
            scores, events = score_epoch(raw, select_proposals, alpha, output, references, evaluate)
            cached = dict(identity=identity, scores=scores, events=events)
            temporary = receipt.with_suffix(".tmp")
            temporary.write_text(json.dumps(cached, indent=2, allow_nan=False), encoding="utf-8")
            os.replace(temporary, receipt)
        row = dict(epoch=epoch + 1, saved_best=epoch == saved, events=cached["events"], **cached["scores"])
        rows.append(row)
        write_summary(output / "summary.tsv", rows)
        print("TOP_N_EPOCH", row, flush=True)
    old = next(row for row in rows if row["saved_best"])
    top = max(rows, key=lambda row: (row["MetaScore"], row["epoch"]))
    cider = max(rows, key=lambda row: (row["CIDEr"], row["epoch"]))
    outcome = dict(run_id=ready["run_id"], saved_softnms_best=old, topn_best_metascore=top,
                   topn_best_cider=cider, last_epoch=last + 1, planned_epochs=expected["epoch"],
                   complete=(last + 1 == expected["epoch"] and not missing),
                   missing_epochs=[e + 1 for e in missing])
    (output / "comparison.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    print(f"TOP_N_CHECKPOINT_EFFECT saved_epoch={old['epoch']} topn_epoch={top['epoch']} "
          f"CIDEr_delta={top['CIDEr'] - old['CIDEr']:+.4f} "
          f"MetaScore_delta={top['MetaScore'] - old['MetaScore']:+.4f}", flush=True)
    print("AUDIT_RESULT", output / "summary.tsv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("yc2", "anet"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--evaluator", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("/marimo/secrets/rclone.conf"))
    parser.add_argument("--run-id", help="Exact DDVC baseline generator run ID on Drive")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
