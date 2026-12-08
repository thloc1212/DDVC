"""Score generator-only PR controls against the locked Full generator."""

import json

from misc.proposal_selection import select_proposals
from misc.prawn_ablation import validate
from prawn_ablation_control import restore_control
from prawn_ablation_eval import score
from prawn_results_viewer import Store, generator
from reranking.pipeline import write_table
from table5_report import FULL_RUNS


def evaluate_pr(drive, child_work, dataset, variant):
    state = json.loads((child_work / "provenance" / f"drive_session_{dataset}.json").read_text())
    if state["status"] != "COMPLETE_BACKED_UP":
        raise ValueError("Generator backup must complete before scoring")
    work = child_work.parent
    store = Store(drive, child_work / "evaluation_inputs")
    snaps = store.snapshots(f"prawn_loo_{variant}_generator", dataset, run_id=state["run_id"])
    valid = [s for s in snaps if s["ready"]["source_commit"] == state["source_commit"]
             and s["ready"]["work"] == str(child_work)]
    if not valid:
        raise FileNotFoundError("Verified generator snapshot is missing")
    g = generator(store, valid[0])
    cfg = g["cfg"]
    validate(cfg)
    if cfg.get("prawn_ablation_variant") != variant:
        raise ValueError("Restored generator is the wrong PR variant")
    full = restore_control(drive, dataset, work / "cache" / dataset / "full", run_ids=FULL_RUNS[dataset])
    if (g["refs"] != full["g"]["refs"] or set(g["raw"]) != set(full["g"]["raw"])
            or cfg.get("data_signature") != full["g"]["cfg"].get("data_signature")):
        raise ValueError("PR control train/validation data differs from Full")

    identity = dict(full=full["identity"], variant=variant,
                    generator_run_id=state["run_id"], source_commit=state["source_commit"],
                    checkpoint_sha256=g["checkpoint"], raw_sha256=g["raw_sha"])
    output = child_work / "generator_evaluation"
    predict_dir = child_work / "pr_scoring"
    rows = []
    for budget in ("native", "common"):
        controls, baseline = {}, {}
        for vid, candidates in g["raw"].items():
            full_candidates = full["g"]["raw"][vid]
            n = min(len(candidates), int(candidates[0]["pred_event_count"]))
            n_full = min(len(full_candidates), int(full_candidates[0]["pred_event_count"]))
            if budget == "common":
                n = n_full = min(n, n_full)
            controls[vid] = select_proposals(candidates, n, method="softnms")
            baseline[vid] = select_proposals(full_candidates, n_full, method="softnms")
        for label, predictions in ((variant, controls), ("full", baseline)):
            result = score(predict_dir, f"{label}_{budget}", predictions, full["cfg"], identity, 0.)
            if label == "full" and budget == "native":
                expected = full["policies"]["baseline_softnms"]["scores"]
                if any(abs(result[k] - expected[k]) > 1e-4 for k in ("CIDEr", "METEOR", "Bleu_4", "soda_c", "F1")):
                    raise ValueError("Full reference does not reproduce Table 5")
            rows.append(dict(budget=budget, **result))
    output.mkdir(exist_ok=True)
    write_table(output / "summary.tsv", rows)
    (output / "protocol.json").write_text(json.dumps(identity, indent=2), encoding="utf8")
    return output
