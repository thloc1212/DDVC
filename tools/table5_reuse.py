"""Audit older ablations and re-score their verified head-dev beta when cache exists."""

import argparse
from pathlib import Path, PurePosixPath
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from prawn_ablation import auth, evaluation_setup, sync_output
from prawn_ablation_control import fetch_binary
from prawn_ablation_eval import FIXED, score, select_fixed, with_f1
from prawn_results_viewer import Store, generator, quality_matches
from reranking.cache import atomic_json, sha
from reranking.head import JointQualityHead
from reranking.pipeline import write_table
from table5_followup import FULL_RUNS, shards
from table5_targets import choose_beta, predict


RELEASES = {"no_content": "990d0422869231926045cf67e0338e1e0f146d59",
            "no_bank": "185b87c963d6bf86d2205c6c8a847f9aa4099a29"}


def restore_pair(store, dataset, variant):
    def matching(stage):
        return [s for s in store.snapshots(f"prawn_loo_{variant}_{stage}", dataset)
                if s["ready"].get("source_commit") == RELEASES[variant]]

    quality = matching("quality")
    manifest_path = f"runs/{dataset}/manifest.json"
    for snap in matching("generator"):
        try:
            g = generator(store, snap)
        except (ValueError, KeyError):
            continue
        cfg = g["cfg"]
        if (cfg.get("prawn_ablation_variant") != variant or not cfg.get("caption_match_enabled")
                or cfg.get("epoch") != (15 if dataset == "yc2" else 6)
                or cfg.get("seed") != 777):
            continue
        if variant == "no_bank" and cfg.get("able_ret") is not False:
            continue
        if variant == "no_content" and cfg.get("proposal_mask_content_conditioned") is not False:
            continue
        for head in quality:
            files = head["ready"]["files"]
            if manifest_path in files and f"runs/{dataset}/head-best.pt" in files:
                m = store.get(head, manifest_path)
                if quality_matches(g, m):
                    return g, head, m
    raise FileNotFoundError("No source-matched generator/head with verified raw predictions")


def rescore(drive, work, dataset, variant):
    cache = work / "reuse_cache" / dataset / variant
    output = work / "reuse_results" / dataset / variant
    store = Store(drive, cache / "text")
    g, head, manifest = restore_pair(store, dataset, variant)
    control = dict(store=store, qs=head, qm=manifest)
    identity = dict(generator_run_id=g["snapshot"]["ready"]["run_id"], quality_run_id=head["ready"]["run_id"],
                    source_commit=RELEASES[variant], checkpoint_sha256=g["checkpoint"],
                    raw_sha256=g["raw_sha"], config_sha256=g["config_sha"])
    atomic_json(output / "provenance.json", identity)
    for split in ("train", "val"):
        prefix = f"runs/{dataset}/cache/{split}/"
        if not any(n.startswith(prefix) and n.endswith(".npz") for n in head["ready"]["files"]):
            raise FileNotFoundError(f"No verified {split} feature cache in the matching quality backup")

    ckpt = fetch_binary(drive, head, f"runs/{dataset}/head-best.pt", cache / "features")
    weights = torch.load(ckpt, map_location="cpu", weights_only=True)
    if weights["signature"] != manifest["signature"] or weights["beta"] != FIXED[dataset]:
        raise ValueError("Archived head signature/beta differs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = JointQualityHead().to(device).eval()
    model.load_state_dict(weights["model"], strict=True)

    dev_ids = set(manifest["dev_ids"])
    if not dev_ids or dev_ids.intersection(manifest["fit_ids"]) or dev_ids.intersection(g["raw"]):
        raise ValueError("Archived dev IDs overlap fit or validation")
    dev = [v for v in shards(control, dataset, cache / "features", "train") if v["video_id"] in dev_ids]
    if len(dev) != len(dev_ids) or {v["video_id"] for v in dev} != dev_ids or any(v["fold"] != "head_dev" for v in dev):
        raise FileNotFoundError("Verified head-dev cache is incomplete")
    beta, grid = choose_beta(model, dev, device)
    atomic_json(output / "beta_selection.json", dict(beta=beta, grid=grid, head_sha256=sha(ckpt)))
    del dev
    q = {}
    raw = g["raw"]
    for v in shards(control, dataset, cache / "features", "val"):
        vid = v["video_id"]
        if vid in q or v["rows"] != raw[vid]:
            raise ValueError("Archived validation candidates differ from the verified cache")
        q[vid] = {str(r["query_id"]): x for r, x in zip(v["rows"], predict(model, v, device), strict=True)}
    if set(q) != set(raw):
        raise FileNotFoundError("Verified validation cache is incomplete")
    cfg = dict(g["cfg"])
    for key in ("gt_file_for_eval", "gt_file_for_para_eval"):
        refs = []
        for path in cfg[key]:
            snap = g["snapshot"]
            relative = str(PurePosixPath(path).relative_to(snap["ready"]["work"]))
            store.get(snap, relative)
            refs.append(str(store.output / "artifacts" / snap["remote"] / relative))
        cfg[key] = refs
    metrics = store.get(head, f"runs/{dataset}/evaluation/reranker_softnms.metrics.json")["scores"]
    fixed = with_f1(metrics)
    archived = store.get(head, f"runs/{dataset}/evaluation/reranker_softnms.json")
    replay = select_fixed(raw, q, FIXED[dataset])
    if any([r["query_id"] for r in replay[vid]] != [r["query_id"] for r in archived["results"][vid]]
           for vid in raw):
        raise ValueError("Frozen head cannot reproduce the archived fixed-beta candidate selection")
    result = score(cache / "scoring", "head_dev", select_fixed(raw, q, beta), cfg, identity, beta)
    event_count = sum(map(len, replay.values()))
    write_table(output / "summary.tsv", [dict(method="fixed_archived", beta=FIXED[dataset],
                                               events=event_count, **fixed), result])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(FULL_RUNS))
    args = parser.parse_args()
    dataset = args.dataset
    work = ROOT.parent
    drive = auth()
    evaluation_setup()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    for variant in ("no_content", "no_bank") if dataset == "yc2" else ("no_content",):
        output = work / "reuse_results" / dataset / variant
        try:
            rescore(drive, work, dataset, variant)
        except FileNotFoundError as error:
            status = dict(status="MISSING_VERIFIED_ARTIFACT", reason=str(error))
        else:
            status = dict(status="COMPLETE")
        atomic_json(output / "status.json", status)
        sync_output(drive, output, f"analysis/maps_table5_reuse/{dataset}/{variant}")
        print("REUSE_STATUS", dataset, variant, status, flush=True)


if __name__ == "__main__":
    main()
