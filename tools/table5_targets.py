"""Train alternative TSQE targets with the pinned Full candidate cache."""

import argparse
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from prawn_ablation import auth, evaluation_setup
from prawn_ablation_control import fetch_binary, restore_control
from prawn_ablation_eval import FIXED, score, select_fixed
from reranking.cache import atomic_json, sha
from reranking.core import dev_reward, select, target_components
from reranking.head import JointQualityHead
from reranking.pipeline import Workflow, signature, write_table
from table5_followup import BETAS, FULL_RUNS, shards, validate_folds


class CachedTargetWorkflow(Workflow):
    def __init__(self, folder, dataset, run_signature, videos, input_ablation=None):
        self.folder, self.dataset, self.sig = folder, dataset, run_signature
        self.videos = videos
        self.input_ablation = input_ablation

    def make_head(self):
        return JointQualityHead(input_ablation=self.input_ablation)

    def load(self, split):
        if split != "train":
            raise ValueError("Only the TRAIN cache can provide target labels")
        return self.videos


def relabel(video, annotation, idf):
    if annotation["sentences"] != video["gt_captions"]:
        raise ValueError("TRAIN ground-truth caption order changed")
    temporal, lexical = target_components(video["rows"], annotation, idf)
    if not np.allclose(temporal * lexical, video["reward"], rtol=1e-6, atol=1e-7):
        raise ValueError("Original product target failed to reproduce the verified TRAIN cache")
    return dict(temporal_only=temporal.max(axis=1).astype(np.float32),
                lexical_only=lexical.max(axis=1).astype(np.float32),
                equal_sum=((temporal + lexical)*.5).max(axis=1).astype(np.float32))


@torch.inference_mode()
def predict(model, video, device):
    features = torch.as_tensor(video["features"].astype(np.float32), device=device)
    return model(features).sigmoid().cpu().tolist()


def choose_beta(model, dev, device):
    values = {beta: [] for beta in BETAS}
    for video in dev:
        q = predict(model, video, device)
        rows = video["rows"]
        for beta in BETAS:
            chosen = select(rows, video["N"], q, beta)
            values[beta].append(dev_reward(rows, chosen, video["reward"]))
    grid = [dict(beta=beta, product_head_dev_reward=float(np.mean(scores)))
            for beta, scores in values.items()]
    best = max(r["product_head_dev_reward"] for r in grid)
    return next(r["beta"] for r in grid if best-r["product_head_dev_reward"] <= 1e-8), grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(FULL_RUNS))
    parser.add_argument("--inputs", action="store_true", help="Ablate inputs with the original product target")
    args = parser.parse_args()
    dataset = args.dataset
    work = ROOT.parent
    cache = work / "cache" / dataset
    study = "inputs" if args.inputs else "targets"
    output = work / ("input_results" if args.inputs else "target_results") / dataset
    output.mkdir(parents=True, exist_ok=True)
    drive = auth()
    control = restore_control(drive, dataset, cache / "full", run_ids=FULL_RUNS[dataset])
    store, snap, manifest = control["store"], control["qs"], control["qm"]
    g = control["g"]
    original_work = PurePosixPath(g["snapshot"]["ready"]["work"])
    train, val = [store.get(g["snapshot"], str(PurePosixPath(g["cfg"][key]).relative_to(original_work)))
                  for key in ("train_caption_file", "val_caption_file")]
    fit_ids, dev_ids = validate_folds(manifest, set(train), set(val))
    idf = store.get(snap, f"runs/{dataset}/fit_idf.json")
    if signature(idf) != manifest["idf_sha256"]:
        raise ValueError("Fit-only IDF does not match the archived head")

    cache_input = cache / "frozen_input"
    original_head = fetch_binary(drive, snap, f"runs/{dataset}/head-best.pt", cache_input)
    videos, labels = {}, {}
    for video in shards(control, dataset, cache_input, "train"):
        vid = video["video_id"]
        fold = "head_dev" if vid in dev_ids else "head_fit"
        if vid in videos or vid not in train or video["fold"] != fold:
            raise ValueError("TRAIN cache does not match the signed fit/dev partition")
        if not args.inputs:
            labels[vid] = relabel(video, train[vid], idf)
        videos[vid] = video
    if set(videos) != (fit_ids | dev_ids):
        raise ValueError("TRAIN cache is incomplete")
    # Match the original extraction order used before applying the epoch seed.
    ordered = [videos[vid] for vid in sorted(videos)]
    dev = [videos[vid] for vid in sorted(dev_ids)]
    variants = (("full_input_archived", "no_context", "no_auxiliary") if args.inputs else
                ("product_archived", "temporal_only", "lexical_only", "equal_sum"))
    reference_variant = variants[0]
    result = []
    remote_parent = drive.path(f"analysis/maps_table5_{study}")
    remote = remote_parent + "/" + dataset

    def sync():
        drive.call("copy", str(output), remote, quiet=True)
        drive.call("check", str(output), remote, "--one-way", quiet=True)

    def checkpoint_head(epoch):
        if epoch % 5 == 0:
            sync()

    config = dict(control["identity"], cache_signature=manifest["signature"], same_reference=True,
                  fixed_beta=FIXED[dataset], head_dev_beta_grid=BETAS,
                  beta_selection_metric="mean one-to-one product reward on TRAIN head-dev for all heads",
                  targets=dict(product_archived="max(tIoU * IDF-F1)", temporal_only="max(tIoU)",
                               lexical_only="max(IDF-F1)", equal_sum="max(0.5*tIoU + 0.5*IDF-F1)"))
    if args.inputs:
        config["targets"] = "archived product target for all heads"
        config["input_ablations"] = {"no_context": "drop local-context difference and cosine scalar",
                                     "no_auxiliary": "drop all eight auxiliary scalars"}
    drive.call("mkdir", remote_parent, quiet=True)
    existing = drive.call("lsf", remote_parent, "--dirs-only", "--max-depth", "1", quiet=True).splitlines()
    if f"{dataset}/" in existing and not any(output.iterdir()):
        drive.call("copy", remote, str(output), quiet=True)
    protocol = output / "protocol.json"
    if protocol.is_file() and signature(json.loads(protocol.read_text(encoding="utf8"))) != signature(config):
        raise ValueError("Existing target ablations use a different protocol")
    atomic_json(protocol, config)
    evaluation_setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.cuda.matmul.allow_tf32 = False
    for variant in variants:
        folder = output / variant
        folder.mkdir(exist_ok=True)
        ablation = variant if args.inputs and variant != reference_variant else None
        if variant == reference_variant:
            best = original_head
            head_sig = manifest["signature"]
        else:
            head_sig = signature(dict(config, target=variant, recipe="frozen-head-v1"))
            relabelled = ordered if args.inputs else [dict(v, quality=labels[v["video_id"]][variant]) for v in ordered]
            CachedTargetWorkflow(folder, dataset, head_sig, relabelled, input_ablation=ablation).fit(
                on_epoch=checkpoint_head if args.inputs else None)
            best = folder / "head-best.pt"
            del relabelled
        checkpoint = torch.load(best, map_location="cpu", weights_only=True)
        if checkpoint["signature"] != head_sig or checkpoint["beta"] != FIXED[dataset]:
            raise ValueError("Head checkpoint or fixed beta changed")
        model = JointQualityHead(input_ablation=ablation).to(device).eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        beta, grid = choose_beta(model, dev, device)
        atomic_json(folder / "beta_selection.json", dict(beta=beta, grid=grid))
        sync()
        raw = g["raw"]
        q = {}
        for video in shards(control, dataset, cache_input, "val"):
            vid = video["video_id"]
            if vid in q or vid not in val or video["rows"] != raw[vid]:
                raise ValueError("VAL candidate pool differs from the archived Full run")
            q[vid] = {str(r["query_id"]): p for r, p in zip(video["rows"], predict(model, video, device), strict=True)}
        if set(q) != set(raw):
            raise ValueError("VAL feature cache is incomplete")
        for policy, chosen in (("fixed", FIXED[dataset]), ("head_dev", beta)):
            name = f"{variant}_{policy}"
            predictions = select_fixed(raw, q, chosen)
            stat = score(cache / "target_scoring", name, predictions, control["cfg"],
                         dict(control["identity"], target=variant, beta_policy=policy, head_sha256=sha(best)), chosen)
            if variant == reference_variant and policy == "fixed":
                expected = control["policies"]["reranker_softnms"]["scores"]
                if any(abs(stat[k]-expected[k]) > 1e-4 for k in ("CIDEr", "METEOR", "Bleu_4", "soda_c", "F1")):
                    raise ValueError("Archived product control did not reproduce the Full result")
            result.append(dict(**{("input" if args.inputs else "target"): variant}, beta_policy=policy, **stat))
            write_table(output / "summary.tsv", result)
            sync()
    print(("INPUT" if args.inputs else "TARGET") + "_ABLATION_COMPLETE", dataset, remote, flush=True)


if __name__ == "__main__":
    main()
