"""Stage the exact completed DDVC + RA ActivityNet run for an isolated 15-epoch extension."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import c1_pipeline as pipeline
import c1_rclone as backup

DATASET = "anet"
PARENT_SOURCE = "8fa01529ac88ca14fc083e4c48acd2b374ca6261"
OLD_RUN = "anet_baseline_e6_b1"
EXPECTED_PARENT = "20261204T091742Z_5635cdb064d6"
OLD_WORK = "/marimo/MAPS_Table5_anet/ddvc_ra"
SETUP_FIX_PARENT = "c56765e85895b85cf9f0c87203c5e805030db21d"


def copy_candidate_files(drive, parent, stage):
    prefix = f"runs/ddvc_baseline/anet/{parent}/recovery"
    candidates = []
    for slot in (0, 1):
        relative = f"{prefix}/slot-{slot}"
        try:
            ready = drive.read_json(drive.path(relative + "/READY.json"))
        except (RuntimeError, ValueError, KeyError):
            continue
        required = dict(dataset=DATASET, run_id=parent, variant="baseline_quality",
                        source_commit=PARENT_SOURCE, work=OLD_WORK)
        if any(ready.get(key) != value for key, value in required.items()):
            continue
        files = {
            name: item for name, item in ready["files"].items()
            if ((name.startswith(f"prepared/{OLD_RUN}/")
                 and PurePosixPath(name).suffix in {".json", ".yaml", ".yml", ".npy"})
                or name in {f"runs/{OLD_RUN}/{file}" for file in
                            ("info.json", "model-last.pth", "model-best.pth")}
                or (name.startswith(f"runs/{OLD_RUN}/prediction/") and name.endswith(".json")))
        }
        needed = {f"runs/{OLD_RUN}/{file}" for file in ("model-last.pth", "model-best.pth", "info.json")}
        needed.add(f"prepared/{OLD_RUN}/c1_manifest.json")
        if needed <= files.keys():
            candidates.append((int(ready["created_ns"]), relative, dict(ready, files=files)))
    for _, relative, meta in sorted(candidates, reverse=True):
        payload = stage / relative.rsplit("/", 1)[-1]
        try:
            backup.fetch_verified(drive, drive.path(relative), meta, payload)
        except (OSError, RuntimeError, ValueError) as error:
            print("PARENT_SLOT_INVALID", relative, type(error).__name__, flush=True)
            continue
        return payload, relative, meta
    raise FileNotFoundError("No verified epoch-6 baseline backup matches the paper audit run")


def relocate(value, work, name):
    if isinstance(value, dict):
        return {relocate(key, work, name): relocate(item, work, name) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item, work, name) for item in value]
    if isinstance(value, str) and (value == OLD_WORK or value.startswith(OLD_WORK + "/")):
        path = PurePosixPath(value).relative_to(OLD_WORK)
        return str(work.joinpath(*(name if part == OLD_RUN else part for part in path.parts)))
    return value


def extension_config(cfg, work, name):
    if (cfg.get("dataset"), cfg.get("epoch"), cfg.get("experiment_recipe"),
        cfg.get("able_ret"), cfg.get("learned_proposal_mask"), cfg.get("eval_selection_method")) != (
            "anet", 6, "stable_global_baseline", True, False, "softnms"):
        raise ValueError("Source config is not the completed DDVC + RA baseline")
    upgraded = relocate(cfg, work, name)
    upgraded.update(id=name, exp_name=name, epoch=15, anet_epoch_extension_from=6,
                    save_dir=str(work / "runs"), start_from=name, start_from_mode="last")
    return upgraded


def stage_extension(parent):
    import torch
    from misc.training_state import validate_resume
    from opts import parse_opts

    work = backup.WORK
    name = pipeline.run_name(DATASET)
    if not backup.BASELINE or name != "anet_baseline_e15_b1":
        raise RuntimeError("Use baseline_quality.sh stage-anet15 anet")
    state_path = backup.session_path(DATASET)
    receipt_path = work / "provenance/anet15_parent.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt["parent_run_id"] != parent:
            raise ValueError("Existing work directory belongs to a different run")
        revision = backup.revision()
        if state["source_commit"] != revision:
            adopt_setup_fix(state_path, state, receipt, work / "runs" / name, revision)
        print("ALREADY_STAGED", state["run_id"], state["status"], flush=True)
        return
    dest_prepared, dest_run = work / "prepared" / name, work / "runs" / name
    if dest_prepared.exists() or dest_run.exists():
        raise FileExistsError("Partial local extension output exists; inspect it before attempting another stage")

    drive = backup.Drive(Path("/marimo/secrets/rclone.conf"), "kltnbackup", "KLTNRUNS")
    with tempfile.TemporaryDirectory(dir=work, prefix=".anet15-stage-") as temporary:
        staged, slot, meta = copy_candidate_files(drive, parent, Path(temporary))
        prepared, run = staged / "prepared" / OLD_RUN, staged / "runs" / OLD_RUN
        info_path = run / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info["last"]["epoch"] != 5:
            raise ValueError("Source info.json does not end at epoch 6")
        checkpoint = torch.load(run / "model-last.pth", map_location="cpu", weights_only=False)
        needed = {"optimizer", "scheduler", "rng", "model", "config", "info"}
        if (checkpoint.get("format_version"), checkpoint.get("phase"), checkpoint.get("next_epoch")) != (
                2, "epoch_complete", 6) or not needed <= checkpoint.keys():
            raise ValueError("Original checkpoint must include full state at the end of epoch 6")
        manifest_path = prepared / "c1_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cfg = extension_config(manifest["expected_config"], work, name)
        config_path = prepared / "config.yml"
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        # Checkpoints store the parsed training options, including CLI defaults.
        effective_config = vars(parse_opts(["--cfg_path", str(config_path)], write_options=False))
        validate_resume(effective_config, checkpoint["config"])
        if checkpoint["scheduler"]["milestones"] or checkpoint["scheduler"]["last_epoch"] != 6:
            raise ValueError("Unexpected LR scheduler state at the epoch-6 boundary")
        del checkpoint

        info_path.write_text(json.dumps(relocate(info, work, name), indent=2), encoding="utf-8")
        manifest = relocate(manifest, work, name)
        manifest.update(source_commit=backup.revision(), expected_config=cfg,
                        note="DDVC + RA extended from the verified epoch-6 checkpoint to 15 epochs.")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        for source, target in ((prepared, dest_prepared), (run, dest_run)):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), target)

    pipeline.check(dest_prepared / "config.yml", require_features=False)
    backup.write_json(receipt_path, dict(parent_run_id=parent, source_slot=slot,
        parent_checkpoint_sha256=meta["files"][f"runs/{OLD_RUN}/model-last.pth"]["sha256"],
        resumed_at_epoch=7, target_epoch=15))
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:12]
    backup.write_json(state_path, dict(dataset=DATASET, source_commit=backup.revision(),
        run_id=run_id, work=str(work), remote="kltnbackup", root="KLTNRUNS",
        variant="baseline_quality", status="RESTORED"))
    print("ANET15_STAGED", run_id, "parent", parent, "resume epoch 7/15", flush=True)


def adopt_setup_fix(state_path, state, receipt, run, revision):
    """Continue the staged run after the ANET smoke-test-only repair."""
    if (state["source_commit"] != SETUP_FIX_PARENT
            or state["status"] != "FAILED_CHECKPOINT_BACKED_UP"
            or backup.alive(state.get("worker_pid"))):
        raise ValueError("Existing work directory belongs to a different source or active run")
    changes = subprocess.check_output(
        ["git", "diff", "--name-only", SETUP_FIX_PARENT, revision], cwd=ROOT, text=True
    ).splitlines()
    if set(changes) != {"smoke_test_baseline_quality.py", "tools/stage_anet15.py"}:
        raise ValueError("Unexpected source changes for setup retry")
    if backup.digest(run / "model-last.pth") != receipt["parent_checkpoint_sha256"]:
        raise ValueError("Staged checkpoint no longer matches the epoch-6 parent")
    state.update(source_commit=revision, setup_retry_from=SETUP_FIX_PARENT, status="RESTORED")
    backup.write_json(state_path, state)
    print("ANET15_SETUP_FIX_ADOPTED", state["run_id"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run-id", default=EXPECTED_PARENT)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.parent_run_id):
        parser.error("Invalid parent generator run ID")
    stage_extension(args.parent_run_id)
