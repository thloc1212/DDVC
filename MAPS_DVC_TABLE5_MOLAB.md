# Table 5 on YouCook2 and ActivityNet Captions

Run one dataset per GPU account. Use the same private Drive setup as the previous experiments.

```bash
DS=yc2  # Use anet on the other account.
WORK="/marimo/MAPS_Table5_$DS"
REPO="$WORK/source"
git clone --single-branch --branch exp/maps-table5-two-datasets https://github.com/thloc1212/DDVC.git "$REPO"
bash "$REPO/tools/table5.sh" auth "$DS"
```

## Controlled DDVC + RA

```bash
bash "$REPO/tools/table5.sh" baseline "$DS"
bash "$REPO/tools/table5.sh" baseline-logs "$DS"
```

The pinned baseline runner reuses verified CLIP and caption-bank assets. It trains the generator with retrieval enabled and PR disabled. It freezes that checkpoint and fits a new TSQE with beta selected on the head-dev split of the training set. Top-N, Soft-NMS and Soft-NMS + TSQE share the validation candidate pool and event budget.

## Caption-aware matching, PR and TSQE

After baseline training finishes, launch the no-PR generator. Its `baseline_softnms` row measures caption-aware matching with PR and TSQE disabled. The reused no-PR runner additionally trains its frozen head. Restore the paper Full evaluation with the `full` command. Wait for each command's background job before starting the next job in the same session.

```bash
bash "$REPO/tools/table5.sh" no-pr "$DS"
bash "$REPO/tools/table5.sh" no-pr-logs "$DS"
# After no-pr completes, stop tail with Ctrl-C.
bash "$REPO/tools/table5.sh" full "$DS"
bash "$REPO/tools/table5.sh" full-logs "$DS"
# After Full restores, stop tail with Ctrl-C.
bash "$REPO/tools/table5.sh" table "$DS"
bash "$REPO/tools/table5.sh" sync "$DS"
```

The table is written to `results/<dataset>/table5/summary.tsv` under the work directory. `sync` verifies the copy under `KLTNRUNS/analysis/maps_table5/<dataset>/`. Unavailable rows are marked PENDING. The report verifies the restored Full generator and head run IDs. The original runners handle checkpoint backup.

## Official DDVC and training budget

`bash "$REPO/tools/table5.sh" official-source "$DS"` checks out the pinned upstream source in `ddvc_official/source`. The checked revision contains the model and feature links but lacks the complete configuration and trained checkpoint for the published DDVC + RA rows. With the author YAML and upstream environment available, run the upstream `train.py --cfg_path <author-yaml>` using the same benchmark assets. The assembled table labels the runnable baseline as a same-budget local DDVC-based RA baseline. The TSQE row freezes that checkpoint. A result using the author checkpoint belongs in its own row if that checkpoint becomes available.

The local runner uses 15 generator epochs for YouCook2 and 6 for ActivityNet, matching the MAPS-DVC report. The DDVC paper describes a 15-epoch schedule. A 15-versus-6 effect requires a separate controlled comparison on ActivityNet. Published results remain reference rows.

## Re-score Top-N across saved checkpoints

```bash
bash "$REPO/tools/table5.sh" audit-topn "$DS"
```

The audit reads the baseline generator recovery manifests, downloads raw validation JSON and reference files, and validates their hashes. It keeps the event count for each video and scores all available epochs with Top-N using the same evaluator. Use `--run-id <generator-run-id>` to pin a particular backup. The default selects the newest baseline recovery for the current Table 5 work directory.

The comparison reports the original Soft-NMS-selected epoch and the Top-N epoch selected by METEOR + SODA, plus the highest validation CIDEr for diagnosis. Missing epochs remain visible in the log. Outputs are written to `results/<dataset>/topn_epoch_audit/<run-id>/`. Scoring receipts allow an interrupted audit to continue without re-scoring completed epochs.
