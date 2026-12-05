# ActivityNet DDVC + RA, continuation to 15 epochs

This continuation uses the six-epoch Table 5 generator run
`20261204T091742Z_5635cdb064d6` and copies its verified recovery into a separate
work directory. Use a Molab GPU session and the same private Drive setup as
the original run.

```bash
REPO=/marimo/MAPS_Table5_anet15/source
git clone --single-branch --branch exp/ddvc-ra-anet-resume15 \
  https://github.com/thloc1212/DDVC.git "$REPO"
bash "$REPO/tools/baseline_quality.sh" auth anet
bash "$REPO/tools/baseline_quality.sh" stage-anet15 anet
bash "$REPO/tools/baseline_quality.sh" start anet --resume
bash "$REPO/tools/baseline_quality.sh" logs anet
```

The stage command verifies the backup SHA-256 hashes and requires an
epoch-complete checkpoint with model, optimizer, scheduler and RNG state. It
retains the original best checkpoint and predictions. The worker reuses the
original baseline data-cache protocol and runs a real-model checkpoint smoke
test before epoch 7.

The same MultiStepLR rule for a 15-epoch recipe supplies future milestones
8 and 11. The existing optimizer state, scheduler position and random state
are restored. The generator continues with Soft-NMS validation, like the
six-epoch parent. Scoring Top-N from saved candidates is a separate comparison.

The worker verifies backups under
`KLTNRUNS/runs/ddvc_baseline/anet/<new-run-id>/`. It prints the new run ID
before training. To resume in a later session, use the same checkout and work
path, run the auth step, then run
`baseline_quality.sh restore anet --run-id <new-run-id>` followed by
`baseline_quality.sh start anet --resume`. Use `start anet --resume`
directly if the extension state is still on the local Molab disk.
