#!/usr/bin/env bash
set -euo pipefail

DATASET=${1:?Usage: table5_followup.sh yc2|anet [reports|quality|a1|a6|all|matched|targets|reuse|inputs|pr-controls]}
STAGE=${2:-all}
case "$DATASET" in yc2|anet) ;; *) echo "Use yc2 or anet" >&2; exit 2;; esac
case "$STAGE" in reports|quality|a1|a6|all|matched|targets|reuse|inputs|pr-controls) ;; *) echo "Unknown stage: $STAGE" >&2; exit 2;; esac

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=$(dirname "$REPO")
PY=${DDVC_PYTHON:-/tmp/uv-venv/bin/python}
export LC_ALL=C LANG=C PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH="$WORK/tools/bin:$PATH"
mkdir -p "$WORK/logs"
exec 9>"$WORK/logs/$DATASET.lock"
flock -n 9 || { echo "This dataset already has a follow-up job" >&2; exit 1; }

"$PY" -c 'import torch'
"$PY" -c 'import numpy, scipy, tqdm, yaml' ||
    uv pip install --python "$PY" numpy scipy tqdm PyYAML
cd "$REPO"
if [[ "$STAGE" == matched ]]; then
    exec "$PY" -u "$REPO/tools/table5_matched.py" "$DATASET"
fi
if [[ "$STAGE" == targets ]]; then
    exec "$PY" -u "$REPO/tools/table5_targets.py" "$DATASET"
fi
if [[ "$STAGE" == reuse ]]; then
    exec "$PY" -u "$REPO/tools/table5_reuse.py" "$DATASET"
fi
if [[ "$STAGE" == inputs ]]; then
    exec "$PY" -u "$REPO/tools/table5_targets.py" "$DATASET" --inputs
fi
if [[ "$STAGE" == pr-controls ]]; then
    for part in hard-only fixed-fusion; do
        bash "$REPO/tools/prawn_ablation.sh" worker "$DATASET" --part "$part"
    done
    echo "PR_CONTROLS_COMPLETE $DATASET"
    exit
fi
exec "$PY" -u "$REPO/tools/table5_followup.py" "$DATASET" "$STAGE"
