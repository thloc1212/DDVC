#!/usr/bin/env bash
# Independent entry points for the controlled Table 5 runs.
set -Eeuo pipefail
export LC_ALL=C LANG=C PYTHONUNBUFFERED=1
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(dirname "$ROOT")
PY=${DDVC_PYTHON:-/tmp/uv-venv/bin/python}
FORK=https://github.com/thloc1212/DDVC.git
BASELINE_REF=exp/baseline-frozen-quality
BASELINE_SHA=8fa01529ac88ca14fc083e4c48acd2b374ca6261
OFFICIAL_SHA=6cca588cb0e7a72973795971e84e92f78f78b68f
baseline="$WORK/ddvc_ra/source"
upstream="$WORK/ddvc_official/source"

usage() {
    echo 'Usage: table5.sh {auth|baseline|baseline-logs|baseline-status|baseline-resume|baseline-quality-resume|no-pr|no-pr-logs|full|full-logs|table|sync|official-source|audit-topn} {yc2|anet}'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit; fi
if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
action=$1
dataset=$2
shift 2
case "$dataset" in yc2|anet) ;; *) usage >&2; exit 2;; esac

checkout() {
    local dest=$1 url=$2 ref=$3 commit=$4
    if [[ ! -e "$dest" ]]; then
        mkdir -p "$(dirname "$dest")"
        git clone --quiet --single-branch --branch "$ref" "$url" "$dest"
        git -C "$dest" checkout --quiet --detach "$commit"
    fi
    if [[ $(git -C "$dest" rev-parse HEAD) != "$commit" ]]; then
        printf 'Wrong source revision at %s. Expected %s.\n' "$dest" "$commit" >&2
        exit 1
    fi
}

baseline_run() {
    checkout "$baseline" "$FORK" "$BASELINE_REF" "$BASELINE_SHA"
    exec bash "$baseline/tools/baseline_quality.sh" "$1" "$dataset" "${@:2}"
}

case "$action" in
    auth) exec bash "$ROOT/tools/prawn_ablation.sh" auth "$dataset";;
    baseline) baseline_run run "$@";;
    baseline-logs) baseline_run logs "$@";;
    baseline-status) baseline_run status "$@";;
    baseline-resume) baseline_run start --resume "$@";;
    baseline-quality-resume) baseline_run quality --resume "$@";;
    no-pr) exec bash "$ROOT/tools/prawn_ablation.sh" no-pr "$dataset";;
    no-pr-logs) exec bash "$ROOT/tools/prawn_ablation.sh" logs "$dataset" --part no-pr;;
    full) exec bash "$ROOT/tools/prawn_ablation.sh" quality "$dataset";;
    full-logs) exec bash "$ROOT/tools/prawn_ablation.sh" logs "$dataset" --part quality;;
    table) exec "$PY" "$ROOT/tools/table5_report.py" "$dataset" --work "$WORK";;
    audit-topn)
        bash "$ROOT/tools/prawn_ablation.sh" auth "$dataset"
        checkout "$baseline" "$FORK" "$BASELINE_REF" "$BASELINE_SHA"
        "$PY" -c 'import numpy, scipy, tqdm' ||
            uv pip install --python "$PY" numpy scipy tqdm
        "$PY" "$baseline/tools/molab_pipeline.py" java --target "$WORK/tools/java"
        export PATH="$WORK/tools/java/bin:$PATH"
        cd "$baseline"
        exec "$PY" "$ROOT/tools/table5_topn_audit.py" "$dataset" --work "$WORK" \
            --evaluator "$baseline" "$@";;
    sync)
        "$PY" "$ROOT/tools/table5_report.py" "$dataset" --work "$WORK"
        output="$WORK/results/$dataset/table5"
        remote="kltnbackup:KLTNRUNS/analysis/maps_table5/$dataset"
        rclone --config /marimo/secrets/rclone.conf copy "$output" "$remote"
        exec rclone --config /marimo/secrets/rclone.conf check "$output" "$remote" --one-way;;
    official-source)
        checkout "$upstream" https://github.com/siplysagari/DDVC.git master "$OFFICIAL_SHA"
        printf 'Pinned official DDVC source: %s\n' "$upstream";;
    *) usage >&2; exit 2;;
esac
