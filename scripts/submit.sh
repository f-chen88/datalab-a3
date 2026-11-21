#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATALAB_ACCOUNT:?Set DATALAB_ACCOUNT to your assigned Slurm account}"
: "${DATALAB_PARTITION:=mesonet}"
: "${DATALAB_TIME:=12:00:00}"
: "${DATALAB_MEM:=16G}"
: "${DATALAB_CPUS:=4}"
: "${DATALAB_GRES:=gpu:1}"
: "${DATALAB_DATA:=$PWD/data}"
: "${DATALAB_RUN_DIR:=$PWD/runs/msd_slurm_40}"
: "${DATALAB_VENV:=$PWD/.venv}"
export DATALAB_DATA DATALAB_RUN_DIR DATALAB_VENV
mkdir -p logs "$DATALAB_RUN_DIR"
sbatch_args=(
    --account="$DATALAB_ACCOUNT"
    --partition="$DATALAB_PARTITION"
    --gres="$DATALAB_GRES"
    --cpus-per-task="$DATALAB_CPUS"
    --mem="$DATALAB_MEM"
    --time="$DATALAB_TIME"
)
if [[ -n "${DATALAB_QOS:-}" ]]; then
    sbatch_args+=(--qos="$DATALAB_QOS")
fi
if [[ -n "${DATALAB_RESERVATION:-}" ]]; then
    sbatch_args+=(--reservation="$DATALAB_RESERVATION")
fi
sbatch "${sbatch_args[@]}" scripts/train.sbatch "$@"