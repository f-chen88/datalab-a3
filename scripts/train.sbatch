#!/bin/bash
#SBATCH --job-name=a3-msd40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export DATALAB_DATA="${DATALAB_DATA:-$PWD/data}"
export DATALAB_RUN_DIR="${DATALAB_RUN_DIR:-$PWD/runs/msd_slurm_40}"
export DATALAB_VENV="${DATALAB_VENV:-$PWD/.venv}"
python_bin="${DATALAB_PYTHON:-$DATALAB_VENV/bin/python}"

printf 'SLURM_JOB_ID=%s\n' "${SLURM_JOB_ID:-unknown}"
printf 'HOST=%s\n' "$(hostname)"
printf 'DATA=%s\nOUTPUT=%s\n' "$DATALAB_DATA" "$DATALAB_RUN_DIR"
"$python_bin" -c 'import torch,torchvision; print("torch",torch.__version__,"torchvision",torchvision.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv
srun "$python_bin" -u run_msd.py --data-dir "$DATALAB_DATA" \
    --output-dir "$DATALAB_RUN_DIR" --epochs 40 "$@"