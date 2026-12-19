# Greedy Norm Selection in Dual-Norm Adversarial Training

DataLab A3 project, Master IASD (Université Paris Dauphine–PSL), 2026–2027.
**Rim Boughanmi, Linduo Li, Franck Chen.**

Robustness to one kind of adversarial perturbation does not carry over to another. **Multi Steepest Descent (MSD)** trains a classifier against both ℓ∞ and ℓ2 attacks: at every attack step it computes one ℓ∞ update and one ℓ2 update, and keeps the one with the higher loss. We ask whether this greedy, per-step choice is worth the extra computation.

Full write-up: [`report.pdf`](report.pdf) · presentation: [`slides.pdf`](slides.pdf).

## Study

Six models were trained on CIFAR-10 with the same PreAct ResNet-18, the same 45k/5k train/validation split (seed 20261119) and the same schedule: 30 epochs, batch size 128, SGD with momentum 0.9 and weight decay 5e-4, peak learning rate 0.05 after 3 warm-up epochs, then cosine decay. Adversarial training uses 10 attack steps with (ε∞, ε2) = (0.03, 0.5) and (α∞, α2) = (0.003, 0.1).

| Method | What it does |
|---|---|
| Natural | Clean cross-entropy only |
| PGD-ℓ∞ / PGD-ℓ2 | Adversarial training against a single norm |
| **MSD-Greedy** | At each step, keep the ℓ∞ or ℓ2 candidate with the higher loss |
| MSD-Random | At each step, pick one of the two candidates at random (ablation of the greedy rule) |
| Fixed-Mix | Draw one norm per image at the start and keep it for the whole attack |

Accuracy (%) under APGD-CE on the same 512 validation images; Score = ℓ∞ + ℓ2 accuracy, Both = correct under both attacks; training time on one NVIDIA T4:

| Method | Clean | ℓ∞ | ℓ2 | Score | Both | Time (h) |
|---|---:|---:|---:|---:|---:|---:|
| Natural | 91.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.46 |
| PGD-ℓ∞ | 80.08 | 46.68 | 56.84 | 103.52 | 46.48 | 3.54 |
| PGD-ℓ2 | 85.35 | 24.61 | 62.70 | 87.30 | 24.61 | 3.51 |
| MSD-Greedy | 79.30 | 41.41 | 62.11 | 103.52 | 41.41 | 5.52 |
| MSD-Random | 85.74 | 33.01 | 62.50 | 95.51 | 33.01 | 5.48 |
| Fixed-Mix | 81.64 | 40.82 | 62.30 | 103.12 | 40.82 | 3.38 |

**Main finding.** The greedy rule gives a clearly stronger attack on frozen models, but the model trained with it is not clearly more robust than Fixed-Mix, which needs 38.8% less training time. Attack strength and the robustness of the trained model have to be measured separately. All results come from one training seed; the report gives bootstrap intervals and paired per-image analyses.

## What is in this repository

This repository contains the **MSD-Greedy** training pipeline, its PGD validation, tests, and the checkpoint submitted to the course platform. The other five methods and the APGD evaluation are described in the report; their code is not included here.

```text
.
├── model.py                 # Net: PreAct ResNet-18, loads models/default_model.pth (platform interface)
├── models/default_model.pth # Submitted checkpoint
├── networks/preact_resnet.py
├── attacks/
│   ├── common.py            # Projections, gradient and loss helpers
│   └── msd.py               # Greedy MSD attack (ℓ∞ / ℓ2)
├── data.py                  # Fixed stratified 45k/5k split and data loaders
├── msd_train.py             # Training loop: warm-up + cosine schedule, checkpoints, early stopping
├── msd_eval.py              # PGD-ℓ∞ / PGD-ℓ2 validation
├── run_msd.py               # Command-line entry point for training
├── test_project.py          # Clean accuracy of a project directory (course test)
├── tests/                   # CPU unit tests (no download, no training)
├── scripts/                 # Data download, Slurm job, environment setup, checkpoint export
├── report.pdf
└── slides.pdf
```

## How to run

```bash
git clone https://github.com/f-chen88/datalab-a3.git
cd datalab-a3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Unit tests (CPU only, a few seconds)
python -m unittest discover -s tests -v

# Download CIFAR-10 into ./data
python scripts/download_data.py --data-dir ./data

# Clean accuracy of the submitted checkpoint on the 1,024-image local validation set
python test_project.py . --data-dir ./data
```

### Train MSD-Greedy

Training needs a GPU. To reproduce the report's setting (30 epochs, 10 attack steps):

```bash
python run_msd.py --data-dir ./data --output-dir runs/msd_greedy --epochs 30
```

`run_msd.py --help` lists every option (budgets, step sizes, learning rate, validation frequency, early-stopping patience, seed). The run writes `config.json`, `history.jsonl`, `best.pth` and `last.pth` to the output directory, and is selected on the sum of PGD-ℓ∞ and PGD-ℓ2 accuracies on a fixed 1,024-image validation probe.

To make a trained run the evaluated model:

```bash
python scripts/export_checkpoint.py --checkpoint runs/msd_greedy/best.pth --output models/default_model.pth
```

### On the MesoNET / Juliet cluster (Slurm)

```bash
bash scripts/setup_env.sh                      # creates .venv with requirements-mesonet.txt
export DATALAB_DATA="$PWD/data"
.venv/bin/python scripts/download_data.py --data-dir "$DATALAB_DATA"
export DATALAB_ACCOUNT=YOUR_ASSIGNED_PROJECT_ACCOUNT
bash scripts/submit.sh --epochs 30             # extra arguments are passed to run_msd.py
squeue -u "$USER"
```

`submit.sh` requests one GPU, 4 CPUs, 16 GB of RAM and 12 hours on the `mesonet` partition; each can be changed with `DATALAB_PARTITION`, `DATALAB_GRES`, `DATALAB_CPUS`, `DATALAB_MEM` and `DATALAB_TIME`. Logs go to `logs/`.

## Model interface (course platform)

`model.py` exposes `Net`, built with no arguments. The evaluator calls `Net().load_for_testing(project_dir)`, which loads `models/default_model.pth` relative to that directory. `forward` takes images of shape `(N, 3, 32, 32)` with values in `[0, 1]` and returns log-probabilities of shape `(N, 10)`; inputs stay differentiable so gradient-based attacks can be run.

## References

[1] P. Maini, E. Wong, J. Z. Kolter. *Adversarial Robustness Against the Union of Multiple Perturbation Models.* ICML 2020.

The project started from the Master IASD A3 starter repository.
