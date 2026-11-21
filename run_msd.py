import argparse
import json
import os
from pathlib import Path

import torch

from data import build_loaders
from msd_train import train


def main():
    parser = argparse.ArgumentParser(description="Dual-norm MSD training on CIFAR-10")
    parser.add_argument("--data-dir", default=os.environ.get("DATALAB_DATA", "data"))
    parser.add_argument("--output-dir", default=os.environ.get("DATALAB_RUN_DIR", "runs/msd_slurm_40"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--attack-steps", type=int, default=10)
    parser.add_argument("--validation-steps", type=int, default=10)
    parser.add_argument("--eps-inf", type=float, default=0.03)
    parser.add_argument("--eps-l2", type=float, default=0.5)
    parser.add_argument("--alpha-inf", type=float, default=0.003)
    parser.add_argument("--alpha-l2", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--probe-size", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but no GPU is visible")
    if args.epochs <= args.warmup_epochs or args.eval_every < 1 or args.probe_size < 1:
        parser.error("Invalid epoch, evaluation or probe configuration")
    if args.patience < 0:
        parser.error("patience must be non-negative")
    if args.eps_inf < 0 or args.eps_l2 < 0 or args.attack_steps < 1:
        parser.error("Invalid perturbation budget or attack steps")
    config = vars(args).copy()
    config["data_dir"] = str(Path(args.data_dir).resolve())
    config["output_dir"] = str(Path(args.output_dir).resolve())
    device = torch.device(args.device)
    train_loader, probe_loader, fingerprint = build_loaders(
        args.data_dir, Path(args.data_dir) / "split_indices.npz",
        batch_size=args.batch_size, workers=args.workers,
        probe_size=args.probe_size, seed=args.seed,
    )
    print("CONFIG " + json.dumps(config, sort_keys=True), flush=True)
    print("SPLIT fingerprint={} train={} probe={}".format(
        fingerprint, len(train_loader.dataset), len(probe_loader.dataset)
    ), flush=True)
    print("GPU {}".format(torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"), flush=True)
    train(config, train_loader, probe_loader, device, fingerprint)


if __name__ == "__main__":
    main()