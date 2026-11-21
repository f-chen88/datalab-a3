import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import Net
from msd_train import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Export a selected MSD checkpoint for the evaluation platform")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="models/default_model.pth")
    args = parser.parse_args()
    source = Path(args.checkpoint)
    if not source.is_file():
        parser.error("Training checkpoint not found: {}".format(source))
    state = load_checkpoint(source)
    model = Net()
    model.load_state_dict(state["model_state"], strict=True)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(target))
    restored = Net()
    restored.load(str(target))
    for a, b in zip(model.parameters(), restored.parameters()):
        if not torch.equal(a, b):
            raise RuntimeError("Export verification failed")
    print("EXPORTED {} epoch={} validation_score={:.2f}".format(
        target, state["epoch"], state["best_score"]
    ))


if __name__ == "__main__":
    main()