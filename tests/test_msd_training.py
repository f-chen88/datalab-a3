import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from attacks.common import union_feasible
from attacks.msd import msd_attack
from msd_eval import validate
from msd_train import load_checkpoint, make_scheduler, save_checkpoint


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        return self.head(x.flatten(1))


class MSDTrainingTests(unittest.TestCase):
    def test_attack_constraints(self):
        torch.manual_seed(8)
        model = TinyNet().train()
        images = torch.rand(3, 3, 32, 32)
        labels = torch.tensor([2, 4, 5])
        attacked = msd_attack(model, images, labels, steps=3)
        self.assertTrue(model.training)
        self.assertTrue(bool((attacked >= 0).all() and (attacked <= 1).all()))
        self.assertTrue(bool(union_feasible(attacked - images, 0.03, 0.5).all()))

    def test_validation(self):
        model = TinyNet()
        x = torch.rand(4, 3, 32, 32)
        y = torch.randint(0, 10, (4,))
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        score = validate(model, loader, torch.device("cpu"), steps=1)
        self.assertEqual(score["n"], 4)
        self.assertAlmostEqual(score["score"], score["linf"] + score["l2"])

    def test_checkpoint_scheduler_roundtrip(self):
        net = TinyNet()
        opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
        sched = make_scheduler(opt, epochs=40, warmup_epochs=3)
        for _ in range(2):
            opt.step()
            sched.step()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "last.pth"
            save_checkpoint(path, {
                "model_state": net.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scheduler_state": sched.state_dict(), "epoch": 2,
            })
            state = load_checkpoint(path)
            copied = TinyNet()
            copied.load_state_dict(state["model_state"])
            self.assertEqual(state["epoch"], 2)
            self.assertTrue(torch.equal(net.head.weight, copied.head.weight))


if __name__ == "__main__":
    unittest.main()