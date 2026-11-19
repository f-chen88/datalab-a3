import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attacks.common import union_feasible
from attacks.msd import msd_attack
from attacks.pgd import pgd_attack


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        return self.linear(x.flatten(1))


class AttackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.net = TinyNet().train()
        self.x = torch.rand(3, 3, 32, 32)
        self.y = torch.tensor([1, 2, 3])

    def test_pgd_constraints_and_gradients(self):
        for norm, eps, alpha in (("linf", 0.03, 0.01), ("l2", 0.5, 0.1)):
            adv = pgd_attack(self.net, self.x, self.y, norm, eps, alpha, 3)
            delta = adv - self.x
            self.assertTrue(self.net.training)
            self.assertTrue((adv >= 0).all() and (adv <= 1).all())
            value = delta.flatten(1).abs().max(1).values if norm == "linf" else delta.flatten(1).norm(p=2, dim=1)
            self.assertTrue((value <= eps + 1e-5).all())
            self.assertTrue(torch.isfinite(adv).all())

    def test_msd_constraints_and_diagnostics(self):
        for mode in ("greedy", "random", "fixed"):
            adv, info = msd_attack(self.net, self.x, self.y, mode=mode, steps=3, collect_trace=True)
            self.assertTrue((adv >= 0).all() and (adv <= 1).all())
            self.assertTrue(union_feasible(adv - self.x, 0.03, 0.5).all())
            self.assertEqual(len(info["selection_linf_by_step"]), 3)
            self.assertGreaterEqual(info["switch_rate"], 0)
            self.assertTrue(self.net.training)

    def test_fixed_norm_never_switches(self):
        _, info = msd_attack(self.net, self.x, self.y, mode="fixed", steps=4, collect_trace=True)
        self.assertEqual(info["switch_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()