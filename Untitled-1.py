
"""CPU-only checks for evaluation metrics."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import _metrics, save_metrics


class EvaluationMetricsTests(unittest.TestCase):

    def test_robust_accuracy(self):
        clean = torch.tensor([True, True, False, True])
        linf = torch.tensor([True, False, True, True])
        l2 = torch.tensor([True, True, True, False])

        result = _metrics(clean, linf, l2)

        self.assertAlmostEqual(result["clean"], 75.0)
        self.assertAlmostEqual(result["linf"], 50.0)
        self.assertAlmostEqual(result["l2"], 50.0)
        self.assertAlmostEqual(result["both"], 25.0)
        self.assertAlmostEqual(result["score"], 100.0)
        self.assertEqual(result["n"], 4)

    def test_save_metrics(self):
        correct = torch.tensor([True, False])
        result = _metrics(correct, correct, correct)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            save_metrics(path, result)

            saved = json.loads(path.read_text())
            self.assertEqual(saved, result)


if __name__ == "__main__":
    unittest.main()
