import tempfile
import unittest

import numpy as np

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import get_or_create_split


class DataSplitTests(unittest.TestCase):
    def test_stratified_persistent_split(self):
        labels = np.repeat(np.arange(10), 5000)
        np.random.default_rng(7).shuffle(labels)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "split.npz"
            train, val, fingerprint = get_or_create_split(labels, file, 5000, 123)
            self.assertEqual(len(train), 45000)
            self.assertEqual(len(val), 5000)
            self.assertEqual(np.bincount(labels[val]).tolist(), [500] * 10)
            self.assertTrue(np.isin(np.arange(1024), val).all())
            self.assertEqual(fingerprint, get_or_create_split(labels, file, 5000, 123)[2])
            with self.assertRaises(ValueError):
                get_or_create_split(labels, file, 5000, 124)


if __name__ == "__main__":
    unittest.main()