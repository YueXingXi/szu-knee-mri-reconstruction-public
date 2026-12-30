"""Local case selection and rendering use synthetic slices only."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from knee_mri.evaluate import case_ranks, save_cases


class CaseTests(unittest.TestCase):
    def test_stable_order_and_lower_median(self):
        rows = [{"ssim": x} for x in (.6, .8, .2, .6)]
        self.assertEqual(case_ranks(rows), [(1, 2), (2, 0), (4, 1)])
        self.assertEqual(case_ranks(rows[:2]), [(1, 0), (2, 1)])
        self.assertEqual(case_ranks(rows[:1]), [(1, 0)])
        ranks = case_ranks([{"ssim": i / 120} for i in range(120)])
        self.assertEqual([rank for rank, _ in ranks], [1, 60, 120])

    def test_local_pngs_and_single_slice_limit(self):
        ref = np.eye(32, dtype=np.float32)
        sample = SimpleNamespace(measured=ref.astype(np.complex64), reference=ref, scale=1.,
                                 reference_max=1.)
        rows = [dict(ssim=x, contrast="PD-FS") for x in (.8, .4, .9)]
        with TemporaryDirectory() as directory, patch("knee_mri.evaluate.load_slice", return_value=sample):
            root = Path(directory)
            for n in (1, 3):
                save_cases(root, None, rows[:n], [(None, 1, i) for i in range(n)], [ref] * n)
                self.assertTrue((root / "worst_slice.png").is_file())
                self.assertEqual((root / "representative_cases.png").is_file(), n > 1)
