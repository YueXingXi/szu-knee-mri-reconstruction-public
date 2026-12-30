import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from knee_mri import audit, data


DATA = Path(__file__).resolve().parents[1] / "data"


class DataReleaseTests(unittest.TestCase):
    def test_submitted_example_is_the_generated_phantom(self):
        audit.verify_example(DATA / "phantom.npz")
        with TemporaryDirectory() as folder:
            wrong = Path(folder) / "wrong.npz"
            with np.load(DATA / "phantom.npz", allow_pickle=False) as example:
                np.savez(wrong, **example, extra=np.zeros(1))
            with self.assertRaises(ValueError):
                audit.verify_example(wrong)

    def test_collection_hash_checks_bytes_in_filename_order(self):
        with TemporaryDirectory() as folder:
            files = [Path(folder) / name for name in ("b.h5", "a.h5")]
            for i, path in enumerate(files):
                path.write_bytes(bytes([i]))
            original = audit.collection_hash(files)
            self.assertEqual(original, audit.collection_hash(reversed(files)))
            files[1].write_bytes(b"x")
            self.assertNotEqual(original, audit.collection_hash(files))

    def test_published_counts_and_protocol(self):
        meta = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        splits = ["train", "development_tuning", "development_check", "internal_test"]
        for k, n in meta["total"].items():
            self.assertEqual(sum(meta[s][k] for s in splits), n)
        for split in splits:
            row = meta[split]
            self.assertEqual(row["volumes"], row["pd_volumes"] + row["pd_fs_volumes"])
        self.assertEqual(meta["split_sha256"], data.SPLIT_SHA256)
        self.assertEqual(meta["split_seed"], data.DEFAULT_SEED)
        self.assertEqual(meta["draw_seed"], data.DRAW_SEED)
        self.assertEqual(meta["evaluation_fractions"], list(data.FRACTIONS))
        self.assertEqual(meta["internal_test"]["volumes"] * len(data.FRACTIONS), meta["evaluation_slices"])
        self.assertEqual(meta["training_slices"], 1200)
