"""Small synthetic fastMRI fixtures exercise preprocessing and all four training stages."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from knee_mri import data, train
from knee_mri.metrics import evaluate
from knee_mri.models import load_models
from knee_mri.operators import SIDE, center_crop, ifft2c
from knee_mri.pipeline import solve


CONFIG = Path(__file__).resolve().parents[1] / "configs/train.json"


class TrainingTests(unittest.TestCase):
    def test_partition_and_draws(self):
        with TemporaryDirectory() as folder:
            for i in range(12):
                with h5py.File(Path(folder) / f"scan{i}.h5", "w") as f:
                    f.attrs["patient_id"] = str(i // 2)
                    f.attrs["acquisition"] = "test"
                    f.create_dataset("kspace", shape=(4, 1, 1), dtype=np.complex64)
            volumes = data.list_volumes(folder)
            self.assertEqual(len({(v.patient_group, v.split) for v in volumes}), 6)
            self.assertEqual({v.split for v in volumes}, {"train", "development", "test"})
            with self.assertRaises(ValueError):
                data.verified_volumes(folder)
            draws = data.training_draws(volumes, 12)
            self.assertEqual(draws, data.training_draws(volumes, 12))
            self.assertEqual({v.split for v, _, _ in draws}, {"train"})
            self.assertEqual(len({(v, i) for v, i, _ in draws}), 12)
            excluded = next(v for v in volumes if v.split == "test")
            with self.assertRaises(ValueError):
                data.training_pair(folder, excluded, 0, 13)

    def test_tiny_training_run(self):
        rng = np.random.default_rng(7)
        shape = (SIDE, SIDE + 8)
        kspace = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        reference = np.abs(center_crop(ifft2c(kspace), (SIDE, SIDE)))
        xml = f"""<ismrmrdHeader><encoding>
            <encodedSpace><matrixSize><y>{shape[1]}</y></matrixSize></encodedSpace>
            <encodingLimits><kspace_encoding_step_1>
                <minimum>0</minimum><maximum>{shape[1]-1}</maximum><center>{shape[1]//2}</center>
            </kspace_encoding_step_1></encodingLimits></encoding></ismrmrdHeader>"""
        device = torch.device("cpu")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cache, output = root / "cache", root / "weights"
            with h5py.File(root / "scan.h5", "w") as f:
                f.attrs.update(patient_id="synthetic", acquisition="test", max=reference.max())
                f["kspace"] = kspace[None]
                f["reconstruction_esc"] = reference[None]
                f["ismrmrd_header"] = xml
            volumes = data.list_volumes(root)
            with patch.object(data, "verified_volumes", return_value=volumes):
                data.prepare(root, cache, count=1)
            row = data.check_cache(cache)["records"][0]
            self.assertEqual(row["width"], shape[1])
            self.assertEqual(len(row["missing"]), shape[1] * 3 // 4)
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
            train.train(cache, output, config, device)
            models, hashes = load_models(output, device)
            self.assertEqual(set(models), {"diffusion", "guide", "calibration"})
            self.assertTrue(all(torch.isfinite(p).all() for net in models.values() for p in net.parameters()))
            # Run a different synthetic acquisition through the saved, reloaded weights.
            unseen = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
            target = np.abs(center_crop(ifft2c(unseen), (SIDE, SIDE)))
            with h5py.File(root / "check.h5", "w") as f:
                f.attrs.update(patient_id="check", acquisition="test", max=target.max())
                f["kspace"] = unseen[None]
                f["reconstruction_esc"] = target[None]
                f["ismrmrd_header"] = xml
            volume = data.Volume("check.h5", "check", "test", "test", 1)
            check = data.load_slice(root, volume, 0)
            image, trace, calls = solve(models, check.measured, check.mask, check.support, seed=13)
            self.assertEqual((len(trace), calls), (10, 10))
            scores = evaluate(image, check)
            self.assertTrue(all(np.isfinite(value) for value in scores.values()))
            self.assertLess(scores["dc_residual"], 2e-5)
            train.train(cache, output, config, device)
            self.assertEqual(load_models(output, device)[1], hashes)
            with (cache / "pairs.bin").open("ab") as stream:
                stream.write(b"invalid")
            with self.assertRaises(ValueError):
                data.check_cache(cache)
