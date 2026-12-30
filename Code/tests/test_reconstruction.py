"""Synthetic checks for Fourier projection, training and single-slice inference."""

import unittest

import numpy as np
from skimage.metrics import structural_similarity
import torch

from knee_mri.models import Calibration, coefficients, ddim_step, fidelity, make_network, missing_only
from knee_mri.operators import dc_residual, fft2c, ifft2c
from knee_mri.pipeline import correction_steps, haar_update, solve


class ReconstructionTests(unittest.TestCase):
    def test_row_projection_matches_full_fourier_grid(self):
        for width in (18, 19):
            x = torch.randn(16, width, dtype=torch.complex64)
            mask = torch.arange(width) % 3 != 0
            expected = ifft2c(fft2c(x.numpy()) * mask.numpy())
            np.testing.assert_allclose(missing_only(x, mask), expected, atol=1e-6)
            np.testing.assert_allclose(missing_only(x[4:12], mask), expected[4:12], atol=1e-6)

    def test_ddim_transport_and_endpoint(self):
        signal, noise = torch.randn(2, 16, 19, dtype=torch.complex64)

        def mix(angle):
            a, b = coefficients(angle)
            return a * signal + b * noise

        torch.testing.assert_close(ddim_step(mix(75), signal, 75, 30), mix(30))
        torch.testing.assert_close(ddim_step(mix(15), signal, 15, 0), signal)
        with self.assertRaises(ValueError):
            ddim_step(mix(30), signal, 30, 60)

    def test_haar_preserves_means_and_uses_distinct_stage_gains(self):
        update = torch.tensor([[[2., 4.], [2., 4.]], [[4., 8.], [4., 8.]]])
        means = update.mean(dim=(-2, -1), keepdim=True)
        for training, gains in [(True, (0.1, 0.55, 1.0)), (False, (1.0, 1.45, 1.9))]:
            for i, gain in enumerate(gains):
                actual = haar_update(update, .9, i / 2, training=training)
                torch.testing.assert_close(actual, means + gain * (update - means))

    def test_correction_gradient_and_projection(self):
        zf = torch.randn(24, 29, dtype=torch.complex64)
        guide = torch.rand(24, 24)
        missing = torch.arange(29) % 4 != 0
        head = Calibration()
        images = list(correction_steps(zf, zf, guide, missing, net=head))
        for image in images:
            torch.testing.assert_close(image - zf, missing_only(image - zf, missing))
        images[-1].abs().mean().backward()
        self.assertGreater(float(head.net[-1].weight.grad.abs().sum()), 0)

    def test_training_ssim_matches_scoring(self):
        p, t = torch.rand(2, 20, 23, dtype=torch.float64)
        expected = structural_similarity(t.numpy(), p.numpy(), data_range=1.5)
        estimated = 1 - 2 * (fidelity(p, t, 1.5) - (p - t).abs().mean())
        self.assertAlmostEqual(float(estimated), expected, 10)

    def test_end_to_end_ignores_unsampled_values_and_preserves_data(self):
        rng = np.random.default_rng(6)
        y = rng.standard_normal((328, 322, 2)).astype("float32").view("complex64")[..., 0]
        support = np.arange(322) >= 4
        mask = support & (np.arange(322) % 4 == 0)
        models = {"guide": make_network("unet"), "diffusion": make_network("diffusion"),
                  "calibration": make_network("calibration")}
        with self.assertRaises(ValueError):
            solve(models, y, mask, ~support, 42)
        observed = np.where(mask, y, 0)
        image, trace, calls = solve(models, y, mask, support, 42)
        self.assertEqual((len(trace), calls), (10, 10))
        self.assertLess(np.max(trace), 2e-6)
        self.assertLess(dc_residual(image, observed, mask), 2e-6)
        cleaned, _, _ = solve(models, observed, mask, support, 42)
        np.testing.assert_array_equal(image, cleaned)


if __name__ == "__main__":
    unittest.main()
