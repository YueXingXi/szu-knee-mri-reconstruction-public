"""ESC magnitude evaluation at native reference crop and full volume dynamic range."""

import math

import numpy as np
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity

from .operators import center_crop, dc_residual


def reconstruction_magnitude(image, sample):
    """Undo the observed-data normalization and crop only for display or evaluation."""
    return np.abs(center_crop(image, sample.reference.shape)) * sample.scale


def evaluate(image, sample):
    """Score one slice with the full ESC volume maximum as the shared SSIM/PSNR range."""
    ref = np.asarray(sample.reference, dtype=np.float64)
    prediction = reconstruction_magnitude(image, sample).astype(np.float64)
    error = prediction - ref
    mse = float(np.mean(error ** 2))
    norm = np.linalg.norm(ref)
    log_ref = gaussian_laplace(ref, sigma=1.5, radius=7, mode="reflect")
    log_error = gaussian_laplace(error, sigma=1.5, radius=7, mode="reflect")
    log_norm = np.linalg.norm(log_ref)
    if norm == 0 or log_norm == 0 or sample.reference_max <= 0:
        raise ValueError("ESC reference has zero dynamic range, energy, or LoG energy")
    return {
        "ssim": float(structural_similarity(ref, prediction, data_range=sample.reference_max)),
        "psnr": 10 * math.log10(sample.reference_max ** 2 / mse) if mse else math.inf,
        "nmse": float(np.sum(error ** 2) / norm ** 2),
        "hfen": float(np.linalg.norm(log_error) / log_norm),
        "dc_residual": dc_residual(image, sample.measured, sample.mask),
    }
