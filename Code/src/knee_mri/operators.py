"""Single-coil encoding on the original complex acquisition grid."""

import hashlib
from pathlib import Path

import numpy as np
from scipy import fft


SIDE = 320


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fft2c(image):
    axes = (-2, -1)
    return fft.fftshift(fft.fft2(fft.ifftshift(image, axes=axes), norm="ortho"), axes=axes)


def ifft2c(kspace):
    axes = (-2, -1)
    return fft.fftshift(fft.ifft2(fft.ifftshift(kspace, axes=axes), norm="ortho"), axes=axes)


def center_crop(image, shape):
    """Crop the last two axes using fastMRI's floor convention."""
    h, w = image.shape[-2:]
    out_h, out_w = shape
    if not (0 < out_h <= h and 0 < out_w <= w):
        raise ValueError(f"Cannot crop {(h, w)} to {shape}")
    top, left = (h - out_h) // 2, (w - out_w) // 2
    return image[..., top:top + out_h, left:left + out_w]


def training_strip(image):
    """Keep all phase-encoding columns so that projection still uses the native grid."""
    return center_crop(image, (SIDE, image.shape[-1]))


def dc_residual(image, measured, mask):
    target = measured[..., mask]
    delta = fft2c(image)[..., mask] - target
    denom = np.linalg.norm(target)
    return float(np.linalg.norm(delta) / denom) if denom else float(np.linalg.norm(delta))
