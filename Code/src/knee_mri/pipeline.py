"""Conditional sampling and three projected corrections from measured data only."""

import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from .models import ANGLES, corrupt, ddim_step, missing_only
from .operators import SIDE, center_crop, ifft2c, training_strip


def noise_seed(filename, index, seed=13):
    """Assign a stable noise realization to each volume and slice."""
    return int(hashlib.sha256(f"{seed}|{filename}|{index}".encode()).hexdigest()[:8], 16)


def trajectory(model, zf, missing, seed, *, noise=0.2):
    """Yield the initial residual followed by six differentiable DDIM steps."""
    if not 0 <= noise <= 1:
        raise ValueError("Noise multiplier must be in [0, 1]")
    generator = torch.Generator(device=zf.device).manual_seed(seed)
    state = noise * corrupt(zf, zf, missing, ANGLES[0], generator)
    yield state
    for now, following in zip(ANGLES, ANGLES[1:]):
        clean = model(zf, state, now, missing)
        state = missing_only(ddim_step(state, clean, now, following), missing)
        yield state


def haar_update(update, strength, progress, *, training):
    """Scale Haar details of the two local-phase channels, preserving the block mean."""
    low = F.avg_pool2d(update[None], 2).repeat_interleave(2, -2).repeat_interleave(2, -1)[0]
    detail = update - low
    if training:
        # The calibration head was trained with detail gains 0.1, 0.55, 1.
        return low + (1 - strength * (1 - progress)) * detail
    # The selected deployment policy uses 1, 1.45, 1.9 with the same frozen head.
    return update + strength * progress * detail


def correction_steps(zf, start, guide, missing, *, net, strength=0.9, steps=3, training=True):
    """Apply magnitude guidance only in the unobserved Fourier subspace."""
    if not 0 <= strength <= 1 or steps < 2:
        raise ValueError("Invalid Haar strength or correction count")
    shape = guide.shape
    observed = center_crop(zf, shape)
    image = start
    for j in range(steps):
        progress = j / (steps - 1)
        patch = center_crop(image, shape)
        mag = patch.abs()
        phase = patch / mag.clamp_min(1e-6)
        update = torch.stack((guide - mag, torch.zeros_like(mag)))
        update = update + net(observed, patch, guide, progress)
        update = haar_update(update, strength, progress, training=training)
        correction = torch.zeros_like(image)
        center_crop(correction, shape).copy_(phase * torch.complex(update[0], update[1]))
        image = image + missing_only(correction, missing)
        yield image


def _fft(image):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(image), norm="ortho"))


def _ifft(spectrum):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(spectrum), norm="ortho"))


def _observed(measured, mask, support):
    if (measured.ndim != 2 or min(measured.shape) < SIDE or not np.iscomplexobj(measured)
            or mask.shape != (measured.shape[1],) or mask.shape != support.shape
            or mask.dtype != np.bool_ or support.dtype != np.bool_ or not mask.any()
            or np.any(mask & ~support) or not np.isfinite(measured[:, mask]).all()):
        raise ValueError("Invalid complex acquisition, column mask or encoding support")
    y = np.zeros_like(measured, dtype=np.complex64)
    y[:, mask] = measured[:, mask]
    zf = ifft2c(y)
    mag = np.abs(center_crop(zf, (SIDE, SIDE)))
    std = float(mag.std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Observed magnitude crop must have finite, nonzero contrast")
    return y, zf, mag, std


@torch.inference_mode()
def solve(models, measured, mask, support, seed, *, noise=0.2, strength=0.9, audit=True):
    """Return the full complex image, per-step data consistency errors and call count.

    The audit measures relative errors on acquired columns and outside the encoded
    support before rounding corrections. It includes the initial noisy state.
    """
    measured, zf, mag, std = _observed(measured, mask, support)
    device = next(models["guide"].parameters()).device
    y = torch.as_tensor(measured, device=device)
    sampled = torch.as_tensor(mask, device=device)
    valid = torch.as_tensor(support, device=device)
    missing = valid & ~sampled
    denom = torch.linalg.vector_norm(y).clamp_min(1e-12)
    trace = []

    def check(image):
        if audit:
            spectrum = _fft(image)
            trace.append(torch.stack((
                torch.linalg.vector_norm((spectrum - y) * sampled) / denom,
                torch.linalg.vector_norm(spectrum * ~valid) / denom,
            )))

    def project(image):
        return _ifft(torch.where(sampled, y, _fft(image) * valid))

    # The magnitude guide uses a centered crop. Complex sampling retains all columns.
    mean = float(mag.mean())
    x = torch.as_tensor((mag - mean) / std, device=device)
    pred = (x + models["guide"](x[None, None])[0, 0]).cpu().numpy() * std + mean
    guide = torch.as_tensor(np.maximum(pred, 0) / std, device=device)
    obs = torch.as_tensor(training_strip(zf) / std, device=device)
    baseline = _ifft(y)
    for state in trajectory(models["diffusion"], obs, missing, seed, noise=noise):
        full = baseline.clone()
        training_strip(full).add_(state * std)
        check(full)

    full = project(full)
    # Keep normalization on the same numerical path as in the training data.
    start = torch.as_tensor(training_strip(full.cpu().numpy()) / std, device=device)
    for image in correction_steps(obs, start, guide, missing, net=models["calibration"],
                                  strength=strength, training=False):
        training_strip(full).copy_(image * std)
        check(full)
    result = project(full).cpu().numpy()
    return result, torch.stack(trace).cpu().tolist() if trace else [], 10
