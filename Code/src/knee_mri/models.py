"""Single-coil conditional diffusion in the unobserved Fourier subspace."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .fastmri_unet.unet import Unet
from .operators import file_hash


# Angles specify the signal/noise mixing coefficients (cos theta, sin theta).
ANGLES = (90, 75, 60, 45, 30, 15, 0)
NOISE_STD = 0.55  # per component, in units of observed crop magnitude SD


def missing_only(x, missing):
    """M is constant along the readout, so F^-1 M F reduces to one FFT along columns."""
    spectrum = torch.fft.fft(x, dim=-1)
    return torch.fft.ifft(spectrum * torch.fft.ifftshift(missing, dim=-1), dim=-1)


def coefficients(degrees):
    if degrees == 90:
        return 0., NOISE_STD
    theta = math.radians(degrees)
    return math.cos(theta), NOISE_STD * math.sin(theta)


def corrupt(truth, zf, missing, degrees, generator):
    """Forward training distribution of the missing residual. Never used with test truth."""
    a, b = coefficients(degrees)
    eps = torch.randn((*zf.shape, 2), device=zf.device, generator=generator)
    return missing_only(a * (truth - zf) + b * torch.view_as_complex(eps), missing)


def ddim_step(noisy, clean, degrees, following):
    """DDIM-style transport from one noise level to the next, predicting r0."""
    a, b = coefficients(degrees)
    next_a, next_b = coefficients(following)
    if not 0 <= following < degrees <= 90:
        raise ValueError("Angles must decrease to zero")
    return next_a * clean + (next_b / b) * (noisy - a * clean)


def initial_network(inputs, outputs):
    net = Unet(inputs, outputs, chans=16, num_pool_layers=3)
    head = net.up_conv[-1][-1]
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return net


class ConditionalDenoiser(nn.Module):
    """Shared x0 predictor. The raw k-space measurements stay outside the network."""

    def __init__(self):
        super().__init__()
        self.net = initial_network(8, 2)

    def forward(self, zf, residual, degrees, missing):
        # zf and residual are complex 2D images in observed standard deviations.
        mag = zf.abs()
        phase = zf / mag.clamp_min(1e-6)
        local = residual * phase.conj()
        centered = mag - mag.mean()
        smooth = F.avg_pool2d(torch.stack((zf.real, zf.imag)), 3, stride=1, padding=1)
        detail = mag - torch.linalg.vector_norm(smooth, dim=0)
        features = torch.stack((
            centered, zf.real, zf.imag, local.real, local.imag,
            (zf + residual).abs() - mag, (degrees / 90.) * centered, detail
        ))
        out = self.net(features[None])[0]
        # Express one correction along and one across the observed local phase.
        proposal = torch.complex(out[0], out[1]) * phase
        return missing_only(proposal, missing)


def magnitude_prediction(net, magnitude):
    mean = magnitude.mean()
    x = (magnitude - mean)[None, None]
    return magnitude + net(x)[0, 0]


def fidelity(prediction, target, peak):
    """Magnitude L1 plus 7x7 SSIM (same scale and valid windows as evaluation)."""
    p, t = prediction, target
    fields = torch.stack((p, t, p*p, t*t, p*t))
    mu, nu, p2, t2, pt = F.avg_pool2d(fields, 7, stride=1)
    c1, c2 = (0.01 * peak)**2, (0.03 * peak)**2
    luminance = (2 * mu * nu + c1) / (mu.square() + nu.square() + c1)
    structure = (2 * (pt - mu*nu) * (49/48) + c2) / (
        (p2 + t2 - mu.square() - nu.square()) * (49/48) + c2)
    return (p - t).abs().mean() + 0.5 * (1 - (luminance * structure).mean())


class Calibration(nn.Module):
    """Shared small correction network, zero-initialized output preserves analytic guidance."""
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, dilation in ((8, 1), (24, 2), (24, 3), (24, 1)):
            layers += [nn.Conv2d(inputs, 24, 3, padding=dilation, dilation=dilation), nn.SiLU()]
        layers += [nn.Conv2d(24, 2, 1)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)

    def forward(self, zf, image, guide, progress):
        mag = image.abs()
        phase = image / mag.clamp_min(1e-6)
        observed = zf * phase.conj()
        difference = guide - mag
        local = F.avg_pool2d(mag[None], 3, stride=1, padding=1)[0]
        x = torch.stack((mag, guide, zf.abs(), observed.real - mag, observed.imag,
                         difference, mag-local, (1-progress)*difference))
        return self.net(x[None])[0]


def make_network(kind):
    """Build one component of the hybrid reconstruction model."""
    if kind == "unet":
        return initial_network(1, 1)
    if kind == "diffusion":
        return ConditionalDenoiser()
    if kind == "calibration":
        return Calibration()
    raise ValueError(f"Unknown model component: {kind}")


def load_checkpoint(directory, device):
    """Verify the checkpoint against its training record before loading parameters."""
    directory = Path(directory)
    protocol = directory / "protocol.json"
    spec = json.loads(protocol.read_text(encoding="utf-8"))
    receipt = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    path = directory / "model.pt"
    digest = file_hash(protocol)
    if receipt["protocol"] != digest or receipt["checkpoint_sha256"] != file_hash(path):
        raise ValueError(f"Training record mismatch in {directory}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["protocol"] != digest:
        raise ValueError(f"Checkpoint protocol mismatch in {directory}")
    kind = "calibration" if "parents" in spec else spec["kind"]
    model = make_network(kind)
    model.load_state_dict(checkpoint["state"], strict=True)
    return model.to(device).eval()


def load_models(root, device):
    """Check that calibration used exactly the guide and denoiser supplied here."""
    root = Path(root)
    paths = {"diffusion": root / "refined_s13", "guide": root / "unet_long_s13",
             "calibration": root / "calibration_s13"}
    protocol = paths["calibration"] / "protocol.json"
    spec = json.loads(protocol.read_text(encoding="utf-8"))
    hashes = {name: file_hash(path / "model.pt") for name, path in paths.items()}
    if spec["parents"] != {key: hashes[key] for key in ("diffusion", "guide")}:
        raise ValueError("Calibration was trained with different model weights")
    return {key: load_checkpoint(path, device) for key, path in paths.items()}, hashes
