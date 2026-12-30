"""Reconstruct one complex acquisition from an NPZ containing measured, mask and support."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import code_dir
from .models import load_models
from .operators import SIDE, center_crop, dc_residual
from .pipeline import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=code_dir() / "weights")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output NPZ file")
    parser.add_argument("--seed", type=int, default=13, help="Effective per-slice noise seed")
    parser.add_argument("--noise", type=float, default=0.2, help="Initial noise multiplier")
    parser.add_argument("--strength", type=float, default=0.9, help="Final Haar detail boost")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as bundle:
        measured, mask, support = (bundle[key] for key in ("measured", "mask", "support"))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models, hashes = load_models(args.weights, torch.device(args.device))
    result, trace, calls = solve(models, measured, mask, support, args.seed,
                                 noise=args.noise, strength=args.strength)
    dc = dc_residual(result, measured, mask)
    if (not np.isfinite(result).all() or not np.isfinite(trace).all()
            or not np.isfinite(dc) or max(dc, np.max(trace)) > 2e-5):
        raise ValueError("Nonfinite prediction or physical consistency check failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream, reconstruction=result, magnitude=np.abs(center_crop(result, (SIDE, SIDE))),
            residuals=trace, seed=args.seed, noise=args.noise, strength=args.strength,
            weights=json.dumps(hashes),
        )
    print(f"{calls} network calls, output DC {dc:.3g}, maximum step DC {np.max(np.array(trace)[:, 0]):.3g}")


if __name__ == "__main__":
    main()
