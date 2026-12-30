"""Make an acquisition with no patient data and visualize errors on fine line pairs."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .data import cartesian_mask
from .operators import SIDE, dc_residual, fft2c, ifft2c


def simulate():
    """A resolution target with low-contrast discs and progressively finer line pairs."""
    y, x = np.mgrid[:SIDE, :SIDE] - SIDE // 2
    radius = np.hypot(x, y)
    image = np.zeros_like(radius)
    image[radius < 145] = .8
    image[radius < 138] = .23
    for col, width in enumerate((6, 4, 3, 2, 1)):
        dx = x - (col - 2) * 43
        window = (abs(dx) < 18) & (abs(y + 36) < 31)
        image[window] = .14 + .72 * ((dx[window] // width) % 2)
        for row in range(3):
            disc = np.hypot(dx, y - 21 - row * 33) < 13 - col * 2
            image[disc] = .75 - row * .2
    target = (image * np.exp(1j * (.014 * x + .00005 * y**2))).astype(np.complex64)
    mask, support, _ = cartesian_mask(SIDE, (0, SIDE), 4, 13)
    measured = fft2c(target) * mask
    scale = np.quantile(np.abs(ifft2c(measured)), .99).astype(np.float32)
    return np.abs(target) / scale, dict(measured=measured / scale, mask=mask, support=support)


def plot(reference, measured, result, path):
    panels = [("Reference", reference), ("Zero-filled", np.abs(ifft2c(measured)))]
    if result is not None:
        panels += [("Final model", np.abs(result)), ("Absolute error", np.abs(np.abs(result) - reference))]
    fig = Figure(figsize=(3.25 * len(panels), 4.65), facecolor="white")
    fig.subplots_adjust(left=.025, right=.975, top=.86, bottom=.09, hspace=.07, wspace=.05)
    axes = fig.subplots(2, len(panels), height_ratios=[1, .34])
    for (title, values), (ax, zoom) in zip(panels, axes.T):
        ax.set_title(title, loc="left", size=12, weight="bold", color="#132f46")
        for axis, data in [(ax, values), (zoom, values[92:156, 64:256])]:
            axis.imshow(data, vmin=0, vmax=reference.max(), cmap="gray", interpolation="nearest")
            axis.set_axis_off()
        ax.add_patch(Rectangle((63.5, 91.5), 192, 64, fill=False, edgecolor="#35d5c4", linewidth=1.1))
    fig.text(.03, .025, "Synthetic resolution target    /    4× undersampling    /    Matched intensity scales",
             color="#51687b", size=10)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for the NPZ and figure")
    parser.add_argument("--result", type=Path, help="Optional inference output for this target")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference, observation = simulate()
    result = None
    if args.result:
        with np.load(args.result, allow_pickle=False) as bundle:
            result = bundle["reconstruction"]
        if (result.shape != reference.shape or not np.isfinite(result).all()
                or dc_residual(result, observation["measured"], observation["mask"]) > 2e-5):
            raise ValueError("Result does not match the simulated acquisition")
    else:
        with (args.output / "observed.npz").open("xb") as stream:
            np.savez_compressed(stream, **observation)
    plot(reference, observation["measured"], result, args.output / "phantom.png")


if __name__ == "__main__":
    main()
