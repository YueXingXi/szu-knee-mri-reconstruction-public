"""Score the final reconstruction on the internal fastMRI test split."""

import argparse
import csv
from collections import defaultdict
from math import ceil
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from .data import DEFAULT_SEED, load_slice, volumes_for, write_json
from .figures import LABELS, render
from .metrics import evaluate, reconstruction_magnitude
from .models import load_models
from .operators import ifft2c
from .pipeline import noise_seed, solve


METRICS = ("ssim", "psnr", "nmse", "hfen")
FRACTIONS = (.25, .5, .75)
CONTRAST = {"CORPD_FBK": "PD", "CORPDFS_FBK": "PD-FS"}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    """Check paired scores, then weight slices within scans and scans within patients."""
    scans, slices, contrasts = defaultdict(list), defaultdict(dict), {}
    methods = [m for m in LABELS if any(r["method"] == m for r in rows)]
    if "final" not in methods:
        raise ValueError("Missing final-model scores")
    for row in rows:
        group, volume, sample = (int(row[k]) for k in ("group", "volume", "sample"))
        method, contrast = row["method"], row["contrast"]
        if contrasts.setdefault((group, volume), contrast) != contrast:
            raise ValueError("Inconsistent acquisition within a volume")
        matched = slices[group, volume, sample]
        values = np.array([float(row[k]) for k in METRICS])
        if method in matched or not np.isfinite(values).all():
            raise ValueError("Duplicate or nonfinite slice scores")
        matched[method] = values[0]
        scans[group, volume, method].append(values)
    if any(set(s) != set(methods) for s in slices.values()):
        raise ValueError("Methods must share the same slices")

    patients = defaultdict(list)
    for (group, volume, method), scores in scans.items():
        for label in ("all", contrasts[group, volume]):
            patients[label, group, method].append(np.mean(scores, axis=0))
    summary, paired = [], []
    for label in ["all", *sorted(set(contrasts.values()))]:
        groups = sorted({g for s, g, m in patients if s == label})
        values = {}
        for method in methods:
            matrix = np.array([np.mean(patients[label, g, method], axis=0) for g in groups])
            values[method] = matrix
            summary.append(dict(stratum=label, method=method, patients=len(groups),
                                **dict(zip(METRICS, matrix.mean(axis=0)))))
        # Paired percentile intervals for historical comparisons.
        for comparator in methods[:-1]:
            delta = values["final"] - values[comparator]
            draws = np.random.default_rng(13).integers(len(groups), size=(5000, len(groups)))
            bounds = np.quantile(delta[draws].mean(axis=1), [.025, .975], axis=0)
            for i, metric in enumerate(METRICS):
                paired.append(dict(stratum=label, method="final", comparator=comparator, metric=metric,
                                   patients=len(groups), delta=delta[:, i].mean(),
                                   low=bounds[0, i], high=bounds[1, i]))

    ranked = sorted(slices.values(), key=lambda s: s["final"])
    k = ceil(len(ranked) / 10)
    failures = [dict(method=m, slices=len(ranked), tail_size=k,
                     mean_ssim=np.mean([s[m] for s in ranked]),
                     tail_ssim=np.mean([s[m] for s in ranked[:k]]),
                     final_lower=sum(s["final"] < s[m] for s in ranked) if m != "final" else "")
                for m in methods]
    return summary, paired, failures


def save_report(rows, output):
    summary, paired, failures = summarize(rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "failures.csv", failures)
    if paired:
        write_csv(output / "contrasts.csv", paired)
    render(output / "summary.csv", output)
    final = next(row for row in summary if row["method"] == "final" and row["stratum"] == "all")
    print("Patient means", *(f"{k}={final[k]:.6f}" for k in METRICS))


def save_worst(path, ssim, sample, result):
    """Save the lowest-SSIM case locally with a common intensity scale."""
    ref = sample.reference
    initial = reconstruction_magnitude(ifft2c(sample.measured), sample)
    final = reconstruction_magnitude(result, sample)
    fig = Figure(figsize=(12, 3.6), layout="constrained")
    fig.suptitle(f"Lowest SSIM in this run  /  {ssim:.4f}  /  {CONTRAST[sample.volume.acquisition]}")
    panels = [("Zero-filled", initial), ("Final model", final), ("ESC reference", ref),
              ("Absolute error × 4", 4 * np.abs(final - ref))]
    for ax, (title, array) in zip(fig.subplots(1, 4), panels):
        ax.set_title(title)
        ax.imshow(array, cmap="gray", vmin=0, vmax=sample.reference_max)
        ax.set_axis_off()
    fig.savefig(path, dpi=140)


def run(data, weights, output, device, limit=None):
    if output.exists():
        raise FileExistsError(f"Use a new evaluation directory: {output}")
    volumes = volumes_for(data, "test")
    groups = sorted({v.patient_group for v in volumes})
    cases = [(v, i, int((v.n_slices - 1) * f)) for v in volumes for i, f in enumerate(FRACTIONS, 1)]
    if limit is not None and not 1 <= limit <= len(cases):
        raise ValueError(f"--limit must be between 1 and {len(cases)}")
    cases = cases[:limit]
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models, hashes = load_models(weights, device)
    output.mkdir(parents=True)
    write_json(output / "protocol.json", dict(weights=hashes, mask_seed=DEFAULT_SEED, seed=13,
               acceleration=4, fractions=FRACTIONS, slices=len(cases), torch=str(torch.__version__),
               device=str(device)))
    rows, worst = [], None
    for n, (v, ordinal, index) in enumerate(cases, 1):
        sample = load_slice(data, v, index)
        image, trace, calls = solve(models, sample.measured, sample.mask, sample.support,
                                    noise_seed(v.filename, index))
        scores = evaluate(image, sample)
        if (len(trace) != calls or not np.isfinite(trace).all() or np.max(trace) > 2e-5
                or not 0 <= scores["dc_residual"] < 2e-5):
            raise ValueError("Measurement consistency failed")
        patient_volumes = [w for w in volumes if w.patient_group == v.patient_group]
        rows.append(dict(group=groups.index(v.patient_group) + 1, volume=patient_volumes.index(v) + 1,
                         sample=ordinal, contrast=CONTRAST[v.acquisition], method="final", **scores))
        if worst is None or scores["ssim"] < worst[0]:
            worst = scores["ssim"], sample, image
        if n == 1 or n % 10 == 0:
            print(f"Scored {n}/{len(cases)}", flush=True)
    write_csv(output / "scores.csv", rows)
    save_report(rows, output)
    save_worst(output / "worst_slice.png", *worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, help="Score only the first N slices for a smoke test")
    args = parser.parse_args()
    run(args.data, args.weights, args.output, torch.device(args.device), args.limit)


if __name__ == "__main__":
    main()
