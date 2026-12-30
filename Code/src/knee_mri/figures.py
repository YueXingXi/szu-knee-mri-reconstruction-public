"""Build the report figures from published aggregate tables, without MRI files."""

import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import code_dir


LABELS = {
    "zf": "Zero-filled",
    "dds": "DDS",
    "unet1200": "U-Net  ·  1,200 steps",
    "unet4800": "U-Net  ·  4,800 steps",
    "final": "Final model",
}
INK, MUTED, TEAL, RUST = "#132f46", "#51687b", "#00756f", "#ad432b"
ABLATIONS = {
    "diffusion_only": "Diffusion only",
    "no_diffusion": "No diffusion",
    "no_calibration": "No calibration network",
    "no_gate": "No Haar schedule",
}
SEQUENCES = {"all": "Overall", "PD": "PD", "PD-FS": "PD-FS"}


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def comparison(rows, path):
    """Separate scales keep differences in the four metrics visible."""
    means = [r for r in rows if r["stratum"] == "all"]
    single = len(means) == 1
    display = rows if single else means
    labels = [r["stratum"] if single else LABELS[r["method"]] for r in display]
    count = len(display)
    fig = Figure(figsize=(12.8, 2.1 + .55 * count))
    fig.text(.035, .875, "Knee MRI reconstruction at 4×", size=19, weight="bold", color=INK)
    subtitle = "Final model by sequence" if single else "Internal comparison"
    fig.text(.035, .792, f"{subtitle}   /   Patients = {means[0]['patients']}   /   Equal patient weights",
             size=11, color=MUTED)
    fig.subplots_adjust(left=.20, right=.93, top=.64, bottom=.13, wspace=.79)
    for col, (ax, metric, title) in enumerate(zip(fig.subplots(1, 4),
            ("ssim", "psnr", "nmse", "hfen"), ("SSIM ↑", "PSNR ↑  (dB)", "NMSE ↓", "HFEN ↓"))):
        ax.set_title(title, loc="left", size=11, pad=10, color=INK, weight="bold")
        values = [float(r[metric]) for r in display]
        ax.set_ylim(count - .5, -.5)
        ax.margins(x=.08)
        ax.set_yticks(range(count), labels if col == 0 else [])
        ax.tick_params(axis="both", length=0, pad=7, labelcolor=MUTED)
        ax.tick_params(axis="x", labelsize=8)
        ax.locator_params(axis="x", nbins=3)
        ax.spines[:].set_visible(False)
        for i, value in enumerate(values):
            color = TEAL if i == (0 if single else count - 1) else MUTED
            ax.axhline(i, color="#dce5e9", linewidth=1.4, zorder=0)
            ax.scatter(value, i, s=62, color=color, zorder=1)
            ax.text(1.06, i, f"{value:.3f}" if metric == "psnr" else f"{value:.5f}",
                    va="center", transform=ax.get_yaxis_transform(), size=10, weight="bold", color=color)
    fig.savefig(path, dpi=150)


def failures(rows, path):
    """Use the same set of difficult slices for every comparator."""
    n, k = rows[0]["slices"], rows[0]["tail_size"]
    fig = Figure(figsize=(12.8, max(3.9, 2.4 + .56 * len(rows))))
    fig.text(.035, .875, "Where reconstruction is difficult", size=19, weight="bold", color=INK)
    fig.text(.035, .79, f"Slice means   /   Ranked by final model SSIM   /   Lowest scores selected: {k} of {n}",
             size=11, color=MUTED)
    width = .50 if len(rows) > 1 else .70
    ax = fig.add_axes([.20, .16, width, .48])
    ax.set_yticks(range(len(rows)), [LABELS[r["method"]] for r in rows])
    ax.set_ylim(len(rows) - .5, -.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=9, labelcolor=MUTED)
    ax.grid(axis="x", color="#edf1f2")
    ax.margins(x=.15)
    for i, row in enumerate(rows):
        low, mean = float(row["tail_ssim"]), float(row["mean_ssim"])
        ax.plot([low, mean], [i, i], color="#d3dee4", linewidth=2)
        ax.scatter([low, mean], [i, i], color=[RUST, TEAL], s=57, zorder=3)
        for x, offset, color in ((low, -8, RUST), (mean, 8, TEAL)):
            ax.annotate(f"{x:.3f}", (x, i), xytext=(offset, 0), textcoords="offset points",
                        va="center", ha="right" if offset < 0 else "left", color=color, weight="bold")
        if row["method"] != "final":
            ax.text(1.30, i, f"{row['final_lower']} / {n}", transform=ax.get_yaxis_transform(),
                    va="center", ha="center", color=INK, size=11)
    fig.text(.20, .677, "Lowest group SSIM", color=RUST, weight="bold")
    fig.text(.20 + width, .677, "All slices SSIM", color=TEAL, weight="bold", ha="right")
    if len(rows) > 1:
        fig.text(.85, .677, "Final SSIM below comparator", color=INK, weight="bold", ha="center")
    fig.savefig(path, dpi=150)


def paired_effects(rows, path, *, ablation):
    """Forest plots use signed, untransformed differences and patient-paired intervals."""
    if ablation:
        title = "Ablation of reconstruction components"
        baseline = "the variant in each row"
        labels, key = ABLATIONS, "comparator"
        subset = [r for r in rows if r["stratum"] == "all"]
    else:
        title = "Reconstruction differences by MRI sequence"
        baseline = "U-Net trained for 4,800 steps"
        labels, key = SEQUENCES, "stratum"
        subset = [r for r in rows if r["comparator"] == "unet4800"]
    if not subset:
        return
    data = {(r[key], r["metric"]): r for r in subset}
    if len(data) != len(subset) or any(r["method"] != "final" for r in subset):
        raise ValueError("Expected one final-model contrast per row and metric")
    names = [name for name in labels if (name, "ssim") in data]
    count = len(names)
    fig = Figure(figsize=(12.8, 5.6 + .58 * count))
    fig.text(.035, .923, title, size=19, weight="bold", color=INK)
    fig.text(.035, .868, f"Final model minus {baseline}   /   95% paired bootstrap intervals",
             size=11, color=MUTED)
    fig.subplots_adjust(left=.207, right=.86, top=.765, bottom=.151, wspace=.56, hspace=.74)
    metrics = (("ssim", "SSIM", 5), ("hfen", "HFEN", 5),
               ("psnr", "PSNR (dB)", 4), ("nmse", "NMSE", 6))
    for panel, (metric, label, digits) in zip(fig.subplots(2, 2).flat, metrics):
        higher = metric in ("ssim", "psnr")
        direction = "higher is better" if higher else "lower is better"
        panel.set_title(f"Δ {label}   ·   {direction}", loc="left", pad=12,
                        size=11, color=INK, weight="bold")
        panel.spines[:].set_visible(False)
        panel.set_ylim(count - .5, -.5)
        ticks = [f"{labels[n]}  (n={data[n, metric]['patients']})" for n in names]
        panel.set_yticks(range(count), ticks if panel.get_subplotspec().is_first_col() else [])
        panel.tick_params(length=0, pad=8, labelcolor=MUTED)
        panel.tick_params(axis="x", labelsize=9)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=4))
        panel.axvline(0, color=MUTED, linewidth=1.2, linestyle=(0, (3, 3)), zorder=1)
        panel.margins(x=.09)
        for i, name in enumerate(names):
            row = data[name, metric]
            low, delta, high = (float(row[k]) for k in ("low", "delta", "high"))
            color = MUTED if low <= 0 <= high else (TEAL if (delta > 0) == higher else RUST)
            panel.axhline(i, color="#e5ecef", linewidth=1, zorder=0)
            panel.plot([low, high], [i, i], color=color, linewidth=2, marker="|", markersize=8)
            panel.scatter(delta, i, color=color, s=58, edgecolor="white", linewidth=.9, zorder=3)
            panel.text(1.045, i, f"{delta:+.{digits}f}", transform=panel.get_yaxis_transform(),
                       va="center", color=color, weight="bold", size=10)
    fig.text(.035, .05, "Interval favors final model", color=TEAL, weight="bold")
    fig.text(.315, .05, "Interval includes zero", color=MUTED, weight="bold")
    fig.text(.56, .05, "Interval favors comparator", color=RUST, weight="bold")
    fig.text(.965, .05, "n = patients", color=MUTED, ha="right")
    fig.savefig(path, dpi=160)


def render(summary, output):
    output.mkdir(parents=True, exist_ok=True)
    comparison(read_table(summary), output / "comparison.png")
    tail = summary.with_name("failures.csv")
    if tail.exists():
        failures(read_table(tail), output / "failures.png")
    for source, target in [("ablation.csv", "ablation.png"), ("contrasts.csv", "sequence_effects.png")]:
        table = summary.with_name(source)
        if table.exists():
            paired_effects(read_table(table), output / target, ablation=source == "ablation.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = code_dir()
    parser.add_argument("--input", type=Path, default=base / "results/published/summary.csv")
    parser.add_argument("--output", type=Path, default=base / "runs/summary")
    args = parser.parse_args()
    render(args.input, args.output)


if __name__ == "__main__":
    main()
