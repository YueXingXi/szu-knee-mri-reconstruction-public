import tempfile
import unittest
from pathlib import Path

from knee_mri.evaluate import METRICS, summarize, write_csv
from knee_mri.figures import ABLATIONS, read_table, render


def score(group, volume, sample, value, method="final"):
    return dict(group=group, volume=volume, sample=sample, method=method,
                contrast="PD" if volume == 1 else "PD-FS", **dict.fromkeys(METRICS, value))


class EvaluationTests(unittest.TestCase):
    def test_nested_means(self):
        rows = [score(1, 1, 1, .2), score(1, 1, 2, .6), score(1, 2, 1, .8), score(2, 1, 1, .9)]
        summary, paired, tail = summarize(rows)
        self.assertAlmostEqual(summary[0]["ssim"], ((.4 + .8) / 2 + .9) / 2)
        self.assertEqual(summary[0]["patients"], 2)
        self.assertEqual(paired, [])
        self.assertEqual(tail[0]["tail_ssim"], .2)
        self.assertAlmostEqual(tail[0]["mean_ssim"], .625)

    def test_paired_tail_and_invalid_inputs(self):
        rows = [score(1, 1, 1, .5), score(1, 1, 2, .9),
                score(1, 1, 1, .8, "zf"), score(1, 1, 2, .4, "zf")]
        _, paired, tail = summarize(rows)
        self.assertAlmostEqual(paired[0]["delta"], .1)
        self.assertEqual(tail[0]["final_lower"], 1)
        self.assertEqual(tail[0]["tail_ssim"], .8)  # Matched to the worst final slice.
        for bad in (rows[:-1], rows + rows[:1], [score(1, 1, 1, float("nan"))]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_published_tables_and_plots(self):
        root = Path(__file__).resolve().parents[1] / "results" / "published"
        summary = read_table(root / "summary.csv")
        means = {(r["stratum"], r["method"]): r for r in summary}
        self.assertEqual(len(means), 15)
        self.assertEqual(means["all", "final"]["patients"], "19")
        for row in read_table(root / "contrasts.csv"):
            s, metric = row["stratum"], row["metric"]
            delta = float(means[s, "final"][metric]) - float(means[s, row["comparator"]][metric])
            self.assertAlmostEqual(delta, float(row["delta"]))
        ablations = read_table(root / "ablation.csv")
        self.assertEqual({(r["comparator"], r["metric"]) for r in ablations},
                         {(name, m) for name in ABLATIONS for m in METRICS})
        for row in ablations:
            self.assertLessEqual(float(row["low"]), float(row["high"]))
        with tempfile.TemporaryDirectory() as folder:
            render(root / "summary.csv", Path(folder))
            for name in ("comparison.png", "failures.png", "ablation.png", "sequence_effects.png"):
                self.assertTrue((Path(folder) / name).is_file())

    def test_single_model_render_uses_only_local_scores(self):
        summary, _, tail = summarize([score(1, 1, 1, .5), score(1, 2, 1, .6)])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_csv(root / "summary.csv", summary)
            write_csv(root / "failures.csv", tail)
            render(root / "summary.csv", root)
            self.assertEqual({p.name for p in root.glob("*.png")}, {"comparison.png", "failures.png"})
