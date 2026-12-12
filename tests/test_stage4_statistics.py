"""Проверки интервалов и парных разностей для фиксированных порогов."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_stage4_statistics import (OUTPUT, bootstrap, bounds, check_totals, main,
                                       page_weights, paired_differences)
from evaluate_stage3_test import load_test_scores


class TestPageBootstrap(unittest.TestCase):
    def test_seed_and_number_of_pages(self):
        weights = page_weights(7, repeats=50, seed=5)
        np.testing.assert_array_equal(weights, page_weights(7, repeats=50, seed=5))
        self.assertEqual(weights.shape, (50, 7))
        self.assertTrue((weights.sum(axis=1) == 7).all())
        self.assertTrue((weights > 1).any())

    def test_unequal_pages_use_ratio_of_totals(self):
        # A содержит одну ошибку, B два правильных ответа и один отказ.
        rows = pd.DataFrame(dict(page_key=["A", "B", "B", "B"],
                                 accepted=[1, 1, 1, 0], error=[1, 0, 0, 0]))
        weights = np.array([[2, 0], [0, 2], [1, 1]])
        c, r = bootstrap(rows, ["A", "B"], weights)
        np.testing.assert_allclose(c, [1, 2/3, 3/4])
        np.testing.assert_allclose(r, [1, 0, 1/3])

    def test_no_class_and_no_answers_are_distinct(self):
        rows = pd.DataFrame(dict(page_key=["A", "B"], accepted=[1, 0], error=[1, 0]))
        weights = np.array([[1, 1, 1], [0, 2, 1], [0, 0, 3]])
        c, r = bootstrap(rows, ["A", "B", "C"], weights)
        np.testing.assert_allclose(c, [.5, 0, np.nan])
        np.testing.assert_allclose(r, [1, np.nan, np.nan])
        np.testing.assert_allclose(bounds(r), [1, 1])
        self.assertTrue(np.isnan(bounds(r[1:])).all())

    def test_row_order_does_not_change_intervals(self):
        rows = pd.DataFrame(dict(page_key=["A", "A", "B"], accepted=[1, 1, 0], error=[1, 0, 0]))
        weights = page_weights(2, 100)
        one = bootstrap(rows, ["A", "B"], weights)
        two = bootstrap(rows.iloc[::-1], ["A", "B"], weights)
        np.testing.assert_allclose(one, two)

    def test_pair_only_draws_with_both_risks_defined(self):
        base = (dict(coverage=.5, risk=.2), np.array([.5, 1, 0]), np.array([.2, .4, np.nan]))
        other = (dict(coverage=.4, risk=.1), np.array([.4, 0, 1]), np.array([.1, np.nan, .8]))
        c, r = paired_differences("text", {"lr_margin": base, "lr_margin_agreement": other})
        self.assertEqual(c["valid_draws"], 3)
        self.assertEqual(r["valid_draws"], 1)
        np.testing.assert_allclose([r["low"], r["high"]], [-.1, -.1])

    def test_output_is_protected(self):
        with self.assertRaises(FileExistsError):
            main(OUTPUT)


class TestFinalStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(OUTPUT / "intervals.csv")
        cls.diff = pd.read_csv(OUTPUT / "paired_differences.csv")

    def test_reproduce_all_test_and_class_totals(self):
        self.assertEqual(len(self.metrics), 632)
        check_totals(self.metrics)

    def test_fallback_has_no_risk_interval(self):
        empty = self.metrics[self.metrics.accepted == 0]
        self.assertFalse(empty.empty)
        self.assertTrue((empty[["coverage", "coverage_low", "coverage_high"]] == 0).all().all())
        self.assertTrue(empty[["risk", "risk_low", "risk_high"]].isna().all().all())
        self.assertTrue((empty.valid_risk_draws == 0).all())

    def test_interval_limits(self):
        positive = self.metrics[self.metrics.accepted > 0]
        for metric in ("risk", "coverage"):
            low, high = positive[metric + "_low"], positive[metric + "_high"]
            self.assertTrue(((0 <= low) & (low <= high) & (high <= 1)).all())

    def test_both_formats_have_the_same_threshold(self):
        totals = self.metrics[self.metrics.label == "ALL"]
        keys = ["checker", "target", "method"]
        saved = totals[totals.threshold.notna()]
        self.assertEqual(len(saved), 16)
        self.assertTrue((saved.groupby(keys).layout.nunique() == 2).all())
        self.assertTrue((saved.groupby(keys).threshold.nunique() == 1).all())

    def test_paired_point_estimates(self):
        self.assertEqual(len(self.diff), 4)
        for row in self.diff.itertuples():
            m = self.metrics
            part = m[(m.layout == row.layout) & (m.checker == row.checker) & (m.target == row.target)
                     & (m.label == "ALL")].set_index("method")
            self.assertAlmostEqual(row.difference, part.at[row.method, row.metric] -
                                   part.at[row.reference, row.metric])
            self.assertEqual(row.valid_draws, 10000)

    def test_bounds_by_directly_sampling_pages(self):
        # Суммируем выбранные страницы напрямую, без матрицы кратностей из рабочего кода.
        scores, selection, _ = load_test_scores()
        inputs = pd.read_json(ROOT / "data/stage3/test_inputs.jsonl", lines=True)
        scores = scores.merge(inputs[["unique_id", "page_key"]], on="unique_id", validate="many_to_one")
        thresholds = {s["method"]: s["threshold"] for s in selection["selected"]
                      if s["checker"] == "betting" and s["target"] == .30}
        draws = np.random.default_rng(43).integers(0, 200, (10000, 200))
        for layout, frame in scores.groupby("layout"):
            samples = {}
            for method in ["lr_margin", "lr_margin_agreement"]:
                accept = frame[method] >= thresholds[method]
                counts = frame.assign(n=1, a=accept, e=accept & ~frame.correct)
                pages = counts.groupby("page_key")[["n", "a", "e"]].sum()
                n, a, e = pages.to_numpy()[draws].sum(axis=1).T
                samples[method] = {"coverage": a/n, "risk": e/a}
                m = self.metrics
                row = m[(m.layout == layout) & (m.method == method) & (m.label == "ALL") &
                        (m.checker == "betting") & (m.target == .30)].iloc[0]
                for metric, values in samples[method].items():
                    expected = np.percentile(values, [2.5, 97.5])
                    np.testing.assert_allclose([row[metric+"_low"], row[metric+"_high"]], expected)
            for row in self.diff[self.diff.layout == layout].itertuples():
                delta = samples[row.method][row.metric] - samples[row.reference][row.metric]
                np.testing.assert_allclose([row.low, row.high], np.percentile(delta, [2.5, 97.5]))


if __name__ == "__main__":
    unittest.main()
