import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate_stage3_test as evaluation
from compare_stage4_methods import agreement_model, comparison, ece10, paired_analysis
from stage3_scores import ROOT, METHODS


class MethodComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores, selection, _ = evaluation.load_test_scores()
        cls.thresholds = {row["method"]: row["threshold"] for row in selection["selected"]
                          if row["checker"] == "betting" and row["target"] == .3
                          and row["threshold"] is not None}
        cls.saved = ROOT / "results/stage4_methods"

    def test_ece_bins_and_validation(self):
        # Zero and 0.1 are in one bin, 1 belongs to the last.
        self.assertAlmostEqual(ece10([0, .1, 1], [1, 0, 0]), (abs(1 - .1) + 1) / 3)
        for p in ([], [np.nan], [-.1], [1.01]):
            with self.assertRaises(ValueError):
                ece10(p, [0] * len(p))

    def test_comparison(self):
        table = comparison(self.scores, ROOT / "results/stage3_final_test")
        pd.testing.assert_frame_equal(table, pd.read_csv(self.saved / "comparison.csv"), atol=1e-12, rtol=0)
        self.assertEqual(len(table), 26)
        self.assertEqual(set(table.method), set(METHODS))
        self.assertTrue(table.ece10.isna().equals(table.method.isin(["margin", "negative_entropy"])))
        self.assertTrue(table.risk.isna().equals(table.accepted.eq(0)))
        for row in table.itertuples():
            data = self.scores[self.scores.layout == row.layout]
            t = self.thresholds.get(row.method, np.inf)
            accepted = data[row.method] >= t
            self.assertEqual(row.accepted, accepted.sum())
            self.assertEqual(row.errors, (accepted & ~data.correct).sum())
            if pd.notna(row.ece10):
                bins = pd.cut(data[row.method], np.linspace(0, 1, 11), include_lowest=True)
                gap = (data[row.method] - data.correct.astype(float)).groupby(bins, observed=True).sum()
                self.assertAlmostEqual(row.ece10, gap.abs().sum() / len(data))

    def test_agreement_in_original_units(self):
        params = json.loads((ROOT / "results/stage3/fit_parameters.json").read_text())
        model = agreement_model(params, self.thresholds["lr_margin_agreement"])
        same = self.scores.groupby("unique_id").prediction.transform("nunique").eq(1)
        z = model["intercept"] + model["margin"] * self.scores.margin + model["agreement"] * same
        np.testing.assert_allclose(expit(z), self.scores.lr_margin_agreement, atol=1e-12, rtol=0)
        for flag, key in enumerate(["margin_if_different", "margin_if_same"]):
            boundary = model["intercept"] + model["margin"] * model[key] + model["agreement"] * flag
            self.assertAlmostEqual(expit(boundary), model["threshold"])

    def test_paired_analysis_uses_ids(self):
        summary = paired_analysis(self.scores.sample(frac=1, random_state=43), self.thresholds)
        self.assertEqual(summary, json.loads((self.saved / "diagnostics.json").read_text())["test"])
        self.assertEqual(summary["different"], 77)
        self.assertEqual(summary["margin_both"], 187)
        for layout, kept in [("text", 22), ("table", 11)]:
            row = summary[layout]
            self.assertEqual(row["refutes_kept_correct"], kept)
            self.assertEqual(row["dropped_same"], row["dropped"])
            self.assertEqual(row["added"], 0)
        with self.assertRaises(ValueError):
            paired_analysis(self.scores.iloc[1:], self.thresholds)

    def test_changed_hash_blocks_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "repeat"
            with patch.object(evaluation, "load_test_scores", return_value=(None, None, {"predictions": "changed"})):
                with self.assertRaisesRegex(ValueError, "Inputs differ"):
                    evaluation.main(output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
