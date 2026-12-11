"""Проверки сохранённых результатов и новых групп; новый test не оценивается."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ltt_thresholds import file_sha256


class TestSavedOutputs(unittest.TestCase):
    def test_old_hb_results_reproduced(self):
        old = pd.read_csv(ROOT / "results/ltt/threshold_checks.csv")
        new = pd.read_csv(ROOT / "results/stage3_checks/threshold_checks.csv")
        new = new[(new.scenario == "original_cases") & (new.checker == "HB")]
        keys = ["method", "target", "threshold"]
        merged = old.merge(new, on=keys, suffixes=("_old", "_new"), validate="one_to_one")
        self.assertEqual(len(merged), 411)
        for field in ["answered", "errors", "n_groups", "total"]:
            np.testing.assert_array_equal(merged[field + "_old"], merged[field + "_new"])
        for field in ["risk", "coverage", "p_value"]:
            np.testing.assert_allclose(merged[field + "_old"], merged[field + "_new"], rtol=1e-10, atol=1e-12)

    def test_all_betting_values_independently_recomputed(self):
        checks = pd.read_csv(ROOT / "results/stage3_checks/threshold_checks.csv")
        scores = pd.read_csv(ROOT / "results/stage2_scores.csv")
        scores = scores[scores.split == "calibration"]
        frozen = json.loads((ROOT / "results/stage3_checks/selection.json").read_text())
        # Прямые произведения вместо logsumexp из рабочего кода.
        fractions = np.arange(100) / 100
        for row in checks[checks.checker == "betting"].itertuples():
            frame = scores if row.scenario == "original_cases" else scores[
                scores.case_id.isin(frozen["clean_calibration_cases"])]
            accepted = (frame[row.method] >= row.threshold).astype(int)
            counts = pd.DataFrame({"case_id": frame.case_id, "a": accepted,
                                   "e": accepted * (frame.prediction != frame.label).astype(int)}).groupby("case_id").sum()
            benefit = (row.target * counts.a.to_numpy() - counts.e.to_numpy()) / 4
            capital = np.prod(1 + fractions[:, None] / (1 - row.target) * benefit, axis=1).mean()
            self.assertAlmostEqual(row.log_e_value, float(np.log(capital)), places=9)
            self.assertAlmostEqual(row.p_value, min(1, 1 / capital), places=11)
            self.assertEqual(row.answered, int(counts.a.sum()))
            self.assertEqual(row.errors, int(counts.e.sum()))

    def test_new_groups_have_no_old_overlap_or_labels_in_inputs(self):
        directory = ROOT / "data/stage3"
        old_pages = pd.read_csv(directory / "stage2_pages.csv")
        old_data = pd.concat([pd.read_json(ROOT / "data" / name, lines=True)
                              for name in ["baseline_dev.jsonl", "baseline_test.jsonl", "stage2_splits.jsonl"]])
        old_pairs = set(zip(old_data.claim, old_data.evidence))
        parts = {}
        for split, expected in [("calibration", 500), ("test", 200)]:
            frame = pd.read_json(directory / f"{split}_inputs.jsonl", lines=True)
            self.assertNotIn("label", frame)
            self.assertEqual(frame.case_id.nunique(), expected)
            self.assertEqual(frame.page_key.nunique(), expected)
            self.assertEqual(frame.groupby("page_key").case_id.nunique().max(), 1)
            self.assertLessEqual(frame.groupby("case_id").size().max(), 4)
            self.assertFalse(frame.unique_id.duplicated().any())
            for field in ["unique_id", "case_id", "page_key"]:
                self.assertFalse(set(frame[field]) & set(old_pages[field]))
            self.assertFalse(set(zip(frame.claim, frame.evidence)) & old_pairs)
            parts[split] = frame
        for field in ["unique_id", "case_id", "page_key"]:
            self.assertFalse(set(parts["calibration"][field]) & set(parts["test"][field]))
        self.assertFalse(set(zip(parts["calibration"].claim, parts["calibration"].evidence)) &
                         set(zip(parts["test"].claim, parts["test"].evidence)))

    def test_manifest_and_selection_hashes(self):
        directory = ROOT / "data/stage3"
        manifest = json.loads((directory / "manifest.json").read_text())
        for name, expected in manifest["files_sha256"].items():
            self.assertEqual(file_sha256(directory / name), expected)
        selection = ROOT / "results/stage3_checks/selection.json"
        self.assertEqual(file_sha256(selection), selection.with_suffix(".sha256").read_text().strip())

    def test_class_counts_sum_to_totals(self):
        totals = pd.read_csv(ROOT / "results/stage3_evaluation/test_summary.csv")
        classes = pd.read_csv(ROOT / "results/stage3_evaluation/test_by_class.csv")
        keys = ["scenario", "checker", "method", "target", "correction"]
        grouped = classes.groupby(keys, dropna=False)[["total", "answered", "errors"]].sum().reset_index()
        merged = totals.merge(grouped, on=keys, suffixes=("_total", "_class"), validate="one_to_one")
        self.assertEqual(len(merged), len(totals))
        for field in ["total", "answered", "errors"]:
            np.testing.assert_array_equal(merged[field + "_total"], merged[field + "_class"])

    def test_fallback_risk_is_missing_not_zero(self):
        totals = pd.read_csv(ROOT / "results/stage3_evaluation/test_summary.csv")
        empty = totals[totals.answered == 0]
        self.assertTrue(len(empty) > 0)
        self.assertTrue(empty.risk.isna().all())
        self.assertTrue((empty.coverage == 0).all())


if __name__ == "__main__":
    unittest.main()
