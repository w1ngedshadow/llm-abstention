"""Проверки статистики, независимости частей и обработки ошибочных входов."""
import copy
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ltt_thresholds import build_plan, check_thresholds, hb_pvalue, METHODS
from evaluate_ltt import evaluate


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TestLTT(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.splits = self.root / "splits.jsonl"
        self.scores = self.root / "scores.csv"
        self.predictions = self.root / "predictions.csv"
        self.data, self.score_rows, self.pred_rows = [], [], []
        # Четыре полностью зависимых примера на группу, но 500 разных групп.
        for split, count in [("fit", 5), ("calibration", 500), ("test", 2)]:
            for case in range(count):
                for item in range(4):
                    case_id = f"{split}-{case}"
                    uid = f"{case_id}-{item}"
                    self.data.append(dict(unique_id=uid, case_id=case_id, split=split, label="SUPPORTS"))
                    self.score_rows.append(dict(unique_id=uid, method="demo", score=0.9))
                    self.pred_rows.append(dict(unique_id=uid, case_id=case_id, split=split,
                                               label="SUPPORTS", layout="text", prediction="SUPPORTS"))
        self.save()

    def save(self):
        self.splits.write_text("".join(json.dumps(r) + "\n" for r in self.data), encoding="utf-8")
        write_csv(self.scores, self.score_rows)
        write_csv(self.predictions, self.pred_rows)

    def run_check(self, plan=None):
        plan = plan or build_plan(self.scores, self.splits)
        return check_thresholds(plan, self.scores, self.splits, self.predictions)

    def test_perfect_predictor_and_empty_acceptance(self):
        checks, selected, audit = self.run_check()
        self.assertEqual(audit["n_groups"], 500)
        self.assertTrue(all(r["status"] == "certified_under_assumptions" for r in selected))
        self.assertTrue(all(r["coverage"] == 1 for r in selected))
        empty = [r for r in checks if r["threshold"] == 1]
        self.assertTrue(all(r["risk"] is None and r["p_value"] == 1 and not r["certified"] for r in empty))

    def test_all_wrong_is_not_certified(self):
        for r in self.pred_rows:
            r["prediction"] = "REFUTES"
        self.save()
        _, selected, _ = self.run_check()
        self.assertTrue(all(r["status"] == "no_certified_threshold" and r["threshold"] is None for r in selected))

    def test_counts_groups_not_rows(self):
        for r in self.pred_rows:
            if r["split"] == "calibration" and int(r["case_id"].split("-")[1]) < 100:
                r["prediction"] = "REFUTES"
        self.save()
        checks, _, _ = self.run_check()
        row = next(r for r in checks if r["threshold"] == 0 and r["target"] == 0.3)
        self.assertAlmostEqual(row["risk"], 0.2)
        self.assertAlmostEqual(row["p_value"], hb_pvalue([1] * 100 + [0] * 400, 0.3))

    def test_test_values_never_affect_results(self):
        plan = build_plan(self.scores, self.splits)
        expected = self.run_check(plan)
        test_ids = {r["unique_id"] for r in self.data if r["split"] == "test"}
        for r in self.data:
            if r["unique_id"] in test_ids:
                r["label"] = "INVALID_TEST_LABEL"
        for r in self.score_rows:
            if r["unique_id"] in test_ids:
                r["score"] = "INVALID_TEST_SCORE"
        for r in self.pred_rows:
            if r["unique_id"] in test_ids:
                r["prediction"] = "INVALID_TEST_PREDICTION"
        self.save()
        # Контрольная сумма всего входного файла меняется, но решения и p-value — нет.
        self.assertEqual(expected[:2], self.run_check(plan)[:2])

    def test_calibration_scores_do_not_set_candidates(self):
        plan = build_plan(self.scores, self.splits)
        for r in self.score_rows:
            if r["unique_id"].startswith("calibration"):
                r["score"] = 0.2
        self.save()
        self.assertEqual(plan, build_plan(self.scores, self.splits))

    def test_duplicate_missing_and_nan_scores_rejected(self):
        initial = copy.deepcopy(self.score_rows)
        for kind in ["duplicate", "missing", "nan"]:
            with self.subTest(kind=kind):
                self.score_rows = copy.deepcopy(initial)
                if kind == "duplicate":
                    self.score_rows.append(self.score_rows[0].copy())
                elif kind == "missing":
                    self.score_rows.pop(0)
                else:
                    self.score_rows[0]["score"] = float("nan")
                self.save()
                with self.assertRaises(ValueError):
                    build_plan(self.scores, self.splits)

    def test_changed_fit_invalidates_plan(self):
        plan = build_plan(self.scores, self.splits)
        self.score_rows[0]["score"] = 0.7
        self.save()
        with self.assertRaises(ValueError):
            self.run_check(plan)

    def test_group_leakage_and_size_bound_rejected(self):
        original = copy.deepcopy(self.data)
        for kind in ["leakage", "size"]:
            with self.subTest(kind=kind):
                self.data = copy.deepcopy(original)
                if kind == "leakage":
                    self.data[20]["case_id"] = self.data[0]["case_id"]
                else:
                    extra = self.data[0].copy()
                    extra["unique_id"] = "extra"
                    self.data.append(extra)
                self.save()
                with self.assertRaises(ValueError):
                    build_plan(self.scores, self.splits)

    def test_correction_includes_methods_targets_and_thresholds(self):
        self.score_rows += [{**r, "method": "second"} for r in self.score_rows]
        self.save()
        plan = build_plan(self.scores, self.splits)
        self.assertEqual(plan["hypotheses"], 2 * 3 * 3)
        _, _, audit = self.run_check(plan)
        self.assertAlmostEqual(audit["bonferroni_cutoff"], 0.05 / 18)

    def test_missing_predictions_rejected(self):
        self.pred_rows = [r for r in self.pred_rows if r["unique_id"] != "calibration-0-0"]
        self.save()
        with self.assertRaises(ValueError):
            self.run_check()

    def test_null_pvalues_exact_enumeration(self):
        # Граничная модель: независимые группы с полностью зависимыми ошибками внутри.
        n = 30
        for alpha in [0.1, 0.25, 0.3]:
            for level in [0.01, 0.05, 0.1]:
                mass = sum(binom.pmf(k, n, alpha) for k in range(n + 1)
                           if hb_pvalue([1] * k + [0] * (n - k), alpha) <= level)
                self.assertLessEqual(mass, level + 1e-12)

    def test_wide_scores_negative_entropy_and_large_margin(self):
        rows = []
        for r in self.data:
            rows.append({**r, "prediction": "SUPPORTS", "correct": True,
                         **{m: (-0.2 if m == "negative_entropy" else 20.0 if m == "margin" else 0.9)
                            for m in METHODS}})
        write_csv(self.scores, rows)
        plan = build_plan(self.scores, self.splits)
        self.assertEqual(set(plan["thresholds"]), set(METHODS))
        self.assertIn(-0.2, plan["thresholds"]["negative_entropy"])
        self.assertIn(20.0, plan["thresholds"]["margin"])
        checks, selected, _ = self.run_check(plan)
        self.assertEqual(len(selected), 18)
        self.assertTrue(all(r["status"] == "certified_under_assumptions" for r in selected))
        rows[20]["correct"] = False
        write_csv(self.scores, rows)
        with self.assertRaises(ValueError):
            self.run_check(plan)

    def test_test_evaluation_uses_frozen_threshold_even_if_test_is_bad(self):
        for r in self.pred_rows:
            if r["split"] == "test":
                r["prediction"] = "REFUTES"
        self.save()
        plan = build_plan(self.scores, self.splits)
        _, selected, audit = self.run_check(plan)
        frozen = {"plan": plan, "selected": selected, "audit": audit}
        before = copy.deepcopy(frozen)
        rows = evaluate(frozen, self.scores, self.splits, self.predictions)
        self.assertEqual(frozen, before)
        self.assertTrue(all(r["risk"] == 1 and r["coverage"] == 1 for r in rows))
        self.assertTrue(all(r["status"] == "frozen_threshold" for r in rows[:-1]))

    def test_no_certificate_means_abstain_all_not_zero_risk(self):
        for r in self.pred_rows:
            if r["split"] == "calibration":
                r["prediction"] = "REFUTES"
        self.save()
        plan = build_plan(self.scores, self.splits)
        _, selected, audit = self.run_check(plan)
        rows = evaluate({"plan": plan, "selected": selected, "audit": audit},
                        self.scores, self.splits, self.predictions)
        self.assertTrue(all(r["answered"] == 0 and r["risk"] is None and r["coverage"] == 0 for r in rows[:-1]))

    def test_changed_input_after_freezing_is_rejected(self):
        plan = build_plan(self.scores, self.splits)
        _, selected, audit = self.run_check(plan)
        self.score_rows[-1]["score"] = 0.1
        self.save()
        with self.assertRaises(ValueError):
            evaluate({"plan": plan, "selected": selected, "audit": audit},
                     self.scores, self.splits, self.predictions)


if __name__ == "__main__":
    unittest.main()
