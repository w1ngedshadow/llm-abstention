"""Проверки betting, группировки, утечек данных и замороженных порогов."""
import copy
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from betting_risk import betting_log_evalue, betting_pvalue, group_counts, group_losses, BET_FRACTIONS
from compare_risk_controls import (clean_calibration_cases, evaluate_selected, make_plan,
                                    select_thresholds, validate_plan)
from prepare_stage3_groups import fresh_groups, restore_pages, page_key
from analyze_stage3 import risk_coverage_curve, page_bootstrap_interval


class TestBetting(unittest.TestCase):
    def test_constant_at_null_has_unit_capital(self):
        for alpha in [.1, .25, .3]:
            self.assertAlmostEqual(betting_log_evalue([alpha] * 500, alpha), 0)
            self.assertEqual(betting_pvalue([alpha] * 500, alpha), 1)

    def test_good_bad_and_zero_acceptance(self):
        self.assertLess(betting_pvalue([0] * 500, .3), .05 / 411)
        self.assertEqual(betting_pvalue([1] * 500, .3), 1)
        self.assertEqual(betting_pvalue(group_losses([0] * 20, [0] * 20, .3), .3), 1)

    def test_matches_direct_product_and_is_order_invariant(self):
        loss = np.array([0, .1, .3, .7, 1])
        direct = np.mean([np.prod(1 + fraction / .7 * (.3 - loss)) for fraction in BET_FRACTIONS])
        self.assertAlmostEqual(math.exp(betting_log_evalue(loss, .3)), direct)
        self.assertAlmostEqual(betting_log_evalue(loss, .3), betting_log_evalue(loss[::-1], .3))

    def test_mixture_is_mean_not_max_of_bets(self):
        loss = np.array([0, 0, 0, .7])
        components = [np.prod(1 + fraction / .7 * (.3 - loss)) for fraction in BET_FRACTIONS]
        self.assertLess(math.exp(betting_log_evalue(loss, .3)), max(components))

    def test_null_expectation_and_type_one_error_exact(self):
        # Все возможные числа ошибочных независимых групп, без случайного Monte Carlo.
        n = 30
        for alpha in [.1, .25, .3]:
            e_values = np.array([math.exp(betting_log_evalue([1] * k + [0] * (n-k), alpha))
                                 for k in range(n + 1)])
            for true_risk in [alpha, .5, .8]:
                probabilities = binom.pmf(np.arange(n + 1), n, true_risk)
                self.assertLessEqual(float(probabilities @ e_values), 1 + 1e-12)
                for cutoff in [.05, .05 / 411, .05 / 822]:
                    rejection = float(probabilities[e_values >= 1 / cutoff].sum())
                    self.assertLessEqual(rejection, cutoff + 1e-12)

    def test_invalid_loss_and_counts_are_rejected(self):
        for losses in [[], [np.nan], [-.1], [1.01], [[0, 1]]]:
            with self.assertRaises(ValueError):
                betting_log_evalue(losses, .3)
        for a, e in [([5], [0]), ([1], [2]), ([.5], [0]), ([-1], [0]), ([1], [np.nan])]:
            with self.assertRaises(ValueError):
                group_losses(a, e, .3)

    def test_large_sample_does_not_overflow(self):
        log_e = betting_log_evalue([0] * 20000, .3)
        self.assertTrue(math.isfinite(log_e))
        self.assertGreater(log_e, 700)
        self.assertEqual(betting_pvalue([0] * 20000, .3), 0)

    def test_zero_accepted_groups_stay_in_sample(self):
        frame = pd.DataFrame({"unique_id": ["a", "b", "c", "d"], "case_id": ["x", "x", "y", "y"],
                              "score": [.9, .9, .1, .1], "error": [0, 1, 0, 1]})
        a, e = group_counts(frame, .5)
        np.testing.assert_array_equal(a, [2, 0])
        np.testing.assert_array_equal(e, [1, 0])
        np.testing.assert_allclose(group_losses(a, e, .3), [.4, .3])
        with self.assertRaises(ValueError):
            group_counts(pd.concat([frame, frame.iloc[:1]]), .5)


class TestSelectionAndAnalysis(unittest.TestCase):
    def test_multiplicity_and_selection_use_coverage_not_minimum_p(self):
        common = dict(scenario="original_cases", checker="betting", method="margin", target=.3,
                      total=100, risk=.1)
        checks = pd.DataFrame([{**common, "threshold": .2, "answered": 50, "coverage": .5, "p_value": .0001},
                               {**common, "threshold": .8, "answered": 20, "coverage": .2, "p_value": .00001}])
        selected = select_thresholds(checks, .05, {"per_checker": 411, "joint_checkers": 822})
        self.assertEqual(selected[0]["threshold"], .2)
        self.assertEqual(selected[1]["threshold"], .8)

    def test_frozen_threshold_used_even_when_every_test_answer_wrong(self):
        selected = [dict(scenario="original_cases", checker="betting", method="margin", target=.3,
                         correction="per_checker", threshold=.5, status="certified_under_assumptions")]
        before = copy.deepcopy(selected)
        scores = pd.DataFrame({"unique_id": ["a", "b"], "method": ["margin"] * 2, "score": [.9, .1]})
        errors = pd.DataFrame({"unique_id": ["a", "b"], "label": ["SUPPORTS", "REFUTES"], "error": [1, 1]})
        totals, classes = evaluate_selected(selected, scores, errors)
        self.assertEqual(selected, before)
        self.assertEqual(totals.iloc[0].answered, 1)
        self.assertEqual(totals.iloc[0].risk, 1)
        self.assertTrue(pd.isna(classes.iloc[1].risk))

    def test_no_certificate_does_not_mean_zero_risk(self):
        selected = [dict(scenario="original_cases", checker="HB", method="margin", target=.1,
                         correction="per_checker", threshold=None, status="no_certified_threshold")]
        scores = pd.DataFrame({"unique_id": ["a"], "method": ["margin"], "score": [1]})
        errors = pd.DataFrame({"unique_id": ["a"], "label": ["SUPPORTS"], "error": [0]})
        totals, _ = evaluate_selected(selected, scores, errors)
        self.assertEqual(totals.iloc[0].coverage, 0)
        self.assertTrue(pd.isna(totals.iloc[0].risk))

    def test_curve_keeps_tied_scores_together(self):
        curve = risk_coverage_curve([.9, .9, .3], [0, 1, 0])
        self.assertEqual(curve.answered.tolist(), [2, 3])
        np.testing.assert_allclose(curve.risk, [.5, 1/3])
        np.testing.assert_allclose(curve.coverage, [2/3, 1])

    def test_bootstrap_empty_and_cluster_dependence(self):
        frame = pd.DataFrame({"page_key": ["a", "a", "b", "b"], "error": [1, 1, 0, 0]})
        self.assertEqual(page_bootstrap_interval(frame, [0, 0, 0, 0]), (None, None, 0))
        low, high, _ = page_bootstrap_interval(frame, [1, 1, 1, 1])
        self.assertEqual((low, high), (0, 1))

    def test_plan_and_input_tampering_rejected(self):
        plan = make_plan()
        changed = copy.deepcopy(plan)
        changed["thresholds"]["margin"][0] = .123
        with self.assertRaises(ValueError):
            validate_plan(changed)
        with patch("compare_risk_controls.input_hashes", return_value={"scores": "modified"}):
            with self.assertRaises(ValueError):
                validate_plan(plan)


class TestPages(unittest.TestCase):
    def test_normalization_and_missing_pages(self):
        self.assertEqual(page_key("  A_B  "), "A B")
        with self.assertRaises(ValueError):
            page_key("")

    def test_cleanup_removes_fit_and_baseline_pages_and_repeated_pages(self):
        pages = pd.DataFrame({"split": ["fit", "baseline_dev", "calibration", "calibration", "calibration", "calibration"],
                              "case_id": ["f", "b", "c1", "c2", "c3", "c4"],
                              "page_key": ["P", "Q", "P", "Q", "R", "R"]})
        result = clean_calibration_cases(pages, 43)
        self.assertEqual(len(result), 1)
        self.assertTrue(result <= {"c3", "c4"})
        self.assertEqual(result, clean_calibration_cases(pages.iloc[::-1], 43))

    def test_source_mismatch_fails(self):
        row = dict(unique_id="u", case_id="c", claim="x", evidence="y", label="SUPPORTS", page="P")
        old = {**row, "split": "fit", "evidence": "changed"}
        with self.assertRaises(ValueError):
            restore_pages([old], {}, [row])

    def test_new_groups_are_disjoint_and_selection_does_not_use_labels(self):
        groups = {}
        for i in range(12):
            case = f"c{i}"
            groups[case] = [dict(unique_id=f"{case}-{j}", case_id=case, page=f"P{i//2}",
                                 claim=f"claim{i}", evidence=f"evidence{i}-{j}", label="SUPPORTS") for j in range(2)]
        old = groups["c0"]
        rows, _ = fresh_groups(groups, old, {"P0"}, 43, 2, 2)
        self.assertEqual(len(rows), 8)
        parts = {s: [r for r in rows if r["split"] == s] for s in ["calibration", "test"]}
        self.assertFalse({r["page_key"] for r in parts["calibration"]} & {r["page_key"] for r in parts["test"]})
        self.assertNotIn("P0", {r["page_key"] for r in rows})
        changed = copy.deepcopy(groups)
        for group in changed.values():
            for r in group:
                r["label"] = "REFUTES"
        rerun, _ = fresh_groups(changed, old, {"P0"}, 43, 2, 2)
        self.assertEqual([(r["unique_id"], r["split"]) for r in rows], [(r["unique_id"], r["split"]) for r in rerun])
        reordered, _ = fresh_groups(dict(reversed(list(groups.items()))), old, {"P0"}, 43, 2, 2)
        self.assertEqual(rows, reordered)

    def test_exact_duplicate_content_is_excluded(self):
        old = [dict(unique_id="old", case_id="oldcase", claim="same", evidence="same")]
        source = {f"c{i}": [dict(unique_id=f"u{i}", case_id=f"c{i}", page=f"P{i}",
                                 claim="same" if i == 0 else str(i), evidence="same", label="SUPPORTS")]
                  for i in range(4)}
        rows, _ = fresh_groups(source, old, set(), 43, 1, 1)
        self.assertNotIn("u0", {r["unique_id"] for r in rows})


if __name__ == "__main__":
    unittest.main()
