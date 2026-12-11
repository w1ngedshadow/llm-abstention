"""Общий порог должен пройти обе проверки; новый test не участвует."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import binom
import math

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibrate_stage3 import (METHODS, INPUTS, ROOT, check_thresholds, choose_thresholds,
                              load_plan, validate_rows)
from ltt_thresholds import file_sha256


def source_sha256_variants(path):
    """Совместимость старых хешей кода: допускаем только замену LF/CRLF."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {hashlib.sha256(content).hexdigest() for content in [raw, lf, crlf]}


class TestSourceHashes(unittest.TestCase):
    def test_lf_and_crlf_match_both_recorded_formats(self):
        lf = "message = 'Привет'\nprint(message)\n".encode("utf-8")
        crlf = lf.replace(b"\n", b"\r\n")
        expected = {hashlib.sha256(content).hexdigest() for content in [lf, crlf]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.py"
            for content in [lf, crlf]:
                path.write_bytes(content)
                self.assertEqual(source_sha256_variants(path), expected)

    def test_code_change_is_rejected(self):
        original = b"bound = 4\r\n"
        expected = hashlib.sha256(original).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.py"
            for changed in [b"bound = 5\n", b"bound = 5\r\n"]:
                path.write_bytes(changed)
                self.assertNotIn(expected, source_sha256_variants(path))

    def test_spaces_and_final_newline_are_not_ignored(self):
        expected = hashlib.sha256(b"bound = 4\n").hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.py"
            for changed in [b"bound = 4 \n", b"bound = 4", b" bound = 4\n"]:
                path.write_bytes(changed)
                self.assertNotIn(expected, source_sha256_variants(path))


def small_plan():
    return {"methods": ["margin"], "targets": [.1, .25, .3], "thresholds": {"margin": [0., .5, 1.]},
            "delta": .05, "family_size": 18, "cutoff": .05 / 18}


def frame_for_check(wrong_table=False):
    return pd.DataFrame([{"unique_id": f"{case}-{item}", "case_id": str(case), "layout": layout,
                          "margin": .9, "error": int(layout == "table" and wrong_table)}
                         for layout in ["text", "table"] for case in range(500) for item in range(4)])


def inputs_for_validation():
    metadata, labels, scores, predictions = [], [], [], []
    for case in range(2):
        for item in range(2):
            uid = f"{case}-{item}"
            base = dict(unique_id=uid, case_id=str(case), split="calibration")
            metadata.append({**base, "page_key": str(case)})
            labels.append(dict(unique_id=uid, label="SUPPORTS"))
            for layout in ["text", "table"]:
                row = {**base, "layout": layout, "prediction": "SUPPORTS"}
                scores.append({**row, **{m: .8 for m in METHODS}, "negative_entropy": -.2,
                               "margin": 2., "second_call": False, "seconds_first": .1, "seconds_second": .1})
                predictions.append({**row, "page_key": str(case), "logit_A": 2., "logit_B": 0.,
                                    "logit_C": 0., "seconds_per_example": .1})
    return tuple(pd.DataFrame(rows) for rows in [scores, metadata, labels, predictions])


class TestJointRisk(unittest.TestCase):
    def test_perfect_both_formats_and_empty_candidates(self):
        checks, selected = check_thresholds(frame_for_check(), small_plan())
        self.assertEqual(len(checks), 18)  # Нет лишнего множителя 2 за форматы.
        self.assertEqual(len(selected), 6)
        self.assertTrue(all(r["threshold"] == 0 for r in selected))
        self.assertTrue(all(r["mean_coverage"] == 1 for r in selected))
        empty = checks[checks.threshold == 1]
        self.assertTrue(empty.risk_text.isna().all())
        self.assertTrue((empty.p_joint == 1).all())
        self.assertTrue((checks.n_groups_text == 500).all())
        self.assertTrue((checks.n_groups_table == 500).all())

    def test_good_text_cannot_certify_bad_table(self):
        checks, selected = check_thresholds(frame_for_check(True), small_plan())
        self.assertTrue(all(r["status"] == "no_certified_threshold" for r in selected))
        np.testing.assert_array_equal(checks.p_joint, np.maximum(checks.p_text, checks.p_table))
        self.assertTrue(all(r["threshold"] is None and r["risk_text"] is None and r["risk_table"] is None
                            for r in selected))

    def test_method_and_target_multiplicity_checked(self):
        plan = small_plan()
        plan["family_size"] *= 2
        with self.assertRaises(ValueError):
            check_thresholds(frame_for_check(), plan)
        plan = small_plan()
        plan["cutoff"] *= 2
        with self.assertRaises(ValueError):
            check_thresholds(frame_for_check(), plan)

    def test_mean_coverage_then_smaller_threshold_not_smaller_p(self):
        rows = []
        for checker in ["HB", "betting"]:
            for threshold, mean, p in [(0.1, .6, .0001), (.5, .7, .0002), (.7, .7, .00001)]:
                rows.append(dict(checker=checker, method="margin", target=.3, threshold=threshold,
                                 mean_coverage=mean, p_joint=p, certified=True))
        chosen = choose_thresholds(pd.DataFrame(rows), ["margin"], [.3])
        self.assertTrue(all(r["threshold"] == .5 for r in chosen))

    def test_row_order_does_not_change_results(self):
        frame = frame_for_check()
        frame.loc[(frame.layout == "table") & (frame.unique_id.str.endswith("-0")), "error"] = 1
        original, selected = check_thresholds(frame, small_plan())
        reordered, selected_again = check_thresholds(frame.sample(frac=1, random_state=2), small_plan())
        pd.testing.assert_frame_equal(original, reordered)
        self.assertEqual(selected, selected_again)


class TestCalibrationInputs(unittest.TestCase):
    def test_join_by_id_not_row_position(self):
        scores, metadata, labels, predictions = inputs_for_validation()
        labels.loc[0, "label"] = "REFUTES"
        result = validate_rows(scores, metadata, labels.iloc[::-1], predictions.iloc[::-1], .5)
        self.assertEqual(int(result.error.sum()), 2)
        self.assertTrue((result[result.unique_id == "0-0"].error == 1).all())

    def test_duplicate_missing_views_and_unknown_ids_rejected(self):
        for kind in ["duplicate", "missing", "extra"]:
            scores, metadata, labels, predictions = inputs_for_validation()
            if kind == "duplicate":
                scores = pd.concat([scores, scores.iloc[:1]])
            elif kind == "missing":
                scores = scores.iloc[1:]
            else:
                scores.loc[0, "unique_id"] = "unexpected"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_rows(scores, metadata, labels, predictions, .5)

    def test_labels_and_predictions_checked(self):
        for kind in ["duplicate_label", "missing_label", "bad_label", "bad_verdict", "bad_logits"]:
            scores, metadata, labels, predictions = inputs_for_validation()
            if kind == "duplicate_label":
                labels = pd.concat([labels, labels.iloc[:1]])
            elif kind == "missing_label":
                labels = labels.iloc[1:]
            elif kind == "bad_label":
                labels.loc[0, "label"] = "invalid"
            elif kind == "bad_verdict":
                scores.loc[0, "prediction"] = "REFUTES"
            else:
                predictions.loc[0, "logit_B"] = 3
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_rows(scores, metadata, labels, predictions, .5)

    def test_page_and_case_metadata_checked(self):
        for kind in ["page_repeated", "case_wrong", "split_wrong"]:
            scores, metadata, labels, predictions = inputs_for_validation()
            if kind == "page_repeated":
                metadata.page_key = "same"
            elif kind == "case_wrong":
                scores.loc[0, "case_id"] = "wrong"
            else:
                scores.loc[0, "split"] = "test"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_rows(scores, metadata, labels, predictions, .5)

    def test_cascade_and_finite_values_checked(self):
        for column, value in [("cascade", .7), ("second_call", True), ("margin", np.nan),
                              ("seconds_second", -.1), ("raw_confidence", 1.1)]:
            scores, metadata, labels, predictions = inputs_for_validation()
            scores.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_rows(scores, metadata, labels, predictions, .5)

    def test_plan_reuses_exact_provided_grids(self):
        plan = load_plan(ROOT)
        provided = json.loads((ROOT / INPUTS["parameters"]).read_text(encoding="utf-8"))["thresholds"]
        self.assertEqual(plan["thresholds"], provided)
        self.assertEqual(plan["family_size"], 1782)
        self.assertAlmostEqual(plan["cutoff"], .05 / 1782)
        self.assertFalse(plan["test_evaluated"])
        self.assertFalse(any("test_" in path for path in INPUTS.values()))


class TestFrozenCalibration(unittest.TestCase):
    def test_all_saved_checks_by_independent_calculation(self):
        directory = ROOT / "results/stage3_calibration"
        checks = pd.read_csv(directory / "threshold_checks.csv", float_precision="round_trip")
        scores = pd.read_csv(ROOT / INPUTS["scores"], float_precision="round_trip")
        labels = pd.read_json(ROOT / INPUTS["labels"], lines=True).set_index("unique_id").label
        scores["error"] = (scores.prediction != scores.unique_id.map(labels)).astype(int)
        self.assertEqual(len(checks), 1782)
        for (method, threshold, alpha), pair in checks.groupby(["method", "threshold", "target"]):
            probabilities = {"HB": {}, "betting": {}}
            for layout in ["text", "table"]:
                part = scores[scores.layout == layout].copy()
                part["a"] = (part[method] >= threshold).astype(int)
                part["e"] = part.a * part.error
                groups = part.groupby("case_id")[["a", "e"]].sum()
                losses = alpha + (groups.e.to_numpy() - alpha * groups.a.to_numpy()) / 4
                mean = min(float(losses.mean()), alpha)
                kl = rel_entr(mean, alpha) + rel_entr(1 - mean, 1 - alpha)
                hb = min(1., math.exp(-len(groups) * kl), math.e * binom.cdf(math.ceil(losses.sum()), len(groups), alpha))
                factors = 1 + np.linspace(0, .99, 100)[:, None] / (1 - alpha) * (alpha - losses)
                capital = np.prod(factors, axis=1).mean()
                probabilities["HB"][layout] = hb if groups.a.sum() else 1.
                probabilities["betting"][layout] = min(1., 1 / capital) if groups.a.sum() else 1.
                self.assertEqual(len(groups), 500)
                self.assertTrue((pair[f"answered_{layout}"] == int(groups.a.sum())).all())
                self.assertTrue((pair[f"errors_{layout}"] == int(groups.e.sum())).all())
            for row in pair.itertuples():
                self.assertAlmostEqual(row.p_text, probabilities[row.checker]["text"], places=10)
                self.assertAlmostEqual(row.p_table, probabilities[row.checker]["table"], places=10)
                self.assertEqual(row.p_joint, max(row.p_text, row.p_table))
                self.assertEqual(row.certified, row.p_joint <= .05 / 1782)

    def test_frozen_hashes_and_each_selected_threshold(self):
        directory = ROOT / "results/stage3_calibration"
        path = directory / "selection.json"
        self.assertEqual(file_sha256(path), path.with_suffix(".sha256").read_text().strip())
        frozen = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(frozen["audit"]["test_evaluated"])
        for name, digest in frozen["plan"]["input_sha256"].items():
            self.assertEqual(file_sha256(ROOT / INPUTS[name]), digest)
        for name, digest in frozen["audit"]["code_sha256"].items():
            # Хеши старого запуска могли быть записаны до преобразования CRLF в LF при git add.
            # Для данных и selection.json выше остаётся строгое побайтовое сравнение.
            self.assertIn(digest, source_sha256_variants(ROOT / name), f"Source content changed: {name}")
        self.assertEqual(len(frozen["selected"]), 78)
        checks = pd.read_csv(directory / "threshold_checks.csv", float_precision="round_trip")
        for choice in frozen["selected"]:
            possible = checks[(checks.checker == choice["checker"]) & (checks.method == choice["method"])
                              & (checks.target == choice["target"]) & checks.certified]
            if possible.empty:
                self.assertIsNone(choice["threshold"])
                self.assertIsNone(choice["risk_text"])
                self.assertIsNone(choice["risk_table"])
            else:
                expected = sorted(possible.to_dict("records"), key=lambda r: (-r["mean_coverage"], r["threshold"]))[0]
                self.assertEqual(choice["threshold"], expected["threshold"])


if __name__ == "__main__":
    unittest.main()
