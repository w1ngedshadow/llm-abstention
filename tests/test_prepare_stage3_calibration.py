import copy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_stage3_calibration import METHODS, ROOT, check_refit, load_frozen_fit


class RefitTest(unittest.TestCase):
    def setUp(self):
        row = dict.fromkeys(METHODS, 0.6)
        row.update(unique_id="case1", layout="text", prediction="SUPPORTS", second_call=False)
        self.saved = pd.DataFrame([row])
        self.params = {"thresholds": {name: [0.5, 0.7] for name in METHODS},
                       "regressions": {"lr_margin": {"coef": [0.75]}}, "temperature": 11.0}
        self.scores = self.saved.copy()
        self.refit = copy.deepcopy(self.params)

    def compare(self):
        check_refit(self.scores, self.refit, self.saved, self.params)

    def test_roundoff_without_decision_change_is_allowed(self):
        self.scores.loc[0, "ecl"] += 8e-13
        self.refit["temperature"] += 3e-11
        self.refit["regressions"]["lr_margin"]["coef"][0] += 1e-15
        self.refit["thresholds"]["ecl"][0] += 8e-13
        self.compare()

    def test_roundoff_across_threshold_is_rejected(self):
        self.saved.loc[0, "margin"] = 0.5
        self.scores.loc[0, "margin"] = 0.5 - 1e-14
        with self.assertRaisesRegex(ValueError, "acceptance decisions"):
            self.compare()

    def test_metadata_and_cascade_are_exact(self):
        for field, value in [("unique_id", "case2"), ("prediction", "REFUTES"),
                             ("layout", "table"), ("second_call", True)]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "metadata"):
                self.scores = self.saved.copy()
                self.scores.loc[0, field] = value
                self.compare()

    def test_changed_or_nonfinite_score_is_rejected(self):
        for value in (0.601, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "values in ecl"):
                self.scores.loc[0, "ecl"] = value
                self.compare()

    def test_changed_parameter_or_grid_is_rejected(self):
        for key, value in [("temperature", 11.01), ("regressions", {}),
                           ("thresholds", {name: [0.5] for name in METHODS})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.refit = dict(self.params, **{key: value})
                self.compare()

    def test_frozen_bytes_still_require_the_original_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "stage3"
            files = ["stage3/calibration_scores.csv", "stage3/calibration_predictions.csv",
                     "stage3/fit_parameters.json", "stage3_calibration/selection.json",
                     "stage3_calibration/selection.sha256"]
            for name in files:
                target = Path(tmp) / name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(ROOT / "results" / name, target)
            load_frozen_fit(directory)
            for name in files[:-1]:
                target = Path(tmp) / name
                original = target.read_bytes()
                target.write_bytes(original + b"\n")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "hash|selection"):
                    load_frozen_fit(directory)
                target.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
