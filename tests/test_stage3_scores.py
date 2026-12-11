import unittest

import numpy as np
import pandas as pd

from src.stage3_scores import LABELS, LOGITS, METHODS, ROOT, paired_views, score


class Stage3ScoresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = pd.read_csv(ROOT / "results/stage2_predictions.csv")
        cls.data = data[data.split.eq("fit") | data.unique_id.isin(data.unique_id.tail(20))]
        cls.scores, cls.params = score(cls.data)

    def test_paired_rows_and_decisions(self):
        rows = self.scores
        self.assertEqual(len(rows), len(self.data))
        self.assertTrue(np.isfinite(rows[METHODS]).all().all())
        required = rows.lr_logits_margin <= self.params[2]
        np.testing.assert_array_equal(rows.second_call, required)
        np.testing.assert_allclose(rows.cascade, np.where(required, rows.lr_distributions, rows.lr_logits_margin))

    def test_evaluation_labels_unused(self):
        changed = self.data.copy()
        changed.loc[changed.split != "fit", "label"] = "REFUTES"
        rows, params = score(changed)
        np.testing.assert_allclose(params, self.params)
        np.testing.assert_allclose(rows[METHODS], self.scores[METHODS])

    def test_gate_independent_of_second_layout(self):
        changed = self.data.copy()
        mask = changed.layout.eq("table") & changed.split.ne("fit")
        changed.loc[mask, LOGITS] = [1., 0., 0.]
        changed.loc[mask, "prediction"] = LABELS[0]
        rows, _ = score(changed)
        keep = rows.layout == "text"
        np.testing.assert_array_equal(rows.second_call[keep], self.scores.second_call[keep])
        single = keep & ~rows.second_call
        np.testing.assert_allclose(rows.cascade[single], self.scores.cascade[single])

    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            paired_views(self.data.iloc[1:])
