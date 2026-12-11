"""Prepare the 13 calibration scores and fit-only threshold grids for stage 3."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from stage3_scores import METHODS, ROOT, score_with_models


def main():
    directory = ROOT / "results/stage3"
    old = pd.read_csv(ROOT / "results/stage2_predictions.csv", float_precision="round_trip")
    fit = old.loc[old.split.eq("fit")]
    path = directory / "calibration_predictions.csv"
    calibration = pd.read_csv(path, float_precision="round_trip")
    if len(fit) != 1362 or len(calibration) != 3066 or not calibration.split.eq("calibration").all():
        raise ValueError("Unexpected fit or calibration split")
    if "label" in calibration or set(fit.unique_id) & set(calibration.unique_id):
        raise ValueError("Expected new unlabelled calibration inputs")
    rows, (temperature, ecl, gate), models = score_with_models(pd.concat([fit, calibration]))
    if not np.isfinite(rows[METHODS]).all().all():
        raise ValueError("Invalid confidence score")
    fit_scores = rows.loc[rows.split.eq("fit")]
    thresholds = {}
    for method in METHODS:
        bounds = {"margin": [0], "negative_entropy": [-np.log(3), 0]}.get(method, [0, 1])
        quantiles = np.quantile(fit_scores[method], np.linspace(0, 1, 21))
        thresholds[method] = np.unique(np.r_[quantiles, bounds]).tolist()
    regressions = {}
    for name, pipeline in models.items():
        scaler, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
        regressions[name] = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                                 coef=classifier.coef_[0].tolist(), intercept=classifier.intercept_.item())
    scores = rows.loc[rows.split.eq("calibration")].drop(columns=["label", "correct"])
    output = directory / "calibration_scores.csv"
    scores.to_csv(output, index=False)
    plan = dict(temperature=temperature, ecl_temperature=ecl, cascade_gate=gate,
                regressions=regressions, thresholds=thresholds,
                calibration_predictions_sha256=sha256(path.read_bytes()).hexdigest(),
                calibration_scores_sha256=sha256(output.read_bytes()).hexdigest())
    (directory / "fit_parameters.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print(len(scores), sum(map(len, thresholds.values())))


if __name__ == "__main__":
    main()
