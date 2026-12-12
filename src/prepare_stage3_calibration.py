"""Prepare the 13 calibration scores and fit-only threshold grids for stage 3."""
import argparse
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from stage3_scores import METHODS, ROOT, score_with_models


def main(check=False):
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
    csv_bytes = scores.to_csv(index=False, lineterminator="\n").encode("utf-8")
    plan = dict(temperature=temperature, ecl_temperature=ecl, cascade_gate=gate,
                regressions=regressions, thresholds=thresholds,
                calibration_predictions_sha256=sha256(path.read_bytes()).hexdigest(),
                calibration_scores_sha256=sha256(csv_bytes).hexdigest())
    parameters = directory / "fit_parameters.json"
    plan_bytes = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if check:
        if output.read_bytes() != csv_bytes or parameters.read_bytes() != plan_bytes:
            raise ValueError("Fit outputs differ from the frozen files. Check inputs and CPU environment.")
        print("Verified calibration scores, fit parameters and grids.")
    else:
        if output.exists() or parameters.exists():
            raise FileExistsError("Fit outputs already exist. Use --check to reproduce without writing.")
        output.write_bytes(csv_bytes)
        parameters.write_bytes(plan_bytes)
    print(len(scores), sum(map(len, thresholds.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Refit and compare with frozen files without writing")
    main(parser.parse_args().check)
