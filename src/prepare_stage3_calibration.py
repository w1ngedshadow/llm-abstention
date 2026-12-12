"""Prepare the 13 calibration scores and fit-only threshold grids for stage 3."""
import argparse
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from stage3_scores import METHODS, ROOT, score_with_models


def load_frozen_fit(directory):
    """Verify the original bytes before comparing a fresh fit numerically."""
    selection = directory.parent / "stage3_calibration" / "selection.json"
    raw = selection.read_bytes()
    if sha256(raw).hexdigest() != selection.with_suffix(".sha256").read_text().strip():
        raise ValueError("Invalid frozen selection")
    hashes = json.loads(raw)["plan"]["input_sha256"]
    for key, name in [("predictions", "calibration_predictions.csv"),
                      ("scores", "calibration_scores.csv"), ("parameters", "fit_parameters.json")]:
        if sha256((directory / name).read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f"Frozen file hash mismatch: {name}")

    params = json.loads((directory / "fit_parameters.json").read_bytes())
    if (params.pop("calibration_predictions_sha256") != hashes["predictions"]
            or params.pop("calibration_scores_sha256") != hashes["scores"]):
        raise ValueError("Inconsistent hashes in frozen fit parameters")
    scores = pd.read_csv(directory / "calibration_scores.csv", float_precision="round_trip")
    return scores, params


def check_numbers(actual, expected, name):
    """Allow roundoff in fitted values, keeping keys and array shapes exact."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Different keys in {name}")
        for key in expected:
            check_numbers(actual[key], expected[key], f"{name}.{key}")
        return
    if (np.shape(actual) != np.shape(expected) or not np.isfinite(actual).all()
            or not np.allclose(actual, expected, rtol=1e-10, atol=1e-12)):
        raise ValueError(f"Different numerical values in {name}")


def check_refit(scores, params, frozen_scores, frozen_params):
    if not scores.columns.equals(frozen_scores.columns):
        raise ValueError("Different calibration score columns")
    metadata = scores.drop(columns=METHODS).reset_index(drop=True)
    if not metadata.equals(frozen_scores.drop(columns=METHODS)):
        raise ValueError("Different calibration metadata, predictions or cascade decisions")
    check_numbers(params, frozen_params, "fit")
    for method in METHODS:
        current = scores[method].to_numpy()
        original = frozen_scores[method].to_numpy()
        check_numbers(current, original, method)
        # Even a tiny difference matters if it changes a threshold decision.
        accepted = current[:, None] >= params["thresholds"][method]
        frozen = original[:, None] >= frozen_params["thresholds"][method]
        if not np.array_equal(accepted, frozen):
            raise ValueError(f"Different acceptance decisions for {method}")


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
    plan = dict(temperature=temperature, ecl_temperature=ecl, cascade_gate=gate,
                regressions=regressions, thresholds=thresholds)
    parameters = directory / "fit_parameters.json"
    if check:
        frozen_scores, frozen_params = load_frozen_fit(directory)
        check_refit(scores, plan, frozen_scores, frozen_params)
        print("Verified frozen hashes, calibration scores, fit parameters, grids and decisions.")
    else:
        if output.exists() or parameters.exists():
            raise FileExistsError("Fit outputs already exist. Use --check to reproduce without writing.")
        csv_bytes = scores.to_csv(index=False, lineterminator="\n").encode("utf-8")
        plan["calibration_predictions_sha256"] = sha256(path.read_bytes()).hexdigest()
        plan["calibration_scores_sha256"] = sha256(csv_bytes).hexdigest()
        plan_bytes = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode("utf-8")
        output.write_bytes(csv_bytes)
        parameters.write_bytes(plan_bytes)
    print(len(scores), sum(map(len, thresholds.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Refit and compare with frozen files without writing")
    main(parser.parse_args().check)
