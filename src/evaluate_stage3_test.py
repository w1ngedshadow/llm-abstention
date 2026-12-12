"""Apply the frozen joint thresholds and fit parameters to the new test split."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import entr, expit, softmax

from stage3_scores import LABELS, LOGITS, METHODS, ROOT, features, paired_views, summarize


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_scores(data, params):
    views = paired_views(data)
    blocks = []
    for layout, other in (("text", "table"), ("table", "text")):
        primary = views[layout]
        x = features(primary, views[other])
        rows = primary[["case_id", "label", "prediction", "split"]].copy()
        rows["layout"] = layout
        rows["correct"] = primary.prediction == primary.label
        rows["margin"] = x["lr_margin"][:, 0]
        rows["raw_confidence"] = x["lr_probs"].max(axis=1)
        rows["negative_entropy"] = -entr(x["lr_probs"]).sum(axis=1)
        for method, key in (("temperature", "temperature"), ("ecl", "ecl_temperature")):
            rows[method] = softmax(primary[LOGITS].to_numpy() / params[key], axis=1).max(axis=1)
        for method, model in params["regressions"].items():
            z = (x[method] - model["mean"]) / model["scale"]
            rows[method] = expit(z @ model["coef"] + model["intercept"])
        rows["second_call"] = rows.lr_logits_margin <= params["cascade_gate"]
        rows["cascade"] = np.where(rows.second_call, rows.lr_distributions, rows.lr_logits_margin)
        rows["seconds_first"] = primary.seconds_per_example
        rows["seconds_second"] = views[other].seconds_per_example
        blocks.append(rows.reset_index())
    return pd.concat(blocks, ignore_index=True)


def load_test_scores():
    directory = ROOT / "results/stage3_calibration"
    selection_path = directory / "selection.json"
    if digest(selection_path) != (directory / "selection.sha256").read_text().strip():
        raise ValueError("Invalid frozen selection")
    selection = json.loads(selection_path.read_text())
    plan = selection["plan"]
    for key, path in plan["input_paths"].items():
        if digest(ROOT / path) != plan["input_sha256"][key]:
            raise ValueError(f"Changed calibration input: {key}")
    params = json.loads((ROOT / plan["input_paths"]["parameters"]).read_text())
    data_dir = ROOT / "data/stage3"
    manifest = json.loads((data_dir / "manifest.json").read_text())
    for name in ("test_inputs.jsonl", "test_labels.jsonl"):
        if digest(data_dir / name) != manifest["files_sha256"][name]:
            raise ValueError(f"Changed test input: {name}")
    inputs = pd.read_json(data_dir / "test_inputs.jsonl", lines=True)
    labels = pd.read_json(data_dir / "test_labels.jsonl", lines=True)
    prediction_file = ROOT / "results/stage3/test_predictions.csv"
    predictions = pd.read_csv(prediction_file, float_precision="round_trip")
    keys = ["unique_id", "case_id", "page_key", "split"]
    data = predictions.merge(inputs[keys], on=keys, validate="many_to_one").merge(
        labels, on="unique_id", validate="many_to_one")
    if len(data) != 1254 or len(predictions) != len(data) or not data.split.eq("test").all():
        raise ValueError("Incomplete test predictions")
    if not data.label.isin(LABELS).all() or not data.layout.isin(["text", "table"]).all():
        raise ValueError("Unknown class or layout")
    scores = frozen_scores(data, params)
    hashes = dict(selection=digest(selection_path), predictions=digest(prediction_file),
                  labels=digest(data_dir / "test_labels.jsonl"))
    return scores, selection, hashes


def main(output=None):
    scores, selection, hashes = load_test_scores()
    original = ROOT / "results/stage3_final_test"
    if original.exists():
        expected = json.loads((original / "input_hashes.json").read_text())
        if hashes != expected:
            raise ValueError("Inputs differ from the original test evaluation")
    if output is None:
        output = original
        output.mkdir(exist_ok=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
    summarize(scores, output)
    summary, classes = [], []
    decisions = selection["selected"] + [dict(checker="baseline", method="always_answer", target=None, threshold=None)]
    for item in decisions:
        method = item["method"]
        for layout, frame in scores.groupby("layout"):
            if method == "always_answer":
                take = np.ones(len(frame), dtype=bool)
            elif item["threshold"] is None:
                take = np.zeros(len(frame), dtype=bool)
            else:
                take = frame[method] >= item["threshold"]
            scored = frame.assign(accepted=take, error=take & ~frame.correct)
            for label, part in [("ALL", scored), *scored.groupby("label")]:
                accepted, errors = int(part.accepted.sum()), int(part.error.sum())
                row = dict(checker=item["checker"], method=method, target=item["target"], layout=layout,
                           label=label, total=len(part), accepted=accepted, errors=errors,
                           coverage=accepted / len(part), risk=errors / accepted if accepted else None)
                (summary if label == "ALL" else classes).append(row)
    pd.DataFrame(summary).to_csv(output / "test_summary.csv", index=False)
    pd.DataFrame(classes).to_csv(output / "test_by_class.csv", index=False)
    (output / "input_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write the evaluation to a new directory")
    main(parser.parse_args().output_dir)
