"""Общий порог text/table на новой calibration. Файлы нового test не читаются."""
import argparse
import json
import math
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy

from betting_risk import BET_FRACTIONS, betting_log_evalue, group_counts, group_losses
from ltt_thresholds import ROOT, LABELS, file_sha256, hb_pvalue, require, write_json

METHODS = ["margin", "raw_confidence", "negative_entropy", "temperature", "ecl",
           "lr_margin", "lr_margin_agreement", "lr_logits", "lr_probs", "lr_logits_margin",
           "lr_logits_margin_agreement", "lr_distributions", "cascade"]
LAYOUTS = ["text", "table"]
TARGETS = [.10, .25, .30]
CHECKERS = ["HB", "betting"]
DELTA = .05
BOUND = 4
INPUTS = {"scores": "results/stage3/calibration_scores.csv",
          "parameters": "results/stage3/fit_parameters.json",
          "predictions": "results/stage3/calibration_predictions.csv",
          "inputs": "data/stage3/calibration_inputs.jsonl",
          "labels": "data/stage3/calibration_labels.jsonl",
          "manifest": "data/stage3/manifest.json",
          "protocol": "report/stage3_protocol.md"}


def load_plan(root):
    parameters = json.loads((root / INPUTS["parameters"]).read_text(encoding="utf-8"))
    thresholds = parameters["thresholds"]
    require(set(thresholds) == set(METHODS), "Expected exactly 13 protocol methods")
    for method, candidates in thresholds.items():
        values = np.asarray(candidates, dtype=float)
        require(values.ndim == 1 and len(values) >= 2 and np.isfinite(values).all(), "Invalid grid")
        require(np.array_equal(values, np.unique(values)), "Thresholds must be sorted and unique")
        bounds = [0] if method == "margin" else [-math.log(3), 0] if method == "negative_entropy" else [0, 1]
        require(all(value in candidates for value in bounds), "Required grid boundary missing")
        if method == "margin":
            require((values >= 0).all(), "Negative margin threshold")
        elif method == "negative_entropy":
            require(((values >= -math.log(3)) & (values <= 0)).all(), "Entropy threshold outside range")
        else:
            require(((values >= 0) & (values <= 1)).all(), "Probability threshold outside range")
    hashes = {key: file_sha256(root / path) for key, path in INPUTS.items()}
    require(hashes["scores"] == parameters["calibration_scores_sha256"], "Score hash mismatch")
    require(hashes["predictions"] == parameters["calibration_predictions_sha256"], "Prediction hash mismatch")
    manifest = json.loads((root / INPUTS["manifest"]).read_text(encoding="utf-8"))
    for key in ["inputs", "labels"]:
        require(hashes[key] == manifest["files_sha256"][Path(INPUTS[key]).name], "Data hash mismatch")
    candidates = sum(map(len, thresholds.values()))
    family = len(CHECKERS) * len(TARGETS) * candidates
    return {"protocol": "stage3-common-threshold-max-p-v1", "methods": METHODS,
            "layouts": LAYOUTS, "checkers": CHECKERS, "targets": TARGETS,
            "delta": DELTA, "max_group_size": BOUND, "thresholds": thresholds,
            "candidates": candidates, "family_size": family, "cutoff": DELTA / family,
            "joint_p": "max(p_text, p_table); no additional format multiplier",
            "selection": "maximum mean coverage; smaller threshold breaks ties",
            "bet_fractions": BET_FRACTIONS.tolist(), "input_paths": INPUTS, "input_sha256": hashes,
            "calibration_counts": manifest["counts"]["calibration"],
            "test_evaluated": False}


def validate_rows(scores, metadata, labels, predictions, gate):
    """Соединяем по unique_id и проверяем полноту обеих версий каждого примера."""
    require({"unique_id", "case_id", "split", "page_key"} <= set(metadata), "Missing input metadata")
    require(set(labels) == {"unique_id", "label"}, "Unexpected label columns")
    for frame in [metadata, labels]:
        require(not frame.unique_id.isna().any() and not frame.unique_id.duplicated().any(), "Duplicate/missing ID")
    require(not metadata[["case_id", "split", "page_key"]].isna().any().any(), "Missing group/page")
    require(set(metadata.split) == {"calibration"}, "Input contains another split")
    require(set(labels.unique_id) == set(metadata.unique_id), "Label IDs differ from inputs")
    require(set(labels.label) <= LABELS, "Unknown label")
    require(metadata.groupby("case_id").size().max() <= BOUND, "Group exceeds fixed bound")
    require(metadata.groupby("case_id").page_key.nunique().max() == 1, "Case spans pages")
    require(metadata.groupby("page_key").case_id.nunique().max() == 1, "Several cases on one page")
    required = {"unique_id", "case_id", "split", "prediction", "layout"}
    require(required | set(METHODS) | {"second_call", "seconds_first", "seconds_second"} <= set(scores),
            "Missing score columns")
    require(not {"label", "correct"} & set(scores), "Scores must not contain joined labels")
    require(required | {"page_key", "logit_A", "logit_B", "logit_C", "seconds_per_example"} <= set(predictions),
            "Missing prediction columns")
    for frame in [scores, predictions]:
        require(not frame[list(required)].isna().any().any(), "Missing score/prediction metadata")
        require(set(frame.split) == {"calibration"}, "Predictions or scores contain another split")
        require(set(frame.layout) == set(LAYOUTS), "Expected text and table")
        require(not frame.duplicated(["unique_id", "layout"]).any(), "Duplicate view")
        require(set(frame.prediction) <= LABELS, "Unknown prediction")
        for layout in LAYOUTS:
            require(set(frame.loc[frame.layout == layout, "unique_id"]) == set(metadata.unique_id),
                    "Missing or extra view IDs")
        joined = frame.merge(metadata[["unique_id", "case_id"]], on="unique_id", validate="many_to_one",
                             suffixes=("", "_expected"))
        require((joined.case_id == joined.case_id_expected).all(), "case_id mismatch")
    require(np.isfinite(scores[METHODS].to_numpy(dtype=float)).all(), "Nonfinite scores")
    for method in METHODS:
        low, high = (0, math.inf) if method == "margin" else (-math.log(3), 0) if method == "negative_entropy" else (0, 1)
        require(scores[method].between(low - 1e-12, high + 1e-12).all(), "Score outside its range")
    require(scores.second_call.isin([True, False]).all(), "Invalid cascade decision")
    require(np.array_equal(scores.second_call, scores.lr_logits_margin <= gate), "Cascade gate mismatch")
    require(np.allclose(scores.cascade, np.where(scores.second_call, scores.lr_distributions,
                                               scores.lr_logits_margin), rtol=0, atol=1e-12), "Cascade score mismatch")
    pairs = scores.merge(predictions, on=["unique_id", "layout"], suffixes=("", "_original"), validate="one_to_one")
    require((pairs.prediction == pairs.prediction_original).all(), "Verdict differs from raw prediction")
    logits = pairs[["logit_A", "logit_B", "logit_C"]].to_numpy(dtype=float)
    require(np.isfinite(logits).all(), "Nonfinite logits")
    require(np.array_equal(np.array(["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"])[logits.argmax(axis=1)],
                           pairs.prediction), "Verdict differs from logits")
    source_pages = metadata.set_index("unique_id").page_key
    require((pairs.page_key == pairs.unique_id.map(source_pages)).all(), "Prediction page mismatch")
    costs = scores[["seconds_first", "seconds_second"]].to_numpy(dtype=float)
    require(np.isfinite(costs).all() and (costs >= 0).all(), "Invalid measured time")
    require(np.allclose(pairs.seconds_first, pairs.seconds_per_example, rtol=0, atol=1e-12), "First-call time mismatch")
    other = predictions[["unique_id", "layout", "seconds_per_example"]].copy()
    other["layout"] = other.layout.map({"text": "table", "table": "text"})
    paired_cost = scores.merge(other, on=["unique_id", "layout"], validate="one_to_one")
    require(np.allclose(paired_cost.seconds_second, paired_cost.seconds_per_example, rtol=0, atol=1e-12),
            "Second-call time mismatch")
    result = scores.merge(labels, on="unique_id", validate="many_to_one")
    result["error"] = (result.prediction != result.label).astype(int)
    return result.sort_values(["layout", "unique_id"]).reset_index(drop=True)


def load_calibration(root, plan):
    require({key: file_sha256(root / path) for key, path in INPUTS.items()} == plan["input_sha256"],
            "Inputs changed after plan creation")
    metadata = pd.read_json(root / INPUTS["inputs"], lines=True, dtype=False)
    labels = pd.read_json(root / INPUTS["labels"], lines=True, dtype=False)
    scores = pd.read_csv(root / INPUTS["scores"], float_precision="round_trip")
    predictions = pd.read_csv(root / INPUTS["predictions"], float_precision="round_trip")
    parameters = json.loads((root / INPUTS["parameters"]).read_text(encoding="utf-8"))
    counts = plan["calibration_counts"]
    require(len(metadata) == counts["examples"] and metadata.case_id.nunique() == counts["cases"]
            and metadata.page_key.nunique() == counts["pages"], "Unexpected calibration size")
    return validate_rows(scores, metadata, labels, predictions, parameters["cascade_gate"])


def choose_thresholds(checks, methods, targets):
    selected = []
    for checker in CHECKERS:
        for method in methods:
            for alpha in targets:
                subset = checks[(checks.checker == checker) & (checks.method == method) & (checks.target == alpha)]
                require(len(subset) > 0, "Missing checks")
                valid = subset[subset.certified]
                if valid.empty:
                    selected.append({"checker": checker, "method": method, "target": alpha,
                        "threshold": None, "status": "no_certified_threshold", "mean_coverage": 0.0,
                        "answered_text": 0, "answered_table": 0, "errors_text": 0, "errors_table": 0,
                        "risk_text": None, "risk_table": None, "coverage_text": 0.0, "coverage_table": 0.0,
                        "p_joint": None})
                else:
                    best = valid.sort_values(["mean_coverage", "threshold"], ascending=[False, True]).iloc[0].to_dict()
                    best["status"] = "certified_under_assumptions"
                    selected.append(best)
    return selected


def check_thresholds(frame, plan):
    require(plan["family_size"] == 2 * len(plan["targets"]) * sum(map(len, plan["thresholds"].values())),
            "Wrong family size")
    require(plan["cutoff"] == plan["delta"] / plan["family_size"], "Wrong multiplicity cutoff")
    rows = []
    for method, thresholds in plan["thresholds"].items():
        for threshold in thresholds:
            counts = {}
            for layout in LAYOUTS:
                part = frame.loc[frame.layout == layout, ["unique_id", "case_id", "error", method]].rename(columns={method: "score"})
                counts[layout] = (*group_counts(part, threshold, BOUND), len(part))
            for alpha in plan["targets"]:
                values, stats = {}, {}
                for layout, (a, e, n) in counts.items():
                    answered, errors = int(a.sum()), int(e.sum())
                    losses = group_losses(a, e, alpha, BOUND)
                    log_e = betting_log_evalue(losses, alpha)
                    values[layout] = {"HB": hb_pvalue(losses, alpha) if answered else 1.0,
                                      "betting": math.exp(min(0.0, -log_e)) if answered else 1.0}
                    stats.update({f"n_groups_{layout}": len(a), f"total_{layout}": n,
                        f"answered_{layout}": answered, f"errors_{layout}": errors,
                        f"coverage_{layout}": answered / n, f"risk_{layout}": errors / answered if answered else None,
                        f"log_e_{layout}": log_e})
                for checker in CHECKERS:
                    p_text, p_table = values["text"][checker], values["table"][checker]
                    joint = max(p_text, p_table)
                    rows.append({"checker": checker, "method": method, "target": alpha, "threshold": threshold,
                        **stats, "mean_coverage": (stats["coverage_text"] + stats["coverage_table"]) / 2,
                        "p_text": p_text, "p_table": p_table, "p_joint": joint,
                        "family_size": plan["family_size"], "cutoff": plan["cutoff"],
                        "certified": bool(joint <= plan["cutoff"] and stats["answered_text"] and stats["answered_table"])})
    checks = pd.DataFrame(rows)
    return checks, choose_thresholds(checks, plan["methods"], plan["targets"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage3_calibration")
    args = parser.parse_args()
    require(not args.output_dir.exists(), "Output exists; frozen results cannot be overwritten")
    plan = load_plan(ROOT)
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "plan.json", plan)
    frame = load_calibration(ROOT, plan)
    checks, selected = check_thresholds(frame, plan)
    checks.to_csv(args.output_dir / "threshold_checks.csv", index=False, lineterminator="\n")
    pd.DataFrame(selected).to_csv(args.output_dir / "selected_thresholds.csv", index=False, lineterminator="\n")
    code = ["src/calibrate_stage3.py", "src/betting_risk.py", "src/ltt_thresholds.py"]
    audit = {"code_sha256": {p: file_sha256(ROOT / p) for p in code}, "test_evaluated": False,
             "rows": len(frame), "groups_per_format": frame.groupby("layout").case_id.nunique().to_dict(),
             "environment": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__, "scipy": scipy.__version__}}
    selection = args.output_dir / "selection.json"
    write_json(selection, {"plan": plan, "audit": audit, "selected": selected})
    selection.with_suffix(".sha256").write_bytes((file_sha256(selection) + "\n").encode("ascii"))
    print(f"Candidates: {plan['candidates']}; joint checks: {plan['family_size']}; cutoff: {plan['cutoff']:.10g}")
    print(pd.DataFrame(selected).groupby(["checker", "target", "status"]).size().to_string())


if __name__ == "__main__":
    main()
