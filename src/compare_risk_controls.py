"""Сравнить HB и betting на сохранённых оценках; выбор и оценка — отдельные команды."""
import argparse
import json
import math
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy

from betting_risk import BET_FRACTIONS, betting_log_evalue, group_counts, group_losses
from ltt_thresholds import (ROOT, METHODS, require, write_json, file_sha256, load_metadata,
                            load_scores, load_errors, validate_correct_column, hb_pvalue)
from prepare_stage2_data import ordered_ids

INPUTS = {"scores": ROOT / "results/stage2_scores.csv",
          "splits": ROOT / "data/stage2_splits.jsonl",
          "predictions": ROOT / "results/stage2_predictions.csv",
          "old_plan": ROOT / "results/ltt_plan.json",
          "pages": ROOT / "data/stage3/stage2_pages.csv"}


def input_hashes():
    return {key: file_sha256(path) for key, path in INPUTS.items()}


def make_plan():
    old = json.loads(INPUTS["old_plan"].read_text(encoding="utf-8"))
    require(set(old["thresholds"]) == set(METHODS), "Unexpected methods")
    return {"protocol": "stage3-hb-vs-fixed-mixture-v1", "delta": old["delta"],
            "targets": old["targets"], "thresholds": old["thresholds"],
            "max_group_size": old["max_group_size"], "bet_fractions": BET_FRACTIONS.tolist(),
            "hypotheses_per_checker": old["hypotheses"],
            "corrections": {"per_checker": old["hypotheses"], "joint_checkers": 2 * old["hypotheses"]},
            "scenarios": ["original_cases", "page_disjoint_subset"], "page_selection_seed": 43,
            "selection": "maximum accepted count; smaller threshold breaks ties",
            "primary_answer": "text", "test_usage": "stage2 test is exploratory; no new final test read",
            "assumptions": "Fixed scorers, iid case groups, size <= 4, same population at deployment",
            "multiplicity": "411 per checker or 822 jointly; scenarios are separate exploratory analyses",
            "input_sha256": input_hashes(),
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "scipy": scipy.__version__}}


def validate_plan(plan):
    require(plan["protocol"] == "stage3-hb-vs-fixed-mixture-v1", "Unknown protocol")
    require(plan["input_sha256"] == input_hashes(), "Input changed after plan was frozen")
    require(plan["bet_fractions"] == BET_FRACTIONS.tolist(), "Bet grid changed")
    expected = make_plan()
    for key in expected:
        if key != "environment":
            require(plan[key] == expected[key], f"Plan changed: {key}")


def development_frames():
    meta = load_metadata(INPUTS["splits"], 4)
    errors = load_errors(INPUTS["predictions"], meta)
    validate_correct_column(INPUTS["scores"], errors)
    scores = load_scores(INPUTS["scores"], meta, "calibration")
    require(set(scores.method) == set(METHODS), "Incomplete methods")
    return errors, scores


def clean_calibration_cases(pages, seed):
    excluded = set(pages.loc[pages.split.isin(["fit", "baseline_dev", "baseline_test"]), "page_key"])
    eligible = pages[(pages.split == "calibration") & ~pages.page_key.isin(excluded)]
    chosen = []
    for _, rows in eligible.groupby("page_key", sort=True):
        chosen.append(ordered_ids(rows.case_id.unique(), seed, "stage3-clean-case")[0])
    return set(chosen)


def select_thresholds(checks, delta, corrections):
    selected = []
    keys = ["scenario", "checker", "method", "target"]
    for key, rows in checks.groupby(keys, sort=True):
        for correction, family_size in corrections.items():
            valid = rows[(rows.answered > 0) & (rows.p_value <= delta / family_size)]
            base = dict(zip(keys, key))
            base.update(correction=correction, family_size=family_size, cutoff=delta / family_size)
            if valid.empty:
                base.update(threshold=None, status="no_certified_threshold", calibration_answered=0,
                            calibration_coverage=0.0, calibration_risk=None, p_value=None)
            else:
                row = valid.sort_values(["answered", "threshold"], ascending=[False, True]).iloc[0]
                base.update(threshold=float(row.threshold), status="certified_under_assumptions",
                            calibration_answered=int(row.answered), calibration_coverage=float(row.coverage),
                            calibration_risk=float(row.risk), p_value=float(row.p_value))
            selected.append(base)
    return selected


def run_checks(plan, errors, scores, pages):
    require(set(scores.method) == set(plan["thresholds"]), "Score methods differ from plan")
    clean_cases = clean_calibration_cases(pages, plan["page_selection_seed"])
    scenarios = {"original_cases": set(errors.case_id), "page_disjoint_subset": clean_cases}
    records = []
    for scenario, cases in scenarios.items():
        require(bool(cases), "Empty calibration scenario")
        for method, thresholds in plan["thresholds"].items():
            frame = errors[errors.case_id.isin(cases)].merge(scores[scores.method == method],
                                                            on="unique_id", validate="one_to_one")
            require(len(frame) == len(errors[errors.case_id.isin(cases)]), "Missing calibration scores")
            for threshold in thresholds:
                a, e = group_counts(frame, threshold, plan["max_group_size"])
                answered, wrong = int(a.sum()), int(e.sum())
                for alpha in plan["targets"]:
                    losses = group_losses(a, e, alpha, plan["max_group_size"])
                    log_e = betting_log_evalue(losses, alpha)
                    values = {"HB": hb_pvalue(losses, alpha),
                              "betting": math.exp(min(0.0, -log_e))}
                    for checker, p in values.items():
                        records.append({"scenario": scenario, "checker": checker, "method": method,
                            "target": alpha, "threshold": threshold, "n_groups": len(a),
                            "total": len(frame), "answered": answered, "errors": wrong,
                            "coverage": answered / len(frame), "risk": wrong / answered if answered else None,
                            "p_value": p if answered else 1.0,
                            "log_e_value": log_e if checker == "betting" else None})
    checks = pd.DataFrame(records)
    selected = select_thresholds(checks, plan["delta"], plan["corrections"])
    return checks, selected, sorted(clean_cases)


def evaluate_selected(selected, scores, errors):
    """Только применяем уже выбранный порог; test не может изменить его."""
    results, class_rows = [], []
    choices = selected + [{"scenario": "reference", "checker": "none", "method": "answer_all",
                          "target": None, "correction": "none", "threshold": None,
                          "status": "answer_all"}]
    for row in choices:
        method = row["method"]
        frame = errors.copy() if method == "answer_all" else errors.merge(
            scores[scores.method == method], on="unique_id", validate="one_to_one")
        require(len(frame) == len(errors), "Incomplete test scores")
        accepted = np.ones(len(frame), dtype=bool) if method == "answer_all" else (
            np.zeros(len(frame), dtype=bool) if row["threshold"] is None else
            frame.score.to_numpy() >= row["threshold"])
        base = {key: row[key] for key in ["scenario", "checker", "method", "target", "correction", "threshold"]}
        base["status"] = row["status"]
        for label in ["ALL", "SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]:
            mask = np.ones(len(frame), dtype=bool) if label == "ALL" else frame.label.to_numpy() == label
            n = int(mask.sum())
            n_accepted = int((accepted & mask).sum())
            wrong = int(frame.error.to_numpy()[accepted & mask].sum())
            result = {**base, "label": label, "total": n, "answered": n_accepted, "errors": wrong,
                      "coverage": n_accepted / n if n else None,
                      "risk": wrong / n_accepted if n_accepted else None}
            (results if label == "ALL" else class_rows).append(result)
    return pd.DataFrame(results), pd.DataFrame(class_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check", "evaluate"])
    parser.add_argument("--plan", type=Path, default=ROOT / "results/stage3_plan.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage3_checks")
    parser.add_argument("--selection", type=Path, default=ROOT / "results/stage3_checks/selection.json")
    args = parser.parse_args()
    if args.action == "plan":
        write_json(args.plan, make_plan())
        print(f"Plan saved: {args.plan}")
        return
    require(not args.output_dir.exists(), "Output exists; choose a fresh directory")
    if args.action == "check":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        validate_plan(plan)
        errors, scores = development_frames()
        pages = pd.read_csv(INPUTS["pages"])
        checks, selected, clean_cases = run_checks(plan, errors, scores, pages)
        args.output_dir.mkdir(parents=True)
        checks.to_csv(args.output_dir / "threshold_checks.csv", index=False)
        pd.DataFrame(selected).to_csv(args.output_dir / "selected_thresholds.csv", index=False)
        path = args.output_dir / "selection.json"
        write_json(path, {"plan": plan, "selected": selected, "clean_calibration_cases": clean_cases,
                          "test_evaluated": False})
        path.with_suffix(".sha256").write_text(file_sha256(path) + "\n", encoding="ascii")
        print(pd.DataFrame(selected).groupby(["scenario", "checker", "correction", "status"]).size())
    else:
        require(file_sha256(args.selection) == args.selection.with_suffix(".sha256").read_text().strip(),
                "Frozen selection was modified")
        frozen = json.loads(args.selection.read_text(encoding="utf-8"))
        validate_plan(frozen["plan"])
        meta = load_metadata(INPUTS["splits"], 4, include_test=True)
        errors = load_errors(INPUTS["predictions"], meta, "test")
        validate_correct_column(INPUTS["scores"], errors)
        scores = load_scores(INPUTS["scores"], meta, "test")
        totals, classes = evaluate_selected(frozen["selected"], scores, errors)
        args.output_dir.mkdir(parents=True)
        totals.to_csv(args.output_dir / "test_summary.csv", index=False)
        classes.to_csv(args.output_dir / "test_by_class.csv", index=False)
        write_json(args.output_dir / "audit.json", {"selection_sha256": file_sha256(args.selection),
            "input_sha256": input_hashes(), "evaluation": "Exploratory: stage2 test already inspected",
            "new_final_test_read": False})
        print(totals[(totals.scenario == "original_cases") & (totals.correction == "per_checker")]
              [["checker", "method", "target", "answered", "errors", "risk", "coverage"]].to_string(index=False))


if __name__ == "__main__":
    main()
