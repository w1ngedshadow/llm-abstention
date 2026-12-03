"""Оценка test только по уже зафиксированным порогам LTT."""
import argparse
import json
from pathlib import Path

import pandas as pd

from ltt_thresholds import (ROOT, file_sha256, load_errors, load_metadata, load_scores,
                            require, validate_correct_column, write_json)


def evaluate(selection, scores_path, splits_path, predictions_path):
    plan = selection["plan"]
    # Не допускаем подмену оценок или предсказаний между выбором порогов и test.
    for name, path in [("scores", scores_path), ("splits", splits_path), ("predictions", predictions_path)]:
        require(file_sha256(path) == selection["audit"]["input_sha256"][name], f"Changed {name} input")
    metadata = load_metadata(splits_path, plan["max_group_size"], include_test=True)
    scores = load_scores(scores_path, metadata, "test")
    require(set(scores.method) == set(plan["thresholds"]), "Test methods differ from plan")
    errors = load_errors(predictions_path, metadata, "test")
    validate_correct_column(scores_path, errors)
    expected = {(m, a) for m in plan["thresholds"] for a in plan["targets"]}
    selected = selection["selected"]
    require(len(selected) == len(expected) and {(r["method"], r["target"]) for r in selected} == expected,
            "Incomplete frozen selection")
    rows = []
    for chosen in selected:
        method, alpha, threshold = chosen["method"], chosen["target"], chosen["threshold"]
        frame = errors.merge(scores.loc[scores.method == method], on="unique_id", validate="one_to_one")
        if chosen["status"] == "no_certified_threshold":
            require(threshold is None, "Unexpected threshold for failed certification")
            # Явная резервная политика: отказ всем, риск не определён.
            accepted = frame.iloc[:0]
            status = "abstain_all_no_certified_threshold"
        else:
            require(chosen["status"] == "certified_under_assumptions", "Unknown selection status")
            require(threshold in plan["thresholds"][method] and chosen["certified"]
                    and chosen["p_value"] <= selection["audit"]["bonferroni_cutoff"], "Invalid frozen threshold")
            accepted = frame.loc[frame.score >= threshold]
            status = "frozen_threshold"
        answered, wrong = len(accepted), int(accepted.error.sum())
        rows.append({"method": method, "target": alpha, "threshold": threshold, "status": status,
                     "total": len(frame), "n_groups": frame.case_id.nunique(),
                     "answered": answered, "errors": wrong,
                     "risk": wrong / answered if answered else None, "coverage": answered / len(frame)})
    rows.append({"method": "answer_all", "target": None, "threshold": None, "status": "reference",
                 "total": len(errors), "n_groups": errors.case_id.nunique(), "answered": len(errors),
                 "errors": int(errors.error.sum()), "risk": float(errors.error.mean()), "coverage": 1.0})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "results/ltt/selection.json")
    parser.add_argument("--scores", type=Path, default=ROOT / "results/stage2_scores.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/stage2_splits.jsonl")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/stage2_predictions.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/ltt_test")
    args = parser.parse_args()
    require(not args.output_dir.exists(), "Test output already exists; refusing to overwrite")
    frozen_sha = args.selection.with_suffix(".sha256").read_text(encoding="ascii").strip()
    require(file_sha256(args.selection) == frozen_sha, "Frozen selection was modified")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    rows = evaluate(selection, args.scores, args.splits, args.predictions)
    args.output_dir.mkdir(parents=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "test_summary.csv", index=False)
    write_json(args.output_dir / "test_audit.json", {"selection_sha256": frozen_sha,
               "input_sha256": selection["audit"]["input_sha256"],
               "thresholds_reselected": False, "test_evaluated": True})
    print(table[["method", "target", "answered", "errors", "risk", "coverage"]].to_string(index=False))


if __name__ == "__main__":
    main()
