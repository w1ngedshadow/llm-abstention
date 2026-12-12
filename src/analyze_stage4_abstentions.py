"""Count correct and incorrect verdicts withheld by the frozen betting rules."""
import json

import pandas as pd

from evaluate_stage3_test import load_test_scores
from stage3_scores import ROOT


def main():
    scores, selection, hashes = load_test_scores()
    previous = ROOT / "results/stage3_final_test"
    if hashes != json.loads((previous / "input_hashes.json").read_text()):
        raise ValueError("Inputs differ from the frozen test evaluation")
    thresholds = {item["method"]: item["threshold"] for item in selection["selected"]
                  if item["checker"] == "betting" and item["target"] == 0.3
                  and item["threshold"] is not None}
    reference = pd.read_csv(previous / "test_by_class.csv")
    reference = reference.query("checker == 'betting' and target == 0.3").set_index(
        ["method", "layout", "label"])
    inputs = pd.read_json(ROOT / "data/stage3/test_inputs.jsonl", lines=True).set_index("unique_id")
    views = {layout: rows.set_index("unique_id") for layout, rows in scores.groupby("layout")}
    summary, cases = [], []
    for layout, frame in views.items():
        other = views["table" if layout == "text" else "text"].reindex(frame.index)
        for method, threshold in thresholds.items():
            refused = frame[method] < threshold
            other_accepts = other[method] >= threshold
            lost = refused & frame.correct
            if method == "margin":
                examples = frame.loc[lost, ["layout", "label", "prediction", "margin"]].copy()
                examples["other_prediction"] = other.prediction
                examples["other_margin"] = other.margin
                examples["other_accepted"] = other_accepts
                cases.append(examples.join(inputs[["claim", "evidence"]]))
            for label, group in [("ALL", frame), *frame.groupby("label")]:
                idx = group.index
                total_refused = int(refused.loc[idx].sum())
                correct_refused = int(lost.loc[idx].sum())
                errors_refused = total_refused - correct_refused
                if label != "ALL":
                    ref = reference.loc[method, layout, label]
                    if (len(group) - total_refused != ref.accepted
                            or (~group.correct).sum() - errors_refused != ref.errors):
                        raise ValueError(f"Mismatch for {method}, {layout}, {label}")
                summary.append(dict(method=method, layout=layout, label=label,
                                    total=len(group), correct_before=group.correct.sum(),
                                    refused=total_refused, correct_refused=correct_refused,
                                    errors_refused=errors_refused,
                                    correct_share_of_refusals=correct_refused / total_refused
                                    if total_refused else None,
                                    lost_share_of_correct=correct_refused / group.correct.sum()
                                    if group.correct.any() else None,
                                    also_correct_other=(lost & other.correct).loc[idx].sum(),
                                    accepted_correct_other=(lost & other.correct & other_accepts).loc[idx].sum(),
                                    accepted_wrong_other=(lost & ~other.correct & other_accepts).loc[idx].sum()))
    output = ROOT / "results/stage4_abstentions"
    output.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    pd.concat(cases).to_csv(output / "margin_cases.csv")


if __name__ == "__main__":
    main()
