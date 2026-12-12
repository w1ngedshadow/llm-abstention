"""Audit insufficient-evidence verdicts under the frozen stage 3 decisions."""
import json

import pandas as pd

from evaluate_stage3_test import load_test_scores
from stage3_scores import LABELS, ROOT

NEI = "NOT ENOUGH INFO"


def main():
    scores, selection, hashes = load_test_scores()
    previous = ROOT / "results/stage3_final_test"
    if hashes != json.loads((previous / "input_hashes.json").read_text()):
        raise ValueError("Test inputs differ from the original evaluation")
    reference = pd.read_csv(previous / "test_by_class.csv")
    rules = {r["method"]: r["threshold"] for r in selection["selected"]
             if r["checker"] == "betting" and r["target"] == 0.3 and r["threshold"] is not None}
    predictions = scores.pivot(index="unique_id", columns="layout", values="prediction")
    agreement = predictions.text.eq(predictions.table)
    inputs = pd.read_json(ROOT / "data/stage3/test_inputs.jsonl", lines=True).set_index("unique_id")
    matrices, summary, details = [], [], []
    for layout, rows in scores.groupby("layout"):
        frame = rows.set_index("unique_id")
        masks = frame[list(rules)].ge(pd.Series(rules), axis="columns")
        nei = frame.label.eq(NEI)
        cases = inputs.loc[frame.index[nei], ["claim", "evidence"]].copy()
        cases["layout"] = layout
        cases["prediction"] = frame.prediction
        cases["agreement"] = agreement
        cases["margin"] = frame.margin
        details.append(cases.join(masks.add_prefix("accepted_")))
        masks["always_answer"] = True
        for method, take in masks.items():
            decisions = frame.prediction.where(take, "ABSTAIN")
            matrix = pd.crosstab(frame.label, decisions).reindex(
                index=LABELS, columns=[*LABELS, "ABSTAIN"], fill_value=0)
            matrices.append(matrix.reset_index().assign(layout=layout, method=method))
            accepted = take & nei
            errors = accepted & ~frame.correct
            summary.append(dict(layout=layout, method=method, total=nei.sum(),
                                accepted=accepted.sum(), errors=errors.sum(),
                                coverage=accepted.sum() / nei.sum(),
                                risk=errors.sum() / accepted.sum() if accepted.any() else None,
                                same_wrong_verdict=(errors & agreement).sum(),
                                nei_predictions_all_classes=decisions.eq(NEI).sum()))
    result = pd.DataFrame(summary)
    expected = reference.loc[reference.label.eq(NEI) & (
        (reference.checker.eq("betting") & reference.target.eq(0.3) & reference.accepted.gt(0))
        | reference.checker.eq("baseline"))]
    keys = ["layout", "method"]
    counts = ["total", "accepted", "errors"]
    pd.testing.assert_frame_equal(result.set_index(keys)[counts].sort_index(),
                                  expected.set_index(keys)[counts].sort_index())
    out = ROOT / "results/stage4_nei"
    out.mkdir(exist_ok=True)
    result.to_csv(out / "summary.csv", index=False)
    pd.concat(matrices).to_csv(out / "confusion.csv", index=False)
    pd.concat(details).to_csv(out / "cases.csv")


if __name__ == "__main__":
    main()
