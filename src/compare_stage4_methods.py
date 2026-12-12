"""Diagnose calibration and compare frozen decisions on the same test examples."""
import json

import pandas as pd

from evaluate_stage3_test import load_test_scores
from stage3_scores import ROOT


def main():
    scores, selection, hashes = load_test_scores()
    results = ROOT / "results"
    if hashes != json.loads((results / "stage3_final_test/input_hashes.json").read_text()):
        raise ValueError("Inputs differ from the original test evaluation")
    checks = pd.read_csv(results / "stage3_calibration/threshold_checks.csv",
                         float_precision="round_trip")
    logits = checks.query("checker == 'betting' and target == 0.3 and method == 'lr_logits'")
    cutoff = selection["plan"]["cutoff"]
    print("Calibration: lr_logits, betting, target 30%, cutoff", cutoff)
    for column in ("p_text", "p_table", "p_joint"):
        print(column, "minimum", logits[column].min(), "passed", logits[column].le(cutoff).sum(),
              "of", len(logits))
    best = logits.loc[logits.p_joint.idxmin()]
    print(best[["threshold", "p_text", "p_table", "risk_text", "risk_table"]].to_string())

    thresholds = {r["method"]: r["threshold"] for r in selection["selected"]
                  if r["checker"] == "betting" and r["target"] == 0.3 and r["threshold"] is not None}
    for layout, rows in scores.groupby("layout"):
        accepted = rows[list(thresholds)].ge(pd.Series(thresholds), axis="columns")
        print("Test:", layout, "examples", len(rows), "cascade second calls", rows.second_call.sum())
        print("Maximum ECL score change", (rows.temperature - rows.ecl).abs().max())
        print("ECL decisions changed", accepted.temperature.ne(accepted.ecl).sum())
        print(pd.crosstab([accepted.lr_margin, accepted.lr_margin_agreement], rows.correct))


if __name__ == "__main__":
    main()
