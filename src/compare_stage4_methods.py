"""Diagnose calibration and compare frozen decisions on the same test examples."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from evaluate_stage3_test import load_test_scores
from stage3_scores import METHODS, ROOT


def ece10(confidence, correct):
    """Top-label ECE on all verdicts, including those later withheld."""
    p = np.asarray(confidence, dtype=float)
    y = np.asarray(correct, dtype=float)
    if (p.ndim != 1 or not p.size or p.shape != y.shape or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1)) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Expected paired probabilities and binary outcomes")
    # Same right-closed intervals as the baseline, including zero in bin 1.
    bins = np.searchsorted(np.linspace(0, 1, 11)[1:], p, side="left")
    return np.abs(np.bincount(bins, weights=p - y)).sum() / len(p)


def comparison(scores, test):
    metrics = pd.read_csv(test / "summary.csv", float_precision="round_trip")
    decisions = pd.read_csv(test / "test_summary.csv", float_precision="round_trip")
    decisions = decisions.query("checker == 'betting' and target == 0.3")
    rows = []
    for layout, data in scores.groupby("layout"):
        for method in METHODS:
            ece = None if method in {"margin", "negative_entropy"} else ece10(data[method], data.correct)
            rows.append(dict(layout=layout, method=method, ece10=ece))
    keys = ["layout", "method"]
    table = pd.DataFrame(rows).merge(metrics, on=keys, validate="one_to_one")
    table = table.merge(decisions.drop(columns="label"), on=keys, validate="one_to_one")
    if len(table) != 2 * len(METHODS):
        raise ValueError("Missing method or format in test summary")
    return table


def agreement_model(params, threshold):
    """Undo standardization to express the log odds in original units."""
    model = params["regressions"]["lr_margin_agreement"]
    weights = np.array(model["coef"]) / model["scale"]
    intercept = model["intercept"] - weights @ model["mean"]
    boundary = (logit(threshold) - intercept) / weights[0]
    return dict(intercept=intercept, margin=weights[0], agreement=weights[1],
                threshold=threshold, margin_if_different=boundary,
                margin_if_same=boundary - weights[1] / weights[0])


def paired_analysis(scores, thresholds):
    views = {k: v.set_index("unique_id", verify_integrity=True).sort_index()
             for k, v in scores.groupby("layout")}
    text, table = views["text"], views["table"]
    if not text.label.equals(table.label):
        raise ValueError("Unpaired test verdicts")
    same = text.prediction == table.prediction
    both_wrong = ~text.correct & ~table.correct
    t = thresholds["margin"]
    a, b = text.margin >= t, table.margin >= t
    summary = dict(pairs=len(text), different=int((~same).sum()),
                   both_correct=int((text.correct & table.correct).sum()),
                   only_text_correct=int((text.correct & ~table.correct).sum()),
                   only_table_correct=int((~text.correct & table.correct).sum()),
                   both_wrong=int(both_wrong.sum()), different_both_wrong=int((~same & both_wrong).sum()),
                   margin_both=int((a & b).sum()), margin_text_only=int((a & ~b).sum()),
                   margin_table_only=int((b & ~a).sum()), margin_neither=int((~a & ~b).sum()),
                   margin_both_different=int((a & b & ~same).sum()))
    for layout, data in views.items():
        base = data.lr_margin >= thresholds["lr_margin"]
        extended = data.lr_margin_agreement >= thresholds["lr_margin_agreement"]
        dropped = base & ~extended
        refutes = data.label.eq("REFUTES")
        accepted = data.margin >= t
        summary[layout] = dict(dropped=int(dropped.sum()), dropped_same=int((dropped & same).sum()),
                               dropped_correct=int((dropped & data.correct).sum()),
                               added=int((extended & ~base).sum()),
                               refutes_total=int(refutes.sum()),
                               refutes_correct=int((refutes & data.correct).sum()),
                               refutes_accepted=int((refutes & accepted).sum()),
                               refutes_kept_correct=int((refutes & accepted & data.correct).sum()),
                               refutes_as_supports=int((refutes & accepted & data.prediction.eq("SUPPORTS")).sum()))
    return summary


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
    params = json.loads((results / "stage3/fit_parameters.json").read_text())
    fit = pd.read_csv(results / "stage2_scores.csv").query("split == 'fit'")
    fit_stats = fit.groupby("agreement").agg(count=("correct", "size"), correct=("correct", "sum"),
                                             mean_margin=("margin", "mean")).reset_index()
    diagnostics = dict(fit=fit_stats.to_dict("records"),
                       model=agreement_model(params, thresholds["lr_margin_agreement"]),
                       test=paired_analysis(scores, thresholds))
    table = comparison(scores, results / "stage3_final_test")
    output = results / "stage4_methods"
    output.mkdir(exist_ok=True)
    table.to_csv(output / "comparison.csv", index=False, lineterminator="\n")
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
    for layout, rows in scores.groupby("layout"):
        accepted = rows[list(thresholds)].ge(pd.Series(thresholds), axis="columns")
        print("Test:", layout, "examples", len(rows), "cascade second calls", rows.second_call.sum())
        print("Maximum ECL score change", (rows.temperature - rows.ecl).abs().max())
        print("ECL decisions changed", accepted.temperature.ne(accepted.ecl).sum())
        print(pd.crosstab([accepted.lr_margin, accepted.lr_margin_agreement], rows.correct))


if __name__ == "__main__":
    main()
