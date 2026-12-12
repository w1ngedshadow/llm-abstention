"""Интервалы риска и охвата на итоговом тесте при фиксированных порогах."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from evaluate_stage3_test import load_test_scores
from plot_stage4_statistics import plot_coverage, plot_curves, plot_nei
from stage3_scores import ROOT

TEST = ROOT / "results/stage3_final_test"
OUTPUT = ROOT / "results/stage4_statistics"
REPEATS = 10_000
SEED = 43


def page_weights(n_pages, repeats=REPEATS, seed=SEED):
    """Каждая строка задаёт, сколько раз каждая страница попала в повтор."""
    draws = np.random.default_rng(seed).integers(0, n_pages, size=(repeats, n_pages))
    return np.array([np.bincount(row, minlength=n_pages) for row in draws])


def ratio(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def bounds(values):
    valid = values[np.isfinite(values)]
    return np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)


def bootstrap(frame, pages, weights):
    # Даже если на странице нет нужного класса, она остаётся в выборке с нулевыми числами.
    counts = frame.groupby("page_key").agg(total=("accepted", "size"), accepted=("accepted", "sum"),
                                            errors=("error", "sum")).reindex(pages, fill_value=0)
    n, a, e = (weights @ counts.to_numpy(dtype=np.int64)).T
    return ratio(a, n), ratio(e, a)


def summarize(frame, pages, weights):
    n, a, e = len(frame), int(frame.accepted.sum()), int(frame.error.sum())
    if a:
        coverage, risk = bootstrap(frame, pages, weights)
    else:
        coverage, risk = np.zeros(len(weights)), np.full(len(weights), np.nan)
    cl, ch = bounds(coverage)
    rl, rh = bounds(risk)
    row = dict(total=n, accepted=a, errors=e, coverage=a/n, risk=e/a if a else np.nan,
               coverage_low=cl, coverage_high=ch, risk_low=rl, risk_high=rh,
               valid_risk_draws=np.isfinite(risk).sum())
    return row, coverage, risk


def paired_differences(layout, paired):
    base, extended = paired["lr_margin"], paired["lr_margin_agreement"]
    rows = []
    for i, metric in enumerate(["coverage", "risk"], start=1):
        # Сначала берём разность в каждом повторе и только потом процентили.
        delta = extended[i] - base[i]
        low, high = bounds(delta)
        rows.append(dict(layout=layout, metric=metric, method="lr_margin_agreement",
                         reference="lr_margin", checker="betting", target=.30,
                         difference=extended[0][metric] - base[0][metric],
                         low=low, high=high, valid_draws=np.isfinite(delta).sum()))
    return rows


def analyze(scores, selected):
    pages = sorted(scores.page_key.unique())
    weights = page_weights(len(pages))
    baseline = dict(checker="baseline", method="always_answer", target=None, threshold=None)
    rows, differences = [], []
    for layout, frame in scores.groupby("layout"):
        paired = {}
        for choice in [baseline, *selected]:
            method, t = choice["method"], choice["threshold"]
            checker, target = choice["checker"], choice["target"]
            if method == "always_answer":
                take = np.ones(len(frame), dtype=bool)
            elif t is None:
                take = np.zeros(len(frame), dtype=bool)
            else:
                take = frame[method] >= t
            scored = frame.assign(accepted=take, error=take & ~frame.correct)
            for label, part in [("ALL", scored), *scored.groupby("label")]:
                row, cov, risk = summarize(part, pages, weights)
                rows.append(dict(layout=layout, checker=checker, target=target, method=method,
                                 threshold=t, label=label, **row))
                if checker == "betting" and target == .30 and label == "ALL":
                    if method in ("lr_margin", "lr_margin_agreement"):
                        paired[method] = (row, cov, risk)
        differences.extend(paired_differences(layout, paired))
    return pd.DataFrame(rows), pd.DataFrame(differences)


def check_totals(results):
    saved = pd.concat([pd.read_csv(TEST / f) for f in ["test_summary.csv", "test_by_class.csv"]])
    keys = ["layout", "checker", "target", "method", "label"]
    columns = keys + ["total", "accepted", "errors", "coverage", "risk"]
    pd.testing.assert_frame_equal(results[columns].sort_values(keys).reset_index(drop=True),
                                  saved[columns].sort_values(keys).reset_index(drop=True),
                                  check_dtype=False, atol=1e-12, rtol=0)


def main(output):
    if output.exists():
        raise FileExistsError("Choose a new --output-dir to preserve previous results")
    scores, selection, hashes = load_test_scores()
    if hashes != json.loads((TEST / "input_hashes.json").read_text()):
        raise ValueError("Inputs differ from the original test evaluation")
    inputs = pd.read_json(ROOT / "data/stage3/test_inputs.jsonl", lines=True)
    scores["page_key"] = scores.unique_id.map(inputs.set_index("unique_id").page_key)
    if scores.page_key.isna().any() or scores.page_key.nunique() != 200:
        raise ValueError("Missing or unexpected test pages")

    results, differences = analyze(scores, selection["selected"])
    check_totals(results)
    totals = results[results.label.eq("ALL")]
    margin = totals[(totals.method == "margin") & (totals.checker == "betting") & (totals.target == .30)]
    threshold = margin.threshold.unique().item()
    nei = pd.read_csv(ROOT / "results/stage4_nei/cases.csv", float_precision="round_trip")
    if not np.array_equal(nei.accepted_margin, nei.margin >= threshold):
        raise ValueError("NEI decisions differ from the frozen threshold")
    curves = pd.read_csv(TEST / "empirical_curves.csv")

    output.mkdir(parents=True)
    results.to_csv(output / "intervals.csv", index=False, lineterminator="\n")
    differences.to_csv(output / "paired_differences.csv", index=False, lineterminator="\n")
    plot_coverage(totals, output / "certified_coverage.png")
    plot_curves(curves, totals, output / "risk_coverage.png")
    plot_nei(nei, threshold, output / "nei_margin.png")
    print(f"Verified {len(results)} rows. Results: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    main(parser.parse_args().output_dir)
