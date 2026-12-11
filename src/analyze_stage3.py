"""Графики и описательные метрики на уже просмотренных данных второго этапа."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ltt_thresholds import ROOT, METHODS, require, write_json, file_sha256


def risk_coverage_curve(scores, errors):
    frame = pd.DataFrame({"score": scores, "error": errors})
    require(len(frame) > 0 and np.isfinite(frame.score).all(), "Invalid curve input")
    require(set(frame.error) <= {0, 1}, "Error must be binary")
    # Одинаковые оценки принимаются вместе: правило score >= threshold.
    groups = frame.groupby("score").error.agg(["size", "sum"]).sort_index(ascending=False)
    accepted, wrong = groups["size"].cumsum(), groups["sum"].cumsum()
    return pd.DataFrame({"threshold": groups.index, "answered": accepted.to_numpy(),
                         "errors": wrong.to_numpy(), "coverage": accepted.to_numpy() / len(frame),
                         "risk": (wrong / accepted).to_numpy()})


def page_bootstrap_interval(frame, accepted, repetitions=2000, seed=43):
    """Описательный percentile CI: пересэмплируем страницы целиком, не строки."""
    counts = frame[["page_key"]].assign(accepted=np.asarray(accepted, dtype=int),
                                       errors=np.asarray(accepted, dtype=int) * frame.error.to_numpy())
    counts = counts.groupby("page_key", sort=True).sum()
    a, e = counts.accepted.to_numpy(), counts.errors.to_numpy()
    if not a.sum():
        return None, None, 0
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(a), size=(repetitions, len(a)))
    total_a, total_e = a[indices].sum(axis=1), e[indices].sum(axis=1)
    valid = total_a > 0
    risks = total_e[valid] / total_a[valid]
    low, high = np.quantile(risks, [0.025, 0.975])
    return float(low), float(high), int((~valid).sum())


def plot_curves(curves, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, split in zip(axes, ["calibration", "test"]):
        for method in METHODS:
            part = curves[(curves.split == split) & (curves.method == method) & (curves.layout == "text")]
            ax.step(part.coverage, part.risk, where="pre", label=method, linewidth=1.5)
        ax.axhline(.30, color="gray", linestyle="--", linewidth=1)
        ax.set(title=split + " (exploratory)", xlabel="Coverage", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Observed selective risk")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Text answers: empirical risk–coverage (no certificate)")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_certified(selected, destination):
    part = selected[(selected.scenario == "original_cases") & (selected.correction == "per_checker")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, alpha in zip(axes, [.10, .25, .30]):
        for checker, marker in [("HB", "x"), ("betting", "o")]:
            rows = part[(part.target == alpha) & (part.checker == checker)].set_index("method").reindex(METHODS)
            ax.plot(range(len(METHODS)), rows.calibration_coverage, marker=marker, label=checker)
        ax.set_title(f"Target risk {alpha:.0%}")
        ax.set_xticks(range(len(METHODS)), ["raw", "margin", "−entropy", "temp", "LR m", "LR m+a"], rotation=30)
        ax.set_ylim(-.015, .30)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Calibration coverage passing the check")
    axes[-1].legend()
    fig.suptitle("Original case groups: conditional on iid; 411 checks per procedure")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "results/stage3_checks/selection.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage3_analysis")
    args = parser.parse_args()
    require(not args.output_dir.exists(), "Output exists; choose a fresh directory")
    require(file_sha256(args.selection) == args.selection.with_suffix(".sha256").read_text().strip(),
            "Selection was modified")
    frozen = json.loads(args.selection.read_text(encoding="utf-8"))
    from compare_risk_controls import validate_plan
    validate_plan(frozen["plan"])
    scores = pd.read_csv(ROOT / "results/stage2_scores.csv")
    pages = pd.read_csv(ROOT / "data/stage3/stage2_pages.csv")
    scores = scores.merge(pages[["unique_id", "page_key"]], on="unique_id", validate="one_to_one")
    predictions = pd.read_csv(ROOT / "results/stage2_predictions.csv")
    curves, class_rows, confusion, format_rows = [], [], [], []
    choices = [{"scenario": "reference", "checker": "none", "method": "answer_all", "target": None,
                "threshold": None, "correction": "none"}] + frozen["selected"]
    for split in ["calibration", "test"]:
        part = scores[scores.split == split].copy()
        for layout, prediction in [("text", "prediction"), ("table", "table_prediction")]:
            part["error"] = (part[prediction] != part.label).astype(int)
            for method in METHODS:
                curve = risk_coverage_curve(part[method], part.error)
                curves.append(curve.assign(split=split, layout=layout, method=method))
            for agreement, group in part.groupby("agreement"):
                format_rows.append({"split": split, "layout": layout, "agreement": agreement,
                                    "total": len(group), "errors": int(group.error.sum()),
                                    "risk": float(group.error.mean())})
            for choice in choices:
                method = choice["method"]
                accepted = np.ones(len(part), dtype=bool) if method == "answer_all" else (
                    np.zeros(len(part), dtype=bool) if choice["threshold"] is None else
                    part[method].to_numpy() >= choice["threshold"])
                # Для calibration показываем именно группы соответствующего сценария.
                if split == "calibration" and choice["scenario"] == "page_disjoint_subset":
                    scenario_mask = part.case_id.isin(frozen["clean_calibration_cases"]).to_numpy()
                else:
                    scenario_mask = np.ones(len(part), dtype=bool)
                for label in ["ALL", "SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]:
                    mask = scenario_mask & (np.ones(len(part), dtype=bool) if label == "ALL" else
                                             part.label.to_numpy() == label)
                    frame = part.loc[mask]
                    accept = accepted[mask]
                    n, a = len(frame), int(accept.sum())
                    e = int(frame.error.to_numpy()[accept].sum())
                    # Интервалы нужны только для основного сравнения, на старом test.
                    ci = (None, None, 0)
                    if split == "test" and (choice["scenario"] == "reference" or (
                        choice["scenario"] == "original_cases" and choice["correction"] == "per_checker")):
                        ci = page_bootstrap_interval(frame, accept)
                    class_rows.append({**choice, "split": split, "layout": layout, "label": label,
                        "total": n, "answered": a, "errors": e, "coverage": a / n if n else None,
                        "risk": e / a if a else None, "ci95_low": ci[0], "ci95_high": ci[1],
                        "bootstrap_empty_draws": ci[2], "class_guarantee": False,
                        "table_guarantee": False})
                if choice["scenario"] in ["reference", "original_cases"] and choice["correction"] in ["none", "per_checker"]:
                    taken = part.loc[accepted & scenario_mask]
                    for (label, pred), group in taken.groupby(["label", prediction]):
                        confusion.append({**choice, "split": split, "layout": layout,
                                          "label": label, "prediction": pred, "count": len(group)})
    args.output_dir.mkdir(parents=True)
    curves = pd.concat(curves, ignore_index=True)
    curves.to_csv(args.output_dir / "risk_coverage.csv", index=False)
    pd.DataFrame(class_rows).to_csv(args.output_dir / "by_class.csv", index=False)
    pd.DataFrame(confusion).to_csv(args.output_dir / "confusion.csv", index=False)
    pd.DataFrame(format_rows).to_csv(args.output_dir / "format_agreement.csv", index=False)
    costs = predictions.groupby(["split", "layout"]).seconds_per_example.agg(["size", "sum", "mean"]).reset_index()
    costs.to_csv(args.output_dir / "inference_costs.csv", index=False)
    plot_curves(curves, args.output_dir / "risk_coverage.png")
    plot_certified(pd.DataFrame(frozen["selected"]), args.output_dir / "certified_coverage.png")
    metadata = pd.read_json(ROOT / "data/stage2_splits.jsonl", lines=True)
    errors = scores[(scores.split == "test") & (scores.label == "NOT ENOUGH INFO") &
                    (scores.prediction != scores.label)].sort_values(["margin", "unique_id"], ascending=[False, True])
    errors = errors.drop_duplicates("case_id").head(5)
    examples = errors.merge(metadata[["unique_id", "claim", "evidence"]], on="unique_id", validate="one_to_one")
    examples.to_json(args.output_dir / "nei_error_examples.jsonl", orient="records", lines=True, force_ascii=False)
    write_json(args.output_dir / "analysis_audit.json", {"selection_sha256": file_sha256(args.selection),
        "bootstrap": "2000 whole-page draws, seed 43, percentile 95%; descriptive, not risk certificates",
        "curves": "All tied scores accepted together; test curves are exploratory, not threshold tuning",
        "labels": "True class; coverage denominator is all examples of that class",
        "table": "Same acceptance mask from text-derived scores; table risk is descriptive only",
        "new_final_test_read": False})
    print(f"Analysis saved: {args.output_dir}")


if __name__ == "__main__":
    main()
