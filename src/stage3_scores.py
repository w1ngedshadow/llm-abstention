"""Оценки уверенности для текстового и табличного ответов Qwen."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import entr, log_softmax, rel_entr, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LABELS = np.array(["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"])
LOGITS = ["logit_A", "logit_B", "logit_C"]
METHODS = ["margin", "raw_confidence", "negative_entropy", "temperature", "ecl",
           "lr_margin", "lr_margin_agreement", "lr_logits", "lr_probs",
           "lr_logits_margin", "lr_logits_margin_agreement", "lr_distributions", "cascade"]


def paired_views(data):
    views = {}
    for layout in ("text", "table"):
        view = data.loc[data.layout == layout].set_index("unique_id", verify_integrity=True).sort_index()
        if view.empty or not np.isfinite(view[LOGITS]).all().all():
            raise ValueError(f"Missing or invalid logits for {layout}")
        predicted = LABELS[view[LOGITS].to_numpy().argmax(axis=1)]
        if not np.array_equal(predicted, view.prediction):
            raise ValueError("Prediction and logits disagree")
        views[layout] = view
    metadata = ["case_id", "split", "label"]
    if not views["table"][metadata].equals(views["text"][metadata]):
        raise ValueError("Each example needs matching metadata for both layouts")
    return views


def features(primary, other):
    z = primary[LOGITS].to_numpy()
    p = softmax(z, axis=1)
    q = softmax(other[LOGITS].to_numpy(), axis=1)
    ordered = np.sort(z, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    agreement = (p.argmax(axis=1) == q.argmax(axis=1)).astype(float)
    midpoint = (p + q) / 2
    js = (rel_entr(p, midpoint) + rel_entr(q, midpoint)).sum(axis=1) / 2
    return {
        "lr_margin": margin[:, None], "lr_margin_agreement": np.c_[margin, agreement],
        "lr_logits": z, "lr_probs": p, "lr_logits_margin": np.c_[z, margin],
        "lr_logits_margin_agreement": np.c_[z, margin, agreement],
        "lr_distributions": np.c_[z, margin, agreement, p - q, js],
    }


def fit_temperatures(source, target, correct, label_index):
    z = source["lr_logits"]
    target_z = target["lr_logits"]
    # Auxiliary head estimates the probability of a correct verdict in each view.
    head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    head.fit(source["lr_logits_margin"], correct)
    quality = [head.predict_proba(x["lr_logits_margin"])[:, 1] for x in (source, target)]
    centers = (np.arange(10) + 0.5) / 10

    def objective(log_t, weight):
        t = np.exp(log_t)
        log_p = log_softmax(z / t, axis=1)
        nll = -log_p[np.arange(len(z)), label_index].mean()
        if weight == 0:
            return nll
        means = []
        for confidence, proxy in zip((np.exp(log_p.max(axis=1)),
                                      softmax(target_z / t, axis=1).max(axis=1)), quality):
            memberships = softmax(-0.5 * ((confidence[:, None] - centers) / 0.1) ** 2, axis=1)
            mass = memberships.sum(axis=0)
            means.append((memberships.T @ proxy) / mass)
        penalty = np.average(np.abs(means[0] - means[1]), weights=mass)
        return nll + weight * penalty

    return [np.exp(minimize_scalar(objective, args=(w,), bounds=(-7, 7),
                                   method="bounded").x) for w in (0, 1)]


def score_with_models(data):
    views = paired_views(data)
    text, table = views["text"], views["table"]
    fit = text.split.eq("fit").to_numpy()
    if set(text.case_id[fit]) & set(text.case_id[~fit]):
        raise ValueError("fit groups also appear in evaluation")
    source = features(text[fit], table[fit])
    target = features(table[fit], text[fit])
    correct = text.prediction[fit] == text.label[fit]
    indices = pd.Index(LABELS).get_indexer(text.label[fit])
    if (indices < 0).any():
        raise ValueError("Unknown fit label")
    temperature, ecl = fit_temperatures(source, target, correct, indices)
    models = {}
    for name, x in source.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x, correct)
        models[name] = model
    gate = np.quantile(models["lr_logits_margin"].predict_proba(source["lr_logits_margin"])[:, 1], 0.25)
    frames = []
    for layout, other in [("text", table), ("table", text)]:
        primary = views[layout]
        x = features(primary, other)
        p = x["lr_probs"]
        rows = primary[["case_id", "split", "label", "prediction"]].copy()
        rows["layout"] = layout
        rows["correct"] = primary.prediction == primary.label
        rows["margin"] = x["lr_margin"][:, 0]
        rows["raw_confidence"] = p.max(axis=1)
        rows["negative_entropy"] = -entr(p).sum(axis=1)
        for name, t in [("temperature", temperature), ("ecl", ecl)]:
            rows[name] = softmax(x["lr_logits"] / t, axis=1).max(axis=1)
        for name, model in models.items():
            rows[name] = model.predict_proba(x[name])[:, 1]
        rows["second_call"] = rows.lr_logits_margin <= gate
        rows["cascade"] = np.where(rows.second_call, rows.lr_distributions, rows.lr_logits_margin)
        rows["seconds_first"] = primary.seconds_per_example
        rows["seconds_second"] = other.seconds_per_example
        frames.append(rows.reset_index())
    return pd.concat(frames, ignore_index=True), (temperature, ecl, gate), models


def score(data):
    rows, params, _ = score_with_models(data)
    return rows, params


def summarize(scores, output):
    curves, summary = [], []
    for layout, rows in scores.loc[scores.split == "test"].groupby("layout"):
        for method in METHODS:
            grouped = rows.groupby(method).correct.agg(["size", "sum"]).sort_index(ascending=False)
            counts = grouped.cumsum()
            risk = 1 - counts["sum"] / counts["size"]
            coverage = counts["size"] / len(rows)
            curves.append(pd.DataFrame({"layout": layout, "method": method, "threshold": grouped.index,
                                        "coverage": coverage, "risk": risk}).reset_index(drop=True))
            calls = np.full(len(rows), method in {"lr_margin_agreement", "lr_logits_margin_agreement",
                                                  "lr_distributions"})
            if method == "cascade":
                calls = rows.second_call.to_numpy()
            row = dict(layout=layout, method=method, aurc=np.average(risk, weights=grouped["size"]),
                       mean_calls=1 + calls.mean(),
                       mean_seconds=(rows.seconds_first + calls * rows.seconds_second).mean())
            if method not in {"margin", "negative_entropy"}:
                row["brier"] = np.mean((rows[method] - rows.correct.astype(float)) ** 2)
            summary.append(row)
    curves = pd.concat(curves, ignore_index=True)
    curves.to_csv(output / "empirical_curves.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, layout in zip(axes, ("text", "table")):
        for method in ("lr_margin", "lr_margin_agreement", "lr_logits", "lr_distributions", "cascade"):
            points = curves[(curves.layout == layout) & (curves.method == method)]
            ax.plot(points.coverage, points.risk, label=method, linewidth=1)
        ax.set(title=layout, xlabel="Coverage", xlim=(0, 1))
    axes[0].set_ylabel("Empirical risk")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "risk_coverage.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/stage2_predictions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/stage3")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    scores, params = score(pd.read_csv(args.predictions))
    scores.to_csv(args.output / "scores.csv", index=False)
    summarize(scores, args.output)
    print("T, T_ECL, gate:", params)
