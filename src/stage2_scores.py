"""Расчёт оценок уверенности по сохранённым предсказаниям Qwen."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax, entr
from sklearn.linear_model import LogisticRegression


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    predictions = pd.read_csv(results / "stage2_predictions.csv")
    keys = ["unique_id", "case_id", "split", "label"]
    text = predictions.loc[predictions.layout == "text"]
    table = predictions.loc[predictions.layout == "table", keys + ["prediction"]]
    rows = text.merge(table.rename(columns={"prediction": "table_prediction"}),
                      on=keys, validate="one_to_one", how="outer")
    if len(rows) != len(text) or len(rows) != len(table):
        raise ValueError("Для каждого примера нужны оба формата.")

    scores = rows[keys + ["prediction", "table_prediction"]].copy()
    scores["correct"] = scores.prediction == scores.label
    scores["agreement"] = (scores.prediction == scores.table_prediction).astype(int)
    logits = rows[["logit_A", "logit_B", "logit_C"]].to_numpy(dtype=float)
    probabilities = softmax(logits, axis=1)
    scores["raw_confidence"] = probabilities.max(axis=1)
    sorted_logits = np.sort(logits, axis=1)
    scores["margin"] = sorted_logits[:, -1] - sorted_logits[:, -2]
    scores["entropy"] = entr(probabilities).sum(axis=1)
    scores["negative_entropy"] = -scores.entropy

    fit = scores.split == "fit"
    fit_logits = logits[fit]
    labels = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}
    fit_labels = scores.loc[fit, "label"].map(labels).to_numpy()

    def nll(log_temperature):
        log_probs = log_softmax(fit_logits / np.exp(log_temperature), axis=1)
        return -log_probs[np.arange(len(fit_labels)), fit_labels].mean()

    optimum = minimize_scalar(nll, bounds=(-7, 7), method="bounded")
    temperature = np.exp(optimum.x)
    scores["temperature_confidence"] = softmax(logits / temperature, axis=1).max(axis=1)

    for name, features in [("lr_margin", ["margin"]),
                           ("lr_margin_agreement", ["margin", "agreement"])]:
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        model.fit(scores.loc[fit, features], scores.loc[fit, "correct"])
        scores[name] = model.predict_proba(scores[features])[:, 1]

    scores.to_csv(results / "stage2_scores.csv", index=False)
    print(f"fit: {fit.sum()}, T = {temperature:.6f}, строк: {len(scores)}")


if __name__ == "__main__":
    main()
