"""Проверка порогов Learn then Test по группам case_id. Test не оценивается."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}
PROTOCOL = "group-count-ratio-hb-bonferroni-v2"
METHODS = ["raw_confidence", "margin", "negative_entropy", "temperature_confidence",
           "lr_margin", "lr_margin_agreement"]


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_metadata(path, bound, include_test=False):
    require(bound > 0, "Group size bound must be positive")
    frame = pd.read_json(path, lines=True, dtype=False)
    require({"unique_id", "case_id", "split", "label"} <= set(frame), "Missing split columns")
    require(not frame[["unique_id", "case_id", "split"]].isna().any().any(), "Missing identifiers")
    require(not frame.unique_id.duplicated().any(), "Duplicate unique_id in splits")
    require(set(frame.split) == {"fit", "calibration", "test"}, "Expected three splits")
    require(frame.groupby("case_id").split.nunique().max() == 1, "case_id crosses splits")
    require(frame.groupby("case_id").size().max() <= bound, "Group exceeds fixed size bound")
    # Метки, предсказания и оценки test не участвуют в выборе порога.
    parts = ["fit", "calibration", "test"] if include_test else ["fit", "calibration"]
    frame = frame.loc[frame.split.isin(parts),
                      ["unique_id", "case_id", "split", "label"]].copy()
    require(set(frame.label) <= LABELS, "Unknown development label")
    return frame.sort_values("unique_id").reset_index(drop=True)


def metadata_digest(frame):
    return digest(frame.to_dict("records"))


def load_scores(path, metadata, split):
    """Читаем шесть столбцов оценок. Старый длинный формат тоже поддерживается."""
    selected_ids = set(metadata.loc[metadata.split == split, "unique_id"])
    case_by_id = metadata.set_index("unique_id").case_id.to_dict()
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        wide = set(METHODS) <= columns
        require("unique_id" in columns and (wide or {"method", "score"} <= columns),
                "Scores need all six method columns or method,score")
        for row in reader:
            if row["unique_id"] not in selected_ids:
                # В том числе пропускаем test, не разбирая его оценки.
                continue
            if row.get("split"):
                require(row["split"] == split, "Score split disagrees with metadata")
            if row.get("case_id"):
                expected = case_by_id[row["unique_id"]]
                require(row["case_id"] == expected, "Score case_id disagrees with metadata")
            values = [(method, row[method]) for method in METHODS] if wide else [(row["method"], row["score"])]
            for method, value in values:
                score = float(value)
                require(math.isfinite(score), "Scores must be finite")
                require(bool(method.strip()), "Empty method name")
                rows.append({"unique_id": row["unique_id"], "method": method, "score": score})
    require(bool(rows), f"No scores for {split}")
    frame = pd.DataFrame(rows)
    require(not frame.duplicated(["unique_id", "method"]).any(), "Duplicate score")
    for method, group in frame.groupby("method"):
        require(set(group.unique_id) == selected_ids, f"Incomplete {split} scores for {method}")
    return frame.sort_values(["method", "unique_id"]).reset_index(drop=True)


def load_errors(path, metadata, split="calibration"):
    calibration = metadata.loc[metadata.split == split].set_index("unique_id")
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed = {"unique_id", "case_id", "split", "label", "layout", "prediction"}
        require(needed <= set(reader.fieldnames or []), "Missing prediction columns")
        for row in reader:
            if row["unique_id"] not in calibration.index or row["layout"] != "text":
                continue
            expected = calibration.loc[row["unique_id"]]
            require(row["split"] == split and row["case_id"] == expected.case_id,
                    "Prediction metadata mismatch")
            require(row["label"] == expected.label and row["prediction"] in LABELS,
                    "Prediction label mismatch")
            rows.append({"unique_id": row["unique_id"], "case_id": row["case_id"],
                         "label": expected.label, "prediction": row["prediction"],
                         "error": int(row["prediction"] != expected.label)})
    frame = pd.DataFrame(rows)
    require(bool(rows), "No text calibration predictions")
    require(not frame.unique_id.duplicated().any(), "Duplicate calibration prediction")
    require(set(frame.unique_id) == set(calibration.index), "Missing calibration predictions")
    return frame.sort_values("unique_id").reset_index(drop=True)


def validate_correct_column(scores_path, errors):
    """correct и prediction в таблице оценок должны совпадать с текстовым Qwen."""
    expected = errors.set_index("unique_id")
    with Path(scores_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(METHODS) <= set(reader.fieldnames or []):
            return  # Старый длинный формат не содержит correct.
        require({"correct", "prediction", "label"} <= set(reader.fieldnames), "Missing correctness columns")
        for row in reader:
            if row["unique_id"] not in expected.index:
                continue
            original = expected.loc[row["unique_id"]]
            require(row["correct"].lower() in {"true", "false", "0", "1"}, "Invalid correct value")
            correct = row["correct"].lower() in {"true", "1"}
            require(correct == (original.error == 0) and row["prediction"] == original.prediction
                    and row["label"] == original.label, "Score correctness differs from text prediction")


def hb_pvalue(losses, alpha):
    """P-value из LTT, Proposition 1: Hoeffding–Bentkus, округление суммы ВВЕРХ."""
    losses = np.asarray(losses, dtype=float)
    require(len(losses) > 0 and np.isfinite(losses).all(), "Invalid loss vector")
    require(0 < alpha < 1 and (losses >= -1e-12).all() and (losses <= 1 + 1e-12).all(),
            "Invalid bounded loss")
    losses = np.clip(losses, 0, 1)
    mean = float(losses.mean())
    if mean >= alpha:
        return 1.0
    kl = float(xlogy(mean, mean / alpha) + xlogy(1 - mean, (1 - mean) / (1 - alpha)))
    log_hoeffding = -len(losses) * max(kl, 0.0)
    log_bentkus = 1.0 + float(binom.logcdf(math.ceil(float(losses.sum())), len(losses), alpha))
    return float(math.exp(min(0.0, log_hoeffding, log_bentkus)))


def build_plan(scores_path, splits_path, delta=0.05, grid_size=21, bound=4):
    require(0 < delta < 1, "delta must be in (0,1)")
    require(grid_size >= 2, "grid_size must be >= 2")
    metadata = load_metadata(splits_path, bound)
    fit = load_scores(scores_path, metadata, "fit")
    grids = {}
    for method, group in fit.groupby("method", sort=True):
        # Кандидаты берём только из fit, до просмотра результатов calibration.
        thresholds = np.quantile(group.score.to_numpy(), np.linspace(0, 1, grid_size))
        # У margin нет верхней границы, negative_entropy лежит в [-log(3), 0].
        boundaries = [-math.log(3), 0.0] if method == "negative_entropy" else ([0.0] if method == "margin" else [0.0, 1.0])
        grids[method] = np.unique(np.r_[boundaries, thresholds]).tolist()
    return {"protocol": PROTOCOL, "targets": [0.10, 0.25, 0.30], "delta": delta,
            "max_group_size": bound, "grid_size": grid_size, "thresholds": grids,
            "prediction_layout": "text", "acceptance": "score >= threshold",
            "metadata_sha256": metadata_digest(metadata),
            "fit_scores_sha256": digest(fit.to_dict("records")),
            "group_counts": metadata.groupby("split").case_id.nunique().to_dict(),
            "hypotheses": 3 * sum(map(len, grids.values())),
            "assumptions": "Fixed scorers; independent identically distributed case groups; size <= bound; no shift guarantee"}


def check_thresholds(plan, scores_path, splits_path, predictions_path):
    require(plan["protocol"] == PROTOCOL, "Unsupported protocol")
    expected = build_plan(scores_path, splits_path, plan["delta"], plan["grid_size"], plan["max_group_size"])
    require(plan == expected, "Plan/input changed; do not retune a plan after calibration")
    metadata = load_metadata(splits_path, plan["max_group_size"])
    calibration_scores = load_scores(scores_path, metadata, "calibration")
    require(set(calibration_scores.method) == set(plan["thresholds"]), "Method set differs from plan")
    errors = load_errors(predictions_path, metadata)
    validate_correct_column(scores_path, errors)
    groups = sorted(errors.case_id.unique())
    n = len(groups)
    cutoff = plan["delta"] / plan["hypotheses"]
    rows = []
    for method, thresholds in plan["thresholds"].items():
        frame = errors.merge(calibration_scores.loc[calibration_scores.method == method],
                             on="unique_id", validate="one_to_one")
        for threshold in thresholds:
            accepted = frame.score.to_numpy() >= threshold
            counts = pd.DataFrame({"case_id": frame.case_id, "accepted": accepted.astype(int),
                                   "errors": accepted.astype(int) * frame.error}).groupby("case_id").sum().reindex(groups)
            a = counts.accepted.to_numpy()
            e = counts.errors.to_numpy()
            total_a, total_e = int(a.sum()), int(e.sum())
            for alpha in plan["targets"]:
                # a — число ответов, e — число ошибок в каждой группе.
                # Риск E[e]/E[a] <= alpha равносилен E[e-alpha*a] <= 0.
                # В группе не более B примеров: loss = alpha+(e-alpha*a)/B лежит в [0,1].
                losses = alpha + (e - alpha * a) / plan["max_group_size"]
                p = hb_pvalue(losses, alpha) if total_a else 1.0
                rows.append({"method": method, "target": alpha, "threshold": threshold,
                             "n_groups": n, "total": len(frame), "answered": total_a,
                             "errors": total_e, "risk": total_e / total_a if total_a else None,
                             "coverage": total_a / len(frame), "p_value": p,
                             "bonferroni_cutoff": cutoff,
                             "certified": bool(total_a and p <= cutoff)})
    summary = []
    for method in plan["thresholds"]:
        for alpha in plan["targets"]:
            candidates = [r for r in rows if r["method"] == method and r["target"] == alpha and r["certified"]]
            if candidates:
                chosen = min(candidates, key=lambda r: (-r["answered"], r["threshold"]))
                summary.append({**chosen, "status": "certified_under_assumptions"})
            else:
                summary.append({"method": method, "target": alpha, "threshold": None,
                                "status": "no_certified_threshold", "risk": None,
                                "coverage": None, "answered": None, "errors": None})
    return rows, summary, {"calibration_scores_sha256": digest(calibration_scores.to_dict("records")),
                           "calibration_errors_sha256": digest(errors.to_dict("records")),
                           "plan_sha256": digest(plan), "n_groups": n,
                           "hypotheses": plan["hypotheses"], "bonferroni_cutoff": cutoff,
                           "input_sha256": {"scores": file_sha256(scores_path),
                                            "splits": file_sha256(splits_path),
                                            "predictions": file_sha256(predictions_path)},
                           "test_evaluated": False}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check"])
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/stage2_splits.jsonl")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/stage2_predictions.csv")
    parser.add_argument("--plan", type=Path, default=ROOT / "results/ltt_plan.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/ltt")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--grid-size", type=int, default=21)
    parser.add_argument("--max-group-size", type=int, default=4)
    args = parser.parse_args()
    if args.action == "plan":
        plan = build_plan(args.scores, args.splits, args.delta, args.grid_size, args.max_group_size)
        write_json(args.plan, plan)
        print(f"Plan saved: {args.plan}; hypotheses={plan['hypotheses']}")
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        require(not args.output_dir.exists(), "Output directory exists; refusing to overwrite frozen results")
        rows, summary, audit = check_thresholds(plan, args.scores, args.splits, args.predictions)
        args.output_dir.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(args.output_dir / "threshold_checks.csv", index=False)
        pd.DataFrame(summary).to_csv(args.output_dir / "selected_thresholds.csv", index=False)
        write_json(args.output_dir / "selection.json", {"plan": plan, "audit": audit, "selected": summary})
        (args.output_dir / "selection.sha256").write_text(
            file_sha256(args.output_dir / "selection.json") + "\n", encoding="ascii")
        print(pd.DataFrame(summary)[["method", "target", "status", "threshold", "risk", "coverage"]].to_string(index=False))


if __name__ == "__main__":
    main()
