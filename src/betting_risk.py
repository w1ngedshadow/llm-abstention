"""Простая односторонняя смесь постоянных ставок для H0: E[loss] >= alpha."""
import math
import numpy as np
from scipy.special import logsumexp
from ltt_thresholds import require

# Фиксированная сетка; ставки НЕ выбираются по calibration/test.
BET_FRACTIONS = np.linspace(0.0, 0.99, 100)


def betting_log_evalue(losses, alpha):
    losses = np.asarray(losses, dtype=float)
    require(losses.ndim == 1 and losses.size > 0 and np.isfinite(losses).all(), "Invalid losses")
    require(0 < alpha < 1 and (losses >= 0).all() and (losses <= 1).all(), "Loss outside [0,1]")
    # При H0 среднее каждого множителя <= 1, а сам множитель положителен.
    # Независимость групп делает произведение e-value; среднее e-values тоже e-value.
    bets = BET_FRACTIONS / (1.0 - alpha)
    log_wealth = np.log1p(bets[:, None] * (alpha - losses[None, :])).sum(axis=1)
    return float(logsumexp(log_wealth) - math.log(len(bets)))


def betting_pvalue(losses, alpha):
    # Markov: P(E >= 1/u) <= u. Считаем в логарифмах без переполнения.
    return float(math.exp(min(0.0, -betting_log_evalue(losses, alpha))))


def group_counts(frame, threshold, bound=4):
    require(not frame.unique_id.duplicated().any(), "Duplicate example")
    require(frame.groupby("case_id").size().max() <= bound, "Group exceeds bound")
    require(set(frame.error) <= {0, 1}, "Error must be binary")
    require(np.isfinite(frame.score).all(), "Nonfinite score")
    selected = (frame.score >= threshold).astype(int)
    counts = frame[["case_id"]].assign(accepted=selected, errors=selected * frame.error)
    counts = counts.groupby("case_id", sort=True).sum()
    return counts.accepted.to_numpy(), counts.errors.to_numpy()


def group_losses(accepted, errors, alpha, bound=4):
    a, e = np.asarray(accepted), np.asarray(errors)
    require(0 < alpha < 1 and bound > 0 and a.shape == e.shape and a.ndim == 1, "Invalid arguments")
    require(np.isfinite(a).all() and np.isfinite(e).all(), "Nonfinite counts")
    require(((0 <= e) & (e <= a) & (a <= bound)).all(), "Invalid group counts")
    require((a == np.floor(a)).all() and (e == np.floor(e)).all(), "Counts must be integers")
    return np.clip(alpha + (e - alpha * a) / bound, 0, 1)
