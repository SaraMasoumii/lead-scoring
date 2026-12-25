"""Metrics for a ranked, capacity-limited call list with probabilities that must be honest."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from lead_scoring.config import RANDOM_SEED


def calls_at(share: float, n: int) -> int:
    return max(1, int(round(share * n)))


def reached(outcome: np.ndarray, ranking: np.ndarray, calls: int) -> float:
    """Total `outcome` (buyers, or margin) among the first `calls` leads of a ranking.

    Leads that tie at the cut-off count in proportion, as if the last calls were drawn at
    random among them. A rule with few distinct scores gets no luck from the row order.
    """
    outcome, ranking = np.asarray(outcome, dtype=float), np.asarray(ranking, dtype=float)
    cutoff = np.partition(ranking, len(ranking) - calls)[len(ranking) - calls]
    above, tied = ranking > cutoff, ranking == cutoff
    return float(outcome[above].sum() + outcome[tied].mean() * (calls - above.sum()))


def precision_at(y: np.ndarray, p: np.ndarray, share: float) -> float:
    calls = calls_at(share, len(y))
    return reached(y, p, calls) / calls


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted against observed conversion in equally sized groups of leads."""
    frame = pd.DataFrame({"observed": np.asarray(y), "predicted": np.asarray(p)})
    group = pd.qcut(frame["predicted"].rank(method="first"), bins, labels=False)
    table = frame.groupby(group).agg(
        leads=("observed", "size"), predicted=("predicted", "mean"), observed=("observed", "mean")
    )
    return table.reset_index(drop=True)


def score_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    table = calibration_table(y, p)
    error = np.average((table["predicted"] - table["observed"]).abs(), weights=table["leads"])
    return {
        "leads": len(y),
        "conversion_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_prediction": float(p.mean()),
        "predicted_to_observed": float(p.mean() / y.mean()),
        "calibration_error": float(error),
        "precision_at_10pct": precision_at(y, p, 0.10),
        "lift_at_10pct": precision_at(y, p, 0.10) / float(y.mean()),
    }


def capacity_table(
    y: np.ndarray, ranking: np.ndarray, shares: Sequence[float], margin: np.ndarray
) -> pd.DataFrame:
    """If the team can only call this share of leads, what does it get?

    `ranking` may be any score. `margin` is what each lead is worth if it buys.
    """
    earned, rows = np.asarray(y) * np.nan_to_num(margin), []
    for share in shares:
        calls = calls_at(share, len(y))
        buyers = reached(y, ranking, calls)
        rows.append(
            {
                "share_called": share,
                "calls": calls,
                "buyers_reached": buyers,
                "buyers_if_random": calls * float(np.mean(y)),
                "precision": buyers / calls,
                "recall": buyers / float(np.sum(y)),
                "lift": buyers / calls / float(np.mean(y)),
                "share_of_buyer_margin": reached(earned, ranking, calls) / float(earned.sum()),
            }
        )
    return pd.DataFrame(rows)


def extra_buyers(
    y: np.ndarray, p: np.ndarray, other: np.ndarray, shares: Sequence[float], repeats: int = 1000
) -> pd.DataFrame:
    """Buyers gained by ranking with `p` instead of `other`, with a paired 95% interval."""
    rng = np.random.default_rng(RANDOM_SEED)
    y, p, other = np.asarray(y), np.asarray(p), np.asarray(other)
    calls = [calls_at(share, len(y)) for share in shares]

    def gain(rows: np.ndarray) -> list[float]:
        return [reached(y[rows], p[rows], c) - reached(y[rows], other[rows], c) for c in calls]

    draws = [gain(rng.integers(0, len(y), len(y))) for _ in range(repeats)]
    low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    everyone = np.arange(len(y))
    return pd.DataFrame(
        {"share_called": shares, "extra_buyers": gain(everyone), "low": low, "high": high}
    )


def buyers_with_daily_calls(
    day: pd.Series, y: np.ndarray, ranking: np.ndarray, share: float
) -> dict[str, float]:
    """Historical scenario: a fixed share of each creation day's leads is called."""
    frame = pd.DataFrame({"day": day.to_numpy(), "y": y, "ranking": ranking})
    calls = buyers = 0.0
    for _, group in frame.groupby("day"):
        n = calls_at(share, len(group))
        calls += n
        buyers += reached(group["y"].to_numpy(), group["ranking"].to_numpy(), n)
    return {"calls": int(calls), "buyers_reached": buyers}


def bootstrap_intervals(
    y: np.ndarray, p: np.ndarray, metrics: Sequence[str], repeats: int = 500
) -> dict[str, list[float]]:
    """95% percentile intervals from resampling leads."""
    rng = np.random.default_rng(RANDOM_SEED)
    y, p = np.asarray(y), np.asarray(p)
    draws = []
    for _ in range(repeats):
        sample = rng.integers(0, len(y), len(y))
        result = score_metrics(y[sample], p[sample])
        draws.append([result[m] for m in metrics])
    low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return {m: [float(a), float(b)] for m, a, b in zip(metrics, low, high, strict=True)}


def segment_table(leads: pd.DataFrame, p: np.ndarray, columns: Sequence[str]) -> pd.DataFrame:
    """Does the model work for every kind of lead, or only on average?"""
    rows = []
    scored = leads.assign(_p=np.asarray(p))
    for column in columns:
        for value, group in scored.groupby(column, dropna=False):
            y = group["completed_purchase"].to_numpy()
            if len(group) < 200 or y.min() == y.max():
                continue  # too few leads for a meaningful ranking metric
            rows.append(
                {
                    "segment": column,
                    "value": value,
                    "leads": len(group),
                    "conversion_rate": y.mean(),
                    "mean_prediction": group["_p"].mean(),
                    "roc_auc": roc_auc_score(y, group["_p"]),
                }
            )
    return pd.DataFrame(rows)


def intercept_shift(y: np.ndarray, p: np.ndarray, iterations: int = 50) -> float:
    """The constant log-odds shift that makes the mean prediction equal the observed rate."""
    y, logit = np.asarray(y, dtype=float), _logit(p)
    if not 0 < y.mean() < 1:
        raise ValueError("Recalibration needs both buyers and non-buyers")
    shift = 0.0
    for _ in range(iterations):  # Newton's method on a smooth, monotonic function
        q = _sigmoid(logit + shift)
        step = (y.mean() - q.mean()) / (q * (1 - q)).mean()
        shift += step
        if abs(step) < 1e-10:
            break
    return float(shift)


def apply_shift(p: np.ndarray, shift: float) -> np.ndarray:
    return _sigmoid(_logit(p) + shift)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))
