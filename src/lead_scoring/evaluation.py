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
    """Use one group per distinct score up to the bin limit. Never split equal scores."""
    frame = pd.DataFrame({"observed": np.asarray(y), "predicted": np.asarray(p)})
    group = frame["predicted"]
    if group.nunique() > bins:
        group = pd.qcut(group, bins, labels=False, duplicates="drop")
    table = frame.groupby(group).agg(
        leads=("observed", "size"), predicted=("predicted", "mean"), observed=("observed", "mean")
    )
    return table.reset_index(drop=True)


def score_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    rate = float(y.mean())
    precision = precision_at(y, p, 0.10)
    table = calibration_table(y, p)
    error = np.average((table["predicted"] - table["observed"]).abs(), weights=table["leads"])
    return {
        "leads": len(y),
        "conversion_rate": rate,
        "pr_auc": float(average_precision_score(y, p)) if rate else None,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < rate < 1 else None,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_prediction": float(p.mean()),
        "predicted_to_observed": float(p.mean() / rate) if rate else None,
        "calibration_error": float(error),
        "precision_at_10pct": precision,
        "lift_at_10pct": precision / rate if rate else None,
    }


def capacity_table(
    y: np.ndarray, ranking: np.ndarray, shares: Sequence[float], margin: np.ndarray
) -> pd.DataFrame:
    """If the team can only call this share of leads, what does it get?

    `ranking` may be any score. `margin` is what each lead is worth if it buys.
    """
    earned, rows = np.asarray(y) * np.nan_to_num(margin), []
    total_buyers, total_margin = float(np.sum(y)), float(earned.sum())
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
                "recall": buyers / total_buyers if total_buyers else None,
                "lift": buyers / calls / float(np.mean(y)) if total_buyers else None,
                "share_of_buyer_margin": (
                    reached(earned, ranking, calls) / total_margin if total_margin else None
                ),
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

    if y.min() == y.max():
        return pd.DataFrame(
            {
                "share_called": shares,
                "extra_buyers": gain(np.arange(len(y))),
                "low": None,
                "high": None,
            }
        )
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
) -> dict[str, list[float] | None]:
    """Withhold intervals if the sample is constant or a required statistic is undefined."""
    if np.min(y) == np.max(y):
        return dict.fromkeys(metrics)
    rng = np.random.default_rng(RANDOM_SEED)
    y, p = np.asarray(y), np.asarray(p)
    draws = []
    for _ in range(repeats):
        sample = rng.integers(0, len(y), len(y))
        result = score_metrics(y[sample], p[sample])
        draws.append([result[m] for m in metrics])
    return {
        name: np.percentile(values, [2.5, 97.5]).tolist() if None not in values else None
        for name, values in zip(metrics, zip(*draws, strict=True), strict=True)
    }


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
    return pd.DataFrame(
        rows, columns=["segment", "value", "leads", "conversion_rate", "mean_prediction", "roc_auc"]
    )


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
