"""Time-based splits. A model is always judged on leads created after its training data."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from lead_scoring.config import Experiment


@dataclass(frozen=True)
class Fold:
    name: str
    train: pd.DataFrame
    validation: pd.DataFrame


def split_development_test(
    leads: pd.DataFrame, experiment: Experiment
) -> tuple[pd.DataFrame, pd.DataFrame]:
    is_test = leads["created_at"] >= experiment.test_start
    return leads[~is_test], leads[is_test]


def rolling_origin_folds(development: pd.DataFrame, experiment: Experiment) -> Iterator[Fold]:
    """Expanding window: train on everything before a month, validate on that month."""
    created = development["created_at"]
    for start in experiment.validation_months:
        month, end = f"{start:%Y-%m}", start + pd.DateOffset(months=1)
        fold = Fold(
            month, development[created < start], development[(created >= start) & (created < end)]
        )
        if fold.train.empty or fold.validation.empty:
            raise ValueError(f"No training or validation leads for {month}")
        yield fold
