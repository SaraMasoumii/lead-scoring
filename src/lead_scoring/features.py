"""Model inputs: an explicit allow-list, plus preprocessing learned from training data only.

Never used as model inputs:
  lead_id             an identifier
  completed_purchase  the target
  created_at          used to split by time; a month effect cannot extrapolate to a new month
  expected_margin     derived from price (2.4-4.2% of it), and only realised if the lead buys.
                      It is used after the model, to compute expected value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FORBIDDEN_FEATURES = {"lead_id", "ingestion_id", "source_row", "created_at", "completed_purchase"}

_COMPACT_CATEGORICAL = ["product_type", "channel", "insurance_company", "payment_type"]
_COMPACT_NUMERIC = [
    "minutes_since_abandonment",
    "days_to_policy_expiry",
    "price",
    "discount_percent",
    "has_previous_purchase",
    "visited_offer_page",
    "incoming_call_last_24h",
    "sessions_last_7d",
    "offer_views_last_7d",
]
_ALL_CATEGORICAL = [*_COMPACT_CATEGORICAL, "city", "device", "partner"]
_ALL_NUMERIC = [*_COMPACT_NUMERIC, "price_comparisons_last_7d", "days_since_last_visit"]
_ENGINEERED = [
    "is_expired",
    "expires_within_7d",
    "log_minutes_since_abandonment",
    "offer_views_if_visited",
    "views_without_visit",
]

# Name -> (categorical, numeric). "compact" is the production set; the others exist so that
# every training run re-tests the decision (reports/feature_ablation.csv).
FEATURE_SETS: dict[str, tuple[list[str], list[str]]] = {
    "compact": (_COMPACT_CATEGORICAL, _COMPACT_NUMERIC),
    "all_columns": (_ALL_CATEGORICAL, _ALL_NUMERIC),
    "compact_engineered": (_COMPACT_CATEGORICAL, [*_COMPACT_NUMERIC, *_ENGINEERED]),
    "compact_with_margin": (_COMPACT_CATEGORICAL, [*_COMPACT_NUMERIC, "expected_margin"]),
    "compact_without_incoming_call": (
        _COMPACT_CATEGORICAL,
        [c for c in _COMPACT_NUMERIC if c != "incoming_call_last_24h"],
    ),
}


def build_features(leads: pd.DataFrame, feature_set: str = "compact") -> pd.DataFrame:
    """Row-wise features only: nothing here depends on other leads or on the target."""
    categorical, numeric = FEATURE_SETS[feature_set]
    frame = leads.copy()
    if set(_ENGINEERED) & set(numeric):
        days = frame["days_to_policy_expiry"]
        views, visited = frame["offer_views_last_7d"], frame["visited_offer_page"]
        frame["is_expired"] = (days < 0).astype(float).where(days.notna())
        frame["expires_within_7d"] = days.between(0, 7).astype(float).where(days.notna())
        frame["log_minutes_since_abandonment"] = np.log1p(frame["minutes_since_abandonment"])
        frame["offer_views_if_visited"] = views * visited
        frame["views_without_visit"] = ((visited == 0) & (views > 0)).astype(float)
    features = frame[[*categorical, *numeric]].copy()
    features[numeric] = features[numeric].astype(float)
    return features


class LeadImputer(TransformerMixin, BaseEstimator):
    """Fill gaps and bound numeric values using statistics from the training data.

    * Price and margin use the median of the lead's product type: a typical car-body policy
      costs about 2.6 times a third-party one, so a global median would be wrong for both.
    * A flag records that price or discount was missing.
    * Values are clipped to the range seen in training, so that a linear model cannot
      extrapolate from an extreme value it has never met.
    """

    GROUPED = ("price", "expected_margin")
    FLAGGED = ("price", "discount_percent")

    def __init__(self, categorical: list[str], numeric: list[str], group: str = "product_type"):
        self.categorical = categorical
        self.numeric = numeric
        self.group = group

    def fit(self, X: pd.DataFrame, y: object = None) -> LeadImputer:
        values = X[self.numeric]
        self.medians_ = values.median()
        self.group_medians_ = {
            column: X.groupby(self.group)[column].median()
            for column in self.GROUPED
            if column in self.numeric
        }
        self.lower_, self.upper_ = values.min(), values.max()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[[*self.categorical, *self.numeric]].copy()
        for column in self.flag_sources:
            out[f"{column}_missing"] = X[column].isna().astype(float)
        for column, medians in self.group_medians_.items():
            out[column] = out[column].fillna(X[self.group].map(medians).astype(float))
        out[self.numeric] = (
            out[self.numeric].fillna(self.medians_).clip(self.lower_, self.upper_, axis="columns")
        )
        out[self.categorical] = out[self.categorical].fillna("missing")
        return out

    @property
    def flag_sources(self) -> list[str]:
        return [c for c in self.FLAGGED if c in self.numeric]

    @property
    def flag_columns(self) -> list[str]:
        return [f"{c}_missing" for c in self.flag_sources]
