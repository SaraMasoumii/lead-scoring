"""Candidate models, from simplest to most complex, and per-lead explanations."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from lead_scoring.config import RANDOM_SEED
from lead_scoring.features import FEATURE_SETS, LeadImputer


class RulePoints(TransformerMixin, BaseEstimator):
    """The rule a sales manager could write without a model: engaged, returning, urgent."""

    def fit(self, X: pd.DataFrame, y: object = None) -> RulePoints:
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        points = (
            2.0 * X["visited_offer_page"]
            + 1.0 * (X["offer_views_last_7d"] >= 3)
            + 1.0 * X["has_previous_purchase"]
            + 1.0 * X["incoming_call_last_24h"].fillna(0)
            + 1.0 * (X["minutes_since_abandonment"] <= 60)
            + 1.0 * (X["days_to_policy_expiry"] <= 7)  # or already expired
        )
        return points.to_numpy(dtype=float).reshape(-1, 1)


def _imputer(feature_set: str) -> LeadImputer:
    categorical, numeric = FEATURE_SETS[feature_set]
    return LeadImputer(categorical, numeric)


def _base_rate(feature_set: str) -> Pipeline:
    return Pipeline([("model", DummyClassifier(strategy="prior"))])


def _business_rule(feature_set: str) -> Pipeline:
    if "incoming_call_last_24h" not in FEATURE_SETS[feature_set][1]:
        raise ValueError("The business rule needs incoming_call_last_24h")
    # The one-variable regression only turns points into probabilities; it keeps their order.
    return Pipeline(
        [
            ("impute", _imputer(feature_set)),
            ("points", RulePoints()),
            ("model", LogisticRegression()),
        ]
    )


def _logistic(feature_set: str, class_weight: str | None = None) -> Pipeline:
    imputer = _imputer(feature_set)
    encode = ColumnTransformer(
        [
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                imputer.categorical,
            ),
            ("number", StandardScaler(), [*imputer.numeric, *imputer.flag_columns]),
        ],
        verbose_feature_names_out=False,
    )
    model = LogisticRegression(C=0.1, max_iter=1000, class_weight=class_weight)
    return Pipeline([("impute", imputer), ("encode", encode), ("model", model)])


def _logistic_balanced(feature_set: str) -> Pipeline:
    return _logistic(feature_set, class_weight="balanced")


def _gradient_boosting(feature_set: str) -> Pipeline:
    imputer = _imputer(feature_set)
    encode = ColumnTransformer(
        [
            (
                "category",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                imputer.categorical,
            ),
            ("number", "passthrough", [*imputer.numeric, *imputer.flag_columns]),
        ]
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=150,
        max_leaf_nodes=8,
        min_samples_leaf=100,
        l2_regularization=5.0,
        random_state=RANDOM_SEED,
    )
    return Pipeline([("impute", imputer), ("encode", encode), ("model", model)])


# Order matters: simplest first. See train.select_model.
CANDIDATES: dict[str, Callable[[str], Pipeline]] = {
    "base_rate": _base_rate,
    "business_rule": _business_rule,
    "logistic": _logistic,
    "logistic_balanced": _logistic_balanced,
    "gradient_boosting": _gradient_boosting,
}


def predict_probability(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(features)[:, 1]


def linear_contributions(
    pipeline: Pipeline, features: pd.DataFrame, baseline: np.ndarray | None = None
) -> tuple[pd.DataFrame, np.ndarray] | None:
    """Split each lead's log-odds into one contribution per source feature.

    Contributions are relative to `baseline`, the average encoded training lead. Pass None
    to compute the baseline from `features`. Returns None for models that are not linear.
    """
    if "encode" not in pipeline.named_steps or not hasattr(pipeline[-1], "coef_"):
        return None
    encoded = pipeline[:-1].transform(features)
    if baseline is None:
        baseline = encoded.mean(axis=0)
    names = pipeline.named_steps["encode"].get_feature_names_out()
    categorical = pipeline.named_steps["impute"].categorical
    sources = [
        next((c for c in categorical if name.startswith(f"{c}_")), name.removesuffix("_missing"))
        for name in names
    ]
    parts = pd.DataFrame((encoded - baseline) * pipeline[-1].coef_[0], index=features.index)
    return parts.T.groupby(np.array(sources)).sum().T, baseline
