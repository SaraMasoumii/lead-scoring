"""Compare recent leads with the training period: inputs, scores and, once known, outcomes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sqlalchemy import Engine

from lead_scoring import charts
from lead_scoring.config import Settings
from lead_scoring.db import copy_rows, read_raw_leads, to_rows
from lead_scoring.features import FEATURE_SETS, build_features
from lead_scoring.modeling import predict_probability
from lead_scoring.processing import clean_leads, with_known_outcome
from lead_scoring.registry import ModelBundle, load_active
from lead_scoring.reporting import write_csv

log = logging.getLogger(__name__)

PSI_WARNING, PSI_ALERT = 0.10, 0.25  # conventional population-stability thresholds
CALIBRATION_WARNING, CALIBRATION_ALERT = 0.10, 0.20  # relative gap, predicted vs observed
AUC_WARNING, AUC_ALERT = 0.03, 0.05  # drop from validation
MIN_BUYERS = 100  # below this, a ranking metric or a recalibration is mostly noise
MIN_EXPECTED_BUYERS = 100  # enough labelled leads to tell a real drop from chance
MIN_LEADS = 300  # below this, PSI flags drift that is only sampling noise


def population_stability_index(reference: pd.Series, current: pd.Series) -> float:
    """PSI over reference deciles (numeric) or categories. Missing values are their own group."""
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > 10:
        edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        reference, current = pd.cut(reference, edges), pd.cut(current, edges)
    expected = reference.astype(str).value_counts(normalize=True)
    actual = current.astype(str).value_counts(normalize=True)
    expected, actual = expected.align(actual, fill_value=0)
    expected, actual = expected.clip(lower=1e-4), actual.clip(lower=1e-4)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def status(value: float, warning: float, alert: float) -> str:
    if value >= alert:
        return "alert"
    return "warning" if value >= warning else "ok"


def run_checks(bundle: ModelBundle, reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    def score(leads: pd.DataFrame) -> pd.Series:
        features = build_features(leads, bundle.feature_set)
        return pd.Series(predict_probability(bundle.pipeline, features))

    rows: list[tuple[str, str, float, str]] = []
    categorical, numeric = FEATURE_SETS[bundle.feature_set]
    for column in [*categorical, *numeric]:
        psi = population_stability_index(reference[column], current[column])
        rows.append(("input", f"psi:{column}", psi, status(psi, PSI_WARNING, PSI_ALERT)))
    psi = population_stability_index(score(reference), score(current))
    rows.append(("score", "psi:prediction", psi, status(psi, PSI_WARNING, PSI_ALERT)))

    return pd.DataFrame(
        [*rows, *_outcome_checks(bundle, score, with_known_outcome(current))],
        columns=["check_type", "metric", "value", "status"],
    )


def _outcome_checks(
    bundle: ModelBundle, score: Callable[[pd.DataFrame], pd.Series], known: pd.DataFrame
) -> list[tuple[str, str, float, str]]:
    """Compare known outcomes with the predictions for the same leads.

    Whether there is enough data depends on how many purchases were *expected*. Requiring a
    number of actual purchases would silence the check exactly when purchases collapse.
    """
    predicted = score(known) if len(known) else pd.Series(dtype=float)
    expected = float(predicted.sum())
    if expected < MIN_EXPECTED_BUYERS:
        log.info(
            "Outcome checks are waiting for data: %d leads with a known outcome, "
            "%.0f purchases expected among them, need %d",
            len(known),
            expected,
            MIN_EXPECTED_BUYERS,
        )
        return []

    outcome = known["completed_purchase"].to_numpy()
    buyers, others = int(outcome.sum()), int((outcome == 0).sum())
    # Without a single buyer the ratio is undefined, but the drop is as bad as it can be.
    gap = abs(expected / buyers - 1) if buyers else float("inf")
    calibration = status(gap, CALIBRATION_WARNING, CALIBRATION_ALERT)
    rows = [("outcome", "conversion_rate", buyers / len(known), calibration)]
    if buyers:
        rows.append(("outcome", "predicted_to_observed", expected / buyers, calibration))
    if min(buyers, others) >= MIN_BUYERS:
        auc = float(roc_auc_score(outcome, predicted))
        drop = bundle.validation_metrics["roc_auc"] - auc
        rows.append(("outcome", "roc_auc", auc, status(drop, AUC_WARNING, AUC_ALERT)))
    else:
        log.info("Ranking check skipped: needs %d buyers and %d others", MIN_BUYERS, MIN_BUYERS)
    return rows


def monitor(engine: Engine, settings: Settings, since: pd.Timestamp | None = None) -> pd.DataFrame:
    """Check leads created after training (or after `since`) against the training period."""
    bundle = load_active(engine, settings.artifacts_dir)
    leads, _ = clean_leads(read_raw_leads(engine))
    reference = leads[leads["created_at"] < bundle.training_end]
    start = bundle.training_end if since is None else max(since, bundle.training_end)
    current = leads[leads["created_at"] >= start]
    if reference.empty:
        raise RuntimeError("raw.leads no longer holds the leads this model was trained on")
    if len(current) < MIN_LEADS:
        raise RuntimeError(
            f"Only {len(current)} leads after training in this window; "
            f"drift checks need at least {MIN_LEADS}. Use an earlier --since."
        )
    checks = run_checks(bundle, reference, current)

    stored = checks.assign(
        checked_at=datetime.now(UTC),
        model_version=bundle.model_version,
        window_start=current["created_at"].min(),
        window_end=current["created_at"].max(),
    )
    with engine.begin() as connection:
        copy_rows(connection, "ml.monitoring_metrics", list(stored.columns), to_rows(stored))
    write_csv(checks, settings.reports_dir / "monitoring.csv")
    charts.monitoring(
        checks,
        (PSI_WARNING, PSI_ALERT),
        (CALIBRATION_WARNING, CALIBRATION_ALERT),
        settings.charts_dir,
    )
    for row in checks[checks["status"] != "ok"].itertuples():
        log.warning("%s: %s = %.3f", row.status.upper(), row.metric, row.value)
    log.info("Monitoring finished: %s", checks["status"].value_counts().to_dict())
    return checks
