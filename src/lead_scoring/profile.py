"""Data-quality findings that influenced the design, recomputed from the database."""

from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import Engine

from lead_scoring import charts
from lead_scoring.config import Experiment, Settings
from lead_scoring.db import read_raw_leads
from lead_scoring.processing import clean_leads, with_known_outcome
from lead_scoring.reporting import write_json

log = logging.getLogger(__name__)


def missing_summary(raw: pd.DataFrame, leads: pd.DataFrame) -> dict:
    """Count all rows before and all unique leads after cleaning, even with pending labels."""
    result = {}
    for column in raw.columns:
        if column in {"ingestion_id", "source_row", "completed_purchase"}:
            continue
        before = int(raw[column].isna().sum())
        missing = leads[column].isna()
        if before or missing.any():
            labelled = leads.loc[missing, "completed_purchase"].dropna()
            result[column] = {
                "raw_rows": before,
                "clean_leads": int(missing.sum()),
                "labelled_clean_leads": len(labelled),
                "conversion_rate": float(labelled.mean()) if len(labelled) else None,
            }
    return result


def profile(engine: Engine, settings: Settings, experiment: Experiment) -> dict:
    raw = read_raw_leads(engine)
    leads, report = clean_leads(raw)
    known = with_known_outcome(leads)
    target = known["completed_purchase"]

    # Combinations that should be rare if every column meant exactly what its name says.
    days_since_visit = known["days_since_last_visit"]
    contradictions = {
        "offer_views_without_offer_page_visit": (known["visited_offer_page"] == 0)
        & (known["offer_views_last_7d"] > 0),
        "sessions_in_7d_but_last_visit_over_7d_ago": (known["sessions_last_7d"] > 0)
        & (days_since_visit > 7),
        "abandoned_within_6h_but_last_visit_over_1d_ago": (
            known["minutes_since_abandonment"] <= 360
        )
        & (days_since_visit > 1),
        "policy_already_expired": known["days_to_policy_expiry"] < 0,
    }
    margin_share = (known["expected_margin"] / known["price"]).groupby(known["product_type"])
    numeric = known.select_dtypes("number").drop(
        columns=["ingestion_id", "source_row", "completed_purchase"]
    )
    monthly = target.groupby(known["created_at"].dt.strftime("%Y-%m")).mean()
    result = {
        "cleaning": report.as_dict(),
        "conversion_rate": float(target.mean()),
        "conversion_rate_by_month": monthly.to_dict(),
        "pending_outcomes": int(leads["completed_purchase"].isna().sum()),
        "missing_values": missing_summary(raw, leads),
        "contradictions": {
            name: {"leads": int(mask.sum()), "conversion_rate": float(target[mask].mean())}
            for name, mask in contradictions.items()
        },
        "margin_as_share_of_price": {
            name: [float(group.min()), float(group.max())] for name, group in margin_share
        },
        "numeric_quantiles_0_1_50_99_100": {
            column: numeric[column].quantile([0, 0.01, 0.5, 0.99, 1]).tolist() for column in numeric
        },
    }
    write_json(result, settings.reports_dir / "data_quality.json")
    charts.weekly_conversion(known, experiment.test_start, settings.charts_dir)
    charts.numeric_distributions(known, settings.charts_dir)
    # Feature relationships are drawn without the test month: they inform modelling choices.
    development = known[known["created_at"] < experiment.test_start]
    charts.conversion_by_feature(development, settings.charts_dir)
    log.info("Data profile: %s", report.as_dict())
    return result
