"""Score leads and store the result for the sales team."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from lead_scoring.config import Settings
from lead_scoring.db import copy_rows, read_raw_leads
from lead_scoring.features import build_features
from lead_scoring.modeling import linear_contributions, predict_probability
from lead_scoring.processing import clean_leads
from lead_scoring.registry import ModelBundle, load_active

log = logging.getLogger(__name__)
MAX_REASONS = 3
MIN_CONTRIBUTION = 0.05  # log-odds; smaller effects are not worth a salesperson's attention

REASON_TEXT = {
    "minutes_since_abandonment": "Left the funnel {:.0f} min ago",
    "price": "Price {:,.0f}",
    "discount_percent": "Discount {:.1f}%",
    "sessions_last_7d": "{:.0f} sessions in 7 days",
    "offer_views_last_7d": "{:.0f} offer views in 7 days",
    "product_type": "Product: {}",
    "channel": "Channel: {}",
    "insurance_company": "Insurer: {}",
    "payment_type": "Payment: {}",
}
BINARY_REASONS = {
    "has_previous_purchase": ("Returning customer", "New customer"),
    "visited_offer_page": ("Reached the offer page", "Did not reach the offer page"),
    "incoming_call_last_24h": ("Called us in the last 24h", "Has not called us"),
}


def assign_tier(probability: np.ndarray, cutoffs: dict[str, float]) -> np.ndarray:
    """Fixed cut-offs: a lead's tier does not depend on which other leads are in the batch."""
    p = np.asarray(probability)
    return np.select([p >= cutoffs["high"], p >= cutoffs["medium"]], ["high", "medium"], "low")


def describe(feature: str, value: object) -> str:
    if pd.isna(value):
        return f"{feature.replace('_', ' ').capitalize()} unknown"
    if feature in BINARY_REASONS:
        return BINARY_REASONS[feature][0 if value == 1 else 1]
    if feature == "days_to_policy_expiry":
        days = int(value)
        return f"Policy expired {-days} days ago" if days < 0 else f"Policy expires in {days} days"
    return REASON_TEXT[feature].format(value) if feature in REASON_TEXT else f"{feature}: {value}"


def top_reasons(bundle: ModelBundle, features: pd.DataFrame) -> list[list[str]]:
    """Up to three facts that raise each lead's score above that of an average lead."""
    explained = linear_contributions(bundle.pipeline, features, bundle.contribution_baseline)
    if explained is None:
        return [[] for _ in range(len(features))]
    contributions = explained[0]
    names, values = list(contributions.columns), contributions.to_numpy()
    order = np.argsort(-values, axis=1, kind="stable")[:, :MAX_REASONS]
    columns = {name: features[name].to_numpy() for name in names}
    return [
        [
            describe(names[j], columns[names[j]][i])
            for j in order[i]
            if values[i, j] >= MIN_CONTRIBUTION
        ]
        for i in range(len(features))
    ]


def score_leads(bundle: ModelBundle, leads: pd.DataFrame) -> pd.DataFrame:
    """Pure scoring: one output row per input lead, best lead first."""
    features = build_features(leads, bundle.feature_set)
    p = predict_probability(bundle.pipeline, features)
    scored = pd.DataFrame(
        {
            "lead_id": leads["lead_id"].to_numpy(),
            "lead_created_at": leads["created_at"].to_numpy(),
            "purchase_probability": p,
            "priority_tier": assign_tier(p, bundle.tier_cutoffs),
            "expected_value": p * leads["expected_margin"].to_numpy(dtype=float),
            "top_reasons": top_reasons(bundle, features),
            "is_out_of_sample": (leads["created_at"] >= bundle.training_end).to_numpy(),
        }
    )
    scored = scored.sort_values(
        ["purchase_probability", "lead_id"], ascending=[False, True]
    ).reset_index(drop=True)
    return scored.assign(priority_rank=np.arange(1, len(scored) + 1))


def predict(engine: Engine, settings: Settings, since: pd.Timestamp | None = None) -> str:
    """Score leads created on or after `since` (default: all) and return the run ID."""
    bundle = load_active(engine, settings.artifacts_dir)
    raw = read_raw_leads(engine)
    leads, _ = clean_leads(raw)
    if since is not None:
        leads = leads[leads["created_at"] >= since]
    if leads.empty:
        raise RuntimeError("There are no leads to score in this period")
    scored = score_leads(bundle, leads)

    run = {
        "run_id": uuid.uuid4(),
        "model_version": bundle.model_version,
        "predicted_at": datetime.now(UTC),
    }
    rows = (
        (
            *run.values(),
            lead.lead_id,
            lead.lead_created_at.to_pydatetime(),
            lead.purchase_probability,
            lead.priority_tier,
            None if pd.isna(lead.expected_value) else lead.expected_value,
            lead.top_reasons,
            lead.is_out_of_sample,
            lead.priority_rank,
        )
        for lead in scored.itertuples(index=False)
    )
    with engine.begin() as connection:  # a failed run leaves nothing behind
        connection.execute(
            text(
                "INSERT INTO ml.scoring_runs "
                "(run_id, model_version, predicted_at, lead_count, data_through, scoring_since) "
                "VALUES (:run_id, :model_version, :predicted_at, :lead_count, "
                ":data_through, :scoring_since)"
            ),
            {
                **run,
                "lead_count": len(scored),
                "data_through": int(raw["ingestion_id"].max()),
                "scoring_since": since.to_pydatetime() if since is not None else None,
            },
        )
        copy_rows(connection, "ml.lead_predictions", [*run, *scored.columns], rows)
    log.info(
        "Stored %d predictions (%s), run %s",
        len(scored),
        ", ".join(f"{k}={v}" for k, v in scored["priority_tier"].value_counts().items()),
        run["run_id"],
    )
    return str(run["run_id"])
