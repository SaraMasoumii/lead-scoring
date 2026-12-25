"""Append source files to raw.leads."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

from lead_scoring.db import copy_rows, to_rows

log = logging.getLogger(__name__)

TEXT_COLUMNS = {
    "Lead ID": "lead_id",
    "Product Type": "product_type",
    "Channel": "channel",
    "Device": "device",
    "Partner": "partner",
    "City": "city",
    "Insurance Company": "insurance_company",
    "Payment Type": "payment_type",
}
NUMBER_COLUMNS = {
    "Minutes Since Abandonment": "minutes_since_abandonment",
    "Days To Policy Expiry": "days_to_policy_expiry",
    "Price": "price",
    "Discount Percent": "discount_percent",
    "Has Previous Purchase": "has_previous_purchase",
    "Visited Offer Page": "visited_offer_page",
    "Incoming Call Last 24h": "incoming_call_last_24h",
    "Sessions Last 7d": "sessions_last_7d",
    "Offer Views Last 7d": "offer_views_last_7d",
    "Price Comparisons Last 7d": "price_comparisons_last_7d",
    "Days Since Last Visit": "days_since_last_visit",
    "Expected Margin": "expected_margin",
}
TARGET = {"Completed Purchase": "completed_purchase"}
SOURCE_COLUMNS = {**TEXT_COLUMNS, "Created At": "created_at", **NUMBER_COLUMNS, **TARGET}


def read_source(path: Path) -> pd.DataFrame:
    """Parse the CSV strictly. Any structural problem raises before the database is touched."""
    # Only an empty cell means missing, so a literal "NA" is never silently dropped.
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    missing = set(SOURCE_COLUMNS) - set(raw.columns)
    unexpected = set(raw.columns) - set(SOURCE_COLUMNS)
    if missing or unexpected:
        raise ValueError(
            f"Unexpected columns in {path}: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    frame = raw.rename(columns=SOURCE_COLUMNS)[list(SOURCE_COLUMNS.values())].copy()
    if frame.empty:
        raise ValueError(f"{path} has no rows")
    if frame["lead_id"].isna().any():
        raise ValueError(f"{path} has rows without a Lead ID")

    frame["created_at"] = pd.to_datetime(frame["created_at"], format="%Y-%m-%d %H:%M:%S")
    if frame["created_at"].isna().any():
        raise ValueError(f"{path} has rows without a Created At")
    for column in NUMBER_COLUMNS.values():
        frame[column] = pd.to_numeric(frame[column])
    target = pd.to_numeric(frame["completed_purchase"])
    if not target.dropna().isin([0, 1]).all():
        raise ValueError("Completed Purchase must be 0, 1 or empty")
    frame["completed_purchase"] = target.astype("Int64")
    frame.insert(0, "source_row", range(1, len(frame) + 1))
    return frame


def load_csv(engine: Engine, path: Path) -> int:
    """Append a file to raw.leads and return the number of rows added.

    Earlier files are never changed. A file that was already loaded adds nothing, so a failed
    or uncertain load can simply be repeated.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frame = read_source(path)
    with engine.begin() as connection:  # the file is recorded with all its rows, or not at all
        ingestion_id = connection.execute(
            text(
                "INSERT INTO raw.ingestions (source_file, sha256, row_count) "
                "VALUES (:name, :sha256, :rows) ON CONFLICT (sha256) DO NOTHING "
                "RETURNING ingestion_id"
            ),
            {"name": path.name, "sha256": digest, "rows": len(frame)},
        ).scalar_one_or_none()
        if ingestion_id is None:
            log.info("%s was already loaded; nothing to add", path.name)
            return 0
        frame.insert(0, "ingestion_id", ingestion_id)
        copy_rows(connection, "raw.leads", list(frame.columns), to_rows(frame))
    log.info("Loaded %d rows into raw.leads (ingestion %d)", len(frame), ingestion_id)
    return len(frame)
