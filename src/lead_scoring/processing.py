"""Cleaning: turn raw rows into one validated row per lead."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

BINARY_COLUMNS = ["has_previous_purchase", "visited_offer_page", "incoming_call_last_24h"]
# Closed ranges of possible values. Anything outside is a recording error, not an outlier.
# days_to_policy_expiry has no range: negative means the policy has already expired.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "minutes_since_abandonment": (0, float("inf")),
    "discount_percent": (0, 100),
    "sessions_last_7d": (0, float("inf")),
    "offer_views_last_7d": (0, float("inf")),
    "price_comparisons_last_7d": (0, float("inf")),
    "days_since_last_visit": (0, float("inf")),
}
TEXT_COLUMNS = [
    "product_type",
    "channel",
    "device",
    "partner",
    "city",
    "insurance_company",
    "payment_type",
]


@dataclass(frozen=True)
class CleaningReport:
    rows_in: int
    rows_out: int
    rows_superseded_by_later_files: int
    duplicate_rows_removed: int
    duplicates_with_conflicting_values: int
    invalid_values_set_to_missing: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def clean_leads(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return one row per lead, ordered by creation time, plus a summary of what changed.

    Missing values stay missing. Imputation is learned from training data inside the model
    pipeline, so it cannot leak information from validation or test data.
    """
    # A lead that appears again in a later file has been updated, for example with its outcome.
    newest = raw.groupby("lead_id")["ingestion_id"].transform("max")
    leads = raw[raw["ingestion_id"] == newest].copy()
    superseded = len(raw) - len(leads)
    for column in TEXT_COLUMNS:
        stripped = leads[column].astype("string").str.strip()
        leads[column] = stripped.mask(stripped == "").astype(object)

    invalid = 0
    for column, (low, high) in VALID_RANGES.items():
        invalid += _set_missing(leads, column, ~leads[column].between(low, high))
    for column in ("price", "expected_margin"):
        invalid += _set_missing(leads, column, leads[column] <= 0)
    for column in BINARY_COLUMNS:
        invalid += _set_missing(leads, column, ~leads[column].isin([0, 1]))

    # Repeated IDs within a file differ only by a few minutes in created_at. Keep the first
    # sighting. This happens before any split, so no lead is in both training and test data.
    payload = [c for c in leads.columns if c not in ("ingestion_id", "source_row", "created_at")]
    repeated = leads[leads["lead_id"].duplicated(keep=False)]
    conflicting = int(repeated.drop_duplicates(payload)["lead_id"].duplicated().sum())
    leads = (
        leads.sort_values(["created_at", "source_row"])
        .drop_duplicates("lead_id", keep="first")
        .reset_index(drop=True)
    )
    report = CleaningReport(
        rows_in=len(raw),
        rows_out=len(leads),
        rows_superseded_by_later_files=superseded,
        duplicate_rows_removed=len(raw) - superseded - len(leads),
        duplicates_with_conflicting_values=conflicting,
        invalid_values_set_to_missing=invalid,
    )
    return leads, report


def with_known_outcome(leads: pd.DataFrame) -> pd.DataFrame:
    """Keep leads whose outcome is recorded, with the target as a plain integer."""
    known = leads[leads["completed_purchase"].notna()].copy()
    known["completed_purchase"] = known["completed_purchase"].astype(int)
    return known


def _set_missing(frame: pd.DataFrame, column: str, mask: pd.Series) -> int:
    mask = mask & frame[column].notna()
    frame.loc[mask, column] = float("nan")
    return int(mask.sum())
