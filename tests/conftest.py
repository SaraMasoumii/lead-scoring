from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from lead_scoring.ingest import SOURCE_COLUMNS


def make_source(rows: int = 9000, seed: int = 7) -> pd.DataFrame:
    """A small, synthetic file in the source format, with a real signal to learn."""
    rng = np.random.default_rng(seed)
    created = pd.Timestamp("2026-04-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 150 * 24 * 60, rows)), unit="min"
    )
    car_body = rng.random(rows) < 0.3
    price = np.where(car_body, 2.0e7, 8.0e6) * rng.uniform(0.7, 1.3, rows)
    visited, views = rng.integers(0, 2, rows), rng.poisson(2, rows)
    returning = rng.integers(0, 2, rows)
    logit = -3.6 + 1.5 * visited + 0.35 * views + 0.8 * returning
    data = {
        "Lead ID": [f"L{i:06d}" for i in range(rows)],
        "Created At": created.strftime("%Y-%m-%d %H:%M:%S"),
        "Product Type": np.where(car_body, "carbody", "thirdparty"),
        "Channel": rng.choice(["SEO", "Paid", "CRM"], rows),
        "Device": rng.choice(["mobile", "desktop"], rows),
        "Partner": "direct",
        "City": rng.choice(["Tehran", "Qom", ""], rows),
        "Insurance Company": rng.choice(["Iran", "Asia"], rows),
        "Payment Type": rng.choice(["cash", "bnpl"], rows),
        "Minutes Since Abandonment": rng.integers(1, 360, rows),
        "Days To Policy Expiry": rng.integers(-20, 60, rows),
        "Price": np.where(rng.random(rows) < 0.02, np.nan, price.round()),
        "Discount Percent": rng.uniform(0, 15, rows).round(1),
        "Has Previous Purchase": returning,
        "Visited Offer Page": visited,
        "Incoming Call Last 24h": rng.integers(0, 2, rows),
        "Sessions Last 7d": rng.integers(1, 10, rows),
        "Offer Views Last 7d": views,
        "Price Comparisons Last 7d": rng.integers(0, 5, rows),
        "Days Since Last Visit": rng.uniform(0, 30, rows).round(1),
        "Expected Margin": (price * 0.03).round(),
        "Completed Purchase": (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int),
    }
    return pd.DataFrame(data)[list(SOURCE_COLUMNS)]


@pytest.fixture
def source() -> pd.DataFrame:
    return make_source()


@pytest.fixture
def raw(source: pd.DataFrame) -> pd.DataFrame:
    """The same leads, as they look when read from raw.leads."""
    frame = source.rename(columns=SOURCE_COLUMNS).replace({"": None})
    frame["created_at"] = pd.to_datetime(frame["created_at"])
    frame.insert(0, "source_row", range(1, len(frame) + 1))
    frame.insert(0, "ingestion_id", 1)
    return frame


@pytest.fixture
def rule_source(source: pd.DataFrame) -> pd.DataFrame:
    """The same leads, but buyers are exactly those with six or more points in the sales rule."""
    points = (
        2 * source["Visited Offer Page"]
        + (source["Offer Views Last 7d"] >= 3)
        + source["Has Previous Purchase"]
        + source["Incoming Call Last 24h"]
        + (source["Minutes Since Abandonment"] <= 60)
        + (source["Days To Policy Expiry"] <= 7)
    )
    return source.assign(**{"Completed Purchase": (points >= 6).astype(int)})


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """Integration tests erase tables, so they need their own, explicitly named database."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    return url
