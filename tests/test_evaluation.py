import numpy as np
import pandas as pd
import pytest

from lead_scoring.evaluation import (
    apply_shift,
    bootstrap_intervals,
    buyers_with_daily_calls,
    calibration_table,
    capacity_table,
    extra_buyers,
    intercept_shift,
    reached,
    score_metrics,
)
from lead_scoring.predict import assign_tier, describe
from lead_scoring.train import select_model


def test_capacity_table_on_a_known_example():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    p = np.linspace(0.9, 0.1, 10)
    margin = np.array([10, 10, 5, 5, 80, 5, 5, 5, 5, 5])
    row = capacity_table(y, p, [0.2], margin).iloc[0]
    assert (row["calls"], row["buyers_reached"]) == (2, 2)
    assert row["precision"] == 1.0
    assert row["recall"] == pytest.approx(2 / 3)
    assert row["lift"] == pytest.approx(1 / 0.3)
    assert row["share_of_buyer_margin"] == pytest.approx(0.2)


def test_ties_at_the_cutoff_count_in_proportion_whatever_the_row_order():
    y, ranking = np.array([1, 1, 1, 0, 0, 0]), np.array([9, 5, 5, 5, 5, 1])
    assert reached(y, ranking, 3) == pytest.approx(1 + 2 * 0.5)
    assert reached(y[::-1], ranking[::-1], 3) == pytest.approx(2)
    assert reached(y, ranking, 6) == 3


def test_daily_calls_take_the_best_of_each_day():
    day = pd.Series(["a"] * 4 + ["b"] * 4)
    y = np.array([1, 0, 0, 0, 0, 0, 0, 1])
    ranking = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])
    assert buyers_with_daily_calls(day, y, ranking, 0.25) == {"calls": 2, "buyers_reached": 1}


def test_extra_buyers_is_zero_against_itself_and_positive_against_noise():
    rng = np.random.default_rng(0)
    p = rng.random(3000)
    y = (rng.random(3000) < p / 2).astype(int)
    assert extra_buyers(y, p, p, [0.1], repeats=20)[["low", "high"]].eq(0).all(axis=None)
    assert extra_buyers(y, p, rng.random(3000), [0.1], repeats=100)["low"][0] > 0


def test_perfect_and_useless_rankings():
    y = np.repeat([0, 1], 50)
    assert score_metrics(y, np.linspace(0.01, 0.99, 100))["roc_auc"] == 1.0
    assert score_metrics(y, np.full(100, 0.5))["roc_auc"] == 0.5


def test_recalibration_matches_the_observed_rate_and_keeps_the_order():
    rng = np.random.default_rng(0)
    p = rng.beta(2, 15, 5000)
    y = rng.random(5000) < p * 0.6
    after = apply_shift(p, intercept_shift(y, p))
    assert after.mean() == pytest.approx(y.mean(), abs=1e-6)
    assert (np.argsort(after) == np.argsort(p)).all()


def test_simpler_model_wins_within_tolerance():
    scores = {"simple": 0.200, "complex": 0.204}
    assert select_model(scores, tolerance=0.005) == "simple"
    assert select_model(scores, tolerance=0.001) == "complex"


def test_tier_boundaries_are_inclusive():
    cutoffs = {"high": 0.2, "medium": 0.1}
    assert assign_tier([0.2, 0.19, 0.1, 0.09], cutoffs).tolist() == [
        "high",
        "medium",
        "medium",
        "low",
    ]


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("days_to_policy_expiry", -3, "Policy expired 3 days ago"),
        ("days_to_policy_expiry", 5, "Policy expires in 5 days"),
        ("has_previous_purchase", 0, "New customer"),
        ("price", float("nan"), "Price unknown"),
        ("price", 7_070_000, "Price 7,070,000"),
    ],
)
def test_reasons_are_readable(feature, value, expected):
    assert describe(feature, value) == expected


def test_equal_scores_are_one_group_whatever_the_order():
    y = np.repeat([1, 0], [10, 90])
    p = np.full(100, 0.1)
    assert calibration_table(y, p)["leads"].tolist() == [100]
    assert score_metrics(y, p)["calibration_error"] == pytest.approx(0)
    assert score_metrics(np.tile([1] + [0] * 9, 10), p)["calibration_error"] == pytest.approx(0)


@pytest.mark.parametrize("levels", [8, 24])
def test_equal_probabilities_never_straddle_a_calibration_boundary(levels):
    p = np.repeat(np.linspace(0.01, 0.99, levels), 20)
    y = np.tile([0, 1], len(p) // 2)
    order = np.random.default_rng(42).permutation(len(p))
    table = calibration_table(y, p)
    assert len(table) == min(levels, 10)
    assert table["leads"].sum() == len(p)
    assert (table["leads"] % 20 == 0).all()
    pd.testing.assert_frame_equal(table, calibration_table(y[order], p[order]))


def test_single_class_and_empty_margin_have_no_infinite_metrics():
    p = np.full(100, 0.1)
    y = np.zeros(100)
    metrics = score_metrics(y, p)
    assert metrics["precision_at_10pct"] == metrics["conversion_rate"] == 0
    assert metrics["brier"] == pytest.approx(0.01)
    for name in ("roc_auc", "pr_auc", "lift_at_10pct", "predicted_to_observed"):
        assert metrics[name] is None
    row = capacity_table(y, p, [0.1], np.ones(100)).iloc[0]
    assert row[["recall", "lift", "share_of_buyer_margin"]].isna().all()
    buyers = np.ones(100)
    assert score_metrics(buyers, p)["roc_auc"] is None
    assert capacity_table(buyers, p, [0.1], np.zeros(100)).share_of_buyer_margin.isna().all()


def test_bootstrap_with_a_single_buyer_does_not_invent_an_interval():
    result = bootstrap_intervals(
        np.array([1, 0, 0]),
        np.array([0.8, 0.4, 0.2]),
        ["roc_auc", "precision_at_10pct"],
        repeats=30,
    )
    assert result["roc_auc"] is None
    assert result["precision_at_10pct"] is not None
