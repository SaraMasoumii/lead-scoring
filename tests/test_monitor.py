from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lead_scoring.config import EXPERIMENT
from lead_scoring.features import build_features
from lead_scoring.modeling import CANDIDATES
from lead_scoring.monitor import population_stability_index, run_checks, status
from lead_scoring.registry import ModelBundle
from lead_scoring.splits import split_development_test


@pytest.fixture
def setting(raw):
    reference, current = split_development_test(raw, EXPERIMENT)
    pipeline = CANDIDATES["logistic"]("compact")
    pipeline.fit(build_features(reference), reference["completed_purchase"])
    bundle = ModelBundle(
        model_version="test",
        algorithm="logistic",
        feature_set="compact",
        pipeline=pipeline,
        tier_cutoffs={"high": 0.5, "medium": 0.3},
        contribution_baseline=None,
        training_start=reference["created_at"].min(),
        training_end=EXPERIMENT.test_start,
        training_rows=len(reference),
        validation_metrics={"roc_auc": 0.75},
    )
    return bundle, reference, current.copy()


def statuses(checks: pd.DataFrame) -> dict[str, str]:
    return dict(zip(checks["metric"], checks["status"], strict=True))


def test_psi_is_zero_for_identical_data_and_large_for_shifted_data():
    values = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert population_stability_index(values, values) == pytest.approx(0)
    assert population_stability_index(values, values + 1) > 0.25


def test_psi_sees_new_categories_and_new_missing_values():
    reference = pd.Series(["a", "b"] * 500)
    assert population_stability_index(reference, pd.Series(["a", "c"] * 500)) > 0.25
    assert population_stability_index(reference, pd.Series(["a", None] * 500)) > 0.25


def test_unchanged_population_raises_no_input_alert(setting):
    checks = run_checks(*setting)
    assert (checks.loc[checks["check_type"] != "outcome", "status"] == "ok").all()


def test_input_shift_is_flagged(setting):
    bundle, reference, current = setting
    current["price"] *= 2
    assert statuses(run_checks(bundle, reference, current))["psi:price"] == "alert"


def test_conversion_drop_is_flagged_even_when_inputs_are_stable(setting):
    bundle, reference, current = setting
    buyers = current.index[current["completed_purchase"] == 1]
    current.loc[buyers[::2], "completed_purchase"] = 0
    result = statuses(run_checks(bundle, reference, current))
    assert result["predicted_to_observed"] == "alert"
    assert result["psi:prediction"] == "ok"


@pytest.mark.parametrize("buyers", [100, 99, 1, 0])
def test_a_severe_drop_in_purchases_alerts_however_few_buyers_remain(setting, buyers):
    bundle, reference, current = setting
    current["completed_purchase"] = 0
    current.loc[current.index[:buyers], "completed_purchase"] = 1
    checks = run_checks(bundle, reference, current)
    result = statuses(checks)
    assert result["conversion_rate"] == "alert"
    # The ratio is undefined without buyers, and must not be stored as infinity.
    assert ("predicted_to_observed" in result) == (buyers > 0)
    assert np.isfinite(checks["value"]).all()


def test_normal_conversion_raises_no_alert(setting):
    result = statuses(run_checks(*setting))
    assert result["conversion_rate"] != "alert"


def test_leads_that_all_bought_do_not_break_monitoring(setting):
    bundle, reference, current = setting
    current["completed_purchase"] = 1
    result = statuses(run_checks(bundle, reference, current))
    assert result["conversion_rate"] == "alert"
    assert "roc_auc" not in result


@pytest.mark.parametrize("labelled", [0, 50])
def test_outcome_checks_wait_for_labels(setting, caplog, labelled):
    bundle, reference, current = setting
    current["completed_purchase"] = current["completed_purchase"].astype(float)
    current.loc[current.index[labelled:], "completed_purchase"] = np.nan
    with caplog.at_level("INFO"):
        checks = run_checks(bundle, reference, current)
    assert "waiting for data" in caplog.text
    assert set(checks["check_type"]) == {"input", "score"}


@pytest.mark.parametrize(
    ("baseline", "prediction", "cr_status", "calibration_status"),
    [
        (0.20, 0.10, "alert", "ok"),
        (0.10, 0.15, "ok", "alert"),
        (0.20, 0.01, "alert", None),
        (0.01, 0.15, None, "alert"),
    ],
)
def test_rate_and_calibration_have_separate_references_and_volume_gates(
    setting, monkeypatch, baseline, prediction, cr_status, calibration_status
):
    bundle, reference, current = setting
    bundle = replace(bundle, training_conversion_rate=baseline)
    current["completed_purchase"] = np.arange(len(current)) % 10 == 0
    # A correction to raw labels must not change the rate frozen at training.
    reference = reference.assign(completed_purchase=1)
    monkeypatch.setattr(
        "lead_scoring.monitor.predict_probability", lambda model, x: np.full(len(x), prediction)
    )
    result = statuses(run_checks(bundle, reference, current))
    assert result.get("conversion_rate") == cr_status
    assert result.get("predicted_to_observed") == calibration_status


def test_relative_changes_at_the_exact_threshold():
    assert status(abs(0.08 / 0.1 - 1), 0.1, 0.2) == "alert"
    assert status(abs(0.09 / 0.1 - 1), 0.1, 0.2) == "warning"


def test_current_rate_and_predictions_use_only_labelled_leads(setting, monkeypatch):
    bundle, reference, current = setting
    bundle = replace(bundle, training_conversion_rate=0.1)
    current["completed_purchase"] = np.nan
    current.loc[current.index[:1000], "completed_purchase"] = (np.arange(1000) % 10 == 0).astype(
        float
    )
    monkeypatch.setattr(
        "lead_scoring.monitor.predict_probability", lambda model, x: np.full(len(x), 0.1)
    )
    result = run_checks(bundle, reference, current).set_index("metric")
    assert result.loc["conversion_rate", "value"] == pytest.approx(0.1)
    assert result.loc["conversion_rate", "reference_value"] == pytest.approx(0.1)
    assert result.loc["predicted_to_observed", "value"] == pytest.approx(1.0)
