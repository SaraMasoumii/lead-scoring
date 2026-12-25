"""Judge the active model on the held-out month."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from lead_scoring import charts
from lead_scoring.config import Experiment, Settings
from lead_scoring.db import read_raw_leads
from lead_scoring.evaluation import (
    apply_shift,
    bootstrap_intervals,
    buyers_with_daily_calls,
    calibration_table,
    capacity_table,
    extra_buyers,
    intercept_shift,
    score_metrics,
    segment_table,
)
from lead_scoring.features import build_features
from lead_scoring.modeling import CANDIDATES, predict_probability
from lead_scoring.monitor import MIN_BUYERS
from lead_scoring.predict import assign_tier
from lead_scoring.processing import clean_leads, with_known_outcome
from lead_scoring.registry import load_active, save_test_metrics
from lead_scoring.reporting import write_csv, write_json
from lead_scoring.splits import split_development_test

log = logging.getLogger(__name__)
SEGMENTS = ["product_type", "channel", "device", "payment_type", "has_previous_purchase"]


def evaluate(engine: Engine, settings: Settings, experiment: Experiment) -> dict:
    bundle = load_active(engine, settings.artifacts_dir)
    # The test period belongs to the model: everything created after its training data.
    experiment = replace(experiment, test_start=bundle.training_end)
    leads, _ = clean_leads(read_raw_leads(engine))
    development, holdout = split_development_test(leads, experiment)
    development = with_known_outcome(development)
    test = with_known_outcome(holdout)
    result = {
        "model_version": bundle.model_version,
        "test_period": (
            [str(holdout["created_at"].min()), str(holdout["created_at"].max())]
            if len(holdout)
            else None
        ),
        "labelled_leads": len(test),
        "pending_leads": len(holdout) - len(test),
        "validation_metrics": bundle.validation_metrics,
    }
    if test.empty:
        log.info("Evaluation deferred until test outcomes arrive. Scoring can proceed.")
        # Do not let a previous evaluation look like a result for the new batch.
        for name in ("capacity", "gain_over_rule", "tiers", "segments"):
            (settings.reports_dir / f"{name}.csv").unlink(missing_ok=True)
        for name in ("06_cumulative_gains", "07_calibration", "08_tier_conversion"):
            (settings.charts_dir / f"{name}.png").unlink(missing_ok=True)
        result.update(status="awaiting_labels", metrics=None, recalibration_backtest=None)
        write_json(result, settings.reports_dir / "evaluation.json")
        save_test_metrics(engine, bundle.model_version, None)
        return result

    features = build_features(test, bundle.feature_set)
    y = test["completed_purchase"].to_numpy()
    p = predict_probability(bundle.pipeline, features)

    # The benchmark to beat: the rule the team could use tomorrow without any model.
    rule = CANDIDATES["business_rule"](bundle.feature_set)
    rule.fit(build_features(development, bundle.feature_set), development["completed_purchase"])
    rule_p = predict_probability(rule, features)

    metrics = score_metrics(y, p)
    margin = test["expected_margin"].to_numpy(dtype=float)
    tiers = tier_table(y, p, bundle.tier_cutoffs)
    capacity = pd.concat(
        [
            capacity_table(y, scores, experiment.capacity_levels, margin).assign(ranking=name)
            for name, scores in (
                ("model", p),
                ("model_by_expected_value", p * np.nan_to_num(margin)),
                ("business_rule", rule_p),
            )
        ]
    )
    write_csv(capacity, settings.reports_dir / "capacity.csv")
    gain = extra_buyers(y, p, rule_p, experiment.capacity_levels)
    write_csv(gain, settings.reports_dir / "gain_over_rule.csv")
    write_csv(tiers, settings.reports_dir / "tiers.csv")
    write_csv(segment_table(test, p, SEGMENTS), settings.reports_dir / "segments.csv")
    result = {
        **result,
        "status": "no_buyers" if not y.any() else "all_buyers" if y.all() else "ok",
        "metrics": metrics,
        "confidence_intervals_95": bootstrap_intervals(
            y, p, ["pr_auc", "roc_auc", "precision_at_10pct", "predicted_to_observed"]
        ),
        "business_rule_metrics": score_metrics(y, rule_p),
        "top_10pct_of_each_day": {
            name: buyers_with_daily_calls(test["created_at"].dt.date, y, scores, 0.10)
            for name, scores in (("model", p), ("business_rule", rule_p))
        },
        "recalibration_backtest": recalibration_backtest(test, p, experiment, settings),
    }
    write_json(result, settings.reports_dir / "evaluation.json")
    if y.any():
        charts.cumulative_gains(y, {"Model": p, "Business rule": rule_p}, settings.charts_dir)
    else:
        (settings.charts_dir / "06_cumulative_gains.png").unlink(missing_ok=True)
    charts.tier_conversion(tiers, float(y.mean()), settings.charts_dir)
    save_test_metrics(engine, bundle.model_version, metrics)
    if result["status"] != "ok":
        log.warning("Test has only one outcome (%s). Some metrics are undefined.", result["status"])
        return result
    log.info(
        "Test: PR-AUC %.3f, ROC-AUC %.3f, precision in top 10%% %.3f (lift %.2f), "
        "predicted/observed %.2f",
        metrics["pr_auc"],
        metrics["roc_auc"],
        metrics["precision_at_10pct"],
        metrics["lift_at_10pct"],
        metrics["predicted_to_observed"],
    )
    return result


def tier_table(y: np.ndarray, p: np.ndarray, cutoffs: dict[str, float]) -> pd.DataFrame:
    frame = pd.DataFrame({"tier": assign_tier(p, cutoffs), "y": y, "p": p})
    table = frame.groupby("tier").agg(
        leads=("y", "size"),
        buyers=("y", "sum"),
        conversion_rate=("y", "mean"),
        mean_prediction=("p", "mean"),
    )
    present = [tier for tier in ("high", "medium", "low") if tier in table.index]
    return table.loc[present].reset_index()


def recalibration_backtest(
    test: pd.DataFrame, p: np.ndarray, experiment: Experiment, settings: Settings
) -> dict | None:
    """Would recalibrating on the first two weeks of labels have fixed the following weeks?

    This answers an operational question. It does not change the registered model.
    """
    cutoff = experiment.test_start + pd.Timedelta(days=experiment.recalibration_days)
    y = test["completed_purchase"].to_numpy()
    early = (test["created_at"] < cutoff).to_numpy()
    if any(part.sum() < MIN_BUYERS or part.all() for part in (y[early], y[~early])):
        (settings.charts_dir / "07_calibration.png").unlink(missing_ok=True)
        log.info("Recalibration needs at least %d buyers and both outcomes per half", MIN_BUYERS)
        return None
    shift = intercept_shift(y[early], p[early])
    late_y, before = y[~early], p[~early]
    after = apply_shift(before, shift)
    charts.calibration(
        {
            "As trained": calibration_table(late_y, before),
            "Recalibrated": calibration_table(late_y, after),
        },
        cutoff,
        settings.charts_dir,
    )
    keep = ["brier", "log_loss", "mean_prediction", "predicted_to_observed", "calibration_error"]
    metrics_before, metrics_after = score_metrics(late_y, before), score_metrics(late_y, after)
    return {
        "labels_before": str(cutoff),
        "leads_used": int(early.sum()),
        "leads_judged": len(late_y),
        "log_odds_shift": shift,
        "observed_rate": float(late_y.mean()),
        "before": {k: metrics_before[k] for k in keep},
        "after": {k: metrics_after[k] for k in keep},
    }
