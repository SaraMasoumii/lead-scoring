"""Choose a model on April-July, fit it, and register it. The test month is never scored here."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from lead_scoring import charts
from lead_scoring.config import Experiment, Settings
from lead_scoring.db import read_raw_leads
from lead_scoring.evaluation import score_metrics
from lead_scoring.features import FEATURE_SETS, build_features
from lead_scoring.modeling import CANDIDATES, linear_contributions, predict_probability
from lead_scoring.processing import clean_leads, with_known_outcome
from lead_scoring.registry import ModelBundle, model_version, save_and_activate
from lead_scoring.reporting import write_csv
from lead_scoring.splits import rolling_origin_folds, split_development_test

log = logging.getLogger(__name__)
# The feature comparison always uses this model, whichever is selected. It accepts every feature
# set, and the results stay comparable between training runs.
ABLATION_ALGORITHM = "logistic"
REPORTED = ["pr_auc", "roc_auc", "log_loss", "brier", "calibration_error", "precision_at_10pct"]


@dataclass(frozen=True)
class CrossValidation:
    metrics: pd.DataFrame  # one row per fold
    predictions: pd.DataFrame  # out-of-fold: y, p


def cross_validate(
    development: pd.DataFrame, algorithm: str, feature_set: str, experiment: Experiment
) -> CrossValidation:
    metrics, predictions = [], []
    for fold in rolling_origin_folds(development, experiment):
        pipeline = CANDIDATES[algorithm](feature_set)
        pipeline.fit(build_features(fold.train, feature_set), fold.train["completed_purchase"])
        p = predict_probability(pipeline, build_features(fold.validation, feature_set))
        y = fold.validation["completed_purchase"].to_numpy()
        metrics.append({"fold": fold.name, **score_metrics(y, p)})
        predictions.append(pd.DataFrame({"y": y, "p": p}))
    return CrossValidation(pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True))


def select_model(mean_pr_auc: dict[str, float], tolerance: float) -> str:
    """The simplest candidate within `tolerance` of the best. Candidates are simplest first."""
    threshold = max(mean_pr_auc.values()) - tolerance
    return next(name for name, value in mean_pr_auc.items() if value >= threshold)


def train(engine: Engine, settings: Settings, experiment: Experiment) -> ModelBundle:
    leads, report = clean_leads(read_raw_leads(engine))
    development, _ = split_development_test(with_known_outcome(leads), experiment)
    log.info("Training data: %d leads after cleaning (%s)", len(development), report.as_dict())

    results = {
        name: cross_validate(development, name, experiment.feature_set, experiment)
        for name in CANDIDATES
    }
    comparison = pd.concat(
        [r.metrics.assign(model=name) for name, r in results.items()], ignore_index=True
    )
    comparison = comparison[["model", "fold", "leads", "conversion_rate", *REPORTED]]
    write_csv(comparison, settings.reports_dir / "model_comparison.csv")
    charts.model_comparison(comparison, settings.charts_dir)

    means = {name: float(r.metrics["pr_auc"].mean()) for name, r in results.items()}
    algorithm = select_model(means, experiment.simplicity_tolerance)
    log.info(
        "Validation PR-AUC: %s -> selected %s",
        ", ".join(f"{k}={v:.4f}" for k, v in means.items()),
        algorithm,
    )

    ablation = []
    for name in FEATURE_SETS:
        if name == experiment.feature_set:
            fold_metrics = results[ABLATION_ALGORITHM].metrics
        else:
            fold_metrics = cross_validate(development, ABLATION_ALGORITHM, name, experiment).metrics
        ablation.append({"feature_set": name, **fold_metrics[REPORTED].mean().to_dict()})
    write_csv(pd.DataFrame(ablation), settings.reports_dir / "feature_ablation.csv")

    features = build_features(development, experiment.feature_set)
    pipeline = CANDIDATES[algorithm](experiment.feature_set)
    pipeline.fit(features, development["completed_purchase"])
    explained = linear_contributions(pipeline, features)
    if explained is None:  # do not leave an earlier model's chart behind
        (settings.charts_dir / "05_feature_effects.png").unlink(missing_ok=True)
    else:
        charts.feature_effects(pipeline, settings.charts_dir)

    out_of_fold = results[algorithm].predictions
    bundle = ModelBundle(
        model_version=model_version(development, algorithm, experiment),
        algorithm=algorithm,
        feature_set=experiment.feature_set,
        pipeline=pipeline,
        # Cut-offs come from out-of-fold predictions, so they reflect unseen leads.
        tier_cutoffs={
            "high": float(np.quantile(out_of_fold["p"], 1 - experiment.high_tier_share)),
            "medium": float(np.quantile(out_of_fold["p"], 1 - experiment.medium_tier_share)),
        },
        contribution_baseline=None if explained is None else explained[1],
        training_start=development["created_at"].min(),
        training_end=experiment.test_start,
        training_rows=len(development),
        validation_metrics=results[algorithm].metrics[REPORTED].mean().to_dict(),
    )
    path = save_and_activate(engine, settings.artifacts_dir, bundle)
    log.info("Registered %s (%s)", bundle.model_version, path)
    return bundle
