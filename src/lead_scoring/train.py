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
# A positive gap always means training performed better. PR-AUC is average precision.
HIGHER_IS_BETTER = {
    "pr_auc": True,
    "roc_auc": True,
    "log_loss": False,
    "brier": False,
    "calibration_error": False,
    "precision_at_10pct": True,
}
REPORTED = list(HIGHER_IS_BETTER)


@dataclass(frozen=True)
class CrossValidation:
    metrics: pd.DataFrame  # validation only, one row per fold
    predictions: pd.DataFrame  # out-of-fold: y, p
    gaps: pd.DataFrame  # paired train and validation scores for diagnostics only


def _fit_fold(
    train: pd.DataFrame, validation: pd.DataFrame, algorithm: str, feature_set: str
) -> tuple[dict, dict, np.ndarray]:
    """Fit preprocessing and the model from scratch, using only the training window."""
    if train["completed_purchase"].nunique() < 2:
        raise ValueError("Training needs both buyers and non-buyers")
    x_train = build_features(train, feature_set)
    y_train = train["completed_purchase"].to_numpy()
    pipeline = CANDIDATES[algorithm](feature_set)
    pipeline.fit(x_train, y_train)
    p = predict_probability(pipeline, build_features(validation, feature_set))
    training = score_metrics(y_train, predict_probability(pipeline, x_train))
    held_out = score_metrics(validation["completed_purchase"].to_numpy(), p)
    return training, held_out, p


def metric_gaps(model: str, fold: str, training: dict, validation: dict) -> list[dict]:
    return [
        {
            "model": model,
            "fold": fold,
            "train_leads": training["leads"],
            "validation_leads": validation["leads"],
            "metric": metric,
            "train": training[metric],
            "validation": validation[metric],
            "gap": (training[metric] - validation[metric]) * (1 if higher else -1),
        }
        for metric, higher in HIGHER_IS_BETTER.items()
    ]


def cross_validate(
    development: pd.DataFrame, algorithm: str, feature_set: str, experiment: Experiment
) -> CrossValidation:
    metrics, predictions, gaps = [], [], []
    for fold in rolling_origin_folds(development, experiment):
        if fold.validation["completed_purchase"].nunique() < 2:
            raise ValueError(f"Model selection needs buyers and non-buyers in {fold.name}")
        training, validation, p = _fit_fold(fold.train, fold.validation, algorithm, feature_set)
        metrics.append({"fold": fold.name, **validation})
        gaps.extend(metric_gaps(algorithm, fold.name, training, validation))
        predictions.append(
            pd.DataFrame({"y": fold.validation["completed_purchase"].to_numpy(), "p": p})
        )
    return CrossValidation(
        pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True), pd.DataFrame(gaps)
    )


def learning_curve(
    development: pd.DataFrame, experiment: Experiment, winner: str, gaps: pd.DataFrame
) -> pd.DataFrame:
    """Hold each validation month fixed and add older leads to nested training windows."""
    comparison = "logistic" if winner == "gradient_boosting" else "gradient_boosting"
    models = [winner, comparison]
    # The full-window points have already been fitted during model selection.
    full = gaps.loc[(gaps["metric"] == "pr_auc") & gaps["model"].isin(models)]
    rows = []
    for fold in rolling_origin_folds(development, experiment):
        history = fold.train.sort_values("created_at", kind="stable")
        for fraction in (0.2, 0.4, 0.6, 0.8):
            sample = history.tail(round(fraction * len(history)))
            if sample["completed_purchase"].nunique() < 2:
                continue
            for model in models:
                training, validation, _ = _fit_fold(
                    sample, fold.validation, model, experiment.feature_set
                )
                rows.append(
                    {
                        "model": model,
                        "fold": fold.name,
                        "train_fraction": fraction,
                        "train_leads": len(sample),
                        "validation_leads": len(fold.validation),
                        "train_pr_auc": training["pr_auc"],
                        "validation_pr_auc": validation["pr_auc"],
                    }
                )
    endpoints = full.drop(columns=["metric", "gap"]).rename(
        columns={"train": "train_pr_auc", "validation": "validation_pr_auc"}
    )
    curve = pd.concat([pd.DataFrame(rows), endpoints.assign(train_fraction=1.0)])
    return curve.sort_values(["model", "fold", "train_fraction"], ignore_index=True)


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

    gaps = pd.concat([r.gaps for r in results.values()], ignore_index=True)
    write_csv(gaps, settings.reports_dir / "generalization_gap.csv")
    curve = learning_curve(development, experiment, algorithm, gaps)
    write_csv(curve, settings.reports_dir / "learning_curve.csv")
    charts.learning_curve(curve, algorithm, settings.charts_dir)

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
        training_conversion_rate=float(development["completed_purchase"].mean()),
        validation_metrics=results[algorithm].metrics[REPORTED].mean().to_dict(),
    )
    path = save_and_activate(engine, settings.artifacts_dir, bundle)
    log.info("Registered %s (%s)", bundle.model_version, path)
    return bundle
