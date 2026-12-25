"""Training diagnostics use the history available before each validation month."""

import numpy as np
import pandas as pd
import pytest

from lead_scoring import train
from lead_scoring.config import EXPERIMENT
from lead_scoring.evaluation import score_metrics
from lead_scoring.features import build_features
from lead_scoring.modeling import CANDIDATES, predict_probability
from lead_scoring.splits import rolling_origin_folds, split_development_test


@pytest.mark.parametrize("difference", [0.1, 0.0, -0.1])
def test_gap_is_positive_when_training_performs_better(difference):
    training = dict.fromkeys(train.REPORTED, 0.5 + difference)
    validation = dict.fromkeys(train.REPORTED, 0.5)
    for metric in ("log_loss", "brier", "calibration_error"):
        training[metric] = 0.5 - difference
    rows = train.metric_gaps("model", "month", dict(training, leads=20), dict(validation, leads=10))
    assert len(rows) == 6
    assert all(row["gap"] == pytest.approx(difference) for row in rows)


def test_train_and_validation_metrics_are_paired_without_mixing_predictions(raw):
    development, _ = split_development_test(raw, EXPERIMENT)
    result = train.cross_validate(development, "logistic", "compact", EXPERIMENT)
    out_of_fold = []
    for fold in rolling_origin_folds(development, EXPERIMENT):
        pipeline = CANDIDATES["logistic"]("compact")
        pipeline.fit(build_features(fold.train), fold.train["completed_purchase"])
        rows = result.gaps.loc[result.gaps["fold"] == fold.name].set_index("metric")
        assert rows.index.tolist() == train.REPORTED
        for split, frame in (("train", fold.train), ("validation", fold.validation)):
            p = predict_probability(pipeline, build_features(frame))
            metrics = score_metrics(frame["completed_purchase"].to_numpy(), p)
            assert rows[split].to_dict() == pytest.approx({k: metrics[k] for k in train.REPORTED})
            assert rows[f"{split}_leads"].eq(len(frame)).all()
            if split == "validation":
                out_of_fold.extend(p)
    np.testing.assert_allclose(result.predictions["p"], out_of_fold)


def test_curve_grows_backwards_and_never_uses_the_test_month(raw, monkeypatch):
    development, _ = split_development_test(raw, EXPERIMENT)
    gaps = pd.concat(
        [
            train.cross_validate(development, name, "compact", EXPERIMENT).gaps
            for name in ("logistic", "gradient_boosting")
        ]
    )
    history = list(rolling_origin_folds(development, EXPERIMENT))
    fits = []

    def observe(sample, validation, algorithm, feature_set):
        fold = next(f for f in history if f.validation.index.equals(validation.index))
        assert sample.index.equals(fold.train.tail(len(sample)).index)
        assert sample.created_at.max() < validation.created_at.min()
        assert validation.created_at.max() < EXPERIMENT.test_start
        fits.append((algorithm, fold.name, len(sample)))
        return {"pr_auc": 0.4}, {"pr_auc": 0.2}, None

    monkeypatch.setattr(train, "_fit_fold", observe)
    curve = train.learning_curve(development, EXPERIMENT, "logistic", gaps)
    assert len(curve) == 2 * len(history) * 5
    assert len(fits) == 2 * len(history) * 4  # reuse the full fits
    for (model, fold), group in curve.groupby(["model", "fold"]):
        assert group["train_fraction"].tolist() == [0.2, 0.4, 0.6, 0.8, 1.0]
        assert group["train_leads"].diff().dropna().gt(0).all()
        assert group["validation_leads"].nunique() == 1
        end = group.iloc[-1]
        point = gaps.set_index(["model", "fold", "metric"]).loc[(model, fold, "pr_auc")]
        assert (end.train_pr_auc, end.validation_pr_auc) == (point.train, point.validation)
