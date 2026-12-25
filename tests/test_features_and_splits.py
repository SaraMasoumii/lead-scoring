import numpy as np
import pandas as pd
import pytest

from lead_scoring.config import EXPERIMENT, Experiment
from lead_scoring.features import FEATURE_SETS, FORBIDDEN_FEATURES, LeadImputer, build_features
from lead_scoring.modeling import CANDIDATES, linear_contributions, predict_probability
from lead_scoring.splits import rolling_origin_folds, split_development_test


def fitted(raw, name="logistic"):
    features = build_features(raw)
    return CANDIDATES[name]("compact").fit(features, raw["completed_purchase"]), features


@pytest.mark.parametrize("name", FEATURE_SETS)
def test_no_feature_set_contains_the_target_or_identifiers(name):
    categorical, numeric = FEATURE_SETS[name]
    assert not FORBIDDEN_FEATURES & {*categorical, *numeric}


def test_production_features_ignore_target_margin_and_identifiers(raw):
    changed = raw.assign(
        completed_purchase=1 - raw["completed_purchase"],
        expected_margin=0.0,
        lead_id="x",
        created_at=pd.Timestamp("2030-01-01"),
    )
    pd.testing.assert_frame_equal(build_features(raw), build_features(changed))


def test_a_fixed_model_gives_the_same_scores_whatever_the_outcome(raw):
    pipeline, _ = fitted(raw)
    flipped = raw.assign(completed_purchase=1 - raw["completed_purchase"])
    np.testing.assert_array_equal(
        predict_probability(pipeline, build_features(raw)),
        predict_probability(pipeline, build_features(flipped)),
    )


def test_price_is_imputed_by_product_type_from_training_data_only(raw):
    imputer = LeadImputer(*FEATURE_SETS["compact"]).fit(build_features(raw))
    medians = raw.groupby("product_type")["price"].median()
    new = build_features(raw.iloc[:2].assign(product_type=["carbody", "thirdparty"], price=np.nan))
    out = imputer.transform(new)
    assert out["price"].tolist() == [medians["carbody"], medians["thirdparty"]]
    assert out["price_missing"].tolist() == [1.0, 1.0]


def test_scoring_survives_unseen_missing_and_extreme_values(raw):
    pipeline, _ = fitted(raw)
    odd = raw.iloc[:3].copy()
    odd["channel"] = ["Telegram", None, "SEO"]
    odd["product_type"] = [None, "travel", "carbody"]
    odd["price"] = [np.nan, np.nan, 1e15]
    odd["sessions_last_7d"] = [np.nan, 1e9, 2]
    p = predict_probability(pipeline, build_features(odd))
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_contributions_add_up_to_the_score(raw):
    pipeline, features = fitted(raw)
    contributions, baseline = linear_contributions(pipeline, features)
    p = predict_probability(pipeline, features)
    model = pipeline[-1]
    base = model.intercept_[0] + baseline @ model.coef_[0]
    np.testing.assert_allclose(contributions.sum(axis=1) + base, np.log(p / (1 - p)))
    assert set(contributions.columns) <= set(features.columns)


def test_contributions_are_only_offered_for_linear_models(raw):
    pipeline, features = fitted(raw, "gradient_boosting")
    assert linear_contributions(pipeline, features) is None


def test_every_fold_trains_strictly_before_it_validates(raw):
    development, test = split_development_test(raw, EXPERIMENT)
    assert development["created_at"].max() < EXPERIMENT.test_start <= test["created_at"].min()
    folds = list(rolling_origin_folds(development, EXPERIMENT))
    assert [f.name for f in folds] == ["2026-05", "2026-06", "2026-07"]
    for fold in folds:
        assert fold.train["created_at"].max() < fold.validation["created_at"].min()
        assert not set(fold.train["lead_id"]) & set(fold.validation["lead_id"])
        assert fold.validation["created_at"].max() < EXPERIMENT.test_start


def test_moving_the_test_period_moves_validation_with_it():
    months = Experiment(test_start=pd.Timestamp("2027-02-01")).validation_months
    assert [f"{m:%Y-%m}" for m in months] == ["2026-11", "2026-12", "2027-01"]
    with pytest.raises(ValueError, match="first day of a month"):
        Experiment(test_start=pd.Timestamp("2026-08-15"))
