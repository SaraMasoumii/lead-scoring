import numpy as np
import pandas as pd

from lead_scoring.processing import clean_leads, with_known_outcome


def test_repeated_lead_keeps_first_sighting(raw):
    repeat = raw.iloc[[10]].assign(
        source_row=99_999, created_at=raw["created_at"].iloc[10] - pd.Timedelta(minutes=5)
    )
    cleaned, report = clean_leads(pd.concat([raw, repeat]))
    kept = cleaned[cleaned["lead_id"] == raw["lead_id"].iloc[10]]
    assert kept["source_row"].tolist() == [99_999]
    assert report.duplicate_rows_removed == 1
    assert report.duplicates_with_conflicting_values == 0


def test_a_later_file_updates_a_lead(raw):
    lead = raw.iloc[[10]]
    update = lead.assign(ingestion_id=2, source_row=1, completed_purchase=1, price=5.0)
    cleaned, report = clean_leads(pd.concat([raw.assign(completed_purchase=0), update]))
    kept = cleaned[cleaned["lead_id"] == lead["lead_id"].iloc[0]].iloc[0]
    assert (len(cleaned), kept["completed_purchase"], kept["price"]) == (len(raw), 1, 5.0)
    assert report.rows_superseded_by_later_files == 1
    assert report.duplicate_rows_removed == 0


def test_conflicting_duplicates_are_reported(raw):
    repeat = raw.iloc[[10]].assign(source_row=99_999, price=1.0)
    _, report = clean_leads(pd.concat([raw, repeat]))
    assert report.duplicates_with_conflicting_values == 1


def test_result_does_not_depend_on_row_order(raw):
    first, _ = clean_leads(raw)
    second, _ = clean_leads(raw.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(first, second)


def test_impossible_values_become_missing_but_expired_policies_stay(raw):
    raw.loc[0, ["price", "discount_percent", "visited_offer_page"]] = [-5, 140, 3]
    raw.loc[0, "days_to_policy_expiry"] = -20
    cleaned, report = clean_leads(raw)
    lead = cleaned[cleaned["lead_id"] == raw["lead_id"].iloc[0]].iloc[0]
    assert lead[["price", "discount_percent", "visited_offer_page"]].isna().all()
    assert lead["days_to_policy_expiry"] == -20
    assert report.invalid_values_set_to_missing == 3


def test_input_is_not_modified(raw):
    before = raw.copy(deep=True)
    clean_leads(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_unknown_outcomes_are_excluded_from_training_data(raw):
    raw["completed_purchase"] = raw["completed_purchase"].astype(float)
    raw.loc[:4, "completed_purchase"] = np.nan
    known = with_known_outcome(clean_leads(raw)[0])
    assert len(known) == len(raw) - 5
    assert known["completed_purchase"].isin([0, 1]).all()
