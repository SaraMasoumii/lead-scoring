"""End to end against a real PostgreSQL server. Needs TEST_DATABASE_URL."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from lead_scoring import cli
from lead_scoring.audit import AuditError, audit
from lead_scoring.config import EXPERIMENT, Settings
from lead_scoring.db import connect
from lead_scoring.ingest import load_csv
from lead_scoring.monitor import monitor
from lead_scoring.predict import predict
from lead_scoring.registry import load_active


def query(engine, sql: str) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(text(sql), connection)


def assert_sales_queue(engine, predictions: pd.DataFrame) -> None:
    # Use unrounded probabilities, including the lead ID tie-break, as the reference order.
    expected = predictions.loc[predictions["lead_created_at"] >= EXPERIMENT.test_start].sort_values(
        ["purchase_probability", "lead_id"], ascending=[False, True]
    )
    queue = query(engine, "SELECT * FROM sales.call_queue ORDER BY priority_rank")
    assert not queue.empty
    assert queue["purchase_probability"].is_monotonic_decreasing
    assert queue["lead_id"].tolist() == expected["lead_id"].tolist()
    assert queue["priority_rank"].tolist() == list(range(1, len(expected) + 1))
    assert (queue["daily_rank"] == queue.groupby("lead_date").cumcount() + 1).all()
    top = query(
        engine,
        "SELECT lead_id FROM sales.call_queue WHERE priority_rank <= 100 ORDER BY priority_rank",
    )
    assert top["lead_id"].tolist() == expected["lead_id"].head(100).tolist()


@pytest.fixture
def environment(test_database_url, tmp_path, source, monkeypatch):
    engine = create_engine(test_database_url)
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA IF EXISTS raw, ml, sales CASCADE"))
    engine.dispose()
    # One repeated lead, as in the real file.
    source = pd.concat([source, source.iloc[[100]]])
    path = tmp_path / "leads.csv"
    source.to_csv(path, index=False)
    monkeypatch.setenv("DATABASE_URL", test_database_url)
    monkeypatch.setenv("DATA_PATH", str(path))
    for name in ("ARTIFACTS_DIR", "REPORTS_DIR", "CHARTS_DIR"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    engine = connect(test_database_url)
    yield engine, Settings.from_env(), source
    engine.dispose()


def test_full_pipeline(environment):
    engine, settings, source = environment
    assert cli.main(["run-all"]) == 0

    # Loaded faithfully, scored once per lead.
    assert query(engine, "SELECT count(*) AS n FROM raw.leads")["n"][0] == len(source)
    predictions = query(engine, "SELECT * FROM ml.lead_predictions ORDER BY priority_rank")
    assert len(predictions) == source["Lead ID"].nunique() == predictions["lead_id"].nunique()
    assert predictions["priority_rank"].tolist() == list(range(1, len(predictions) + 1))
    assert predictions["purchase_probability"].is_monotonic_decreasing
    assert (predictions["top_reasons"].map(len) <= 3).all()

    assert_sales_queue(engine, predictions)

    # A second run gives the same model and the same scores.
    version = predictions["model_version"].iloc[0]
    charts = {p.name: p.read_bytes() for p in settings.charts_dir.glob("*.png")}
    assert len(charts) == 10
    assert "10_learning_curve.png" in charts
    reports = {
        name: (settings.reports_dir / name).read_bytes()
        for name in ("generalization_gap.csv", "learning_curve.csv")
    }
    assert cli.main(["run-all"]) == 0
    assert query(engine, "SELECT model_version FROM ml.model_versions")[
        "model_version"
    ].tolist() == [version]
    spread = query(
        engine,
        "SELECT count(DISTINCT run_id) AS runs, "
        "max(purchase_probability) - min(purchase_probability) AS gap "
        "FROM ml.lead_predictions GROUP BY lead_id",
    )
    assert (spread["runs"] == 2).all() and (spread["gap"] == 0).all()
    assert charts == {p.name: p.read_bytes() for p in settings.charts_dir.glob("*.png")}
    for name, content in reports.items():
        assert content == (settings.reports_dir / name).read_bytes()
    # The view shows one run, not both.
    assert_sales_queue(engine, predictions)

    evaluation = json.loads((settings.reports_dir / "evaluation.json").read_text())
    assert evaluation["model_version"] == version
    assert evaluation["metrics"]["roc_auc"] > 0.6

    # Scoring only recent leads works, and becomes the current queue.
    predict(engine, settings, pd.Timestamp("2026-08-20"))
    recent = query(engine, "SELECT min(lead_created_at) AS first FROM sales.call_queue")
    assert recent["first"][0] >= pd.Timestamp("2026-08-20")
    checks = monitor(engine, settings)
    assert not checks.empty
    model = load_active(engine, settings.artifacts_dir)
    observed = source.drop_duplicates("Lead ID").query("`Created At` < '2026-08-01'")
    assert model.training_conversion_rate == pytest.approx(observed["Completed Purchase"].mean())
    assert monitor(engine, settings, pd.Timestamp("2026-08-28")).empty
    assert not (settings.charts_dir / "09_monitoring.png").exists()
    audit(engine, settings)
    # Changing the recorded cutoff must invalidate the replay of a partial run.
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE ml.scoring_runs SET scoring_since = '2026-08-21' "
                "WHERE scoring_since IS NOT NULL"
            )
        )
    with pytest.raises(AuditError, match="Lead IDs"):
        audit(engine, settings)

    # An artifact that was altered after registration is refused.
    artifact = next(settings.artifacts_dir.rglob("model.joblib"))
    artifact.write_bytes(artifact.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="checksum"):
        load_active(engine, settings.artifacts_dir)


def test_loading_the_same_file_again_or_concurrently_adds_nothing(environment):
    engine, settings, source = environment
    with ThreadPoolExecutor(4) as pool:
        added = list(pool.map(lambda _: load_csv(engine, settings.data_path), range(4)))
    assert sorted(added) == [0, 0, 0, len(source)]
    assert query(engine, "SELECT count(*) AS n FROM raw.leads")["n"][0] == len(source)


def test_new_data_extends_history_and_can_be_trained_on(environment, tmp_path):
    engine, settings, source = environment
    for command in ("load", "train", "predict"):
        assert cli.main([command]) == 0
    first = load_active(engine, settings.artifacts_dir)

    # The next file brings September, and a corrected outcome for one known lead.
    september = source.iloc[:1500].copy()
    september["Lead ID"] = "S" + september["Lead ID"].str[1:]
    september["Created At"] = [
        str(t) for t in pd.date_range("2026-09-01", "2026-09-29", periods=1500).floor("s")
    ]
    corrected = source.iloc[[0]].assign(**{"Completed Purchase": 1})
    path = tmp_path / "september.csv"
    pd.concat([september, corrected]).to_csv(path, index=False)
    assert cli.main(["load", "--file", str(path)]) == 0
    assert query(engine, "SELECT count(*) AS n FROM raw.leads")["n"][0] == len(source) + 1501

    # The earlier run still reproduces: it is audited against the data it actually read.
    audit(engine, settings)

    assert cli.main(["train", "--test-start", "2026-09-01"]) == 0
    second = load_active(engine, settings.artifacts_dir)
    assert second.training_rows > first.training_rows
    assert second.model_version != first.model_version
    assert cli.main(["evaluate"]) == 0
    assert cli.main(["predict"]) == 0
    queue = query(engine, "SELECT lead_id FROM sales.call_queue")["lead_id"]
    assert len(queue) == 1500 and queue.str.startswith("S").all()

    # Roll back to the first model.
    assert cli.main(["activate", first.model_version]) == 0
    assert load_active(engine, settings.artifacts_dir).model_version == first.model_version
    with pytest.raises(RuntimeError, match="Unknown model version"):
        cli.main(["activate", "nonsense"])


@pytest.mark.parametrize(
    "damage",
    [
        "UPDATE ml.lead_predictions SET purchase_probability = 0.5 WHERE priority_rank = 7",
        "DELETE FROM ml.lead_predictions WHERE priority_rank = 7",
        "DELETE FROM raw.leads WHERE source_row = 7",
        "UPDATE raw.leads SET offer_views_last_7d = 12 WHERE source_row = 7",
    ],
)
def test_audit_finds_silent_damage(environment, damage):
    engine, settings, _ = environment
    for command in ("load", "train", "predict", "audit"):
        assert cli.main([command]) == 0
    with engine.begin() as connection:
        connection.execute(text(damage))
    with pytest.raises(AuditError):
        audit(engine, settings)


@pytest.mark.parametrize(
    ("column", "value"), [("Price", "cheap"), ("Created At", "yesterday"), ("Lead ID", "")]
)
def test_a_malformed_file_leaves_the_table_untouched(environment, column, value):
    engine, settings, source = environment
    load_csv(engine, settings.data_path)
    broken = source.astype(object)
    broken.iloc[5, broken.columns.get_loc(column)] = value
    broken.to_csv(settings.data_path, index=False)
    with pytest.raises(ValueError):
        load_csv(engine, settings.data_path)
    assert query(engine, "SELECT count(*) AS n FROM raw.leads")["n"][0] == len(source)


def test_leads_without_an_outcome_can_be_scored(environment):
    engine, settings, source = environment
    source = source.astype({"Completed Purchase": object})
    source.loc[source["Created At"] >= "2026-08-01", "Completed Purchase"] = ""
    source.to_csv(settings.data_path, index=False)
    settings.ensure_output_dirs()
    stale = [settings.charts_dir / "07_calibration.png", settings.reports_dir / "capacity.csv"]
    for path in stale:
        path.write_text("stale")
    assert cli.main(["run-all"]) == 0
    report = json.loads((settings.reports_dir / "evaluation.json").read_text())
    assert report["status"] == "awaiting_labels" and report["metrics"] is None
    assert report["labelled_leads"] == 0 and report["pending_leads"] > 0
    assert "NaN" not in (settings.reports_dir / "evaluation.json").read_text()
    assert not any(path.exists() for path in stale)
    assert query(engine, "SELECT test_metrics FROM ml.model_versions").test_metrics.isna().all()
    assert set(pd.read_csv(settings.reports_dir / "monitoring.csv").check_type) == {
        "input",
        "score",
    }
    assert query(engine, "SELECT count(*) AS n FROM sales.call_queue")["n"][0] > 0


@pytest.mark.parametrize("buyers", [100, 99, 0])
def test_monitoring_fails_the_run_when_purchases_collapse(environment, buyers):
    engine, settings, source = environment
    recent = source.index[source["Created At"] >= "2026-08-01"].unique()
    source.loc[recent, "Completed Purchase"] = 0
    source.loc[recent[:buyers], "Completed Purchase"] = 1
    source.to_csv(settings.data_path, index=False)
    if buyers == 0:
        settings.ensure_output_dirs()
        stale = [settings.charts_dir / f for f in ("06_cumulative_gains.png", "07_calibration.png")]
        for path in stale:
            path.write_text("stale")
        assert cli.main(["run-all"]) == 0
        assert not any(path.exists() for path in stale)
        report = json.loads((settings.reports_dir / "evaluation.json").read_text())
        assert report["status"] == "no_buyers"
        assert report["metrics"]["lift_at_10pct"] is None
        assert report["metrics"]["conversion_rate"] == 0
        assert report["recalibration_backtest"] is None
        assert pd.read_csv(settings.reports_dir / "capacity.csv").recall.isna().all()
        assert query(engine, "SELECT count(*) AS n FROM sales.call_queue")["n"][0] > 0
        assert "alert" in pd.read_csv(settings.reports_dir / "monitoring.csv").status.tolist()
    else:
        for command in ("load", "train"):
            assert cli.main([command]) == 0
    assert cli.main(["monitor", "--fail-on-alert"]) == 2
    stored = query(engine, "SELECT * FROM ml.monitoring_metrics WHERE metric = 'conversion_rate'")
    assert set(stored["status"]) == {"alert"}


def test_every_stage_works_when_the_sales_rule_is_the_best_model(environment, rule_source):
    engine, settings, _ = environment
    rule_source.to_csv(settings.data_path, index=False)
    settings.ensure_output_dirs()
    stale = settings.charts_dir / "05_feature_effects.png"
    stale.write_bytes(b"from an earlier model")
    for command in ("load", "train", "evaluate", "predict", "monitor", "audit"):
        assert cli.main([command]) == 0
    assert load_active(engine, settings.artifacts_dir).algorithm == "business_rule"
    assert not stale.exists()  # the rule has no coefficients to show
    predictions = query(engine, "SELECT * FROM ml.lead_predictions")
    assert predictions["purchase_probability"].duplicated().any()
    assert_sales_queue(engine, predictions)
    # The rule gains nothing over itself, and the report says so.
    assert (pd.read_csv(settings.reports_dir / "gain_over_rule.csv")["extra_buyers"] == 0).all()


def test_the_database_allows_only_one_active_model(environment):
    engine, _, _ = environment
    insert = text(
        "INSERT INTO ml.model_versions VALUES (:v, 'a', 'f', now(), now(), now(), 1, 'p', "
        "repeat('0', 64), '{}', NULL, TRUE)"
    )
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(insert, [{"v": "one"}, {"v": "two"}])


def test_commands_explain_what_is_missing(environment):
    engine, settings, _ = environment
    with pytest.raises(RuntimeError, match="'load' command"):
        cli.main(["train"])
    load_csv(engine, settings.data_path)
    with pytest.raises(RuntimeError, match="'train' command"):
        cli.main(["predict"])


def test_audit_checks_order_membership_value_and_reasons(environment):
    engine, settings, _ = environment
    for stage in ("load", "train", "predict", "audit"):
        assert cli.main([stage]) == 0

    # Swap the first two ranks without violating the database uniqueness constraint.
    with engine.begin() as conn:
        for old, new in ((1, 999999), (2, 1), (999999, 2)):
            conn.execute(
                text(
                    "UPDATE ml.lead_predictions SET priority_rank=:new " "WHERE priority_rank=:old"
                ),
                dict(old=old, new=new),
            )
    with pytest.raises(AuditError, match="priority_rank"):
        audit(engine, settings)

    for field, expr in (
        ("is_out_of_sample", "NOT is_out_of_sample"),
        ("expected_value", "expected_value + 1"),
        ("top_reasons", "ARRAY['wrong reason']"),
        ("priority_tier", "CASE priority_tier WHEN 'high' THEN 'low' ELSE 'high' END"),
        ("lead_created_at", "lead_created_at + interval '1 minute'"),
        ("predicted_at", "predicted_at + interval '1 minute'"),
    ):
        run_id = predict(engine, settings)
        with engine.begin() as conn:
            conn.execute(
                text(
                    f"UPDATE ml.lead_predictions SET {field}={expr} "
                    "WHERE priority_rank=1 AND run_id=:run_id"
                ),
                {"run_id": run_id},
            )
        with pytest.raises(AuditError, match=field):
            audit(engine, settings)

    predict(engine, settings)
    with engine.begin() as conn:
        conn.execute(text("ALTER VIEW sales.call_queue RENAME TO original_queue"))
        conn.execute(
            text(
                "CREATE VIEW sales.call_queue AS SELECT * FROM sales.original_queue "
                "WHERE priority_rank>1"
            )
        )
    with pytest.raises(AuditError, match="Sales queue"):
        audit(engine, settings)
