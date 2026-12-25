"""End-to-end integrity check: read back what was stored, and derive it again."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from lead_scoring.config import Settings
from lead_scoring.db import read_raw_leads
from lead_scoring.predict import score_leads
from lead_scoring.processing import clean_leads
from lead_scoring.registry import load_version

log = logging.getLogger(__name__)
TOLERANCE = 1e-9


class AuditError(RuntimeError):
    """Stored data does not match what it was derived from."""


def audit(engine: Engine, settings: Settings) -> None:
    """Raise AuditError if any stored result cannot be reproduced from the raw leads.

    1. Every recorded file still has all its rows.
    2. Every scoring run still has all its predictions.
    3. The latest run, derived again from the same raw data with the same model version,
       gives the same leads, fields and order, including both ranks in sales.call_queue.
    """
    # A concurrent prediction must not change the view between the two reads.
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        incomplete = pd.read_sql(
            text(
                """
                SELECT 'ingestion ' || i.ingestion_id AS item, i.row_count AS expected,
                       (SELECT count(*) FROM raw.leads l
                        WHERE l.ingestion_id = i.ingestion_id) AS found
                FROM raw.ingestions i
                UNION ALL
                SELECT 'scoring run ' || s.run_id, s.lead_count,
                       (SELECT count(*) FROM ml.lead_predictions p WHERE p.run_id = s.run_id)
                FROM ml.scoring_runs s
                """
            ),
            connection,
        ).query("expected != found")
        run = connection.execute(
            text("SELECT * FROM ml.scoring_runs ORDER BY predicted_at DESC, run_id LIMIT 1")
        ).one_or_none()
        if not incomplete.empty:
            raise AuditError(f"Rows are missing or added:\n{incomplete.to_string(index=False)}")
        if run is None:
            raise RuntimeError("There is no scoring run to audit. Run the 'predict' command first.")
        stored = pd.read_sql(
            text("SELECT * FROM ml.lead_predictions WHERE run_id = :run_id"),
            connection,
            params={"run_id": run.run_id},
        ).set_index("lead_id")
        queue = pd.read_sql(
            text(
                "SELECT lead_id, priority_rank, daily_rank FROM sales.call_queue "
                "ORDER BY priority_rank"
            ),
            connection,
        )

    bundle = load_version(engine, settings.artifacts_dir, run.model_version)
    leads, _ = clean_leads(read_raw_leads(engine, through=run.data_through))
    if run.scoring_since is not None:
        leads = leads[leads["created_at"] >= run.scoring_since]
    if leads.empty or set(leads["lead_id"]) != set(stored.index):
        raise AuditError("Lead IDs differ from the batch selected by the recorded cutoff")
    expected = score_leads(bundle, leads).set_index("lead_id")
    stored = stored.loc[expected.index]
    expected["model_version"] = run.model_version
    expected["predicted_at"] = run.predicted_at
    for field in expected:
        actual, wanted = stored[field], expected[field]
        if field in ("purchase_probability", "expected_value"):
            same = np.isclose(
                actual.to_numpy(dtype=float),
                wanted.to_numpy(dtype=float),
                atol=TOLERANCE,
                rtol=0,
                equal_nan=field == "expected_value",
            )
        elif field == "top_reasons":
            same = actual.map(tuple) == wanted.map(tuple)
        else:
            same = actual == wanted
        if not same.all():
            examples = ", ".join(expected.index[~same][:5])
            raise AuditError(f"Incorrect {field} in run {run.run_id}, e.g. {examples}")

    # Derive the ordering from unrounded scores, independently of both stored ranks.
    ranked = expected.reset_index().sort_values(
        ["purchase_probability", "lead_id"], ascending=[False, True], ignore_index=True
    )
    if ranked["priority_rank"].tolist() != list(range(1, len(ranked) + 1)):
        raise AuditError("Batch ranks do not follow probability and lead ID")
    held_out = ranked[ranked["lead_created_at"] >= bundle.training_end]
    daily = held_out.groupby(held_out["lead_created_at"].dt.date).cumcount() + 1
    if (
        queue["lead_id"].tolist() != held_out["lead_id"].tolist()
        or queue["priority_rank"].tolist() != list(range(1, len(held_out) + 1))
        or queue["daily_rank"].tolist() != daily.tolist()
    ):
        raise AuditError("Sales queue membership or ranks differ from the replay")
    log.info(
        "Audit passed: %d predictions and %d queue positions verified", len(stored), len(queue)
    )
