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
       gives the same scores and tiers.
    """
    with engine.connect() as connection:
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
            text(
                "SELECT lead_id, purchase_probability, priority_tier "
                "FROM ml.lead_predictions WHERE run_id = :run_id"
            ),
            connection,
            params={"run_id": run.run_id},
        ).set_index("lead_id")

    bundle = load_version(engine, settings.artifacts_dir, run.model_version)
    leads, _ = clean_leads(read_raw_leads(engine, through=run.data_through))
    again = score_leads(bundle, leads).set_index("lead_id").reindex(stored.index)
    same = np.isclose(
        stored["purchase_probability"], again["purchase_probability"], rtol=0, atol=TOLERANCE
    ) & (stored["priority_tier"] == again["priority_tier"])
    if not same.all():
        examples = ", ".join(stored.index[~same][:5])
        raise AuditError(
            f"{int((~same).sum())} of {len(stored)} predictions in run {run.run_id} "
            f"cannot be reproduced, for example {examples}"
        )
    log.info("Audit passed: all rows present, %d predictions reproduced", len(stored))
