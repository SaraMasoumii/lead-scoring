-- Idempotent: safe to run at the start of every command.
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS sales;

-- One row per file ever loaded. The unique checksum makes loading idempotent, even when two
-- loads of the same file run at the same time.
CREATE TABLE IF NOT EXISTS raw.ingestions (
    ingestion_id  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_file   TEXT NOT NULL,
    sha256        CHAR(64) NOT NULL UNIQUE,
    row_count     INTEGER NOT NULL,
    loaded_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- System of record: append-only, and faithful to the files, including duplicates and odd
-- values. Everything else in this database is derived from it and can be rebuilt.
CREATE TABLE IF NOT EXISTS raw.leads (
    ingestion_id               BIGINT NOT NULL REFERENCES raw.ingestions,
    source_row                 INTEGER NOT NULL,
    lead_id                    TEXT NOT NULL,
    created_at                 TIMESTAMP NOT NULL,
    product_type               TEXT,
    channel                    TEXT,
    device                     TEXT,
    partner                    TEXT,
    city                       TEXT,
    insurance_company          TEXT,
    payment_type               TEXT,
    minutes_since_abandonment  DOUBLE PRECISION,
    days_to_policy_expiry      DOUBLE PRECISION,
    price                      DOUBLE PRECISION,
    discount_percent           DOUBLE PRECISION,
    has_previous_purchase      DOUBLE PRECISION,
    visited_offer_page         DOUBLE PRECISION,
    incoming_call_last_24h     DOUBLE PRECISION,
    sessions_last_7d           DOUBLE PRECISION,
    offer_views_last_7d        DOUBLE PRECISION,
    price_comparisons_last_7d  DOUBLE PRECISION,
    days_since_last_visit      DOUBLE PRECISION,
    expected_margin            DOUBLE PRECISION,
    completed_purchase         SMALLINT,  -- NULL while the outcome is still unknown
    PRIMARY KEY (ingestion_id, source_row)
);
CREATE INDEX IF NOT EXISTS leads_lead_id_idx ON raw.leads (lead_id, ingestion_id);

CREATE TABLE IF NOT EXISTS ml.model_versions (
    model_version       TEXT PRIMARY KEY,
    algorithm           TEXT NOT NULL,
    feature_set         TEXT NOT NULL,
    trained_at          TIMESTAMPTZ NOT NULL,
    training_start      TIMESTAMP NOT NULL,
    training_end        TIMESTAMP NOT NULL,  -- exclusive
    training_rows       INTEGER NOT NULL,
    artifact_path       TEXT NOT NULL,       -- relative to the artifacts directory
    artifact_sha256     CHAR(64) NOT NULL,
    validation_metrics  JSONB NOT NULL,
    test_metrics        JSONB,
    is_active           BOOLEAN NOT NULL DEFAULT FALSE
);
-- The database, not the application, guarantees a single active model.
CREATE UNIQUE INDEX IF NOT EXISTS one_active_model ON ml.model_versions (is_active) WHERE is_active;

CREATE TABLE IF NOT EXISTS ml.scoring_runs (
    run_id         UUID PRIMARY KEY,
    model_version  TEXT NOT NULL REFERENCES ml.model_versions,
    predicted_at   TIMESTAMPTZ NOT NULL,
    lead_count     INTEGER NOT NULL,
    -- The run read ingestions up to and including this one, so its input can be read again.
    data_through   BIGINT NOT NULL REFERENCES raw.ingestions
);

-- Existing installations also need the exact cutoff to replay partial batches.
ALTER TABLE ml.scoring_runs ADD COLUMN IF NOT EXISTS scoring_since TIMESTAMP;

-- Append-only: each run is kept, so any past priority list can be explained later.
CREATE TABLE IF NOT EXISTS ml.lead_predictions (
    run_id                UUID NOT NULL REFERENCES ml.scoring_runs ON DELETE CASCADE,
    lead_id               TEXT NOT NULL,
    model_version         TEXT NOT NULL REFERENCES ml.model_versions,
    predicted_at          TIMESTAMPTZ NOT NULL,
    lead_created_at       TIMESTAMP NOT NULL,
    purchase_probability  DOUBLE PRECISION NOT NULL CHECK (purchase_probability BETWEEN 0 AND 1),
    priority_tier         TEXT NOT NULL CHECK (priority_tier IN ('high', 'medium', 'low')),
    priority_rank         INTEGER NOT NULL CHECK (priority_rank > 0),
    expected_value        DOUBLE PRECISION,
    top_reasons           TEXT[] NOT NULL,
    is_out_of_sample      BOOLEAN NOT NULL,
    PRIMARY KEY (run_id, lead_id),
    UNIQUE (run_id, priority_rank)
);
CREATE INDEX IF NOT EXISTS lead_predictions_lead_idx
    ON ml.lead_predictions (lead_id, predicted_at DESC);
-- Serves sales.call_queue filtered by day.
CREATE INDEX IF NOT EXISTS lead_predictions_queue_idx
    ON ml.lead_predictions (run_id, (lead_created_at::date), priority_rank)
    WHERE is_out_of_sample;

CREATE TABLE IF NOT EXISTS ml.monitoring_metrics (
    monitoring_id  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    checked_at     TIMESTAMPTZ NOT NULL,
    model_version  TEXT NOT NULL REFERENCES ml.model_versions,
    window_start   TIMESTAMP NOT NULL,
    window_end     TIMESTAMP NOT NULL,
    check_type     TEXT NOT NULL CHECK (check_type IN ('input', 'score', 'outcome')),
    metric         TEXT NOT NULL,
    value          DOUBLE PRECISION NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('ok', 'warning', 'alert'))
);

-- The stored rank orders the whole batch by full-precision probability, then lead ID.
-- Both windows run after filtering to the latest run's held-out leads. Keep the queue
-- rank as INTEGER so CREATE OR REPLACE also works on databases with the previous view.
CREATE OR REPLACE VIEW sales.call_queue AS
SELECT
    p.lead_created_at::date AS lead_date,
    row_number() OVER (
        PARTITION BY p.lead_created_at::date ORDER BY p.priority_rank
    ) AS daily_rank,
    (row_number() OVER (ORDER BY p.priority_rank))::integer AS priority_rank,
    p.priority_tier,
    p.lead_id,
    round(p.purchase_probability::numeric, 4) AS purchase_probability,
    round(p.expected_value::numeric) AS expected_value,
    p.top_reasons,
    l.product_type,
    l.insurance_company,
    l.city,
    l.price,
    l.discount_percent,
    p.lead_created_at,
    p.predicted_at,
    p.model_version
FROM (SELECT * FROM ml.scoring_runs ORDER BY predicted_at DESC, run_id LIMIT 1) run
JOIN ml.lead_predictions p ON p.run_id = run.run_id
JOIN LATERAL (
    -- The version of the lead that was scored: same rule as processing.clean_leads.
    SELECT * FROM raw.leads r
    WHERE r.lead_id = p.lead_id AND r.ingestion_id <= run.data_through
    ORDER BY r.ingestion_id DESC, r.created_at, r.source_row
    LIMIT 1
) l ON TRUE
WHERE p.is_out_of_sample;
