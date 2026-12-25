"""PostgreSQL access: connection, schema, bulk copy and reads."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Sequence
from importlib import resources

import pandas as pd
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import OperationalError

log = logging.getLogger(__name__)


def connect(database_url: str, attempts: int = 10, delay_seconds: float = 2.0) -> Engine:
    """Create an engine, wait until the database answers, and apply the schema."""
    engine = create_engine(database_url, pool_pre_ping=True)
    for attempt in range(1, attempts + 1):
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            break
        except OperationalError:
            if attempt == attempts:
                raise
            log.info("Database is not ready (attempt %d of %d)", attempt, attempts)
            time.sleep(delay_seconds)
    apply_schema(engine)
    return engine


def apply_schema(engine: Engine) -> None:
    ddl = resources.files("lead_scoring").joinpath("sql/schema.sql").read_text(encoding="utf-8")
    with engine.begin() as connection:
        connection.exec_driver_sql(ddl)


def copy_rows(
    connection: Connection, table: str, columns: Sequence[str], rows: Iterable[Sequence]
) -> None:
    """Bulk insert with COPY inside the caller's transaction."""
    statement = f"COPY {table} ({', '.join(columns)}) FROM STDIN"  # trusted identifiers only
    with connection.connection.cursor() as cursor, cursor.copy(statement) as copy:
        for row in rows:
            copy.write_row(row)
    # Fresh statistics now, so that the next query is planned well without waiting for autovacuum.
    connection.exec_driver_sql(f"ANALYZE {table}")


def to_rows(frame: pd.DataFrame) -> Iterable[tuple]:
    """Yield plain Python tuples, with every missing value as None (SQL NULL)."""
    as_objects = frame.astype(object)
    return as_objects.where(frame.notna(), None).itertuples(index=False, name=None)


def read_raw_leads(engine: Engine, through: int | None = None) -> pd.DataFrame:
    """Read raw leads in a fixed order, optionally as they were after an earlier ingestion."""
    query = text(
        "SELECT * FROM raw.leads "
        "WHERE CAST(:through AS BIGINT) IS NULL OR ingestion_id <= :through "
        "ORDER BY ingestion_id, source_row"
    )
    with engine.connect() as connection:
        frame = pd.read_sql(query, connection, params={"through": through})
    if frame.empty:
        raise RuntimeError("raw.leads is empty. Run the 'load' command first.")
    return frame
