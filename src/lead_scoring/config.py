"""Settings. Deployment values come from the environment; modelling decisions are code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RANDOM_SEED = 42


@dataclass(frozen=True)
class Settings:
    """Values that differ between environments."""

    database_url: str
    data_path: Path
    artifacts_dir: Path
    reports_dir: Path
    charts_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError(
                "DATABASE_URL is not set. Run through Docker Compose, or export it, for example "
                "postgresql+psycopg://leads:leads@localhost:5433/leads"
            )
        return cls(
            database_url=url,
            data_path=Path(os.environ.get("DATA_PATH", "data/leads.csv")),
            artifacts_dir=Path(os.environ.get("ARTIFACTS_DIR", "artifacts")),
            reports_dir=Path(os.environ.get("REPORTS_DIR", "reports")),
            charts_dir=Path(os.environ.get("CHARTS_DIR", "charts")),
        )

    def ensure_output_dirs(self) -> None:
        """Fail early, with a useful message, if an output directory is not writable."""
        for path in (self.artifacts_dir, self.reports_dir, self.charts_dir):
            path.mkdir(parents=True, exist_ok=True)
            if not os.access(path, os.W_OK):
                raise PermissionError(
                    f"Cannot write to {path}. The charts, reports and artifacts folders must "
                    "belong to the same user."
                )


@dataclass(frozen=True)
class Experiment:
    """Modelling decisions. Changing any of these changes the model version."""

    # Leads created on or after this date are held out until the model is chosen. Move it
    # forward (`train --test-start`) to retrain on newer data.
    test_start: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2026-08-01"))
    # The months just before it are each predicted by a model trained on everything earlier.
    validation_month_count: int = 3
    # A more complex model must beat a simpler one by more than this mean PR-AUC.
    simplicity_tolerance: float = 0.005
    feature_set: str = "compact"
    # Tier cut-offs, as the share of leads at or above them in validation.
    high_tier_share: float = 0.10
    medium_tier_share: float = 0.30
    capacity_levels: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50)
    # Labels from this many days recalibrate the model in the recalibration backtest.
    recalibration_days: int = 14

    def __post_init__(self) -> None:
        if self.test_start != self.test_start.normalize().replace(day=1):
            raise ValueError("The test period must start on the first day of a month")

    @property
    def validation_months(self) -> list[pd.Timestamp]:
        months = range(self.validation_month_count, 0, -1)
        return [self.test_start - pd.DateOffset(months=n) for n in months]


EXPERIMENT = Experiment()
