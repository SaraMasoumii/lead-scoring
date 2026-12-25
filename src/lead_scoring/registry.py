"""Model bundles on disk, and their versions in PostgreSQL."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sqlalchemy import Connection, Engine, text

from lead_scoring import __version__
from lead_scoring.config import RANDOM_SEED, Experiment

# Source files that determine what a trained model looks like.
_MODEL_SOURCES = ("features.py", "modeling.py", "processing.py", "splits.py", "train.py")


@dataclass(frozen=True)
class ModelBundle:
    """Everything needed to score leads the way the model was validated."""

    model_version: str
    algorithm: str
    feature_set: str
    pipeline: Pipeline
    tier_cutoffs: dict[str, float]
    contribution_baseline: np.ndarray | None
    training_start: pd.Timestamp
    training_end: pd.Timestamp  # exclusive
    training_rows: int
    validation_metrics: dict
    training_conversion_rate: float | None = None  # Older bundles lack this snapshot.


def model_version(development: pd.DataFrame, algorithm: str, experiment: Experiment) -> str:
    """Same data, code, settings and scikit-learn version -> same model version."""
    digest = hashlib.sha256()
    content = development.drop(columns=["ingestion_id", "source_row"])  # not how it was loaded
    digest.update(pd.util.hash_pandas_object(content, index=False).to_numpy().tobytes())
    digest.update(repr((algorithm, experiment, RANDOM_SEED, sklearn.__version__)).encode())
    for name in _MODEL_SOURCES:
        source = resources.files("lead_scoring").joinpath(name).read_text(encoding="utf-8")
        digest.update(source.encode())  # text mode, so line endings do not matter
    return f"{__version__}-{algorithm}-{digest.hexdigest()[:10]}"


def save_and_activate(engine: Engine, artifacts_dir: Path, bundle: ModelBundle) -> Path:
    """Write the artifact, then make it the active model in one transaction."""
    relative = f"{bundle.model_version}/model.joblib"
    path = artifacts_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    with engine.begin() as connection:
        _deactivate_current(connection)
        connection.execute(
            text(
                """
                INSERT INTO ml.model_versions (
                    model_version, algorithm, feature_set, trained_at, training_start,
                    training_end, training_rows, artifact_path, artifact_sha256,
                    validation_metrics, is_active
                ) VALUES (
                    :model_version, :algorithm, :feature_set, :trained_at, :training_start,
                    :training_end, :training_rows, :path, :sha256, CAST(:metrics AS JSONB), TRUE
                )
                ON CONFLICT (model_version) DO UPDATE SET
                    trained_at = EXCLUDED.trained_at,
                    artifact_path = EXCLUDED.artifact_path,
                    artifact_sha256 = EXCLUDED.artifact_sha256,
                    validation_metrics = EXCLUDED.validation_metrics,
                    is_active = TRUE
                """
            ),
            {
                "model_version": bundle.model_version,
                "algorithm": bundle.algorithm,
                "feature_set": bundle.feature_set,
                "trained_at": datetime.now(UTC),
                "training_start": bundle.training_start.to_pydatetime(),
                "training_end": bundle.training_end.to_pydatetime(),
                "training_rows": bundle.training_rows,
                "path": relative,
                "sha256": _sha256(path),
                "metrics": json.dumps(bundle.validation_metrics),
            },
        )
    return path


def activate(engine: Engine, artifacts_dir: Path, version: str) -> None:
    """Make an earlier version active again, after checking that it can still be loaded."""
    load_version(engine, artifacts_dir, version)
    with engine.begin() as connection:
        _deactivate_current(connection)
        connection.execute(
            text("UPDATE ml.model_versions SET is_active = TRUE WHERE model_version = :version"),
            {"version": version},
        )


def load_active(engine: Engine, artifacts_dir: Path) -> ModelBundle:
    with engine.connect() as connection:
        version = connection.execute(
            text("SELECT model_version FROM ml.model_versions WHERE is_active")
        ).scalar_one_or_none()
    if version is None:
        raise RuntimeError("There is no active model. Run the 'train' command first.")
    return load_version(engine, artifacts_dir, version)


def load_version(engine: Engine, artifacts_dir: Path, version: str) -> ModelBundle:
    """Load a registered model, refusing a file that is not the one that was registered."""
    with engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT artifact_path, artifact_sha256 FROM ml.model_versions "
                "WHERE model_version = :version"
            ),
            {"version": version},
        ).one_or_none()
        known = connection.execute(
            text("SELECT model_version FROM ml.model_versions ORDER BY trained_at")
        ).scalars()
        if row is None:
            raise RuntimeError(f"Unknown model version {version}. Known: {', '.join(known)}")
    path = artifacts_dir / row.artifact_path
    if not path.exists():
        raise RuntimeError(f"{path} is missing. Run the 'train' command again.")
    if _sha256(path) != row.artifact_sha256:
        raise RuntimeError(f"{path} does not match its registered checksum; refusing to load it.")
    return joblib.load(path)


def _deactivate_current(connection: Connection) -> None:
    """The lock makes concurrent activations take turns instead of failing half-way."""
    connection.execute(text("LOCK TABLE ml.model_versions IN SHARE ROW EXCLUSIVE MODE"))
    connection.execute(text("UPDATE ml.model_versions SET is_active = FALSE WHERE is_active"))


def save_test_metrics(engine: Engine, version: str, metrics: dict | None) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE ml.model_versions SET test_metrics = CAST(:metrics AS JSONB) "
                "WHERE model_version = :version"
            ),
            {
                "metrics": json.dumps(metrics, allow_nan=False) if metrics is not None else None,
                "version": version,
            },
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
