"""Stable, diff-friendly report files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.5f", lineterminator="\n")


def write_json(content: dict, path: Path) -> None:
    text = json.dumps(_rounded(content), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _rounded(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    if isinstance(value, float | np.floating) and np.isnan(value):
        return None
    if isinstance(value, float | np.floating):
        return round(float(value), 5)
    if isinstance(value, np.integer):
        return int(value)
    return value
