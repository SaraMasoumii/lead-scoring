"""Command line. Each command is one pipeline stage; `run-all` chains them."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from lead_scoring.audit import audit
from lead_scoring.config import EXPERIMENT, Settings
from lead_scoring.db import connect
from lead_scoring.evaluate import evaluate
from lead_scoring.ingest import load_csv
from lead_scoring.monitor import monitor
from lead_scoring.predict import predict
from lead_scoring.profile import profile
from lead_scoring.registry import activate
from lead_scoring.train import train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lead-scoring", description=__doc__)
    parser.set_defaults(
        file=None, version=None, test_start=EXPERIMENT.test_start, since=None, fail_on_alert=False
    )
    commands = parser.add_subparsers(dest="command", required=True)
    load = commands.add_parser("load", help="append a CSV to raw.leads")
    load.add_argument("--file", type=Path, help="default: the DATA_PATH setting")
    commands.add_parser("profile", help="report data quality and draw the EDA charts")
    fit = commands.add_parser("train", help="compare models, fit the selected one, activate it")
    fit.add_argument(
        "--test-start",
        type=pd.Timestamp,
        default=EXPERIMENT.test_start,
        help="train on leads before this month (YYYY-MM-01) and hold out the rest",
    )
    back = commands.add_parser("activate", help="switch to an earlier model version")
    back.add_argument("version")
    commands.add_parser("evaluate", help="evaluate the active model on leads after its training")
    score = commands.add_parser("predict", help="score leads into ml.lead_predictions")
    watch = commands.add_parser("monitor", help="compare recent leads with the training period")
    for command in (score, watch):
        command.add_argument(
            "--since", type=pd.Timestamp, help="only leads created from this date (YYYY-MM-DD)"
        )
    watch.add_argument(
        "--fail-on-alert", action="store_true", help="exit with code 2 if any check alerts"
    )
    commands.add_parser("audit", help="verify stored data by deriving it again")
    commands.add_parser("run-all", help="run every stage in order")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    settings = Settings.from_env()
    settings.ensure_output_dirs()
    engine = connect(settings.database_url)
    stages = {
        "load": lambda: load_csv(engine, args.file or settings.data_path),
        "profile": lambda: profile(engine, settings, EXPERIMENT),
        "train": lambda: train(engine, settings, replace(EXPERIMENT, test_start=args.test_start)),
        "evaluate": lambda: evaluate(engine, settings, EXPERIMENT),
        "predict": lambda: predict(engine, settings, args.since),
        "monitor": lambda: monitor(engine, settings, args.since),
        "audit": lambda: audit(engine, settings),
    }
    single = {
        **stages,
        "activate": lambda: activate(engine, settings.artifacts_dir, args.version),
    }
    try:
        for name in stages if args.command == "run-all" else [args.command]:
            logging.info("--- %s ---", name)
            outcome = single[name]()
        if args.fail_on_alert and (outcome["status"] == "alert").any():
            return 2
        return 0
    finally:
        engine.dispose()
