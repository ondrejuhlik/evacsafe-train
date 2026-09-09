"""Uniform logging and CLI plumbing shared by all pipeline scripts.

Not part of the structure in CONTEXT.md section 2, added because section 7.7
requires "jednotne logovani" across scripts 01-09 and the alternative is
copying the same handler setup nine times -- the duplication CONTEXT.md 5.2
warns against for thresholds, for the same reason.

Every run writes to stderr and, when --log-file is given, to a file as well.
Log files belong under 04_results/ or 99_scratch/, both git-ignored.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-8s [%(name)s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / "config"


def setup_logging(level: str = "INFO", log_file: Path | str | None = None) -> None:
    """Configure the root logger once, for stderr and optionally a file."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper()))
    # Idempotent: re-running in a notebook must not duplicate every line.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    logging.getLogger(__name__).debug("Logging initialised at %s.", level)


def base_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser carrying the flags every pipeline script accepts."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "paths.yaml",
        help="Path configuration (paths.yaml).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log verbosity.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Additionally write the log to this file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed; always logged so a run can be reproduced.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve inputs and report what would happen; write nothing.",
    )
    return parser


#: Keys in paths.yaml whose value is NOT a path and must be left alone.
#:
#: console_mainclass is a Java class name, "inferno/TestSim". Resolving it
#: turned it into D:\...\SURROGATE_TRAIN\inferno\TestSim, and the solver
#: then failed with a bare ClassNotFoundException that named the mangled
#: path -- every run of a campaign, in zero seconds, with no simulation
#: output. validate_consist.py never hit it because it reads the YAML raw.
NON_PATH_KEYS = frozenset({"console_mainclass"})


def resolve_paths(config_path: Path) -> dict:
    """Load paths.yaml and resolve relative entries against the repo root.

    Every string is treated as a path except the keys in NON_PATH_KEYS; a
    value that merely contains a slash is not necessarily a path.
    """
    import yaml

    with Path(config_path).open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    repo_relative = cfg.get("repo_relative", True)

    def _resolve(value, key=None):
        if isinstance(value, dict):
            return {k: _resolve(v, k) for k, v in value.items()}
        if key in NON_PATH_KEYS:
            return value
        if isinstance(value, str) and repo_relative:
            path = Path(value)
            return path if path.is_absolute() else REPO_ROOT / path
        return value

    return {k: _resolve(v, k) for k, v in cfg.items()}


def log_run_header(logger: logging.Logger, script: str, args) -> None:
    """Log the provenance line that makes a run reconstructable."""
    logger.info("=" * 70)
    logger.info("%s", script)
    logger.info("started    %s", datetime.now().strftime(DATE_FORMAT))
    logger.info("repo root  %s", REPO_ROOT)
    logger.info("seed       %s", getattr(args, "seed", "n/a"))
    if getattr(args, "dry_run", False):
        logger.info("mode       DRY RUN - nothing will be written")
    logger.info("=" * 70)
