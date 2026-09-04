"""Promote a trained checkpoint to 02_model/release with a provenance manifest.

Why this exists
---------------
.gitignore only *permits* a .pth to be tracked. A versioned weight file
without a manifest is an uninterpretable artefact: nobody can tell later
which data produced it, on which code, with which seed, or where it is valid.
This script is the only sanctioned way into 02_model/release.

The manifest records, next to <model>.pth as <model>.yaml:
  * timestamp
  * git commit of the code, and whether the tree was dirty at training time
  * SHA-256 of the training dataset
  * seed
  * hyperparameters
  * feature order (the model is meaningless without it)
  * held-out metrics
  * the input validity domain

Auto-commit is opt-in (--autocommit), never the default: a commit is an
outward-facing act and it should be the operator's decision.

Usage
-----
    python tools/register_model.py \
        --checkpoint 02_model/checkpoints/rset_mlp_e187.pth \
        --name rset-mlp-v0.1 \
        --metrics '{"r2": 0.981, "mae": 9.4, "mape": 3.1}' \
        --hyperparams config/train_rset.yaml \
        --dataset 03_data/02_processed/unified_dataset.parquet \
        --features feature_order.json \
        [--autocommit] [--tag]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = REPO_ROOT / "02_model" / "release"

# Formats the whitelist in .gitignore permits under 02_model/release.
ALLOWED_WEIGHT_SUFFIXES = {".pth", ".ubj", ".txt"}

logger = logging.getLogger("register_model")


class RegistrationError(RuntimeError):
    """Raised when a model must not be promoted."""


# --------------------------------------------------------------------------
# Provenance helpers
# --------------------------------------------------------------------------


def _git(*args: str) -> str:
    """Run a git command in the repo, returning stripped stdout."""
    result = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RegistrationError(
            f"git {' '.join(args)} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def git_provenance() -> dict[str, Any]:
    """Capture the code state the model was trained on.

    A dirty tree is recorded rather than blocked: refusing to register would
    lose the model, while a manifest that quietly claimed a clean commit
    would be a false provenance record. The flag is what matters.
    """
    try:
        commit = _git("rev-parse", "HEAD")
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        status = _git("status", "--porcelain")
    except RegistrationError as exc:
        logger.warning("Git provenance unavailable: %s", exc)
        return {"commit": None, "branch": None, "dirty": None}

    dirty = bool(status)
    if dirty:
        logger.warning(
            "Working tree is DIRTY at registration time; recorded in the "
            "manifest as dirty: true."
        )
    return {"commit": commit, "branch": branch, "dirty": dirty}


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Hash a file in chunks -- the dataset is far too large to slurp."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validity_domain() -> dict[str, Any]:
    """Read the validity domain from the central validation module."""
    sys.path.insert(0, str(REPO_ROOT / "01_code"))
    try:
        import data_validation as dv

        return {
            "ranges": {k: list(v) for k, v in dv.MODEL_VALIDITY_RANGES.items()},
            "categorical_levels": {
                k: list(v) for k, v in dv.CATEGORICAL_LEVELS.items()
            },
            "ws_min_policy": dv.WS_MIN_POLICY,
            "specific_flow": dv.SPECIFIC_FLOW,
        }
    except Exception as exc:  # pragma: no cover - config problems surface here
        logger.warning("Could not read validity domain: %s", exc)
        return {}


def _load_maybe_file(value: str | None) -> Any:
    """Accept either an inline JSON string or a path to a JSON/YAML file."""
    if value is None:
        return None
    candidate = Path(value)
    if candidate.is_file():
        with candidate.open(encoding="utf-8") as fh:
            if candidate.suffix in {".yaml", ".yml"}:
                return yaml.safe_load(fh)
            return json.load(fh)
    return json.loads(value)


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------


def check_gates(metrics: dict[str, Any], gates: dict[str, Any]) -> list[str]:
    """Return the list of failed release gates (empty means promote)."""
    failures = []
    for gate, threshold in (gates or {}).items():
        if gate.endswith("_min"):
            key = gate[: -len("_min")]
            if key in metrics and metrics[key] < threshold:
                failures.append(f"{key}={metrics[key]} < required {threshold}")
        elif gate.endswith("_max"):
            key = gate[: -len("_max")]
            if key in metrics and metrics[key] > threshold:
                failures.append(f"{key}={metrics[key]} > allowed {threshold}")
    return failures


def register(
    checkpoint: Path,
    name: str,
    metrics: dict[str, Any],
    hyperparams: dict[str, Any] | None,
    dataset: Path | None,
    features: list[str] | None,
    seed: int | None,
    notes: str | None,
    force: bool = False,
) -> tuple[Path, Path]:
    """Copy the checkpoint into release/ and write its manifest.

    Returns (weight_path, manifest_path).
    """
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise RegistrationError(f"Checkpoint not found: {checkpoint}")
    if checkpoint.suffix not in ALLOWED_WEIGHT_SUFFIXES:
        raise RegistrationError(
            f"Suffix {checkpoint.suffix!r} is not whitelisted in .gitignore "
            f"under 02_model/release (allowed: "
            f"{sorted(ALLOWED_WEIGHT_SUFFIXES)}). Promoting it would produce a "
            "file git silently ignores."
        )

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    weight_path = RELEASE_DIR / f"{name}{checkpoint.suffix}"
    manifest_path = RELEASE_DIR / f"{name}.yaml"

    if weight_path.exists() and not force:
        raise RegistrationError(
            f"{weight_path.name} already exists. Releases are immutable -- "
            "bump the version in --name, or pass --force if you really mean "
            "to overwrite it."
        )

    size_mb = checkpoint.stat().st_size / 1e6
    # CONTEXT.md 4.3: do not introduce Git LFS pre-emptively, introduce it
    # when there is a reason. Warning at the stated threshold is that reason
    # becoming visible.
    if size_mb > 50:
        logger.warning(
            "%s is %.1f MB (> 50 MB). Consider Git LFS: "
            'git lfs track "02_model/release/**/*.pth"',
            checkpoint.name,
            size_mb,
        )
    n_releases = len(list(RELEASE_DIR.glob("*.yaml")))
    if n_releases >= 20:
        logger.warning(
            "release/ holds %d manifests (>= 20). Consider Git LFS for weights.",
            n_releases,
        )

    manifest: dict[str, Any] = {
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weight_file": weight_path.name,
        "weight_format": checkpoint.suffix.lstrip("."),
        "weight_size_bytes": checkpoint.stat().st_size,
        "weight_sha256": file_sha256(checkpoint),
        "source_checkpoint": str(checkpoint.relative_to(REPO_ROOT))
        if checkpoint.is_relative_to(REPO_ROOT)
        else str(checkpoint),
        "code": git_provenance(),
        "seed": seed,
        "metrics_holdout": metrics,
        "hyperparameters": hyperparams,
        "feature_order": features,
        "validity_domain": validity_domain(),
        "notes": notes,
        "provenance_rule": (
            "Customer material enters held-out validation and pilot "
            "configuration only; these weights were never fine-tuned on a "
            "customer-specific geometry (CONTEXT.md 5.1)."
        ),
    }

    if dataset is not None:
        dataset = Path(dataset)
        if not dataset.is_file():
            raise RegistrationError(f"Dataset not found: {dataset}")
        manifest["dataset"] = {
            "path": str(dataset.relative_to(REPO_ROOT))
            if dataset.is_relative_to(REPO_ROOT)
            else str(dataset),
            "sha256": file_sha256(dataset),
            "size_bytes": dataset.stat().st_size,
        }
    else:
        logger.warning(
            "No --dataset given: the manifest cannot state which data trained "
            "this model."
        )
        manifest["dataset"] = None

    if not features:
        logger.warning(
            "No --features given: without a feature order the weights cannot "
            "be applied correctly at inference time."
        )

    shutil.copy2(checkpoint, weight_path)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(manifest, fh, sort_keys=False, allow_unicode=True)

    logger.info("Registered %s", weight_path.relative_to(REPO_ROOT))
    logger.info("Manifest   %s", manifest_path.relative_to(REPO_ROOT))
    return weight_path, manifest_path


def autocommit(paths: list[Path], message: str, tag: str | None = None) -> None:
    """git add + commit the release files, optionally tagging."""
    rel = [str(p.relative_to(REPO_ROOT)) for p in paths]
    _git("add", *rel)
    staged = _git("diff", "--cached", "--name-only")
    if not staged:
        logger.info("Nothing staged; skipping commit.")
        return
    _git("commit", "-m", message)
    logger.info("Committed: %s", message)
    if tag:
        _git("tag", tag)
        logger.info("Tagged: %s (push with: git push origin %s)", tag, tag)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Trained weights in 02_model/checkpoints.")
    parser.add_argument("--name", required=True,
                        help="Release name, e.g. rset-mlp-v0.1.")
    parser.add_argument("--metrics", required=True,
                        help="Held-out metrics: inline JSON or a .json file.")
    parser.add_argument("--hyperparams", default=None,
                        help="Hyperparameters: inline JSON, .json or .yaml.")
    parser.add_argument("--dataset", default=None, type=Path,
                        help="Training dataset to hash into the manifest.")
    parser.add_argument("--features", default=None,
                        help="Feature order: inline JSON list or a .json file.")
    parser.add_argument("--seed", default=None, type=int,
                        help="Seed the model was trained with.")
    parser.add_argument("--notes", default=None,
                        help="Free-text note for the model card.")
    parser.add_argument("--gates", default=None,
                        help="Release gates: inline JSON, or a .yaml holding "
                             "release_gates (e.g. config/train_rset.yaml).")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing release of the same name.")
    parser.add_argument("--autocommit", action="store_true",
                        help="git add + commit the release. Off by default.")
    parser.add_argument("--tag", default=None,
                        help="Also create this git tag, e.g. model/rset-v0.3.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)-8s %(message)s",
    )

    metrics = _load_maybe_file(args.metrics)
    hyperparams = _load_maybe_file(args.hyperparams)
    features = _load_maybe_file(args.features)

    gates = _load_maybe_file(args.gates) if args.gates else None
    if isinstance(gates, dict) and "release_gates" in gates:
        gates = gates["release_gates"]
    if gates:
        failures = check_gates(metrics, gates)
        if failures:
            logger.error("Release gates NOT met:")
            for failure in failures:
                logger.error("  %s", failure)
            logger.error("Model not promoted.")
            return 1
        logger.info("Release gates met.")

    try:
        weight_path, manifest_path = register(
            checkpoint=args.checkpoint,
            name=args.name,
            metrics=metrics,
            hyperparams=hyperparams,
            dataset=args.dataset,
            features=features,
            seed=args.seed,
            notes=args.notes,
            force=args.force,
        )
    except RegistrationError as exc:
        logger.error("%s", exc)
        return 1

    if args.autocommit:
        dataset_hash = "unknown"
        if args.dataset is not None:
            with manifest_path.open(encoding="utf-8") as fh:
                dataset_hash = (yaml.safe_load(fh)["dataset"] or {}).get(
                    "sha256", "unknown"
                )[:12]
        metric_str = ", ".join(f"{k}={v}" for k, v in (metrics or {}).items())
        autocommit(
            [weight_path, manifest_path],
            message=f"model({args.name}): {metric_str} @ dataset {dataset_hash}",
            tag=args.tag,
        )
    else:
        logger.info(
            "Not committed (--autocommit off). To version it:\n"
            "  git add %s %s",
            weight_path.relative_to(REPO_ROOT),
            manifest_path.relative_to(REPO_ROOT),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
