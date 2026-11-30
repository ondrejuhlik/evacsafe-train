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

Models from 04_Train_RSET.py come with a MODEL CARD (<target>_xgboost.yaml
next to the weights). A model may be an ensemble of several .ubj members
whose predictions are averaged, and its output may be a ratio to a column
(target.normalized_by) rather than seconds. Neither is visible in a weight
file, so a card is registered as a whole:

  * --checkpoint may be the card itself, or any of its .ubj files -- the
    card next to it is then found and used;
  * every member listed on the card is copied (<name>_m<k>.ubj), after its
    SHA-256 is checked against the card;
  * the manifest carries the card's target (incl. normalized_by), the
    prediction rule (mean of members, how to get seconds) and its training
    provenance;
  * --metrics, --features, --seed, --hyperparams and --dataset default to
    what the card records; release gates are checked on the card's scenario
    CV metrics, as in 04_Train_RSET.py (train_rset.yaml release_gates).

Registering one member of an ensemble on its own is refused.

Usage
-----
    python tools/register_model.py \
        --checkpoint 04_results/train_rset/<run>/models/rset_xgboost.yaml \
        --name rset-xgb-v0.1 \
        --gates config/train_rset.yaml \
        [--autocommit] [--tag]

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
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = REPO_ROOT / "02_model" / "release"
BUILD_YAML = REPO_ROOT / "01_code" / "config" / "build_training.yaml"

#: Member suffix of an ensemble weight file written by 04_Train_RSET.py.
MEMBER_RE = re.compile(r"_m\d+$")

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
# Model cards (04_Train_RSET.py)
# --------------------------------------------------------------------------


def resolve_card(checkpoint: Path) -> Path | None:
    """The model card a checkpoint belongs to, or None for a bare weight file.

    A card is <stem>.yaml next to the weights, where an ensemble member
    <stem>_m<k>.ubj belongs to <stem>.yaml.
    """
    if checkpoint.suffix in {".yaml", ".yml"}:
        return checkpoint
    stem = MEMBER_RE.sub("", checkpoint.stem)
    card = checkpoint.with_name(f"{stem}.yaml")
    if card.is_file():
        return card
    if stem != checkpoint.stem:
        raise RegistrationError(
            f"{checkpoint.name} is one member of an ensemble and its card "
            f"{card.name} is missing; a single member is not the model."
        )
    return None


def load_card(path: Path) -> tuple[dict[str, Any], list[Path]]:
    """Read a model card and verify that its member files are the ones it describes."""
    if not path.is_file():
        raise RegistrationError(f"Model card not found: {path}")
    card = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    # Cards before the ensemble (2026-11-27) name one "file" with one hash.
    files = card.get("files") or ([card["file"]] if card.get("file") else [])
    if not files:
        raise RegistrationError(f"{path.name} lists no weight files.")
    hashes = card.get("sha256")
    members = []
    for name in files:
        member = path.parent / name
        if not member.is_file():
            raise RegistrationError(f"{name}, listed in {path.name}, is missing.")
        expected = hashes.get(name) if isinstance(hashes, dict) else hashes
        if not expected:
            raise RegistrationError(f"{path.name} carries no SHA-256 for {name}.")
        if file_sha256(member) != expected:
            raise RegistrationError(
                f"{name} does not match the SHA-256 on {path.name}: the file "
                "comes from another training run than the card."
            )
        members.append(member)
    return card, members


def card_dataset(card: dict[str, Any]) -> Path | None:
    """Training frame of the dataset tag on the card, if it is on this machine."""
    tag = (card.get("training") or {}).get("dataset")
    if not tag or not BUILD_YAML.is_file():
        return None
    build = yaml.safe_load(BUILD_YAML.read_text(encoding="utf-8")) or {}
    frame = REPO_ROOT / build.get("output_dir", "") / tag / "training_frame.parquet"
    return frame if frame.is_file() else None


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
) -> tuple[list[Path], Path]:
    """Copy the weights into release/ and write their manifest.

    `checkpoint` is a bare weight file, or a model card (or one of its
    weight files), in which case every member on the card is registered.
    Returns (weight_paths, manifest_path).
    """
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise RegistrationError(f"Checkpoint not found: {checkpoint}")
    card_path = resolve_card(checkpoint)
    card: dict[str, Any] | None = None
    if card_path is not None:
        card, sources = load_card(card_path)
        logger.info("Model card %s: %d weight file(s), SHA-256 verified",
                    card_path.name, len(sources))
    else:
        sources = [checkpoint]
    for source in sources:
        if source.suffix not in ALLOWED_WEIGHT_SUFFIXES:
            raise RegistrationError(
                f"Suffix {source.suffix!r} is not whitelisted in .gitignore "
                f"under 02_model/release (allowed: "
                f"{sorted(ALLOWED_WEIGHT_SUFFIXES)}). Promoting it would produce a "
                "file git silently ignores."
            )

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    single = len(sources) == 1
    weight_paths = [RELEASE_DIR / (f"{name}{s.suffix}" if single else f"{name}_m{k}{s.suffix}")
                    for k, s in enumerate(sources)]
    manifest_path = RELEASE_DIR / f"{name}.yaml"

    existing = [p.name for p in weight_paths + [manifest_path] if p.exists()]
    if existing and not force:
        raise RegistrationError(
            f"{', '.join(existing)} already exist(s). Releases are immutable -- "
            "bump the version in --name, or pass --force if you really mean "
            "to overwrite it."
        )

    for source in sources:
        size_mb = source.stat().st_size / 1e6
        # CONTEXT.md 4.3: do not introduce Git LFS pre-emptively, introduce it
        # when there is a reason. Warning at the stated threshold is that
        # reason becoming visible.
        if size_mb > 50:
            logger.warning(
                "%s is %.1f MB (> 50 MB). Consider Git LFS: "
                'git lfs track "02_model/release/**/*.pth"',
                source.name,
                size_mb,
            )
    n_releases = len(list(RELEASE_DIR.glob("*.yaml")))
    if n_releases >= 20:
        logger.warning(
            "release/ holds %d manifests (>= 20). Consider Git LFS for weights.",
            n_releases,
        )

    if card is not None:
        card_features = (card.get("input") or {}).get("features")
        if features and card_features and list(features) != list(card_features):
            raise RegistrationError(
                "--features differs from the feature order on the model card; "
                "the card is what the weights were trained with."
            )
        features = features or card_features
        if seed is None:
            seed = (card.get("training") or {}).get("train_seed")

    source_ref = card_path or checkpoint
    manifest: dict[str, Any] = {
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weight_files": [p.name for p in weight_paths],
        "weight_format": sources[0].suffix.lstrip("."),
        "weight_size_bytes": sum(s.stat().st_size for s in sources),
        "weight_sha256": {p.name: file_sha256(s) for p, s in zip(weight_paths, sources)},
        "source_checkpoint": str(source_ref.relative_to(REPO_ROOT))
        if source_ref.is_relative_to(REPO_ROOT)
        else str(source_ref),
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
    if card is not None:
        target = card.get("target") or {}
        # Without these two the weights would be applied wrongly: one member
        # instead of the mean, or a ratio read as seconds.
        manifest["normalized_by"] = target.get("normalized_by")
        manifest["prediction"] = card.get("prediction")
        manifest["model_card"] = {
            "target": target,
            "training": card.get("training"),
            "metrics": card.get("metrics"),
            "framework": card.get("framework"),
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

    for source, weight_path in zip(sources, weight_paths):
        shutil.copy2(source, weight_path)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(manifest, fh, sort_keys=False, allow_unicode=True)

    for weight_path in weight_paths:
        logger.info("Registered %s", _rel(weight_path))
    logger.info("Manifest   %s", _rel(manifest_path))
    return weight_paths, manifest_path


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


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
                        help="Trained weights, or the model card (.yaml) of "
                             "04_Train_RSET.py, which registers all its members.")
    parser.add_argument("--name", required=True,
                        help="Release name, e.g. rset-mlp-v0.1.")
    parser.add_argument("--metrics", default=None,
                        help="Held-out metrics: inline JSON or a .json file. "
                             "Default with a model card: its scenario holdout metrics.")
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

    try:
        card_path = (resolve_card(args.checkpoint) if args.checkpoint.is_file() else None)
        card = load_card(card_path)[0] if card_path is not None else None
    except RegistrationError as exc:
        logger.error("%s", exc)
        return 1

    metrics = _load_maybe_file(args.metrics)
    hyperparams = _load_maybe_file(args.hyperparams)
    features = _load_maybe_file(args.features)
    dataset = args.dataset
    gate_metrics = metrics
    if card is not None:
        card_metrics = card.get("metrics") or {}
        if metrics is None:
            metrics = card_metrics.get("scenario_holdout")
        # release_gates are defined on the scenario CV (train_rset.yaml), the
        # same numbers 04_Train_RSET.py checked them on.
        gate_metrics = card_metrics.get("scenario_cv") or metrics
        training = card.get("training") or {}
        if hyperparams is None and training.get("hyperparams"):
            hp_path = Path(training["hyperparams"])
            if hp_path.is_file():
                hyperparams = _load_maybe_file(str(hp_path))
            else:
                logger.warning("Hyperparameter file on the card not found here: %s", hp_path)
        if dataset is None:
            dataset = card_dataset(card)
            if dataset is not None:
                logger.info("Dataset from the card: %s", dataset)
    if metrics is None:
        logger.error("--metrics is required for a weight file without a model card.")
        return 1

    gates = _load_maybe_file(args.gates) if args.gates else None
    if isinstance(gates, dict) and "release_gates" in gates:
        gates = gates["release_gates"]
    if gates:
        failures = check_gates(gate_metrics, gates)
        if failures:
            logger.error("Release gates NOT met:")
            for failure in failures:
                logger.error("  %s", failure)
            logger.error("Model not promoted.")
            return 1
        logger.info("Release gates met.")

    try:
        weight_paths, manifest_path = register(
            checkpoint=args.checkpoint,
            name=args.name,
            metrics=metrics,
            hyperparams=hyperparams,
            dataset=dataset,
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
        if dataset is not None:
            with manifest_path.open(encoding="utf-8") as fh:
                dataset_hash = (yaml.safe_load(fh)["dataset"] or {}).get(
                    "sha256", "unknown"
                )[:12]
        metric_str = ", ".join(f"{k}={v}" for k, v in (metrics or {}).items())
        autocommit(
            [*weight_paths, manifest_path],
            message=f"model({args.name}): {metric_str} @ dataset {dataset_hash}",
            tag=args.tag,
        )
    else:
        logger.info(
            "Not committed (--autocommit off). To version it:\n  git add %s",
            " ".join(_rel(p) for p in [*weight_paths, manifest_path]),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
