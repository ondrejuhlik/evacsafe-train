"""Central input validation for the EvacSafe Train surrogate pipeline.

This is the SINGLE source of truth for thresholds, validity ranges and hard
training filters. Every pipeline script imports from here; thresholds are
never duplicated at the call site (CONTEXT.md 5.2).

Validity ranges are not hard-coded in this module either -- they are read
from ``config/features_train.yaml``, whose ``range`` entries carry a
``source`` citation (TSI, CSN, public datasheets, SFPE, PD 7974-6). That
keeps the normative provenance of every bound auditable, which is a
deliverable in a safety application, not a nicety.

Provenance rule (CONTEXT.md 5.1, hard rule)
-------------------------------------------
Customer material (Sprava zeleznic) may enter held-out validation and pilot
configuration ONLY. It must never reach training, and model weights must
never be fine-tuned on a customer-specific geometry. Consequently no
building dimension is hard-coded anywhere in the model: the geometry of a
concrete object is an *input configuration file* validated against the
ranges below.

Public API
----------
MODEL_VALIDITY_RANGES     -- dict: feature -> (lo, hi), built from YAML
TRAINING_HARD_FILTERS     -- dict: filter name -> spec
EGRESS_MODES              -- allowed EgressMode levels
InputValidationError      -- raised in mode='strict'
validate_inference_inputs -- range/enum/NaN check for inference payloads
apply_training_hard_filters -- physical-plausibility filtering for training
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Configuration location
# --------------------------------------------------------------------------

CONFIG_DIR = Path(__file__).resolve().parent / "config"
FEATURES_YAML = CONFIG_DIR / "features_train.yaml"

# Groups in features_train.yaml that hold feature definition lists.
_FEATURE_GROUPS = (
    "geometry_rolling_stock",
    "doors",
    "egress_target",
    "occupancy",
    "distances",
    "behavioral",
    "derived_physics",
)


class InputValidationError(ValueError):
    """Raised when inference inputs violate the model's validity domain.

    Carrying a dedicated type (rather than bare ValueError) lets the serving
    layer distinguish "outside the domain the model was trained for" from an
    ordinary programming error, and report it to the user as such.
    """

    def __init__(self, message: str, violations: pd.DataFrame | None = None):
        super().__init__(message)
        self.violations = violations


# --------------------------------------------------------------------------
# Feature specification loading
# --------------------------------------------------------------------------


def load_feature_spec(path: Path | str = FEATURES_YAML) -> dict[str, Any]:
    """Load and lightly sanity-check features_train.yaml.

    Raises FileNotFoundError with an actionable message rather than letting a
    missing config surface as an obscure TypeError deeper in the pipeline.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature specification not found: {path}. "
            "It is versioned in git; check the working tree is complete."
        )
    with path.open(encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)

    missing = [g for g in _FEATURE_GROUPS if g not in spec]
    if missing:
        raise KeyError(
            f"features_train.yaml is missing group(s) {missing}. "
            f"Expected all of {list(_FEATURE_GROUPS)}."
        )
    return spec


def _iter_feature_defs(spec: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for group in _FEATURE_GROUPS:
        for item in spec[group]:
            yield item


def _build_validity_ranges(spec: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Collect every feature that declares an explicit ``range``.

    Features without a range are deliberately absent: a realized statistic
    such as WSstd has no normative bound, and inventing one would be a
    fabricated constraint in a document meant to be auditable.
    """
    ranges: dict[str, tuple[float, float]] = {}
    for item in _iter_feature_defs(spec):
        rng = item.get("range")
        if rng is None:
            continue
        if not (isinstance(rng, list) and len(rng) == 2):
            raise ValueError(
                f"Feature {item['name']!r}: 'range' must be [lo, hi], got {rng!r}."
            )
        lo, hi = float(rng[0]), float(rng[1])
        if lo > hi:
            raise ValueError(f"Feature {item['name']!r}: range lo > hi ({lo} > {hi}).")
        ranges[item["name"]] = (lo, hi)
    return ranges


def _build_categorical_levels(spec: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    levels: dict[str, tuple[str, ...]] = {}
    for item in _iter_feature_defs(spec):
        if item.get("kind") == "categorical":
            levels[item["name"]] = tuple(item["levels"])
    return levels


FEATURE_SPEC = load_feature_spec()

#: feature -> (lo, hi). Built from YAML; do not edit here, edit the YAML.
MODEL_VALIDITY_RANGES: dict[str, tuple[float, float]] = _build_validity_ranges(
    FEATURE_SPEC
)

#: categorical feature -> allowed levels.
CATEGORICAL_LEVELS: dict[str, tuple[str, ...]] = _build_categorical_levels(FEATURE_SPEC)

#: Allowed EgressMode levels, exposed separately because callers branch on it.
EGRESS_MODES: tuple[str, ...] = CATEGORICAL_LEVELS.get("EgressMode", ())

#: Physical constants shared with feature engineering.
SPECIFIC_FLOW: float = float(FEATURE_SPEC["constants"]["specific_flow"]["value"])
WS_MIN_PHYSICAL: float = float(FEATURE_SPEC["constants"]["ws_min_physical"]["value"])


# --------------------------------------------------------------------------
# Training hard filters
# --------------------------------------------------------------------------

# Scope of the ws_min filter.
#
# CONTEXT.md 5.2 describes it as removing 3.36 % of ROWS, while the published
# tunnel code applies it per SCENARIO (Konvergence_obecna_TUNEL.py:13 -- "if
# ANY run has WsMin < 0.3 -> EXCLUDE the whole scenario"). These reconcile:
# scenario-level exclusion *results in* a row loss, and 3.36 % is plausibly
# that resulting fraction rather than a row-level rule.
#
# Default is therefore 'scenario', matching the code that produced the
# published result. 'row' is implemented for comparison.
# TODO(user): confirm which scope to carry over; record the decision in
# 05_docs/ once measured on the first train dataset.
WS_MIN_POLICY = "scenario"  # 'scenario' | 'row'

TRAINING_HARD_FILTERS: dict[str, dict[str, Any]] = {
    "ws_min": {
        "column": "WSmin",
        "op": ">=",
        "value": WS_MIN_PHYSICAL,
        "scope": WS_MIN_POLICY,
        "group_column": "Scenario",
        "source": "Predtechenskii a Milinskii; Fruin",
        "rationale": (
            "Walking below 0.3 m/s is physically unrealistic. In the tunnel "
            "dataset this removed 3.36 % of rows and improved the model."
        ),
    },
    # TODO: add train-specific filters once the first dataset exists, e.g.
    #   - CountDoorsAvail >= 1 (a run with no usable door cannot terminate)
    #   - RSET > 0 and finite
    # Placeholders are intentionally NOT invented here: a filter without a
    # measured justification would silently discard valid data.
}


def apply_training_hard_filters(
    df: pd.DataFrame,
    filters: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply physical-plausibility filters to a training frame.

    Returns ``(kept, report)`` where ``report`` has one row per filter with
    the number and fraction of rows removed -- the numbers that belong in the
    dataset manifest and in the provenance table of a paper.

    A 'scenario'-scoped filter drops every run of a scenario in which any run
    violates the threshold; a 'row'-scoped filter drops only offending rows.
    """
    filters = TRAINING_HARD_FILTERS if filters is None else filters
    kept = df
    rows: list[dict[str, Any]] = []

    for name, spec in filters.items():
        col = spec["column"]
        if col not in kept.columns:
            logger.warning("Hard filter %r skipped: column %r absent.", name, col)
            continue

        value = spec["value"]
        op = spec["op"]
        if op == ">=":
            ok = kept[col] >= value
        elif op == "<=":
            ok = kept[col] <= value
        elif op == ">":
            ok = kept[col] > value
        elif op == "<":
            ok = kept[col] < value
        else:
            raise ValueError(f"Hard filter {name!r}: unsupported op {op!r}.")

        # NaN compares False for every operator above, which would silently
        # discard rows whose value is merely missing. Treat NaN as "unknown,
        # keep" and count it separately instead.
        n_nan = int(kept[col].isna().sum())
        ok = ok | kept[col].isna()

        before = len(kept)
        scope = spec.get("scope", "row")
        if scope == "scenario":
            group_col = spec.get("group_column", "Scenario")
            if group_col not in kept.columns:
                raise KeyError(
                    f"Hard filter {name!r} is scenario-scoped but {group_col!r} "
                    "is not in the frame."
                )
            bad_groups = kept.loc[~ok, group_col].unique()
            kept = kept[~kept[group_col].isin(bad_groups)]
            n_groups = len(bad_groups)
        elif scope == "row":
            kept = kept[ok]
            n_groups = 0
        else:
            raise ValueError(f"Hard filter {name!r}: unknown scope {scope!r}.")

        removed = before - len(kept)
        rows.append(
            {
                "filter": name,
                "column": col,
                "rule": f"{col} {op} {value}",
                "scope": scope,
                "rows_before": before,
                "rows_removed": removed,
                "rows_removed_pct": 100.0 * removed / before if before else 0.0,
                "scenarios_removed": n_groups,
                "nan_kept": n_nan,
                "source": spec.get("source", ""),
            }
        )
        logger.info(
            "Hard filter %-10s %-22s scope=%-8s removed %d/%d rows (%.2f %%), "
            "%d scenarios",
            name,
            f"{col} {op} {value}",
            scope,
            removed,
            before,
            100.0 * removed / before if before else 0.0,
            n_groups,
        )

    return kept.reset_index(drop=True), pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Inference-time validation
# --------------------------------------------------------------------------


def validate_inference_inputs(
    data: pd.DataFrame | Mapping[str, Any],
    mode: str = "strict",
    ranges: Mapping[str, tuple[float, float]] | None = None,
    require: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Check an inference payload against the model's validity domain.

    Parameters
    ----------
    data
        A DataFrame of rows to predict, or a single mapping of feature ->
        value (wrapped into a one-row frame).
    mode
        ``'strict'`` raises InputValidationError on any violation,
        ``'warn'`` logs each violation and returns, ``'silent'`` only
        returns the report. Extrapolating outside the trained domain is the
        failure mode that matters most in a safety application, so 'strict'
        is the default and 'silent' must be an explicit choice.
    ranges
        Override for MODEL_VALIDITY_RANGES (used by tests).
    require
        Features that must be present; missing ones are reported as
        violations rather than ignored.

    Returns
    -------
    DataFrame
        One row per violation: row index, feature, value, bound, kind.
        Empty frame means the payload is inside the validity domain.
    """
    if mode not in {"strict", "warn", "silent"}:
        raise ValueError(
            f"mode must be 'strict', 'warn' or 'silent', got {mode!r}."
        )

    if isinstance(data, pd.DataFrame):
        df = data
    else:
        df = pd.DataFrame([dict(data)])

    ranges = MODEL_VALIDITY_RANGES if ranges is None else ranges
    violations: list[dict[str, Any]] = []

    for feature in require or ():
        if feature not in df.columns:
            violations.append(
                {
                    "row": -1,
                    "feature": feature,
                    "value": None,
                    "bound": None,
                    "kind": "missing_required",
                }
            )

    for feature, (lo, hi) in ranges.items():
        if feature not in df.columns:
            continue
        col = pd.to_numeric(df[feature], errors="coerce")

        # A value that cannot be coerced to a number is a distinct failure
        # from a value that is out of range; conflating them hides typos and
        # locale problems (Pathfinder writes Czech decimal commas).
        for idx in df.index[col.isna() & df[feature].notna()]:
            violations.append(
                {
                    "row": idx,
                    "feature": feature,
                    "value": df.at[idx, feature],
                    "bound": None,
                    "kind": "not_numeric",
                }
            )
        for idx in df.index[df[feature].isna()]:
            violations.append(
                {"row": idx, "feature": feature, "value": None,
                 "bound": None, "kind": "missing"}
            )
        for idx in df.index[col.notna() & (col < lo)]:
            violations.append(
                {"row": idx, "feature": feature, "value": float(col[idx]),
                 "bound": lo, "kind": "below_min"}
            )
        for idx in df.index[col.notna() & (col > hi)]:
            violations.append(
                {"row": idx, "feature": feature, "value": float(col[idx]),
                 "bound": hi, "kind": "above_max"}
            )

    for feature, levels in CATEGORICAL_LEVELS.items():
        if feature not in df.columns:
            continue
        bad = ~df[feature].isin(levels)
        for idx in df.index[bad]:
            violations.append(
                {
                    "row": idx,
                    "feature": feature,
                    "value": df.at[idx, feature],
                    "bound": "|".join(levels),
                    "kind": "invalid_level",
                }
            )

    report = pd.DataFrame(
        violations, columns=["row", "feature", "value", "bound", "kind"]
    )

    if report.empty:
        logger.debug("Inference inputs valid (%d rows checked).", len(df))
        return report

    summary = (
        report.groupby(["feature", "kind"]).size().sort_values(ascending=False)
    )
    message = (
        f"{len(report)} input validation violation(s) across {len(df)} row(s):\n"
        + summary.to_string()
    )

    if mode == "strict":
        raise InputValidationError(message, violations=report)
    if mode == "warn":
        logger.warning(message)
    return report


def validity_domain_table() -> pd.DataFrame:
    """Return the validity domain as a table for model cards and manifests.

    Includes the ``source`` field, so the artefact states where each bound
    comes from instead of asserting it bare.
    """
    rows = []
    for item in _iter_feature_defs(FEATURE_SPEC):
        rng = item.get("range")
        rows.append(
            {
                "feature": item["name"],
                "unit": item.get("unit", ""),
                "kind": item.get("kind", ""),
                "min": rng[0] if rng else None,
                "max": rng[1] if rng else None,
                "source": item.get("source", ""),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":  # pragma: no cover - manual inspection helper
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    table = validity_domain_table()
    print(f"Features declared:      {len(table)}")
    print(f"With normative range:   {len(MODEL_VALIDITY_RANGES)}")
    print(f"Categorical:            {list(CATEGORICAL_LEVELS)}")
    print(f"EgressMode levels:      {list(EGRESS_MODES)}")
    print(f"Specific flow:          {SPECIFIC_FLOW} persons/(m*s)")
    print(f"ws_min physical bound:  {WS_MIN_PHYSICAL} m/s (policy: {WS_MIN_POLICY})")
    print()
    print(table.to_string(index=False))
