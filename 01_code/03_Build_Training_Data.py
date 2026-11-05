"""Feature engineering, hard filters and leakage-free splitting.

Turns unified_dataset.parquet into model-ready matrices.

Decisions that must not change without a measured reason:
  * Hard filters come from data_validation.TRAINING_HARD_FILTERS;
    thresholds are never restated here.
  * Splitting is GroupKFold by Scenario. A random split leaks
    between the 30 runs of one scenario.
  * Correlation pruning happens HERE, not in the feature design.
    The initial set in features_train.yaml is deliberately broad
    (68 candidates); the tunnel project pruned 32 raw columns to 23.
  * Stratified oversampling of congested scenarios is planned from
    the start, not as a later fix: narrow aisles make congestion the
    dominant regime for a train, and it was the known failure mode
    in the tunnel model (penalty > 200 s: 0.5 % of data, MAE 57 s,
    dominated by underestimation).

Implementation notes:
  * Splitting groups by TRAIN CONSIST, not by (Campaign, Scenario). v1 and
    v2 reuse the same Scenario ids with the same consist for 97 ids (tunnel,
    walkway, occupancy and exits were re-drawn), so a consist seen in
    training must never appear in test: a customer brings a train the model
    has not seen. The id alone is not enough either -- re-drawn scenarios
    (2016 and 2051 in v1, 2088 in v2) carry the same id with another train.
  * Oversampling is realised as a per-row SampleWeight, not by duplicating
    rows: it is equivalent for gradient boosting and keeps row counts in
    the report equal to simulated runs.
  * The held-out set is whole scenarios with the real ICE3neo formations
    (campaign.yaml run.validation_wagon_counts), not a random fraction.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

import data_validation as dv
from logging_setup import (
    CONFIG_DIR,
    REPO_ROOT,
    base_parser,
    log_run_header,
    resolve_paths,
    setup_logging,
)

logger = logging.getLogger(__name__)

SCRIPT = "03_Build_Training_Data.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"
CAMPAIGN_YAML = CONFIG_DIR / "campaign.yaml"
TRAIN_RSET_YAML = CONFIG_DIR / "train_rset.yaml"

#: Columns that identify a row or carry a target; never model inputs.
META_COLUMNS = ["Campaign", "Scenario", "Group", "Run", "Consist", "PreEvacVariant",
                "PopulationMix"]

#: Splitting unit: runs of one train consist never straddle train and test.
GROUP_KEY = "Consist"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--campaigns",
        default=None,
        help="Comma-separated campaigns to stack (e.g. 'v2' or 'v1,v2'). "
             "Default from build_training.yaml.",
    )
    parser.add_argument(
        "--corr-threshold",
        type=float,
        default=0.95,
        help="Drop one of each feature pair above this |correlation|.",
    )
    parser.add_argument(
        "--no-oversample",
        action="store_true",
        help="Disable stratified oversampling of congested scenarios.",
    )
    return parser


def _load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_campaign(name: str, spec: dict,
                  variant_bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Load one campaign and give it a uniform pre-movement description."""
    path = REPO_ROOT / spec["dataset"]
    df = pd.read_parquet(path)
    logger.info("Campaign %-3s %-55s %5d rows, %3d scenarios",
                name, spec["dataset"], len(df), df["Scenario"].nunique())

    fill = spec.get("premovement_fill")
    if fill:
        for col, value in fill.items():
            if col in df.columns:
                raise ValueError(
                    f"Campaign {name}: premovement_fill would overwrite existing "
                    f"column {col!r}; the dataset already carries it."
                )
            df[col] = value
        df["PreEvacMedian"] = np.exp(df["PreEvacMu"])
    elif "PreEvacMin" in df.columns:
        # Campaigns generated with truncate_quantiles carry the lower bound
        # per scenario, after jitter; the variant's min would be wrong there.
        logger.info("Campaign %s: PreEvacMin taken from the dataset", name)
    else:
        unknown = set(df["PreEvacVariant"].unique()) - set(variant_bounds)
        if unknown:
            raise KeyError(f"Campaign {name}: variants {unknown} missing in campaign.yaml.")
        # The generator moved both bounds by the jitter factor exp(dmu)
        # (01_Simulace.sample_premovement), and only the upper one reached
        # the manifest. The factor is PreEvacCap / max, so the lower bound
        # is recovered exactly; the bare variant min was up to 16 % off.
        lo = df["PreEvacVariant"].map(lambda v: variant_bounds[v][0])
        hi = df["PreEvacVariant"].map(lambda v: variant_bounds[v][1])
        df["PreEvacMin"] = (lo * df["PreEvacCap"] / hi).round(2)

    df.insert(0, "Campaign", name)
    return df


def variant_bounds_from(campaign_cfg: dict) -> dict[str, tuple[float, float]]:
    """Unjittered truncation bounds (min, max) of every pre-movement variant."""
    return {k: (float(v["min"]), float(v["max"]))
            for k, v in campaign_cfg["premovement"]["variants"].items()}


# --------------------------------------------------------------------------
# Derived features (formulas from features_train.yaml)
# --------------------------------------------------------------------------


def analytical_pre_evac_max(mu, sigma, lo, hi, n) -> np.ndarray:
    """Expected maximum of n draws from a truncated lognormal.

    Quantile 1 - 1/(n+1) of lognormal(mu, sigma) truncated to [lo, hi].
    """
    a = norm.cdf((np.log(lo) - mu) / sigma)
    b = norm.cdf((np.log(hi) - mu) / sigma)
    q = 1.0 - 1.0 / (n + 1.0)
    return np.exp(mu + sigma * norm.ppf(a + q * (b - a)))


def add_derived_features(df: pd.DataFrame) -> list[str]:
    """Compute the derived features that the dataset allows; return skipped ones."""
    fs = dv.SPECIFIC_FLOW

    df["RatioDoorsAvail"] = df["CountDoorsAvail"] / df["CountDoorsTotal"]
    df["WidthEgressEff"] = df["CountDoorsAvail"] * df["WidthDoor"]
    df["DensAisle"] = df["CountOcc"] / (df["CountWagons"] * df["LenWagon"] * df["WidthAisle"])
    df["DensWagonMax"] = df["CountOccPerWagonMax"] / (df["LenWagon"] * df["WidthAisle"])

    df["QueueTimeDoor"] = df["CountOcc"] / (fs * df["WidthEgressEff"])
    df["QueueTimeAisle"] = df["CountOccPerWagonMax"] / (fs * df["WidthAisle"])
    df["TravelTimeCritical"] = df["DistWSmin"] / df["WSmin"]

    df["AnalyticalRSETWalk"] = df["PreEvacmax"] + df["TravelTimeCritical"]
    # EgressStepTime is not computed: its step_time_model is still a TODO in
    # features_train.yaml and StepDrop needs HeightFloorToTOR, which the
    # dataset does not carry. The anchor is therefore the walk + queue form.
    df["AnalyticalRSET"] = df["AnalyticalRSETWalk"] + np.maximum(
        df["QueueTimeDoor"], df["QueueTimeAisle"]
    )
    df["PreEvacRSETRatio"] = df["PreEvacmax"] / df["AnalyticalRSET"]
    df["AnalyticalPreEvacMax"] = analytical_pre_evac_max(
        df["PreEvacMu"].to_numpy(float),
        df["PreEvacSigma"].to_numpy(float),
        df["PreEvacMin"].to_numpy(float),
        df["PreEvacCap"].to_numpy(float),
        df["CountOcc"].to_numpy(float),
    )

    df["BottleneckRatio"] = df["WidthEgressEff"] / df["WidthAisle"]
    df["AisleBottleIndex"] = df["CountOccPerWagonMax"] / df["WidthAisle"]
    df["DoorFlowIndex"] = df["CountOcc"] / df["WidthEgressEff"]
    df["DoorDensPressure"] = df["CountOcc"] / np.maximum(df["CountDoorsAvail"], 1)
    df["MobilityRatio"] = (1.0 / df["PreEvacmean"]) * (1.0 / df["DensAisle"])
    df["PreEvacDensImpact"] = df["PreEvacmean"] * df["DensAisle"]

    df["CongestionPenalty"] = df["RSET"] - df["AnalyticalRSET"]

    return ["EgressStepTime", "StepDrop", "DoorStep", "DoorOrigin", "CountStationExits"]


# --------------------------------------------------------------------------
# Feature selection
# --------------------------------------------------------------------------


def candidate_features(df: pd.DataFrame, build: dict) -> tuple[list[str], dict]:
    """YAML features present in the frame, minus exclusions, categoricals, constants."""
    report: dict = {"missing": [], "excluded": {}, "categorical": [], "constant": []}
    exclude = build["features"]["exclude"]
    candidates = []
    for item in dv._iter_feature_defs(dv.FEATURE_SPEC):
        name = item["name"]
        if name in exclude:
            report["excluded"][name] = exclude[name]
            continue
        if item.get("kind") == "categorical":
            report["categorical"].append(name)
            continue
        if name not in df.columns:
            report["missing"].append(name)
            continue
        if df[name].nunique(dropna=True) <= 1:
            report["constant"].append(name)
            continue
        candidates.append(name)

    logger.info("Feature candidates: %d (missing %d, excluded %d, categorical %d, constant %d)",
                len(candidates), len(report["missing"]), len(report["excluded"]),
                len(report["categorical"]), len(report["constant"]))
    logger.info("  missing in dataset: %s", ", ".join(report["missing"]))
    logger.info("  constant, dropped:  %s", ", ".join(report["constant"]))
    return candidates, report


def prune_correlated(df: pd.DataFrame, candidates: list[str], protected: list[str],
                     threshold: float) -> tuple[list[str], list[dict]]:
    """Greedy pruning: protected features first, then YAML order.

    A feature is dropped when |r| with an already kept feature exceeds the
    threshold. Correlations are computed on the frame passed in, which the
    caller restricts to the CV part so the held-out set does not steer the
    feature set.
    """
    ordered = [f for f in protected if f in candidates] + [
        f for f in candidates if f not in protected
    ]
    corr = df[ordered].corr().abs()
    kept: list[str] = []
    dropped: list[dict] = []
    for feat in ordered:
        clash = [(k, float(corr.at[feat, k])) for k in kept if corr.at[feat, k] > threshold]
        if clash and feat not in protected:
            partner, r = max(clash, key=lambda kr: kr[1])
            dropped.append({"feature": feat, "kept": partner, "abs_r": round(r, 4)})
            logger.info("  prune %-22s |r| = %.3f with kept %s", feat, r, partner)
        else:
            if clash:
                logger.warning("  protected %s kept despite |r| > %.2f with %s",
                               feat, threshold, ", ".join(k for k, _ in clash))
            kept.append(feat)
    logger.info("Correlation pruning |r| > %.2f: %d -> %d features",
                threshold, len(ordered), len(kept))
    return kept, dropped


# --------------------------------------------------------------------------
# Splitting and weighting
# --------------------------------------------------------------------------


def assign_groups(df: pd.DataFrame) -> pd.DataFrame:
    """One Group per train consist, shared across campaigns."""
    codes = {k: i for i, k in enumerate(sorted(df[GROUP_KEY].unique()))}
    df["Group"] = df[GROUP_KEY].map(codes).map(lambda i: f"c{i:04d}")
    per_group = df.groupby("Group")[["Campaign", "Scenario"]].nunique()
    logger.info("Consist groups: %d for %d scenarios; %d span several campaigns, "
                "%d hold several scenario ids",
                df["Group"].nunique(), len(df.groupby(["Campaign", "Scenario"])),
                int((per_group["Campaign"] > 1).sum()), int((per_group["Scenario"] > 1).sum()))
    return df


def assign_splits(df: pd.DataFrame, holdout_wagons: list[int], n_splits: int,
                  seed: int) -> pd.DataFrame:
    """Hold out whole consists by wagon count, GroupKFold the rest by Group."""
    df["Split"] = np.where(df["CountWagons"].isin(holdout_wagons), "holdout", "cv")
    df["Fold"] = -1
    cv = (df["Split"] == "cv").to_numpy()
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cv_index = df.index[cv]
    for fold, (_, test_idx) in enumerate(gkf.split(cv_index, groups=df.loc[cv, "Group"])):
        df.loc[cv_index[test_idx], "Fold"] = fold

    # Leakage guard: no consist may sit in two folds or in both parts.
    per_group = df.groupby("Group")["Fold"].nunique()
    if (per_group > 1).any():
        raise RuntimeError(f"Consists split across folds: {list(per_group[per_group > 1].index)}")

    groups = df.groupby("Group").first()
    logger.info("Held-out wagon counts %s: %d consists, %d rows",
                holdout_wagons, int((groups["Split"] == "holdout").sum()), int((~cv).sum()))
    for fold in range(n_splits):
        part = df[df["Fold"] == fold]
        logger.info("  fold %d: %3d consists, %5d rows", fold, part["Group"].nunique(), len(part))
    return df


def sample_weights(df: pd.DataFrame, sampling: dict, enabled: bool) -> pd.Series:
    """Per-row weights from CongestionPenalty strata (train_rset.yaml sampling)."""
    spec = sampling["stratified_oversampling"]
    if not (enabled and spec.get("enabled", False)):
        logger.info("Oversampling disabled: all weights 1.")
        return pd.Series(1.0, index=df.index)

    edges = [e for e in spec["bins"] if e is not None]
    weights = np.asarray(spec["target_weights"], dtype=float)
    # Bins [0,30), [30,80), [80,200), [200,inf); a penalty below 0 means the
    # anchor overestimates and belongs to the first, unweighted stratum.
    idx = np.clip(np.digitize(df[spec["stratify_on"]], edges[1:]), 0, len(weights) - 1)
    w = pd.Series(weights[idx], index=df.index)
    counts = pd.Series(idx).value_counts().sort_index()
    for i, n in counts.items():
        logger.info("  stratum %d (weight %.1f): %5d rows (%.1f %%)",
                    i, weights[i], n, 100.0 * n / len(df))
    return w


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    resolve_paths(args.config)  # validates paths.yaml; outputs come from build_training.yaml

    build = _load_yaml(BUILD_YAML)
    campaign_cfg = _load_yaml(CAMPAIGN_YAML)
    train_cfg = _load_yaml(TRAIN_RSET_YAML)

    names = args.campaigns.split(",") if args.campaigns else build["default_campaigns"]
    tag = "+".join(names)
    out_dir = REPO_ROOT / build["output_dir"] / tag
    logger.info("Campaigns %s -> %s", names, out_dir)

    # 1. Load and stack campaigns.
    variant_bounds = variant_bounds_from(campaign_cfg)
    df = pd.concat(
        [load_campaign(n, build["campaigns"][n], variant_bounds) for n in names],
        ignore_index=True,
    )
    logger.info("Stacked: %d rows, %d scenario ids", len(df), df["Scenario"].nunique())

    # Censored runs never enter training (02_Dataset.py marks them).
    before = len(df)
    df = df[df["RunValid"]].reset_index(drop=True)
    logger.info("RunValid filter: %d -> %d rows", before, len(df))

    # 2.-3. Derived features including the physical anchors.
    skipped = add_derived_features(df)
    logger.info("Derived features computed; not computable from this dataset: %s",
                ", ".join(skipped))

    # 4. Hard filters, from data_validation only.
    before = len(df)
    df, filter_report = dv.apply_training_hard_filters(df)
    logger.info("Hard filters: %d -> %d rows", before, len(df))

    # Validity domain: the training data must sit inside the declared ranges,
    # otherwise the ranges in features_train.yaml are wrong.
    violations = dv.validate_inference_inputs(df, mode="silent")
    if not violations.empty:
        summary = violations.groupby(["feature", "kind"]).size()
        logger.warning("Training data outside declared validity ranges:\n%s", summary.to_string())
    else:
        logger.info("Validity ranges: all %d rows inside the declared domain.", len(df))

    # 6.-7. Split first, so pruning sees only the CV part.
    df = assign_groups(df)
    df = assign_splits(df, campaign_cfg["run"]["validation_wagon_counts"],
                       train_cfg["split"]["n_splits"], args.seed)

    candidates, feat_report = candidate_features(df, build)
    features, pruned = prune_correlated(
        df[df["Split"] == "cv"], candidates, build["features"]["protected"], args.corr_threshold
    )

    # 8. Oversampling as weights.
    df["SampleWeight"] = sample_weights(df, train_cfg["sampling"], not args.no_oversample)

    targets = [t["column"] for t in dv.FEATURE_SPEC["targets"].values() if "column" in t]
    keep_cols = META_COLUMNS + ["CountWagons", "Split", "Fold", "SampleWeight",
                                "AnalyticalRSET", "CongestionPenalty"] + targets + features
    frame = df[list(dict.fromkeys(keep_cols))]

    report = {
        "script": SCRIPT,
        "seed": args.seed,
        "campaigns": names,
        "rows": int(len(frame)),
        "scenarios": int(frame["Scenario"].nunique()),
        "consists": int(frame["Group"].nunique()),
        "rows_cv": int((frame["Split"] == "cv").sum()),
        "rows_holdout": int((frame["Split"] == "holdout").sum()),
        "holdout_scenarios": sorted(frame.loc[frame["Split"] == "holdout", "Scenario"].unique().tolist()),
        "corr_threshold": args.corr_threshold,
        "oversample": bool((df["SampleWeight"] != 1.0).any()),
        "hard_filters": filter_report.to_dict(orient="records"),
        "validity_violations": int(len(violations)),
        "features": features,
        "targets": targets,
        "feature_report": {**feat_report, "pruned": pruned,
                           "not_computable": skipped},
    }

    if args.dry_run:
        logger.info("Dry run: %d features, nothing written.", len(features))
        return 0

    # 9. Persist.
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "training_frame.parquet", index=False)
    with (out_dir / "build_report.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(report, fh, allow_unicode=True, sort_keys=False)
    logger.info("Wrote %s (%d rows x %d features) and build_report.yaml",
                out_dir / "training_frame.parquet", len(frame), len(features))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
