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
    With --test-split random it is a random share of scenarios instead
    (build_training.yaml test_split, which also says why) and the output
    goes to <tag>_test<percent>.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

import importlib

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

# Module name starts with a digit, so it cannot be imported with a statement.
dataset_mod = importlib.import_module("02_Dataset")

SCRIPT = "03_Build_Training_Data.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"
CAMPAIGN_YAML = CONFIG_DIR / "campaign.yaml"
TRAIN_RSET_YAML = CONFIG_DIR / "train_rset.yaml"
PROFILES_YAML = CONFIG_DIR / "occupant_profiles.yaml"

#: Points along the train at which the geometric distance to the nearest
#: usable exit is evaluated (input-only features).
GEO_GRID = 201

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
        "--feature-set",
        default=None,
        help="Named feature set from build_training.yaml feature_sets (e.g. "
             "'inputs' = scenario inputs only). Output goes to <tag>_<set>.",
    )
    parser.add_argument(
        "--test-split",
        default="wagons",
        choices=("wagons", "random"),
        help="Test set: 'wagons' holds out whole wagon counts (campaign.yaml "
             "run.validation_wagon_counts); 'random' a random share of scenarios "
             "(build_training.yaml test_split). 'random' writes to <tag>_test<percent>.",
    )
    parser.add_argument(
        "--keep-flagged",
        action="store_true",
        help="Keep scenarios that tools/check_campaign.py flagged "
             "(build_training.yaml scenario_filter).",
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


def flagged_scenarios(name: str, spec: dict) -> pd.DataFrame:
    """Scenarios flagged by tools/check_campaign.py, with the reason.

    The rule lives in 02_Dataset.read_flagged, which also keeps these
    scenarios out of the dataset in the first place and records them in
    dataset_manifest.yaml. The processed folder is therefore enough on a
    machine that does not hold the campaign: check_runs.csv is read when it
    is there (it covers datasets extracted with --keep-flagged or before
    check_campaign), the manifest otherwise.
    """
    path = REPO_ROOT / spec["check_runs"]
    if path.is_file():
        flagged = dataset_mod.read_flagged(path)
    else:
        manifest_path = (REPO_ROOT / spec["dataset"]).parent / "dataset_manifest.yaml"
        manifest = _load_yaml(manifest_path) if manifest_path.is_file() else {}
        if not manifest.get("scenario_filter_applied"):
            raise FileNotFoundError(
                f"Campaign {name}: the dataset was extracted without the scenario "
                f"filter and {path} is missing. Re-run step 3 (check_campaign, "
                f"02_Dataset) where the campaign lies, copy check_runs.csv here, "
                f"or use --keep-flagged.")
        if manifest.get("scenario_filter_rule") != dataset_mod.FLAG_RULE:
            # Extracted under the older rule that also skipped scenarios with
            # warnings; those runs are not in the dataset and cannot be restored.
            raise FileNotFoundError(
                f"Campaign {name}: the dataset was extracted under another scenario "
                f"filter rule ({manifest.get('scenario_filter_rule', 'with warnings')}, "
                f"now {dataset_mod.FLAG_RULE}) and {path} is missing. Re-run step 3 "
                f"where the campaign lies, or copy check_runs.csv here.")
        flagged = manifest.get("scenarios_skipped_flagged") or {}
        logger.info("Campaign %s: no check_runs.csv here; %d flagged scenarios were "
                    "already left out by 02_Dataset (dataset_manifest.yaml)",
                    name, len(flagged))
    return pd.DataFrame({"Scenario": list(flagged), "reason": list(flagged.values())},
                        columns=["Scenario", "reason"])


def drop_flagged(df: pd.DataFrame, name: str, spec: dict,
                 enabled: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove flagged scenarios of one campaign; return (frame, excluded)."""
    none = pd.DataFrame(columns=["Campaign", "Scenario", "reason"])
    if not enabled:
        return df, none
    if not spec.get("check_runs"):
        logger.info("Campaign %s: no check_runs in build_training.yaml, no scenario filter",
                    name)
        return df, none
    flagged = flagged_scenarios(name, spec)
    before_rows, before_scen = len(df), df["Scenario"].nunique()
    df = df[~df["Scenario"].isin(flagged["Scenario"])].reset_index(drop=True)
    logger.info("Campaign %s: flagged scenarios dropped: %d -> %d scenarios, %d -> %d rows",
                name, before_scen, df["Scenario"].nunique(), before_rows, len(df))
    check_lock_marking(df, name, spec)
    flagged.insert(0, "Campaign", name)
    return df, flagged


def check_lock_marking(df: pd.DataFrame, name: str, spec: dict) -> None:
    """Refuse a dataset that does not mark the locked runs of check_runs.csv.

    Locked runs are dropped one by one through RunValid, which 02_Dataset
    sets from check_runs.csv at extraction. A dataset extracted before the
    campaign check knew the status would keep them silently.
    """
    path = REPO_ROOT / spec["check_runs"]
    if not path.is_file():
        return
    scen = set(df["Scenario"].astype(str))
    locked = {k for k in dataset_mod.read_locked_runs(path) if k[0] in scen}
    marked = (set(zip(df.loc[df["RunLock"], "Scenario"].astype(str),
                      df.loc[df["RunLock"], "Run"].astype(str)))
              if "RunLock" in df.columns else set())
    if locked != marked:
        raise ValueError(
            f"Campaign {name}: check_runs.csv lists {len(locked)} locked runs, the "
            f"dataset marks {len(marked)} ({len(locked - marked)} unmarked). The "
            f"dataset predates the check; re-run step 3 (02_Dataset) for this campaign.")
    if locked:
        logger.info("Campaign %s: %d locked runs in %d scenarios marked RunValid=False",
                    name, len(locked), len({s for s, _ in locked}))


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
    # Everybody leaves along the walkway; with two usable exits the stream
    # splits into two directions.
    df["QueueTimeWalkway"] = df["CountOcc"] / (
        fs * df["WidthWalkway"] * np.maximum(df["CountExitsAvailable"], 1))
    df["TravelTimeCritical"] = df["DistWSmin"] / df["WSmin"]

    df["AnalyticalRSETWalk"] = df["PreEvacmax"] + df["TravelTimeCritical"]
    # EgressStepTime is not computed: its step_time_model is still a TODO in
    # features_train.yaml and StepDrop needs HeightFloorToTOR, which the
    # dataset does not carry. The anchor is therefore the walk + queue form.
    df["AnalyticalRSET"] = df["AnalyticalRSETWalk"] + np.maximum.reduce([
        df["QueueTimeDoor"], df["QueueTimeAisle"], df["QueueTimeWalkway"]])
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

    add_input_only_features(df, fs)
    return ["EgressStepTime", "StepDrop", "DoorStep", "DoorOrigin", "CountStationExits"]


def profile_mean_speeds() -> dict[str, float]:
    """Mean walking speed of the three age profiles (occupant_profiles.yaml)."""
    profiles = _load_yaml(PROFILES_YAML)["profiles"]
    return {k: float(profiles[k]["speed"]["mean"]) for k in ("children", "adults", "seniors")}


def add_input_only_features(df: pd.DataFrame, fs: float) -> None:
    """Estimates of the per-run statistics from scenario inputs alone.

    Dist*, WS* and PreEvac* are realizations of one run (Dist* even travelled
    distances from the solver output), unknown before a simulation. These
    replace them for the 'inputs' feature set (features_train.yaml).

    Geometry along the walkway: nose at x = 0, tail at x = LenTrain, exit
    ahead at -DistExitAhead, exit behind at LenTrain + DistExitBehind; a
    negative distance puts the exit alongside the train. Occupants go to the
    nearer usable exit (profile_on_walkway) and are spread evenly along the
    train.
    """
    needed = ["LenTrain", "DistExitAhead", "DistExitBehind", "ExitAheadAvailable",
              "ExitBehindAvailable", "CountOcc", "WidthWalkway", "RatioChildren", "RatioElderly"]
    missing = [c for c in needed if c not in df.columns or df[c].isna().any()]
    if missing:
        # Older campaigns lack the exit geometry; the default set does not need it.
        logger.warning("Input-only features skipped, columns missing or incomplete: %s",
                       ", ".join(missing))
        return
    length = df["LenTrain"].to_numpy(float)
    x = np.linspace(0.0, 1.0, GEO_GRID)[None, :] * length[:, None]
    ahead_ok = df["ExitAheadAvailable"].to_numpy(float) > 0
    behind_ok = df["ExitBehindAvailable"].to_numpy(float) > 0
    d_ahead = np.abs(x + df["DistExitAhead"].to_numpy(float)[:, None])
    d_behind = np.abs(length[:, None] + df["DistExitBehind"].to_numpy(float)[:, None] - x)
    d_ahead[~ahead_ok] = np.inf
    d_behind[~behind_ok] = np.inf
    nearest = np.minimum(d_ahead, d_behind)
    if not np.isfinite(nearest).all():
        raise ValueError("Scenario without any usable exit: input-only distances undefined.")
    df["DistGeoMax"] = nearest.max(axis=1)
    df["DistGeoMean"] = nearest.mean(axis=1)

    share_ahead = (d_ahead <= d_behind).mean(axis=1)
    df["CountOccWalkwayDir"] = df["CountOcc"] * np.maximum(share_ahead, 1.0 - share_ahead)
    df["QueueTimeWalkwayDir"] = df["CountOccWalkwayDir"] / (fs * df["WidthWalkway"])

    v = profile_mean_speeds()
    rest = 1.0 - df["RatioChildren"] - df["RatioElderly"]
    df["WSExpected"] = (df["RatioChildren"] * v["children"] + df["RatioElderly"] * v["seniors"]
                        + rest * v["adults"])
    df["TravelTimeGeo"] = df["DistGeoMax"] / df["WSExpected"]
    df["AnalyticalRSETInput"] = df["AnalyticalPreEvacMax"] + df["TravelTimeGeo"] + np.maximum.reduce([
        df["QueueTimeDoor"], df["QueueTimeAisle"], df["QueueTimeWalkwayDir"]])


# --------------------------------------------------------------------------
# Feature selection
# --------------------------------------------------------------------------


def resolve_feature_set(build: dict, name: str | None) -> tuple[dict, list[str]]:
    """Exclusions and protected features of the default or a named feature set.

    A named set (build_training.yaml feature_sets) re-admits its `add`
    features, which the default set excludes, and drops its `drop` features.
    """
    exclude = dict(build["features"]["exclude"])
    protected = list(build["features"]["protected"])
    if name is None:
        return exclude, protected
    sets = build.get("feature_sets") or {}
    if name not in sets:
        raise ValueError(f"Unknown feature set {name!r}; defined: {sorted(sets)}.")
    spec = sets[name]
    for feat in spec.get("add", []):
        exclude.pop(feat, None)
    for feat in spec.get("drop", []):
        exclude[feat] = f"feature set {name}: not known before a simulation"
    return exclude, list(spec.get("protected", protected))


def candidate_features(df: pd.DataFrame, build: dict,
                       exclude: dict | None = None) -> tuple[list[str], dict]:
    """YAML features present in the frame, minus exclusions, categoricals, constants."""
    report: dict = {"missing": [], "excluded": {}, "categorical": [], "constant": []}
    exclude = build["features"]["exclude"] if exclude is None else exclude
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


def random_test_units(df: pd.DataFrame, spec: dict) -> pd.Series:
    """Row mask of a random test set, spread evenly over wagon counts and campaigns.

    The unit is a scenario (all its runs) or a whole consist. Units are
    ordered by wagon count and campaign with a random order inside, and
    every 1/fraction-th one is taken (systematic sampling), so each wagon
    count contributes its share.
    """
    unit = str(spec.get("unit", "scenario"))
    if unit not in ("scenario", "consist"):
        raise ValueError(f"test_split.unit must be scenario or consist, got {unit!r}")
    fraction = float(spec["fraction"])
    if not 0.0 < fraction < 0.5:
        raise ValueError(f"test_split.fraction must be in (0, 0.5), got {fraction}")
    key = ["Campaign", "Scenario"] if unit == "scenario" else ["Group"]
    units = (df.groupby(key).agg(CountWagons=("CountWagons", "first"),
                                 Campaign_=("Campaign", "min")).reset_index())
    rng = np.random.default_rng(int(spec["seed"]))
    # Sorted before the draw, so the result does not depend on the row order.
    units = units.sort_values(key).reset_index(drop=True)
    units["_r"] = rng.random(len(units))
    units = units.sort_values(["CountWagons", "Campaign_", "_r"]).reset_index(drop=True)
    pos = (np.arange(len(units)) + rng.random()) * fraction
    units["_test"] = np.floor(pos) > np.floor(pos - fraction)
    picked = df[key].merge(units[key + ["_test"]], on=key, how="left")["_test"].to_numpy()
    logger.info("Random test set: %d of %d %ss (%.1f %%), %d of %d rows; seed %s",
                int(units["_test"].sum()), len(units), unit, 100.0 * units["_test"].mean(),
                int(picked.sum()), len(df), spec["seed"])
    per_count = units.groupby("CountWagons")["_test"].agg(["sum", "size"])
    logger.info("  test %ss per wagon count: %s", unit,
                ", ".join(f"{int(n)}: {int(r['sum'])}/{int(r['size'])}"
                          for n, r in per_count.iterrows()))
    return pd.Series(picked, index=df.index)


def assign_splits(df: pd.DataFrame, holdout_wagons: list[int], n_splits: int,
                  seed: int, test_spec: dict | None = None) -> pd.DataFrame:
    """Set the test rows aside, GroupKFold the rest by Group.

    Without `test_spec` the test set is whole wagon counts; with it a random
    share of scenarios or consists (random_test_units).
    """
    if test_spec is None:
        df["Split"] = np.where(df["CountWagons"].isin(holdout_wagons), "holdout", "cv")
    else:
        df["Split"] = np.where(random_test_units(df, test_spec), "holdout", "cv")
    df["Fold"] = -1
    cv = (df["Split"] == "cv").to_numpy()
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cv_index = df.index[cv]
    for fold, (_, test_idx) in enumerate(gkf.split(cv_index, groups=df.loc[cv, "Group"])):
        df.loc[cv_index[test_idx], "Fold"] = fold

    # Leakage guards: no consist in two folds, no scenario in both parts.
    per_group = df[cv].groupby("Group")["Fold"].nunique()
    if (per_group > 1).any():
        raise RuntimeError(f"Consists split across folds: {list(per_group[per_group > 1].index)}")
    per_scen = df.groupby(["Campaign", "Scenario"])["Split"].nunique()
    if (per_scen > 1).any():
        raise RuntimeError(f"{int((per_scen > 1).sum())} scenarios sit in both CV and test")
    shared = set(df.loc[cv, "Group"]) & set(df.loc[~cv, "Group"])
    if test_spec is None or test_spec.get("unit") == "consist":
        if shared:
            raise RuntimeError(f"{len(shared)} consists sit in both CV and test")
        logger.info("Test set (%s): %d consists, %d rows",
                    f"wagon counts {holdout_wagons}" if test_spec is None else "random consists",
                    df.loc[~cv, "Group"].nunique(), int((~cv).sum()))
    else:
        logger.info("Test set (random scenarios): %d scenarios, %d rows; %d of their %d "
                    "consists also occur in CV (the test asks for a new scenario, not a "
                    "new consist)", len(df[~cv].groupby(["Campaign", "Scenario"])),
                    int((~cv).sum()), len(shared), df.loc[~cv, "Group"].nunique())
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
    tag = "+".join(names) + (f"_{args.feature_set}" if args.feature_set else "")
    test_spec = None
    if args.test_split == "random":
        test_spec = dict(build["test_split"])
        tag += f"_test{round(100 * float(test_spec['fraction']))}"
    exclude, protected = resolve_feature_set(build, args.feature_set)
    logger.info("Feature set: %s", args.feature_set or "default")
    out_dir = REPO_ROOT / build["output_dir"] / tag
    logger.info("Campaigns %s -> %s", names, out_dir)

    # 1. Load and stack campaigns.
    variant_bounds = variant_bounds_from(campaign_cfg)
    filter_on = build["scenario_filter"]["drop_flagged"] and not args.keep_flagged
    frames, excluded = [], []
    for n in names:
        part, dropped = drop_flagged(load_campaign(n, build["campaigns"][n], variant_bounds),
                                     n, build["campaigns"][n], filter_on)
        frames.append(part)
        excluded.append(dropped)
    df = pd.concat(frames, ignore_index=True)
    excluded = pd.concat(excluded, ignore_index=True)
    # Scenario ids repeat across campaigns (both v3 and v4 start at 2000),
    # so a scenario is the (Campaign, Scenario) pair.
    logger.info("Stacked: %d rows, %d scenarios", len(df),
                len(df[["Campaign", "Scenario"]].drop_duplicates()))

    # Censored and locked runs never enter training (02_Dataset.py marks them).
    before = len(df)
    n_lock = int(df["RunLock"].fillna(False).sum()) if "RunLock" in df.columns else 0
    df = df[df["RunValid"]].reset_index(drop=True)
    logger.info("RunValid filter: %d -> %d rows (%d of them walkway locks)",
                before, len(df), n_lock)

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
                       train_cfg["split"]["n_splits"], args.seed, test_spec)

    candidates, feat_report = candidate_features(df, build, exclude)
    features, pruned = prune_correlated(
        df[df["Split"] == "cv"], candidates, protected, args.corr_threshold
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
        "feature_set": args.feature_set,
        "rows": int(len(frame)),
        "scenarios": int(len(frame[["Campaign", "Scenario"]].drop_duplicates())),
        "consists": int(frame["Group"].nunique()),
        "test_split": ({"rule": "wagon_counts",
                        "wagon_counts": list(campaign_cfg["run"]["validation_wagon_counts"])}
                       if test_spec is None else {"rule": "random", **test_spec}),
        "scenarios_holdout": int(len(frame.loc[frame["Split"] == "holdout",
                                               ["Campaign", "Scenario"]].drop_duplicates())),
        "rows_cv": int((frame["Split"] == "cv").sum()),
        "rows_holdout": int((frame["Split"] == "holdout").sum()),
        "holdout_scenarios": sorted(frame.loc[frame["Split"] == "holdout", "Scenario"].unique().tolist()),
        "corr_threshold": args.corr_threshold,
        "oversample": bool((df["SampleWeight"] != 1.0).any()),
        "scenario_filter": bool(filter_on),
        "excluded_scenarios": {n: sorted(g["Scenario"].tolist())
                               for n, g in excluded.groupby("Campaign")},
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
    # For EDA on the full unified dataset: anti-join on (Campaign, Scenario).
    excluded.to_csv(out_dir / "excluded_scenarios.csv", index=False)
    with (out_dir / "build_report.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(report, fh, allow_unicode=True, sort_keys=False)
    logger.info("Wrote %s (%d rows x %d features) and build_report.yaml",
                out_dir / "training_frame.parquet", len(frame), len(features))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
