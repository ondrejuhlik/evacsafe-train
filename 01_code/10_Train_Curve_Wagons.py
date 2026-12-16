"""Train the evacuation curve and the wagon and train clearance times from scenario inputs.

Three extra outputs of the web application, next to RSET. Both are learned on
the SCENARIO level (mean over the valid runs) from the input-only feature
set (03_Build_Training_Data.py --feature-set inputs), so the application
can evaluate them without a simulation.

Evacuation curve
    Target: time by which a given fraction of the occupants has left, from
    curve_targets.parquet (02_Dataset.py, 50 fractions per scenario). One
    model over long rows (scenario x fraction) with Fraction as a feature
    and a monotone constraint on it, so a predicted curve never runs
    backwards. Learned as a ratio to AnalyticalRSETInput when the dataset
    carries it (same reason as train_rset.yaml target.normalize_by).

Wagon clearance
    Target: time of the LAST PASSAGE through the boarding doors of a wagon
    (max Last_Out over its doors in the Door Flow Rates table), i.e. when
    the last person stepped from that wagon onto the walkway. Doors are
    assigned to wagons by their order in the table, which follows the
    consist; a run whose doors do not match the consist is skipped and
    counted. One model over long rows (scenario x wagon).

Train clearance
    Target: time of the last passage through ANY boarding door of the train,
    i.e. the maximum of the wagon clearance times within a run, averaged over
    the valid runs. A model of its own, because the maximum of the predicted
    wagon means is biased low (measured -3.4 % on the holdout, 17 % of the
    scenarios under by more than 10 %): a mean of maxima exceeds the maximum
    of means. One row per scenario, ratio to AnalyticalRSETInput.
    WagonOcc is the number of EVACUATING occupants seated in the wagon, read
    from the occupant table of the scenario's first run (behaviour tag
    "[vuz NN]"; wheelchair users wait in place and carry no tag). It is an
    input the application knows. The number of persons who actually used
    the wagon's doors (WagonUse) is NOT a feature: it is a simulation output
    and differs a lot from the occupancy (measured on v7 2009: 59 through
    the doors of a head wagon seating 45, 26 through those of a tail wagon
    seating 51), because occupants also leave through neighbouring wagons.

Splits, folds and the seed ensemble are those of 04_Train_RSET.py: folds
come from the training frame (GroupKFold by consist), every model is the
mean of ensemble.n_seeds members, the final members use the median best
iteration of the folds on all CV rows.

Writes 04_results/train_extras/<dataset>_<stamp>/ : metrics.yaml,
curve_predictions.csv, wagon_predictions.csv, train_clear_predictions.csv, models/ (.ubj members and a
card per target).
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from logging_setup import (
    CONFIG_DIR,
    REPO_ROOT,
    base_parser,
    log_run_header,
    resolve_paths,
    setup_logging,
)

logger = logging.getLogger(__name__)

SCRIPT = "10_Train_Curve_Wagons.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"

# Module names start with a digit, so they cannot be imported with a statement.
train_mod = importlib.import_module("04_Train_RSET")

KEY = ["Campaign", "Scenario"]

#: Boarding door of a wagon in the Door Flow Rates table. The stem is the
#: module name; VYSTUP doors and ramps do not match.
BOARDING_RE = re.compile(r"^Floor 0,0 m->(ICE3neo_\dtrida_[a-z]+)_up_\w*door$")

#: Wagon of an evacuating occupant in the behaviour name (train_assembly.py).
WAGON_TAG_RE = re.compile(r"\[vuz (\d+)\]")

NORMALIZER = "AnalyticalRSETInput"

WAGON_FEATURES = ["WagonIndex", "WagonPosRel", "WagonDoors", "WagonClass", "WagonOcc",
                  "WagonOccPerDoor", "WagonDistExit", "WagonOccUpstream",
                  "WagonOccDownstream"]


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--hyperparams", default=CONFIG_DIR / "train_rset.yaml", type=Path,
                        help="Hyperparameter configuration (models.xgboost, ensemble).")
    parser.add_argument("--dataset", default="v7+v8_inputs_test10",
                        help="Training set tag of 03_Build_Training_Data.py; an "
                             "input-only set, so the app can compute its features.")
    parser.add_argument("--ensemble", type=int, default=None,
                        help="Seeds averaged per model; default ensemble.n_seeds.")
    parser.add_argument("--targets", default="curve,wagons,train",
                        help="Comma-separated subset of: curve, wagons, train.")
    return parser


def _load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def scenario_inputs(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per scenario: its inputs and its split."""
    g = frame.groupby(KEY)
    # CountWagons is usually a feature already; a column must not come twice.
    meta = [c for c in ("Group", "Split", "Fold", "CountWagons") if c not in features]
    scen = g[features].mean().join(g[meta].first())
    return scen.reset_index()


def processed_dir(build: dict, campaign: str) -> Path:
    return (REPO_ROOT / build["campaigns"][campaign]["dataset"]).parent


def load_curve_targets(build: dict, campaigns: list[str]) -> pd.DataFrame:
    parts = []
    for name in campaigns:
        part = pd.read_parquet(processed_dir(build, name) / "curve_targets.parquet")
        part.insert(0, "Campaign", name)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["Scenario"] = out["Scenario"].astype(str)
    return out


def wagon_stem(kind: str) -> str:
    """'standard_2' -> 'ICE3neo_2trida_standard' (module name in the door table)."""
    typ, cls = kind.rsplit("_", 1)
    return f"ICE3neo_{cls}trida_{typ}"


def split_doors(stems: list[str], names: list[str], consist: list[str]) -> list[list[int]] | None:
    """Assign the boarding doors of one run, in table order, to the wagons.

    A wagon takes the consecutive doors of its module until a door name
    repeats, which is where the next wagon of the same module starts.
    Returns None when the table does not match the consist.
    """
    out, i = [], 0
    for kind in consist:
        stem, seen, idx = wagon_stem(kind), set(), []
        while i < len(stems) and stems[i] == stem and names[i] not in seen:
            seen.add(names[i])
            idx.append(i)
            i += 1
        if not idx:
            return None
        out.append(idx)
    return out if i == len(stems) else None


def wagon_runs(build: dict, campaigns: list[str], valid: pd.DataFrame) -> pd.DataFrame:
    """Per valid run and wagon: clearance time, persons through its doors, door count."""
    rows, skipped, total = [], 0, 0
    for name in campaigns:
        pdir = processed_dir(build, name)
        doors = pd.read_parquet(pdir / "exit_usage.parquet")
        doors["Scenario"] = doors["Scenario"].astype(str)
        doors["Run"] = doors["Run"].astype(str)
        stem = doors["Door"].str.extract(BOARDING_RE, expand=False)
        doors = doors[stem.notna()].assign(Stem=stem[stem.notna()])
        consists = (pd.read_parquet(pdir / "unified_dataset.parquet", columns=["Scenario", "Consist"])
                    .assign(Scenario=lambda d: d["Scenario"].astype(str))
                    .drop_duplicates("Scenario").set_index("Scenario")["Consist"])
        keep = set(map(tuple, valid.loc[valid["Campaign"] == name, ["Scenario", "Run"]]
                       .astype(str).to_numpy()))
        for (scen, run), g in doors.groupby(["Scenario", "Run"], sort=False):
            if (scen, run) not in keep:
                continue
            total += 1
            consist = consists[scen].split("+")
            groups = split_doors(g["Stem"].tolist(), g["Door"].tolist(), consist)
            if groups is None:
                skipped += 1
                continue
            last = g["Last_Out"].to_numpy(float)
            use = g["Total_Use"].to_numpy(float)
            for k, idx in enumerate(groups):
                rows.append({"Campaign": name, "Scenario": scen, "Run": run, "Wagon": k + 1,
                             "WagonKind": consist[k], "WagonDoors": len(idx),
                             "ClearTime": float(np.max(last[idx])),
                             "WagonUse": float(np.sum(use[idx]))})
    logger.info("Wagon runs: %d valid runs read, %d skipped (door table does not match "
                "the consist), %d wagon rows", total, skipped, len(rows))
    return pd.DataFrame(rows)


def valid_wagon_runs(build: dict, campaigns: list[str], frame: pd.DataFrame) -> pd.DataFrame:
    """Wagon rows of the valid runs of the training frame."""
    valid = frame[KEY + ["Run"]].astype({"Scenario": str, "Run": str})
    return wagon_runs(build, campaigns, valid)


def wagon_occupancy(build: dict, campaigns: list[str], scenarios: pd.DataFrame) -> pd.DataFrame:
    """Evacuating occupants seated in each wagon, from the first run of every scenario.

    The occupants are the same in all runs of a scenario (the runs differ in
    seeds only), so one occupant table is enough.
    """
    rows, missing = [], 0
    for name in campaigns:
        cdir = REPO_ROOT / build["campaigns"][name]["campaign_dir"]
        for scen in scenarios.loc[scenarios["Campaign"] == name, "Scenario"].astype(str):
            files = sorted((cdir / scen / "runs").glob("r[0-9][0-9]/*_occupant_params.csv"))
            if not files:
                missing += 1
                continue
            behaviour = pd.read_csv(files[0], usecols=["behavior"], encoding="utf-8")["behavior"]
            wagon = behaviour.astype(str).str.extract(WAGON_TAG_RE, expand=False).dropna()
            for k, n in wagon.astype(int).value_counts().items():
                rows.append({"Campaign": name, "Scenario": scen, "Wagon": int(k),
                             "WagonOcc": float(n)})
    logger.info("Wagon occupancy: %d scenario x wagon rows, %d scenarios without an "
                "occupant table", len(rows), missing)
    return pd.DataFrame(rows)


def train_clear_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Scenario rows: mean over runs of the last passage through any boarding door."""
    per_run = runs.groupby(KEY + ["Run"])["ClearTime"].max().reset_index()
    return (per_run.groupby(KEY)
            .agg(TrainClearTime=("ClearTime", "mean"), TrainClearTimeStd=("ClearTime", "std"),
                 Runs=("ClearTime", "size")).reset_index())


def wagon_table(build: dict, campaigns: list[str], runs: pd.DataFrame) -> pd.DataFrame:
    """Scenario x wagon rows: mean clearance over valid runs plus wagon features."""
    # Unused doors report Last_Out 0; a wagon nobody left through has no clearance.
    runs = runs[runs["WagonUse"] > 0]
    wag = (runs.groupby(KEY + ["Wagon", "WagonKind"])
           .agg(WagonDoors=("WagonDoors", "first"), ClearTime=("ClearTime", "mean"),
                ClearTimeStd=("ClearTime", "std"), WagonUse=("WagonUse", "mean"),
                Runs=("ClearTime", "size")).reset_index())
    before = len(wag)
    occ = wagon_occupancy(build, campaigns, wag[KEY].drop_duplicates())
    wag = wag.merge(occ, on=KEY + ["Wagon"], how="inner")
    logger.info("Wagon rows with a known occupancy: %d -> %d", before, len(wag))

    geo_cols = ["Scenario", "LenTrain", "DistExitAhead", "DistExitBehind",
                "ExitAheadAvailable", "ExitBehindAvailable", "CountWagons"]
    geo = pd.concat([
        pd.read_parquet(processed_dir(build, n) / "unified_dataset.parquet", columns=geo_cols)
        .assign(Scenario=lambda d: d["Scenario"].astype(str), Campaign=n)
        .drop_duplicates("Scenario") for n in campaigns], ignore_index=True)
    wag = wag.merge(geo, on=KEY, how="left")

    n = wag["CountWagons"].to_numpy(float)
    length = wag["LenTrain"].to_numpy(float)
    x = (wag["Wagon"].to_numpy(float) - 0.5) / n * length
    d_ahead = np.where(wag["ExitAheadAvailable"].to_numpy(float) > 0,
                       np.abs(x + wag["DistExitAhead"].to_numpy(float)), np.inf)
    d_behind = np.where(wag["ExitBehindAvailable"].to_numpy(float) > 0,
                        np.abs(length + wag["DistExitBehind"].to_numpy(float) - x), np.inf)
    wag["WagonIndex"] = wag["Wagon"].astype(float)
    wag["WagonPosRel"] = (wag["Wagon"] - 0.5) / n
    wag["WagonClass"] = wag["WagonKind"].str.rsplit("_", n=1).str[1].astype(float)
    wag["WagonOccPerDoor"] = wag["WagonOcc"] / wag["WagonDoors"]
    wag["WagonDistExit"] = np.minimum(d_ahead, d_behind)
    wag["_ahead"] = d_ahead <= d_behind

    # Persons whose way to the same exit passes this wagon (upstream) and
    # those between the wagon and its exit (downstream).
    up = np.zeros(len(wag))
    down = np.zeros(len(wag))
    for _, idx in wag.groupby(KEY).indices.items():
        occ = wag["WagonOcc"].to_numpy(float)[idx]
        dist = wag["WagonDistExit"].to_numpy(float)[idx]
        ahead = wag["_ahead"].to_numpy(bool)[idx]
        same = ahead[:, None] == ahead[None, :]
        up[idx] = (same & (dist[None, :] > dist[:, None])).astype(float) @ occ
        down[idx] = (same & (dist[None, :] < dist[:, None])).astype(float) @ occ
    wag["WagonOccUpstream"] = up
    wag["WagonOccDownstream"] = down
    return wag.drop(columns=["_ahead"])


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def train_long(df: pd.DataFrame, features: list[str], target: str, cfg: dict, seed: int,
               n_seeds: int, device: str, norm: str | None, fit_on: str = "cv"
               ) -> tuple[pd.DataFrame, list, dict]:
    """Out-of-fold predictions on CV rows, final ensemble on holdout rows.

    With fit_on "all" the returned (saved) ensemble is then refitted on
    every row; `pred` keeps the honest predictions and `pred_final` holds
    those of the saved ensemble.

    `df` needs Split, Fold and Group. With `norm` the trees learn
    target / norm and the prediction is multiplied back.
    """
    df = df.copy()
    df["_y"] = df[target] / df[norm] if norm else df[target]
    scale = df[norm].to_numpy(float) if norm else np.ones(len(df))
    df["pred"] = np.nan
    cv = df["Split"] == "cv"
    iters = []
    for fold in sorted(df.loc[cv, "Fold"].unique()):
        test = cv & (df["Fold"] == fold)
        members = [train_mod.fit_xgb(df[cv & ~test], features, "_y", cfg,
                                     seed + int(fold) + train_mod.SEED_STRIDE * k, device, False)
                   for k in range(n_seeds)]
        df.loc[test, "pred"] = (train_mod.predict_mean(members, df.loc[test, features])
                                * scale[test.to_numpy()])
        iters.append([int(m.best_iteration) for m in members])
        logger.info("  fold %d: %5d rows, best iteration %s", fold, int(test.sum()),
                    ", ".join(map(str, iters[-1])))
    n_trees = int(np.median([i for f in iters for i in f])) + 1
    seeds = [seed + train_mod.SEED_STRIDE * k for k in range(n_seeds)]
    finals = [train_mod.fit_fixed(df[cv], features, "_y", cfg, n_trees, s, device, False)
              for s in seeds]
    ho = ~cv
    df.loc[ho, "pred"] = train_mod.predict_mean(finals, df.loc[ho, features]) * scale[ho.to_numpy()]
    logger.info("  final model: %d x %d trees on all %d CV rows", n_seeds, n_trees, int(cv.sum()))
    if fit_on == "all" and ho.any():
        finals = [train_mod.fit_fixed(df, features, "_y", cfg, n_trees, s, device, False)
                  for s in seeds]
        logger.info("  saved model refitted on all %d rows (CV + test)", len(df))
    df["pred_final"] = train_mod.predict_mean(finals, df[features]) * scale
    info = {"best_iterations_cv": iters, "trees_final": n_trees, "seeds_final": seeds,
            "normalize_by": norm, "final_fit_on": fit_on}
    return df.drop(columns=["_y"]), finals, info


def log_split_metrics(label: str, df: pd.DataFrame, target: str) -> dict:
    out = {}
    for split in ("cv", "holdout"):
        part = df[df["Split"] == split]
        if part.empty:
            continue
        m = train_mod.regression_metrics(part[target], part["pred"])
        out[split] = m
        logger.info("%-28s n=%5d  R2 %.4f  MAE %6.1f s  MAPE %5.2f %%  p90 %5.2f %%  bias %+6.1f s",
                    f"{label} {split}", m["n"], m["r2"], m["mae_s"], m["mape_pct"],
                    m["p90_ape_pct"], m["bias_s"])
    return out


def save_models(finals: list, model_dir: Path, name: str, features: list[str], card: dict) -> None:
    files = []
    for k, model in enumerate(finals):
        path = model_dir / f"{name}_m{k}.ubj"
        model.save_model(path)
        files.append(path)
    card = {"model": name, "files": [p.name for p in files],
            "sha256": {p.name: _sha256(p) for p in files},
            "created": datetime.now().isoformat(timespec="seconds"),
            "input": {"n_features": len(features), "features": list(features)}, **card}
    (model_dir / f"{name}.yaml").write_text(
        yaml.safe_dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    logger.info("Model %s -> %s (%d members)", name, model_dir, len(files))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    hp = _load_yaml(args.hyperparams)
    build = _load_yaml(BUILD_YAML)
    data_dir = REPO_ROOT / build["output_dir"] / args.dataset
    frame = pd.read_parquet(data_dir / "training_frame.parquet")
    frame["Scenario"] = frame["Scenario"].astype(str)
    report = _load_yaml(data_dir / "build_report.yaml")
    features, campaigns = report["features"], report["campaigns"]
    scen = scenario_inputs(frame, features)
    logger.info("Dataset %s: %d valid runs, %d scenarios, %d features, campaigns %s",
                args.dataset, len(frame), len(scen), len(features), campaigns)

    cfg = hp["models"]["xgboost"]
    device = train_mod.resolve_device(cfg.get("device", "cpu"))
    n_seeds, _ = train_mod.resolve_ensemble(args, hp)
    norm = NORMALIZER if NORMALIZER in scen.columns else None
    fit_on = train_mod.final_fit_mode(hp)
    logger.info("Saved models fitted on %s", "all rows (CV + test)" if fit_on == "all"
                else "CV rows")
    logger.info("Ensemble %d seed(s), device %s, curve normalizer %s", n_seeds, device, norm)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = paths["results"] / "train_extras" / f"{args.dataset}_{stamp}"
    model_dir = out_dir / "models"
    if not args.dry_run:
        model_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"script": SCRIPT, "seed": args.seed, "dataset": args.dataset,
                     "ensemble": n_seeds}
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    unknown = sorted(set(targets) - {"curve", "wagons", "train"})
    if unknown:
        logger.error("Unknown targets: %s", ", ".join(unknown))
        return 1
    runs = (valid_wagon_runs(build, campaigns, frame)
            if {"wagons", "train"} & set(targets) else None)

    if "curve" in targets:
        logger.info("-" * 70)
        logger.info("Evacuation curve")
        curve = load_curve_targets(build, campaigns).merge(scen, on=KEY, how="inner")
        before = len(curve)
        curve = curve[np.isfinite(curve["TimeMean"])].reset_index(drop=True)
        logger.info("Curve rows: %d -> %d finite, %d scenarios, %d fractions", before,
                    len(curve), len(curve[KEY].drop_duplicates()), curve["Fraction"].nunique())
        curve_features = features + ["Fraction"]
        curve_cfg = dict(cfg, monotone_constraints={"Fraction": 1})
        curve, finals, info = train_long(curve, curve_features, "TimeMean", curve_cfg,
                                         args.seed, n_seeds, device, norm, fit_on)
        info["all"] = log_split_metrics("curve, all fractions", curve, "TimeMean")
        fr = np.sort(curve["Fraction"].unique())
        info["by_fraction"] = {}
        for f in fr[np.linspace(0, len(fr) - 1, 6).round().astype(int)]:
            info["by_fraction"][float(f)] = log_split_metrics(
                f"curve, fraction {f:.2f}", curve[curve["Fraction"] == f], "TimeMean")
        metrics["curve"] = info
        if not args.dry_run:
            curve[KEY + ["Split", "Fold", "CountWagons", "Fraction", "TimeMean", "pred",
                         "pred_final"]] \
                .to_csv(out_dir / "curve_predictions.csv", index=False)
            save_models(finals, model_dir, "curve_xgboost", curve_features, {
                "target": {"column": "TimeMean", "unit": "s", "normalized_by": norm,
                           "meaning": "cas, do ktereho odesel podil Fraction osob; prumer "
                                      "pres platne behy scenare"},
                "prediction": {"ensemble": "predikce = PRUMER clenu",
                               "output": ("sekundy" if norm is None else
                                          f"pomer k {norm}; sekundy = prumer clenu * {norm}"),
                               "monotone": "neklesajici ve Fraction (monotone_constraints)",
                               "fractions": [float(f) for f in fr]},
                "training": {"dataset": args.dataset, "campaigns": campaigns,
                             "seeds": info["seeds_final"], "trees": info["trees_final"]},
                "metrics": info["all"]})

    if "wagons" in targets:
        logger.info("-" * 70)
        logger.info("Wagon clearance")
        wag = wagon_table(build, campaigns, runs).merge(scen, on=KEY, how="inner",
                                                         suffixes=("", "_scen"))
        logger.info("Wagon rows: %d (scenario x wagon), %d scenarios; clearance median %.0f s",
                    len(wag), len(wag[KEY].drop_duplicates()), wag["ClearTime"].median())
        wagon_features = features + WAGON_FEATURES
        wag, finals, info = train_long(wag, wagon_features, "ClearTime", cfg, args.seed,
                                       n_seeds, device, None, fit_on)
        info["all"] = log_split_metrics("wagon clearance", wag, "ClearTime")
        noise = (wag["ClearTimeStd"] / np.sqrt(wag["Runs"])).median()
        logger.info("Monte Carlo standard error of the wagon mean (median): %.1f s", noise)
        info["mc_se_median_s"] = float(noise)
        metrics["wagons"] = info
        if not args.dry_run:
            wag[KEY + ["Split", "Fold", "CountWagons", "Wagon", "WagonKind", "WagonOcc",
                       "WagonUse", "WagonDistExit", "ClearTime", "ClearTimeStd", "Runs", "pred",
                       "pred_final"]] \
                .to_csv(out_dir / "wagon_predictions.csv", index=False)
            save_models(finals, model_dir, "wagon_clear_xgboost", wagon_features, {
                "target": {"column": "ClearTime", "unit": "s", "normalized_by": None,
                           "meaning": "cas posledniho pruchodu nastupnimi dvermi vozu; "
                                      "prumer pres platne behy scenare"},
                "prediction": {"ensemble": "predikce = PRUMER clenu", "output": "sekundy",
                               "rows": "jeden radek = jeden vuz; vstupy scenare + WAGON_FEATURES"},
                "wagon_features": {
                    "WagonOcc": "evakuujici se osoby sedici ve voze (bez vozickaru); vstup",
                    "WagonDistExit": "vzdalenost stredu vozu k nejblizsimu dostupnemu exitu [m]",
                    "WagonOccUpstream": "osoby ve vozech dal od tehoz exitu",
                    "WagonOccDownstream": "osoby ve vozech bliz temuz exitu"},
                "training": {"dataset": args.dataset, "campaigns": campaigns,
                             "seeds": info["seeds_final"], "trees": info["trees_final"]},
                "metrics": info["all"]})

    if "train" in targets:
        logger.info("-" * 70)
        logger.info("Train clearance")
        trn = train_clear_table(runs).merge(scen, on=KEY, how="inner")
        logger.info("Train rows: %d scenarios; clearance median %.0f s", len(trn),
                    trn["TrainClearTime"].median())
        trn, finals, info = train_long(trn, features, "TrainClearTime", cfg, args.seed,
                                       n_seeds, device, norm, fit_on)
        info["all"] = log_split_metrics("train clearance", trn, "TrainClearTime")
        for split in ("cv", "holdout"):
            part = trn[trn["Split"] == split]
            if len(part):
                rel = part["pred"] / part["TrainClearTime"] - 1.0
                logger.info("train clearance %-8s under by more than 10 %%: %.1f %% of scenarios",
                            split, 100.0 * float((rel < -0.10).mean()))
                info["all"][split]["under10_pct"] = 100.0 * float((rel < -0.10).mean())
        metrics["train_clear"] = info
        if not args.dry_run:
            trn[KEY + ["Split", "Fold", "CountWagons", "TrainClearTime", "TrainClearTimeStd",
                       "Runs", "pred", "pred_final"]].to_csv(
                           out_dir / "train_clear_predictions.csv", index=False)
            save_models(finals, model_dir, "train_clear_xgboost", features, {
                "target": {"column": "TrainClearTime", "unit": "s", "normalized_by": norm,
                           "meaning": "cas posledniho pruchodu nastupnimi dvermi cele soupravy "
                                      "(vlak je prazdny); prumer pres platne behy scenare"},
                "prediction": {"ensemble": "predikce = PRUMER clenu",
                               "output": ("sekundy" if norm is None else
                                          f"pomer k {norm}; sekundy = prumer clenu * {norm}")},
                "training": {"dataset": args.dataset, "campaigns": campaigns,
                             "seeds": info["seeds_final"], "trees": info["trees_final"]},
                "metrics": info["all"]})

    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0
    with (out_dir / "metrics.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(metrics, fh, allow_unicode=True, sort_keys=False)
    logger.info("Wrote %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
