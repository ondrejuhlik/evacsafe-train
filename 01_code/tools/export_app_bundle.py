"""Export the input-only train models and their constants for the web application.

The EvacSafe application evaluates a scenario without a simulation, so it
needs, next to the model files, everything the training pipeline used to
turn a scenario into model inputs. This tool collects it into one folder:

    <out>/bundle.json        constants, module geometry, model cards, input
                             ranges, prediction intervals, reference cases
    <out>/<model>_m<k>.ubj   ensemble members (SHA-256 checked on copy)

Sources
    RSET, TimeQ90      latest 04_results/train_rset/<dataset>_ratio_* run
    curve, wagons,     latest 04_results/train_extras/<dataset>_* run that
    train clearance    carries the card of that model (they may come from
                       different runs of 10_Train_Curve_Wagons.py)
    module geometry    measured from the module files (module_geometry.py)
    constants          features_train.yaml, occupant_profiles.yaml,
                       campaign.yaml, 03_Build_Training_Data.py (GEO_GRID)
    input ranges       scenarios.csv of the campaigns in the training set
    Gaussian process   latest 04_results/train_gp/<dataset>_* run of
                       12_Train_GP.py, when there is one (--no-gp skips it):
                       its json models are added to the targets it covers,
                       the XGBoost members are taken from the runs it was
                       blended with, and its predictions (the candidate it
                       names as deployed) feed the intervals and the
                       reference cases
    intervals          run_predictions.csv: quantiles of actual run /
                       predicted scenario mean on CV rows out of fold, with
                       the coverage measured on the holdout
    reference cases    holdout scenarios with their inputs and the final
                       model's predictions, for a self-test in the application

NOT a release: 02_model/release is written only by tools/register_model.py.
The bundle records the scenario CV metrics so the application can show
whether the release gates hold.

Pure standard library plus PyYAML, so it also runs where pandas is missing.

    python 01_code/tools/export_app_bundle.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from logging_setup import (  # noqa: E402
    CONFIG_DIR,
    REPO_ROOT,
    base_parser,
    log_run_header,
    resolve_paths,
    setup_logging,
)
from module_geometry import measure_catalogue  # noqa: E402
from train_assembly import _protected_profiles, load_module  # noqa: E402

logger = logging.getLogger(__name__)

SCRIPT = "tools/export_app_bundle.py"

RSET_MODELS = {"rset": "rset_xgboost", "rset_q90": "rset_q90_xgboost"}
EXTRA_MODELS = {"curve": "curve_xgboost", "wagon_clear": "wagon_clear_xgboost",
                "train_clear": "train_clear_xgboost"}
#: Models the application cannot work without.
REQUIRED = ("rset", "rset_q90", "curve", "wagon_clear")

#: Wagon-count bins of the empirical prediction interval.
INTERVAL_BINS = [(3, 6), (7, 10), (11, 16)]
INTERVAL_QUANTILES = (0.05, 0.50, 0.95)
INTERVAL_TARGETS = {"rset": "RSET", "rset_q90": "TimeQ90"}

#: Manifest columns copied into the input ranges and the reference cases.
RANGE_COLUMNS = ["CountWagons", "WidthWalkway", "WidthStationExit", "ExitSpacing",
                 "TrainOffsetRatio", "LoadFactorRealised", "PreEvacMedian", "PreEvacSigma",
                 "ReqChildren", "ReqSeniors", "ReqAdults", "CountOcc", "DistExitAhead",
                 "DistExitBehind", "CountOccPerWagonStd"]
#: Reference cases: this many per wagon count, but about REFERENCE_TOTAL in
#: all (the application evaluates every one of them when it starts).
REFERENCE_PER_WAGON_COUNT = 4
REFERENCE_TOTAL = 12
WAGON_RE = re.compile(r"\[vuz (\d+)\]")


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--dataset", default="v7+v8_inputs_test10",
                        help="Training set tag (03_Build_Training_Data.py --feature-set inputs).")
    parser.add_argument("--rset-run", type=Path, default=None,
                        help="04_Train_RSET.py result folder; default the latest "
                             "<dataset>_ratio_* run.")
    parser.add_argument("--gp-run", type=Path, default=None,
                        help="12_Train_GP.py result folder; default the latest "
                             "04_results/train_gp/<dataset>_* run.")
    parser.add_argument("--deploy-model", default=None, choices=("xgb", "gp", "xgb+gp"),
                        help="Candidate deployed for every target of the Gaussian process run; "
                             "default the one the run deployed. --train-clear-model wins for "
                             "the train clearance.")
    parser.add_argument("--train-clear-model", default=None, choices=("xgb", "gp", "xgb+gp"),
                        help="Candidate the application reports for the train clearance "
                             "time; default the one the Gaussian process run deployed.")
    parser.add_argument("--no-gp", action="store_true",
                        help="Export the XGBoost models alone, as before 12_Train_GP.py.")
    parser.add_argument("--out", type=Path,
                        default=REPO_ROOT.parent / "Software" / "evacsafe-backend"
                        / "models_store" / "train",
                        help="Bundle folder inside the application.")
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


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _quantile(values: list[float], p: float) -> float:
    v = sorted(values)
    pos = p * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def latest_with(root: Path, pattern: str, card: str) -> Path | None:
    """Newest result folder (by name stamp) whose models/ carries the card."""
    hits = sorted(p for p in root.glob(pattern) if (p / "models" / card).is_file())
    return hits[-1] if hits else None


def collect_model(run: Path, name: str, out: Path, dry_run: bool) -> dict:
    """Copy the members of one card, checking the recorded hashes."""
    card = _load_yaml(run / "models" / f"{name}.yaml")
    for fname in card["files"]:
        src = run / "models" / fname
        digest = _sha256(src)
        if digest != card["sha256"][fname]:
            raise ValueError(f"{src}: SHA-256 differs from the card")
        if not dry_run:
            shutil.copy2(src, out / fname)
    return {"name": name, "files": list(card["files"]), "sha256": dict(card["sha256"]),
            "features": list(card["input"]["features"]),
            "normalized_by": card["target"].get("normalized_by"),
            "source_run": run.name, "card": card}


def collect_gp(gp_run: Path, key: str, info: dict, out: Path, dry_run: bool) -> dict:
    """Copy the Gaussian process of one target and describe how it is combined."""
    card = _load_yaml(gp_run / "models" / f"{key}_gp.yaml")
    fname = card["files"][0]
    src = gp_run / "models" / fname
    if _sha256(src) != card["sha256"][fname]:
        raise ValueError(f"{src}: SHA-256 differs from the card")
    if not dry_run:
        shutil.copy2(src, out / fname)
    cand = info["candidates"]
    return {
        "gp": {"file": fname, "sha256": card["sha256"][fname], "format": card["format"],
               "features": list(card["input"]["features"]),
               "normalized_by": card["target"]["normalized_by"], "source_run": gp_run.name,
               "created": str(card["created"]), "framework": card["framework"]},
        # xgb, gp or xgb+gp (mean of the two predictions in seconds).
        "deployed": info["deployed"],
        "candidates": {name: {split: m[split] for split in ("cv", "holdout") if split in m}
                       for name, m in cand.items()},
        "gates": {name: g["passed"] for name, g in (info.get("gates") or {}).items()},
    }


# --------------------------------------------------------------------------
# Constants and geometry
# --------------------------------------------------------------------------


def module_table(catalogue: dict, profiles: dict) -> dict:
    """Measured geometry per module kind plus its role in a formation."""
    out = {}
    for kind, g in measure_catalogue(catalogue).items():
        spec = catalogue["modules"][kind]
        mod = load_module(kind, spec, catalogue.get("interface_token", "PRECHOD"), 1e-2)
        protected = _protected_profiles(mod, profiles)
        out[kind] = {
            "LenWagon": g.LenWagon, "WidthAisle": g.WidthAisle, "WidthDoor": g.WidthDoor,
            "CountDoorsExterior": g.CountDoorsExterior, "CountDoorsAvail": g.CountDoorsAvail,
            "CountSeats": g.CountSeats,
            # Wheelchair users: kept whatever the load, never evacuating.
            "CountWheelchair": sum(1 for o in mod.model.occupants
                                   if o.data.get("profile") in protected),
            "Role": spec["role"], "TravelClass": int(spec.get("travel_class", 2)),
            "Note": " ".join(str(spec.get("note", "")).split()),
        }
    return out


def geo_grid() -> int:
    """GEO_GRID of 03_Build_Training_Data.py, read from the source (it needs pandas to import)."""
    text = (REPO_ROOT / "01_code" / "03_Build_Training_Data.py").read_text(encoding="utf-8")
    return int(re.search(r"(?m)^GEO_GRID\s*=\s*(\d+)", text).group(1))


def constants(features_cfg: dict, profiles: dict, campaign: dict) -> dict:
    return {
        "specific_flow": float(features_cfg["constants"]["specific_flow"]["value"]),
        "geo_grid": geo_grid(),
        "profile_mean_speed": {k: float(profiles[k]["speed"]["mean"])
                               for k in ("children", "adults", "seniors")},
        "occ_min_factor": float((campaign.get("occupancy") or {}).get("min_factor", 0.2)),
        "pre_evac_truncate_quantiles": [float(q) for q in
                                        campaign["premovement"]["truncate_quantiles"]],
        "composition": dict(campaign.get("composition") or {}),
        "population_mixes": {k: v for k, v in (campaign["population"]["mixes"]).items() if v},
        "population_share_bounds": [float(campaign["population"].get("min_share", 0.10)),
                                    float(campaign["population"].get("max_share", 0.70))],
    }


# --------------------------------------------------------------------------
# Campaign manifests
# --------------------------------------------------------------------------


def manifests(build: dict, campaigns: list[str]) -> dict[tuple[str, str], dict]:
    out = {}
    for name in campaigns:
        cdir = REPO_ROOT / build["campaigns"][name]["campaign_dir"]
        for row in _read_csv(cdir / "scenarios.csv"):
            if row.get("status") == "ok":
                row["_dir"] = cdir
                out[(name, str(row["Scenario"]).strip())] = row
    return out


def input_ranges(rows: list[dict]) -> dict:
    out = {}
    for col in RANGE_COLUMNS:
        vals = [float(r[col]) for r in rows if (r.get(col) or "").strip() != ""]
        if vals:
            out[col] = {"min": min(vals), "max": max(vals), "median": statistics.median(vals),
                        "n": len(vals)}
    return out


def realised_population(row: dict, modules: dict) -> dict:
    """Occupancy per wagon and the realised profile shares, from the first run.

    Evacuating occupants carry their wagon in the behaviour name; wheelchair
    users wait in place without a tag and are added per PRM wagon.
    """
    scen = str(row["Scenario"]).strip()
    path = row["_dir"] / scen / "runs" / "r01" / f"{scen}_r01_occupant_params.csv"
    occ = _read_csv(path)
    profiles = Counter((r.get("profile") or "").strip().removesuffix("_lavka") for r in occ)
    wagons = Counter()
    for r in occ:
        m = WAGON_RE.search(r.get("behavior") or "")
        if m:
            wagons[int(m.group(1))] += 1
    n = len(occ)
    count = int(float(row["CountWagons"]))
    kinds = row["Consist"].split("+")
    occupancy = [wagons.get(i, 0) + int(modules[kinds[i - 1]]["CountWheelchair"])
                 for i in range(1, count + 1)]
    if sum(occupancy) != n:
        raise ValueError(f"scenario {scen}: {sum(occupancy)} occupants assigned to wagons, "
                         f"the occupant table has {n}")
    return {"occupancy": occupancy,
            "ratio_children": profiles["Child"] / n, "ratio_seniors": profiles["Senior"] / n,
            "ratio_prm": (profiles["Wheelchair"] + profiles["With disabilities"]) / n,
            "count_occ": n}


# --------------------------------------------------------------------------
# Intervals and reference cases
# --------------------------------------------------------------------------


def prediction_intervals(run: Path, columns: dict[str, str] | None = None) -> dict:
    """Quantiles of actual run / predicted scenario mean, CV out of fold, per wagon bin.

    `columns` names the deployed candidate per target (csv target name ->
    column of scenario_predictions.csv) where it is not the run's own `pred`.
    """
    columns = {t: c for t, c in (columns or {}).items() if c != "pred"}
    scen_pred = {}
    if columns:
        for r in _read_csv(run / "scenario_predictions.csv"):
            if r["Target"] in columns:
                scen_pred[(r["Target"], r["Campaign"], r["Scenario"])] = float(
                    r[columns[r["Target"]]])
    by = defaultdict(list)
    for r in _read_csv(run / "run_predictions.csv"):
        pred = scen_pred.get((r["Target"], r["Campaign"], r["Scenario"]), None)
        by[(r["Target"], r["Campaign"], r["Scenario"], r["Split"],
            int(float(r["CountWagons"])))].append(
                (float(r["actual"]), float(r["pred"]) if pred is None else pred))
    out = {}
    for key, target in INTERVAL_TARGETS.items():
        bins = []
        for lo, hi in INTERVAL_BINS:
            ratios = [a / statistics.fmean(p for _, p in v)
                      for (t, _, _, split, n), v in by.items()
                      if t == target and split == "cv" and lo <= n <= hi for a, _ in v]
            bins.append({"wagons_min": lo, "wagons_max": hi, "n_runs": len(ratios),
                         **{f"q{int(q * 100):02d}": _quantile(ratios, q)
                            for q in INTERVAL_QUANTILES}})
        inside = defaultdict(list)
        for (t, _, _, split, n), v in by.items():
            if t != target or split != "holdout":
                continue
            b = next((b for b in bins if b["wagons_min"] <= n <= b["wagons_max"]), None)
            if b is None:
                continue
            mean = statistics.fmean(p for _, p in v)
            inside[n] += [b["q05"] <= a / mean <= b["q95"] for a, _ in v]
        if len(inside) > 4:
            # A random test set has every wagon count: report per bin.
            merged = {}
            for b in bins:
                hits = [x for n, v in inside.items()
                        if b["wagons_min"] <= n <= b["wagons_max"] for x in v]
                if hits:
                    merged[f"{b['wagons_min']}-{b['wagons_max']}"] = hits
            inside = merged
        coverage = {str(n): {"n_runs": len(v), "coverage": sum(v) / len(v)}
                    for n, v in sorted(inside.items(), key=lambda kv: str(kv[0]).zfill(5))}
        out[key] = {"nominal": INTERVAL_QUANTILES[-1] - INTERVAL_QUANTILES[0], "bins": bins,
                    "holdout_coverage": coverage,
                    "meaning": "podil jednotlivych behu simulace v pasmu kolem predikovaneho "
                               "prumeru scenare; kvantily z CV mimo fold, pokryti z holdoutu"}
        for b in bins:
            logger.info("interval %-8s %2d-%2d vozu: q05 %.3f  q50 %.3f  q95 %.3f  (%d behu)",
                        key, b["wagons_min"], b["wagons_max"], b["q05"], b["q50"], b["q95"],
                        b["n_runs"])
        for n, c in coverage.items():
            logger.info("interval %-8s holdout %s vozu: pokryti %.1f %% (%d behu)", key, n,
                        100 * c["coverage"], c["n_runs"])
    return out


def split_info(build: dict, dataset: str, rset_run: Path) -> dict:
    """How the test set was chosen and what the saved models were fitted on."""
    report = REPO_ROOT / build["output_dir"] / dataset / "build_report.yaml"
    test = (_load_yaml(report).get("test_split") if report.is_file() else None) \
        or {"rule": "wagon_counts"}
    meta = _load_yaml(rset_run / "metrics.yaml")
    preds = [r for r in _read_csv(rset_run / "scenario_predictions.csv")
             if r["Target"] == "RSET"]
    return {"test": test, "final_fit_on": meta.get("final_fit_on", "cv"),
            "scenarios_cv": sum(r["Split"] == "cv" for r in preds),
            "scenarios_test": sum(r["Split"] == "holdout" for r in preds),
            "test_wagon_counts": sorted({int(float(r["CountWagons"])) for r in preds
                                         if r["Split"] == "holdout"})}


def reference_cases(rset_run: Path, extras: dict[str, Path],
                    manifest: dict[tuple[str, str], dict], modules: dict,
                    clear_column: str = "pred",
                    columns: dict[str, str] | None = None) -> list[dict]:
    """Holdout scenarios with inputs and final-model predictions (application self-test).

    `rset_run` and extras["train_clear"] are the folders whose `pred` column
    is what the application has to reproduce: the 12_Train_GP.py run for the
    targets it covers.
    """
    def saved(r: dict, column: str = "pred") -> float:
        # <column>_final is what the SAVED model gives; it differs from the
        # honest prediction when the saved model was refitted on all rows.
        return float(r.get(f"{column}_final") or r[column])

    preds = defaultdict(dict)
    for r in _read_csv(rset_run / "scenario_predictions.csv"):
        if r["Split"] == "holdout":
            preds[(r["Campaign"], r["Scenario"])][r["Target"]] = saved(
                r, (columns or {}).get(r["Target"], "pred"))
            preds[(r["Campaign"], r["Scenario"])]["CountWagons"] = int(float(r["CountWagons"]))
    counts = {p["CountWagons"] for p in preds.values()}
    per_count = max(1, min(REFERENCE_PER_WAGON_COUNT, REFERENCE_TOTAL // max(len(counts), 1)))
    chosen, taken = [], Counter()
    for key in sorted(preds):
        n = preds[key]["CountWagons"]
        if key in manifest and taken[n] < per_count:
            taken[n] += 1
            chosen.append(key)
    curve, wagons, clear = defaultdict(dict), defaultdict(dict), {}
    if "curve" in extras:
        for r in _read_csv(extras["curve"] / "curve_predictions.csv"):
            k = (r["Campaign"], r["Scenario"])
            if k in chosen:
                curve[k][r["Fraction"]] = saved(r)
    if "wagon_clear" in extras:
        for r in _read_csv(extras["wagon_clear"] / "wagon_predictions.csv"):
            k = (r["Campaign"], r["Scenario"])
            if k in chosen:
                wagons[k][r["Wagon"]] = {"pred": saved(r), "occ": float(r["WagonOcc"]),
                                         "dist": float(r["WagonDistExit"])}
    if "train_clear" in extras:
        for r in _read_csv(extras["train_clear"] / "train_clear_predictions.csv"):
            k = (r["Campaign"], r["Scenario"])
            if k in chosen:
                clear[k] = saved(r, clear_column)
    cases = []
    for key in chosen:
        row = manifest[key]
        pop = realised_population(row, modules)
        cases.append({
            "campaign": key[0], "scenario": key[1],
            "inputs": {
                "consist": row["Consist"].split("+"),
                "width_walkway": float(row["WidthWalkway"]),
                "width_station_exit": float(row["WidthStationExit"]),
                "exit_spacing": float(row["ExitSpacing"]),
                "train_offset_ratio": float(row["TrainOffsetRatio"]),
                "exit_ahead_available": float(row["ExitAheadAvailable"]) > 0,
                "exit_behind_available": float(row["ExitBehindAvailable"]) > 0,
                "occupancy": pop["occupancy"],
                "pre_evac_mu": float(row["PreEvacMu"]),
                "pre_evac_sigma": float(row["PreEvacSigma"]),
                "pre_evac_min": float(row["PreEvacMin"]),
                "pre_evac_cap": float(row["PreEvacCap"]),
            },
            "realised": {k: pop[k] for k in ("ratio_children", "ratio_seniors", "ratio_prm",
                                             "count_occ")},
            "manifest": {c: float(row[c]) for c in
                         ("LenTrain", "DistExitAhead", "DistExitBehind", "DistToStation",
                          "CountExitsAlongside", "CountOcc", "CountOccPerWagonStd",
                          "CountOccPerWagonMax", "WidthAisleMean", "CountSeatsPerWagon")},
            "expected": {"rset": preds[key].get("RSET"), "rset_q90": preds[key].get("TimeQ90"),
                         "curve": curve.get(key) or None, "wagons": wagons.get(key) or None,
                         "train_clear": clear.get(key)},
        })
    return cases


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)
    results = Path(paths["results"])

    gp_run, gp_metrics = None, {}
    if not args.no_gp:
        gp_run = args.gp_run or latest_with(results / "train_gp", f"{args.dataset}_*",
                                            "rset_gp.yaml")
    if gp_run is not None:
        gp_meta = _load_yaml(gp_run / "metrics.yaml")
        gp_metrics = gp_meta["metrics"]
        if args.deploy_model:
            for key, info in gp_metrics.items():
                if args.deploy_model not in info["candidates"]:
                    logger.error("The run has no %s candidate for %s.", args.deploy_model, key)
                    return 1
                info["deployed"] = args.deploy_model
        if args.train_clear_model and "train_clear" in gp_metrics:
            if args.train_clear_model not in gp_metrics["train_clear"]["candidates"]:
                logger.error("The run has no %s candidate for train_clear.",
                             args.train_clear_model)
                return 1
            gp_metrics["train_clear"]["deployed"] = args.train_clear_model
        logger.info("Gaussian process run %s: targets %s", gp_run,
                    ", ".join(f"{k} ({v['deployed']})" for k, v in gp_metrics.items()))
    else:
        logger.info("No Gaussian process run; exporting the XGBoost models alone.")
    if ("rset" in gp_metrics) != ("rset_q90" in gp_metrics):
        # Intervals and reference cases read both targets from one folder.
        logger.error("The Gaussian process run must cover both rset and rset_q90, or neither.")
        return 1

    # A blend is only what was measured if the XGBoost members are the ones
    # the Gaussian process run was blended with.
    rset_run = args.rset_run
    if rset_run is None and gp_run is not None and gp_meta.get("xgb_run"):
        rset_run = results / "train_rset" / gp_meta["xgb_run"]
    rset_run = rset_run or latest_with(results / "train_rset", f"{args.dataset}_ratio_*",
                                       "rset_xgboost.yaml")
    if rset_run is not None and gp_run is not None and gp_meta.get("xgb_run") \
            and rset_run.name != gp_meta["xgb_run"]:
        logger.error("The Gaussian process run was blended with %s, not %s.",
                     gp_meta["xgb_run"], rset_run.name)
        return 1
    if rset_run is None or not (rset_run / "models" / "rset_xgboost.yaml").is_file():
        logger.error("No 04_Train_RSET.py run of %s with a ratio model found.", args.dataset)
        return 1
    sources = {key: rset_run for key in RSET_MODELS}
    for key, name in EXTRA_MODELS.items():
        run = latest_with(results / "train_extras", f"{args.dataset}_*", f"{name}.yaml")
        if key in gp_metrics and gp_meta.get("extras_run"):
            run = results / "train_extras" / gp_meta["extras_run"]
            if not (run / "models" / f"{name}.yaml").is_file():
                logger.error("%s of the Gaussian process run has no %s.", run, name)
                return 1
        if run is not None:
            sources[key] = run
    missing = [k for k in REQUIRED if k not in sources]
    if missing:
        logger.error("Missing models: %s", ", ".join(missing))
        return 1
    for key, run in sources.items():
        logger.info("model %-12s <- %s", key, run)
    if "train_clear" not in sources:
        logger.warning("No train clearance model yet (10_Train_Curve_Wagons.py --targets train); "
                       "the application will not show the train clearance time.")

    out = args.out
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        for old in list(out.glob("*.ubj")) + list(out.glob("*_gp.json")):
            old.unlink()
    names = {**RSET_MODELS, **EXTRA_MODELS}
    models = {key: collect_model(run, names[key], out, args.dry_run)
              for key, run in sources.items()}
    base = models["rset"]["features"]
    for key, m in models.items():
        if m["features"][:len(base)] != base:
            logger.error("Model %s was trained on other scenario features than rset.", key)
            return 1
    for key, info in gp_metrics.items():
        if key not in models:
            logger.warning("Gaussian process for %s has no XGBoost model next to it; skipped.",
                           key)
            continue
        models[key].update(collect_gp(gp_run, key, info, out, args.dry_run))
        if models[key]["gp"]["features"] != base:
            logger.error("Gaussian process %s was trained on other features than rset.", key)
            return 1
        c = models[key]["candidates"][info["deployed"]]
        logger.info("model %-12s deployed as %s: CV MAPE %.2f %%, holdout MAPE %.2f %%", key,
                    info["deployed"], c["cv"]["mape_pct"], c["holdout"]["mape_pct"])
    models["curve"]["fractions"] = [float(f) for f in
                                    models["curve"]["card"]["prediction"]["fractions"]]

    build = _load_yaml(CONFIG_DIR / "build_training.yaml")
    campaigns = list(models["rset"]["card"]["training"]["campaigns"])
    catalogue = _load_yaml(CONFIG_DIR / "train_modules.yaml")
    profiles = _load_yaml(CONFIG_DIR / "occupant_profiles.yaml")["profiles"]
    manifest = manifests(build, campaigns)
    modules = module_table(catalogue, profiles)
    logger.info("manifests: %d ok scenarios of campaigns %s", len(manifest), campaigns)

    # Folders whose predictions are the deployed model's.
    pred_run = gp_run if "rset" in gp_metrics else rset_run
    pred_extras = {k: v for k, v in sources.items() if k in EXTRA_MODELS}
    # Column of the deployed candidate per csv target name (the run's `pred`
    # is the candidate IT deployed, which --deploy-model may have overridden).
    deployed_columns = {INTERVAL_TARGETS[k]: gp_metrics[k]["deployed"]
                        for k in INTERVAL_TARGETS if k in gp_metrics}
    clear_column = "pred"
    if "train_clear" in gp_metrics and "train_clear" in models:
        pred_extras["train_clear"] = gp_run
        # The run's csv carries every candidate under its own name.
        clear_column = gp_metrics["train_clear"]["deployed"]

    bundle = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": SCRIPT,
        "dataset": args.dataset,
        "campaigns": campaigns,
        "status": "demo - neregistrovany model; release jen pres tools/register_model.py",
        "split": split_info(build, args.dataset, rset_run),
        "constants": constants(_load_yaml(CONFIG_DIR / "features_train.yaml"), profiles,
                               _load_yaml(CONFIG_DIR / "campaign.yaml")),
        "modules": modules,
        "input_ranges": input_ranges(list(manifest.values())),
        "models": models,
        "intervals": prediction_intervals(pred_run, deployed_columns),
        "reference_cases": reference_cases(pred_run, pred_extras, manifest, modules,
                                           clear_column, deployed_columns),
    }
    logger.info("reference cases: %d holdout scenarios", len(bundle["reference_cases"]))
    # Split of the evacuees between the exits: positions fitted by 14_Fit_Exit_Split.py.
    splits = sorted((results / "exit_split").glob("*/exit_split.yaml"),
                    key=lambda q: q.parent.name.rsplit("_", 2)[-2:])
    if splits:
        spec = _load_yaml(splits[-1])
        bundle["exit_split"] = {"run": splits[-1].parent.name, "campaigns": spec["campaigns"],
                                "door_positions": spec["door_positions"],
                                "metrics": spec["metrics"], "control": spec.get("control"),
                                "run_sd_persons_median": spec.get("run_sd_persons_median")}
        logger.info("exit split %s: MAE %.1f persons (%.2f points of share)", splits[-1].parent.name,
                    spec["metrics"]["mae_persons"], spec["metrics"]["mae_share_pp"])
    else:
        logger.warning("No exit split calibration (01_code/14_Fit_Exit_Split.py): the "
                       "application will split the evacuees by wagon length.")
    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0
    (out / "bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    logger.info("Wrote %s (%d model files)", out,
                len(list(out.glob("*.ubj"))) + len(list(out.glob("*_gp.json"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
