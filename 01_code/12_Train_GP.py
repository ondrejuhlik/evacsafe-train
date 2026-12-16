"""Train the Gaussian process models and their blend with XGBoost (model v2).

11_Benchmark_Models.py showed a Gaussian process beating the XGBoost
ensemble on the input-only set, and the plain mean of the two having the
smallest worst-case errors. This script turns that into models the
application can use:

    rset, rset_q90   targets of 04_Train_RSET.py (RSET, TimeQ90)
    train_clear      train clearance time of 10_Train_Curve_Wagons.py

For every target it fits a Gaussian process on SCENARIO rows (features and
target averaged over the valid runs) with the folds and the holdout of the
training frame, learns log(target / AnalyticalRSETInput) on standardised
features, and compares three candidates on the same scenarios:

    xgb      the XGBoost ensemble, read from its result folder (not refitted)
    gp       the Gaussian process
    xgb+gp   mean of the two predictions in seconds

Cross-validated predictions are out of fold; test predictions come from a
fit on all CV rows. With final_model.fit_on "all" (train_rset.yaml) the
saved process is then refitted on every scenario, test included; the
metrics stay those of the models that never saw the test set, and the
saved model's own predictions go to the <candidate>_final columns (the
application's self-test compares against them). The candidate named by --deploy
is the model of this run: its predictions are the `pred` column of the
outputs and the release gates are logged for it (and for the other two).

Writes 04_results/train_gp/<dataset>_<stamp>/ :

    metrics.yaml               every candidate x split, gates, kernel
    scenario_predictions.csv   RSET and TimeQ90 in the layout of
                               04_Train_RSET.py, so 08_Diagnostics.py --run
                               <folder> works; extra columns xgb, gp
    run_predictions.csv        runs against the scenario prediction (the
                               application's prediction interval)
    train_clear_predictions.csv
    models/<target>_gp.json    the fitted process as plain numbers
    models/<target>_gp.yaml    model card with the SHA-256 of the json

The json is self-contained (scaler, training points, weights, kernel), so
the application evaluates it without scikit-learn; the script re-evaluates
every saved model from the file and fails if it does not reproduce
scikit-learn.

NOT a release: 02_model/release is written only by tools/register_model.py.

    python 01_code/12_Train_GP.py --log-file 04_results/logs/9_train_gp.log
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from logging_setup import (
    CONFIG_DIR,
    REPO_ROOT,
    base_parser,
    log_run_header,
    resolve_paths,
    setup_logging,
)

logger = logging.getLogger(__name__)

SCRIPT = "12_Train_GP.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"

# Module names start with a digit, so they cannot be imported with a statement.
train_mod = importlib.import_module("04_Train_RSET")

KEY = ["Campaign", "Scenario"]
NORMALIZER = "AnalyticalRSETInput"
#: target key -> column; the first two live in the training frame.
FRAME_TARGETS = {"rset": "RSET", "rset_q90": "TimeQ90"}
TRAIN_CLEAR = ("train_clear", "TrainClearTime")
CANDIDATES = ("xgb", "gp", "xgb+gp")
GP_FORMAT = "evacsafe-gp-1"
#: Largest relative difference tolerated between scikit-learn and the saved file.
EXPORT_TOL = 1e-8
#: Wagon-count bins of the test metrics (same as the application's intervals).
WAGON_BINS = [(3, 6), (7, 10), (11, 16)]


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--dataset", default="v7+v8_inputs_test10",
                        help="Training set tag of 03_Build_Training_Data.py (input-only set).")
    parser.add_argument("--targets", default="rset,rset_q90,train_clear",
                        help="Comma-separated subset of rset, rset_q90, train_clear.")
    parser.add_argument("--deploy", default="xgb+gp", choices=CANDIDATES,
                        help="Candidate that becomes the model of this run.")
    parser.add_argument("--restarts", type=int, default=1,
                        help="Extra random starts of the kernel optimiser.")
    parser.add_argument("--xgb-run", type=Path, default=None,
                        help="04_Train_RSET.py result folder; default the latest "
                             "<dataset>_ratio_* run.")
    parser.add_argument("--extras-run", type=Path, default=None,
                        help="10_Train_Curve_Wagons.py result folder with "
                             "train_clear_predictions.csv; default the latest one.")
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


def scenario_table(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per scenario: inputs and targets as means over the valid runs."""
    g = frame.groupby(KEY)
    num = list(dict.fromkeys(features + list(FRAME_TARGETS.values()) + ["AnalyticalRSET"]))
    meta = [c for c in ("Group", "Split", "Fold", "CountWagons", "PreEvacVariant")
            if c not in num]
    scen = g[num].mean().join(g[meta].first()).join(g.size().rename("runs"))
    return scen.reset_index()


def latest_run(root: Path, pattern: str, needs: str) -> Path | None:
    hits = sorted(p for p in root.glob(pattern) if (p / needs).is_file())
    return hits[-1] if hits else None


def _xgb_columns(df: pd.DataFrame) -> pd.DataFrame:
    """pred -> xgb, and the saved ensemble's prediction -> xgb_final."""
    if "pred_final" not in df.columns:
        # Runs older than final_model.fit_on: the saved model is the CV-row model.
        df = df.assign(pred_final=df["pred"])
    return df.rename(columns={"pred": "xgb", "pred_final": "xgb_final"})


def xgb_scenarios(run: Path, target: str) -> pd.DataFrame:
    df = _xgb_columns(pd.read_csv(run / "scenario_predictions.csv", dtype={"Scenario": str}))
    return df.loc[df["Target"] == target, KEY + ["xgb", "xgb_final"]]


def train_clear_scenarios(run: Path) -> pd.DataFrame:
    """Target and XGBoost prediction of the train clearance time, per scenario."""
    df = _xgb_columns(pd.read_csv(run / "train_clear_predictions.csv", dtype={"Scenario": str}))
    return df[KEY + ["TrainClearTime", "Runs", "xgb", "xgb_final"]].rename(
        columns={"Runs": "runs_clear"})


# --------------------------------------------------------------------------
# Gaussian process
# --------------------------------------------------------------------------


class GaussianProcess:
    """Matern 5/2 with a length scale per feature plus observation noise.

    Learns log(target / normalizer) on standardised features. The target is
    standardised here, not by scikit-learn, so everything a prediction needs
    is a public attribute and can be written to a file. The noise term
    matters: the target is a mean over 15 runs and still carries Monte Carlo
    error, which an interpolating process would fit.
    """

    def __init__(self, seed: int, restarts: int):
        self.seed, self.restarts = seed, restarts

    def fit(self, X: np.ndarray, norm: np.ndarray, y_seconds: np.ndarray) -> "GaussianProcess":
        self.scaler = StandardScaler().fit(X)
        y = np.log(y_seconds / norm)
        self.y_mean, self.y_std = float(y.mean()), float(y.std()) or 1.0
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=np.full(X.shape[1], 3.0), length_scale_bounds=(1e-1, 1e3),
                           nu=2.5)
                  + WhiteKernel(1e-1, (1e-5, 1e1)))
        self.model = GaussianProcessRegressor(
            kernel=kernel, normalize_y=False, n_restarts_optimizer=self.restarts,
            random_state=self.seed).fit(self.scaler.transform(X), (y - self.y_mean) / self.y_std)
        return self

    def predict(self, X: np.ndarray, norm: np.ndarray) -> np.ndarray:
        """Seconds."""
        raw = self.model.predict(self.scaler.transform(X))
        return np.exp(raw * self.y_std + self.y_mean) * norm

    def export(self, features: list[str]) -> dict:
        """Plain numbers that reproduce predict(); see evaluate_export."""
        k = self.model.kernel_
        length = np.asarray(k.k1.k2.length_scale, dtype=float)
        return {
            "format": GP_FORMAT,
            "kernel": "constant * matern52(ard) + white",
            "features": list(features),
            "normalized_by": NORMALIZER,
            "output": "log(target / normalized_by), standardised",
            "x_mean": self.scaler.mean_.tolist(),
            "x_scale": self.scaler.scale_.tolist(),
            "length_scale": length.tolist(),
            "constant": float(k.k1.k1.constant_value),
            "noise": float(k.k2.noise_level),
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            # Training points already divided by the length scales.
            "u_train": (np.asarray(self.model.X_train_, dtype=float) / length).tolist(),
            "alpha": np.asarray(self.model.alpha_, dtype=float).ravel().tolist(),
        }


def evaluate_export(spec: dict, X: np.ndarray, norm: np.ndarray) -> np.ndarray:
    """Seconds from the exported numbers alone; the formula the application uses."""
    u = ((X - np.asarray(spec["x_mean"])) / np.asarray(spec["x_scale"])
         / np.asarray(spec["length_scale"]))
    ut = np.asarray(spec["u_train"])
    d = np.sqrt(np.maximum(((u[:, None, :] - ut[None, :, :]) ** 2).sum(axis=2), 0.0))
    s = np.sqrt(5.0) * d
    k = spec["constant"] * (1.0 + s + s * s / 3.0) * np.exp(-s)
    raw = k @ np.asarray(spec["alpha"])
    return np.exp(raw * spec["y_std"] + spec["y_mean"]) * norm


def fit_target(scen: pd.DataFrame, features: list[str], column: str, args, fit_on: str
               ) -> tuple[np.ndarray, np.ndarray, GaussianProcess]:
    """GP predictions in seconds and the model to save.

    Returns the honest predictions (CV out of fold, test from the fit on
    all CV scenarios), the predictions of the saved model on every
    scenario, and the saved model.
    """
    cv = (scen["Split"] == "cv").to_numpy()
    X = scen[features].to_numpy(float)
    norm = scen[NORMALIZER].to_numpy(float)
    y = scen[column].to_numpy(float)
    pred = np.full(len(scen), np.nan)
    for fold in sorted(scen.loc[cv, "Fold"].unique()):
        test = cv & (scen["Fold"] == fold).to_numpy()
        train = cv & ~test
        t0 = time.perf_counter()
        gp = GaussianProcess(args.seed, args.restarts).fit(X[train], norm[train], y[train])
        pred[test] = gp.predict(X[test], norm[test])
        logger.info("  fold %d: %3d train, %3d test scenarios, %.0f s", int(fold),
                    int(train.sum()), int(test.sum()), time.perf_counter() - t0)
    t0 = time.perf_counter()
    final = GaussianProcess(args.seed, args.restarts).fit(X[cv], norm[cv], y[cv])
    if (~cv).any():
        pred[~cv] = final.predict(X[~cv], norm[~cv])
    k = final.model.kernel_
    logger.info("  final model on %d CV scenarios, %.0f s; constant %.3g, noise %.3g",
                int(cv.sum()), time.perf_counter() - t0, k.k1.k1.constant_value,
                k.k2.noise_level)
    if fit_on == "all" and (~cv).any():
        t0 = time.perf_counter()
        final = GaussianProcess(args.seed, args.restarts).fit(X, norm, y)
        k = final.model.kernel_
        logger.info("  saved model refitted on all %d scenarios (CV + test), %.0f s; "
                    "constant %.3g, noise %.3g", len(scen), time.perf_counter() - t0,
                    k.k1.k1.constant_value, k.k2.noise_level)
    return pred, final.predict(X, norm), final


def save_gp(final: GaussianProcess, scen: pd.DataFrame, features: list[str], key: str,
            column: str, model_dir: Path, info: dict, args, report: dict) -> dict:
    """Write the json and its card; check that the file reproduces scikit-learn."""
    spec = final.export(features)
    path = model_dir / f"{key}_gp.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    X, norm = scen[features].to_numpy(float), scen[NORMALIZER].to_numpy(float)
    diff = float(np.max(np.abs(evaluate_export(loaded, X, norm) / final.predict(X, norm) - 1.0)))
    logger.info("  %s: file reproduces scikit-learn to %.1e (relative, %d scenarios)",
                path.name, diff, len(scen))
    if not diff <= EXPORT_TOL:
        raise RuntimeError(f"{path.name} does not reproduce the fitted model (diff {diff:.2e})")
    length = pd.Series(spec["length_scale"], index=features).sort_values()
    logger.info("  shortest length scales (most influential inputs): %s",
                ", ".join(f"{n} {v:.2f}" for n, v in length.head(6).items()))
    card = {
        "model": f"{key}_gp",
        "files": [path.name],
        "sha256": {path.name: _sha256(path)},
        "created": datetime.now().isoformat(timespec="seconds"),
        "framework": f"scikit-learn {sklearn.__version__} GaussianProcessRegressor",
        "format": GP_FORMAT,
        "target": {"key": key, "column": column, "unit": "s", "normalized_by": NORMALIZER},
        "input": {"level": "scenario", "n_features": len(features), "features": list(features),
                  "note": "jeden radek = jeden scenar; vstupy jsou prumer pres platne behy"},
        "prediction": {
            "output": f"sekundy = exp(gp * y_std + y_mean) * {NORMALIZER}",
            "kernel": spec["kernel"],
            "constant": spec["constant"], "noise": spec["noise"],
            "length_scale": {n: float(v) for n, v in length.items()},
            "export_max_rel_diff": diff,
        },
        "training": {"dataset": args.dataset, "campaigns": report.get("campaigns"),
                     "build_seed": report.get("seed"), "train_seed": args.seed,
                     "restarts": args.restarts, "final_fit_on": info["final_fit_on"],
                     "scenarios_fitted": len(spec["alpha"]),
                     "test_split": report.get("test_split")},
        "metrics": {"gp": {s: train_mod._headline(info["candidates"]["gp"][s])
                           for s in ("cv", "holdout") if s in info["candidates"]["gp"]},
                    "note": ("ulozeny model se ucil na VSECH scenarich vcetne testovacich; "
                             "cv je odhad z foldu, holdout z modelu na CV scenarich - "
                             "cisla patri postupu, ne presne tomuto modelu"
                             if info["final_fit_on"] == "all" else
                             "ulozeny model je finalni (vsechny CV scenare); cv je odhad "
                             "z foldu, holdout z testovacich scenaru")},
    }
    card_path = model_dir / f"{key}_gp.yaml"
    card_path.write_text(yaml.safe_dump(card, allow_unicode=True, sort_keys=False),
                         encoding="utf-8")
    return card


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def candidate_metrics(pred: pd.DataFrame, column: str) -> dict:
    """Every candidate on CV, holdout and holdout per wagon count."""
    out = {}
    holdout = pred["Split"] == "holdout"
    groups = {"cv": pred["Split"] == "cv", "holdout": holdout}
    counts = sorted(pred.loc[holdout, "CountWagons"].unique())
    if len(counts) <= 4:
        for n in counts:
            groups[f"holdout_{int(n)}"] = holdout & (pred["CountWagons"] == n)
    else:
        # A random test set has every wagon count; a handful of scenarios
        # per count says nothing, so they are reported in bins.
        for lo, hi in WAGON_BINS:
            groups[f"holdout_{lo}-{hi}"] = holdout & pred["CountWagons"].between(lo, hi)
    for name in CANDIDATES:
        if name not in pred.columns:
            continue
        out[name] = {}
        for label, mask in groups.items():
            part = pred[mask & pred[name].notna()]
            if len(part) > 1:
                out[name][label] = train_mod.regression_metrics(part[column], part[name])
    return out


def log_candidates(key: str, cand: dict) -> None:
    for name, groups in cand.items():
        for label, m in groups.items():
            logger.info("%-11s %-7s %-11s n=%4d  R2 %.4f  MAE %6.1f s  MAPE %5.2f %%  p90 %5.2f %%  "
                        "bias %+6.1f s  max %6.1f s  under10 %4.1f %%", key, name, label, m["n"],
                        m["r2"], m["mae_s"], m["mape_pct"], m["p90_ape_pct"], m["bias_s"],
                        m["max_abs_s"], m["under10_pct"])


def run_target(scen: pd.DataFrame, features: list[str], key: str, column: str, args,
               gates: dict, fit_on: str) -> tuple[pd.DataFrame, GaussianProcess, dict]:
    logger.info("-" * 70)
    logger.info("Target %s (%s): %d scenarios (%d cv, %d holdout)", key, column, len(scen),
                int((scen["Split"] == "cv").sum()), int((scen["Split"] == "holdout").sum()))
    pred = scen.copy()
    pred["gp"], pred["gp_final"], final = fit_target(scen, features, column, args, fit_on)
    if "xgb" in pred.columns:
        pred["xgb+gp"] = pred[["xgb", "gp"]].mean(axis=1, skipna=False)
        pred["xgb+gp_final"] = pred[["xgb_final", "gp_final"]].mean(axis=1, skipna=False)
    deployed = args.deploy if args.deploy in pred.columns else "gp"
    if deployed != args.deploy:
        logger.warning("  no XGBoost predictions for %s; the model of this run is gp", key)
    pred["pred"] = pred[deployed]
    # What the saved models give; on the test rows independent only if
    # final_model.fit_on is "cv".
    pred["pred_final"] = pred[f"{deployed}_final"]
    cand = candidate_metrics(pred, column)
    log_candidates(key, cand)
    info = {"target": column, "normalize_by": NORMALIZER, "deployed": deployed,
            "final_fit_on": fit_on, "candidates": cand, "gates": {}}
    for name, groups in cand.items():
        checks = train_mod.evaluate_gates(groups.get("cv", {}), gates)
        info["gates"][name] = {"passed": bool(checks) and all(c["passed"] for c in checks),
                               "checks": checks}
        logger.info("%-11s %-7s release gates on scenario CV: %s  (%s)", key, name,
                    "PASS" if info["gates"][name]["passed"] else "FAIL",
                    ", ".join(f"{c['metric']} {c['value']:.3f} {c['op']} {c['threshold']:g} "
                              f"{'ok' if c['passed'] else 'FAIL'}" for c in checks))
    return pred, final, info


def scenario_rows(pred: pd.DataFrame, column: str) -> pd.DataFrame:
    """Layout of 04_Train_RSET.py scenario_predictions.csv, plus the candidates."""
    out = pred[KEY + ["Group", "Split", "CountWagons", "PreEvacVariant"]].copy()
    out["actual"] = pred[column]
    out["pred"] = pred["pred"]
    out["anchor"] = pred["AnalyticalRSET"]
    out["runs"] = pred["runs"]
    out["err"] = out["pred"] - out["actual"]
    out["ape_pct"] = 100.0 * out["err"].abs() / out["actual"]
    out["pred_final"] = pred["pred_final"]
    for name in CANDIDATES:
        if name in pred.columns:
            out[name] = pred[name]
            out[f"{name}_final"] = pred[f"{name}_final"]
    out.insert(0, "Target", column)
    return out


def run_rows(frame: pd.DataFrame, pred: pd.DataFrame, column: str) -> pd.DataFrame:
    """Every valid run against the prediction of its scenario."""
    cols = KEY + ["Run", "Group", "Split", "Fold", "CountWagons", column, "AnalyticalRSET"]
    runs = frame[cols].merge(pred[KEY + ["pred"]], on=KEY, how="inner")
    runs = runs.rename(columns={column: "actual", "AnalyticalRSET": "anchor"})
    runs.insert(0, "Target", column)
    return runs


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)
    results = Path(paths["results"])

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    unknown = sorted(set(targets) - set(FRAME_TARGETS) - {TRAIN_CLEAR[0]})
    if unknown:
        logger.error("Unknown targets: %s", ", ".join(unknown))
        return 1

    hp = _load_yaml(CONFIG_DIR / "train_rset.yaml")
    build = _load_yaml(BUILD_YAML)
    data_dir = REPO_ROOT / build["output_dir"] / args.dataset
    frame = pd.read_parquet(data_dir / "training_frame.parquet")
    frame["Scenario"] = frame["Scenario"].astype(str)
    report = _load_yaml(data_dir / "build_report.yaml")
    features = report["features"]
    if NORMALIZER not in frame.columns:
        logger.error("Dataset %s has no %s; build it with --feature-set inputs.", args.dataset,
                     NORMALIZER)
        return 1
    scen = scenario_table(frame, features)
    logger.info("Dataset %s: %d valid runs -> %d scenarios (%d cv, %d holdout), %d features",
                args.dataset, len(frame), len(scen), int((scen["Split"] == "cv").sum()),
                int((scen["Split"] == "holdout").sum()), len(features))
    fit_on = train_mod.final_fit_mode(hp)
    logger.info("scikit-learn %s; seed %d; optimiser restarts %d; model of the run: %s; "
                "saved model fitted on %s", sklearn.__version__, args.seed, args.restarts,
                args.deploy, "all scenarios (CV + test)" if fit_on == "all" else "CV scenarios")
    logger.info("Test split of the dataset: %s", report.get("test_split"))

    xgb_run = args.xgb_run or latest_run(results / "train_rset", f"{args.dataset}_ratio_*",
                                         "scenario_predictions.csv")
    extras_run = args.extras_run or latest_run(results / "train_extras", f"{args.dataset}_*",
                                               "train_clear_predictions.csv")
    logger.info("XGBoost RSET run: %s", xgb_run)
    logger.info("XGBoost train clearance run: %s", extras_run)
    if TRAIN_CLEAR[0] in targets and extras_run is None:
        logger.warning("No train_clear_predictions.csv found; train_clear is skipped "
                       "(run 10_Train_Curve_Wagons.py --targets train first).")
        targets.remove(TRAIN_CLEAR[0])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = results / "train_gp" / f"{args.dataset}_{stamp}"
    model_dir = out_dir / "models"
    if not args.dry_run:
        model_dir.mkdir(parents=True, exist_ok=True)

    all_metrics, scen_out, runs_out = {}, [], []
    # The kernel optimiser stops on its iteration limit now and then; the
    # fit is still usable and the cross-validation measures what it is worth.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for key in targets:
            if key in FRAME_TARGETS:
                column, table = FRAME_TARGETS[key], scen
                if xgb_run is not None:
                    table = table.merge(xgb_scenarios(xgb_run, column), on=KEY, how="left")
            else:
                column = TRAIN_CLEAR[1]
                before = len(scen)
                table = scen.merge(train_clear_scenarios(extras_run), on=KEY, how="inner")
                logger.info("train clearance: %d of %d scenarios have a target", len(table),
                            before)
            pred, final, info = run_target(table, features, key, column, args,
                                           hp["release_gates"], fit_on)
            all_metrics[key] = info
            if key in FRAME_TARGETS:
                # Same breakdown as 04_Train_RSET.py, for the model of the run.
                rows = scenario_rows(pred, column)
                for split in ("cv", "holdout"):
                    info[f"scenario_{split}"] = train_mod.grouped_metrics(
                        rows[rows["Split"] == split])
                scen_out.append(rows)
                runs_out.append(run_rows(frame, pred, column))
            if args.dry_run:
                continue
            save_gp(final, table, features, key, column, model_dir, info, args, report)
            if key == TRAIN_CLEAR[0]:
                cols = KEY + ["Split", "Fold", "CountWagons", column, "pred", "pred_final"] \
                    + [c for name in CANDIDATES if name in pred.columns
                       for c in (name, f"{name}_final")]
                pred[cols].to_csv(out_dir / "train_clear_predictions.csv", index=False)

    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0
    if scen_out:
        pd.concat(scen_out, ignore_index=True).to_csv(out_dir / "scenario_predictions.csv",
                                                      index=False)
        pd.concat(runs_out, ignore_index=True).to_csv(out_dir / "run_predictions.csv",
                                                      index=False)
    with (out_dir / "metrics.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump({"script": SCRIPT, "seed": args.seed, "dataset": args.dataset,
                        "normalize_by": NORMALIZER, "deploy": args.deploy,
                        "final_fit_on": fit_on, "test_split": report.get("test_split"),
                        "features": features, "sklearn": sklearn.__version__,
                        "xgb_run": xgb_run.name if xgb_run else None,
                        "extras_run": extras_run.name if extras_run else None,
                        "metrics": all_metrics}, fh, allow_unicode=True, sort_keys=False)
    logger.info("Wrote %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
