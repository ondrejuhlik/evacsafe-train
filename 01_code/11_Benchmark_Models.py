"""Benchmark other model families against XGBoost on the input-only scenario set.

Question: would a neural network or another smooth model beat the boosted
trees on RSET and TimeQ90? Trees are piecewise constant and cannot
extrapolate; a smooth model may do better between and beyond the sampled
scenarios, but the set is small (about 500 scenarios in cross-validation),
which is where trees are usually hard to beat.

Compared on EXACTLY the splits of 04_Train_RSET.py (folds and holdout from
the training frame: GroupKFold by consist, holdout = whole wagon counts):

    ridge   linear model, the floor every other model has to beat
    gp      Gaussian process, Matern 5/2 kernel with one length scale per
            feature; smooth, strong on a few hundred points
    mlp     small neural network (two hidden layers), mean of --mlp-seeds
            random initialisations
    xgb     the XGBoost ensemble, read from the scenario_predictions.csv of
            the latest 04_Train_RSET.py run of the dataset (not refitted)
    blends  plain means of xgb with gp and/or mlp

All fitted models learn log(target / AnalyticalRSETInput) on SCENARIO rows
(mean over the valid runs) with standardised features, and are multiplied
back to seconds: the same normalisation as train_rset.yaml, in log form so
that relative errors are symmetric. Cross-validated predictions are out of
fold; holdout predictions come from a model fitted on all CV rows.

Writes 04_results/benchmark_models/<dataset>_<stamp>/ : metrics.csv,
predictions.csv. Nothing is released; this is a comparison only.

    python 01_code/11_Benchmark_Models.py --log-file 04_results/logs/8_benchmark_models.log
"""

from __future__ import annotations

import importlib
import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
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

SCRIPT = "11_Benchmark_Models.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"

# Module names start with a digit, so they cannot be imported with a statement.
train_mod = importlib.import_module("04_Train_RSET")

KEY = ["Campaign", "Scenario"]
NORMALIZER = "AnalyticalRSETInput"
TARGETS = ["RSET", "TimeQ90"]
FITTED = ("ridge", "gp", "mlp")
BLENDS = {"xgb+gp": ("xgb", "gp"), "xgb+mlp": ("xgb", "mlp"), "xgb+gp+mlp": ("xgb", "gp", "mlp")}


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--dataset", default="v7+v8_inputs_test10",
                        help="Training set tag of 03_Build_Training_Data.py (input-only set).")
    parser.add_argument("--models", default=",".join(FITTED),
                        help="Comma-separated subset of: " + ", ".join(FITTED) + ".")
    parser.add_argument("--mlp-seeds", type=int, default=10,
                        help="Random initialisations averaged in the neural network.")
    parser.add_argument("--mlp-hidden", default="64,64",
                        help="Hidden layer sizes of the neural network.")
    parser.add_argument("--xgb-run", type=Path, default=None,
                        help="04_Train_RSET.py result folder for the xgb reference; default "
                             "the latest <dataset>_ratio_* run.")
    return parser


def _load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def scenario_table(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per scenario: inputs, mean targets over the valid runs, split."""
    g = frame.groupby(KEY)
    meta = [c for c in ("Group", "Split", "Fold", "CountWagons") if c not in features]
    scen = g[features + TARGETS].mean().join(g[meta].first()).join(g.size().rename("Runs"))
    return scen.reset_index()


def xgb_reference(run: Path, target: str) -> pd.DataFrame:
    """Scenario predictions of the XGBoost ensemble (CV out of fold, holdout final)."""
    df = pd.read_csv(run / "scenario_predictions.csv", dtype={"Scenario": str})
    return df.loc[df["Target"] == target, KEY + ["pred"]].rename(columns={"pred": "xgb"})


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


class Ridge:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ridge":
        self.model = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class GaussianProcess:
    """Matern 5/2 with a length scale per feature plus observation noise.

    The noise term matters: the target is a mean over 15 runs, so it still
    carries Monte Carlo error and an interpolating GP would fit it.
    """

    def __init__(self, seed: int):
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcess":
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=np.full(X.shape[1], 3.0), length_scale_bounds=(1e-1, 1e3),
                           nu=2.5)
                  + WhiteKernel(1e-1, (1e-5, 1e1)))
        self.model = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                              n_restarts_optimizer=1,
                                              random_state=self.seed).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class NeuralNetwork:
    """Mean of several small MLPs; L-BFGS, which suits a few hundred rows."""

    def __init__(self, seed: int, n_seeds: int, hidden: tuple[int, ...]):
        self.seeds = [seed + train_mod.SEED_STRIDE * k for k in range(n_seeds)]
        self.hidden = hidden

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NeuralNetwork":
        self.mean, self.std = float(y.mean()), float(y.std()) or 1.0
        self.members = [
            MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", solver="lbfgs",
                         alpha=1e-1, max_iter=3000, random_state=s).fit(X, (y - self.mean) / self.std)
            for s in self.seeds]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([m.predict(X) for m in self.members], axis=0) * self.std + self.mean


def make_model(name: str, args):
    if name == "ridge":
        return Ridge()
    if name == "gp":
        return GaussianProcess(args.seed)
    if name == "mlp":
        return NeuralNetwork(args.seed, args.mlp_seeds,
                             tuple(int(h) for h in args.mlp_hidden.split(",")))
    raise ValueError(f"Unknown model {name!r}")


def fit_predict(name: str, args, train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                target: str) -> np.ndarray:
    """Seconds for `test` from a model fitted on `train`."""
    scaler = StandardScaler().fit(train[features].to_numpy(float))
    y = np.log(train[target].to_numpy(float) / train[NORMALIZER].to_numpy(float))
    model = make_model(name, args).fit(scaler.transform(train[features].to_numpy(float)), y)
    pred = model.predict(scaler.transform(test[features].to_numpy(float)))
    return np.exp(pred) * test[NORMALIZER].to_numpy(float)


def benchmark_target(scen: pd.DataFrame, features: list[str], target: str, names: list[str],
                     args) -> pd.DataFrame:
    """Predictions of every fitted model: CV out of fold, holdout from all CV rows."""
    out = scen[KEY + ["Split", "Fold", "CountWagons", target]].copy()
    cv = scen["Split"] == "cv"
    for name in names:
        pred = np.full(len(scen), np.nan)
        for fold in sorted(scen.loc[cv, "Fold"].unique()):
            test = cv & (scen["Fold"] == fold)
            pred[test.to_numpy()] = fit_predict(name, args, scen[cv & ~test], scen[test],
                                                features, target)
        if (~cv).any():
            pred[(~cv).to_numpy()] = fit_predict(name, args, scen[cv], scen[~cv], features, target)
        out[name] = pred
        logger.info("  %s %s fitted", target, name)
    return out


def metric_rows(pred: pd.DataFrame, target: str, models: list[str]) -> list[dict]:
    groups = {"cv": pred["Split"] == "cv", "holdout": pred["Split"] == "holdout"}
    for n in sorted(pred.loc[pred["Split"] == "holdout", "CountWagons"].unique()):
        groups[f"holdout {int(n)} vozu"] = (pred["Split"] == "holdout") & (pred["CountWagons"] == n)
    rows = []
    for model in models:
        for label, mask in groups.items():
            part = pred[mask & pred[model].notna()]
            if part.empty:
                continue
            rows.append({"Target": target, "Model": model, "Group": label,
                         **train_mod.regression_metrics(part[target], part[model])})
    return rows


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)
    results = Path(paths["results"])

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = sorted(set(names) - set(FITTED))
    if unknown:
        logger.error("Unknown models: %s", ", ".join(unknown))
        return 1

    build = _load_yaml(BUILD_YAML)
    data_dir = REPO_ROOT / build["output_dir"] / args.dataset
    frame = pd.read_parquet(data_dir / "training_frame.parquet")
    frame["Scenario"] = frame["Scenario"].astype(str)
    features = _load_yaml(data_dir / "build_report.yaml")["features"]
    if NORMALIZER not in frame.columns:
        logger.error("Dataset %s has no %s; build it with --feature-set inputs.", args.dataset,
                     NORMALIZER)
        return 1
    scen = scenario_table(frame, features)
    logger.info("Dataset %s: %d valid runs -> %d scenarios (%d cv, %d holdout), %d features",
                args.dataset, len(frame), len(scen), int((scen["Split"] == "cv").sum()),
                int((scen["Split"] == "holdout").sum()), len(features))
    logger.info("Models %s; seed %d; neural network %s x %d seeds", names, args.seed,
                args.mlp_hidden, args.mlp_seeds)

    xgb_run = args.xgb_run
    if xgb_run is None:
        hits = sorted(p for p in (results / "train_rset").glob(f"{args.dataset}_ratio_*")
                      if (p / "scenario_predictions.csv").is_file())
        xgb_run = hits[-1] if hits else None
    if xgb_run is None:
        logger.warning("No XGBoost run found; the comparison has no xgb reference or blends.")
    else:
        logger.info("XGBoost reference: %s", xgb_run)

    all_pred, all_metrics = [], []
    # Fitting is deterministic given the seed; the GP optimiser and L-BFGS
    # stop on their iteration limits now and then, which is not an error here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for target in TARGETS:
            logger.info("-" * 70)
            logger.info("Target %s", target)
            pred = benchmark_target(scen, features, target, names, args)
            models = list(names)
            if xgb_run is not None:
                before = len(pred)
                pred = pred.merge(xgb_reference(xgb_run, target), on=KEY, how="left")
                logger.info("  xgb reference joined: %d of %d scenarios", int(pred["xgb"].notna().sum()),
                            before)
                models.insert(0, "xgb")
                for blend, parts in BLENDS.items():
                    if all(p in pred.columns for p in parts):
                        pred[blend] = pred[list(parts)].mean(axis=1, skipna=False)
                        models.append(blend)
            rows = metric_rows(pred, target, models)
            for r in rows:
                logger.info("%-8s %-11s %-16s n=%4d  R2 %.4f  MAPE %5.2f %%  p90 %5.2f %%  "
                            "bias %+6.1f s  under10 %4.1f %%", target, r["Model"], r["Group"],
                            r["n"], r["r2"], r["mape_pct"], r["p90_ape_pct"], r["bias_s"],
                            r["under10_pct"])
            all_metrics += rows
            all_pred.append(pred.rename(columns={target: "actual"}).assign(Target=target))

    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0
    out_dir = results / "benchmark_models" / f"{args.dataset}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_metrics).to_csv(out_dir / "metrics.csv", index=False)
    pd.concat(all_pred, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    logger.info("Wrote %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
