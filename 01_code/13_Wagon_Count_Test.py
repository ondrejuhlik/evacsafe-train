"""Stress test: predict trains of a wagon count the models have never seen.

Until 2026-11-30 the wagon counts 8 and 16 were the test set of every
model, which kept them out of the saved models as well. The test set is
now a random share of scenarios (build_training.yaml test_split) and the
saved models learn from every wagon count. This script keeps the old
question as a separate diagnostic that costs the saved models no data:

    for each wagon count in --wagons:
        fit on every scenario of the OTHER wagon counts (CV and test rows)
        predict the scenarios of that wagon count

8 wagons is interpolation; 16 wagons is the upper end of the range, so it
is extrapolation in train length and occupancy.

Models, as in 12_Train_GP.py:

    xgb      XGBoost ensemble of 04_Train_RSET.py (per run, early stopping
             on an inner group split, mean of the seeds, scenario mean)
    gp       Gaussian process on scenario rows
    xgb+gp   mean of the two in seconds

Nothing is saved as a model. Writes
04_results/wagon_count_test/<dataset>_<stamp>/ : metrics.csv, predictions.csv.

    python 01_code/13_Wagon_Count_Test.py --log-file 04_results/logs/10_wagon_count_test.log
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

from logging_setup import (
    CONFIG_DIR,
    REPO_ROOT,
    base_parser,
    log_run_header,
    resolve_paths,
    setup_logging,
)

logger = logging.getLogger(__name__)

SCRIPT = "13_Wagon_Count_Test.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"

# Module names start with a digit, so they cannot be imported with a statement.
train_mod = importlib.import_module("04_Train_RSET")
gp_mod = importlib.import_module("12_Train_GP")

KEY = gp_mod.KEY
NORMALIZER = gp_mod.NORMALIZER
TARGETS = gp_mod.FRAME_TARGETS
MODELS = ("xgb", "gp", "xgb+gp")


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--dataset", default="v7+v8_inputs_test10",
                        help="Training set tag of 03_Build_Training_Data.py (input-only set).")
    parser.add_argument("--wagons", default="8,16",
                        help="Comma-separated wagon counts to leave out, one at a time.")
    parser.add_argument("--targets", default="rset,rset_q90",
                        help="Comma-separated subset of rset, rset_q90.")
    parser.add_argument("--hyperparams", default=CONFIG_DIR / "train_rset.yaml", type=Path,
                        help="XGBoost hyperparameters and ensemble size.")
    parser.add_argument("--ensemble", type=int, default=None,
                        help="XGBoost seeds per model; default ensemble.n_seeds.")
    parser.add_argument("--restarts", type=int, default=1,
                        help="Extra random starts of the Gaussian process optimiser.")
    return parser


def _load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def xgb_scenario_pred(frame: pd.DataFrame, held: pd.Series, features: list[str], column: str,
                      cfg: dict, n_seeds: int, seed: int, device: str) -> pd.DataFrame:
    """Scenario means of the per-run XGBoost ensemble fitted without the held rows."""
    train = frame[~held].copy()
    test = frame[held].copy()
    train["_fit"] = train[column] / train[NORMALIZER]
    members = [train_mod.fit_xgb(train, features, "_fit", cfg,
                                 seed + train_mod.SEED_STRIDE * k, device, True)
               for k in range(n_seeds)]
    test["xgb"] = train_mod.predict_mean(members, test[features]) * test[NORMALIZER].to_numpy()
    return test.groupby(KEY)["xgb"].mean().reset_index()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    keys = [t.strip() for t in args.targets.split(",") if t.strip()]
    unknown = sorted(set(keys) - set(TARGETS))
    if unknown:
        logger.error("Unknown targets: %s", ", ".join(unknown))
        return 1
    wagons = [int(w) for w in args.wagons.split(",") if w.strip()]

    hp = _load_yaml(args.hyperparams)
    build = _load_yaml(BUILD_YAML)
    data_dir = REPO_ROOT / build["output_dir"] / args.dataset
    frame = pd.read_parquet(data_dir / "training_frame.parquet")
    frame["Scenario"] = frame["Scenario"].astype(str)
    features = _load_yaml(data_dir / "build_report.yaml")["features"]
    scen = gp_mod.scenario_table(frame, features)
    cfg = hp["models"]["xgboost"]
    device = train_mod.resolve_device(cfg.get("device", "cpu"))
    n_seeds, _ = train_mod.resolve_ensemble(args, hp)
    logger.info("Dataset %s: %d valid runs, %d scenarios, %d features; XGBoost %d seed(s) on %s",
                args.dataset, len(frame), len(scen), len(features), n_seeds, device)

    rows, preds = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for count in wagons:
            held_runs = frame["CountWagons"] == count
            held = (scen["CountWagons"] == count).to_numpy()
            if not held.any():
                logger.warning("No scenario with %d wagons; skipped.", count)
                continue
            logger.info("-" * 70)
            logger.info("Left out: %d wagons (%d scenarios, %d runs); fitted on %d scenarios",
                        count, int(held.sum()), int(held_runs.sum()), int((~held).sum()))
            X = scen[features].to_numpy(float)
            norm = scen[NORMALIZER].to_numpy(float)
            for key in keys:
                column = TARGETS[key]
                out = scen.loc[held, KEY + ["CountWagons", column]].rename(
                    columns={column: "actual"})
                gp = gp_mod.GaussianProcess(args.seed, args.restarts).fit(
                    X[~held], norm[~held], scen[column].to_numpy(float)[~held])
                out["gp"] = gp.predict(X[held], norm[held])
                out = out.merge(xgb_scenario_pred(frame, held_runs, features, column, cfg,
                                                  n_seeds, args.seed, device), on=KEY)
                out["xgb+gp"] = out[["xgb", "gp"]].mean(axis=1)
                for model in MODELS:
                    m = train_mod.regression_metrics(out["actual"], out[model])
                    rows.append({"Target": column, "WagonsLeftOut": count, "Model": model, **m})
                    logger.info("%-8s %2d wagons left out  %-7s n=%3d  R2 %.4f  MAE %6.1f s  "
                                "MAPE %5.2f %%  p90 %5.2f %%  bias %+6.1f s  max %6.1f s  "
                                "under10 %4.1f %%", column, count, model, m["n"], m["r2"],
                                m["mae_s"], m["mape_pct"], m["p90_ape_pct"], m["bias_s"],
                                m["max_abs_s"], m["under10_pct"])
                preds.append(out.assign(Target=column, WagonsLeftOut=count))

    if args.dry_run or not rows:
        logger.info("Dry run or nothing to write.")
        return 0
    out_dir = Path(paths["results"]) / "wagon_count_test" \
        / f"{args.dataset}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    logger.info("Wrote %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
