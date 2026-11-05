"""Train the scalar RSET model (PyTorch MLP and GBM).

Both frameworks are first-class here. In the tunnel project
gradient boosting beat the MLP on scalar targets measurably, so
XGBoost/LightGBM are not a baseline to be discarded -- whichever
wins is promoted, and both formats are versioned
(.pth, .ubj, .txt) under 02_model/release.

Prediction is per-run with aggregation to scenario (Approach B),
which beat direct per-scenario prediction.

Promotion to release/ happens only if release_gates in
train_rset.yaml are met, and only via tools/register_model.py so
the .pth never lands in git without its manifest.

Status: XGBoost implemented; MLP and LightGBM are not yet. Promotion
(--autocommit) is not implemented either, so nothing reaches release/.

Evaluation, as the target is defined in features_train.yaml:
  * The error that matters is on the SCENARIO MEAN over its runs, compared
    against mc_floor_pct -- the Monte Carlo standard error of that mean.
  * Early stopping uses an inner group split of the training part only, so
    the test fold never selects the number of trees.
  * Metrics are also reported per pre-movement variant: in the slow
    variants RSET is mostly the last reaction (eda_v2.md, point 1), so a
    pooled number would hide how well the model learns congestion.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit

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

SCRIPT = "04_Train_RSET.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"

#: Lovreglio variants by whether queueing still shapes RSET (eda_v2.md, point 1).
#: v1_module_calibration is neither and is reported only under by_variant.
FAST_VARIANTS = ("pa_prompt", "pa_standard")
SLOW_VARIANTS = ("tunnel_alarm", "ship_alarm", "late_announcement")

#: Share of training scenarios held aside for early stopping.
EARLY_STOP_FRACTION = 0.15


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--hyperparams",
        default=CONFIG_DIR / "train_rset.yaml",
        type=Path,
        help="Hyperparameter configuration.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Training set tag written by 03_Build_Training_Data.py ('v3+v4', "
             "'v2'). Default: default_campaigns from build_training.yaml.",
    )
    parser.add_argument(
        "--targets",
        default="rset,rset_q90",
        help="Comma-separated targets from features_train.yaml.",
    )
    parser.add_argument(
        "--models",
        default="xgboost",
        help="Comma-separated subset of models to train (only xgboost is implemented).",
    )
    parser.add_argument(
        "--no-weights",
        action="store_true",
        help="Ignore SampleWeight (oversampling of congested strata).",
    )
    parser.add_argument(
        "--autocommit",
        action="store_true",
        help="On passing release_gates, promote to release/, write the "
             "manifest and git-commit. Off by default.",
    )
    return parser


def _load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def regression_metrics(actual: pd.Series, pred: pd.Series) -> dict:
    """R2, MAE, MAPE, bias and worst case; percentages relative to actual."""
    err = pred - actual
    pct = 100.0 * err.abs() / actual
    return {
        "n": int(len(actual)),
        "r2": float(r2_score(actual, pred)) if len(actual) > 1 else float("nan"),
        "mae_s": float(err.abs().mean()),
        "mape_pct": float(pct.mean()),
        "p90_ape_pct": float(pct.quantile(0.9)),
        "bias_s": float(err.mean()),
        "max_abs_s": float(err.abs().max()),
    }


def scenario_table(rows: pd.DataFrame, target: str) -> pd.DataFrame:
    """Aggregate per-run predictions to the scenario mean (Approach B).

    A scenario is (Campaign, Scenario): in v1+v2 the same id is the same
    train under two different reaction regimes, two distinct targets.
    """
    agg = rows.groupby(["Campaign", "Scenario"]).agg(
        Group=("Group", "first"),
        Split=("Split", "first"),
        CountWagons=("CountWagons", "first"),
        PreEvacVariant=("PreEvacVariant", "first"),
        actual=(target, "mean"),
        pred=("pred", "mean"),
        anchor=("AnalyticalRSET", "mean"),
        runs=(target, "size"),
    )
    agg["err"] = agg["pred"] - agg["actual"]
    agg["ape_pct"] = 100.0 * agg["err"].abs() / agg["actual"]
    return agg.reset_index()


def grouped_metrics(scen: pd.DataFrame) -> dict:
    """Pooled metrics plus the breakdowns the report needs."""
    out = {"all": regression_metrics(scen["actual"], scen["pred"])}
    fast = scen["PreEvacVariant"].isin(FAST_VARIANTS)
    slow = scen["PreEvacVariant"].isin(SLOW_VARIANTS)
    for name, mask in (("fast_variants", fast), ("slow_variants", slow)):
        if mask.sum() > 1:
            out[name] = regression_metrics(scen.loc[mask, "actual"], scen.loc[mask, "pred"])
    out["by_variant"] = {
        v: regression_metrics(g["actual"], g["pred"])
        for v, g in scen.groupby("PreEvacVariant") if len(g) > 1
    }
    return out


def log_metrics(label: str, m: dict, floor: float) -> None:
    logger.info("%-26s n=%3d  R2 %.4f  MAE %7.1f s  MAPE %5.2f %%  p90 %5.2f %%  bias %+7.1f s  max %6.1f s",
                label, m["n"], m["r2"], m["mae_s"], m["mape_pct"], m["p90_ape_pct"],
                m["bias_s"], m["max_abs_s"])
    if label.endswith("all"):
        logger.info("%-26s MAPE / MC floor (%.1f %%) = %.2f", "", floor, m["mape_pct"] / floor)


# --------------------------------------------------------------------------
# XGBoost
# --------------------------------------------------------------------------


def resolve_device(requested: str) -> str:
    if requested == "cuda" and not xgb.build_info().get("USE_CUDA", False):
        logger.warning("XGBoost built without CUDA; falling back to cpu.")
        return "cpu"
    return requested


def make_xgb(cfg: dict, seed: int, device: str) -> xgb.XGBRegressor:
    params = {k: v for k, v in cfg.items() if k not in ("enabled", "device")}
    return xgb.XGBRegressor(**params, device=device, random_state=seed)


def fit_xgb(train: pd.DataFrame, features: list[str], target: str, cfg: dict,
            seed: int, device: str, use_weights: bool) -> xgb.XGBRegressor:
    """Fit with early stopping on an inner group split of `train`."""
    gss = GroupShuffleSplit(n_splits=1, test_size=EARLY_STOP_FRACTION, random_state=seed)
    fit_idx, es_idx = next(gss.split(train, groups=train["Group"]))
    fit, es = train.iloc[fit_idx], train.iloc[es_idx]
    w = fit["SampleWeight"] if use_weights else None
    w_es = [es["SampleWeight"]] if use_weights else None

    model = make_xgb(cfg, seed, device)
    model.fit(fit[features], fit[target], sample_weight=w,
              eval_set=[(es[features], es[target])], sample_weight_eval_set=w_es,
              verbose=False)
    return model


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def train_target(frame: pd.DataFrame, features: list[str], target_key: str, cfg: dict,
                 args, device: str) -> tuple[dict, pd.DataFrame, xgb.XGBRegressor]:
    target = dv.FEATURE_SPEC["targets"][target_key]["column"]
    floor = float(dv.FEATURE_SPEC["targets"]["rset"]["mc_floor_pct"])
    use_weights = not args.no_weights
    logger.info("-" * 70)
    logger.info("Target %s (%s), weights %s", target_key, target, "on" if use_weights else "off")

    cv = frame[frame["Split"] == "cv"].copy()
    holdout = frame[frame["Split"] == "holdout"].copy()
    cv["pred"] = np.nan

    best_iters = []
    for fold in sorted(cv["Fold"].unique()):
        test_mask = cv["Fold"] == fold
        model = fit_xgb(cv[~test_mask], features, target, cfg, args.seed + int(fold),
                        device, use_weights)
        cv.loc[test_mask, "pred"] = model.predict(cv.loc[test_mask, features])
        best_iters.append(int(model.best_iteration))
        logger.info("  fold %d: %4d rows, best iteration %d", fold, int(test_mask.sum()),
                    model.best_iteration)

    final = fit_xgb(cv, features, target, cfg, args.seed, device, use_weights)
    holdout["pred"] = final.predict(holdout[features])
    logger.info("  final model on all CV rows: best iteration %d", final.best_iteration)

    scen_cv = scenario_table(cv, target)
    scen_ho = scenario_table(holdout, target)

    metrics = {
        "target": target,
        "weights": use_weights,
        "best_iterations_cv": best_iters,
        "best_iteration_final": int(final.best_iteration),
        "per_run_cv": regression_metrics(cv[target], cv["pred"]),
        "scenario_cv": grouped_metrics(scen_cv),
        "scenario_holdout": grouped_metrics(scen_ho),
        "holdout_by_wagons": {
            int(w): regression_metrics(g["actual"], g["pred"])
            for w, g in scen_ho.groupby("CountWagons")
        },
    }
    if target == "RSET":
        # What the physical anchor alone achieves -- the model must beat it.
        metrics["anchor_scenario_cv"] = regression_metrics(scen_cv["actual"], scen_cv["anchor"])

    log_metrics("per-run CV all", metrics["per_run_cv"], floor)
    for part, key in (("scenario CV", "scenario_cv"), ("scenario holdout", "scenario_holdout")):
        for sub in ("all", "fast_variants", "slow_variants"):
            if sub in metrics[key]:
                log_metrics(f"{part} {sub}", metrics[key][sub], floor)
        if "v1_module_calibration" in metrics[key]["by_variant"]:
            log_metrics(f"{part} v1", metrics[key]["by_variant"]["v1_module_calibration"], floor)
    for w, m in metrics["holdout_by_wagons"].items():
        log_metrics(f"holdout {w} wagons", m, floor)
    if "anchor_scenario_cv" in metrics:
        log_metrics("anchor only, CV", metrics["anchor_scenario_cv"], floor)

    scen = pd.concat([scen_cv, scen_ho], ignore_index=True)
    scen.insert(0, "Target", target)
    return metrics, scen, final


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    models = args.models.split(",")
    if models != ["xgboost"]:
        raise NotImplementedError(f"Only xgboost is implemented, got {models}.")
    if args.autocommit:
        raise NotImplementedError("Promotion to release/ is not implemented yet.")

    hp = _load_yaml(args.hyperparams)
    build = _load_yaml(BUILD_YAML)
    args.dataset = args.dataset or "+".join(build["default_campaigns"])
    data_dir = REPO_ROOT / build["output_dir"] / args.dataset
    frame = pd.read_parquet(data_dir / "training_frame.parquet")
    report = _load_yaml(data_dir / "build_report.yaml")
    features = report["features"]
    logger.info("Dataset %s: %d rows (%d CV, %d holdout), %d features, build seed %s",
                args.dataset, len(frame), report["rows_cv"], report["rows_holdout"],
                len(features), report["seed"])

    cfg = hp["models"]["xgboost"]
    device = resolve_device(cfg.get("device", "cpu"))
    logger.info("XGBoost %s on %s: %s", xgb.__version__, device,
                {k: v for k, v in cfg.items() if k not in ("enabled", "device")})

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_noweights" if args.no_weights else ""
    out_dir = paths["results"] / "train_rset" / f"{args.dataset}{suffix}_{stamp}"
    ckpt_dir = paths["model"]["checkpoints"] / f"{args.dataset}{suffix}"

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_metrics, all_scen = {}, []
    for target_key in args.targets.split(","):
        metrics, scen, final = train_target(frame, features, target_key, cfg, args, device)
        all_metrics[target_key] = metrics
        all_scen.append(scen)

        if not args.dry_run:
            final.save_model(ckpt_dir / f"{target_key}_xgboost.ubj")
            gain = pd.Series(final.get_booster().get_score(importance_type="gain"), dtype=float)
            gain.reindex(features, fill_value=0.0).sort_values(ascending=False).rename("gain") \
                .to_csv(out_dir / f"{target_key}_importance.csv")

    gates = hp["release_gates"]
    m = all_metrics.get("rset", {}).get("scenario_cv", {}).get("all")
    if m:
        passed = m["r2"] >= gates["r2_min"] and m["mae_s"] <= gates["mae_max"] \
            and m["mape_pct"] <= gates["mape_max"]
        logger.info("Release gates (R2 >= %s, MAE <= %s s, MAPE <= %s %%) on scenario CV: %s",
                    gates["r2_min"], gates["mae_max"], gates["mape_max"],
                    "PASS" if passed else "FAIL")

    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0

    pd.concat(all_scen, ignore_index=True).to_csv(out_dir / "scenario_predictions.csv", index=False)
    with (out_dir / "metrics.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump({"script": SCRIPT, "seed": args.seed, "dataset": args.dataset,
                        "features": features, "xgboost": xgb.__version__, "device": device,
                        "metrics": all_metrics}, fh, allow_unicode=True, sort_keys=False)
    logger.info("Wrote %s and checkpoints in %s", out_dir, ckpt_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
