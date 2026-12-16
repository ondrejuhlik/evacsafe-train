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

Target normalization (train_rset.yaml target.normalize_by, or
--normalize-by): the trees learn target / <column> and the prediction is
multiplied back, so every metric stays in seconds. A tree ensemble cannot
predict outside the target range it was trained on; the ratio to a
physical estimate stays in range where the target itself does not (more
occupants than any training scenario). Such runs are written with the
suffix "_ratio", so they never replace the plain run of the same dataset
in 04_results or 02_model/checkpoints.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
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

#: Seed offset between ensemble members; member 0 keeps the historical seeds,
#: so --ensemble 1 with final_trees early_stopping reproduces older runs.
SEED_STRIDE = 1000

FINAL_TREES_MODES = ("cv_median", "early_stopping")

#: Rows the saved model is fitted on (train_rset.yaml final_model.fit_on).
FINAL_FIT_MODES = ("cv", "all")


def final_fit_mode(hp: dict) -> str:
    """'cv' or 'all': whether the saved model also learns from the test rows.

    With 'all' the metrics still come from models that never saw the test
    rows; only the saved model is refitted, the same way, on everything.
    """
    mode = str((hp.get("final_model") or {}).get("fit_on", "cv"))
    if mode not in FINAL_FIT_MODES:
        raise ValueError(f"final_model.fit_on must be one of {FINAL_FIT_MODES}, got {mode!r}.")
    return mode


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
        "--ensemble",
        type=int,
        default=None,
        help="Number of seeds averaged per model. Default: ensemble.n_seeds in "
             "the hyperparameter file.",
    )
    parser.add_argument(
        "--normalize-by",
        default=None,
        help="Learn target / <column> and multiply back (e.g. AnalyticalRSET); "
             "'none' trains on the target itself. Default: target.normalize_by "
             "in the hyperparameter file.",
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
        # Underestimating evacuation time is the dangerous direction.
        "under10_pct": float(100.0 * (err < -0.1 * actual).mean()),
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
        # Prediction of the SAVED model; equals pred on the test rows unless
        # the saved model was refitted on all rows (final_model.fit_on).
        **({"pred_final": ("pred_final", "mean")} if "pred_final" in rows.columns else {}),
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


def evaluate_gates(metrics: dict, gates: dict) -> list[dict]:
    """Check release_gates (<metric>_min / <metric>_max) against metrics.

    Same naming as tools/register_model.check_gates, so one YAML block
    drives the log, the diagnostics report and the promotion.
    """
    out = []
    for gate, threshold in (gates or {}).items():
        key, op = (gate[:-4], ">=") if gate.endswith("_min") else (gate[:-4], "<=")
        if key not in metrics:
            logger.warning("Release gate %s: metric %r not computed", gate, key)
            continue
        value = float(metrics[key])
        ok = value >= threshold if op == ">=" else value <= threshold
        out.append({"metric": key, "value": value, "op": op,
                    "threshold": float(threshold), "passed": bool(ok)})
    return out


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


def resolve_normalizer(args, hp: dict, frame: pd.DataFrame) -> str | None:
    """Column the target is divided by, or None to train on the target itself.

    The CLI wins over train_rset.yaml. The column must be positive and
    finite on every row, otherwise the ratio, and the prediction multiplied
    back, would be meaningless for those runs.
    """
    norm = args.normalize_by
    if norm is None:
        norm = (hp.get("target") or {}).get("normalize_by")
    if norm is None or str(norm).lower() in ("", "none", "null"):
        return None
    norm = str(norm)
    if norm not in frame.columns:
        raise ValueError(f"normalize_by column {norm!r} is not in the training frame.")
    values = frame[norm]
    bad = ~(np.isfinite(values) & (values > 0))
    if bad.any():
        raise ValueError(f"normalize_by column {norm!r} is not positive and finite "
                         f"on {int(bad.sum())} of {len(frame)} rows.")
    return norm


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


def fit_fixed(train: pd.DataFrame, features: list[str], target: str, cfg: dict,
              n_trees: int, seed: int, device: str, use_weights: bool) -> xgb.XGBRegressor:
    """Fit on all rows of `train` with a fixed number of trees, no early stopping."""
    model = make_xgb(dict(cfg, n_estimators=int(n_trees), early_stopping_rounds=None),
                     seed, device)
    model.fit(train[features], train[target],
              sample_weight=train["SampleWeight"] if use_weights else None, verbose=False)
    return model


def predict_mean(models: list[xgb.XGBRegressor], X: pd.DataFrame) -> np.ndarray:
    """Ensemble prediction: the mean over the members."""
    return np.mean([m.predict(X) for m in models], axis=0)


def trees_used(model: xgb.XGBRegressor) -> int:
    """Trees a prediction uses: up to best_iteration after early stopping, else all."""
    try:
        return int(model.best_iteration) + 1
    except AttributeError:
        return int(model.get_booster().num_boosted_rounds())


def resolve_ensemble(args, hp: dict) -> tuple[int, str]:
    """Members per model and how the final model gets its number of trees."""
    block = hp.get("ensemble") or {}
    n_seeds = int(args.ensemble if args.ensemble is not None else block.get("n_seeds", 1))
    mode = str(block.get("final_trees", "early_stopping"))
    if n_seeds < 1:
        raise ValueError(f"ensemble needs at least one seed, got {n_seeds}.")
    if mode not in FINAL_TREES_MODES:
        raise ValueError(f"ensemble.final_trees must be one of {FINAL_TREES_MODES}, got {mode!r}.")
    return n_seeds, mode


# --------------------------------------------------------------------------
# Standalone model
# --------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _headline(m: dict | None) -> dict | None:
    if not m:
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


def save_standalone(finals: list[xgb.XGBRegressor], model_dir: Path, ckpt_dir: Path,
                    target_key: str, features: list[str], metrics: dict,
                    report: dict, args, device: str) -> list[Path]:
    """Write the final model (one or more members) with a card that makes it usable.

    The .ubj files carry the trees and the feature names; the card carries
    what they cannot: what the target is, that the prediction is the MEAN of
    the members, which rows the model expects, how to turn its output into a
    scenario prediction, and where the training data came from. The
    checkpoint folder mirrors the latest run of a dataset, card included, so
    tools/register_model.py finds everything in one place.
    """
    spec = dv.FEATURE_SPEC["targets"][target_key]
    name = f"{target_key}_xgboost"
    single = len(finals) == 1
    paths = [model_dir / (f"{name}.ubj" if single else f"{name}_m{k}.ubj")
             for k in range(len(finals))]
    # Members of an older run with another member count would otherwise sit
    # next to this run's files in the checkpoint mirror.
    for stale in list(ckpt_dir.glob(f"{name}.ubj")) + list(ckpt_dir.glob(f"{name}_m*.ubj")):
        stale.unlink()
    for model, path in zip(finals, paths):
        model.save_model(path)
        shutil.copy2(path, ckpt_dir / path.name)
    norm = metrics.get("normalize_by")
    # A normalized model outputs a ratio; without this on the card its raw
    # output would be read as seconds.
    raw = "m.predict(X[features])" if single else "prumer m.predict(X[features]) pres cleny"
    output = (f"{raw} jsou sekundy" if norm is None else
              f"{raw} je POMER {spec['column']} / {norm}; sekundy = ({raw}) * X['{norm}']")
    early = metrics.get("final_trees") == "early_stopping"
    card = {
        "model": name,
        "files": [p.name for p in paths],
        "sha256": {p.name: _sha256(p) for p in paths},
        "created": datetime.now().isoformat(timespec="seconds"),
        "framework": f"xgboost {xgb.__version__}",
        "device": device,
        "target": {"key": target_key, "column": spec["column"], "unit": spec.get("unit", ""),
                   "normalized_by": norm},
        "input": {
            "level": "run",
            "n_features": len(features),
            "features": list(features),
            "note": "jeden radek = jeden beh simulace; sloupce v tomto poradi, "
                    "jak je pocita 03_Build_Training_Data.py",
        },
        "prediction": {
            "scenario": "prumer predikci pres behy scenare (Approach B)",
            "ensemble": (f"{len(finals)} clenu se seedy {metrics.get('seeds_final')}; "
                         "predikce modelu = PRUMER predikci clenu"),
            "final_trees": metrics.get("final_trees"),
            "trees_per_member": [trees_used(m) for m in finals],
            "load": "pro kazdy soubor: m = xgboost.XGBRegressor(); m.load_model(file); "
                    "m.predict(X[features])",
            "output": output,
            "warning": ("xgboost.Booster.predict bez iteration_range pouzije vsechny "
                        "stromy, ne best_iteration" if early else
                        "pevny pocet stromu bez early stoppingu - pouzivaji se vsechny"),
        },
        "training": {
            "dataset": args.dataset,
            "campaigns": report.get("campaigns"),
            "build_seed": report.get("seed"),
            "train_seed": args.seed,
            "rows": report.get("rows"),
            "rows_cv": report.get("rows_cv"),
            "rows_holdout": report.get("rows_holdout"),
            "scenarios": report.get("scenarios"),
            "scenario_filter": report.get("scenario_filter"),
            "excluded_scenarios": sum(len(v) for v in
                                      (report.get("excluded_scenarios") or {}).values()),
            "sample_weights": metrics["weights"],
            "hyperparams": str(args.hyperparams),
        },
        "metrics": {
            "scenario_cv": _headline(metrics["scenario_cv"].get("all")),
            "scenario_holdout": _headline(metrics["scenario_holdout"].get("all")),
            "final_fit_on": metrics.get("final_fit_on", "cv"),
            "note": ("model ulozeny zde je finalni a ucil se na VSECH radcich vcetne "
                     "testovacich; scenario_cv je odhad z 5 foldu, scenario_holdout z "
                     "modelu na CV radcich - obe cisla patri postupu, ne presne tomuto "
                     "modelu" if metrics.get("final_fit_on") == "all" else
                     "model ulozeny zde je finalni (vsechny CV radky); scenario_cv "
                     "je odhad z 5 foldu, scenario_holdout z drzenych souprav"),
        },
    }
    card_path = model_dir / f"{name}.yaml"
    card_path.write_text(yaml.safe_dump(card, allow_unicode=True, sort_keys=False),
                         encoding="utf-8")
    shutil.copy2(card_path, ckpt_dir / card_path.name)
    logger.info("Model %s -> %s (%d member(s))", name, model_dir, len(paths))
    return paths


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def train_target(frame: pd.DataFrame, features: list[str], target_key: str, cfg: dict,
                 args, device: str, norm: str | None = None, n_seeds: int = 1,
                 final_trees: str = "early_stopping", fit_on: str = "cv"
                 ) -> tuple[dict, pd.DataFrame, list[xgb.XGBRegressor], pd.DataFrame]:
    target = dv.FEATURE_SPEC["targets"][target_key]["column"]
    floor = float(dv.FEATURE_SPEC["targets"]["rset"]["mc_floor_pct"])
    use_weights = not args.no_weights
    logger.info("-" * 70)
    logger.info("Target %s (%s), weights %s, learned as %s", target_key, target,
                "on" if use_weights else "off",
                target if norm is None else f"{target} / {norm}")

    cv = frame[frame["Split"] == "cv"].copy()
    holdout = frame[frame["Split"] == "holdout"].copy()
    cv["pred"] = np.nan

    # The trees see `fit_col`; with a normalizer their output is a ratio and
    # is multiplied by the same row's normalizer to get seconds back.
    fit_col = target
    if norm is not None:
        fit_col = "_fit_target"
        cv[fit_col] = cv[target] / cv[norm]
        r = cv[fit_col]
        logger.info("  %s / %s on CV rows: median %.3f, p1 %.3f, p99 %.3f", target, norm,
                    r.median(), r.quantile(0.01), r.quantile(0.99))

    # Every model is the mean of n_seeds members; each member draws its own
    # early-stopping split, so the noise of that split averages out too.
    best_iters = []
    for fold in sorted(cv["Fold"].unique()):
        test_mask = cv["Fold"] == fold
        members = [fit_xgb(cv[~test_mask], features, fit_col, cfg,
                           args.seed + int(fold) + SEED_STRIDE * k, device, use_weights)
                   for k in range(n_seeds)]
        raw = predict_mean(members, cv.loc[test_mask, features])
        cv.loc[test_mask, "pred"] = raw * (1.0 if norm is None
                                            else cv.loc[test_mask, norm].to_numpy())
        iters = [int(m.best_iteration) for m in members]
        best_iters.append(iters)
        logger.info("  fold %d: %4d rows, best iteration %s", fold, int(test_mask.sum()),
                    ", ".join(map(str, iters)))

    final_seeds = [args.seed + SEED_STRIDE * k for k in range(n_seeds)]
    if final_trees == "cv_median":
        # The folds already chose the tree count; the final members train on
        # every CV row instead of setting 15 % aside for their own stopping.
        n_trees = int(np.median([i for fold in best_iters for i in fold])) + 1
        finals = [fit_fixed(cv, features, fit_col, cfg, n_trees, s, device, use_weights)
                  for s in final_seeds]
        logger.info("  final model: %d x %d trees (median best iteration of the folds) "
                    "on all %d CV rows", n_seeds, n_trees, len(cv))
    else:
        finals = [fit_xgb(cv, features, fit_col, cfg, s, device, use_weights)
                  for s in final_seeds]
        logger.info("  final model: %d member(s) with early stopping, trees %s", n_seeds,
                    ", ".join(str(trees_used(m)) for m in finals))
    holdout["pred"] = predict_mean(finals, holdout[features]) * (
        1.0 if norm is None else holdout[norm].to_numpy())

    if fit_on == "all" and len(holdout):
        # The metrics above stay as measured; the model that is saved learns
        # from the test rows too, by the same procedure.
        if norm is not None:
            holdout[fit_col] = holdout[target] / holdout[norm]
        everything = pd.concat([cv, holdout], ignore_index=True)
        if final_trees == "cv_median":
            finals = [fit_fixed(everything, features, fit_col, cfg, n_trees, s, device,
                                use_weights) for s in final_seeds]
        else:
            finals = [fit_xgb(everything, features, fit_col, cfg, s, device, use_weights)
                      for s in final_seeds]
        logger.info("  saved model refitted on all %d rows (CV + test), trees %s",
                    len(everything), ", ".join(str(trees_used(m)) for m in finals))
    for part in (cv, holdout):
        part["pred_final"] = predict_mean(finals, part[features]) * (
            1.0 if norm is None else part[norm].to_numpy())

    scen_cv = scenario_table(cv, target)
    scen_ho = scenario_table(holdout, target)

    metrics = {
        "target": target,
        "normalize_by": norm,
        "weights": use_weights,
        "ensemble": n_seeds,
        "final_trees": final_trees,
        "final_fit_on": fit_on,
        "best_iterations_cv": best_iters,
        "trees_final": [trees_used(m) for m in finals],
        "seeds_final": final_seeds,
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
    return metrics, scen, finals, run_table(cv, holdout, target)


def run_table(cv: pd.DataFrame, holdout: pd.DataFrame, target: str) -> pd.DataFrame:
    """Per-run predictions: CV rows out of fold, holdout rows from the final model.

    The scenario tables keep only the means; the spread between the runs of
    a scenario, which an uncertainty prediction has to reproduce, needs the
    runs themselves.
    """
    cols = ["Campaign", "Scenario", "Run", "Group", "Split", "Fold", "CountWagons",
            target, "pred", "AnalyticalRSET"]
    runs = pd.concat([cv[cols], holdout[cols]], ignore_index=True)
    runs = runs.rename(columns={target: "actual", "AnalyticalRSET": "anchor"})
    runs.insert(0, "Target", target)
    return runs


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
    norm = resolve_normalizer(args, hp, frame)
    logger.info("Target normalization: %s", norm or "none (trees learn the target itself)")
    n_seeds, final_trees = resolve_ensemble(args, hp)
    fit_on = final_fit_mode(hp)
    logger.info("Ensemble: %d seed(s) per model, final trees by %s, saved model fitted on %s",
                n_seeds, final_trees, "all rows (CV + test)" if fit_on == "all" else "CV rows")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = ("_noweights" if args.no_weights else "") + ("_ratio" if norm else "")
    out_dir = paths["results"] / "train_rset" / f"{args.dataset}{suffix}_{stamp}"
    ckpt_dir = paths["model"]["checkpoints"] / f"{args.dataset}{suffix}"

    model_dir = out_dir / "models"
    if not args.dry_run:
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_metrics, all_scen, all_runs = {}, [], []
    for target_key in args.targets.split(","):
        metrics, scen, finals, runs = train_target(frame, features, target_key, cfg, args,
                                                   device, norm, n_seeds, final_trees,
                                                   fit_on)
        all_metrics[target_key] = metrics
        all_scen.append(scen)
        all_runs.append(runs)

        if not args.dry_run:
            save_standalone(finals, model_dir, ckpt_dir, target_key, features, metrics,
                            report, args, device)
            gain = pd.concat(
                [pd.Series(m.get_booster().get_score(importance_type="gain"), dtype=float)
                 .reindex(features, fill_value=0.0) for m in finals], axis=1).mean(axis=1)
            gain.sort_values(ascending=False).rename("gain") \
                .to_csv(out_dir / f"{target_key}_importance.csv")

    m = all_metrics.get("rset", {}).get("scenario_cv", {}).get("all")
    if m:
        checks = evaluate_gates(m, hp["release_gates"])
        for c in checks:
            logger.info("  gate %-12s %8.3f %s %-6g %s", c["metric"], c["value"], c["op"],
                        c["threshold"], "ok" if c["passed"] else "FAIL")
        logger.info("Release gates on scenario CV: %s",
                    "PASS" if all(c["passed"] for c in checks) else "FAIL")

    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0

    pd.concat(all_scen, ignore_index=True).to_csv(out_dir / "scenario_predictions.csv", index=False)
    runs = pd.concat(all_runs, ignore_index=True)
    runs.to_csv(out_dir / "run_predictions.csv", index=False)
    logger.info("Per-run predictions: %d rows -> run_predictions.csv", len(runs))
    with (out_dir / "metrics.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump({"script": SCRIPT, "seed": args.seed, "dataset": args.dataset,
                        "normalize_by": norm, "ensemble": n_seeds,
                        "final_trees": final_trees, "final_fit_on": fit_on,
                        "test_split": report.get("test_split"),
                        "features": features, "xgboost": xgb.__version__, "device": device,
                        "metrics": all_metrics}, fh, allow_unicode=True, sort_keys=False)
    logger.info("Wrote %s (models in %s), checkpoint copies in %s", out_dir,
                model_dir.name, ckpt_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
