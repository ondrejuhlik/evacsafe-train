"""Learning curve: how the error falls with the number of training scenarios.

Answers "how many simulated scenarios does the model need" on the data we
have. The test scenarios of the dataset (Split == holdout, never used for
training) stay out completely. From the remaining scenarios a random subset
of n is drawn, the model is fitted on it and scored:

    for repeat r (own random order of the CV scenarios):
        for n in --sizes (nested: the first n scenarios of that order):
            fit on the n scenarios
            score on the TEST scenarios                 -> the curve
            score on the CV scenarios NOT in the subset -> "rest", a second
                                                           estimate with more
                                                           scenarios at small n

Nested subsets make one repeat a single growing campaign; the repeats show
how much the curve depends on WHICH scenarios were simulated.

Models, as in 12_Train_GP.py and 04_Train_RSET.py:

    gp    Gaussian process on scenario rows (the deployed model)
    xgb   XGBoost on run rows, early stopping on an inner group split,
          --xgb-seeds members (optional: --models gp,xgb)

A power law  MAPE(n) = a + b * n^-c  is fitted to the mean test MAPE; `a`
is the error that more scenarios of the same kind would not remove. The
extrapolation beyond the data is indicative only.

Nothing is saved as a model. Writes
04_results/learning_curve/<dataset>_<stamp>/ : metrics.csv (one row per
target, model, repeat, n, evaluation set), summary.csv, fit.yaml,
learning_curve.png.

    python 01_code/15_Learning_Curve.py --log-file 04_results/logs/13_learning_curve.log
"""

from __future__ import annotations

import importlib
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from logging_setup import (  # noqa: E402
    CONFIG_DIR,
    REPO_ROOT,
    base_parser,
    log_run_header,
    resolve_paths,
    setup_logging,
)

logger = logging.getLogger(__name__)

SCRIPT = "15_Learning_Curve.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"

# Module names start with a digit, so they cannot be imported with a statement.
train_mod = importlib.import_module("04_Train_RSET")
gp_mod = importlib.import_module("12_Train_GP")

KEY = gp_mod.KEY
NORMALIZER = gp_mod.NORMALIZER
TARGETS = gp_mod.FRAME_TARGETS
MODELS = ("gp", "xgb")

#: The "rest" estimate is reported only with at least this many scenarios.
REST_MIN = 30
#: Exponents tried for the power law; a and b follow by least squares.
FIT_EXPONENTS = np.arange(0.20, 2.01, 0.02)

COLORS = {"gp": "#1d4ed8", "xgb": "#b45309"}
#: Figure texts are Czech with diacritics (user request); the file is UTF-8.
LABELS = {"gp": "gaussovský proces", "xgb": "XGBoost"}


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--dataset", default="v7+v8_inputs_test10",
                        help="Training set tag of 03_Build_Training_Data.py (input-only set).")
    parser.add_argument("--sizes", default="50,100,150,200,250,300,350,400,450,500,all",
                        help="Comma-separated numbers of training scenarios; 'all' = every "
                             "CV scenario.")
    parser.add_argument("--repeats", type=int, default=5,
                        help="Random orders of the CV scenarios.")
    parser.add_argument("--targets", default="rset,rset_q90",
                        help="Comma-separated subset of rset, rset_q90.")
    parser.add_argument("--models", default="gp",
                        help="Comma-separated subset of gp, xgb.")
    parser.add_argument("--hyperparams", default=CONFIG_DIR / "train_rset.yaml", type=Path,
                        help="XGBoost hyperparameters.")
    parser.add_argument("--xgb-seeds", type=int, default=1,
                        help="XGBoost members per fit (the deployed ensemble has more; one "
                             "keeps the run short).")
    parser.add_argument("--restarts", type=int, default=1,
                        help="Extra random starts of the Gaussian process optimiser.")
    parser.add_argument("--replot", type=Path, default=None,
                        help="Folder of a finished run: only redraw its figure, no training.")
    return parser


def _load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def xgb_predict(frame: pd.DataFrame, train_keys: set, features: list[str], column: str,
                cfg: dict, n_seeds: int, seed: int, device: str) -> pd.DataFrame:
    """Scenario means of an XGBoost ensemble fitted on the runs of `train_keys`."""
    key = list(zip(frame[KEY[0]], frame[KEY[1]]))
    in_train = np.array([k in train_keys for k in key])
    train = frame[in_train].copy()
    other = frame[~in_train].copy()
    train["_fit"] = train[column] / train[NORMALIZER]
    members = [train_mod.fit_xgb(train, features, "_fit", cfg,
                                 seed + train_mod.SEED_STRIDE * k, device, True)
               for k in range(n_seeds)]
    other["pred"] = train_mod.predict_mean(members, other[features]) * other[NORMALIZER].to_numpy()
    return other.groupby(KEY)["pred"].mean().reset_index()


def release_gate_mape(hp: dict) -> float:
    """MAPE release gate of train_rset.yaml [%]; the curve is read against it."""
    value = (hp.get("release_gates") or {}).get("mape_pct_max")
    if value is None:
        raise KeyError("train_rset.yaml: release_gates.mape_pct_max is missing")
    return float(value)


def fit_power_law(n: np.ndarray, y: np.ndarray) -> dict | None:
    """Least squares fit of y = a + b * n^-c with a >= 0 and b >= 0."""
    if len(n) < 4:
        return None
    best = None
    for c in FIT_EXPONENTS:
        x = n.astype(float) ** -c
        A = np.column_stack([np.ones_like(x), x])
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        if a < 0:                       # floor at zero: refit the slope alone
            a, b = 0.0, float(x @ y / (x @ x))
        if b < 0:
            continue
        sse = float(np.sum((a + b * x - y) ** 2))
        if best is None or sse < best["sse"]:
            best = {"a": float(a), "b": float(b), "c": float(c), "sse": sse}
    return best


def plot_curve(summary: pd.DataFrame, fits: dict, target: str, dataset: str, repeats: int,
               n_test: int, path: Path) -> None:
    """Error on the test scenarios against the number of training scenarios, one target."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    part = summary[(summary["Target"] == target) & (summary["Set"] == "test")]
    n_max = int(part["N"].max())
    for model in [m for m in MODELS if m in set(part["Model"])]:
        test = part[part["Model"] == model].sort_values("N")
        color = COLORS[model]
        ax.errorbar(test["N"], test["mape_mean"], yerr=test["mape_sd"].fillna(0.0),
                    color=color, marker="o", capsize=3, lw=1.8,
                    label=f"{LABELS[model]}: testovací scénáře ({n_test})")
        fit = fits.get(f"{target}/{model}")
        if fit:
            grid = np.linspace(int(part["N"].min()), 2 * n_max, 200)
            ax.plot(grid, fit["a"] + fit["b"] * grid ** -fit["c"], color=color, ls=":",
                    lw=1.2, label=f"{LABELS[model]}: odhad průběhu")
    ax.axvline(n_max, color="#94a3b8", lw=0.8, ls=":")
    ax.set_title(f"Procentuální průměrná absolutní chyba\n{target}", fontsize=11)
    ax.set_xlabel("počet trénovacích scénářů")
    # simulace: mean over the runs of a test scenario; N: number of test scenarios.
    ax.set_ylabel(r"$\mathrm{MAPE}=\frac{100}{N}\sum"
                  r"\frac{|\mathrm{predikce}-\mathrm{simulace}|}{\mathrm{simulace}}$  [%]"
                  "\n" r"$N$ = počet testovacích scénářů", fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def replot(run_dir: Path) -> int:
    """Redraw the figure of a finished run from its summary.csv and fit.yaml."""
    summary = pd.read_csv(run_dir / "summary.csv")
    info = _load_yaml(run_dir / "fit.yaml")
    names = list(summary["Target"].unique())
    target = TARGETS["rset"] if TARGETS["rset"] in names else names[0]
    plot_curve(summary, info.get("fits") or {}, target, info["dataset"], info["repeats"],
               info["scenarios_test"], run_dir / "learning_curve.png")
    logger.info("Redrew %s", run_dir / "learning_curve.png")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)
    if args.replot:
        return replot(args.replot)

    keys = [t.strip() for t in args.targets.split(",") if t.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = sorted(set(keys) - set(TARGETS)) + sorted(set(models) - set(MODELS))
    if bad:
        logger.error("Unknown targets or models: %s", ", ".join(bad))
        return 1

    hp = _load_yaml(args.hyperparams)
    build = _load_yaml(BUILD_YAML)
    data_dir = REPO_ROOT / build["output_dir"] / args.dataset
    frame = pd.read_parquet(data_dir / "training_frame.parquet")
    frame["Scenario"] = frame["Scenario"].astype(str)
    features = _load_yaml(data_dir / "build_report.yaml")["features"]
    scen = gp_mod.scenario_table(frame, features)
    scen["Scenario"] = scen["Scenario"].astype(str)
    is_test = (scen["Split"] == "holdout").to_numpy()
    cv_idx = np.flatnonzero(~is_test)
    test_idx = np.flatnonzero(is_test)
    if len(test_idx) == 0:
        logger.error("Dataset %s has no test scenarios (Split == holdout).", args.dataset)
        return 1

    sizes = sorted({len(cv_idx) if s.strip() == "all" else int(s)
                    for s in args.sizes.split(",") if s.strip()})
    dropped = [s for s in sizes if s > len(cv_idx)]
    sizes = [s for s in sizes if s <= len(cv_idx)]
    if dropped:
        logger.warning("Sizes above the %d CV scenarios dropped: %s", len(cv_idx), dropped)
    logger.info("Dataset %s: %d valid runs, %d scenarios (%d for training subsets, %d test), "
                "%d features", args.dataset, len(frame), len(scen), len(cv_idx), len(test_idx),
                len(features))
    logger.info("Sizes %s; %d repeats; targets %s; models %s; seed %d", sizes, args.repeats,
                keys, models, args.seed)

    cfg = hp["models"]["xgboost"]
    device = train_mod.resolve_device(cfg.get("device", "cpu")) if "xgb" in models else "cpu"
    X = scen[features].to_numpy(float)
    norm = scen[NORMALIZER].to_numpy(float)
    scen_keys = list(zip(scen[KEY[0]], scen[KEY[1]]))
    position = {k: i for i, k in enumerate(scen_keys)}

    rows = []
    t_start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for rep in range(args.repeats):
            order = np.random.default_rng(args.seed + rep).permutation(cv_idx)
            for n in sizes:
                sub = order[:n]
                rest = order[n:]
                sets = {"test": test_idx}
                if len(rest) >= REST_MIN:
                    sets["rest"] = rest
                for key in keys:
                    column = TARGETS[key]
                    y = scen[column].to_numpy(float)
                    preds = {}
                    if "gp" in models:
                        t0 = time.perf_counter()
                        gp = gp_mod.GaussianProcess(args.seed + rep, args.restarts).fit(
                            X[sub], norm[sub], y[sub])
                        preds["gp"] = gp.predict(X, norm)
                        logger.debug("gp %s rep %d n %d: %.0f s", key, rep, n,
                                     time.perf_counter() - t0)
                    if "xgb" in models:
                        out = xgb_predict(frame, {scen_keys[i] for i in sub}, features, column,
                                          cfg, args.xgb_seeds, args.seed + rep, device)
                        full = np.full(len(scen), np.nan)
                        for k, v in zip(zip(out[KEY[0]], out[KEY[1]].astype(str)), out["pred"]):
                            full[position[k]] = v
                        preds["xgb"] = full
                    for model, pred in preds.items():
                        for name, idx in sets.items():
                            m = train_mod.regression_metrics(pd.Series(y[idx]),
                                                             pd.Series(pred[idx]))
                            rows.append({"Target": column, "Model": model, "Repeat": rep,
                                         "N": n, "Set": name, **m})
                    line = "  ".join(
                        f"{model} test {r['mape_pct']:5.2f} %"
                        for model in preds
                        for r in rows[-len(preds) * len(sets):]
                        if r["Model"] == model and r["Set"] == "test")
                    logger.info("repeat %d  n=%3d  %-8s MAPE  %s   (%.0f s elapsed)", rep, n,
                                column, line, time.perf_counter() - t_start)

    metrics = pd.DataFrame(rows)
    summary = (metrics.groupby(["Target", "Model", "Set", "N"])
               .agg(repeats=("mape_pct", "size"), mape_mean=("mape_pct", "mean"),
                    mape_sd=("mape_pct", "std"), mae_mean=("mae_s", "mean"),
                    r2_mean=("r2", "mean"), p90_mean=("p90_ape_pct", "mean"),
                    under10_mean=("under10_pct", "mean"), max_abs_mean=("max_abs_s", "mean"))
               .reset_index())

    gate = release_gate_mape(hp)
    fits = {}
    logger.info("-" * 70)
    for (target, model), part in summary[summary["Set"] == "test"].groupby(["Target", "Model"]):
        part = part.sort_values("N")
        for _, r in part.iterrows():
            logger.info("%-8s %-4s n=%3d  test MAPE %5.2f +- %4.2f %%  R2 %.4f  MAE %5.1f s  "
                        "p90 %5.2f %%", target, model, r["N"], r["mape_mean"],
                        0.0 if np.isnan(r["mape_sd"]) else r["mape_sd"], r["r2_mean"],
                        r["mae_mean"], r["p90_mean"])
        fit = fit_power_law(part["N"].to_numpy(), part["mape_mean"].to_numpy())
        if fit is None:
            continue
        n_max = int(part["N"].max())
        at = {int(k): fit["a"] + fit["b"] * k ** -fit["c"] for k in (n_max, 2 * n_max, 4 * n_max)}
        need = None
        if fit["a"] < gate and fit["b"] > 0:
            need = int(np.ceil((fit["b"] / (gate - fit["a"])) ** (1.0 / fit["c"])))
        fits[f"{target}/{model}"] = {**fit, "mape_at": at, "gate_mape_pct": gate,
                                     "scenarios_for_gate": need}
        logger.info("%-8s %-4s fit MAPE = %.2f + %.1f * n^-%.2f  ->  floor %.2f %%, at %d "
                    "scenarios %.2f %%, at %d %.2f %%; gate %.1f %% from about %s scenarios",
                    target, model, fit["a"], fit["b"], fit["c"], fit["a"], 2 * n_max,
                    at[2 * n_max], 4 * n_max, at[4 * n_max], gate,
                    need if need is not None else "never (floor above the gate)")

    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0
    out_dir = Path(paths["results"]) / "learning_curve" \
        / f"{args.dataset}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    with (out_dir / "fit.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump({"script": SCRIPT, "dataset": args.dataset, "seed": args.seed,
                        "sizes": sizes, "repeats": args.repeats,
                        "scenarios_cv": int(len(cv_idx)), "scenarios_test": int(len(test_idx)),
                        "model": "MAPE(n) = a + b * n^-c, fitted to the mean test MAPE",
                        "fits": fits}, fh, sort_keys=False)

    target = TARGETS["rset"] if "rset" in keys else TARGETS[keys[0]]
    plot_curve(summary, fits, target, args.dataset, args.repeats, len(test_idx),
               out_dir / "learning_curve.png")
    logger.info("Wrote %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
