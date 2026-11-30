"""Metrics, benchmark against baselines and failure analysis of a training run.

Reads one result folder of 04_Train_RSET.py (default: the newest one of the
dataset) and writes <run>/diagnostics/:

    report.md               start here: benchmark, release gates, where the
                            model works and where it fails
    benchmark.csv           every predictor x target x split
    error_by_factor.csv     error per bin of the scenario attributes
    failure_rules.csv       leaves of a shallow tree on the scenario error
    worst_scenarios.csv     largest errors with their attributes
    benchmark.png, pred_vs_actual.png, residuals.png,
    error_by_factor_<target>.png, importance.png

Everything is on the SCENARIO level (mean over its runs), as the target is
defined in features_train.yaml. CV predictions are out of fold, so CV and
holdout scenarios can be pooled for the failure analysis.

Baselines the model has to beat, fitted with the same folds:

    mean            mean target of the training scenarios
    anchor          AnalyticalRSET as is (the physical estimate)
    anchor_linear   a + b * AnalyticalRSET, fitted on the training folds

The noise floor is the Monte Carlo standard error of the scenario mean
(sd over runs / sqrt(runs)): an error below it cannot be told from noise.

Underestimating evacuation time is the dangerous direction, so residuals
are signed (pred - actual < 0 = underestimate) and the share of scenarios
underestimated by more than 10 % is reported.

Plotting note (CONTEXT.md 5.3): subscripts in column names are converted
to matplotlib mathtext with the regex ^(.+?)(max|min|mean|std)$.
"""

from __future__ import annotations

import importlib
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

import data_validation as dv  # noqa: E402
from logging_setup import (CONFIG_DIR, REPO_ROOT, base_parser,  # noqa: E402
                           log_run_header, resolve_paths, setup_logging)

train_mod = importlib.import_module("04_Train_RSET")

logger = logging.getLogger(__name__)

SCRIPT = "08_Diagnostics.py"

BUILD_YAML = CONFIG_DIR / "build_training.yaml"
KEY = ["Campaign", "Scenario"]

#: Scenario attributes the error is broken down by. Read from the training
#: frame (scenario mean); missing ones are skipped.
FACTORS = ["actual", "CongestionPenalty", "NoiseCV", "CountWagons",
           "LoadFactorRealised", "CountExitsAvailable", "DistToStation",
           "ExitSpacing", "WidthAisleMean", "RatioElderly", "RatioPRM",
           "PopulationMix"]

FACTOR_LABELS = {"actual": "skutecna hodnota cile [s]",
                 "CongestionPenalty": "CongestionPenalty [s] (RSET - kotva)",
                 "NoiseCV": "CV mezi behy scenare [%]"}

#: A factor with at most this many levels is shown per level, else in bins.
MAX_LEVELS = 8
N_BINS = 5

#: Relative underestimate counted as dangerous.
UNDER_PCT = 10.0

# Plot style (dataviz palette, light surface).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
NEUTRAL = "#f0efec"
SPLIT_COLOR = {"cv": BLUE, "holdout": ORANGE}
SPLIT_LABEL = {"cv": "krizova validace (CV)", "holdout": "drzene soupravy"}
PREDICTOR_LABEL = {"model": "model XGBoost", "anchor_linear": "kotva, lin. kalibrace",
                   "anchor": "kotva AnalyticalRSET", "mean": "prumer"}

_SUBSCRIPT = re.compile(r"^(.+?)(max|min|mean|std)$")


def label(name: str) -> str:
    if name in FACTOR_LABELS:
        return FACTOR_LABELS[name]
    m = _SUBSCRIPT.match(name)
    return f"{m.group(1)}$_{{{m.group(2)}}}$" if m else name


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def latest_run(dataset: str) -> Path | None:
    root = REPO_ROOT / "04_results" / "train_rset"
    # Folder = <dataset><suffix>_<date>_<time>; the suffixes are the ones
    # 04_Train_RSET.py appends (_noweights, _ratio for target normalization).
    names = {dataset, f"{dataset}_noweights", f"{dataset}_ratio", f"{dataset}_noweights_ratio"}
    runs = [d for d in root.glob("*") if (d / "metrics.yaml").is_file()
            and d.name.rsplit("_", 2)[0] in names]
    return max(runs, key=lambda d: d.stat().st_mtime, default=None)


def scenario_attributes(frame: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """One row per scenario: means of numeric columns, first of the others,
    and the Monte Carlo spread of every target."""
    frame = frame.copy()
    frame["Scenario"] = frame["Scenario"].astype(str)
    num = [c for c in frame.columns if c not in KEY and c != "Run"
           and pd.api.types.is_numeric_dtype(frame[c])]
    other = [c for c in frame.columns if c not in KEY + num + ["Run"]]
    g = frame.groupby(KEY)
    attrs = g[num].mean().join(g[other].first())
    for t in targets:
        attrs[f"{t}_sd"] = g[t].std()
        attrs[f"{t}_runs"] = g[t].size()
    return attrs.reset_index()


def load(run: Path, data_dir: Path) -> tuple[pd.DataFrame, dict]:
    metrics = yaml.safe_load((run / "metrics.yaml").read_text(encoding="utf-8"))
    pred = pd.read_csv(run / "scenario_predictions.csv")
    pred["Scenario"] = pred["Scenario"].astype(str)
    frame = pd.read_parquet(data_dir / "training_frame.parquet")
    targets = list(pred["Target"].unique())
    attrs = scenario_attributes(frame, targets)
    folds = attrs[KEY + ["Fold"]]
    pred = pred.merge(folds, on=KEY, how="left")
    logger.info("Run %s: %d scenario predictions, targets %s; frame %d rows, %d scenarios",
                run.name, len(pred), targets, len(frame), len(attrs))
    return pred, {"metrics": metrics, "attrs": attrs, "targets": targets}


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------


def score(actual: pd.Series, pred: pd.Series) -> dict:
    err = pred - actual
    ape = 100.0 * err.abs() / actual
    return {"n": int(len(actual)),
            "r2": float(r2_score(actual, pred)) if len(actual) > 1 else np.nan,
            "mae_s": float(err.abs().mean()),
            "rmse_s": float(np.sqrt((err ** 2).mean())),
            "mape_pct": float(ape.mean()),
            "medape_pct": float(ape.median()),
            "p90_ape_pct": float(ape.quantile(0.9)),
            "bias_s": float(err.mean()),
            "max_abs_s": float(err.abs().max()),
            "under10_pct": float(100.0 * (err < -UNDER_PCT / 100.0 * actual).mean())}


def baselines(p: pd.DataFrame) -> pd.DataFrame:
    """Mean and calibrated anchor with the folds of the model: CV scenarios
    predicted from the other folds, holdout from all CV scenarios."""
    p = p.copy()
    p["mean"] = np.nan
    p["anchor_linear"] = np.nan
    cv = p["Split"] == "cv"

    def fit_apply(train: pd.DataFrame, mask: pd.Series) -> None:
        b, a = np.polyfit(train["anchor"], train["actual"], 1)
        p.loc[mask, "anchor_linear"] = a + b * p.loc[mask, "anchor"]
        p.loc[mask, "mean"] = train["actual"].mean()

    for fold in p.loc[cv, "Fold"].dropna().unique():
        test = cv & (p["Fold"] == fold)
        fit_apply(p[cv & ~test], test)
    fit_apply(p[cv], ~cv)
    return p


def add_candidates(pred: pd.DataFrame) -> None:
    """Runs of 12_Train_GP.py carry the candidates the model was chosen from.

    They join the benchmark next to the model of the run, which is then no
    longer the XGBoost ensemble alone.
    """
    extra = {"xgb": "XGBoost", "gp": "gaussovsky proces"}
    found = {k: v for k, v in extra.items() if k in pred.columns}
    if not found:
        return
    labels = {"model": "model behu (viz metrics.yaml: deploy)", **found,
              **{k: v for k, v in PREDICTOR_LABEL.items() if k != "model"}}
    PREDICTOR_LABEL.clear()
    PREDICTOR_LABEL.update(labels)


def benchmark(pred: pd.DataFrame, noise: pd.Series) -> pd.DataFrame:
    rows = []
    for (target, split), g in pred.groupby(["Target", "Split"]):
        for name in PREDICTOR_LABEL:
            rows.append({"target": target, "split": split, "predictor": name,
                         **score(g["actual"], g[name])})
        se = noise.reindex(g.index)
        rows[-len(PREDICTOR_LABEL)]["noise_se_median_s"] = float(se.median())
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Failure analysis
# --------------------------------------------------------------------------


def binned(x: pd.Series) -> pd.Series:
    """Factor levels, or quantile bins labelled by their value range."""
    if x.dtype == object or x.nunique() <= MAX_LEVELS:
        if pd.api.types.is_numeric_dtype(x):
            return x.map(lambda v: f"{v:g}")
        return x.astype(str)
    q = pd.qcut(x, N_BINS, duplicates="drop")
    m = x.abs().max()
    whole = np.allclose(x, x.round())
    fmt = "{:.0f}" if whole or m >= 20 else "{:.2f}" if m >= 0.1 else "{:.3f}"
    return q.map(lambda iv: f"{fmt.format(iv.left)}-{fmt.format(iv.right)}").astype(str)


def error_by_factor(scen: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    rows = []
    for target, g in scen.groupby("Target"):
        for f in factors:
            bins = binned(g[f])
            order = (g.groupby(bins)[f].median().sort_values().index
                     if pd.api.types.is_numeric_dtype(g[f]) else sorted(bins.unique()))
            for level in order:
                s = g[bins == level]
                rows.append({"target": target, "factor": f, "level": level, "n": len(s),
                             "ape_median": s["ape"].median(),
                             "ape_q1": s["ape"].quantile(0.25),
                             "ape_q3": s["ape"].quantile(0.75),
                             "ape_p90": s["ape"].quantile(0.9),
                             "bias_pct_median": s["err_pct"].median(),
                             "under10_pct": 100.0 * (s["err_pct"] < -UNDER_PCT).mean()})
    return pd.DataFrame(rows)


def failure_rules(scen: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    """Leaves of a shallow regression tree on the scenario APE.

    Readable answer to 'when does the model fail': each leaf is a region of
    the input space with its error. Out-of-fold CV and holdout errors only.
    """
    g = scen[scen["Target"] == target].dropna(subset=features)
    X, y = g[features], g["ape"]
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(15, len(g) // 20),
                                 random_state=0).fit(X, y)
    t = tree.tree_
    leaf_of = tree.apply(X)
    rows = []

    def walk(node: int, path: list[str]) -> None:
        if t.children_left[node] == -1:
            s = g[leaf_of == node]
            rows.append({"target": target, "rule": " a ".join(path) or "vse", "n": len(s),
                         "ape_mean": s["ape"].mean(), "ape_median": s["ape"].median(),
                         "bias_pct_median": s["err_pct"].median(),
                         "under10_pct": 100.0 * (s["err_pct"] < -UNDER_PCT).mean()})
            return
        f, thr = features[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], path + [f"{f} <= {thr:.3g}"])
        walk(t.children_right[node], path + [f"{f} > {thr:.3g}"])

    walk(0, [])
    return pd.DataFrame(rows).sort_values("ape_mean", ascending=False)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def plot_benchmark(bench: pd.DataFrame, targets: list[str], out: Path) -> None:
    names = list(PREDICTOR_LABEL)
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 0.6 * len(names) + 0.8),
                             squeeze=False)
    for ax, target in zip(axes[0], targets):
        b = bench[bench["target"] == target]
        y = np.arange(len(names))
        for i, split in enumerate(("cv", "holdout")):
            v = b[b["split"] == split].set_index("predictor").reindex(names)["mape_pct"]
            bars = ax.barh(y + (i - 0.5) * 0.38, v, height=0.34, color=SPLIT_COLOR[split],
                           label=SPLIT_LABEL[split], edgecolor=SURFACE, linewidth=1)
            for rect, val in zip(bars, v):
                ax.text(rect.get_width() + 0.3, rect.get_y() + rect.get_height() / 2,
                        f"{val:.1f}", va="center", fontsize=8, color=INK_2)
        ax.set_yticks(y, [PREDICTOR_LABEL[n] for n in names])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("MAPE na urovni scenare [%] (mensi = lepsi)")
        ax.set_title(target)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "benchmark.png")
    plt.close(fig)


def plot_pred_vs_actual(scen: pd.DataFrame, targets: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 4.4),
                             squeeze=False)
    for ax, target in zip(axes[0], targets):
        g = scen[scen["Target"] == target]
        lo, hi = g[["actual", "model"]].min().min() * 0.95, g[["actual", "model"]].max().max() * 1.03
        xs = np.array([lo, hi])
        ax.fill_between(xs, xs * 0.9, xs * 1.1, color=NEUTRAL, zorder=0, label="+-10 %")
        ax.plot(xs, xs, color=MUTED, lw=1, zorder=1)
        for split in ("cv", "holdout"):
            s = g[g["Split"] == split]
            ax.scatter(s["actual"], s["model"], s=14, color=SPLIT_COLOR[split],
                       edgecolor=SURFACE, linewidth=0.5, zorder=2, alpha=0.9,
                       label=f"{SPLIT_LABEL[split]} (n={len(s)})")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{target} skutecny (prumer behu) [s]")
        ax.set_ylabel(f"{target} predikovany [s]")
        ax.set_title(target)
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pred_vs_actual.png")
    plt.close(fig)


def plot_residuals(scen: pd.DataFrame, targets: list[str], out: Path) -> None:
    fig, axes = plt.subplots(2, len(targets), figsize=(5.2 * len(targets), 6.4),
                             squeeze=False, gridspec_kw={"height_ratios": [3, 2]})
    for j, target in enumerate(targets):
        g = scen[scen["Target"] == target]
        ax = axes[0][j]
        ax.axhspan(-100, -UNDER_PCT, color=NEUTRAL, zorder=0)
        ax.text(0.99, 0.02, f"podhodnoceni > {UNDER_PCT:.0f} % (nebezpecny smer)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
        ax.axhline(0, color=MUTED, lw=1)
        for split in ("cv", "holdout"):
            s = g[g["Split"] == split]
            ax.scatter(s["actual"], s["err_pct"], s=12, color=SPLIT_COLOR[split],
                       edgecolor=SURFACE, linewidth=0.5, alpha=0.9, label=SPLIT_LABEL[split])
        lim = max(25.0, float(g["err_pct"].abs().quantile(0.995)) * 1.1)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(f"{target} skutecny [s]")
        ax.set_ylabel("chyba (pred - skut.) [%]")
        ax.set_title(f"{target}: rezidua")
        ax.legend(loc="upper right", fontsize=8)

        ax = axes[1][j]
        bins = np.linspace(-lim, lim, 41)
        ax.hist(g["err_pct"].clip(-lim, lim), bins=bins, color=BLUE, edgecolor=SURFACE,
                linewidth=0.8)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlabel("chyba (pred - skut.) [%]")
        ax.set_ylabel("scenaru")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    fig.tight_layout()
    fig.savefig(out / "residuals.png")
    plt.close(fig)


def plot_error_by_factor(table: pd.DataFrame, target: str, overall: float,
                         out: Path) -> None:
    t = table[table["target"] == target]
    factors = list(dict.fromkeys(t["factor"]))
    cols = 3
    rows = int(np.ceil(len(factors) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 2.7 * rows), squeeze=False)
    top = float(t["ape_q3"].max()) * 1.4
    for ax, f in zip(axes.flat, factors):
        s = t[t["factor"] == f].reset_index(drop=True)
        x = np.arange(len(s))
        ax.axhline(overall, color=MUTED, lw=1, ls="--", zorder=1)
        ax.vlines(x, s["ape_q1"], s["ape_q3"], color=BLUE, lw=2, alpha=0.35, zorder=2)
        ax.scatter(x, s["ape_median"], s=36, color=BLUE, edgecolor=SURFACE,
                   linewidth=1.5, zorder=3)
        for xi, (n, u) in enumerate(zip(s["n"], s["under10_pct"])):
            ax.text(xi, top * 0.97, f"n={n}" + (f"\n{u:.0f}% pod" if u >= 1 else ""),
                    ha="center", va="top", fontsize=7, color=MUTED)
        ax.set_xticks(x, s["level"], rotation=30 if len(s) > 3 else 0, ha="right"
                      if len(s) > 3 else "center", fontsize=8)
        ax.set_ylim(0, top)
        ax.grid(axis="x", visible=False)
        ax.set_title(label(f), fontsize=9)
        ax.set_ylabel("APE [%]")
    for ax in list(axes.flat)[len(factors):]:
        ax.set_visible(False)
    fig.suptitle(f"{target}: chyba podle typu scenare (median a IQR; carkovane = "
                 f"median vsech; 'pod' = podil podhodnocenych o > {UNDER_PCT:.0f} %)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"error_by_factor_{target}.png")
    plt.close(fig)


def plot_importance(run: Path, keys: list[str], targets: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, len(keys), figsize=(4.8 * len(keys), 4.6), squeeze=False)
    for ax, key, target in zip(axes[0], keys, targets):
        path = run / f"{key}_importance.csv"
        if not path.is_file():
            ax.set_visible(False)
            continue
        imp = pd.read_csv(path, index_col=0)["gain"]
        imp = (imp / imp.sum() * 100).head(15)[::-1]
        ax.barh([label(i) for i in imp.index], imp, color=BLUE, height=0.7)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("podil gain [%]")
        ax.set_title(f"{target}: 15 nejdulezitejsich vstupu")
    fig.tight_layout()
    fig.savefig(out / "importance.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def md_table(frame: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    def cell(x) -> str:
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else fmt.format(x)
        return str(x)
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(frame.columns))) + "|"
    body = ["| " + " | ".join(cell(x) for x in r) + " |" for r in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def report(run: Path, bench: pd.DataFrame, by_factor: pd.DataFrame,
           rules: pd.DataFrame, worst: pd.DataFrame, scen: pd.DataFrame,
           targets: list[str], gates: dict, floor_pct: float, build: dict) -> str:
    out = [f"# Diagnostika modelu - {run.name}", "",
           f"Dataset `{build.get('dataset', '')}`: {int((scen['Target'] == targets[0]).sum())} "
           "scenaru (CV mimo fold + drzene soupravy). Vse na urovni scenare = prumer pres "
           "jeho behy.", ""]
    if build.get("normalize_by"):
        out += [f"Model se ucil POMER cile k `{build['normalize_by']}` a predikce je pomer "
                f"x `{build['normalize_by']}` (04_Train_RSET.py --normalize-by). Vsechny "
                "metriky jsou v sekundach.", ""]

    out += ["## Benchmark", "",
            "Model proti jednoduchym odhadum se stejnymi foldy. Kotva = fyzikalni "
            "odhad AnalyticalRSET; lin. kalibrace = a + b * kotva naucene na trenovacich "
            "foldech. Model ma smysl jen tehdy, kdyz je vyrazne pod kotvou.", ""]
    for target in targets:
        b = bench[bench["target"] == target].copy()
        b["prediktor"] = b["predictor"].map(PREDICTOR_LABEL)
        b["split"] = b["split"].map({"cv": "CV", "holdout": "drzene"})
        t = b[["prediktor", "split", "n", "r2", "mae_s", "rmse_s", "mape_pct",
               "p90_ape_pct", "bias_s", "under10_pct"]].rename(columns={
                   "r2": "R2", "mae_s": "MAE [s]", "rmse_s": "RMSE [s]", "mape_pct": "MAPE [%]",
                   "p90_ape_pct": "p90 APE [%]", "bias_s": "bias [s]",
                   "under10_pct": f"podhodn. >{UNDER_PCT:.0f} % [%]"})
        out += [f"### {target}", "", md_table(t), ""]
        se = bench[(bench["target"] == target) & bench["noise_se_median_s"].notna()]
        mae = b[(b["predictor"] == "model") & (b["split"] == "CV")]["mae_s"].iloc[0]
        noise = float(se["noise_se_median_s"].median())
        out += [f"Sum simulace: smerodatna chyba prumeru scenare (median) {noise:.1f} s, "
                f"MAE modelu v CV {mae:.1f} s, tj. {mae / noise:.1f}x vic. Chyba je tedy "
                + ("z vetsiny chybou modelu, ne nahodnosti simulace." if mae > 2 * noise
                   else "srovnatelna s nahodnosti simulace - dalsi zlepseni je omezene.")
                + "", ""]
    out += ["![Benchmark](benchmark.png)", "", "![Predikce proti skutecnosti](pred_vs_actual.png)",
            "", "![Rezidua](residuals.png)", ""]

    m = bench[(bench["predictor"] == "model") & (bench["split"] == "cv")
              & (bench["target"] == targets[0])].iloc[0]
    checks = [(c["metric"], c["value"], c["op"], c["threshold"], c["passed"])
              for c in train_mod.evaluate_gates(m.to_dict(), gates)]
    out += [f"## Release gates ({targets[0]}, scenare v CV)", "",
            md_table(pd.DataFrame([{"metrika": c[0], "hodnota": c[1], "pozadavek": f"{c[2]} {c[3]}",
                                    "splneno": "ano" if c[4] else "NE"} for c in checks])),
            "", f"MC podlaha z features_train.yaml: {floor_pct} %; MAPE / podlaha = "
            f"{m['mape_pct'] / floor_pct:.2f}.", ""]

    out += ["## Kde model funguje a kde selhava", "",
            "APE = absolutni chyba v % skutecne hodnoty. Grafy ukazuji median a "
            "mezikvartilove rozpeti chyby po skupinach scenaru; tabulka nize "
            "jsou skupiny s nejvetsi a nejmensi chybou.", ""]
    for target in targets:
        t = by_factor[(by_factor["target"] == target) & (by_factor["n"] >= 10)]
        cols = {"factor": "promenna", "level": "skupina", "n": "n",
                "ape_median": "median APE [%]", "ape_p90": "p90 APE [%]",
                "bias_pct_median": "median chyby [%]", "under10_pct": "podhodn. [%]"}
        worst_b = t.sort_values("ape_median", ascending=False).head(6)[list(cols)].rename(columns=cols)
        best_b = t.sort_values("ape_median").head(6)[list(cols)].rename(columns=cols)
        r = rules[rules["target"] == target]
        r = r[["rule", "n", "ape_mean", "ape_median", "bias_pct_median", "under10_pct"]].rename(
            columns={"rule": "oblast (strom hloubky 3)", "ape_mean": "prumer APE [%]",
                     "ape_median": "median APE [%]", "bias_pct_median": "median chyby [%]",
                     "under10_pct": "podhodn. [%]"})
        w = worst[worst["Target"] == target].head(10)
        out += [f"### {target}", "", "Nejhorsi skupiny:", "", md_table(worst_b, "{:.1f}"), "",
                "Nejlepsi skupiny:", "", md_table(best_b, "{:.1f}"), "",
                "Oblasti vstupniho prostoru podle chyby (rozhodovaci strom na APE; "
                "nahore nejhorsi):", "", md_table(r, "{:.1f}"), "",
                "10 nejhorsich scenaru (vse v `worst_scenarios.csv`):", "",
                md_table(w, "{:.1f}"), "",
                f"![Chyba podle typu scenare](error_by_factor_{target}.png)", ""]
    out += ["## Dulezitost vstupu", "", "![Dulezitost](importance.png)", "",
            "Gain z XGBoost; kotva AnalyticalRSET muze vypadat marginalizovane, protoze "
            "ji model sklada z konstituentnich features (CLAUDE.md).", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="slozka vysledku 04_Train_RSET.py; vychozi nejnovejsi "
                             "trenink sady --dataset")
    parser.add_argument("--dataset", default=None,
                        help="trenovaci sada ('v3+v4'); vychozi default_campaigns")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    build = yaml.safe_load(BUILD_YAML.read_text(encoding="utf-8"))
    hp = yaml.safe_load((CONFIG_DIR / "train_rset.yaml").read_text(encoding="utf-8"))
    run = args.run
    if run is None:
        dataset = args.dataset or "+".join(build["default_campaigns"])
        run = latest_run(dataset)
        if run is None:
            logger.error("Pro sadu %s neni zadny trenink", dataset)
            return 1
    run = Path(run)
    dataset = yaml.safe_load((run / "metrics.yaml").read_text(encoding="utf-8"))["dataset"]
    data_dir = REPO_ROOT / build["output_dir"] / dataset

    pred, ctx = load(run, data_dir)
    targets = ctx["targets"]
    attrs, metrics = ctx["attrs"], ctx["metrics"]
    features = metrics["features"]

    pred = baselines(pred)
    pred = pred.merge(attrs.drop(columns=[c for c in ("Group", "Split", "CountWagons",
                                                      "PreEvacVariant", "Fold")
                                          if c in attrs.columns]), on=KEY, how="left")
    pred["model"] = pred["pred"]
    pred["err_pct"] = 100.0 * pred["err"] / pred["actual"]
    pred["ape"] = pred["err_pct"].abs()
    sd = pd.Series([r[f"{r['Target']}_sd"] for _, r in pred.iterrows()], index=pred.index)
    pred["NoiseCV"] = 100.0 * sd / pred["actual"]
    noise_se = sd / np.sqrt(pred["runs"])
    logger.info("Scenarios with predictions: %d (CV %d, holdout %d) per target",
                int((pred["Target"] == targets[0]).sum()),
                int(((pred["Target"] == targets[0]) & (pred["Split"] == "cv")).sum()),
                int(((pred["Target"] == targets[0]) & (pred["Split"] == "holdout")).sum()))

    add_candidates(pred)
    bench = benchmark(pred, noise_se)
    for _, r in bench[bench["predictor"].isin(["model", "anchor_linear"])].iterrows():
        logger.info("%-8s %-8s %-14s R2 %.3f  MAE %6.1f s  MAPE %5.2f %%  under10 %4.1f %%",
                    r["target"], r["split"], r["predictor"], r["r2"], r["mae_s"],
                    r["mape_pct"], r["under10_pct"])

    factors = [f for f in FACTORS if f in pred.columns]
    by_factor = error_by_factor(pred, factors)
    rules = pd.concat([failure_rules(pred, [f for f in features if f in pred.columns], t)
                       for t in targets], ignore_index=True)
    worst_cols = ["Target", "Campaign", "Scenario", "Split", "actual", "model", "err",
                  "err_pct", "anchor", "CountWagons", "LoadFactorRealised",
                  "CountExitsAvailable", "DistToStation", "PopulationMix", "NoiseCV"]
    worst = (pred.sort_values("ape", ascending=False)[[c for c in worst_cols if c in pred.columns]]
             .groupby("Target", group_keys=False).head(30))
    for t in targets:
        logger.info("%s, nejhorsi oblast: %s", t,
                    rules[rules["target"] == t].iloc[0][["rule", "n", "ape_mean"]].to_dict())

    if args.dry_run:
        logger.info("Dry run: nic nezapsano.")
        return 0

    out = run / "diagnostics"
    out.mkdir(exist_ok=True)
    bench.to_csv(out / "benchmark.csv", index=False, float_format="%.4f")
    by_factor.to_csv(out / "error_by_factor.csv", index=False, float_format="%.3f")
    rules.to_csv(out / "failure_rules.csv", index=False, float_format="%.3f")
    worst.to_csv(out / "worst_scenarios.csv", index=False, float_format="%.2f")

    _style()
    plot_benchmark(bench, targets, out)
    plot_pred_vs_actual(pred, targets, out)
    plot_residuals(pred, targets, out)
    for t in targets:
        overall = float(pred.loc[pred["Target"] == t, "ape"].median())
        plot_error_by_factor(by_factor, t, overall, out)
    keys = [k for k, v in dv.FEATURE_SPEC["targets"].items() if v.get("column") in targets]
    keys = sorted(keys, key=lambda k: targets.index(dv.FEATURE_SPEC["targets"][k]["column"]))
    plot_importance(run, keys, targets, out)

    floor = float(dv.FEATURE_SPEC["targets"]["rset"]["mc_floor_pct"])
    text = report(run, bench, by_factor, rules, worst, pred, targets, hp["release_gates"],
                  floor, {"dataset": dataset, "normalize_by": metrics.get("normalize_by")})
    (out / "report.md").write_text(text, encoding="utf-8")
    logger.info("Zapsano %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
