"""Exploratory analysis of the data that 03_Build_Training_Data.py trains on.

Runs after tools/check_dataset.py, on the campaigns named in
build_training.yaml:

    python 01_code/tools/eda_dataset.py --campaigns v3,v4

The frame is prepared exactly as in 03_Build (load_campaign, drop_flagged,
RunValid, derived features, hard filters), so the numbers describe what the
model will see, not the raw campaign.

Unit of analysis is the SCENARIO, not the run. Scenario inputs are constant
over the 30 runs of a scenario, so run-level correlations would count every
scenario 30 times and their p-values and intervals would be meaningless
(pseudo-replication). Every variable is therefore reduced to its scenario
mean over valid runs first; n is the number of scenarios.

Choice of coefficient, by the type of the variable:

    continuous, discrete, binary   Spearman rho. The targets are right-skewed
                        and the dependence on geometry is monotone but not
                        linear (queueing), so Pearson r would understate it;
                        ranks also make the result immune to the lognormal
                        tails. With a binary variable rho is the rank form of
                        the point-biserial coefficient. The interval is
                        Fisher z with the Bonett-Wright standard error.
                        Kendall tau-b is listed next to it for variables with
                        many ties (counts), Pearson r to show where the
                        relation is close to linear (|r| ~ |rho|) or not.
    nominal             Kruskal-Wallis H and the effect size
                        sqrt(epsilon^2), epsilon^2 = H / (n - 1): the share
                        of rank variance between levels, on the same 0..1
                        scale as |rho| but without a sign.

p-values are adjusted over all tests of one target by Benjamini-Hochberg.

For variables that change from run to run (realised statistics) rho_within
is the Spearman correlation of the deviations from the scenario mean: it
says whether the Monte Carlo noise of the target follows that variable,
which the scenario-level coefficient cannot show.

Output in 04_results/eda/<tag>/:

    summary.md              start here: data volume per preparation step,
                            target distributions, strongest links
    describe.csv            descriptive statistics, one row per variable
    corr_targets.csv        every variable against every target
    corr_features.csv       Spearman matrix among the numeric variables
    corr_pairs_high.csv     pairs above --corr-threshold
    dist_targets.png, dist_features_NN.png, corr_targets.png,
    scatter_top.png, corr_features.png
"""
from __future__ import annotations

import importlib
import logging
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "01_code"))

import data_validation as dv  # noqa: E402
from logging_setup import (CONFIG_DIR, base_parser, log_run_header,  # noqa: E402
                           resolve_paths, setup_logging)

build_mod = importlib.import_module("03_Build_Training_Data")

logger = logging.getLogger(__name__)

SCRIPT = "tools/eda_dataset.py"

#: One row of the analysis.
SCENARIO_KEY = ["Campaign", "Scenario"]

#: Nominal columns that are metadata in training but worth reading against
#: the targets (build_training.yaml encode_categorical).
NOMINAL_META = ["PreEvacVariant", "PopulationMix"]

#: A numeric variable with at most this many distinct integer values is
#: reported as discrete (histogram per value, ties expected).
DISCRETE_MAX_LEVELS = 20

# Plot style: one hue for magnitude, two hues around a neutral for sign.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
DIVERGING = LinearSegmentedColormap.from_list("sign", [ORANGE, "#f0efec", BLUE])

_SUBSCRIPT = re.compile(r"^(.+?)(max|min|mean|std)$")


def label(name: str) -> str:
    """Column name with its statistic suffix as a mathtext subscript."""
    m = _SUBSCRIPT.match(name)
    return f"{m.group(1)}$_{{{m.group(2)}}}$" if m else name


# ----------------------------------------------------------------------
# Frame
# ----------------------------------------------------------------------


def _count(df: pd.DataFrame, step: str, flow: list[dict]) -> None:
    """Record runs and scenarios per campaign after one preparation step."""
    for camp, g in df.groupby("Campaign", sort=False):
        flow.append({"step": step, "Campaign": camp, "runs": len(g),
                     "scenarios": g["Scenario"].nunique()})


def load_frame(names: list[str], build: dict, campaign_cfg: dict,
               keep_flagged: bool, exclude_holdout: bool
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run-level frame prepared the way 03_Build prepares it.

    Returns the frame and the data flow: runs and scenarios per campaign
    after every step, so the summary can say where data were lost.
    """
    bounds = build_mod.variant_bounds_from(campaign_cfg)
    filter_on = build["scenario_filter"]["drop_flagged"] and not keep_flagged
    frames, flow = [], []
    for n in names:
        spec = build["campaigns"][n]
        raw = build_mod.load_campaign(n, spec, bounds)
        _count(raw, "dataset", flow)
        part, _ = build_mod.drop_flagged(raw, n, spec, filter_on)
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    _count(df, "flagged scenarios dropped" if filter_on else "no scenario filter", flow)
    logger.info("Stacked: %d rows, %d scenarios", len(df),
                len(df.groupby(SCENARIO_KEY)))

    before = len(df)
    df = df[df["RunValid"]].reset_index(drop=True)
    _count(df, "RunValid (stuck runs dropped)", flow)
    logger.info("RunValid filter: %d -> %d rows", before, len(df))

    build_mod.add_derived_features(df)

    before = len(df)
    df, _ = dv.apply_training_hard_filters(df)
    _count(df, "hard filters", flow)
    logger.info("Hard filters: %d -> %d rows", before, len(df))

    if exclude_holdout:
        wagons = campaign_cfg["run"]["validation_wagon_counts"]
        before = len(df)
        df = df[~df["CountWagons"].isin(wagons)].reset_index(drop=True)
        _count(df, f"held-out wagons {wagons} dropped", flow)
        logger.info("Held-out wagon counts %s removed: %d -> %d rows",
                    wagons, before, len(df))
    return df, pd.DataFrame(flow)


def variable_table(df: pd.DataFrame, targets: list[str], build: dict) -> pd.DataFrame:
    """Variables to analyse: YAML features present in the frame, plus targets."""
    exclude = build["features"]["exclude"]
    varies = df.groupby(SCENARIO_KEY).nunique(dropna=False).max() > 1
    rows, missing = [], []
    for item in dv._iter_feature_defs(dv.FEATURE_SPEC):
        name = item["name"]
        if name in targets:
            continue
        if name not in df.columns:
            missing.append(name)
            continue
        rng = item.get("range") or (None, None)
        rows.append({"variable": name, "role": "feature",
                     "kind": item.get("kind", ""), "unit": item.get("unit", ""),
                     "range_min": rng[0], "range_max": rng[1],
                     "not_model_input": exclude.get(name, "")})
    for name in NOMINAL_META:
        if name in df.columns and name not in {r["variable"] for r in rows}:
            rows.append({"variable": name, "role": "feature", "kind": "categorical",
                         "unit": "", "range_min": None, "range_max": None,
                         "not_model_input": "metadata, not encoded"})
    for name in targets:
        rows.append({"variable": name, "role": "target", "kind": "target",
                     "unit": "s", "range_min": None, "range_max": None,
                     "not_model_input": ""})
    table = pd.DataFrame(rows)
    table["level"] = table["variable"].map(
        lambda v: "run" if bool(varies.get(v, False)) else "scenario")
    numeric = table["variable"].map(lambda v: pd.api.types.is_numeric_dtype(df[v]))
    table["nominal"] = (table["kind"] == "categorical") | ~numeric
    logger.info("Variables: %d features (%d nominal), %d targets; %d YAML features "
                "not in the frame: %s", int((table["role"] == "feature").sum()),
                int(table["nominal"].sum()), len(targets), len(missing),
                ", ".join(missing))
    return table


def scenario_frame(df: pd.DataFrame, variables: pd.DataFrame) -> pd.DataFrame:
    """One row per scenario: mean of numeric variables, first of nominal ones."""
    how = {r["variable"]: ("first" if r["nominal"] else "mean")
           for _, r in variables.iterrows()}
    scen = df.groupby(SCENARIO_KEY).agg(how)
    scen["Runs"] = df.groupby(SCENARIO_KEY).size()
    logger.info("Scenario frame: %d scenarios from %d runs (runs per scenario "
                "%d-%d)", len(scen), len(df), scen["Runs"].min(), scen["Runs"].max())
    return scen


def value_type(s: pd.Series) -> str:
    s = s.dropna()
    n = s.nunique()
    if n <= 1:
        return "constant"
    if n == 2:
        return "binary"
    if n <= DISCRETE_MAX_LEVELS and np.allclose(s, s.round()):
        return "discrete"
    return "continuous"


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------


def describe(df: pd.DataFrame, scen: pd.DataFrame,
             variables: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics on the scenario level."""
    rows = []
    for _, v in variables.iterrows():
        name = v["variable"]
        s = scen[name]
        row = {"variable": name, "role": v["role"], "kind": v["kind"],
               "unit": v["unit"], "level": v["level"],
               "n": int(s.notna().sum()), "missing": int(s.isna().sum()),
               "unique": int(s.nunique())}
        if v["nominal"]:
            counts = s.value_counts()
            row.update({"type": "nominal" if len(counts) > 1 else "constant",
                        "mode": counts.index[0],
                        "mode_share": round(counts.iloc[0] / counts.sum(), 4)})
            rows.append(row)
            continue
        x = s.dropna().astype(float)
        row["type"] = value_type(x)
        q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        row.update({"mean": x.mean(), "sd": x.std(), "min": x.min(),
                    "p05": q[0.05], "q1": q[0.25], "median": q[0.5],
                    "q3": q[0.75], "p95": q[0.95], "max": x.max(),
                    "iqr": q[0.75] - q[0.25],
                    "cv_pct": 100.0 * x.std() / abs(x.mean()) if x.mean() else np.nan})
        if row["type"] != "constant":
            row["skew"] = stats.skew(x, bias=False)
            row["kurtosis_excess"] = stats.kurtosis(x, bias=False)
            if row["type"] == "continuous" and 3 <= len(x) <= 5000:
                w, p = stats.shapiro(x)
                row.update({"shapiro_W": w, "shapiro_p": p})
        if v["level"] == "run":
            # Run-to-run spread inside a scenario: the Monte Carlo noise.
            g = df.groupby(SCENARIO_KEY)[name]
            cv = 100.0 * g.std() / g.mean().abs().replace(0, np.nan)
            row["cv_within_median_pct"] = cv.median()
        if v["range_min"] is not None:
            row.update({"range_min": v["range_min"], "range_max": v["range_max"],
                        "outside_range": int(((x < v["range_min"])
                                              | (x > v["range_max"])).sum()),
                        # How much of the declared domain the data cover.
                        "range_coverage_pct": 100.0 * (x.max() - x.min())
                        / (v["range_max"] - v["range_min"])
                        if v["range_max"] > v["range_min"] else np.nan})
        row["not_model_input"] = v["not_model_input"]
        rows.append(row)
    return pd.DataFrame(rows)


def fdr_bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN."""
    out = pd.Series(np.nan, index=p.index)
    ok = p.dropna().sort_values()
    m = len(ok)
    if m:
        adj = ok.to_numpy() * m / np.arange(1, m + 1)
        out[ok.index] = np.minimum(np.minimum.accumulate(adj[::-1])[::-1], 1.0)
    return out


def spearman_ci(rho: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Fisher z interval with the Bonett-Wright standard error."""
    if n < 4 or abs(rho) >= 1.0:
        return (np.nan, np.nan)
    se = np.sqrt((1.0 + rho ** 2 / 2.0) / (n - 3.0))
    z = np.arctanh(rho)
    half = stats.norm.ppf(0.5 + level / 2.0) * se
    return (float(np.tanh(z - half)), float(np.tanh(z + half)))


def correlate_targets(df: pd.DataFrame, scen: pd.DataFrame, variables: pd.DataFrame,
                      types: dict[str, str], targets: list[str]) -> pd.DataFrame:
    """Every non-constant variable against every target."""
    centred = None
    rows = []
    for target in targets:
        for _, v in variables[variables["role"] == "feature"].iterrows():
            name, kind = v["variable"], types[v["variable"]]
            if kind == "constant":
                continue
            pair = scen[[name, target]].dropna()
            n = len(pair)
            row = {"target": target, "variable": name, "type": kind,
                   "level": v["level"], "n": n,
                   "not_model_input": v["not_model_input"]}
            if kind == "nominal":
                groups = [g[target].to_numpy() for _, g in pair.groupby(name)
                          if len(g) > 1]
                if len(groups) < 2:
                    continue
                h, p = stats.kruskal(*groups)
                row.update({"method": "kruskal_epsilon",
                            "coef": float(np.sqrt(min(max(h / (n - 1), 0.0), 1.0))),
                            "p": p})
            else:
                x, y = pair[name].to_numpy(float), pair[target].to_numpy(float)
                rho, p = stats.spearmanr(x, y)
                lo, hi = spearman_ci(rho, n)
                row.update({"method": "spearman", "coef": rho, "ci_lo": lo,
                            "ci_hi": hi, "p": p,
                            "kendall_tau_b": stats.kendalltau(x, y).statistic,
                            "pearson_r": stats.pearsonr(x, y).statistic})
                if v["level"] == "run":
                    if centred is None:
                        num = [c for c in variables.loc[~variables["nominal"],
                                                        "variable"]]
                        centred = df[num] - df.groupby(SCENARIO_KEY)[num].transform("mean")
                    w = centred[[name, target]].dropna()
                    row["rho_within"] = stats.spearmanr(w[name], w[target]).statistic
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_fdr"] = out.groupby("target")["p"].transform(fdr_bh)
    out["abs_coef"] = out["coef"].abs()
    out = out.sort_values(["target", "abs_coef"], ascending=[True, False])
    cols = ["target", "variable", "type", "level", "method", "n", "coef", "ci_lo",
            "ci_hi", "p", "p_fdr", "kendall_tau_b", "pearson_r", "rho_within",
            "not_model_input"]
    return out.reindex(columns=cols).reset_index(drop=True)


def correlate_features(scen: pd.DataFrame, numeric: list[str],
                       threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman matrix among numeric variables and the pairs above threshold."""
    corr = scen[numeric].corr(method="spearman")
    pairs = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1:]:
            if abs(corr.at[a, b]) > threshold:
                pairs.append({"a": a, "b": b, "rho": corr.at[a, b]})
    pairs = pd.DataFrame(pairs, columns=["a", "b", "rho"])
    pairs = pairs.reindex(pairs["rho"].abs().sort_values(ascending=False).index)
    return corr, pairs


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
        "axes.titlesize": 9.5, "axes.titleweight": "bold", "figure.dpi": 110,
        "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def _hist(ax, x: pd.Series, kind: str, unit: str, name: str) -> None:
    x = x.dropna().astype(float)
    if kind in ("discrete", "binary"):
        counts = x.value_counts().sort_index()
        step = np.diff(counts.index).min() if len(counts) > 1 else 1.0
        ax.bar(counts.index, counts.to_numpy(), width=0.8 * step, color=BLUE,
               edgecolor=SURFACE, linewidth=0.8)
    else:
        ax.hist(x, bins=30, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
        ax.axvline(x.median(), color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.grid(axis="x", visible=False)
    ax.set_title(label(name), loc="left")
    ax.set_xlabel(f"[{unit}]" if unit else "")
    if kind == "continuous":
        # Above the plot area, so it never sits on the bars.
        ax.set_title(f"med {x.median():.3g}, skew {stats.skew(x):+.2f}",
                     loc="right", fontsize=7.5, fontweight="normal", color=INK_2)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))


def plot_distributions(scen: pd.DataFrame, variables: pd.DataFrame,
                       types: dict[str, str], out_dir: Path, per_page: int = 20) -> None:
    targets = variables[variables["role"] == "target"]
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 3.2),
                             squeeze=False)
    for ax, (_, v) in zip(axes[0], targets.iterrows()):
        _hist(ax, scen[v["variable"]], types[v["variable"]], v["unit"], v["variable"])
        ax.set_ylabel("scenarios")
    fig.suptitle(f"Targets, scenario means (n = {len(scen)}); dashed = median",
                 x=0.01, ha="left", fontsize=10)
    fig.savefig(out_dir / "dist_targets.png")
    plt.close(fig)

    feats = variables[(variables["role"] == "feature") & ~variables["nominal"]]
    feats = feats[feats["variable"].map(lambda n: types[n] != "constant")]
    ncols = 4
    for page, start in enumerate(range(0, len(feats), per_page), 1):
        chunk = feats.iloc[start:start + per_page]
        nrows = int(np.ceil(len(chunk) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.6 * nrows),
                                 squeeze=False)
        for ax, (_, v) in zip(axes.ravel(), chunk.iterrows()):
            _hist(ax, scen[v["variable"]], types[v["variable"]], v["unit"],
                  v["variable"])
        for ax in axes.ravel()[len(chunk):]:
            ax.set_visible(False)
        fig.suptitle(f"Feature distributions, scenario level (n = {len(scen)}), "
                     f"page {page}", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"dist_features_{page:02d}.png")
        plt.close(fig)


def model_inputs(corr: pd.DataFrame) -> pd.DataFrame:
    """Numeric rows that may enter the model.

    Variables excluded in build_training.yaml stay in corr_targets.csv but
    not in the figures: CongestionPenalty is computed from RSET, so its
    correlation with RSET is not a finding.
    """
    return corr[(corr["method"] == "spearman") & (corr["not_model_input"] == "")]


def plot_target_correlations(corr: pd.DataFrame, targets: list[str],
                             out_dir: Path) -> None:
    num = model_inputs(corr)
    order = (num[num["target"] == targets[0]].sort_values("coef")["variable"].tolist())
    fig, axes = plt.subplots(1, len(targets), sharey=True, squeeze=False,
                             figsize=(4.4 * len(targets) + 1.6, 0.21 * len(order) + 1.4))
    y = np.arange(len(order))
    for ax, target in zip(axes[0], targets):
        part = num[num["target"] == target].set_index("variable").reindex(order)
        colors = np.where(part["coef"] >= 0, BLUE, ORANGE)
        ax.barh(y, part["coef"], height=0.62, color=colors)
        ax.hlines(y, part["ci_lo"], part["ci_hi"], color=INK, linewidth=0.9)
        ax.axvline(0, color=AXIS, linewidth=1.0)
        ax.set_xlim(-1, 1)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{label(target)}", loc="left")
        ax.set_xlabel("Spearman rho (line = 95 % CI)")
    axes[0][0].set_yticks(y, [label(v) for v in order], fontsize=7.5)
    axes[0][0].set_ylim(-0.7, len(order) - 0.3)
    fig.suptitle("Correlation with the targets, scenario level; blue positive, "
                 "orange negative", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "corr_targets.png")
    plt.close(fig)


def plot_top_scatter(scen: pd.DataFrame, corr: pd.DataFrame, target: str,
                     out_dir: Path, top: int = 12) -> None:
    part = model_inputs(corr)
    part = part[part["target"] == target].head(top)
    ncols = 4
    nrows = int(np.ceil(len(part) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows),
                             squeeze=False, sharey=True)
    for ax, (_, r) in zip(axes.ravel(), part.iterrows()):
        ax.scatter(scen[r["variable"]], scen[target], s=9, color=BLUE, alpha=0.45,
                   linewidths=0)
        ax.set_title(f"{label(r['variable'])}   rho {r['coef']:+.2f}", loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{label(target)} [s]")
    for ax in axes.ravel()[len(part):]:
        ax.set_visible(False)
    fig.suptitle(f"{len(part)} variables with the largest |rho| against {target}, "
                 "one dot per scenario", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "scatter_top.png")
    plt.close(fig)


def plot_feature_matrix(corr: pd.DataFrame, out_dir: Path) -> None:
    filled = corr.fillna(0.0)
    order = leaves_list(linkage(filled.to_numpy(), method="average"))
    m = filled.iloc[order, order]
    side = max(6.0, 0.2 * len(m))
    fig, ax = plt.subplots(figsize=(side + 1.2, side))
    im = ax.imshow(m.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(m)), [label(c) for c in m.columns], rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(m)), [label(c) for c in m.index], fontsize=6.5)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Spearman rho")
    ax.set_title("Correlation among variables, scenario level, clustered order",
                 loc="left")
    fig.savefig(out_dir / "corr_features.png")
    plt.close(fig)


# ----------------------------------------------------------------------
# Summary report
# ----------------------------------------------------------------------


def _md_table(frame: pd.DataFrame, fmt: str = "{:,.1f}") -> str:
    """Markdown table without the optional tabulate dependency."""
    def cell(x) -> str:
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else fmt.format(x).replace(",", " ")
        if isinstance(x, (int, np.integer)):
            return f"{x:,}".replace(",", " ")
        return str(x)
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" if i == 0 else "---:"
                          for i in range(len(frame.columns))) + "|"
    body = ["| " + " | ".join(cell(x) for x in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def _stats(x: pd.Series) -> dict:
    x = x.dropna().astype(float)
    q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": len(x), "prumer": x.mean(), "sd": x.std(), "min": x.min(),
            "p05": q[0.05], "Q1": q[0.25], "median": q[0.5], "Q3": q[0.75],
            "p95": q[0.95], "max": x.max(), "sikmost": stats.skew(x, bias=False),
            "spicatost": stats.kurtosis(x, bias=False)}


def flow_table(flow: pd.DataFrame) -> pd.DataFrame:
    """Steps x campaigns, cells 'runs (scenarios)', plus a total column."""
    steps = list(dict.fromkeys(flow["step"]))
    camps = list(dict.fromkeys(flow["Campaign"]))
    rows = []
    for step in steps:
        part = flow[flow["step"] == step].set_index("Campaign")
        row = {"krok": step}
        for c in camps:
            row[c] = (f"{part.at[c, 'runs']:,} ({part.at[c, 'scenarios']})".replace(",", " ")
                      if c in part.index else "-")
        row["celkem"] = (f"{part['runs'].sum():,} ({part['scenarios'].sum()})"
                         .replace(",", " "))
        rows.append(row)
    return pd.DataFrame(rows)


def summary_markdown(names: list[str], flow: pd.DataFrame, df: pd.DataFrame,
                     scen: pd.DataFrame, corr: pd.DataFrame, targets: list[str],
                     n_pairs: int, threshold: float, keep_flagged: bool,
                     plots: bool) -> str:
    """Human-readable summary: data volume, target distributions, top links."""
    out = [f"# EDA - kampane {', '.join(names)}", ""]
    if keep_flagged:
        out += ["**Bez filtru scenaru:** scenare oznacene kontrolou simulaci "
                "(check_campaign) v datech zustaly.", ""]

    out += ["## Objem dat", "",
            f"- kampane: {len(names)} ({', '.join(names)})",
            f"- scenare: **{len(scen)}**",
            f"- simulace (platne behy): **{len(df):,}**".replace(",", " ")]
    runs = scen["Runs"].value_counts().sort_index(ascending=False)
    out.append("- behu na scenar: " + ", ".join(
        f"{k} behu u {v} scenaru" for k, v in runs.items()))
    out += ["", "Pocty behu (scenaru) po jednotlivych krocich pripravy:", "",
            _md_table(flow_table(flow)), ""]

    out += ["## Zavisle promenne", "",
            "Na urovni scenare je hodnota prumer pres jeho platne behy (n = pocet "
            "scenaru); na urovni behu je kazda simulace zvlast. Rozptyl mezi behy "
            "tehoz scenare je nahodnost simulace (Monte Carlo), ne vliv vstupu.", ""]
    rows = []
    for t in targets:
        rows.append({"promenna": f"{t} - scenare", **_stats(scen[t])})
        rows.append({"promenna": f"{t} - behy", **_stats(df[t])})
    table = pd.DataFrame(rows)
    out += [_md_table(table.drop(columns=["sikmost", "spicatost"])), "",
            _md_table(table[["promenna", "sikmost", "spicatost"]], "{:+.2f}"), "",
            "Hodnoty v sekundach. Sikmost > 0 = dlouhy pravy chvost (par scenaru "
            "s vyrazne delsi evakuaci); spicatost je nadbytecna (0 = normalni "
            "rozdeleni).", ""]

    rows = []
    for t in targets:
        g = df.groupby(SCENARIO_KEY)[t]
        sd = g.std()
        cv = 100.0 * sd / g.mean()
        w, p = stats.shapiro(scen[t].dropna()) if len(scen) >= 3 else (np.nan, np.nan)
        rows.append({"promenna": t, "sd uvnitr scenare - median [s]": sd.median(),
                     "CV uvnitr scenare - median [%]": cv.median(),
                     "CV uvnitr scenare - max [%]": cv.max(),
                     "Shapiro-Wilk W (scenare)": w,
                     "normalita": "ne" if p < 0.05 else "nezamitnuta"})
    out += ["Variabilita mezi behy a tvar rozdeleni:", "",
            _md_table(pd.DataFrame(rows), "{:.2f}"), ""]
    if plots:
        out += ["![Rozdeleni zavislych promennych](dist_targets.png)", ""]

    out += ["## Nejsilnejsi vazby na zavisle promenne", "",
            "Spearmanovo rho na urovni scenaru s 95% intervalem spolehlivosti; "
            "jen promenne, ktere mohou jit do modelu. Uplna tabulka vcetne "
            "Kendallova tau-b, Pearsonova r a p-hodnot po korekci FDR je "
            "v `corr_targets.csv`.", ""]
    inputs = model_inputs(corr)
    for t in targets:
        top = inputs[inputs["target"] == t].head(10)
        top = pd.DataFrame({"promenna": top["variable"], "rho": top["coef"],
                            "95% IS od": top["ci_lo"], "95% IS do": top["ci_hi"],
                            "Pearson r": top["pearson_r"]})
        out += [f"### {t}", "", _md_table(top, "{:+.2f}"), ""]
    if plots:
        out += ["![Korelace se zavislymi promennymi](corr_targets.png)", "",
                "![Nejsilnejsi vazby](scatter_top.png)", ""]

    out += ["## Dalsi vystupy v teto slozce", "",
            "- `describe.csv` - popisna statistika vsech promennych (uroven scenaru)",
            "- `corr_targets.csv` - vsechny promenne proti zavislym promennym",
            f"- `corr_pairs_high.csv` - {n_pairs} paru promennych s |rho| > {threshold:.2f} "
            "(kandidati na vyrazeni pro kolinearitu)",
            "- `corr_features.csv`, `corr_features.png` - korelacni matice vstupu",
            "- `dist_features_NN.png` - rozdeleni vstupnich promennych", ""]
    return "\n".join(out)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--campaigns", default=None,
                        help="kampane z build_training.yaml oddelene carkou "
                             "(napr. 'v3,v4'); vychozi default_campaigns")
    parser.add_argument("--targets", default=None,
                        help="zavisle promenne oddelene carkou; vychozi cile se "
                             "sloupcem z features_train.yaml (RSET, TimeQ90)")
    parser.add_argument("--keep-flagged", action="store_true",
                        help="nevyrazovat scenare oznacene check_campaign")
    parser.add_argument("--exclude-holdout", action="store_true",
                        help="vynechat held-out soupravy (validation_wagon_counts), "
                             "aby vyber features nevidel validacni data")
    parser.add_argument("--corr-threshold", type=float,
                        default=build_mod.build_parser().get_default("corr_threshold"),
                        help="|rho| paru promennych, nad kterym jde par do "
                             "corr_pairs_high.csv; vychozi jako v 03_Build")
    parser.add_argument("--no-plots", action="store_true", help="jen tabulky")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    build = yaml.safe_load(build_mod.BUILD_YAML.read_text(encoding="utf-8"))
    campaign_cfg = yaml.safe_load((CONFIG_DIR / "campaign.yaml").read_text(encoding="utf-8"))
    names = args.campaigns.split(",") if args.campaigns else build["default_campaigns"]
    targets = (args.targets.split(",") if args.targets else
               [t["column"] for t in dv.FEATURE_SPEC["targets"].values() if "column" in t])

    df, flow = load_frame(names, build, campaign_cfg, args.keep_flagged,
                          args.exclude_holdout)
    absent = [t for t in targets if t not in df.columns]
    if absent:
        logger.error("Cile %s v datasetu nejsou", absent)
        return 1

    variables = variable_table(df, targets, build)
    scen = scenario_frame(df, variables)
    types = {v["variable"]: ("nominal" if v["nominal"] and scen[v["variable"]].nunique() > 1
                             else "constant" if v["nominal"]
                             else value_type(scen[v["variable"]]))
             for _, v in variables.iterrows()}
    counts = pd.Series(types).value_counts()
    logger.info("Typy promennych: %s", ", ".join(f"{k} {n}" for k, n in counts.items()))
    logger.info("  konstantni: %s",
                ", ".join(k for k, t in types.items() if t == "constant"))

    desc = describe(df, scen, variables)
    corr = correlate_targets(df, scen, variables, types, targets)
    numeric = [v for v, t in types.items() if t not in ("constant", "nominal")]
    matrix, pairs = correlate_features(scen, numeric, args.corr_threshold)

    for target in targets:
        d = desc.set_index("variable").loc[target]
        logger.info("%s: prumer %.1f, median %.1f, sd %.1f, rozsah %.1f-%.1f s, "
                    "sikmost %+.2f, CV uvnitr scenare median %.1f %%", target,
                    d["mean"], d["median"], d["sd"], d["min"], d["max"], d["skew"],
                    d["cv_within_median_pct"])
        top = corr[corr["target"] == target].head(10)
        logger.info("%s, 10 nejsilnejsich vazeb:\n%s", target,
                    top[["variable", "method", "coef", "ci_lo", "ci_hi", "p_fdr",
                         "pearson_r"]].to_string(index=False,
                                                 float_format=lambda x: f"{x:.3f}"))
    logger.info("Pary promennych s |rho| > %.2f: %d", args.corr_threshold, len(pairs))
    outside = desc[desc.get("outside_range", pd.Series(dtype=float)).fillna(0) > 0]
    for _, r in outside.iterrows():
        logger.warning("%s: %d scenaru mimo deklarovany rozsah [%s; %s]",
                       r["variable"], int(r["outside_range"]), r["range_min"],
                       r["range_max"])

    summary = summary_markdown(names, flow, df, scen, corr, targets, len(pairs),
                               args.corr_threshold, args.keep_flagged,
                               not args.no_plots)
    if args.dry_run:
        logger.info("Dry run: nic nezapsano.")
        return 0

    out_dir = paths["results"] / "eda" / "+".join(names)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    desc.to_csv(out_dir / "describe.csv", index=False, float_format="%.6g")
    corr.to_csv(out_dir / "corr_targets.csv", index=False, float_format="%.6g")
    matrix.to_csv(out_dir / "corr_features.csv", float_format="%.4f")
    pairs.to_csv(out_dir / "corr_pairs_high.csv", index=False, float_format="%.4f")
    if not args.no_plots:
        _style()
        plot_distributions(scen, variables, types, out_dir)
        plot_target_correlations(corr, targets, out_dir)
        plot_top_scatter(scen, corr, targets[0], out_dir)
        plot_feature_matrix(matrix, out_dir)
    logger.info("Zapsano %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
