import pandas as pd
import pickle
from features import apply_evacuation_physics_features
from sklearn.metrics import mean_absolute_error as MAE
from sklearn.metrics import r2_score as r2

SAMPLE_SIZE = 50910

# ============================================================
# 11) Validace na holdout datech (volitelné)
# ============================================================
MODEL_1_OUTPUT_NAME = f"XGBoost_pipeline_final_0_50910_v2_v5"
MODEL_2_OUTPUT_NAME = f"MLP_pipeline_final_0_50910_v2_v5" # ZMĚŇTE POKUD SE SOUBOR JMENUJE JINAK
MODEL_NAME_1 = "XGBoost"
MODEL_NAME_2 = "MLP"
all_dfs = []

for s in range(1):

    df_val = pd.read_excel("D:/02_PAPERS/J-IMP_TUNEL/Validation_data.xlsx")
    df_val = apply_evacuation_physics_features(df_val)
    source = df_val["Source"]

    order = pd.read_excel(f"0_{SAMPLE_SIZE}_v2.xlsx").columns
    df_val = df_val[order]


    df_val["Source"] = source
    print(pd.__version__)
    description = df_val.describe()
    df_val.to_excel("description.xlsx")
    scenario_col = "Scenario"
    exp_col = "RSET"
    source_col = "Source"

    X_val = df_val.drop(["Scenario", "Source", "RSET"], axis=1)

    # Načtení XGBoost
    with open(f"./Final_ML/{MODEL_1_OUTPUT_NAME}.pkl", "rb") as file:
        net1 = pickle.load(file)
    # Načtení MLP
    with open(f"./Final_ML/{MODEL_2_OUTPUT_NAME}.pkl", "rb") as file:
        net2 = pickle.load(file)

    df_val[f"{MODEL_NAME_1}_PRED"] = net1.predict(X_val)

    df_val = df_val.rename(columns = {"WsMin": "WS_min"})
    df_val[f"{MODEL_NAME_2}_PRED"] = net2.predict(X_val)

    all_dfs.append(df_val)

# Spojení všech výsledků do jednoho DataFrame
df_all = pd.concat(all_dfs, ignore_index=True)

# ==========================================
# 2. Transformace dat do "dlouhého" formátu pro Seaborn
# ==========================================
df_melted = df_all.melt(
    id_vars=[scenario_col, source_col, exp_col],
    value_vars=[f"{MODEL_NAME_1}_PRED", f"{MODEL_NAME_2}_PRED"],
    var_name="Model_Col",
    value_name="Predicted_RSET"
)

# Přejmenování zpět na čistá jména modelů pro legendy
model_map = {f"{MODEL_NAME_1}_PRED": MODEL_NAME_1, f"{MODEL_NAME_2}_PRED": MODEL_NAME_2}
df_melted["Model"] = df_melted["Model_Col"].map(model_map)

# Výpočet rozdílů pro Bland-Altman
df_melted["ba_mean"] = (df_melted[exp_col] + df_melted["Predicted_RSET"]) / 2
df_melted["diff"] = df_melted["Predicted_RSET"] - df_melted[exp_col]
df_melted["abs_err"] = df_melted["diff"].abs()

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error

def plot_dual_density_scatter(y_true, y_pred1, y_pred2, anal,
                              model_name1="XGBoost", model_name2="MLP",
                              model_name3="AnalyticalRSET", filename=None):
    plt.style.use('default')
    import matplotlib as mpl
    mpl.rcParams['mathtext.default'] = 'regular'
    # ↑ ŠÍŘKA NAVÝŠENA z (10, 5) na (15, 5) — aby panely nebyly stísněné po vyhrazení místa
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(9, 3.5), sharey=True)
    ax1, ax2, ax3 = axes

    # min/max přes všechny 3 panely (původně chyběl anal)
    min_val = min(np.min(y_true), np.min(y_pred1), np.min(y_pred2), np.min(anal))
    max_val = max(np.max(y_true), np.max(y_pred1), np.max(y_pred2), np.max(anal))
    margin = (max_val - min_val) * 0.05
    lims = [min_val - margin, max_val + margin]

    hb1 = ax1.hexbin(y_true, y_pred1, gridsize=30, cmap='viridis', mincnt=1, edgecolors='none', alpha=0.9)
    hb2 = ax2.hexbin(y_true, y_pred2, gridsize=30, cmap='viridis', mincnt=1, edgecolors='none', alpha=0.9)
    hb3 = ax3.hexbin(y_true, anal,   gridsize=30, cmap='viridis', mincnt=1, edgecolors='none', alpha=0.9)

    vmax = max(hb1.get_array().max(), hb2.get_array().max(), hb3.get_array().max())
    for hb in (hb1, hb2, hb3):
        hb.set_clim(vmin=1, vmax=vmax)

    # === Formátování panelů (původní smyčka beze změny) ===
    for ax, y_pred, name in zip([ax1, ax2, ax3], [y_pred1, y_pred2, anal],
                                [model_name1, model_name2, model_name3]):
        ax.plot(lims, lims, color='red', linestyle='--', linewidth=1.2,
                label="Ideal fit (y = x)")
        ax.legend(loc='lower right', framealpha=0.8)
        r2  = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        ax.text(0.05, 0.95, f'$R^2$ = {r2:.3f}\nMAE = {mae:.1f} s',
                transform=ax.transAxes, fontsize=10, va='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                          alpha=0.8, edgecolor='gray'))
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Simulated RSET [s]', fontsize=11)
        ax.set_title(name, fontsize=12, pad=10)
        ax.grid(True, linestyle='--', alpha=0.4)

    ax1.set_ylabel('Predicted RSET [s]', fontsize=11)

    # ★ KLÍČOVÁ ČÁST — colorbar v dedikovaných figure-level axes ★
    # Krok 1: rezervuj místo na pravé straně FIGURY
    fig.subplots_adjust(left=0.06, right=0.88, wspace=0.05)

    # Krok 2: vlož colorbar do explicitní pozice [left, bottom, width, height]
    # ve FIGURE-relativních souřadnicích (0..1)
    cbar_ax = fig.add_axes([0.89, 0.15, 0.013, 0.7])
    cb = fig.colorbar(hb3, cax=cbar_ax)
    cb.set_label('Count of predictions per bin', rotation=90, labelpad=15)

    if filename:
        plt.savefig(filename, dpi=600, bbox_inches='tight')
    plt.show()



#%%
# ==========================================
# Příklad použití (stačí vložit data z CV):
# ==========================================
# Předpokládejme, že máte spojena testovací data z foldů pro oba modely:
# y_true_cv = df_all_oof_xgb["y_true"]   # Skutečnost je stejná
# y_pred_xgb = df_all_oof_xgb["y_pred"]
# y_pred_mlp = df_all_oof_mlp["y_pred"]

# Vykreslení:
# plot_dual_density_scatter(y_true_cv, y_pred_xgb, y_pred_mlp, "XGBoost", "MLP", "Dual_Density_Scatter.png")

# 1. Načtení dat (nastavíme první sloupec jako index)
data_mlp = pd.read_csv("./Final_ML/MLP_prediction_errors_rs0_0_50910_v5.csv", index_col=0)
data_xgb = pd.read_csv("./Final_ML/XGBoost_prediction_errors_rs0_0_50910_v5.csv", index_col=0)

# 2. SEŘAZENÍ podle indexu (klíčové pro správné spárování XGBoost a MLP predikcí!)
data_mlp = data_mlp.sort_index()
data_xgb = data_xgb.sort_index()

# 3. Vytažení správných hodnot
y_true = data_mlp["y_true"]
anal = data_mlp["AnalyticalRSET"]
y_pred_2 = data_mlp["y_pred"]  # MLP
y_pred_1 = data_xgb["y_pred"]  # XGBoost

# 4. Volání funkce se správnými názvy parametrů
plot_dual_density_scatter(
    y_true=y_true,
    y_pred1=y_pred_1,
    y_pred2=y_pred_2,
    anal = anal,
    model_name1="XGBoost",
    model_name2="MLP",
    model_name3 = "AnalyticalRSET",
    filename="Density_Scatter_XGBOOST_MLP.png" # Nyní se to správně uloží
)

# ==========================================
# BLAND-ALTMAN PLOT
# ==========================================

plt.rcParams.update({
    'text.color':        'black',
    'axes.labelcolor':   'black',
    'xtick.color':       'black',
    'ytick.color':       'black',
    'axes.edgecolor':    'black',
})
import matplotlib as mpl
mpl.rcParams['mathtext.default'] = 'regular'
# Stylistické konstanty
FS_TITLE   = 11
FS_ANNOT   = 9
FS_LEGEND  = 9
GRID_COLOR = "#CCCCCC"
GRID_LW    = 0.6
GRID_ALPHA = 0.8
ZERO_COLOR = "black"
ZERO_LW    = 1.2
LINE_LW    = 1.4
COLOR_M1    = "#E07B00"   # oranžová — ponechána pro titulek/metriky
COLOR_M2    = "#1A6FBF"   # modrá — ponechána pro titulek/metriky
COLOR_LINES = "#A12B59"   # tmavě šedá — neutrální pro bias/LoA čáry a popisky

# Unikátní zdroje a barvy
unique_sources = df_melted[source_col].unique()
palette        = plt.cm.tab10.colors
source_colors  = {src: palette[i % len(palette)] for i, src in enumerate(unique_sources)}

# Masky a předpočítané hodnoty pro každý model
m1_mask = df_melted["Model"] == MODEL_NAME_1
m2_mask = df_melted["Model"] == MODEL_NAME_2

diff_1 = df_melted.loc[m1_mask, "diff"]
diff_2 = df_melted.loc[m2_mask, "diff"]

def ba_stats(mask):
    d      = df_melted.loc[mask, "diff"]
    y_t    = df_melted.loc[mask, exp_col]
    y_p    = df_melted.loc[mask, "Predicted_RSET"]
    bias   = d.mean()
    std    = d.std()
    r2_val = r2(y_t, y_p)
    mae_val = MAE(y_t, y_p)
    return bias, std, r2_val, mae_val

m1_bias, m1_std, m1_r2, m1_mae = ba_stats(m1_mask)
m2_bias, m2_std, m2_r2, m2_mae = ba_stats(m2_mask)

# ---- Figura ----
fig_ba, (ba1, ba2) = plt.subplots(
    nrows=1, ncols=2,
    figsize=(8, 4),
    sharey=True
)

for ax_ba, mask, diff, bias, std, r2_val, mae_val, color, name in [
    (ba1, m1_mask, diff_1, m1_bias, m1_std, m1_r2, m1_mae, COLOR_M1, MODEL_NAME_1),
    (ba2, m2_mask, diff_2, m2_bias, m2_std, m2_r2, m2_mae, COLOR_M2, MODEL_NAME_2),
]:
    pred   = df_melted.loc[mask, "Predicted_RSET"]
    emp    = df_melted.loc[mask, exp_col]
    means  = (pred + emp) / 2

    # Scatter — body obarveny podle zdroje
    sources_in = df_melted.loc[mask, source_col]
    for src in unique_sources:
        src_idx = sources_in[sources_in == src].index
        ax_ba.scatter(
            means.loc[src_idx], diff.loc[src_idx],
            color=source_colors[src], s=30, zorder=5,
            label=f"{src}", alpha=0.7
        )

    # Nulová čára
    #ax_ba.axhline(0, color=ZERO_COLOR, linestyle='-', linewidth=ZERO_LW, zorder=3)

    # Bias a ±1.96 SD
    lim_lo = bias - 1.96 * std
    lim_hi = bias + 1.96 * std
    ax_ba.axhline(bias, color=COLOR_LINES, linestyle='-', linewidth=LINE_LW + 0.3, alpha=0.9, zorder=4)
    ax_ba.axhline(lim_hi, color=COLOR_LINES, linestyle='--', linewidth=LINE_LW, alpha=0.75, zorder=4)
    ax_ba.axhline(lim_lo, color=COLOR_LINES, linestyle='--', linewidth=LINE_LW, alpha=0.75, zorder=4)

    # Popisky čar
    bbox_ba = dict(facecolor='white', alpha=0.6, edgecolor='none', pad=0.8)
    offset = (diff.max() - diff.min()) * 0.03

    for y_val, txt in [
        (lim_hi, f"+1.96 SD: {lim_hi:.0f} s"),
        (bias, f"Bias: {bias:.1f} s"),
        (lim_lo, f"\u22121.96 SD: {lim_lo:.0f} s"),
    ]:
        ax_ba.annotate(
            txt, xy=(1, y_val), xycoords=('axes fraction', 'data'),
            xytext=(0.97, y_val + offset), textcoords=('axes fraction', 'data'),
            ha='right', va='bottom', fontsize=FS_ANNOT, color=COLOR_LINES,
            bbox=bbox_ba
        )

    # Titulek panelu
    ax_ba.set_title(
        f"{name}: $R^2$={r2_val:.2f}  MAE={mae_val:.1f} s  ",
        fontsize=FS_TITLE, pad=5
    )

    ax_ba.set_xlim(0, 800)
    ax_ba.set_xlabel("Mean of Predicted & Empirical RSET [s]", fontsize=FS_TITLE - 1)
    ax_ba.set_axisbelow(True)
    ax_ba.grid(True, which='both', axis='both',
               color=GRID_COLOR, linewidth=GRID_LW, alpha=GRID_ALPHA, linestyle="-")
    ax_ba.set_facecolor("white")

ba1.set_ylabel("Predicted − Empirical RSET [s]", fontsize=FS_TITLE - 1)

# Společná legenda
h_ba, l_ba = ba1.get_legend_handles_labels()
seen_ba = {}
for h, l in zip(h_ba, l_ba):
    if l not in seen_ba:
        seen_ba[l] = h

#line_zero_ba = mlines.Line2D([], [], color=ZERO_COLOR, linestyle='-',
#                             linewidth=1.4, label="Zero Error (ref.)")
fig_ba.legend(
    list(seen_ba.values()) ,#+ [line_zero_ba],
    list(seen_ba.keys()) ,  #+ [line_zero_ba.get_label()],
    loc='lower center', bbox_to_anchor=(0.5, -0.04),
    ncol=4, framealpha=0.95, edgecolor="#CCCCCC",
    fontsize=FS_LEGEND, title_fontsize=FS_LEGEND,
    columnspacing=1.0, handlelength=1.4
)

plt.tight_layout(rect=[0, 0.08, 1, 1])
fig_ba.savefig(f"Models_Bland_Altman_Plot_{SAMPLE_SIZE}.png", dpi=600, bbox_inches='tight')
plt.show()


df_val.to_excel("Validace.xlsx", index=False)
print("\n=== Done ===")


#%%

# -*- coding: utf-8 -*-
"""
EvacSafe — Per-run and per-scenario summary table for paper.

For each model (MLP, XGBoost) and the analytical baseline (AnalyticalRSET):
  - Per run:      single prediction per simulation row (N samples, e.g. 50,910)
  - Per scenario: aggregate predictions within scenario (mean), then compute
                  metrics on per-scenario means (N/30 ≈ 1,697 scenarios)
  - Reduction MAE vs baseline:  (MAE_baseline − MAE_model) / MAE_baseline × 100 %

Std (±) is fold-level: recreates outer KFold splits with the same random_state
used during training (rs=0) and computes metric per fold, then reports
mean ± std across folds. This matches how per-run values were reported.

Inputs:
  {Model}_prediction_errors_rs0_0_{N}_v5.csv
  ↑ must contain columns: y_true, y_pred, Scenario, AnalyticalRSET

Outputs:
  Summary_Table_{N}.xlsx — paper-ready table + transparent per-fold breakdowns
  Markdown table printed to stdout for direct paste into paper draft
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, max_error
from sklearn.model_selection import KFold

# ============================================================
# Configuration
# ============================================================
SAMPLE_SIZE = 50910
N_FOLDS = 5
RANDOM_STATE = 0    # match outer_cv random_state from XGBoost_RSET.py / MLP_RSET.py

CV_PREDS = {
    "MLP":     f"./MLP_prediction_errors_rs0_0_{SAMPLE_SIZE}_v5.csv",
    "XGBoost": f"./XGBoost_prediction_errors_rs0_0_{SAMPLE_SIZE}_v5.csv",
}

BASELINE_COL = "AnalyticalRSET"
SCENARIO_COL = "Scenario"
TRUE_COL     = "y_true"
PRED_COL     = "y_pred"

OUT_XLSX = f"Summary_Table_{SAMPLE_SIZE}.xlsx"


# ============================================================
# Metric helpers
# ============================================================
def compute_metrics(y_true, y_pred):
    """Returns dict with R2, MAE, Max Error (MME)."""
    return {
        "R²":  r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MME": max_error(y_true, y_pred),
    }


def aggregate_per_scenario(df, true_col=TRUE_COL, pred_col=PRED_COL):
    """Mean y_true and y_pred per scenario.

    Returns DataFrame indexed by Scenario with columns 'y_true' and 'y_pred'.
    """
    return df.groupby(SCENARIO_COL).agg(
        y_true=(true_col, "mean"),
        y_pred=(pred_col, "mean"),
    )


def per_fold_metrics(df, level, n_folds=N_FOLDS, random_state=RANDOM_STATE):
    """Recreate KFold splits and compute metrics for each fold's OOF subset.

    Args:
        df:    DataFrame with original index + y_true, y_pred, Scenario columns
        level: 'run' or 'scenario'

    Returns:
        DataFrame with columns: fold, R², MAE, MME
    """
    # Restore original index order (CSV is sorted by abs_error)
    df = df.sort_index()
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    per_fold = []
    for fold_id, (_, test_idx) in enumerate(kf.split(df), start=1):
        fold_df = df.iloc[test_idx]
        if level == "run":
            m = compute_metrics(fold_df[TRUE_COL], fold_df[PRED_COL])
        elif level == "scenario":
            agg = aggregate_per_scenario(fold_df)
            m = compute_metrics(agg["y_true"], agg["y_pred"])
        else:
            raise ValueError(f"level must be 'run' or 'scenario', got {level!r}")
        m["fold"] = fold_id
        per_fold.append(m)
    return pd.DataFrame(per_fold)


def format_mean_std(values, decimals=2):
    """Format as 'mean (±std)' across folds."""
    arr = np.asarray(values)
    if len(arr) == 1:
        return f"{arr[0]:.{decimals}f}"
    m, s = arr.mean(), arr.std(ddof=1)
    return f"{m:.{decimals}f} (±{s:.{decimals}f})"


def reduction_pct(baseline_mae, model_mae):
    """Relative MAE reduction in %."""
    return (baseline_mae - model_mae) / baseline_mae * 100.0


# ============================================================
# Load data
# ============================================================
print("Loading prediction-error CSVs...")
dfs = {}
for name, path in CV_PREDS.items():
    df = pd.read_csv(path, index_col=0)
    # Defensive checks
    for col in [TRUE_COL, PRED_COL, SCENARIO_COL, BASELINE_COL]:
        if col not in df.columns:
            raise KeyError(
                f"{name} CSV missing '{col}'. "
                f"Re-run training to include this column in prediction_errors output."
            )
    dfs[name] = df
    print(f"  {name}: {len(df):>6d} rows, "
          f"{df[SCENARIO_COL].nunique()} scenarios, "
          f"~{len(df) // df[SCENARIO_COL].nunique()} runs/scenario")


# ============================================================
# Baseline (AnalyticalRSET) — same across models
# ============================================================
df_base = dfs["XGBoost"].copy()
df_base[PRED_COL] = df_base[BASELINE_COL]

baseline_per_run  = compute_metrics(df_base[TRUE_COL], df_base[PRED_COL])
agg_base          = aggregate_per_scenario(df_base)
baseline_per_scen = compute_metrics(agg_base["y_true"], agg_base["y_pred"])

print(f"\n=== Baseline (AnalyticalRSET) ===")
print(f"  Per run:      R²={baseline_per_run['R²']:.3f}  "
      f"MAE={baseline_per_run['MAE']:.1f}  MME={baseline_per_run['MME']:.0f}")
print(f"  Per scenario: R²={baseline_per_scen['R²']:.3f}  "
      f"MAE={baseline_per_scen['MAE']:.1f}  MME={baseline_per_scen['MME']:.0f}")


# ============================================================
# Per-fold metrics for both models, both levels
# ============================================================
print(f"\nComputing per-fold metrics (KFold={N_FOLDS}, random_state={RANDOM_STATE})...")
results = {}
for name, df in dfs.items():
    results[name] = {
        "per_run":  per_fold_metrics(df, level="run"),
        "per_scen": per_fold_metrics(df, level="scenario"),
    }
    for level in ["per_run", "per_scen"]:
        mae_arr = results[name][level]["MAE"].values
        print(f"  {name:<8s} {level:<10s} MAE: "
              f"{format_mean_std(mae_arr, decimals=2)}")


# ============================================================
# Assemble summary table
# ============================================================
def build_row(label, model, metrics_or_folds, baseline_mae):
    """Build one row of the summary table.

    `metrics_or_folds` is either a dict (for baseline) or a DataFrame (for model).
    """
    if isinstance(metrics_or_folds, dict):  # baseline: no fold variability
        return {
            "Label": label,
            "Model": model,
            "R² [-]":  f"{metrics_or_folds['R²']:.2f}",
            "MAE [s]": f"{metrics_or_folds['MAE']:.1f}",
            "MME [s]": f"{metrics_or_folds['MME']:.0f}",
            "Reduction MAE vs baseline": "-",
        }
    # Model: mean ± std across folds
    folds = metrics_or_folds
    model_mae = folds["MAE"].mean()
    return {
        "Label": label,
        "Model": model,
        "R² [-]":  format_mean_std(folds["R²"],  decimals=2),
        "MAE [s]": format_mean_std(folds["MAE"], decimals=1),
        "MME [s]": format_mean_std(folds["MME"], decimals=0),
        "Reduction MAE vs baseline": f"{reduction_pct(baseline_mae, model_mae):.1f}%",
    }


rows = []
# --- Per-run block ---
rows.append(build_row("Per run", "AnalyticalRSET (baseline)",
                      baseline_per_run, baseline_per_run["MAE"]))
for m in ["MLP", "XGBoost"]:
    rows.append(build_row("", m, results[m]["per_run"], baseline_per_run["MAE"]))

# --- Per-scenario block ---
rows.append(build_row("Per scenario", "AnalyticalRSET (baseline)",
                      baseline_per_scen, baseline_per_scen["MAE"]))
for m in ["MLP", "XGBoost"]:
    rows.append(build_row("", m, results[m]["per_scen"], baseline_per_scen["MAE"]))

summary_df = pd.DataFrame(rows)


# ============================================================
# Output
# ============================================================
print(f"\n=== Summary Table ===")
print(summary_df.to_string(index=False))

# XLSX (main sheet + per-fold breakdowns for transparency)
with pd.ExcelWriter(OUT_XLSX, engine='openpyxl') as writer:
    summary_df.to_excel(writer, sheet_name="Summary", index=False)
    for name in ["MLP", "XGBoost"]:
        results[name]["per_run"].to_excel(
            writer, sheet_name=f"{name}_per_run_folds", index=False
        )
        results[name]["per_scen"].to_excel(
            writer, sheet_name=f"{name}_per_scen_folds", index=False
        )
print(f"\nSaved: {OUT_XLSX}")

# Markdown for paper paste
print(f"\n=== Markdown (paper-ready) ===\n")
print(summary_df.to_markdown(index=False))

