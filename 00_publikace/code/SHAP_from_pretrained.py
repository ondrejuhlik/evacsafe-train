# -*- coding: utf-8 -*-
"""
SHAP_from_pretrained.py
───────────────────────
Spustí SHAP analýzu nad PRE-TRÉNOVANÝM finálním modelem uloženým v .pkl,
bez nutnosti znovu trénovat. Použije mathtext-rendered subscripty
v plotu (max/min/mean/std → dolní index).

Použití:
    1) Nastav MODEL_NAME ("XGBoost" nebo "MLP"), data_name, version
    2) python SHAP_from_pretrained.py

Vstupy (musí existovat):
    {MODEL_NAME}_pipeline_final_{data_name}_v{version}.pkl
    {TRAIN_XLSX}                                         (pro background/explain samples)

Výstupy:
    {MODEL_NAME}_shap_summary_{data_name}_v{version}_relabeled.png
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import shap
from threadpoolctl import threadpool_limits

# ============================================================
# 1) Configuration
# ============================================================
MODEL_NAME = "XGBoost"          # "XGBoost" nebo "MLP"
data_name = "0_50910"
version = 5

TRAIN_XLSX = f"D:/02_PAPERS/J-IMP_TUNEL/{data_name}_v2.xlsx"


# SHAP sampling — stejné jako v původních skriptech
N_BACKGROUND = 100
N_EXPLAIN = 200
SEED_BG = 42
SEED_EX = 123

# Pro KernelExplainer (MLP) — pomalejší, kontroluje počet samples per explanation
KERNEL_NSAMPLES = "auto"        # "auto" = 2*M+2048 (M=#features)

os.makedirs("./Figures", exist_ok=True)

# ============================================================
# 2) Mathtext subscript converter (max/min/mean/std → dolní index)
# ============================================================
_STAT_RE = re.compile(r'^(.+?)(max|min|mean|std)$', re.IGNORECASE)

def to_mathtext_subscript(name: str) -> str:
    """Pokud sloupec končí stat koncovkou (max/min/mean/std), převede
    ji na matplotlib mathtext subscript. Jinak vrátí název beze změny.

    Examples:
        'WSmax'          → 'WS$_{\\mathrm{max}}$'
        'DistBusstd'     → 'DistBus$_{\\mathrm{std}}$'
        'DistPreEvacmax' → 'DistPreEvac$_{\\mathrm{max}}$'
        'LenTraffic'     → 'LenTraffic'  (beze změny)
        'MaxDistBus'     → 'MaxDistBus'  (Max je prefix, ne suffix)
    """
    m = _STAT_RE.match(name)
    if not m:
        return name
    base, stat = m.group(1), m.group(2).lower()
    return base + r'$_{\mathrm{' + stat + '}}$'


# ============================================================
# 3) Načtení dat (stejně jako v původních skriptech)
# ============================================================
print(f"=== SHAP from pre-trained {MODEL_NAME} ===\n")

data = pd.read_excel(TRAIN_XLSX)

print(f"Načteno XLSX: {len(data)} řádků × {data.shape[1]} sloupců")

# Pokud má dataset Unicode subscripty (např. po průchodu rename_stat_suffix),
# zachovej konzistenci s původním trénincí krokem:
try:
    from rename_stat_suffix import rename_dataframe
    data = rename_dataframe(data, style='unicode')
    print("Aplikován rename_dataframe (style='unicode')")
except ImportError:
    print("rename_stat_suffix nedostupný — přeskakuji rename (pravděpodobně už ASCII)")

y_all = data["RSET"]
X_all = data.drop(["Scenario", "RSET"], axis=1, errors='ignore')
print(f"Feature matrix: {len(X_all)} × {X_all.shape[1]} features")
print(f"Features: {list(X_all.columns)}\n")

# ============================================================
# 4) Načtení pre-trained pipeline
# ============================================================
pipe_path = f"{MODEL_NAME}_pipeline_final_{data_name}_v2_v{version}.pkl"
if not os.path.exists(pipe_path):
    raise FileNotFoundError(
        f"Pipeline soubor neexistuje: {pipe_path}\n"
        f"Buď spusť nejdřív {MODEL_NAME}_RSET.py, nebo upravu cestu."
    )

print(f"Načítám pre-trained pipeline: {pipe_path}")
with open(pipe_path, "rb") as f:
    final_pipe = pickle.load(f)

step_names = [name for name, _ in final_pipe.steps]
print(f"Pipeline kroky: {step_names}")

# Model-specific key
MODEL_KEY = "xgb" if MODEL_NAME == "XGBoost" else "mlp"
if MODEL_KEY not in step_names:
    raise KeyError(
        f"Pipeline neobsahuje krok '{MODEL_KEY}'. "
        f"Zkontroluj MODEL_NAME nebo strukturu uloženého modelu."
    )

# Defensive check: počet features při tréninku vs nyní
model_est = final_pipe.named_steps[MODEL_KEY]
expected_n_features = None
if hasattr(model_est, 'n_features_in_'):
    expected_n_features = model_est.n_features_in_
elif hasattr(final_pipe, 'n_features_in_'):
    expected_n_features = final_pipe.n_features_in_

if expected_n_features is not None and expected_n_features != X_all.shape[1]:
    raise ValueError(
        f"Model byl trénován na {expected_n_features} features, "
        f"ale nyní jich máš {X_all.shape[1]}. "
        f"Zkontroluj, že 'Scenario' drop a sloupce datasetu odpovídají původnímu tréninku."
    )

# ============================================================
# 5) Sampling a transformace
# ============================================================
X_background = X_all.sample(n=min(N_BACKGROUND, len(X_all)), random_state=SEED_BG)
X_explain    = X_all.sample(n=min(N_EXPLAIN, len(X_all)),    random_state=SEED_EX)

X_background_trans = final_pipe.named_steps["qt"].transform(X_background)
X_explain_trans    = final_pipe.named_steps["qt"].transform(X_explain)

print(f"\nBackground samples: {len(X_background)}, explain samples: {len(X_explain)}")

# ============================================================
# 6) SHAP analýza (model-specific explainer)
# ============================================================
threadpool_limits(limits=None)  # všechna jádra pro inference

print(f"\nVýpočet SHAP hodnot ({MODEL_NAME})...")

if MODEL_NAME == "XGBoost":
    explainer = shap.TreeExplainer(model_est, X_background_trans)
    shap_values = explainer.shap_values(X_explain_trans)
elif MODEL_NAME == "MLP":
    # KernelExplainer je pomalý — N_EXPLAIN × KERNEL_NSAMPLES × forward passes
    explainer = shap.KernelExplainer(model_est.predict, X_background_trans)
    shap_values = explainer.shap_values(X_explain_trans, nsamples=KERNEL_NSAMPLES)
else:
    raise ValueError(f"Neznámý MODEL_NAME: {MODEL_NAME}")

print(f"SHAP shape: {np.array(shap_values).shape}")

# ============================================================
# 7) Mathtext labels pro plot
# ============================================================
mpl.rcParams["mathtext.default"] = "regular"

feature_names_display = [to_mathtext_subscript(c) for c in X_all.columns]

print("\nPřejmenování pro plot:")
n_renamed = 0
for orig, new in zip(X_all.columns, feature_names_display):
    if orig != new:
        print(f"  ★ {orig:<22s} → {new}")
        n_renamed += 1
print(f"Celkem přejmenováno: {n_renamed} / {len(X_all.columns)} features\n")

#%% ============================================================
# 8) Plot a uložení
# ============================================================

plt.rcParams.update({
    'text.color':       'black',
    'axes.labelcolor':  'black',
    'xtick.color':      'black',
    'ytick.color':      'black',
    'axes.edgecolor':   'black',
})

plt.figure(figsize=(7, 4))
shap.summary_plot(
    shap_values, X_explain,
    show=False, plot_size=(6, 6),
    feature_names=feature_names_display
)

fig = plt.gcf()
for ax in fig.axes:
    # Texty
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color('black')
    ax.xaxis.label.set_color('black')
    ax.yaxis.label.set_color('black')
    if ax.title:
        ax.title.set_color('black')
    for spine in ax.spines.values():
        spine.set_edgecolor('black')

    # ★ Horizontální dělící linky (SHAP je kreslí přes axhline, ne grid)
    for line in ax.lines:
        ydata = line.get_ydata()
        if len(ydata) >= 2 and abs(ydata[0] - ydata[-1]) < 1e-6:
            # Konstantní y = horizontální linka mezi feature řádky
            line.set_color('#555555')
            line.set_linewidth(0.9)
            line.set_alpha(0.7)
            line.set_linestyle((0, (1, 3)))   # tečkovaná

plt.tight_layout()
out_path = f"./Figures/{MODEL_NAME}_shap_summary_{data_name}_v{version}_relabeled.png"
plt.savefig(out_path, dpi=600, bbox_inches='tight')
plt.show()

print(f"\nSHAP plot uložen: {out_path}")
print("=== Hotovo ===")
