# -*- coding: utf-8 -*-
"""
02_Dataset.py — v2 (oprava problemu s portalem)
================================================
Zmeny oproti v1:

1) PORTAL FIX: Vzdalenostni features kritickych osob (DistPreEvacmax,
   DistWSmin → AnalyticalRSET, PreEvacRSETRatio) se nove pocitaji POUZE
   k pouzitelnym exitum:
     - bocni exity vzdy,
     - portal (x = len_entrance) pouze pokud Entrance == 1.
   Ve v1 byl zapocitavan i ZABLOKOVANY portal (tagovan exit_door v .pfd
   vzdy, blokace je jen behavioralni) → kontaminace ~67 % datasetu.

2) DIAGNOSTIKA: pro kazdy run s Entrance == 0 se zaznamena, zda by stara
   definice (vcetne portalu) dala jinou hodnotu — vystup
   contamination_report.csv + souhrnny tisk (cisla do response letteru).

3) NAZVY SLOUPCU: explicitni rename dict raw → nazvy dle Table 3 clanku
   (LenTraffic, CountSideExit, PreEvacmax, DistWSmin, ...) misto krehkeho
   pozicniho prejmenovani. Resi version drift mezi 02_Dataset a features.py.

4) ExitOrigin = min x pres POUZITELNE exity (pro CountSideExit > 0 identicke
   s v1 — portal lezi na max x a minimum neovlivni; pro CountSideExit == 0
   zustava portal = len_entrance).

Vyzaduje features.py v5.
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import glob

from features import (version as FEATURES_VERSION,
                      parse_exits_from_pfd, split_exits_by_portal,
                      usable_exits, dist_to_nearest_exit,
                      apply_evacuation_physics_features, PORTAL_TOL)

assert FEATURES_VERSION >= 5, (
    f"features.py verze {FEATURES_VERSION} < 5 — obsahuje portal bug. "
    f"Aktualizuj features.py."
)

# ============================================================
# KONFIGURACE
# ============================================================
PATH_TO_DATA    = "D:/02_PAPERS/J-IMP_TUNEL/Data_FULL/"
ACCEPTED_CSV    = "D:/02_PAPERS/J-IMP_TUNEL/accepted_scenarios.csv"
N_RUNS_PER_SCEN = 30

# ExitStep handling pro CountSideExit = 1 ("rozestup" mezi jednimi dvermi
# neexistuje): "asis" zachova, "nan" nahradi NaN (XGBoost handluje nativne).
EXITSTEP_HANDLING = "asis"

# Sloupce per-run dataset.csv, ktere se zahazuji (scenariove distribucni
# parametry — nahrazeny realizovanymi statistikami z occupant souboru).
DROP_RAW = ["Pre_al", "Len_cong", "PreAlarmDelay",
            "Pre_mov_mean", "Pre_mov_sigma", "Pre_mov_std", "Pre_mov_min",
            "Pre_mov_50", "Pre_mov_max",
            "ws_mean", "ws_std", "ws_min", "ws_max"]

# Explicitni mapovani raw nazvu (01_Simulace_new.py DATASET_COLS) na nazvy
# pouzivane v clanku (Table 3). Pozicni prejmenovani z v1 bylo krehke.
RENAME_RAW_TO_PAPER = {
    "Scenario": "Scenario",
    "Lanes": "Lanes",
    "Lane_width": "LaneWidth",
    "Sidewalk_width": "SidewalkWidth",
    "Real_len_cong": "LenTraffic",        # skutecna delka kongesce (max x vozidel)
    "count_cars": "CountCars",
    "count_trucks": "CountTrucks",
    "count_buses": "CountBuses",
    "occ_count_cars": "CountOccCars",
    "occ_count_trucks": "CountOccTrucks",
    "occ_count_buses": "CountOccBuses",
    "n_side_s_doors": "CountSideExit",
    "s_doors_step": "ExitStep",
    "entrance": "Entrance",               # 0 = portal blokovan, 1 = dostupny
    "side_s_doors_width": "SideExitWidth",
    "simulation_run": "SimRun",
    "avg_dist_bus": "DistBusmean",
    "avg_dist_truck": "DistTruckmean",
    "std_dist_bus": "DistBusstd",
    "std_dist_truck": "DistTruckstd",
    "max_dist_bus": "DistBusmax",
    "max_dist_truck": "DistTruckmax",
    "avg_dist_car": "DistCarmean",
    "std_dist_car": "DistCarstd",
    "max_dist_car": "DistCarmax",
    "min_min_dist": "Distmin",
    "max_min_dist": "Distmax",
    "exp_min_dist": "Distmean",
    "ratio_cars": "RatioCars",
    "ratio_trucks": "RatioTrucks",
    "ratio_buses": "RatioBuses",
    "rset": "RSET",
}

#%%
# ============================================================
# 1. NACTENI SCENARU Z accepted_scenarios.csv (z Konvergence skriptu)
# ============================================================
if os.path.exists(ACCEPTED_CSV):
    accepted = pd.read_csv(ACCEPTED_CSV)["Scenario"].tolist()
    sim_all = sorted(set(accepted))
    print(f"Nacten Ronchi filter: {len(sim_all)} akceptovanych scenaru")
else:
    print(f"WARNING: {ACCEPTED_CSV} neexistuje.")
    print(f"  Pro aktivaci filtru nejprve spust Konvergence_obecna_TUNEL.py.")
    print(f"  Skenuji {PATH_TO_DATA} pro vsechny scenare...")
    pattern_path = os.path.join(PATH_TO_DATA, "*_*_occupants.csv")
    matching = glob.glob(pattern_path)
    fname_pattern = re.compile(r"^(\d+)_(\d+)_occupants\.csv$")
    scen_set = set()
    for fpath in matching:
        m = fname_pattern.match(os.path.basename(fpath))
        if m:
            scen_set.add(int(m.group(1)))
    sim_all = sorted(scen_set)
    print(f"  Objeveno {len(sim_all)} scenaru (bez konvergencniho filtru)")

print(f"Bude zpracovano: {len(sim_all)} scenaru x {N_RUNS_PER_SCEN} runs "
      f"= {len(sim_all) * N_RUNS_PER_SCEN} simulaci")
print("Zacina procesovani dat...")

# ============================================================
# 2. NACTENI A AGREGACE PER-RUN DAT (s portal fixem)
# ============================================================
frames = []
diag_rows = []          # diagnostika kontaminace (stara vs nova definice)
portal_presence = {0: [0, 0], 1: [0, 0]}   # entrance → [runs bez portalu, runs s portalem]

for i in sim_all:
    for x in range(N_RUNS_PER_SCEN):

        print(f"{i}_{x}")
        csv_file = pd.read_csv(f"{PATH_TO_DATA}{i}_{x}_dataset.csv", index_col=0)
        csv_file.drop(DROP_RAW, axis=1, inplace=True, errors='ignore')

        occ = pd.read_csv(f"{PATH_TO_DATA}{i}_{x}_occupants.csv",
                          usecols=["id", "name", "last_goal_started time(s)", "distance (m)"])
        par = pd.read_csv(f"{PATH_TO_DATA}{i}_{x}_occupant_params.csv",
                          usecols=["id", "name", "maxVel(m/s)", "x(m)", "y(m)"])

        # ── Geometrie: len_entrance + dostupnost portalu ────────────────
        if 'len_entrance' not in csv_file.columns:
            raise KeyError(
                f"Scenar {i} run {x}: chybi sloupec 'len_entrance' v dataset.csv."
            )
        len_entrance_val = float(csv_file['len_entrance'].iloc[0])
        entrance_avail = int(csv_file['entrance'].iloc[0])     # 0 blokovan / 1 dostupny
        n_side_doors = int(csv_file['n_side_s_doors'].iloc[0])

        # ── ExitStep override pro CountSideExit = 0 ─────────────────────
        # Bez bocnich exitu je s_doors_step (100-300 m) bezvyznamny;
        # dosazujeme len_entrance = worst-case egress distance k portalu.
        if n_side_doors == 0:
            if entrance_avail != 1:
                raise ValueError(
                    f"Scenar {i} run {x}: CountSideExit=0 a portal blokovan — "
                    f"zadna unikova cesta. Nekonzistentni data."
                )
            csv_file['s_doors_step'] = csv_file['s_doors_step'].astype('float64')
            csv_file.loc[csv_file.index[0], 's_doors_step'] = len_entrance_val

        # ── Parsovani exitu + rozdeleni portal / bocni ──────────────────
        pfd_path = f"{PATH_TO_DATA}{i}_{x}.txt"
        exits_all = parse_exits_from_pfd(pfd_path)
        side_ex, portal_ex = split_exits_by_portal(exits_all, len_entrance_val, PORTAL_TOL)

        # Sanity check: pocet bocnich exitu musi sedet s dataset.csv
        if len(side_ex) != n_side_doors:
            print(f"  WARNING {i}_{x}: parsovano {len(side_ex)} bocnich exitu, "
                  f"dataset.csv uvadi {n_side_doors} (portal tol={PORTAL_TOL}).")
        portal_presence[entrance_avail][1 if portal_ex else 0] += 1

        # POUZITELNE exity — jadro opravy
        exits_use = usable_exits(exits_all, len_entrance_val, entrance_avail, PORTAL_TOL)

        # ── Realizovane statistiky populace ─────────────────────────────
        pre_mov_max = np.max(occ["last_goal_started time(s)"])
        pre_mov_mean = np.mean(occ["last_goal_started time(s)"])
        pre_mov_std = np.std(occ["last_goal_started time(s)"])
        pre_mov_min = np.min(occ["last_goal_started time(s)"])

        ws_min = np.min(par["maxVel(m/s)"])
        ws_mean = np.mean(par["maxVel(m/s)"])
        ws_std = np.std(par["maxVel(m/s)"])
        ws_max = np.max(par["maxVel(m/s)"])

        idx_max_lgs = occ["last_goal_started time(s)"].idxmax()
        max_lgs_id = occ.loc[idx_max_lgs, "id"]
        idx_min_vel = par["maxVel(m/s)"].idxmin()
        min_vel_id = par.loc[idx_min_vel, "id"]

        row_premov = par.loc[par["id"] == max_lgs_id].iloc[0]
        row_slow = par.loc[par["id"] == min_vel_id].iloc[0]

        # ── NOVA definice: vzdalenosti k POUZITELNYM exitum ─────────────
        dist_max_premov = dist_to_nearest_exit(row_premov["x(m)"], row_premov["y(m)"], exits_use)
        dist_min_ws = dist_to_nearest_exit(row_slow["x(m)"], row_slow["y(m)"], exits_use)

        # ExitOrigin = min x pres pouzitelne exity
        start_exit_val = float(min(xy[0] for xy in exits_use))

        # ── DIAGNOSTIKA: co by dala stara definice (vsechny exity)? ─────
        # Kontaminace mohla nastat jen pri blokovanem portalu (E=0);
        # pro E=1 jsou obe definice identicke.
        if entrance_avail == 0 and portal_ex:
            d_premov_old = dist_to_nearest_exit(row_premov["x(m)"], row_premov["y(m)"], exits_all)
            d_ws_old = dist_to_nearest_exit(row_slow["x(m)"], row_slow["y(m)"], exits_all)
            diag_rows.append({
                "Scenario": i, "SimRun": x,
                "Contam_PreEvac": d_premov_old < dist_max_premov - 1e-9,
                "Contam_WS": d_ws_old < dist_min_ws - 1e-9,
                "Delta_DistPreEvacmax": dist_max_premov - d_premov_old,  # >= 0
                "Delta_DistWSmin": dist_min_ws - d_ws_old,               # >= 0
            })

        out = pd.DataFrame({
            "WSmin": [ws_min], "WSmax": [ws_max], "WSstd": [ws_std], "WSmean": [ws_mean],
            "PreEvacmax": [pre_mov_max], "PreEvacmean": [pre_mov_mean],
            "PreEvacstd": [pre_mov_std], "PreEvacmin": [pre_mov_min],
            "DistPreEvacmax": [dist_max_premov], "DistWSmin": [dist_min_ws],
            "ExitOrigin": [start_exit_val],
        })

        frames.append(pd.concat([csv_file.reset_index(drop=True), out], axis=1))

data = pd.concat(frames, ignore_index=True)

# ============================================================
# 3. PREJMENOVANI NA NAZVY CLANKU + VALIDACE
# ============================================================
data = data.drop(["len_entrance", "evac_start"], axis=1, errors='ignore')

missing_raw = [c for c in RENAME_RAW_TO_PAPER if c not in data.columns]
if missing_raw:
    raise KeyError(
        f"V raw datech chybi ocekavane sloupce: {missing_raw}. "
        f"Zkontroluj DATASET_COLS v 01_Simulace_new.py vs RENAME_RAW_TO_PAPER."
    )
data = data.rename(columns=RENAME_RAW_TO_PAPER)

print("\nAplikuji z fyziky odvozene indexy...")
data = apply_evacuation_physics_features(data)

# ============================================================
# 4. SOUHRN DIAGNOSTIKY KONTAMINACE (cisla do response letteru)
# ============================================================
diag = pd.DataFrame(diag_rows)
n_e0 = int((data["Entrance"] == 0).sum())
print("\n" + "=" * 64)
print("DIAGNOSTIKA PORTAL FIXU")
print("=" * 64)
print(f"Portal tagovan exit_door — vyskyt: "
      f"E=0: {portal_presence[0][1]}/{sum(portal_presence[0])} runs, "
      f"E=1: {portal_presence[1][1]}/{sum(portal_presence[1])} runs")
if len(diag):
    c_pre = diag["Contam_PreEvac"].mean() * 100
    c_ws = diag["Contam_WS"].mean() * 100
    print(f"Runy s blokovanym portalem (E=0): {n_e0}")
    print(f"  Kontaminace DistPreEvacmax (stara definice < nova): {c_pre:.1f} % runu")
    print(f"  Kontaminace DistWSmin:                              {c_ws:.1f} % runu")
    aff = diag[diag["Contam_WS"]]
    if len(aff):
        print(f"  Delta DistWSmin u zasazenych runu: "
              f"median {aff['Delta_DistWSmin'].median():.1f} m, "
              f"p90 {aff['Delta_DistWSmin'].quantile(0.9):.1f} m, "
              f"max {aff['Delta_DistWSmin'].max():.1f} m")
    diag.to_csv("contamination_report.csv", index=False)
    print("  → detail ulozen do contamination_report.csv")
else:
    print("Zadna kontaminace nezaznamenana (portal nebyl parsovan u E=0 runu).")
print("=" * 64)

# ============================================================
# 5. FEATURE CLEANUP + EXPORT FULL DATASETU
# ============================================================
if EXITSTEP_HANDLING == "nan":
    ce1_mask = data['CountSideExit'] == 1
    n_ce1 = ce1_mask.sum()
    data['ExitStep'] = data['ExitStep'].astype('float64')
    data.loc[ce1_mask, 'ExitStep'] = np.nan
    print(f"\n[FEATURE CLEANUP] ExitStep → NaN pro CountSideExit=1: "
          f"{n_ce1} runs ({n_ce1 / len(data) * 100:.1f} %)")

data.to_excel(f"{len(data)}_FULL_RSET_v2.xlsx", index=False)
print(f"\nExportovano: {len(data)}_FULL_RSET_v2.xlsx")

#%%
# ============================================================
# 6. KORELACNI ANALYZA & FEATURE SELECTION
# ============================================================

data = pd.read_excel(f"50910_FULL_RSET_v2.xlsx")

_STAT_RE = re.compile(r'^(.+?)(max|min|mean|std)$', re.IGNORECASE)

def to_mathtext_subscript(name: str) -> str:
    """'WSmax' → 'WS$_{\\mathrm{max}}$'; nazvy bez stat suffixu beze zmeny."""
    m = _STAT_RE.match(name)
    if not m:
        return name
    base, stat = m.group(1), m.group(2).lower()
    return base + r'$_{\mathrm{' + stat + '}}$'

scenarios = data["Scenario"]
# Pomocne / identifikacni sloupce mimo feature selection
EXCLUDE_FROM_SELECTION = ["Scenario", "SimRun"]

numeric_data = (data.drop(columns=[c for c in EXCLUDE_FROM_SELECTION if c in data.columns])
                    .select_dtypes(include=[np.number]))
corr_matrix = numeric_data.corr(method='pearson')

low_limit = 0.1     # Cohen — minimalni efekt
high_limit = 0.9    # multikolinearita

rset_corr = corr_matrix['RSET'].abs()
relevant_features = rset_corr[(rset_corr >= low_limit) & (rset_corr < 1.0)].index.tolist()

reduced_corr = numeric_data[relevant_features].corr().abs()

to_drop = set()
cols = reduced_corr.columns
for a in range(len(cols)):
    for b in range(a + 1, len(cols)):
        col_a, col_b = cols[a], cols[b]
        if reduced_corr.loc[col_a, col_b] > high_limit:
            if rset_corr[col_a] < rset_corr[col_b]:
                to_drop.add(col_a)
            else:
                to_drop.add(col_b)

final_columns = [c for c in relevant_features if c not in to_drop]
if 'RSET' not in final_columns:
    final_columns.append('RSET')

data_new = numeric_data[final_columns].copy()

print(f"\nPuvodni pocet priznaku (|r|>={low_limit}): {len(relevant_features)}")
print(f"Odstraneno kvuli multikolinearite (|r|>{high_limit}): {sorted(to_drop)}")
print(f"Finalni pocet priznaku: {len(final_columns)}")
data_new["Scenario"] = scenarios
data_new.to_excel(f"0_{len(data_new)}_v2.xlsx", index=False)
print(f"Exportovano: 0_{len(data_new)}_v2.xlsx")

#%%
# ============================================================
# 7. KORELACNI MATICE (Figure 2 vpravo)
# ============================================================
mpl.rcParams['mathtext.default'] = 'regular'

corr = np.round(data_new.corr(), 2)
new_labels = [to_mathtext_subscript(c) for c in corr.columns]
corr.columns = new_labels
corr.index = new_labels

mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(20, 20))
ax.grid(False)
heatmap = sns.heatmap(
    corr, annot=True, mask=mask, cmap=plt.cm.GnBu, vmin=-1, vmax=1,
    ax=ax, cbar=False, annot_kws={"size": 14},
)
ax.tick_params(axis='both', which='major', labelsize=18)

cbar_ax = ax.inset_axes([0.55, 0.78, 0.40, 0.025])
cbar = fig.colorbar(heatmap.collections[0], cax=cbar_ax, orientation='horizontal')
cbar.set_label("Pearson's correlation coefficient", fontsize=20, labelpad=10)
cbar.ax.tick_params(labelsize=16)

fig.tight_layout()
plt.show()

os.makedirs("./Figures", exist_ok=True)
fig.savefig(f"./Figures/{len(data_new)}_cormat_v2.png", dpi=600, bbox_inches='tight')

#%%
# ============================================================
# 8. DENSITY SCATTER AnalyticalRSET vs RSET (Figure 2 vlevo)
# ============================================================
x_vals = data_new["AnalyticalRSET"]
y_vals = data_new["RSET"]

def plot_density_scatter(y_true, y_pred, model_name="Model", filename=None):
    plt.style.use('default')
    plt.rcParams.update({
        'text.color': 'black', 'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'axes.edgecolor': 'black',
    })

    fig, ax = plt.subplots(figsize=(5, 5))
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    margin = (max_val - min_val) * 0.05
    lims = [min_val - margin, max_val + margin]

    hb = ax.hexbin(y_true, y_pred, gridsize=30, cmap='plasma',
                   mincnt=1, edgecolors='none', alpha=0.9)
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('Count of predictions per bin', rotation=90, labelpad=15, color='black')
    cb.ax.tick_params(colors='black')

    ax.plot(lims, lims, color='red', linestyle='--', linewidth=2.5, label='Ideal fit ($y=x$)')

    textstr = f'$r$ = {np.corrcoef(y_true, y_pred)[0][1]:.2f}'
    props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            fontsize=10, va='top', color='black', bbox=props)

    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('AnalyticalRSET [s]', fontsize=11)
    ax.set_ylabel('RSET [s]', fontsize=11)
    ax.set_title(model_name, fontsize=12, pad=10)
    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=600, bbox_inches='tight')
    plt.show()

plot_density_scatter(
    y_true=x_vals, y_pred=y_vals, model_name="",
    filename="./Figures/Density_Scatter_AnalyRSET_v2.png"
)
