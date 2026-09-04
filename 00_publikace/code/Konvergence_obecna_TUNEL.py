# -*- coding: utf-8 -*-
"""
EvacSafe — Hierarchický pre-filter + WsMin filter + Ronchi (2013) konvergence.

Workflow:
  1. Skenuje PATH_TO_DATA na scenario IDs
  2. PRE-FILTER 1 (hierarchický, paper's 300m envelope):
       (a) CountExit > 0 → KEEP
       (b) CountExit = 0 AND DistWSMin_max ≤ 300m → KEEP
       (c) CountExit = 0 AND DistWSMin_max > 300m → EXCLUDE
  3. PRE-FILTER 2 (WsMin threshold, Fruin/Predtechenskii):
       Pro každý zbývající scénář spočítá MIN WsMin přes všech 30 runů.
       Pokud KTERÝKOLI run má WsMin < 0.3 m/s → EXCLUDE celý scénář.
  4. Pro zbývající scénáře Ronchi (2013) konvergence
  5. Generuje accepted/rejected/excluded CSVs + grafy + auditní soubory

Author: Ondřej Uhlík, VUT Brno
"""

import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Vyžaduje features.py ve stejném adresáři / PYTHONPATH
from features import parse_exits_from_pfd, dist_to_nearest_exit

# ============================================================
# KONFIGURACE
# ============================================================
PATH_TO_DATA   = "D:/02_PAPERS/J-IMP_TUNEL/Data_FULL"
OUTPUT_DIR     = "D:/02_PAPERS/J-IMP_TUNEL/"

# Ronchi 2013 konvergenční parametry
N_RUNS         = 30
B_CONSEC       = 10
THRESHOLD_MEAN = 1.0
THRESHOLD_SD   = 10.0

# Pre-filter 1: hierarchický (300m envelope, paper consistency)
FILTER_NO_EXIT       = True
MAX_PORTAL_DISTANCE  = 300.0

# Pre-filter 2: WsMin threshold (Fruin/Predtechenskii independent mobility)
FILTER_LOW_WS        = True
MIN_WS_THRESHOLD     = 0.3   # m/s

# Výstupní soubory
ACCEPTED_CSV    = os.path.join(OUTPUT_DIR, "accepted_scenarios.csv")
REJECTED_CSV    = os.path.join(OUTPUT_DIR, "rejected_scenarios.csv")
EXCLUDED_CSV    = os.path.join(OUTPUT_DIR, "excluded_scenarios.csv")
SUMMARY_TXT     = os.path.join(OUTPUT_DIR, "convergence_summary.txt")
PLOT_ALL        = os.path.join(OUTPUT_DIR, "convergence_all.png")
PLOT_ACCEPTED   = os.path.join(OUTPUT_DIR, "convergence_accepted.png")
CE0_AUDIT_CSV   = os.path.join(OUTPUT_DIR, "ce0_distance_audit.csv")
WS_AUDIT_CSV    = os.path.join(OUTPUT_DIR, "ws_min_audit.csv")


# ============================================================
# RONCHI KONVERGENČNÍ FUNKCE
# ============================================================
def compute_convergence_series(tet_values):
    n = len(tet_values)
    tet_av = np.array([np.nanmean(tet_values[:j + 1]) for j in range(n)])
    sd_av  = np.array([np.nanstd(tet_values[:j + 1])  for j in range(n)])

    tet_conv = np.full(n - 1, np.nan)
    for j in range(1, n):
        if tet_av[j] > 0 and not np.isnan(tet_av[j]):
            tet_conv[j - 1] = abs(tet_av[j] - tet_av[j - 1]) / tet_av[j] * 100

    sd_conv = np.full(n - 1, np.nan)
    for j in range(1, n):
        if sd_av[j] > 0 and not np.isnan(sd_av[j]):
            sd_conv[j - 1] = abs(sd_av[j] - sd_av[j - 1]) / sd_av[j] * 100

    return tet_conv, sd_conv


def check_ronchi_convergence(tet_conv, sd_conv, b, tr_tet, tr_sd):
    if len(tet_conv) < b or len(sd_conv) < b:
        return False, False, np.nan, np.nan
    last_b_tet = tet_conv[-b:]
    last_b_sd  = sd_conv[-b:]
    tet_ok = (not np.any(np.isnan(last_b_tet))) and np.all(last_b_tet <= tr_tet)
    sd_ok  = (not np.any(np.isnan(last_b_sd)))  and np.all(last_b_sd  <= tr_sd)
    return tet_ok, sd_ok, float(np.nanmax(last_b_tet)), float(np.nanmax(last_b_sd))


# ============================================================
# DistWSMin výpočet pro portal-only scénáře
# ============================================================
def compute_dist_ws_min_max(scenario_id, path_to_data, n_runs=30):
    """
    Pro CE=0 scénář vypočítá max DistWSMin přes všech n_runs runů.
    Vrací (max_dist, n_valid_runs).
    """
    max_dist = 0.0
    n_valid = 0

    for r in range(n_runs):
        par_file = os.path.join(path_to_data, f"{scenario_id}_{r}_occupant_params.csv")
        pfd_file = os.path.join(path_to_data, f"{scenario_id}_{r}.txt")

        if not (os.path.exists(par_file) and os.path.exists(pfd_file)):
            continue

        try:
            par = pd.read_csv(par_file, usecols=["maxVel(m/s)", "x(m)", "y(m)"])
            exits = parse_exits_from_pfd(pfd_file)
            if not exits:
                continue

            idx_slow = par["maxVel(m/s)"].idxmin()
            dist = dist_to_nearest_exit(par.loc[idx_slow, "x(m)"], par.loc[idx_slow, "y(m)"], exits)
            if dist > max_dist:
                max_dist = dist
            n_valid += 1
        except Exception:
            continue

    return max_dist, n_valid


# ============================================================
# WsMin check napříč všemi runs
# ============================================================
def compute_min_ws_across_runs(scenario_id, path_to_data, n_runs=30):
    """
    Pro scénář spočítá nejnižší WsMin přes všech n_runs runů.
    Vrací (min_ws_observed, n_valid_runs).

    min_ws_observed = min over all runs of (min walking speed in that run)
    Tj. nejpomalejší chodec, který se kdy v tomto scénáři objevil.
    """
    min_ws = float('inf')
    n_valid = 0

    for r in range(n_runs):
        par_file = os.path.join(path_to_data, f"{scenario_id}_{r}_occupant_params.csv")
        if not os.path.exists(par_file):
            continue
        try:
            par = pd.read_csv(par_file, usecols=["maxVel(m/s)"])
            run_min = float(par["maxVel(m/s)"].min())
            if run_min < min_ws:
                min_ws = run_min
            n_valid += 1
        except Exception:
            continue

    return (min_ws if n_valid > 0 else float('nan')), n_valid


# ============================================================
# 1) DISCOVERY
# ============================================================
print("=" * 70)
print("EvacSafe — Pre-filter + Ronchi (2013) konvergenční analýza")
print("=" * 70)
print(f"  Path to data:                {PATH_TO_DATA}")
print(f"  Output dir:                  {OUTPUT_DIR}")
print(f"  TR_RSET / TR_SD / b:         {THRESHOLD_MEAN}% / {THRESHOLD_SD}% / {B_CONSEC}")
print(f"  N runs per scenario:         {N_RUNS}")
if FILTER_NO_EXIT:
    print(f"  Pre-filter 1 (hierarchical {MAX_PORTAL_DISTANCE}m envelope):")
    print(f"    (a) CountExit > 0 → KEEP")
    print(f"    (b) CE=0 AND DistWSMin_max ≤ {MAX_PORTAL_DISTANCE}m → KEEP")
    print(f"    (c) CE=0 AND DistWSMin_max > {MAX_PORTAL_DISTANCE}m → EXCLUDE")
else:
    print(f"  Pre-filter 1 (hierarchical):  OFF")
if FILTER_LOW_WS:
    print(f"  Pre-filter 2 (WsMin threshold, Fruin/Predtechenskii):")
    print(f"    Reject scenarios with ANY run WsMin < {MIN_WS_THRESHOLD} m/s")
else:
    print(f"  Pre-filter 2 (WsMin):         OFF")
print("=" * 70)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\nSkenuju {PATH_TO_DATA} na soubory '*_*_occupants.csv'...")
pattern_path = os.path.join(PATH_TO_DATA, "*_*_occupants.csv")
matching_files = glob.glob(pattern_path)
print(f"Nalezeno souborů: {len(matching_files)}")

fname_pattern = re.compile(r"^(\d+)_(\d+)_occupants\.csv$")
scenario_set = set()
for fpath in matching_files:
    m = fname_pattern.match(os.path.basename(fpath))
    if m:
        scenario_set.add(int(m.group(1)))

sim_all_raw = sorted(scenario_set)
print(f"Unique scenarios objeveno: {len(sim_all_raw)}")
if len(sim_all_raw) == 0:
    raise RuntimeError(f"Žádné scenario soubory nenalezeny v {PATH_TO_DATA}.")


# ============================================================
# 2) PRE-FILTERS (kombinované v jednom průchodu)
# ============================================================
excluded_records = []
ce0_audit = []
ws_audit = []

print(f"\n--- PRE-FILTERS ---")

sim_after_ce = []     # po pre-filtru 1 (hierarchical CE)
sim_all = []          # po obou pre-filtrech

n_ce_positive = 0
n_ce0_dist_pass = 0
n_ce0_dist_fail = 0
n_ws_pass = 0
n_ws_fail = 0
n_no_dataset = 0

for idx, s in enumerate(sim_all_raw, start=1):
    # ─── Pre-filter 1: CountExit + (DistWSMin for CE=0) ──────
    dataset_file = None
    for r in range(N_RUNS):
        candidate = os.path.join(PATH_TO_DATA, f"{s}_{r}_dataset.csv")
        if os.path.exists(candidate):
            dataset_file = candidate
            break

    if dataset_file is None:
        n_no_dataset += 1
        continue

    try:
        df_meta = pd.read_csv(dataset_file, index_col=0)
        if 'n_side_s_doors' not in df_meta.columns:
            n_no_dataset += 1
            continue
        n_side_s_doors = int(df_meta['n_side_s_doors'].iloc[0])
    except Exception:
        n_no_dataset += 1
        continue

    if FILTER_NO_EXIT:
        if n_side_s_doors > 0:
            n_ce_positive += 1
            ce_passed = True
        else:
            # CE=0 → spočítej DistWSMin_max
            max_dist, n_valid = compute_dist_ws_min_max(s, PATH_TO_DATA, N_RUNS)
            ce0_audit.append(dict(
                Scenario=s, DistWSMin_max=max_dist, n_valid_runs=n_valid,
                kept=(max_dist <= MAX_PORTAL_DISTANCE),
            ))
            if max_dist <= MAX_PORTAL_DISTANCE:
                n_ce0_dist_pass += 1
                ce_passed = True
            else:
                n_ce0_dist_fail += 1
                ce_passed = False
                excluded_records.append(dict(
                    Scenario=s,
                    reason=f"CE=0 AND DistWSMin_max ({max_dist:.1f}m) > {MAX_PORTAL_DISTANCE}m",
                    n_side_s_doors=0,
                    DistWSMin_max=max_dist,
                    min_ws_observed=np.nan,
                ))
    else:
        ce_passed = True
        n_ce_positive += 1

    if not ce_passed:
        continue

    sim_after_ce.append(s)

    # ─── Pre-filter 2: WsMin ─────────────────────────────────
    if FILTER_LOW_WS:
        min_ws, n_valid_ws = compute_min_ws_across_runs(s, PATH_TO_DATA, N_RUNS)
        ws_audit.append(dict(
            Scenario=s, min_ws_observed=min_ws, n_valid_runs=n_valid_ws,
            kept=(min_ws >= MIN_WS_THRESHOLD) if not np.isnan(min_ws) else False,
        ))

        if np.isnan(min_ws):
            # Nelze ověřit (žádné valid runs); konzervativně vyloučit
            n_ws_fail += 1
            excluded_records.append(dict(
                Scenario=s,
                reason="WsMin check: no valid runs",
                n_side_s_doors=n_side_s_doors,
                DistWSMin_max=np.nan,
                min_ws_observed=np.nan,
            ))
            continue

        if min_ws < MIN_WS_THRESHOLD:
            n_ws_fail += 1
            excluded_records.append(dict(
                Scenario=s,
                reason=f"WsMin ({min_ws:.3f} m/s) < {MIN_WS_THRESHOLD} m/s in at least one run",
                n_side_s_doors=n_side_s_doors,
                DistWSMin_max=np.nan,
                min_ws_observed=min_ws,
            ))
            continue

        n_ws_pass += 1

    sim_all.append(s)

    # Progress
    if idx % 200 == 0:
        print(f"  ... {idx}/{len(sim_all_raw)} processed, "
              f"kept={len(sim_all)}, excluded={len(excluded_records)}")

# Reportování
print(f"\n  PRE-FILTER 1 (hierarchical CE / DistWSMin):")
print(f"    (a) CountExit > 0 → KEEP:                              {n_ce_positive}")
if FILTER_NO_EXIT:
    print(f"    (b) CE=0 AND DistWSMin ≤ {MAX_PORTAL_DISTANCE}m → KEEP:        {n_ce0_dist_pass}")
    print(f"    (c) CE=0 AND DistWSMin > {MAX_PORTAL_DISTANCE}m → EXCLUDE:     {n_ce0_dist_fail}")
print(f"    Po PRE-FILTER 1:                                      {len(sim_after_ce)}")

if FILTER_LOW_WS:
    print(f"\n  PRE-FILTER 2 (WsMin ≥ {MIN_WS_THRESHOLD} m/s):")
    print(f"    KEEP (all runs ≥ {MIN_WS_THRESHOLD} m/s):                       {n_ws_pass}")
    print(f"    EXCLUDE (any run < {MIN_WS_THRESHOLD} m/s):                    {n_ws_fail}")
    print(f"    Po PRE-FILTER 2:                                      {len(sim_all)}")

if n_no_dataset > 0:
    print(f"\n  Vyřazeno (chybějící/nevalidní dataset.csv): {n_no_dataset}")

# Audit soubory
if ce0_audit:
    pd.DataFrame(ce0_audit).to_csv(CE0_AUDIT_CSV, index=False)
    print(f"\n  Audit CE=0 → {CE0_AUDIT_CSV}")
if ws_audit:
    pd.DataFrame(ws_audit).to_csv(WS_AUDIT_CSV, index=False)
    print(f"  Audit WsMin → {WS_AUDIT_CSV}")


# ============================================================
# 3) RONCHI KONVERGENČNÍ ANALÝZA
# ============================================================
print(f"\n--- KONVERGENČNÍ ANALÝZA (na {len(sim_all)} pre-filtrovaných scénářích) ---")

records = []
all_tet_trajectories = []
all_sd_trajectories  = []
trajectory_passed    = []
n_processed = 0
n_missing   = 0

for s in sim_all:
    scenario_et_max = []
    for r in range(N_RUNS):
        file_path = os.path.join(PATH_TO_DATA, f"{s}_{r}_occupants.csv")
        if not os.path.exists(file_path):
            scenario_et_max.append(np.nan)
            continue
        try:
            df = pd.read_csv(file_path)
            if "exit time(s)" in df.columns:
                scenario_et_max.append(df["exit time(s)"].max())
            else:
                scenario_et_max.append(np.nan)
        except Exception:
            scenario_et_max.append(np.nan)

    tet_all = np.array(scenario_et_max)
    n_valid = np.sum(~np.isnan(tet_all))

    if n_valid < B_CONSEC + 2:
        n_missing += 1
        continue

    tet_conv, sd_conv = compute_convergence_series(tet_all)
    tet_ok, sd_ok, max_last_tet, max_last_sd = check_ronchi_convergence(
        tet_conv, sd_conv, B_CONSEC, THRESHOLD_MEAN, THRESHOLD_SD
    )
    passed = tet_ok and sd_ok

    if passed:
        status = "passed"
    else:
        parts = []
        if not tet_ok: parts.append("RSET")
        if not sd_ok:  parts.append("SD")
        status = "fail_" + "_".join(parts)

    records.append(dict(
        Scenario=s, status=status, passed=passed,
        n_valid_runs=int(n_valid),
        rset_mean=float(np.nanmean(tet_all)),
        rset_std=float(np.nanstd(tet_all)),
        rset_min=float(np.nanmin(tet_all)),
        rset_max=float(np.nanmax(tet_all)),
        last_rset_conv_max=max_last_tet, last_sd_conv_max=max_last_sd,
        final_rset_conv=float(tet_conv[-1]) if not np.isnan(tet_conv[-1]) else np.nan,
        final_sd_conv=float(sd_conv[-1]) if not np.isnan(sd_conv[-1]) else np.nan,
    ))

    all_tet_trajectories.append(tet_conv)
    all_sd_trajectories.append(sd_conv)
    trajectory_passed.append(passed)

    n_processed += 1
    if n_processed % 200 == 0:
        print(f"  ... {n_processed}/{len(sim_all)}")

records_df = pd.DataFrame(records)
print(f"\nZpracováno scénářů: {len(records_df)}")
print(f"Vynecháno (chybějící data): {n_missing}")


# ============================================================
# 4) FILTRACE A VÝSTUPNÍ CSV
# ============================================================
accepted = records_df[records_df["passed"]].copy()
rejected = records_df[~records_df["passed"]].copy()

accepted[["Scenario"]].to_csv(ACCEPTED_CSV, index=False)
print(f"\nUloženo: {ACCEPTED_CSV}  ({len(accepted)} scénářů)")
accepted.to_csv(ACCEPTED_CSV.replace(".csv", "_full.csv"), index=False)
rejected.to_csv(REJECTED_CSV, index=False)
print(f"Uloženo: {REJECTED_CSV}  ({len(rejected)} Ronchi-rejected)")

if excluded_records:
    pd.DataFrame(excluded_records).to_csv(EXCLUDED_CSV, index=False)
    print(f"Uloženo: {EXCLUDED_CSV}  ({len(excluded_records)} pre-filter-excluded)")


# ============================================================
# 5) GRAFY (clean version with percentile bands)
# ============================================================
def plot_convergence_panels(rset_trajs, sd_trajs, n_runs, b_consec,
                            tr_rset, tr_sd, save_path,
                            show_max=True, title_suffix=""):
    """
    Generuje 2-panel graf konvergence (RSET nahoře, SD dole) s percentile bands.

    Parameters
    ----------
    rset_trajs : list of arrays, shape (n_runs-1,)
        RSET convergence trajectories (Ronchi 2013 Eq. 11).
    sd_trajs : list of arrays, shape (n_runs-1,)
        SD convergence trajectories (Ronchi 2013 Eq. 13).
    n_runs : int
        Total number of simulation runs per scenario.
    b_consec : int
        Width of the criterion window (last b runs).
    tr_rset, tr_sd : float
        Convergence thresholds (in %).
    save_path : str
        Output PNG path.
    show_max : bool, default True
        Plot max envelope (informative for accepted-only plots,
        noisy if rejected scenarios included).
    title_suffix : str, default ""
        Additional text appended to the suptitle.
    """
    rset_arr = np.array(rset_trajs)
    sd_arr   = np.array(sd_trajs)
    n_scen   = len(rset_arr)

    if n_scen == 0:
        print(f"  [SKIP] no scenarios to plot in {save_path}")
        return

    # X-osa: konvergenční hodnota tet_conv[j-1] je počítaná po PŘIDÁNÍ j-tého runu
    # (rozdíl kumulativních průměrů avg(r1..rj) vs avg(r1..r(j-1))). První validní
    # hodnota tedy odpovídá run 2, poslední run 30. Tj. x = [2, 3, ..., n_runs].
    x = np.arange(2, n_runs + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                   gridspec_kw={'hspace': 0.15})

    # ── RSET panel ───────────────────────────────────────
    rset_p5  = np.nanpercentile(rset_arr,  5, axis=0)
    rset_p25 = np.nanpercentile(rset_arr, 25, axis=0)
    rset_p50 = np.nanpercentile(rset_arr, 50, axis=0)
    rset_p75 = np.nanpercentile(rset_arr, 75, axis=0)
    rset_p95 = np.nanpercentile(rset_arr, 95, axis=0)

    ax1.fill_between(x, rset_p5, rset_p95, color='#d62728', alpha=0.12,
                     label='5th–95th perc.', linewidth=0)
    ax1.fill_between(x, rset_p25, rset_p75, color='#d62728', alpha=0.30,
                     label='IQR (25th–75th perc.)', linewidth=0)
    ax1.plot(x, rset_p50, color='#8b0000', linewidth=2.2, label='median')

    if show_max:
        rset_max = np.nanmax(rset_arr, axis=0)
        ax1.plot(x, rset_max, color='#d62728', linewidth=1, linestyle=':',
                 alpha=0.7, label='max')

    # OPRAVENO: Použití \mathrm pro patkové vzpřímené písmo a oprava zdvojeného zpětného lomítka u procenta
    ax1.axhline(y=tr_rset, color='black', linestyle='--', linewidth=1.5,
                label=r'$\mathrm{TR}_{\mathrm{Mean}} = 1\%$')
    ax1.axvspan(n_runs - b_consec + 1, n_runs, alpha=0.10, color='green',
                zorder=0, label=f'criterion window (last {b_consec} runs)')

    # OPRAVENO: RSET i index j jsou nyní pomocí \mathrm kolmo (pokud chcete j nechat kurzívou jako proměnnou, stačí smazat \mathrm kolem něj)
    ax1.set_ylabel(r'$\mathrm{RSET}_{\mathrm{mean, conv}}$  [%]', fontsize=11)
    ax1.set_ylim(0, max(tr_rset * 5, np.nanpercentile(rset_arr, 95) * 1.1))
    ax1.set_xlim(0, n_runs+1)
    ax1.grid(True, alpha=0.3, linewidth=0.5)
    ax1.set_title(r'$\mathrm{RSET}_{\mathrm{mean}}$ convergence — Eq. 11 in [42]', fontsize=10, loc='left')
    ax1.legend(loc='upper right', fontsize=8, framealpha=0.95, ncol=2,
               columnspacing=0.8, handlelength=1.5)

    # ── SD panel ─────────────────────────────────────────
    sd_p5  = np.nanpercentile(sd_arr,  5, axis=0)
    sd_p25 = np.nanpercentile(sd_arr, 25, axis=0)
    sd_p50 = np.nanpercentile(sd_arr, 50, axis=0)
    sd_p75 = np.nanpercentile(sd_arr, 75, axis=0)
    sd_p95 = np.nanpercentile(sd_arr, 95, axis=0)

    ax2.fill_between(x, sd_p5, sd_p95, color='#1f77b4', alpha=0.12, linewidth=0,label='5th–95th perc.')
    ax2.fill_between(x, sd_p25, sd_p75, color='#1f77b4', alpha=0.30, linewidth=0,label='IQR (25th-75th perc.)')
    ax2.plot(x, sd_p50, color='#08306b', linewidth=2.2, label='median')

    if show_max:
        sd_max = np.nanmax(sd_arr, axis=0)
        ax2.plot(x, sd_max, color='#1f77b4', linewidth=1, linestyle=':', alpha=0.7, label = 'max')

    ax2.axhline(y=tr_sd, color='black', linestyle='--', linewidth=1.5,label=r'$\mathrm{RSET}_{\mathrm{std, conv}} = 10\%$')
    ax2.axvspan(n_runs - b_consec + 1, n_runs, alpha=0.10, color='green', zorder=0)

    ax2.set_xlabel('Number of simulation runs', fontsize=11)
    # OPRAVENO: SD i index jsou nyní vzpřímené
    ax2.set_ylabel(r'$\mathrm{RSET}_{\mathrm{std, conv}}$  [%]', fontsize=11)
    ax2.set_ylim(0, max(tr_sd * 2.5, np.nanpercentile(sd_arr, 95) * 1.1))
    ax2.set_xlim(0, n_runs+1)
    ax2.set_xticks(np.arange(0,31,1))
    ax2.legend(loc='upper right', fontsize=8, framealpha=0.95, ncol=2,
               columnspacing=0.8, handlelength=1.5)
    ax2.grid(True, alpha=0.3, linewidth=0.5)
    ax2.set_title(r'$\mathrm{RSET}_{\mathrm{std}}$ convergence — Eq. 11 in [42]', fontsize=10, loc='left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()


# ─── Graf 1: VŠECHNY pre-filtrované scénáře (accepted + rejected) ───
print(f"\nGeneruji graf: {PLOT_ALL}")
title_parts = []
if FILTER_NO_EXIT: title_parts.append(f"{MAX_PORTAL_DISTANCE}m envelope")
if FILTER_LOW_WS:  title_parts.append(f"WsMin ≥ {MIN_WS_THRESHOLD}")
title_extra = f"  ({', '.join(title_parts)})" if title_parts else ""

plot_convergence_panels(
    rset_trajs=all_tet_trajectories,
    sd_trajs=all_sd_trajectories,
    n_runs=N_RUNS,
    b_consec=B_CONSEC,
    tr_rset=THRESHOLD_MEAN,
    tr_sd=THRESHOLD_SD,
    save_path=PLOT_ALL,
    show_max=False,                    # mix accepted+rejected → max envelope by zkresloval
    title_suffix=f" — pre-filtered{title_extra}",
)

# ─── Graf 2: pouze AKCEPTOVANÉ scénáře (confirmation) ───
print(f"Generuji graf: {PLOT_ACCEPTED}")
accepted_rset = [t for t, p in zip(all_tet_trajectories, trajectory_passed) if p]
accepted_sd   = [s for s, p in zip(all_sd_trajectories,  trajectory_passed) if p]

plot_convergence_panels(
    rset_trajs=accepted_rset,
    sd_trajs=accepted_sd,
    n_runs=N_RUNS,
    b_consec=B_CONSEC,
    tr_rset=THRESHOLD_MEAN,
    tr_sd=THRESHOLD_SD,
    save_path=PLOT_ACCEPTED,
    show_max=True,                     # accepted only: max envelope je informativní
    title_suffix=" — Ronchi convergence confirmed",
)


# ============================================================
# 6) SUMMARY
# ============================================================
fail_rset_only = (records_df["status"] == "fail_RSET").sum() if len(records_df) else 0
fail_sd_only   = (records_df["status"] == "fail_SD").sum()   if len(records_df) else 0
fail_both      = (records_df["status"] == "fail_RSET_SD").sum() if len(records_df) else 0

summary_lines = [
    "=" * 70,
    "EvacSafe — PRE-FILTERS + RONCHI 2013 KONVERGENČNÍ ANALÝZA",
    "=" * 70,
    "",
    "Parametry:",
    f"  TR_RSET / TR_SD / b:        {THRESHOLD_MEAN}% / {THRESHOLD_SD}% / {B_CONSEC}",
    f"  n_runs per scenario:        {N_RUNS}",
    "",
    "Pipeline statistika:",
    f"  Skenováno souborů:                       {len(matching_files)}",
    f"  Unique scenarios objeveno:               {len(sim_all_raw)}",
    ]
if FILTER_NO_EXIT:
    summary_lines += [
        "",
        f"  PRE-FILTER 1 (hierarchical, {MAX_PORTAL_DISTANCE}m envelope):",
        f"    (a) CountExit > 0 (KEEP):                       {n_ce_positive}",
        f"    (b) CE=0 AND DistWSMin ≤ {MAX_PORTAL_DISTANCE}m (KEEP):  {n_ce0_dist_pass}",
        f"    (c) CE=0 AND DistWSMin > {MAX_PORTAL_DISTANCE}m (EXCL):  {n_ce0_dist_fail}",
        f"    Zachováno po PRE-FILTER 1:                      {len(sim_after_ce)}",
    ]
if FILTER_LOW_WS:
    summary_lines += [
        "",
        f"  PRE-FILTER 2 (WsMin ≥ {MIN_WS_THRESHOLD} m/s, Fruin/Predtechenskii):",
        f"    KEEP (all runs ≥ {MIN_WS_THRESHOLD} m/s):                   {n_ws_pass}",
        f"    EXCLUDE (any run < {MIN_WS_THRESHOLD} m/s):                {n_ws_fail}",
        f"    Zachováno po PRE-FILTER 2:                      {len(sim_all)}",
    ]
if n_no_dataset > 0:
    summary_lines.append(f"  Vyřazeno (chybějící CSV):                        {n_no_dataset}")

summary_lines += [
    "",
    f"  KONVERGENČNÍ ANALÝZA:",
    f"    Úspěšně zpracováno:               {len(records_df)}",
    f"    Vynecháno (chybějící/málo runs):  {n_missing}",
    "",
    "Výsledky Ronchi filtrace:",
    f"  AKCEPTOVÁNO (oba kriteria):       {len(accepted):>5d}  "
    f"({len(accepted)/max(len(records_df),1)*100:5.1f}%)",
    f"  ZAMÍTNUTO (celkem):               {len(rejected):>5d}  "
    f"({len(rejected)/max(len(records_df),1)*100:5.1f}%)",
    f"    Selhalo jen na RSET:            {fail_rset_only:>5d}",
    f"    Selhalo jen na SD:              {fail_sd_only:>5d}",
    f"    Selhalo na obojí:               {fail_both:>5d}",
    "",
    "Výstupní soubory:",
    f"  {ACCEPTED_CSV}",
    f"  {ACCEPTED_CSV.replace('.csv', '_full.csv')}",
    f"  {REJECTED_CSV}",
    f"  {EXCLUDED_CSV}",
]
if FILTER_NO_EXIT: summary_lines.append(f"  {CE0_AUDIT_CSV}")
if FILTER_LOW_WS:  summary_lines.append(f"  {WS_AUDIT_CSV}")
summary_lines += [f"  {PLOT_ALL}", f"  {PLOT_ACCEPTED}", "", "=" * 70]

summary_text = "\n".join(summary_lines)
with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
    f.write(summary_text)

print("\n" + summary_text)
print(f"\nHotovo. Pro použití v 02_Dataset.py načti '{ACCEPTED_CSV}'.")