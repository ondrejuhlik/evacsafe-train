# -*- coding: utf-8 -*-
"""
EvacSafe - Pathfinder runtime benchmark (computational cost).

Systematicky projde ROOT_DIR, najde VŠECHNY performance.txt (rekurzivně),
z každého vytáhne WALL-CLOCK výpočetní čas simulace a spočítá statistiku
porovnatelnou s ML inference benchmarkem + histogram simulačních časů.

DVOJÚROVŇOVÁ FILTRACE (přidáno):

  1) ACCEPTED SCENARIOS FILTER
     Zohledňují se pouze scénáře uvedené v ACCEPTED_SCENARIOS_FILE (CSV se
     sloupcem 'Scenario'). Tento seznam typicky vytváří Konvergence skript
     jako výstup post-konvergence filtru (Ronchi b-criterion + WsMin +
     hierarchical pre-filter). Zajišťuje, že benchmark měří jen scénáře,
     které se reálně dostaly do trénovacího datasetu.

  2) COMPLETENESS FILTER (6 souborů per run)
     Z těchto akceptovaných scénářů se pak vyřadí runs, kterým chybí některý
     z 6 očekávaných souborů (dataset.csv, occupants.csv, occupant_params.csv,
     summary.txt, scenario .txt, performance.txt). Scénáře s jakýmkoli
     incomplete runem se vyřadí celé pro zachování integrity MC ensemblu.

Pořadí filtrů: accepted scenarios → completeness check → summary.

OČEKÁVANÁ STRUKTURA SLOŽEK:
    ROOT_DIR/
        <scénář>/              <- složka scénáře (číslo = ID, depth 0)
            <běh>/             <- složka jednotlivé simulace (depth 1)
                {prefix}_dataset.csv
                {prefix}_occupants.csv
                {prefix}_occupant_params.csv
                {prefix}_summary.txt
                {prefix}.txt
                {prefix}_performance.txt

Formát performance.txt (Pathfinder, české locale - desetinná ČÁRKA):
    SIMULATION                          6,486 s  (100,00 %)           1
- SIMULATION = celkový wall-clock čas simulační smyčky (100% základ) -> default.
- INFERNO    = celkový čas enginu vč. režie (>100 %) -> alternativa.
"""

import os
import re
import glob
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1) Configuration
# ============================================================
ROOT_DIR = r"D:/02_PAPERS/J-IMP_TUNEL/Data_FULL"

PERF_GLOB = "*performance*.txt"     # vzor pro rekurzivní hledání

# --- Accepted scenarios filter ---
# CSV se sloupcem 'Scenario' obsahujícím ID scénářů, které prošly konvergencí
# (vygenerovaný Konvergence_obecna_TUNEL.py). Pokud None, filter se neaplikuje
# a počítáme přes všechny scénáře nalezené ve ROOT_DIR.
ACCEPTED_SCENARIOS_FILE = r"D:/02_PAPERS/J-IMP_TUNEL/accepted_scenarios_benchmark.csv"
ACCEPTED_SCENARIOS_COL = "Scenario"

# Který řádek brát jako wall-clock čas: "SIMULATION" (default) nebo "INFERNO".
WALLCLOCK_SOURCE = "SIMULATION"

# --- Volitelné seskupení po scénářích (relativně k ROOT_DIR) ---
SCENARIO_DEPTH = 0          # index složky scénáře v cestě (0 = přímo pod ROOT_DIR)
RUN_DEPTH = 1               # index složky jednotlivé simulace
SCENARIO_ID_REGEX = r"(\d+)"  # vytáhne ID ze jména složky scénáře
RUN_REGEX = r"(\d+)"          # vytáhne číslo běhu ze jména podsložky (jen info)
PER_SCENARIO_AGG = "mean"     # agregace běhů na scénář: "mean" / "first"

# --- Completeness filter ---
# Soubory, které musí existovat vedle každého performance.txt (kromě něj samotného).
# Filename je odvozen z prefixu performance.txt: "X_Y_performance.txt" -> prefix "X_Y".
# Performance.txt je implicitní (je to entry point glob, takže vždy existuje).
REQUIRED_FILE_SUFFIXES = [
    "_dataset.csv",
    "_occupants.csv",
    "_occupant_params.csv",
    "_summary.txt",
    ".txt",                  # Pathfinder scenario file (bare {prefix}.txt)
]
TOTAL_REQUIRED_FILES = len(REQUIRED_FILE_SUFFIXES) + 1   # +1 pro performance.txt
REQUIRE_COMPLETE_SCENARIO = True   # True = vyřaď scénář pokud má ALESPOŇ JEDEN neúplný run

# --- Histogram všech simulačních časů (per-run wall-clock) ---
MAKE_HISTOGRAM = True
HIST_BINS = 50              # počet binů (int) nebo "auto"
HIST_LOG_X = False          # True = logaritmická osa X (silná pravá skewness)
OUT_HIST = "pathfinder_runtime_histogram.png"
OUT_SCENARIO_HIST = "pathfinder_scenario_histogram.png"

OUT_FILES = "pathfinder_runtime_files.csv"
OUT_INCOMPLETE = "pathfinder_runtime_incomplete.csv"   # NEW: log neúplných runs
OUT_SCEN = "pathfinder_runtime_scenarios.csv"
OUT_SUMMARY = "pathfinder_runtime_summary.csv"
OUT_SCENARIO_SUMMARY = "pathfinder_scenario_summary.csv"


# ============================================================
# 2) Helpers
# ============================================================
def split_rel_parts(path):
    rel = os.path.relpath(path, ROOT_DIR)
    return re.split(r"[/\\]", rel)


def extract_ids(path):
    """Best-effort (scenario_id, run) z cesty. (None, None) když struktura nesedí."""
    parts = split_rel_parts(path)
    scenario, run = None, None
    if len(parts) > SCENARIO_DEPTH:
        sm = re.search(SCENARIO_ID_REGEX, parts[SCENARIO_DEPTH])
        scenario = int(sm.group(1)) if sm else None
    if len(parts) > RUN_DEPTH:
        rm = re.search(RUN_REGEX, parts[RUN_DEPTH])
        run = int(rm.group(1)) if rm else None
    return scenario, run


def normalize_number(s):
    """České číslo s desetinnou čárkou na float.
    '6,486' -> 6.486 ; '1.234,5' -> 1234.5 ; '1234.5' -> 1234.5"""
    s = s.strip().replace(" ", "")
    if "," in s:
        s = s.replace(".", "").replace(",", ".")  # tečka = tisíce, čárka = desetiny
    return float(s)


def parse_runtime_s(text):
    """Wall-clock čas (s) z řádku WALLCLOCK_SOURCE. (sekundy, raw) | (None, None)."""
    pat = rf"(?mi)^\s*{re.escape(WALLCLOCK_SOURCE)}\s+([\d.,]+)\s*s\b"
    m = re.search(pat, text)
    if not m:
        return None, None
    raw = m.group(1)
    try:
        return normalize_number(raw), raw
    except ValueError:
        return None, raw


# ============================================================
# 2b) Completeness check helpers
# ============================================================
def derive_run_prefix(perf_path):
    """Z '.../X_Y_performance.txt' vrátí 'X_Y'. None pokud filename neodpovídá."""
    name = os.path.basename(perf_path)
    m = re.match(r"^(.+)_performance\.txt$", name, re.IGNORECASE)
    return m.group(1) if m else None


def check_run_completeness(perf_path):
    """Ověří, že vedle performance.txt existují všechny soubory ze
    REQUIRED_FILE_SUFFIXES (jména odvozená z prefixu).
    Vrací (is_complete: bool, missing_files: list[str]).
    """
    prefix = derive_run_prefix(perf_path)
    if prefix is None:
        return False, ["<cannot derive prefix from performance.txt name>"]

    dir_ = os.path.dirname(perf_path)
    missing = []
    for suffix in REQUIRED_FILE_SUFFIXES:
        expected = os.path.join(dir_, f"{prefix}{suffix}")
        if not os.path.isfile(expected):
            missing.append(f"{prefix}{suffix}")
    return len(missing) == 0, missing


# ============================================================
# 2c) Accepted scenarios loader
# ============================================================
def load_accepted_scenarios():
    """Načte ID akceptovaných scénářů z ACCEPTED_SCENARIOS_FILE.

    Vrací set[int] s ID, nebo None pokud je filter vypnutý (ACCEPTED_SCENARIOS_FILE=None).
    Vyhazuje FileNotFoundError/KeyError pokud je soubor specifikován ale nečitelný.
    """
    if ACCEPTED_SCENARIOS_FILE is None:
        print("[INFO] ACCEPTED_SCENARIOS_FILE = None → filter accepted scenarios vypnutý.")
        return None

    if not os.path.isfile(ACCEPTED_SCENARIOS_FILE):
        raise FileNotFoundError(
            f"ACCEPTED_SCENARIOS_FILE neexistuje: {ACCEPTED_SCENARIOS_FILE}\n"
            f"Buď zkontroluj cestu, nebo nastav ACCEPTED_SCENARIOS_FILE = None."
        )

    df = pd.read_csv(ACCEPTED_SCENARIOS_FILE)
    if ACCEPTED_SCENARIOS_COL not in df.columns:
        raise KeyError(
            f"Sloupec '{ACCEPTED_SCENARIOS_COL}' nenalezen v {ACCEPTED_SCENARIOS_FILE}. "
            f"Dostupné sloupce: {list(df.columns)}"
        )

    ids = set(df[ACCEPTED_SCENARIOS_COL].dropna().astype(int).tolist())
    print(f"[INFO] Načteno {len(ids)} akceptovaných scénářů z "
          f"{os.path.basename(ACCEPTED_SCENARIOS_FILE)}")
    return ids


def filter_accepted_scenarios(df, accepted_ids):
    """Vyřadí runs, jejichž scenario_id není v accepted_ids.
    Pokud accepted_ids je None, vrátí df beze změny.
    """
    if accepted_ids is None or df.empty:
        return df

    n_before = len(df)
    scens_before = set(df["scenario_id"].dropna().astype(int).tolist())

    # Filter: scenario_id musí být v accepted_ids
    mask = df["scenario_id"].isin(accepted_ids)
    df_filt = df[mask].copy()

    n_after = len(df_filt)
    scens_after = set(df_filt["scenario_id"].dropna().astype(int).tolist())

    # Diagnostika: scénáře, které jsou v accepted seznamu, ale nenalezené v ROOT_DIR
    missing_in_root = sorted(accepted_ids - scens_before)
    # Scénáře v ROOT_DIR ale ne v accepted (informativní)
    not_accepted = sorted(scens_before - accepted_ids)

    print(f"\n=== Accepted scenarios filter ===")
    print(f"Reference soubor:                {ACCEPTED_SCENARIOS_FILE}")
    print(f"Akceptovaných scénářů celkem:    {len(accepted_ids)}")
    print(f"Scénářů nalezených v ROOT_DIR:   {len(scens_before)}")
    print(f"Runs před filtrem:               {n_before}")
    print(f"Runs po filtru:                  {n_after}  ({n_after/n_before*100:.1f}%)")
    print(f"Scénářů po filtru:               {len(scens_after)}")

    if missing_in_root:
        sample = missing_in_root[:10]
        more = f"  + dalších {len(missing_in_root) - 10}" if len(missing_in_root) > 10 else ""
        print(f"  ⚠ V accepted seznamu, ale nenalezeno v ROOT_DIR: "
              f"{len(missing_in_root)} scénářů")
        print(f"    Příklady: {sample}{more}")
    if not_accepted:
        print(f"  ℹ V ROOT_DIR ale NE v accepted seznamu (vyřazeno): "
              f"{len(not_accepted)} scénářů")

    return df_filt


# ============================================================
# 3) Discovery + parsing (VŠECHNY soubory, bez filtrace)
# ============================================================
def collect():
    # --- Diagnostika struktury hned na začátku ---
    try:
        subdirs = sorted(d for d in os.listdir(ROOT_DIR)
                         if os.path.isdir(os.path.join(ROOT_DIR, d)))
    except OSError as e:
        print(f"[CHYBA] Nelze otevřít ROOT_DIR={ROOT_DIR}: {e}")
        return pd.DataFrame()
    print(f"ROOT_DIR má {len(subdirs)} přímých podsložek "
          f"(potenciálních scénářů při SCENARIO_DEPTH=0).")
    if len(subdirs) <= 5:
        print(f"  podsložky: {subdirs}")
    else:
        print(f"  prvních 5: {subdirs[:5]} ...")

    pattern = os.path.join(ROOT_DIR, "**", PERF_GLOB)
    paths = glob.glob(pattern, recursive=True)
    print(f"Nalezeno {len(paths)} souborů odpovídajících '{PERF_GLOB}' v {ROOT_DIR}")

    rows = []
    n_no_time = 0
    for p in paths:
        sid, run = extract_ids(p)
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except OSError:
            continue
        rt_s, raw = parse_runtime_s(text)
        if rt_s is None:
            n_no_time += 1
        is_complete, missing = check_run_completeness(p)
        rows.append({
            "scenario_id":   sid,
            "run":           run,
            "path":          os.path.relpath(p, ROOT_DIR),
            "runtime_s":     rt_s,
            "raw_value":     raw,
            "is_complete":   is_complete,
            "missing_files": "; ".join(missing) if missing else "",
        })

    df = pd.DataFrame(rows)
    n_no_sid = int(df['scenario_id'].isna().sum()) if not df.empty else 0
    print(f"  nezparsovaný čas: {n_no_time} | bez určení scénáře: {n_no_sid}")
    if n_no_sid and n_no_sid == len(df):
        print("  [UPOZORNĚNÍ] U všech souborů selhala extrakce scenario_id - "
              "možná je SCENARIO_DEPTH/RUN_DEPTH špatně nastavený.")
    elif n_no_sid > 0.1 * len(df):
        print(f"  [UPOZORNĚNÍ] U {n_no_sid} souborů selhala extrakce scenario_id - "
              "možná některé scénáře leží v jiné hloubce.")
    return df


# ============================================================
# 3b) Completeness filter (NEW)
# ============================================================
def filter_completeness(df):
    """Vyřadí runs/scénáře, kterým chybí některý z 6 očekávaných souborů.

    Pravidla:
      1) Run je 'complete' iff vedle jeho performance.txt existují všechny
         soubory dle REQUIRED_FILE_SUFFIXES (5 souborů + performance.txt = 6).
      2) Pokud REQUIRE_COMPLETE_SCENARIO=True, scénář je 'complete' iff VŠECHNY
         jeho nalezené runs jsou complete. Stačí jeden neúplný a celý scénář se
         vyřadí — chrání integritu Monte Carlo ensemblu.
    """
    if df.empty:
        return df

    n_total = len(df)
    n_complete = int(df["is_complete"].sum())
    n_incomplete = n_total - n_complete

    print(f"\n=== Completeness check ({TOTAL_REQUIRED_FILES} souborů per run) ===")
    print(f"Celkem nalezených runs:  {n_total}")
    print(f"Complete runs:           {n_complete}")
    print(f"Incomplete runs:         {n_incomplete}  ({n_incomplete/n_total*100:.1f}%)")

    incomplete_df = df[~df["is_complete"]].copy()
    if not incomplete_df.empty:
        incomplete_df.to_csv(OUT_INCOMPLETE, index=False)
        print(f"  Log neúplných runs uložen: {OUT_INCOMPLETE}")

        # Aggregate counter — který typ souboru chybí nejčastěji
        missing_counter = Counter()
        for ms in incomplete_df["missing_files"]:
            for f in ms.split("; "):
                if not f:
                    continue
                # Aggreguj přes suffix typ, ne přes konkrétní filename
                matched = False
                for suffix in REQUIRED_FILE_SUFFIXES:
                    if f.endswith(suffix):
                        missing_counter[suffix] += 1
                        matched = True
                        break
                if not matched:
                    missing_counter[f] += 1
        if missing_counter:
            print(f"  Nejčastěji chybějící typy souborů:")
            for fname, n in missing_counter.most_common(5):
                print(f"    {n:>5d}× *{fname}")

    # Primární filter: ponech pouze complete runs
    df_filt = df[df["is_complete"]].copy()

    # Sekundární filter (volitelný): vyřaď scénáře s jakýmkoli incomplete runem
    if REQUIRE_COMPLETE_SCENARIO and not df_filt.empty:
        # Použij původní df (nefiltrovaný) pro správné spočítání per-scenario
        scen_status = df.groupby("scenario_id", dropna=True)["is_complete"].agg(
            n_runs="size",
            n_complete="sum",
        )
        complete_scens = scen_status.index[scen_status["n_complete"] == scen_status["n_runs"]]
        incomplete_scens = scen_status.index[scen_status["n_complete"] != scen_status["n_runs"]]

        print(f"\n=== Scenario-level completeness ===")
        print(f"Celkem scénářů s určeným ID:               {len(scen_status)}")
        print(f"Scénáře se VŠEMI runs complete:            {len(complete_scens)}")
        print(f"Scénáře s alespoň 1 incomplete run:        {len(incomplete_scens)}")
        if len(incomplete_scens) > 0:
            sample = [int(s) for s in incomplete_scens[:10]]
            more = f"  + dalších {len(incomplete_scens) - 10}" if len(incomplete_scens) > 10 else ""
            print(f"  Příklady (max 10): {sample}{more}")

        df_filt = df_filt[df_filt["scenario_id"].isin(complete_scens)].copy()
        print(f"\nPo aplikaci REQUIRE_COMPLETE_SCENARIO:")
        print(f"  Zbývá runs:       {len(df_filt)}")
        print(f"  Zbývá scénářů:    {df_filt['scenario_id'].nunique()}")
    else:
        print(f"\nREQUIRE_COMPLETE_SCENARIO = False — scénáře nejsou filtrovány")
        print(f"Po filtraci runs:  {len(df_filt)} runs")

    return df_filt


# ============================================================
# 4) Histogram (generic - reused for per-run and per-scenario)
# ============================================================
def plot_histogram(values_s, out_path, x_label, count_label, title):
    values_s = np.asarray(values_s, dtype=float)
    mean_s, median_s = np.mean(values_s), np.median(values_s)

    fig, ax = plt.subplots(figsize=(8, 5))
    if HIST_LOG_X:
        tmin = max(np.min(values_s), 1e-6)
        nb = HIST_BINS if isinstance(HIST_BINS, int) else 50
        bins = np.logspace(np.log10(tmin), np.log10(np.max(values_s)), nb)
        ax.set_xscale("log")
    else:
        bins = HIST_BINS
    ax.hist(values_s, bins=bins, color="#2C7FB8", alpha=0.80, edgecolor="white")
    ax.axvline(mean_s, color="#B5337A", linestyle="--", linewidth=1.6,
               label=f"mean = {mean_s:.2f} s")
    ax.axvline(median_s, color="#27AE60", linestyle=":", linewidth=1.8,
               label=f"median = {median_s:.2f} s")
    ax.set_xlabel(x_label)
    ax.set_ylabel(f"Count of {count_label} [-]")
    ax.set_title(f"{title} (n = {len(values_s)})")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.show()
    print(f"Saved: {out_path}")


# ============================================================
# 5) Stats (přes všechny běhy) + seskupení po scénářích
# ============================================================
def summarize(df):
    if df.empty:
        print("[CHYBA] Žádné runs po completeness filtru. Zkontroluj, "
              "že simulace mají všech 6 souborů, nebo zmírni filter.")
        return

    parsed = df.dropna(subset=["runtime_s"]).copy()
    if parsed.empty:
        print("[CHYBA] Žádný soubor se nepodařilo zparsovat - zkontroluj "
              "WALLCLOCK_SOURCE / formát souboru.")
        return

    n_scen = parsed["scenario_id"].nunique(dropna=True)
    print(f"\nÚspěšně zparsováno {len(parsed)} běhů "
          f"({n_scen} unikátních scénářů), zdroj času: {WALLCLOCK_SOURCE}.")

    # --- Hlavní statistika: PŘES VŠECHNY BĚHY ---
    rt = parsed["runtime_s"].values
    summary = pd.DataFrame([{
        "n_runs": len(rt),
        "n_scenarios": int(n_scen),
        "mean_s": np.mean(rt),
        "std_s": np.std(rt, ddof=1) if len(rt) > 1 else 0.0,
        "median_s": np.median(rt),
        "min_s": np.min(rt),
        "max_s": np.max(rt),
        "p05_s": np.percentile(rt, 5),
        "p95_s": np.percentile(rt, 95),
        "p99_s": np.percentile(rt, 99),
        "grand_total_h": np.sum(rt) / 3600.0,
    }])

    # --- Doplňková tabulka: seskupení po scénářích ---
    grp = parsed.dropna(subset=["scenario_id"])
    if not grp.empty:
        agg = "first" if PER_SCENARIO_AGG == "first" else "mean"
        scen = (grp.groupby("scenario_id", as_index=False)
                .agg(runtime_mean_s=("runtime_s", agg),
                     runtime_total_s=("runtime_s", "sum"),
                     n_runs=("runtime_s", "size"))
                .sort_values("scenario_id").reset_index(drop=True))
        summary["per_scenario_total_mean_s"] = scen["runtime_total_s"].mean()
        summary["mean_runs_per_scenario"] = scen["n_runs"].mean()
    else:
        scen = pd.DataFrame()

    if not scen.empty:
        scen.to_csv(OUT_SCEN, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print("\n=== Pathfinder runtime summary (wall-clock, complete runs only) ===")
    print(summary.round(3).to_string(index=False))
    if not scen.empty:
        print(f"\nSaved: {OUT_SCEN}")
    print(f"Saved: {OUT_SUMMARY}")

    # --- Per-scenario summary: doba realizace celé MC sady na scénář ---
    if not scen.empty:
        tot = scen["runtime_total_s"].values
        summary_scen = pd.DataFrame([{
            "n_scenarios": len(scen),
            "mean_total_s": np.mean(tot),
            "std_total_s": np.std(tot, ddof=1) if len(tot) > 1 else 0.0,
            "median_total_s": np.median(tot),
            "min_total_s": np.min(tot),
            "max_total_s": np.max(tot),
            "p05_total_s": np.percentile(tot, 5),
            "p95_total_s": np.percentile(tot, 95),
            "p99_total_s": np.percentile(tot, 99),
            "mean_total_min": np.mean(tot) / 60.0,
            "max_total_min": np.max(tot) / 60.0,
            "mean_runs_per_scenario": scen["n_runs"].mean(),
            "grand_total_h": np.sum(tot) / 3600.0,
        }])
        summary_scen.to_csv(OUT_SCENARIO_SUMMARY, index=False)
        print("\n=== Pathfinder runtime summary (per scenario, Monte Carlo ensemble) ===")
        print(summary_scen.round(3).to_string(index=False))
        print(f"Saved: {OUT_SCENARIO_SUMMARY}")

    # --- Histograms ---
    if MAKE_HISTOGRAM:
        plot_histogram(
            rt, OUT_HIST,
            x_label="Simulation wall-clock time [s]",
            count_label="simulation runs",
            title="Distribution of Pathfinder simulation times (per run)",
        )
        if not scen.empty:
            plot_histogram(
                scen["runtime_total_s"].values, OUT_SCENARIO_HIST,
                x_label="Scenario total runtime [s] (sum across all runs)",
                count_label="scenarios",
                title="Pathfinder Monte Carlo runtime per scenario",
            )


# ============================================================
# 6) Run
# ============================================================
if __name__ == "__main__":
    accepted_ids = load_accepted_scenarios()

    df_all = collect()
    # Audit log VŠECH nalezených souborů (před jakýmkoli filtrem)
    if not df_all.empty:
        df_all.to_csv(OUT_FILES, index=False)
        print(f"\nAudit log všech nalezených souborů: {OUT_FILES}")

    # Filter 1: pouze akceptované scénáře (per accepted_scenarios.csv)
    df_acc = filter_accepted_scenarios(df_all, accepted_ids)

    # Filter 2: pouze runs/scénáře se všemi 6 soubory
    df_filt = filter_completeness(df_acc)

    summarize(df_filt)
    print("\n=== Done ===")