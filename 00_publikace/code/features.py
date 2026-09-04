"""
features.py — v5
================
Oprava problemu s portalem:

Portalove dvere jsou v .pfd vstupu tagovane "exit_door" VZDY (navmesh nezna
stav entrance_door; blokace je ciste behavioralni pres component restriction).
Verze <= 4 proto pocitala DistPreEvacmax / DistWSmin (a derivovane
AnalyticalRSET, PreEvacRSETRatio) ke vsem parsovanym exitum vcetne
ZABLOKOVANEHO portalu — kontaminace ~67 % datasetu (Entrance == 0).

v5 zavadi:
  - split_exits_by_portal()  — rozdeli parsovane exity na bocni / portal
                               podle x-souradnice (portal lezi na x = len_entrance)
  - usable_exits()           — vrati jen exity pouzitelne v danem scenari:
                               bocni exity + portal POUZE pokud entrance == 1
  - sjednocene nazvy sloupcu s clankem (Table 3): LenTraffic, CountSideExit,
    PreEvacmean/max, DistWSmin, WSmin, ... (resi version drift v3/v4)

Semantika Entrance (z 01_Simulace_new.py):
  entrance == 0 → portal BLOKOVAN (component restriction "reject")
  entrance == 1 → portal DOSTUPNY
"""

import numpy as np
import pandas as pd
from functools import lru_cache

version = 5

# Tolerance pro identifikaci portalu: bocni dvere maji stred nejvyse
# len_entrance - 0.1 - width/2 (width >= 1.1 → margin >= 0.65 m).
# Portalova hrana lezi presne na x = len_entrance.
PORTAL_TOL = 0.5


@lru_cache(maxsize=None)
def parse_exits_from_pfd(filepath):
    """
    Vrati tuple of (x, y) stredu vsech hran tagovanych 'exit_door'.
    POZOR: zahrnuje i portalove dvere bez ohledu na jejich dostupnost —
    o pouzitelnosti rozhoduje az usable_exits().
    tuple je hashable → lru_cache funguje.
    """
    verts = {}
    exits_xy = []

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    current_section = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line
            continue

        if current_section in ["[verts]", "[vertices]"]:
            parts = line.split(":")
            if len(parts) == 2:
                try:
                    vid = int(parts[0].strip())
                    coords = parts[1].split()
                    verts[vid] = (float(coords[0]), float(coords[1]))
                except (ValueError, IndexError):
                    pass

        elif current_section == "[edges]":
            parts = line.split(":")
            if len(parts) == 2:
                edge_data = parts[1].split()
                if len(edge_data) >= 4 and edge_data[0] == "exit_door":
                    try:
                        v1 = int(edge_data[2])
                        v2 = int(edge_data[3])
                        if v1 in verts and v2 in verts:
                            cx = (verts[v1][0] + verts[v2][0]) / 2.0
                            cy = (verts[v1][1] + verts[v2][1]) / 2.0
                            exits_xy.append((cx, cy))
                    except (ValueError, IndexError):
                        pass

    return tuple(exits_xy)


def split_exits_by_portal(exits_xy_tuple, len_entrance, tol=PORTAL_TOL):
    """
    Rozdeli exity na (side_exits, portal_exits) podle x-souradnice.
    Portal = vsechny hrany se stredem x >= len_entrance - tol.

    Returns:
        (tuple side_exits, tuple portal_exits)
    """
    side, portal = [], []
    for xy in exits_xy_tuple:
        if xy[0] >= float(len_entrance) - tol:
            portal.append(xy)
        else:
            side.append(xy)
    return tuple(side), tuple(portal)


def usable_exits(exits_xy_tuple, len_entrance, entrance_available, tol=PORTAL_TOL):
    """
    Vrati pouze exity POUZITELNE v danem scenari:
      - bocni exity vzdy,
      - portal pouze pokud entrance_available (== 1).

    Raises:
        ValueError pokud nezbyde zadny pouzitelny exit (nekonzistentni data —
        simulace by nemela jak skoncit).
    """
    side, portal = split_exits_by_portal(exits_xy_tuple, len_entrance, tol)
    result = side + portal if int(entrance_available) == 1 else side
    if not result:
        raise ValueError(
            f"Zadny pouzitelny exit (parsovano {len(exits_xy_tuple)} exitu, "
            f"z toho {len(side)} bocnich, {len(portal)} portal; "
            f"entrance={entrance_available}). Nekonzistentni vstupni data."
        )
    return result


def dist_to_nearest_exit(person_x, person_y, exits_xy_tuple):
    """
    Plna 2D euklidovska vzdalenost osoby k nejblizsimu exitu z dane mnoziny.
    """
    if not exits_xy_tuple:
        return np.nan
    exits = np.array(exits_xy_tuple, dtype=float)
    dists = np.sqrt((person_x - exits[:, 0]) ** 2 + (person_y - exits[:, 1]) ** 2)
    return float(np.min(dists))


# ────────────────────────────────────────────────────────────────────
# Derivovane (physics-informed) features — nazvy dle Table 3 clanku
# ────────────────────────────────────────────────────────────────────

REQUIRED_COLS = [
    "LenTraffic", "Lanes", "CountSideExit",
    "CountCars", "CountTrucks", "CountBuses",
    "CountOccCars", "CountOccTrucks", "CountOccBuses",
    "PreEvacmean", "PreEvacmax", "DistWSmin", "WSmin",
]


def apply_evacuation_physics_features(df):
    """
    Dopocita derivovane features. Ocekava sloupce dle REQUIRED_COLS
    (nazvy sjednocene s Table 3 clanku).

    Pozn. k ExitDensPressure: pro CountSideExit == 0 se deli 1 — portal je
    v techto scenarich jedinym vychodem a funguje jako jediny "exit".
    (Tato substituce musi byt dokumentovana v poznamce k Table 3.)
    """
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(
            f"apply_evacuation_physics_features: chybi sloupce {missing}. "
            f"Zkontroluj rename mapping v 02_Dataset.py (version drift?)."
        )

    df = df.copy()

    total_veh = df["CountCars"] + df["CountTrucks"] + df["CountBuses"]
    df["RatioTrucks"] = df["CountTrucks"] / total_veh
    df["RatioBuses"] = df["CountBuses"] / total_veh
    df["RatioCars"] = 1.0 - (df["RatioTrucks"] + df["RatioBuses"])

    total_occ = df["CountOccCars"] + df["CountOccTrucks"] + df["CountOccBuses"]
    df["DensGlobal"] = total_occ / df["LenTraffic"]
    df["DensPerLane"] = df["DensGlobal"] / df["Lanes"]

    df["MobilityRatio"] = ((1.0 / df["PreEvacmean"]) * (1.0 / df["DensPerLane"])).astype(float)
    df["FlowBottleIndex"] = total_occ / (df["Lanes"] + df["CountSideExit"])

    # AnalyticalRSET = PreEvacmax + DistWSmin / WSmin   [s]   (rovnice 1 v clanku)
    # DistWSmin je od v5 pocitana POUZE k pouzitelnym exitum.
    df["AnalyticalRSET"] = df["PreEvacmax"] + (df["DistWSmin"] / df["WSmin"])

    df["ExitDensPressure"] = total_occ / np.where(df["CountSideExit"] == 0, 1, df["CountSideExit"])
    df["PreEvacDensImpact"] = df["PreEvacmean"] * df["DensGlobal"]
    df["PreEvacRSETRatio"] = df["PreEvacmax"] / df["AnalyticalRSET"]

    return df
