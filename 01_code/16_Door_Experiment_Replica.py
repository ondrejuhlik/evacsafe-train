"""Replica of the door-to-walkway experiment (DataTrainExperiment.xlsx) in Pathfinder.

The experiment measured the time intervals between consecutive participants
leaving a rail vehicle through one door onto a walkway, for 24 combinations of
door width (We), height difference (h), horizontal gap (d) and walkway width
(Wa). This script builds the same situation with the SAME door mechanism the
campaign models use, so the simulated intervals can be set against the
measured ones:

    holding area (vehicle floor)  ->  door We  ->  vertical "ramp" of height h
    ->  landing 0.15 m deep (VYSTUP, where the per-profile delay is waited)
    ->  door onto the walkway Wa  ->  free walkway  ->  exit

What is taken from the campaign and what is not
-----------------------------------------------
Taken verbatim from a built campaign scenario (--template): solver
parameters, occupant shapes, profiles, speed and shoulder distributions, the
walkway profiles and the behaviour script pattern.

Replaced: geometry (one door, 150 occupants queuing, uncongested walkway) and
the pre-movement wait, which is a constant 1 s here because the experiment
measured a standing queue.

Not representable: the horizontal gap d. The campaign model has no such
parameter, so tests differing only in d map to one configuration and are
compared with it jointly.

Delay by height: the campaign uses 1000 mm only. For the other heights the
rule of 05_docs/exit_delay.md section 3b is applied (see landing_delay).

Usage
-----
    python 01_code/16_Door_Experiment_Replica.py                 # generate
    python 01_code/campaign_runner.py --out-dir 03_data/00_raw/validace_dvere
    python 01_code/16_Door_Experiment_Replica.py --evaluate      # compare
"""
from __future__ import annotations

import csv
import html
import json
import logging
import math
import random
import re
import statistics
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pathfinder_model as pm  # noqa: E402
from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

SCRIPT = "16_Door_Experiment_Replica.py"
# Locations below the folders of paths.yaml (data.raw, results).
XLSX_RELATIVE = Path("..") / "validace" / "DataTrainExperiment.xlsx"
TEMPLATE_RELATIVE = Path("scenarios_v8") / "2000" / "2000.txt"
OUT_RELATIVE = Path("validace_dvere")
RESULTS_RELATIVE = Path("door_experiment")

# -- geometry of the replica [m] ---------------------------------------------
FLOOR_Z = 1.5              # vehicle floor, as in the wagon modules
LANDING_DEPTH = 0.15       # VYSTUP room depth in the wagon modules
HOLD_HALF_LEN = 7.5        # holding area: 15 m x 6 m, door in the long side
HOLD_DEPTH = 6.0
WALKWAY_BEHIND = 2.0       # walkway length on the closed side of the door
WALKWAY_AHEAD = 10.0       # ... and towards the exit
OCC_PITCH = 0.70           # initial grid spacing of the occupants
OCC_WALL_GAP = 0.40
MESH_STEP = 1.0            # longest mesh segment along x, as on the campaign walkway

N_OCCUPANTS = 150          # participants per test in the experiment (140-150)
PREMOVEMENT_S = 1.0        # standing queue: no pre-movement spread

# -- delay on the landing ------------------------------------------------------
# Source: 05_docs/exit_delay.md, section 3b. Children and seniors: 3.0 s
# MEASURED at 750 mm (Najmanova et al. 2022, Tab. 11), moved to other heights
# with the 2.6 s/m slope of Fridolf et al. (2014) - an extrapolation. At
# 490 mm and below no delay was observed (exit type 0, high platform).
# Adults without limitation: 0 s at every height, as in the campaign
# behaviours. 1000 mm gives 3.65 s, the value the campaign uses.
DELAY_REF_S = 3.0
DELAY_REF_HEIGHT = 0.75
DELAY_SLOPE_S_PER_M = 2.6
DELAY_ZERO_BELOW = 0.49

#: Profile name in the template -> (base profile row, walkway profile row).
PROFILE_NAMES = ("Adult", "Child", "Senior")

#: Population variants: name -> shares of Adult / Child / Senior.
POPULATIONS = {
    "adult": (1.0, 0.0, 0.0),
    # Composition fixed in the wagon modules (campaign.yaml, "NEMENI SE").
    "mix": (0.48, 0.27, 0.25),
}

RE_DOOR_ROW = re.compile(
    r"^\s*(?P<door>\S.*?)\t\s*(?P<first>[\d,.]+)\t\s*(?P<last>[\d,.]+)\t"
    r"[^\t]*\t\s*(?P<use>\d+)\t\s*(?P<flow>[\d,.]+)\s*$")


@dataclass(frozen=True)
class Config:
    """One geometric configuration of the replica."""
    door_width: float
    height: float
    walkway_width: float

    @property
    def key(self) -> str:
        return (f"We{round(self.door_width * 100):03d}"
                f"_h{round(self.height * 100):03d}"
                f"_Wa{round(self.walkway_width * 100):03d}")


def landing_delay(height: float) -> float:
    """Delay of children and seniors on the landing for a height difference."""
    if height <= DELAY_ZERO_BELOW:
        return 0.0
    return max(0.0, DELAY_REF_S + DELAY_SLOPE_S_PER_M * (height - DELAY_REF_HEIGHT))


# =============================================================================
# Experiment workbook (read with the standard library only)
# =============================================================================
def read_experiment(path: Path) -> list[dict]:
    """Tests of the workbook: geometry and the measured intervals [s]."""
    with zipfile.ZipFile(path) as zf:
        shared = []
        for item in re.findall(r"<si>(.*?)</si>",
                               zf.read("xl/sharedStrings.xml").decode("utf-8"), re.S):
            shared.append(html.unescape(
                "".join(re.findall(r"<t[^>]*>(.*?)</t>", item, re.S))))

        def cells(sheet: str) -> dict[tuple[int, str], str]:
            xml = zf.read(f"xl/worksheets/{sheet}.xml").decode("utf-8")
            out = {}
            for match in re.finditer(
                    r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', xml, re.S):
                col, row, attrs, body = match.groups()
                value = re.search(r"<v>(.*?)</v>", body or "", re.S)
                if not value:
                    continue
                text = value.group(1)
                if 't="s"' in attrs:
                    text = shared[int(text)]
                out[(int(row), col)] = html.unescape(text)
            return out

        times, desc = cells("sheet1"), cells("sheet2")

    header_row = next(r for (r, c), v in desc.items() if c == "B" and v.strip() == "Test")
    tests = []
    row = header_row + 1
    while (row, "B") in desc:
        number = int(float(desc[(row, "B")]))
        tests.append({
            "test": number,
            "door_width": float(desc[(row, "C")]),
            "height": float(desc[(row, "D")]),
            "gap": float(desc[(row, "E")]),
            "walkway_width": float(desc[(row, "F")]),
        })
        row += 1

    columns = {v.strip(): c for (r, c), v in times.items() if r == 1}
    for test in tests:
        col = columns[f"Test {test['test']}"]
        rows = sorted(r for (r, c) in times if c == col and r > 1)
        test["intervals"] = [float(times[(r, col)]) for r in rows]
    return tests


def configs_of(tests: list[dict]) -> dict[Config, list[dict]]:
    grouped: dict[Config, list[dict]] = {}
    for test in tests:
        cfg = Config(test["door_width"], test["height"], test["walkway_width"])
        grouped.setdefault(cfg, []).append(test)
    return grouped


# =============================================================================
# Geometry
# =============================================================================
class Mesh:
    """Vertices, triangles and doors of the replica; boundary edges are derived."""

    def __init__(self) -> None:
        self.verts: list[pm.Vert] = []
        self._index: dict[tuple[float, float, float], int] = {}
        self.tris: list[pm.Tri] = []
        self.door_edges: dict[frozenset[int], tuple[str, int]] = {}

    def vert(self, x: float, y: float, z: float) -> int:
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key not in self._index:
            self._index[key] = len(self.verts)
            self.verts.append(pm.Vert(x, y, z))
        return self._index[key]

    def grid(self, room: int, xs: list[float], ys: list[float], z: float) -> None:
        """Rectangle meshed on the given breakpoints, counter-clockwise triangles."""
        for x0, x1 in zip(xs, xs[1:]):
            for y0, y1 in zip(ys, ys[1:]):
                a, b = self.vert(x0, y0, z), self.vert(x1, y0, z)
                c, d = self.vert(x1, y1, z), self.vert(x0, y1, z)
                self.tris.append(pm.Tri(room, "open", a, b, c))
                self.tris.append(pm.Tri(room, "open", a, c, d))

    def door(self, kind: str, node: int, v1: int, v2: int) -> None:
        self.door_edges[frozenset((v1, v2))] = (kind, node)

    def edges(self) -> list[pm.Edge]:
        """Every triangle side used once is a wall unless declared a door."""
        uses: dict[frozenset[int], list[tuple[int, int, int]]] = {}
        for tri in self.tris:
            for a, b in ((tri.v1, tri.v2), (tri.v2, tri.v3), (tri.v3, tri.v1)):
                uses.setdefault(frozenset((a, b)), []).append((tri.room, a, b))
        out: list[pm.Edge] = []
        seen_doors = set()
        for key, used in uses.items():
            rooms = {room for room, _, _ in used}
            _, a, b = used[0]
            if key in self.door_edges:
                kind, node = self.door_edges[key]
                out.append(pm.Edge(kind=kind, door_node=node, v1=a, v2=b))
                seen_doors.add(key)
            elif len(used) == 1:
                out.append(pm.Edge(kind="boundary", v1=a, v2=b))
            elif len(rooms) > 1:
                raise ValueError(f"rooms {sorted(rooms)} touch without a door")
        missing = set(self.door_edges) - seen_doors
        if missing:
            raise ValueError(f"{len(missing)} door edge(s) are not triangle sides")
        return out


def _breaks(lo: float, hi: float, keep: tuple[float, float]) -> list[float]:
    """Breakpoints lo..hi at most MESH_STEP apart, with the door span left whole."""
    left, right = keep
    points = {lo, hi, left, right}
    x = math.ceil(lo / MESH_STEP) * MESH_STEP
    while x < hi:
        if not left < x < right:
            points.add(round(x, 6))
        x += MESH_STEP
    ordered = sorted(points)
    # Drop slivers next to the door edges.
    cleaned = [ordered[0]]
    for value in ordered[1:]:
        if value - cleaned[-1] < 0.05 and value not in (left, right, hi):
            continue
        if value - cleaned[-1] < 0.05 and cleaned[-1] not in (left, right, lo):
            cleaned[-1] = value
            continue
        cleaned.append(value)
    return cleaned


# Node ids of the replica (rooms and doors share one namespace).
N_RAMP, N_RAMP_TOP, N_RAMP_BOTTOM, N_LANDING, N_UP_DOOR, N_HOLD, N_WALKWAY, N_EXIT = range(8)


def build_geometry(cfg: Config) -> tuple[Mesh, list[pm.Door]]:
    half = cfg.door_width / 2.0
    low_z = FLOOR_Z - cfg.height
    y_walk0 = LANDING_DEPTH
    y_walk1 = LANDING_DEPTH + cfg.walkway_width
    mesh = Mesh()

    hold_ys = [-HOLD_DEPTH + i * (HOLD_DEPTH / 3.0) for i in range(4)]
    hold_ys[-1] = 0.0
    mesh.grid(N_HOLD, _breaks(-HOLD_HALF_LEN, HOLD_HALF_LEN, (-half, half)),
              hold_ys, FLOOR_Z)

    # Vertical connection, as in the wagon modules (two triangles at 90 deg).
    top_l, top_r = mesh.vert(-half, 0.0, FLOOR_Z), mesh.vert(half, 0.0, FLOOR_Z)
    bot_l, bot_r = mesh.vert(-half, 0.0, low_z), mesh.vert(half, 0.0, low_z)
    mesh.tris.append(pm.Tri(N_RAMP, "ramp", bot_l, top_l, bot_r))
    mesh.tris.append(pm.Tri(N_RAMP, "ramp", top_l, top_r, bot_r))

    land_l, land_r = mesh.vert(-half, y_walk0, low_z), mesh.vert(half, y_walk0, low_z)
    mesh.tris.append(pm.Tri(N_LANDING, "open", bot_l, bot_r, land_l))
    mesh.tris.append(pm.Tri(N_LANDING, "open", land_l, bot_r, land_r))

    walk_xs = _breaks(-WALKWAY_BEHIND, WALKWAY_AHEAD, (-half, half))
    mesh.grid(N_WALKWAY, walk_xs, [y_walk0, y_walk1], low_z)

    exit_a = mesh.vert(WALKWAY_AHEAD, y_walk0, low_z)
    exit_b = mesh.vert(WALKWAY_AHEAD, y_walk1, low_z)

    mesh.door("door", N_RAMP_TOP, top_l, top_r)
    mesh.door("door", N_RAMP_BOTTOM, bot_l, bot_r)
    mesh.door("door", N_UP_DOOR, land_l, land_r)
    mesh.door("exit_door", N_EXIT, exit_a, exit_b)

    doors = [
        pm.Door(N_RAMP_TOP, cfg.door_width, N_HOLD, N_RAMP),
        pm.Door(N_RAMP_BOTTOM, cfg.door_width, N_LANDING, N_RAMP),
        pm.Door(N_UP_DOOR, cfg.door_width, N_LANDING, N_WALKWAY),
        pm.Door(N_EXIT, cfg.walkway_width, N_WALKWAY, None),
    ]
    return mesh, doors


def occupant_positions() -> list[tuple[float, float]]:
    """Grid in the holding area, the 150 places nearest to the door."""
    places = []
    x = -HOLD_HALF_LEN + OCC_WALL_GAP
    while x <= HOLD_HALF_LEN - OCC_WALL_GAP + 1e-9:
        y = -OCC_WALL_GAP
        while y >= -HOLD_DEPTH + OCC_WALL_GAP - 1e-9:
            places.append((x, y))
            y -= OCC_PITCH
        x += OCC_PITCH
    if len(places) < N_OCCUPANTS:
        raise ValueError(f"holding area takes {len(places)} occupants, "
                         f"{N_OCCUPANTS} needed")
    places.sort(key=lambda p: math.hypot(p[0], p[1]))
    return places[:N_OCCUPANTS]


# =============================================================================
# Model assembly
# =============================================================================
def _lookup_index(rows: list[str], name_key: str, name: str) -> int:
    for i, body in enumerate(rows):
        if json.loads(body).get(name_key) == name:
            return i
    raise ValueError(f"template has no row named {name!r}")


def _int_dist_index(dists: list[str], value: int) -> int:
    """Row of the {"urn":[{"val": value}], "type":"int"} distribution."""
    for i, body in enumerate(dists):
        data = json.loads(body)
        if data.get("type") == "int" and [u["val"] for u in data.get("urn", [])] == [value]:
            return i
    raise ValueError(f"template has no change_profile distribution for profile {value}")


def _composites(template: pm.PathfinderModel) -> dict[str, str]:
    out = {}
    for line in template.raw["[composites]"]:
        match = re.match(r'^"(.*)"\s+(-?\d+)\s*$', line.strip())
        if match:
            out[match.group(1)] = match.group(2)
    return out


def build_model(template: pm.PathfinderModel, cfg: Config,
                shares: tuple[float, float, float], rng: random.Random
                ) -> pm.PathfinderModel:
    model = pm.PathfinderModel()
    model.order = list(template.order)
    model.raw = {name: list(lines) for name, lines in template.raw.items()}

    mesh, doors = build_geometry(cfg)
    model.verts = mesh.verts
    model.navmesh = mesh.tris
    model.edges = mesh.edges()
    model.doors = doors

    floors = _composites(template)
    floor_low, floor_high = "Floor 0,0 m", "Floor 1,5 m"
    hashes = rng.sample(range(1, 2 ** 62), 8)

    def node(name: str, disp: int, floor: str | None, idx: int) -> pm.Node:
        path = f"{floor}->{name}" if floor else name
        return pm.Node(name=name, disp=disp, f2=-1, hash=hashes[idx], path=path)

    # disp indexes [nodedisp] of the template, same roles as in the campaign.
    model.nodes = [
        node("VAGON_up_ramp", 0, floor_low, 0),
        node("VAGON_up_ramp door 1", -1, None, 1),
        node("VAGON_up_ramp door 2", -1, None, 2),
        node("VAGON_VYSTUP", 1, floor_low, 3),
        node("VAGON_up_door", 2, floor_low, 4),
        node("VAGON", 1, floor_high, 5),
        node("LAVKA", 1, floor_low, 6),
        node("EXIT", 2, floor_low, 7),
    ]
    hierarchy = [f"{floors['Floors']} 0",
                 f"{floors[floor_low]} {floors['Floors']}",
                 f"{floors[floor_high]} {floors['Floors']}"]
    for n in model.nodes:
        parent = floors[floor_high] if n.name == "VAGON" else floors[floor_low]
        hierarchy.append(f"{n.hash} {parent}")
    model.raw["[hierarchy]"] = hierarchy + [""]

    # One-way doors in the direction of egress (+y), as in the campaign.
    model.events = [
        ["0.0", "change_door_dir", "-0.0", "1.0", str(N_UP_DOOR), "-1.0"],
        ["0.0", "change_door_dir", "-0.0", "1.0", str(N_RAMP_BOTTOM), "-1.0"],
        ["0.0", "change_door_dir", "0.0", "1.0", str(N_RAMP_TOP), "-1.0"],
    ]

    # Distributions: template rows plus the pre-movement and landing delay.
    dists = template.lookup("[distributions]")
    profiles = template.lookup("[profiles]")
    idx_pre = len(dists)
    dists.append(json.dumps({"val": f"{PREMOVEMENT_S} s", "type": "cc"},
                            separators=(",", ":")))
    delay = landing_delay(cfg.height)
    idx_delay = len(dists)
    dists.append(json.dumps({"val": f"{round(delay, 2)} s", "type": "cc"},
                            separators=(",", ":")))
    model.raw["[distributions]"] = [f"{i}: {body}" for i, body in enumerate(dists)] + [""]

    behaviours, profile_rows = [], {}
    for name in PROFILE_NAMES:
        base = _lookup_index(profiles, "OccProfile.NAME", name)
        walkway = _lookup_index(profiles, "OccProfile.NAME", f"{name}_lavka")
        switch = _int_dist_index(dists, walkway)
        wait = (f"wait mode AVOID curve {idx_delay}; "
                if name != "Adult" and delay > 0 else "")
        script = (f"wait mode AVOID curve {idx_pre}; goto room {N_LANDING}; "
                  f"change_profile {switch}; {wait}"
                  f"tag (last_goal_started); goto exit any")
        colour = json.loads(profiles[base])["OccProfile.COLOR"]
        profile_rows[name] = (base, len(behaviours))
        behaviours.append(json.dumps(
            {"color": colour, "name": name, "script": script},
            separators=(",", ":")))
    model.raw["[behaviors]"] = [f"{i}: {body}" for i, body in enumerate(behaviours)] + [""]

    # Occupants: template record, new place, profile and seeds.
    sample = dict(template.occupants[0].data)
    counts = [round(share * N_OCCUPANTS) for share in shares]
    counts[0] += N_OCCUPANTS - sum(counts)
    names = [n for n, c in zip(PROFILE_NAMES, counts) for _ in range(c)]
    rng.shuffle(names)
    model.occupants = []
    for i, ((x, y), name) in enumerate(zip(occupant_positions(), names)):
        data = dict(sample)
        profile, behaviour = profile_rows[name]
        data.update({
            "loc": f"{x} {y} {FLOOR_Z}",
            "profile": profile,
            "behavior": behaviour,
            "name": "VAGON",
            "id": i,
            "OccProfile.INIT_ORIENT": "0.0 1.0 0.0",
            "OccProfile.PRIORITY_LEVEL": str(rng.random()),
            "orientSeed": rng.randrange(1, 2 ** 62),
            "rseed": rng.randrange(1, 2 ** 62),
        })
        model.occupants.append(pm.Occupant(data))
    return model


def write_run(model: pm.PathfinderModel, folder: Path, stem: str,
              csv_step: float) -> Path:
    """Write one run model with its own output names, like the campaign runs."""
    outputs = {
        "out_occ_time_history": f"{stem}.pfd",
        "out_geom_time_history": f"{stem}.pfg",
        "out_room_usage": f"{stem}_rooms.csv",
        "out_door_usage": f"{stem}_doors.csv",
        "out_summary": f"{stem}_summary.txt",
        "out_performance": f"{stem}_performance.txt",
        "out_snapshot_base": stem,
        "out_results": f"{stem}.pfr",
        "views": f"{stem}_views.json",
    }
    lines = []
    for line in model.raw["[param]"]:
        parts = line.split()
        if parts and parts[0] in outputs:
            line = f'{parts[0]:<31s} "{outputs[parts[0]]}"'
        elif parts and parts[0] == "dt_csv_data":
            line = f"dt_csv_data  {csv_step}"
        lines.append(line)
    model.raw["[param]"] = lines
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}_views.json").write_text("[]", encoding="utf-8")
    path = folder / f"{stem}.txt"
    model.to_file(path)
    return path


def generate(args) -> int:
    tests = read_experiment(args.xlsx)
    grouped = configs_of(tests)
    template = pm.PathfinderModel.from_file(args.template)
    populations = [p.strip() for p in args.populations.split(",") if p.strip()]
    unknown = [p for p in populations if p not in POPULATIONS]
    if unknown:
        logger.error("neznama populace %s; k dispozici %s", unknown, sorted(POPULATIONS))
        return 1

    logger.info("experiment: %d testu -> %d konfiguraci (We, h, Wa); mezera d "
                "se v modelu nezadava", len(tests), len(grouped))
    logger.info("sablona %s", args.template)
    rows, written = [], 0
    for cfg in sorted(grouped, key=lambda c: (c.height, c.walkway_width, c.door_width)):
        for population in populations:
            scenario = f"{cfg.key}_{population}"
            for run in range(1, args.runs + 1):
                rng = random.Random(f"{args.seed}/{scenario}/{run}")
                model = build_model(template, cfg, POPULATIONS[population], rng)
                stem = f"{scenario}_r{run:02d}"
                folder = args.out_dir / scenario / "runs" / f"r{run:02d}"
                if not args.dry_run:
                    write_run(model, folder, stem, args.csv_step)
                written += 1
            rows.append({
                "Scenario": scenario, "Population": population,
                "DoorWidth": cfg.door_width, "Height": cfg.height,
                "WalkwayWidth": cfg.walkway_width,
                "LandingDelay": round(landing_delay(cfg.height), 2),
                "Tests": " ".join(str(t["test"]) for t in grouped[cfg]),
                "Runs": args.runs,
            })
            logger.info("  %-28s zdrzeni deti/senioru %.2f s, testy %s",
                        scenario, landing_delay(cfg.height), rows[-1]["Tests"])
    if args.dry_run:
        logger.info("DRY RUN: %d modelu by bylo zapsano do %s", written, args.out_dir)
        return 0
    manifest = args.out_dir / "scenarios.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("zapsano %d modelu (%d scenaru x %d behu) -> %s",
                written, len(rows), args.runs, args.out_dir)
    logger.info("spusteni: python 01_code/campaign_runner.py --out-dir %s",
                args.out_dir)
    return 0


# =============================================================================
# Evaluation
# =============================================================================
def _num(text: str) -> float:
    return float(text.replace(",", "."))


def door_row(summary: Path, door: str = "VAGON_up_door") -> dict | None:
    """First_In, Last_Out and Total_Use of one door from a run summary."""
    if not summary.is_file():
        return None
    for line in summary.read_text(encoding="utf-8", errors="replace").splitlines():
        match = RE_DOOR_ROW.match(line)
        if match and match.group("door").strip().endswith(door):
            return {"first": _num(match.group("first")),
                    "last": _num(match.group("last")),
                    "use": int(match.group("use"))}
    return None


def passage_intervals(doors_csv: Path, door: str = "VAGON_up_door") -> list[float]:
    """Intervals between passages from the door usage history, if it is usable.

    The history gives the number of occupants per output step, so the
    resolution is --csv-step. Returns [] when the column cannot be found.
    """
    if not doors_csv.is_file():
        return []
    with doors_csv.open(encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 5:
        return []
    header, names = rows[0], rows[1]
    column = next((i for i, (h, n) in enumerate(zip(header, names))
                   if n.strip().endswith(door)
                   and h.strip().strip('"') == "Time Step Usage"), None)
    if column is None:
        return []
    times = []
    for row in rows[4:]:
        try:
            t, n = float(row[1]), int(float(row[column]))
        except (ValueError, IndexError):
            continue
        times.extend([t] * n)
    return [b - a for a, b in zip(times, times[1:])]


def evaluate(args) -> int:
    tests = read_experiment(args.xlsx)
    grouped = configs_of(tests)
    by_key = {cfg.key: cfg for cfg in grouped}
    scenario_dirs = sorted(p for p in args.out_dir.iterdir()
                           if p.is_dir() and (p / "runs").is_dir())
    if not scenario_dirs:
        logger.error("%s neobsahuje zadne scenare; nejdriv je vygenerujte", args.out_dir)
        return 1

    rows = []
    for folder in scenario_dirs:
        key, _, population = folder.name.rpartition("_")
        cfg = by_key.get(key)
        if cfg is None:
            logger.warning("scenar %s neodpovida zadnemu testu, preskakuji", folder.name)
            continue
        measured = [x for t in grouped[cfg] for x in t["intervals"]]
        sim_means, sim_intervals, incomplete = [], [], 0
        for run_dir in sorted((folder / "runs").glob("r[0-9][0-9]")):
            stem = f"{folder.name}_{run_dir.name}"
            door = door_row(run_dir / f"{stem}_summary.txt")
            if door is None or door["use"] < 2:
                continue
            incomplete += N_OCCUPANTS - door["use"]
            sim_means.append((door["last"] - door["first"]) / (door["use"] - 1))
            intervals = passage_intervals(run_dir / f"{stem}_doors.csv")
            if len(intervals) == door["use"] - 1:
                sim_intervals.extend(intervals)
        if not sim_means:
            logger.warning("%s: zadny dokonceny beh", folder.name)
            continue
        m_mean, s_mean = statistics.mean(measured), statistics.mean(sim_means)
        rows.append({
            "Scenario": folder.name, "Population": population,
            "DoorWidth": cfg.door_width, "Height": cfg.height,
            "WalkwayWidth": cfg.walkway_width,
            "Tests": " ".join(str(t["test"]) for t in grouped[cfg]),
            "MeasuredMean_s": round(m_mean, 3),
            "MeasuredMedian_s": round(statistics.median(measured), 3),
            "MeasuredFlow_per_s": round(1.0 / m_mean, 3),
            "SimRuns": len(sim_means),
            "SimMean_s": round(s_mean, 3),
            "SimMeanSd_s": round(statistics.stdev(sim_means), 3)
            if len(sim_means) > 1 else float("nan"),
            "SimMedian_s": round(statistics.median(sim_intervals), 3)
            if sim_intervals else float("nan"),
            "SimFlow_per_s": round(1.0 / s_mean, 3),
            "SimOverMeasured": round(s_mean / m_mean, 3),
            "NotThroughDoor": incomplete,
        })

    if not rows:
        logger.error("zadne vysledky k vyhodnoceni")
        return 1
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / "door_experiment_comparison.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    logger.info("%-28s %6s %6s %6s  %s", "scenar", "mereni", "simul.", "pomer", "testy")
    for row in sorted(rows, key=lambda r: (r["Population"], r["Height"],
                                           r["WalkwayWidth"], r["DoorWidth"])):
        logger.info("%-28s %6.2f %6.2f %6.2f  %s", row["Scenario"],
                    row["MeasuredMean_s"], row["SimMean_s"],
                    row["SimOverMeasured"], row["Tests"])
        if row["NotThroughDoor"]:
            logger.warning("  %s: %d osob neproslo dvermi", row["Scenario"],
                           row["NotThroughDoor"])
    for population in sorted({r["Population"] for r in rows}):
        ratios = [r["SimOverMeasured"] for r in rows if r["Population"] == population]
        logger.info("populace %-6s pomer simulace/mereni: prumer %.2f, rozsah %.2f-%.2f",
                    population, statistics.mean(ratios), min(ratios), max(ratios))
    logger.info("prumerny odstup osob [s]; pomer > 1 = model pomalejsi nez mereni")
    logger.info("tabulka -> %s", out)
    return 0


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--evaluate", action="store_true",
                        help="porovnat dokoncene behy s merenim misto generovani")
    parser.add_argument("--xlsx", type=Path, default=None,
                        help="sesit s experimentem")
    parser.add_argument("--template", type=Path, default=None,
                        help="sestaveny scenar kampane, ze ktereho se prebiraji "
                             "parametry resice, profily a rozdeleni")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="slozka repliky (scenare a behy)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="kam zapsat srovnavaci tabulku")
    parser.add_argument("--runs", type=int, default=5,
                        help="pocet behu na scenar (ruzna seminka a rozmisteni profilu)")
    parser.add_argument("--populations", default="adult,mix",
                        help=f"varianty populace, z {sorted(POPULATIONS)}")
    parser.add_argument("--csv-step", type=float, default=0.1,
                        help="krok vystupu dveri [s]; urcuje rozliseni odstupu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)
    raw = Path(paths["data"]["raw"])
    args.xlsx = args.xlsx or (raw / XLSX_RELATIVE).resolve()
    args.template = args.template or raw / TEMPLATE_RELATIVE
    args.out_dir = args.out_dir or raw / OUT_RELATIVE
    args.results_dir = args.results_dir or Path(paths["results"]) / RESULTS_RELATIVE
    if not args.xlsx.is_file():
        logger.error("sesit s experimentem nenalezen: %s", args.xlsx)
        return 1
    if args.evaluate:
        return evaluate(args)
    if not args.template.is_file():
        logger.error("sablona nenalezena: %s", args.template)
        return 1
    return generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
