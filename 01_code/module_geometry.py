"""Measure wagon geometry out of the module files.

The dataset's geometric features follow from the CONSIST -- a five-wagon
train A,B,B,C,D has the length, seat count, door count and aisle width
that those five modules happen to have -- so they are measured here from
the same .txt files the assembler consumes, never sampled and never
written into a config by hand. Change a module in Pathfinder, re-export,
and the dataset follows.

WHAT IS MEASURABLE, AND HOW SURE

Unambiguous, straight out of the file:
  LenWagon        x extent of the module. Each module is one wagon in its
                  own local frame, so this is its length over buffers.
                  VERIFIED against an assembled train: celo+gastro+gastro
                  +oospo spans 2097,202 m including the 2000 m of walkway,
                  so the wagons take 97,202 m -- exactly the sum of the
                  four module extents. The interfaces are planar joins
                  with neither overlap nor gap, so summing is exact.
  WidthDoor       width of an exterior door, from [doors].
  WidthGangway    width of the interface door, likewise.
  CountDoors*     [doors] rows whose room on one side is "-", i.e. leading
                  out of the wagon.
  CountSeats      occupants placed in the module: the modules ARE the seat
                  layout, and occupancy is realised by removing people
                  from it, so the module's own count IS the seat capacity.

By a measured rule rather than a name, because the exports carry generic
room names (Room488, Room515) that must not be hard-coded:
  WidthAisle      the room maximising dx/dy among rooms at least
                  AISLE_MIN_LEN_RATIO of the wagon long. Verified to pick
                  Room488 in celo, standard and oospo (0,53 m) and
                  Room515 in gastro (1,60 m), which is the room the model
                  author identifies as the dining car's aisle.
  WidthWagon      widest room in y. The bounding box is NOT usable: the
                  ramp and VYSTUP rooms stick out past the body side, so
                  the box gives 2,90-2,92 m against a body of 2,75-2,79 m.

Measured per module for inspection, but DELIBERATELY NOT aggregated into
consist features:
  SeatPitch       modal spacing of occupant x coordinates. Clean where the
                  layout is regular -- 0,85 m in celo and 0,86 m in
                  standard, against the [0,85; 2,10] range in
                  features_train.yaml -- but 0,75 m in gastro and 0,60 m
                  in oospo, both BELOW that range, because tables and a
                  wheelchair bay are not seat rows. A single consist-level
                  pitch would be a number no wagon has.
  CountSeatsPerRow  distinct lateral seat bands: 4 in celo, standard and
                  gastro, which is the 2+2 layout, but 6 in oospo against
                  a declared range of [3, 4]. The excess is the wheelchair
                  bay's lateral positions, so the measurement is wrong
                  there rather than oospo having six seats abreast.

Both stay out of the dataset. What they would carry is already in
CountSeatsTotal, CountSeatsPerWagon and LenTrain, and a wrong number in
an auditable dataset costs more than a missing one.

WHAT THE FILES DO NOT ANSWER

LenVestibule and CountVestibulesPerWagon need the vestibule to be
identifiable, and in these exports it is not: it is part of the wagon's
main room, not a room of its own. HeightFloorToTOR and PlatformHeight are
properties of the vehicle and the infrastructure, not of a navmesh whose
z coordinates are only 0,5 and 1,5 m. Rather than infer them from a
convention nobody wrote down, they stay absent -- an auditable dataset is
better missing a column than carrying an invented one (CLAUDE.md 3).

AISLE WIDTH IS NOT ONE NUMBER

It is constant in the sense that no scenario parameter varies it, but it
is NOT the same in every wagon: 0,53 m in celo, standard and oospo
against 1,60 m in the dining car. A consist's aisle width therefore moves
with how many gastro wagons it drew, which is why the consist-level
features are a MIN (the bottleneck that sets the flow) and a
length-weighted MEAN, not a single value.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pathfinder_model import PathfinderModel

logger = logging.getLogger(__name__)

#: A room must be at least this fraction of the wagon long before its
#: dx/dy ratio is allowed to make it the aisle. Keeps a short, narrow
#: sliver -- a doorway recess -- from winning on ratio alone.
AISLE_MIN_LEN_RATIO = 0.20

#: Exterior doors on the walkway side. train_modules.yaml connects the
#: walkway with the same token ('_up_.*door$'), so these are the doors an
#: occupant can actually use; the matching '_down' doors are modelled on
#: the track side and lead nowhere. MEASURED: celo_down has Total_Use 0
#: in every run.
WALKWAY_DOOR_TOKEN = "_up"

#: Interface (gangway) doors are recognised by this token, as in the
#: catalogue's interface_token.
INTERFACE_TOKEN = "PRECHOD"

#: Occupant x coordinates within this distance count as the same seat row,
#: and y coordinates within it as the same lateral band. 12 cm is well
#: under the 85 cm pitch and over the few-cm jitter of placed occupants.
SEAT_CLUSTER_TOL = 0.12

#: Ignore a gap this small when looking for the seat pitch: it is two
#: seats of one row, not two rows.
SEAT_MIN_GAP = 0.25


@dataclass
class ModuleGeometry:
    """Everything measurable about one wagon module."""

    kind: str
    LenWagon: float
    WidthWagon: float
    WidthAisle: float
    WidthApertureMin: float
    WidthDoor: float
    WidthGangway: float
    CountDoorsExterior: int
    CountDoorsAvail: int
    CountSeats: int
    SeatPitch: float
    CountSeatsPerRow: int
    aisle_room: str = ""
    warnings: list[str] = field(default_factory=list)


def _room_extents(model: PathfinderModel) -> dict[int, tuple[float, float]]:
    """dx, dy of every room, from the triangles that belong to it."""
    per = defaultdict(list)
    for t in model.navmesh:
        per[t.room].extend((t.v1, t.v2, t.v3))
    out = {}
    for room, verts in per.items():
        xs = [model.verts[v].x for v in verts]
        ys = [model.verts[v].y for v in verts]
        out[room] = (max(xs) - min(xs), max(ys) - min(ys))
    return out


def _cluster(values: list[float], tol: float) -> list[float]:
    """Collapse values within tol into their means, in order."""
    out: list[float] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [sum(g) / len(g) for g in out]


def _occupant_positions(model: PathfinderModel) -> list[tuple[float, float]]:
    """(x, y) of every occupant. Position lives in the 'loc' field."""
    out = []
    for occ in model.occupants:
        parts = str(occ.data.get("loc", "")).split()
        if len(parts) < 2:
            continue
        try:
            out.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return out


def _modal_pitch(xs: list[float]) -> float:
    """Most common spacing between adjacent seat rows."""
    rows = _cluster(xs, SEAT_CLUSTER_TOL)
    gaps = [round(b - a, 2) for a, b in zip(rows, rows[1:])
            if b - a >= SEAT_MIN_GAP]
    if not gaps:
        return math.nan
    return Counter(gaps).most_common(1)[0][0]


def measure_module(kind: str, path: Path) -> ModuleGeometry:
    """Measure one module file."""
    model = PathfinderModel.from_file(path)
    if not model.verts:
        raise ValueError(f"{path} has no verts")

    xs = [v.x for v in model.verts]
    length = max(xs) - min(xs)
    warnings: list[str] = []

    extents = _room_extents(model)
    widths = [dy for dx, dy in extents.values() if dy > 0]
    width_wagon = max(widths) if widths else math.nan

    # Aisle: highest dx/dy among rooms long enough to be one.
    candidates = [(dx / dy, dy, room) for room, (dx, dy) in extents.items()
                  if dy > 0 and dx >= AISLE_MIN_LEN_RATIO * length]
    if candidates:
        _, aisle_w, aisle_room = max(candidates)
        aisle_name = model.nodes[aisle_room].name
    else:
        aisle_w, aisle_name = math.nan, ""
        warnings.append("no room qualifies as an aisle")

    # Doors. An exterior door has "-" on one side; the interface doors are
    # exterior too in these exports, so they are separated by name.
    ext_widths, iface_widths, inner_widths = [], [], []
    avail = 0
    for door in model.doors:
        name = model.nodes[door.node].name
        exterior = door.room_a is None or door.room_b is None
        if exterior and INTERFACE_TOKEN in name:
            iface_widths.append(door.width)
        elif exterior:
            ext_widths.append(door.width)
            if WALKWAY_DOOR_TOKEN in name:
                avail += 1
        else:
            inner_widths.append(door.width)

    if not ext_widths:
        warnings.append("no exterior doors found")
    if not avail:
        warnings.append(f"no door matching {WALKWAY_DOOR_TOKEN!r}; the "
                        f"wagon has no usable exit to the walkway")
    door_w = (Counter(round(w, 3) for w in ext_widths).most_common(1)[0][0]
              if ext_widths else math.nan)
    gangway_w = (min(iface_widths) if iface_widths else math.nan)

    positions = _occupant_positions(model)
    if len(positions) != len(model.occupants):
        warnings.append(f"{len(model.occupants) - len(positions)} occupants "
                        f"without a parseable position")
    pitch = _modal_pitch([x for x, _ in positions]) if positions else math.nan
    rows = (len(_cluster([y for _, y in positions], SEAT_CLUSTER_TOL))
            if positions else 0)

    geom = ModuleGeometry(
        kind=kind,
        LenWagon=length,
        WidthWagon=width_wagon,
        WidthAisle=aisle_w,
        WidthApertureMin=min(inner_widths) if inner_widths else math.nan,
        WidthDoor=door_w,
        WidthGangway=gangway_w,
        CountDoorsExterior=len(ext_widths),
        CountDoorsAvail=avail,
        CountSeats=len(model.occupants),
        SeatPitch=pitch,
        CountSeatsPerRow=rows,
        aisle_room=aisle_name,
        warnings=warnings,
    )
    for w in warnings:
        logger.warning("modul %s: %s", kind, w)
    return geom


def measure_catalogue(catalogue: dict,
                      repo_root: Path | None = None) -> dict[str, ModuleGeometry]:
    """Measure every module once. Cache this: it re-reads every file."""
    root = repo_root or Path(__file__).resolve().parents[1]
    out = {}
    for kind, spec in (catalogue.get("modules") or {}).items():
        path = Path(spec["path"])
        if not path.is_absolute():
            path = root / path
        out[kind] = measure_module(kind, path)
    return out


def consist_geometry(consist: list[str],
                     geom: dict[str, ModuleGeometry]) -> dict[str, float]:
    """Aggregate the measured modules into the features of one consist.

    Aisle width comes out as a MIN and a length-weighted MEAN because it
    differs between wagon types; a single number would hide the dining
    car. Widths that ought to be identical everywhere are checked rather
    than assumed -- a module re-exported with a different door width would
    otherwise average into a value no wagon actually has.
    """
    missing = [k for k in consist if k not in geom]
    if missing:
        raise KeyError(f"unmeasured modules in consist: {sorted(set(missing))}")
    mods = [geom[k] for k in consist]
    lengths = [m.LenWagon for m in mods]
    total_len = sum(lengths)

    def weighted(attr: str) -> float:
        vals = [(getattr(m, attr), w) for m, w in zip(mods, lengths)
                if math.isfinite(getattr(m, attr))]
        if not vals or total_len <= 0:
            return math.nan
        return sum(v * w for v, w in vals) / sum(w for _, w in vals)

    def constant(attr: str, label: str) -> float:
        vals = {round(getattr(m, attr), 3) for m in mods
                if math.isfinite(getattr(m, attr))}
        if not vals:
            return math.nan
        if len(vals) > 1:
            logger.warning("%s neni v souprave konstantni: %s; pouzivam "
                           "nejmensi", label, sorted(vals))
            return min(vals)
        return vals.pop()

    aisles = [m.WidthAisle for m in mods if math.isfinite(m.WidthAisle)]
    apertures = [m.WidthApertureMin for m in mods
                 if math.isfinite(m.WidthApertureMin)]
    return {
        "LenTrain": total_len,
        # Named LenWagon, not LenWagonMean, because that is the feature
        # features_train.yaml declares; with a mixed consist its value is
        # necessarily a mean over the wagon types drawn.
        "LenWagon": total_len / len(mods),
        "WidthWagon": max(m.WidthWagon for m in mods),
        "WidthAisle": min(aisles) if aisles else math.nan,
        "WidthAisleMean": weighted("WidthAisle"),
        "WidthApertureMin": min(apertures) if apertures else math.nan,
        "WidthDoor": constant("WidthDoor", "WidthDoor"),
        "WidthGangway": constant("WidthGangway", "WidthGangway"),
        "CountDoorsTotal": sum(m.CountDoorsExterior for m in mods),
        "CountDoorsAvail": sum(m.CountDoorsAvail for m in mods),
        "CountDoorsPerWagon": sum(m.CountDoorsExterior for m in mods)
                              / len(mods),
        "CountSeatsTotal": sum(m.CountSeats for m in mods),
        "CountSeatsPerWagon": sum(m.CountSeats for m in mods) / len(mods),
    }
