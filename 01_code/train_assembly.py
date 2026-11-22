"""Compose a Pathfinder train consist from per-wagon module files.

What this does
--------------
Given a list of wagon types, e.g. ``celo,standard,standard,gastro,oospo``,
it loads each module's .txt, shifts it along x, renumbers every id, welds the
PRECHOD interfaces into real openings and writes one consist file.

How the interface works (measured on the ICE3neo modules, not assumed)
----------------------------------------------------------------------
A wagon's end face IS the aperture: exactly two verts at the end plane,
0.77 m apart, matching the PRECHOD door width. In a standalone module that
aperture is tagged ``exit_door`` -- correctly, since a lone wagon has nowhere
else to send occupants. The same is true of its boarding and track-side doors.

Welding two modules therefore means:

1. shift the successor by ``x_offset`` = the predecessor's rear plane x,
2. merge the successor's two front-plane verts onto the predecessor's two
   rear-plane verts (paired by y, snapped within tolerance), which stitches
   the two navmeshes,
3. drop the successor's front PRECHOD node and door row; the predecessor's
   rear aperture edge survives and becomes the shared opening,
4. reclassify that edge from ``exit_door`` to ``door``, since it now joins two
   rooms rather than facing the exterior.

Step 4 is the invariant ``_normalise_door_edge_kinds`` applies everywhere:
two rooms -> ``door``, one room -> ``exit_door``. Leaving an aperture as
``exit_door`` would let occupants vanish through it and report a far shorter
evacuation than reality.

The walkway (LAVKA)
-------------------
The walkway module is not a wagon in series: it runs alongside the consist at
z = 0.5 in its own y band and has no PRECHOD interfaces. Wagons already carry
the boarding doors and the ramps down to walkway level, hanging on the
exterior, so attaching it means completing those door rows AND weaving the
apertures into the walkway mesh -- see ``_attach_walkway``. Filling in
the doors table alone is not enough: Pathfinder routes on the navmesh, so an
opening exists only where both rooms' triangles share the aperture's verts.

The hand-built ICE3neo consist does all of this, which is what
``--verify-against`` checks.

Interface roles
---------------
Because the PRECHOD node has no geometry, front and rear cannot be inferred
from the module file at all. Roles are therefore declared per wagon type in
config/train_modules.yaml, by node name:

    standard: {front: PRECHOD_..._celo, rear: PRECHOD_..._standard}

That declaration is what decouples composition from the interface names. The
current ICE3neo names encode the NEIGHBOUR rather than the position
("PRECHOD_ICE3neo_2trida_celo" sits on standard's FRONT), which would pin each
module to one predecessor -- but since matching is by declared role and not by
name, arbitrary consists and repeated wagon types already work. Renaming the
interfaces positionally (PRECHOD_PRED / PRECHOD_ZAD) would only make the
catalogue uniform and the model files self-describing; it is not required for
composition. Two nodes named identically within one module still cannot be
told apart, so the two roles must carry DIFFERENT names.

Known limitations
-----------------
* The walkway is used as authored: it is never shifted or trimmed, so its
  length and the position of EXIT1 within it are properties of the
  infrastructure. A consist longer than the walkway is not detected.
* A trailing module whose rear interface goes unused keeps it as an
  ``exit_door``, i.e. occupants evacuate through the open rear of the train.
  The run warns about it; put a module with ``rear: null`` last instead.
* ``_attach_walkway`` generates the walkway as a straight strip of constant
  width: one refined vertex chain per edge, zipped into triangles. A curved
  or variable-width walkway is not supported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import yaml

from logging_setup import base_parser, log_run_header, setup_logging
from pathfinder_model import (Door, Edge, Node, PathfinderModel, Tri,
                              Vert, _num)

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_MODULES_YAML = CONFIG_DIR / "train_modules.yaml"

#: Sections that must be byte-identical across modules.
MUST_MATCH = ("[version]", "[component-restrictions]", "[attractor-filters]")

#: Lookup tables merged as an ordered union, with per-module index
#: remapping. Order matters: a table must be merged before anything that
#: references it, so the referencing rows can be rewritten to the merged
#: indices before they are deduplicated.
MERGED_LOOKUPS = ("[nodedisp]", "[distributions]", "[functions]",
                  "[occshapes]", "[profiles]", "[behaviors]")

#: Which merged table each integer-valued [profiles] key indexes into.
#: Anything integer-valued and absent from here is reported rather than
#: copied, because a stale index is a silent change of meaning, not an error
#: the solver will complain about.
PROFILE_INDEX_KEYS = {
    "OccProfile.SHAPE": "[occshapes]",
    "OccProfile.FUNDAMENTAL": "[functions]",
    "OccProfile.MAXVEL": "[distributions]",
    "OccProfile.SPEED_STAIR_DOWN": "[distributions]",
    "OccProfile.SPEED_STAIR_UP": "[distributions]",
    "OccProfile.SPEED_RAMP_DOWN": "[distributions]",
    "OccProfile.SPEED_RAMP_UP": "[distributions]",
    "OccProfile.ELEVATOR_WAIT_TIME_MAX": "[distributions]",
    "OccProfile.ELEVATOR_WAIT_TIME": "[distributions]",
    "OccProfile.LOCAL_TRAVEL_TIME_FACTOR": "[distributions]",
    "OccProfile.LOCAL_QUEUE_TIME_FACTOR": "[distributions]",
    "OccProfile.TAIL_TIME_FACTOR": "[distributions]",
    "OccProfile.PROP_SOCIAL_DIST": "[distributions]",
    "OccProfile.BOUNDARY_LAYER": "[distributions]",
    "OccProfile.PROP_SPACING": "[distributions]",
    "OccProfile.ACCEL_TIME": "[distributions]",
    "OccProfile.PERSIST_TIME": "[distributions]",
    "OccProfile.COLLISION_RESPONSE_TIME": "[distributions]",
    "OccProfile.MIN_SQUEEZE_FACTOR": "[distributions]",
    # Both are curve indices in [profiles] (Pathfinder 2026.2 documentation,
    # input file format, Table 12), unlike the literal values the same keys
    # carry on occupant rows.
    "OccProfile.CURR_DOOR_PREF": "[distributions]",
    "OccProfile.DIST_TRAVELLED_DOUBLE_DIST": "[distributions]",
}

#: Keys whose integer value is NOT a lookup index, so they are left alone.
PROFILE_LITERAL_KEYS = frozenset({
    "OccProfile.PRINT_EXTRA_OUTPUT", "OccProfile.PRIORITY_LEVEL",
    "OccProfile.REQUIRES_ASSISTANCE", "OccProfile.OBEY_ONEWAY_DOORS",
})

#: TSI SRT (EU 1303/2014) caps how far anyone may have to walk in a tunnel
#: to reach a safe area. Applied to BOTH the exit spacing and the distance to
#: the first exit, since both add to that walk.
TSI_MAX_EXIT_DISTANCE = 500.0

#: [events] actions and the token position holding a NODE id.
EVENT_NODE_POS = {"close_door": 2, "change_door_dir": 4}


class AssemblyError(RuntimeError):
    """Raised when a consist cannot be composed."""


@dataclass
class Interface:
    """One end face of a wagon module."""

    node: int            # PRECHOD door node id (module-local)
    door: int            # index into [doors]
    room: int            # wagon room the door belongs to
    width: float
    plane_x: float
    verts: tuple[int, int]   # the two aperture verts, ordered by y


@dataclass
class WagonModule:
    kind: str
    path: Path
    model: PathfinderModel
    front: Interface | None
    rear: Interface | None

    @property
    def length(self) -> float:
        lo, hi = self.model.x_extent()
        return hi - lo


# --------------------------------------------------------------------------
# Module loading and interface detection
# --------------------------------------------------------------------------


def _prechod_nodes(model: PathfinderModel, token: str) -> list[int]:
    """Node ids whose name contains the interface token (prefix or suffix)."""
    token = token.upper()
    return model.node_index(lambda n: token in n.name.upper())


def _aperture_verts(model: PathfinderModel, plane_x: float, width: float,
                    tol: float) -> tuple[int, int]:
    """The two verts forming the aperture on an end plane.

    Requires exactly two, and their separation must match the declared door
    width -- that is what proves the end face IS the opening rather than a
    coincidence of two wall corners.
    """
    ids = model.verts_on_plane(plane_x, tol)
    if len(ids) != 2:
        raise AssemblyError(
            f"Expected exactly 2 verts on plane x={plane_x:.4f}, found "
            f"{len(ids)} ({ids}). The end face is not a clean aperture."
        )
    ids.sort(key=lambda i: model.verts[i].y)
    dy = abs(model.verts[ids[1]].y - model.verts[ids[0]].y)
    if abs(dy - width) > 1e-2:
        raise AssemblyError(
            f"Aperture on x={plane_x:.4f} spans {dy:.4f} m but the PRECHOD "
            f"door declares {width:.4f} m. Geometry and door disagree."
        )
    return ids[0], ids[1]


def _build_interface(model: PathfinderModel, node_id: int, plane_x: float,
                     tol: float) -> Interface:
    door_idx = model.door_for_node(node_id)
    if door_idx is None:
        raise AssemblyError(
            f"Interface node {node_id} ({model.nodes[node_id].name!r}) has no "
            "row in [doors]."
        )
    door = model.doors[door_idx]
    room = door.room_a if door.room_a is not None else door.room_b
    if room is None:
        raise AssemblyError(
            f"Interface door {door_idx} connects nothing (both rooms '-')."
        )
    return Interface(
        node=node_id,
        door=door_idx,
        room=room,
        width=door.width,
        plane_x=plane_x,
        verts=_aperture_verts(model, plane_x, door.width, tol),
    )


def load_module(kind: str, spec: dict, token: str, tol: float) -> WagonModule:
    """Load one wagon module and resolve its front/rear interfaces."""
    path = Path(spec["path"])
    if not path.is_absolute():
        path = (Path(__file__).resolve().parents[1] / path)
    if not path.is_file():
        raise AssemblyError(f"Module {kind!r}: file not found: {path}")

    model = PathfinderModel.from_file(path)
    x_lo, x_hi = model.x_extent()
    candidates = _prechod_nodes(model, token)
    by_name = {model.nodes[i].name: i for i in candidates}

    def resolve(role: str, plane_x: float) -> Interface | None:
        declared = spec.get(role)
        if declared in (None, "", "none"):
            return None
        if declared not in by_name:
            raise AssemblyError(
                f"Module {kind!r}: {role} interface declared as {declared!r} "
                f"but no such node. Interface nodes present: "
                f"{sorted(by_name)}"
            )
        return _build_interface(model, by_name[declared], plane_x, tol)

    front = resolve("front", x_lo)
    rear = resolve("rear", x_hi)

    unused = set(by_name) - {spec.get("front"), spec.get("rear")}
    if unused:
        logger.warning(
            "Module %r: interface nodes not assigned to a role: %s",
            kind, sorted(unused),
        )

    logger.info(
        "module %-10s L=%7.4f m  x=[%9.4f, %9.4f]  front=%-34s rear=%s",
        kind, x_hi - x_lo, x_lo, x_hi,
        model.nodes[front.node].name if front else "-",
        model.nodes[rear.node].name if rear else "-",
    )
    return WagonModule(kind=kind, path=path, model=model, front=front, rear=rear)


# --------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------


def _stable_hash(seed: int, instance: int, local_id: int, name: str) -> int:
    """Deterministic signed 64-bit node hash for one node of one instance.

    Repeating a wagon type would otherwise duplicate the hashes in
    [hierarchy], which is hash-addressed and must be unique. The node's
    module-local id is part of the key because a single module can hold two
    nodes with the SAME name -- gastro has two "ICE3neo_2trida_gastro_VYSTUP"
    rooms -- so (instance, name) alone still collides. Derived from the seed
    so a consist is reproducible.
    """
    key = f"{seed}|{instance}|{local_id}|{name}"
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _remap_behaviour_row(body: str, dist_map: dict[int, int],
                         module: str) -> str:
    """Point a behaviour's `wait ... curve N` at the merged distributions."""
    if "change_profile" in body:
        # Its argument is a [distributions] row that itself holds a
        # [profiles] index, so it cannot be remapped here without also
        # remapping the profile inside it. The walkway profile switch is
        # generated after merging (_commit_exit_on_walkway) for that reason.
        raise AssemblyError(
            f"module {module!r}: behaviour contains change_profile. Modules "
            "must not carry it; the assembler adds the walkway profile "
            "switch itself. Re-export the module without it."
        )

    def sub(m: "re.Match") -> str:
        old = int(m.group(2))
        if old not in dist_map:
            raise AssemblyError(
                f"module {module!r}: behaviour references distribution "
                f"{old}, which the module does not define"
            )
        return f"{m.group(1)}{dist_map[old]}"

    return re.sub(r"(curve )(\d+)", sub, body)


def _remap_occshape_row(body: str, dist_map: dict[int, int]) -> str:
    """Point an [occshapes] row's diameterdist at the merged distributions."""
    def sub(m: "re.Match") -> str:
        old = int(m.group(1))
        if old not in dist_map:
            raise AssemblyError(
                f"occshape references distribution {old}, which the module "
                f"does not define"
            )
        return f"diameterdist={dist_map[old]}"

    return re.sub(r"diameterdist=(\d+)", sub, body)


def _remap_profile_row(body: str, maps: dict[str, dict[int, int]],
                       module: str) -> str:
    """Point a [profiles] row's index-valued keys at the merged tables."""
    unknown: list[str] = []

    def sub(m: "re.Match") -> str:
        key, raw = m.group(1), m.group(2)
        table = PROFILE_INDEX_KEYS.get(key)
        if table is None:
            if key not in PROFILE_LITERAL_KEYS:
                unknown.append(key)
            return m.group(0)
        old = int(raw)
        mapping = maps[table]
        if old not in mapping:
            raise AssemblyError(
                f"module {module!r}: profile key {key} references index "
                f"{old} of {table}, which the module does not define"
            )
        return f'"{key}":{mapping[old]}'

    out = re.sub(r'"(OccProfile\.[A-Z_]+)":(\d+)(?![\d.])', sub, body)
    if unknown:
        logger.warning(
            "module %r: integer-valued profile key(s) %s are not classified "
            "as index or literal; copied verbatim, which is WRONG if they "
            "index a merged table. Add them to PROFILE_INDEX_KEYS or "
            "PROFILE_LITERAL_KEYS.", module, sorted(set(unknown)))
    return out


#: Occupancy is expressed against the occupant count the module ships with,
#: which is its seat capacity. Only removal is possible, so the factor is
#: capped at 1.0.
MAX_LOAD_FACTOR = 1.0


#: Per-occupant keys that Pathfinder REQUIRES; removing either one makes the
#: parser fail. Established by removing each in turn.
REQUIRED_OCCUPANT_KEYS = ("OccProfile.REAC_TIME",
                          "OccProfile.DIST_TRAVELLED_DOUBLE_DIST")

#: Removed for a Monte Carlo run so the profile's distribution is drawn
#: afresh. Only MAXVEL: PRIORITY_LEVEL and CURR_DOOR_PREF can also go, but
#: they are not what the campaign varies and dropping them shifted RSET on
#: their own (477.7 and 467.8 against 480.5).
RESAMPLED_OCCUPANT_KEYS = ("OccProfile.MAXVEL",)


def write_run_variants(model_path: Path, n_runs: int, seed: int,
                       out_dir: Path | None = None,
                       runs: Iterable[int] | None = None) -> list[Path]:
    """Write `n_runs` Monte Carlo variants of one scenario model.

    Each variant gets a fresh unique rseed and orientSeed for every
    occupant, and has the materialised MAXVEL removed so the profile's
    speed distribution is drawn again.

    `runs` restricts the output to the given run numbers (1-based) so a
    single deadlocked run can be redrawn in place with another `seed`;
    the run keeps its number and directory, only its per-occupant seeds
    change. Default is every run from 1 to `n_runs`.

    The two edits do different work, measured. rseed alone already varies
    the pre-movement time, which is drawn from [distributions] at run time,
    and conflict resolution: 161 of 163 exit times move, by 77-88 s on
    average. It does NOT vary speed, because MAXVEL is written per occupant
    and overrides the profile. Removing MAXVEL alone changes nothing at all,
    since Pathfinder redraws the same value from the same rseed. Together
    they give 162 distinct speeds instead of 128, and roughly triple the
    RSET spread: sd 1.6 % for rseed alone against 5.4 % for both, over six
    runs of one scenario.

    Returns the paths written, one directory per run so the solver's output
    files do not collide.
    """
    if n_runs < 1:
        raise AssemblyError(f"n_runs must be at least 1, got {n_runs}")
    text = model_path.read_text(encoding="utf-8")
    m = re.search(r"(?ms)^\[occupants\]\n(.*?)(?=^\[)", text)
    if not m:
        raise AssemblyError(f"{model_path.name} has no [occupants] section")
    rows = [r for r in m.group(1).splitlines() if r.strip()]
    if not rows:
        raise AssemblyError(f"{model_path.name} has no occupants")
    for key in REQUIRED_OCCUPANT_KEYS:
        if f'"{key}"' not in rows[0]:
            logger.warning(
                "occupant rows lack %s, which Pathfinder requires; runs may "
                "fail to parse", key)

    base = out_dir or model_path.parent / "runs"
    stem = model_path.stem
    written: list[Path] = []
    selected = sorted(set(runs)) if runs is not None else range(1, n_runs + 1)
    for run in selected:
        if not 1 <= run <= n_runs:
            raise AssemblyError(f"run {run} outside 1..{n_runs}")
        # A string seed is hashed with SHA-512 inside Random, so the
        # variant is the same in every process. The earlier tuple hash
        # included a str and was salted per interpreter (PYTHONHASHSEED),
        # which made the per-occupant seeds unreproducible from the log.
        rng = random.Random(f"{seed}:{run}:{stem}")
        out_rows = []
        for row in rows:
            for key in RESAMPLED_OCCUPANT_KEYS:
                row = re.sub(rf',"{re.escape(key)}":"[^"]*"', "", row)
            # 62 bits keeps the value inside a signed 64-bit long, which is
            # what the exporter writes.
            row = re.sub(r'"rseed":-?\d+',
                         lambda _: f'"rseed":{rng.getrandbits(62)}', row)
            row = re.sub(r'"orientSeed":-?\d+',
                         lambda _: f'"orientSeed":{rng.getrandbits(62)}', row)
            out_rows.append(row)
        body = "\n".join(out_rows) + "\n"
        variant = text[:m.start(1)] + body + text[m.end(1):]
        # The solver names its outputs from [param]; give each run its own
        # so 30 runs in 30 directories cannot overwrite one another.
        # Both spellings appear in [param]: "2000.pfd" and
        # "2000_summary.txt". The underscore form goes first, otherwise the
        # dot form leaves it untouched and thirty runs write one summary.
        variant = variant.replace(f'"{stem}_', f'"{stem}_r{run:02d}_')
        variant = variant.replace(f'"{stem}.', f'"{stem}_r{run:02d}.')

        d = base / f"r{run:02d}"
        d.mkdir(parents=True, exist_ok=True)
        target = d / f"{stem}_r{run:02d}.txt"
        target.write_text(variant, encoding="utf-8", newline="\n")
        (d / f"{stem}_r{run:02d}_views.json").write_text(
            "[]", encoding="utf-8")
        written.append(target)
    logger.info("%s: %d Monte Carlo behu (novy rseed a orientSeed, MAXVEL "
                "pretazen z profilu), seed %d", stem, len(written), seed)
    return written


def module_capacity(module: WagonModule) -> int:
    """Occupants the module was authored with, i.e. its seat capacity."""
    return len(module.model.occupants)


def _protected_profiles(module: WagonModule,
                        profiles: dict | None) -> set[int]:
    """Local profile indices that thinning must not touch."""
    names = set(non_evacuating_names(profiles))
    out: set[int] = set()
    for i, row in enumerate(module.model.lookup("[profiles]")):
        m = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if m and m.group(1) in names:
            out.add(i)
    return out


def allocate_occupancy(capacities: Sequence[int], load_factor: float,
                       rng: "random.Random", dispersion: float = 60.0,
                       min_factor: float = 0.5) -> list[int]:
    """Split load_factor * total capacity across wagons, exactly.

    Dirichlet weights over the capacity shares, so the consist total is what
    LoadFactor asked for while individual wagons differ -- which is what
    CountOccPerWagonStd and CountOccPerWagonMax are there to describe.

    Every wagon is held within [min_factor, 1.0] of its own capacity. That
    bound and full coverage of the LoadFactor range cannot both give free
    dispersion: at LoadFactor == min_factor every wagon must sit exactly on
    the floor, and at 1.0 exactly on its capacity, so unevenness is largest
    in the middle of the range and vanishes at both ends. Without the floor
    a half-loaded consist produced wagons at 0 to 13 % of capacity, which is
    not a half-loaded train.

    Lower `dispersion` means more uneven wagons. Unevenness is worth
    keeping: measured at a fixed total, LoadFactor 0.80 gave 665.4 s evenly
    loaded against 723.8 s extremely unevenly, so the train-level factor
    alone does not determine RSET. The value is a design-of-experiment
    choice covering the input space, not a physical parameter.
    """
    caps = list(capacities)
    total_cap = sum(caps)
    if total_cap == 0:
        return [0] * len(caps)

    lf = min(max(load_factor, 0.0), MAX_LOAD_FACTOR)
    target = int(round(lf * total_cap))
    floors = [int(math.ceil(min_factor * c)) for c in caps]
    lo, hi = sum(floors), total_cap
    if not lo <= target <= hi:
        target = max(lo, min(target, hi))
        logger.info("LoadFactor %.3f is outside what the floors allow; "
                    "target clamped to %d of %d", load_factor, target,
                    total_cap)

    shares = [c / total_cap for c in caps]
    weights = [rng.gammavariate(max(dispersion * s, 1e-6), 1.0)
               for s in shares]
    wsum = sum(weights) or 1.0
    weights = [w / wsum for w in weights]

    counts = [min(caps[i], max(floors[i], int(round(target * weights[i]))))
              for i in range(len(caps))]
    residual = target - sum(counts)
    guard = 0
    while residual != 0 and guard < 20000:
        guard += 1
        order = sorted(range(len(caps)), key=lambda i: rng.random())
        moved = False
        for i in order:
            if residual > 0 and counts[i] < caps[i]:
                counts[i] += 1
                residual -= 1
                moved = True
            elif residual < 0 and counts[i] > floors[i]:
                counts[i] -= 1
                residual += 1
                moved = True
            if residual == 0:
                break
        if not moved:
            break
    if residual != 0:
        raise AssemblyError(
            f"could not place {residual} occupants within capacities {caps} "
            f"and floors {floors} for LoadFactor {load_factor}"
        )
    return counts


def thin_wagon(module: WagonModule, keep: int, rng: "random.Random",
               profiles: dict | None = None) -> int:
    """Reduce a module's occupants to `keep`, chosen at random.

    Returns how many were removed. Protected profiles are kept whatever
    `keep` says, so a request below their count cannot delete them; the
    caller is told by the return value being smaller than expected.
    """
    occs = module.model.occupants
    protected_idx = _protected_profiles(module, profiles)
    protected = [o for o in occs
                 if o.data.get("profile") in protected_idx]
    movable = [o for o in occs if o.data.get("profile") not in protected_idx]

    room = max(0, keep - len(protected))
    if room >= len(movable):
        return 0
    order = sorted(range(len(movable)), key=lambda i: rng.random())
    keep_set = set(order[:room])
    kept_movable = [o for i, o in enumerate(movable) if i in keep_set]

    # Original file order is preserved: ids are renumbered globally during
    # the merge, but keeping the order stable keeps diffs readable.
    keep_ids = {id(o) for o in kept_movable} | {id(o) for o in protected}
    module.model.occupants = [o for o in occs if id(o) in keep_ids]
    return len(occs) - len(module.model.occupants)


def _merge_lookups(modules: Iterable[WagonModule]) -> tuple[
    dict[str, list[str]], dict[str, list[dict[int, int]]]
]:
    """Ordered-union merge of the module-local lookup tables.

    Returns the merged rows per section and, per section, one old->new index
    map per module. Sections are processed in MERGED_LOOKUPS order so that a
    table is merged before its referrers, and each referring row is rewritten
    to the merged indices BEFORE deduplication -- otherwise two rows that
    mean the same thing under different local indices stay separate, and two
    that read alike mean different things.
    """
    modules = list(modules)
    merged: dict[str, list[str]] = {}
    maps: dict[str, list[dict[int, int]]] = {}

    for section in MERGED_LOOKUPS:
        rows: list[str] = []
        index_of: dict[str, int] = {}
        per_module: list[dict[int, int]] = []
        for mi, mod in enumerate(modules):
            local: dict[int, int] = {}
            for i, body in enumerate(mod.model.lookup(section)):
                if section == "[occshapes]":
                    body = _remap_occshape_row(
                        body, maps["[distributions]"][mi])
                elif section == "[behaviors]":
                    body = _remap_behaviour_row(
                        body, maps["[distributions]"][mi], mod.kind)
                elif section == "[profiles]":
                    body = _remap_profile_row(
                        body,
                        {t: maps[t][mi] for t in
                         ("[occshapes]", "[functions]", "[distributions]")},
                        mod.kind,
                    )
                if section == "[behaviors]":
                    # Two fields must not decide identity. `goto room` holds
                    # module-local room ids and is rewritten globally by
                    # _rebuild_behaviour. `color` is cosmetic and each module
                    # picked its own, which alone kept four copies of every
                    # behaviour alive through the union.
                    key = re.sub(r"goto room [\d,\s]+", "goto room *",
                                 " ".join(body.split()))
                    key = re.sub(r'"color":\[[^]]*\],?', "", key)
                else:
                    key = " ".join(body.split())
                if key not in index_of:
                    index_of[key] = len(rows)
                    rows.append(body)
                local[i] = index_of[key]
            per_module.append(local)
        merged[section] = rows
        maps[section] = per_module
        if any(m != {i: i for i in m} for m in per_module):
            logger.info("%s remapped (union of %d rows)", section, len(rows))
        else:
            logger.info("%s identical across modules (%d rows)",
                        section, len(rows))
    return merged, maps


def _check_must_match(modules: list[WagonModule]) -> None:
    """Every module that HAS one of these sections must agree on its content.

    A module may legitimately omit a section: the walkway module carries no
    [profiles], [functions] or [distributions] because it holds no occupants,
    and only one floor. Absence therefore contributes nothing; only two
    non-empty and differing versions are an error, because that would mean the
    modules came from different setups and merging them would change
    simulation semantics.
    """
    for section in MUST_MATCH:
        seen: dict[tuple[str, ...], str] = {}
        for mod in modules:
            rows = tuple(" ".join(l.split())
                         for l in mod.model.raw.get(section, []) if l.strip())
            if not rows:
                logger.debug("%s: module %r omits the section", section, mod.kind)
                continue
            if rows in seen:
                continue
            if seen:
                other_rows, other_kind = next(iter(seen.items()))
                raise AssemblyError(
                    f"Section {section} differs between modules "
                    f"{other_kind!r} and {mod.kind!r}. These were not exported "
                    "from the same setup; merging them would change simulation "
                    f"semantics.\n  {other_kind}: {list(other_rows)}\n"
                    f"  {mod.kind}: {list(rows)}"
                )
            seen[rows] = mod.kind
    logger.info("sections consistent across modules: %s", ", ".join(MUST_MATCH))


def _union_named_rows(modules: list[WagonModule], section: str,
                      pattern: re.Pattern) -> list[str]:
    """Union rows of a name-keyed section, first occurrence wins.

    Used for [floors] and [composites]: the walkway module declares only
    "Floor 0,0 m" while wagons declare two floors, so the merged model needs
    the union rather than either one.
    """
    rows: list[str] = []
    names: set[str] = set()
    for mod in modules:
        for line in mod.model.raw.get(section, []):
            if not line.strip():
                continue
            match = pattern.match(line.strip())
            key = match.group(1) if match else line.strip()
            if key not in names:
                names.add(key)
                rows.append(line.strip())
    return rows


def load_walkway(spec: dict) -> WagonModule:
    """Load the walkway module.

    It is NOT a wagon in series: it runs alongside the consist at z = 0.5 and
    its own y band, and it carries no PRECHOD interfaces. It is attached by
    re-pointing each wagon's boarding door at its room, so it has no front or
    rear.
    """
    path = Path(spec["path"])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.is_file():
        raise AssemblyError(f"Walkway module: file not found: {path}")
    model = PathfinderModel.from_file(path)
    lo, hi = model.x_extent()
    logger.info(
        "walkway    L=%8.3f m  x=[%9.3f, %9.3f]  rooms=%d verts=%d",
        hi - lo, lo, hi,
        len({t.room for t in model.navmesh}), len(model.verts),
    )
    return WagonModule(kind="walkway", path=path, model=model,
                       front=None, rear=None)


def assemble(consist: list[str], catalogue: dict, name: str, seed: int = 42,
             token: str = "PRECHOD", tol: float = 1e-2,
             walkway_spec: dict | None = None,
             walkway_params: "WalkwayParams | None" = None,
             profiles: dict | None = None,
             occupancy: "Sequence[int] | None" = None,
             occupancy_seed: int | None = None,
             population: dict | None = None,
             premovement: dict | None = None) -> PathfinderModel:
    """Compose a consist and return the merged model."""
    if not consist:
        raise AssemblyError("Empty consist.")

    for kind in consist:
        if kind not in catalogue:
            raise AssemblyError(f"Unknown wagon type {kind!r}.")
    modules = [load_module(kind, catalogue[kind], token, tol)
               for kind in consist]

    if occupancy is not None:
        if len(occupancy) != len(modules):
            raise AssemblyError(
                f"occupancy has {len(occupancy)} entries for "
                f"{len(modules)} wagons"
            )
        rng = random.Random(occupancy_seed
                            if occupancy_seed is not None else seed)
        for mod, keep in zip(modules, occupancy):
            cap = module_capacity(mod)
            removed = thin_wagon(mod, keep, rng, profiles)
            logger.info("occupancy %-10s %3d / %3d  (-%d)", mod.kind,
                        cap - removed, cap, removed)

    walkway = load_walkway(walkway_spec) if walkway_spec else None
    all_modules = modules + ([walkway] if walkway else [])

    _check_must_match(all_modules)
    merged_lookups, lookup_maps = _merge_lookups(all_modules)

    for i, (a, b) in enumerate(zip(modules, modules[1:])):
        if a.rear is None:
            raise AssemblyError(
                f"Module {a.kind!r} at position {i} has no rear interface, so "
                f"{b.kind!r} cannot be attached behind it."
            )
        if b.front is None:
            raise AssemblyError(
                f"Module {b.kind!r} at position {i+1} has no front interface, "
                f"so it cannot follow {a.kind!r}."
            )
    if modules[-1].rear is not None:
        logger.info(
            "Last module %r exposes an unused rear interface %r; it will be "
            "closed at t=0 so occupants cannot evacuate through the open rear "
            "end of the train.",
            modules[-1].kind, modules[-1].model.nodes[modules[-1].rear.node].name,
        )

    out = PathfinderModel()
    out.order = list(modules[0].model.order)
    for section in out.order:
        out.raw[section] = list(modules[0].model.raw.get(section, []))
    for section, rows in merged_lookups.items():
        out.raw[section] = [f"{i}: {body}" for i, body in enumerate(rows)]

    vert_maps: list[dict[int, int]] = []
    node_maps: list[dict[int, int]] = []
    wagon_vestibules: list[list[int]] = []   # per wagon: its VYSTUP room ids
    wagon_x: list[tuple[float, float]] = []  # per wagon: x extent after shift
    occ_wagon: list[int] = []                # per occupant: its wagon index
    x_cursor = 0.0
    dropped_nodes: set[tuple[int, int]] = set()   # (module idx, node id)
    weld_log: list[str] = []

    for idx, mod in enumerate(modules):
        model = mod.model
        x_lo, x_hi = model.x_extent()
        dx = 0.0 if idx == 0 else x_cursor - x_lo

        # Which of this module's verts are absorbed by the previous seam.
        absorbed: dict[int, int] = {}
        if idx > 0:
            prev, prev_iface = modules[idx - 1], modules[idx - 1].rear
            assert prev_iface is not None and mod.front is not None
            prev_map = vert_maps[idx - 1]
            src = mod.front.verts                       # this module's front
            dst = tuple(prev_map[v] for v in prev_iface.verts)
            # Pair by y; both were sorted ascending on construction.
            for s, d in zip(src, dst):
                absorbed[s] = d
            resid = max(
                abs((model.verts[s].y) - out.verts[d].y) for s, d in zip(src, dst)
            )
            if resid > tol:
                raise AssemblyError(
                    f"Seam {prev.kind}|{mod.kind}: aperture verts differ in y "
                    f"by {resid:.4f} m, above tolerance {tol:.4f}. Modules are "
                    "not y-aligned at this interface."
                )
            weld_log.append(
                f"{prev.kind:>10s} | {mod.kind:<10s} x={x_cursor:9.4f}  "
                f"dy_resid={resid*1000:5.2f} mm"
            )

        # Verts.
        vmap: dict[int, int] = {}
        for i, v in enumerate(model.verts):
            if i in absorbed:
                vmap[i] = absorbed[i]
                continue
            vmap[i] = len(out.verts)
            out.verts.append(Vert(v.x + dx, v.y, v.z))
        vert_maps.append(vmap)

        # Nodes. The successor's front PRECHOD node is redundant once welded.
        drop = set()
        if idx > 0 and mod.front is not None:
            drop.add(mod.front.node)
            dropped_nodes.add((idx, mod.front.node))
        nmap: dict[int, int] = {}
        disp_map = lookup_maps["[nodedisp]"][idx]
        for i, n in enumerate(model.nodes):
            if i in drop:
                continue
            nmap[i] = len(out.nodes)
            out.nodes.append(
                Node(
                    name=n.name,
                    disp=disp_map.get(n.disp, n.disp) if n.disp >= 0 else n.disp,
                    f2=n.f2,
                    hash=_stable_hash(seed, idx, i, n.name),
                    path=n.path,
                )
            )
        node_maps.append(nmap)
        wagon_vestibules.append(sorted(
            nmap[i] for i, n in enumerate(model.nodes)
            if i in nmap and _is_vestibule(n.name)))
        wagon_x.append((x_lo + dx, x_hi + dx))

        # Doors.
        for i, d in enumerate(model.doors):
            if idx > 0 and mod.front is not None and i == mod.front.door:
                continue                      # collapsed into the seam door
            room_a = d.room_a
            room_b = d.room_b
            if (idx < len(modules) - 1 and mod.rear is not None
                    and i == mod.rear.door):
                # This is the seam door: connect both wagon rooms.
                nxt = modules[idx + 1]
                assert nxt.front is not None
                room_a = mod.rear.room
                room_b = None                 # filled after the next module
                out.doors.append(
                    Door(node=nmap[d.node], width=d.width,
                         room_a=nmap[room_a], room_b=-(idx + 1),
                         rest=list(d.rest))
                )
                continue
            out.doors.append(
                Door(
                    node=nmap[d.node],
                    width=d.width,
                    room_a=nmap[room_a] if room_a is not None else None,
                    room_b=nmap[room_b] if room_b is not None else None,
                    rest=list(d.rest),
                )
            )

        # Edges.
        for e in model.edges:
            if e.door_node is not None and e.door_node in drop:
                continue
            out.edges.append(
                Edge(
                    kind=e.kind,
                    v1=vmap[e.v1],
                    v2=vmap[e.v2],
                    door_node=nmap[e.door_node] if e.door_node is not None else None,
                )
            )

        # No seam edge is created here: the predecessor's rear PRECHOD already
        # carries an "exit_door" edge on its rear-plane verts, which survives
        # renumbering above. The successor's front PRECHOD edge is dropped
        # with its node. What remains is to reclassify the surviving edge from
        # exit_door to door, which _normalise_door_edge_kinds does once every
        # connection is known.

        # Navmesh.
        for t in model.navmesh:
            out.navmesh.append(
                Tri(room=nmap[t.room], state=t.state,
                    v1=vmap[t.v1], v2=vmap[t.v2], v3=vmap[t.v3])
            )

        # Occupants.
        prof_map = lookup_maps["[profiles]"][idx]
        for occ in model.occupants:
            data = dict(occ.data)
            new = type(occ)(data)
            new.offset_x(dx)
            new.data["id"] = len(out.occupants)
            if "profile" in new.data:
                new.data["profile"] = prof_map.get(
                    new.data["profile"], new.data["profile"]
                )
            # Was `= 0`, which was safe while every module had one
            # "Goto Any Exit" behaviour at index 0. With per-profile
            # behaviours it handed all occupants celo's index 0, which is
            # Senior, so every adult would have descended with a 3.65 s
            # delay. Remap through this module's own map instead; the
            # profile pairing is then enforced by
            # _pair_behaviours_to_profiles.
            beh_map = lookup_maps["[behaviors]"][idx]
            old_beh = new.data.get("behavior")
            if old_beh in beh_map:
                new.data["behavior"] = beh_map[old_beh]
            out.occupants.append(new)
            occ_wagon.append(idx)

        # Events reference NODE ids.
        for tokens in model.events:
            action = tokens[1] if len(tokens) > 1 else ""
            pos = EVENT_NODE_POS.get(action)
            if pos is None or pos >= len(tokens):
                logger.warning("Unhandled [events] row, copied verbatim: %s",
                               " ".join(tokens))
                out.events.append(list(tokens))
                continue
            old = int(tokens[pos])
            if old in drop:
                continue
            new_tokens = list(tokens)
            new_tokens[pos] = str(nmap[old])
            out.events.append(new_tokens)

        x_cursor = (x_hi + dx) if idx > 0 else x_hi
        logger.debug("after %s: x_cursor=%.4f", mod.kind, x_cursor)

    # Resolve the seam doors' second room now that all node maps exist.
    for door in out.doors:
        if isinstance(door.room_b, int) and door.room_b < 0:
            following = -door.room_b
            nxt = modules[following]
            assert nxt.front is not None
            door.room_b = node_maps[following][nxt.front.room]

    # Close an unused trailing interface. It stays an exit_door aperture in
    # the geometry -- the wagon really does end in an open gangway -- but a
    # close_door event at t=0 stops occupants using it, which is exactly how
    # the modules already handle the track-side "_down" doors.
    if modules[-1].rear is not None:
        tail = node_maps[-1][modules[-1].rear.node]
        out.events.append(["0.0", "close_door", str(tail), "-1.0"])
        logger.info("tail interface closed: close_door on node %d (%s)",
                    tail, out.nodes[tail].name)

    if walkway is not None:
        # Captured before the walkway is added, so it is the TRAIN extent:
        # the exit origin is anchored to the leading wagon's nose.
        train_lo, train_hi = out.x_extent()
        _attach_walkway(out, walkway, walkway_spec or {}, len(modules),
                        lookup_maps, tol,
                        walkway_params or WalkwayParams(),
                        train_lo, train_hi)

    out.raw["[floors]"] = [
        f"{i}: {row.split(':', 1)[1].strip()}"
        for i, row in enumerate(
            _union_named_rows(all_modules, "[floors]",
                              re.compile(r'^\d+:\s*"([^"]*)"'))
        )
    ]

    _normalise_door_edge_kinds(out)
    _renumber_node_f2(out)
    _rebuild_behaviour(out, modules[0],
                       lookup_maps["[distributions]"][0])
    # Composition first: the behaviour pairing below then follows each
    # occupant's NEW profile. The other order would leave every reassigned
    # occupant with its old profile's descent delay.
    out.population_mix = _apply_population_mix(
        out, profiles, population,
        seed if occupancy_seed is None else occupancy_seed)
    out.premovement = _apply_premovement(out, profiles, premovement)
    _pair_behaviours_to_profiles(out, profiles)
    _apply_profile_colors(out, profiles)
    out.parked_occupants = _park_wheelchair_occupants(out, profiles)
    _commit_exit_on_walkway(out, (walkway_spec or {}).get("profile_on_walkway"))
    # Last of the behaviour edits: it copies each finished behaviour per wagon.
    _localise_vestibules(out, wagon_vestibules, occ_wagon, wagon_x,
                         (walkway_spec or {}).get("vestibule_neighbour_gap"))
    _rebuild_param(out, name)
    _rebuild_hierarchy(out, modules[0])

    logger.info("weld seams:")
    for line in weld_log:
        logger.info("  %s", line)
    lo, hi = out.x_extent()
    logger.info(
        "consist %r: %d wagons, L=%.4f m, x=[%.4f, %.4f], %d occupants, "
        "%d verts, %d nodes, %d doors, %d edges, %d tris",
        name, len(modules), hi - lo, lo, hi, len(out.occupants),
        len(out.verts), len(out.nodes), len(out.doors), len(out.edges),
        len(out.navmesh),
    )
    return out


@dataclass
class WalkwayParams:
    """Parametric walkway geometry.

    The near edge -- the one the train's boarding doors open onto -- is fixed
    by the wagon modules and is never moved. ``width`` therefore grows the
    walkway AWAY from the train.

    The walkway runs BOTH WAYS from the train with fixed extents, so
    occupants can turn either direction: ``length_ahead`` in front of the
    nose and ``length_behind`` past the rear.

    Exactly TWO exits are modelled: the first one ahead of the nose and the
    first one behind the rear. Everything further away is left out, because
    that is the decision that drives evacuation -- occupants take the nearest
    way out, and apertures beyond the first were carrying no traffic at
    realistic spacings.

    They are placed by the tunnel's exit SPACING and by where the train
    stopped between them, not by two independent distances. The spacing is an
    infrastructure property (300-500 m in railway practice); the position is
    the random part. Parametrising it this way enforces the physical
    constraint that the two distances and the train length must add up to the
    spacing -- two independent distances could produce 480 m ahead AND 480 m
    behind, an implied spacing of 1352 m that corresponds to no real tunnel.

    An exit may therefore lie ALONGSIDE the train, which is not an edge case
    but the normal situation for a long consist: a 392 m train in a tunnel
    with 350 m spacing always straddles a cross-passage. A distance is then
    negative, meaning that far inside the train's span.

    Each exit can be marked unavailable. An unavailable exit is still BUILT and
    then shut by a close_door event at t = 0, the same way the modules handle
    the track-side doors. That keeps the geometry constant across a scenario
    pair and leaves the availability visible in the results the way
    CONTEXT.md 5.3 detects it: Total_Use > 0.

    CAVEAT, measured: "only the first exit each way matters" holds at wide
    spacings but NOT at narrow ones. Sweeping a grid on a 16-wagon consist,
    the number of apertures that actually carried people was 2 at 200-400 m
    spacing but 6 at 50 m, 9 at 35 m and 21 at 10 m. Restricting the model to
    two exits therefore changes the physics in the 35-100 m band -- see the
    ExitStep note in features_train.yaml, which recorded that band as the
    informative one.
    """

    length_ahead: float = 1000.0
    length_behind: float = 1000.0
    width: float = 1.20
    exit_spacing: float = 400.0
    train_offset_ratio: float = 0.5
    exit_ahead_available: bool = True
    exit_behind_available: bool = True
    exit_width: float = 3.0
    exit_side: str = "auto"
    margin: float = 20.0
    #: Longest walkway mesh segment along x [m]. A mesh discretisation
    #: setting, not a scenario variable: it must not change the physics, only
    #: keep Pathfinder's steering out of sliver triangles (see _attach_walkway).
    max_segment: float = 1.0
    #: Refine only the walked stretch: from the outer end of the train or of
    #: the exit, whichever lies further out, plus this pad [m]. Beyond it the
    #: walkway is a dead end that no occupant entered in 50 test runs, and it
    #: is left unsubdivided. None refines the whole walkway. Measured with
    #: pad 20 m against the whole walkway (paired runs): the same behaviour
    #: (RSET median difference 0 s) and 14 % less solver time.
    refine_pad: float | None = None

    @classmethod
    def from_spec(cls, spec: dict) -> "WalkwayParams":
        geom = dict((spec or {}).get("geometry") or {})
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(geom) - known
        if unknown:
            raise AssemblyError(
                f"Unknown walkway geometry key(s) {sorted(unknown)}; "
                f"known: {sorted(known)}"
            )
        return cls(**geom)

    def validate(self) -> None:
        if self.width <= 0:
            raise AssemblyError(f"walkway width must be > 0, got {self.width}")
        if self.exit_width <= 0:
            raise AssemblyError(
                f"exit width must be > 0, got {self.exit_width}"
            )
        if self.max_segment <= 0:
            raise AssemblyError(
                f"max_segment must be > 0, got {self.max_segment}"
            )
        if self.refine_pad is not None and self.refine_pad < 0:
            raise AssemblyError(
                f"refine_pad must be >= 0 or null, got {self.refine_pad}"
            )
        if self.exit_spacing <= self.exit_width:
            raise AssemblyError(
                f"exit_spacing ({self.exit_spacing}) must exceed exit_width "
                f"({self.exit_width})."
            )
        if self.exit_spacing > TSI_MAX_EXIT_DISTANCE:
            raise AssemblyError(
                f"exit_spacing {self.exit_spacing:.1f} m exceeds the "
                f"{TSI_MAX_EXIT_DISTANCE:.0f} m limit (TSI SRT, EU 1303/2014)."
            )
        if not 0.0 <= self.train_offset_ratio <= 1.0:
            raise AssemblyError(
                f"train_offset_ratio must be in [0, 1], got "
                f"{self.train_offset_ratio}"
            )
        if not (self.exit_ahead_available or self.exit_behind_available):
            raise AssemblyError(
                "Both exits are unavailable, so nobody can leave the tunnel. "
                "At most one may be shut."
            )
        for field in ("length_ahead", "length_behind"):
            if getattr(self, field) <= 0:
                raise AssemblyError(
                    f"{field} must be > 0, got {getattr(self, field)}"
                )
        if self.exit_side not in ("auto", "far", "near"):
            raise AssemblyError(
                f"exit_side must be 'auto', 'far' or 'near', got "
                f"{self.exit_side!r}"
            )
        if self.exit_side != "near" and self.width < self.exit_width:
            logger.warning(
                "exit_width %.2f m exceeds the walkway width %.2f m; the exit "
                "aperture is wider than the corridor leading to it, so the "
                "walkway is the binding bottleneck and the exit never is.",
                self.exit_width, self.width,
            )
        self.check_feature_ranges()

    #: Walkway parameter -> the feature whose declared range governs it.
    #: These are SCENARIO VARIABLES, so their bounds belong in
    #: features_train.yaml with a normative citation, not in this file.
    FEATURE_OF = {
        "width": "WidthWalkway",
        "exit_width": "WidthStationExit",
        "exit_spacing": "ExitSpacing",
        "train_offset_ratio": "TrainOffsetRatio",
    }

    def check_feature_ranges(self) -> None:
        """Hold the scenario variables to their declared feature ranges.

        The ranges live in features_train.yaml behind data_validation, which
        CONTEXT.md 5.2 makes the single source of thresholds. Without this the
        generator could happily build a 0.3 m walkway that the trained model
        would then be asked to predict for -- geometry outside the declared
        validity domain, produced by our own pipeline.
        """
        try:
            import data_validation as dv
        except Exception as exc:                      # config problems only
            logger.warning("Feature ranges unavailable (%s); not checked.", exc)
            return

        for field, feature in self.FEATURE_OF.items():
            bounds = dv.MODEL_VALIDITY_RANGES.get(feature)
            if bounds is None:
                logger.warning(
                    "Feature %r declares no range; %s unchecked.",
                    feature, field,
                )
                continue
            value = getattr(self, field)
            lo, hi = bounds
            if not lo <= value <= hi:
                raise AssemblyError(
                    f"{field} = {value:g} is outside the declared range of "
                    f"{feature} [{lo:g}, {hi:g}] (features_train.yaml). "
                    "Either the scenario is out of the model's validity "
                    "domain, or the range needs widening with a normative "
                    "source."
                )


def _template_exit_side(model: PathfinderModel, exit_node: int,
                        near_y: float, tol: float) -> str:
    """Which walkway edge the template module puts its exit on.

    Read it rather than hard-code it: the side is a modelling decision the
    author makes in Pathfinder, and it has already changed once. Detecting it
    means moving the exit in the model is enough -- no code edit follows.
    """
    for e in model.edges:
        if e.door_node != exit_node:
            continue
        y = model.verts[e.v1].y
        return "near" if abs(y - near_y) <= tol else "far"
    logger.warning(
        "Template exit has no edge; defaulting to the far edge."
    )
    return "far"


def walkway_extent(params: WalkwayParams, train_lo: float,
                   train_hi: float) -> tuple[float, float]:
    """Walkway spanning both ways from the train, with fixed extents.

    It reaches ``length_ahead`` past the nose and ``length_behind`` past the
    rear, so evacuation can go either direction rather than being forced
    forward. Both are properties of the modelled tunnel section, not
    something that grows with exit spacing.
    """
    return train_lo - params.length_ahead, train_hi + params.length_behind


def exit_positions(params: WalkwayParams, train_lo: float, train_hi: float,
                   walkway_lo: float, walkway_hi: float
                   ) -> tuple[list[tuple[float, float, str, bool]],
                              dict[str, float]]:
    """Place the two exits from the tunnel spacing and the train's position.

    Geometry, with ``w`` the aperture width, ``L`` the train length and
    ``S`` the spacing (start of one aperture to start of the next):

        gap = S - w - L          free length to share between the two ends
        dist_ahead  = ratio * gap
        dist_behind = (1 - ratio) * gap

    So the two distances plus the train plus one aperture always add up to
    the spacing -- the constraint that two independent distances could break.

    ``gap`` goes NEGATIVE when the train is longer than the spacing, and that
    is the normal case for a long consist: a 392 m train with 350 m spacing
    gives gap = -45 m, so both apertures lie inside the train's span and both
    distances are negative. A negative distance means "that far in from that
    end of the train", and occupants near it walk out sideways rather than
    along the walkway.

    Returns ``(exits, distances)`` with each exit as
    ``(x_start, x_end, name, available)``.
    """
    w = params.exit_width
    train_len = train_hi - train_lo
    gap = params.exit_spacing - w - train_len
    dist_ahead = params.train_offset_ratio * gap
    dist_behind = gap - dist_ahead

    ahead_start = train_lo - dist_ahead - w
    behind_start = train_hi + dist_behind
    if abs((behind_start - ahead_start) - params.exit_spacing) > 1e-6:
        raise AssemblyError(
            f"Placement is inconsistent: apertures {behind_start - ahead_start:.3f}"
            f" m apart but spacing asks for {params.exit_spacing:.3f} m."
        )

    exits = [
        (ahead_start, ahead_start + w, "EXIT_AHEAD",
         params.exit_ahead_available),
        (behind_start, behind_start + w, "EXIT_BEHIND",
         params.exit_behind_available),
    ]
    for start, end, name, _ in exits:
        if start < walkway_lo or end > walkway_hi:
            raise AssemblyError(
                f"{name} at x=[{start:.1f}, {end:.1f}] falls outside the "
                f"walkway [{walkway_lo:.1f}, {walkway_hi:.1f}]. Increase "
                "length_ahead / length_behind."
            )

    def alongside(start: float, end: float) -> bool:
        return end > train_lo and start < train_hi

    usable = [(d, name, start, end)
              for d, (start, end, name, avail) in zip((dist_ahead, dist_behind),
                                                      exits) if avail]
    # An exit alongside the train is reachable from the nearest boarding door,
    # so the walk along the walkway is ~0 regardless of the signed distance.
    nearest = min(0.0 if alongside(start, end) else max(d, 0.0)
                  for d, name, start, end in usable)
    distances = {
        "spacing": params.exit_spacing,
        "ahead": dist_ahead,
        "behind": dist_behind,
        "gap": gap,
        "nearest_usable": nearest,
        "count_available": float(len(usable)),
        "count_alongside": float(sum(1 for start, end, _, _ in exits
                                     if alongside(start, end))),
    }
    return exits, distances


def _walkway_chain(lo: float, hi: float,
                   apertures: list[tuple[float, float]],
                   max_segment: float,
                   refine: tuple[float, float] | None = None) -> list[float]:
    """x positions of one walkway edge's vertex chain.

    The chain contains the walkway ends and every aperture end on this edge.
    Each free stretch between them is split evenly into segments no longer
    than ``max_segment``. An aperture is never subdivided: it has to remain a
    single mesh edge, because Pathfinder opens a door only where a triangle
    edge equals the aperture.

    With ``refine = (r0, r1)``, only stretches inside [r0, r1] are split.
    r0 and r1 become chain points themselves unless they fall inside an
    aperture.
    """
    for a1, a2 in apertures:
        if not lo <= a1 < a2 <= hi:
            raise AssemblyError(
                f"Aperture x=[{a1:.3f}, {a2:.3f}] lies outside the walkway "
                f"[{lo:.3f}, {hi:.3f}]."
            )
    ordered = sorted(apertures)
    for (a1, a2), (b1, b2) in zip(ordered, ordered[1:]):
        if b1 < a2 - 1e-9:
            raise AssemblyError(
                f"Apertures x=[{a1:.3f}, {a2:.3f}] and [{b1:.3f}, {b2:.3f}] "
                "overlap on the same walkway edge."
            )
    fixed = {lo, hi, *(x for ap in apertures for x in ap)}
    if refine is not None:
        fixed |= {r for r in refine if lo < r < hi
                  and not any(a1 < r < a2 for a1, a2 in apertures)}
    fixed = sorted(fixed)
    inside = {(round(a1, 9), round(a2, 9)) for a1, a2 in apertures}
    chain = [fixed[0]]
    for a, b in zip(fixed, fixed[1:]):
        if b - a < 1e-9:
            continue
        in_range = refine is None or (a >= refine[0] - 1e-9
                                      and b <= refine[1] + 1e-9)
        if in_range and (round(a, 9), round(b, 9)) not in inside:
            n = max(1, math.ceil((b - a) / max_segment - 1e-9))
            chain += [a + (b - a) * k / n for k in range(1, n)]
        chain.append(b)
    return chain


def _attach_walkway(out: PathfinderModel, walkway: WagonModule, spec: dict,
                    n_wagons: int, lookup_maps: dict, tol: float,
                    params: WalkwayParams, train_lo: float,
                    train_hi: float) -> None:
    """Generate the walkway from parameters and connect the train to it.

    The walkway module is used as a TEMPLATE, not transplanted: its room
    node, exit node and door row supply the naming and display fields, while
    the strip itself -- extent, width, vertex chain, walls and triangles -- is
    generated so width and exit spacing can be varied. Its own 800 m of
    geometry is discarded.

    The strip is built from two vertex chains, one per edge, zipped into
    triangles. Every portal therefore spans the walkway width and is roughly
    perpendicular to the direction of travel. A fan triangulation here made
    occupants weave and cost 55 % on RSET; see the module docstring.

    Each chain is refined so that no segment exceeds ``params.max_segment``.
    The previous strip used only the mandatory breakpoints, which left
    triangles up to 948 m long with a ~2 deg tip at a boarding-door corner.
    In scenarios_v5/2031 r29, occupants 618 and 472 stepped off the train
    right at such a tip, with 5-18 m of free walkway ahead. Each one then
    stalled for 100-150 s in a 1 s stop-go cycle (0.25 s at ~0.03 m/s, then
    0.75 s standing) and locked the column behind it. A paired test
    (scenarios_test_lavka_E) confirmed the cause. Unsubdivided: 45 such
    stalls, all starting at boarding doors, RSET +77 s median. 1 m: none.

    Coarser is not safe either. The paired test scenarios_test_lavka_F
    measured abreast locks: two same-direction occupants crawling side by
    side with free walkway ahead, >= 20 s. 1 m: 71 s in 10 runs. 3 m:
    1168 s. 3 m with vertices facing across the strip: 1373 s, one run
    +430 s RSET. Unsubdivided: 3054 s. The door-corner stalls returned at
    3 m as well. The 1 m mesh does add lateral swinging in queues: +20 %
    swings >= 5 cm against 3 m, and +4 m (2 %) mean walked distance per
    occupant over the same paired runs. RSET is unchanged (median 1107 s
    against 1103 s).

    Fine segments cost solver time (about 2x at 1 m).
    ``params.refine_pad`` therefore limits refinement to the walked stretch.
    Beyond the exits the walkway is a dead end that nobody entered in 40
    test runs.

    The chains are separate because an aperture must stay ONE mesh edge.
    A breakpoint from the other edge must never split it. In the old shared
    chain, a far-edge exit landed inside a near-edge boarding door
    (scenarios_v5/2004). The door was then walled off from the walkway side,
    and occupants were trapped. Points that would fall strictly inside an
    aperture on a chain are simply left out of that chain.
    """
    model = walkway.model
    room_name = spec.get("room", "LAVKA")
    pattern = re.compile(spec.get("connect_doors", r"_up_.*door$"))
    params.validate()

    room_locals = [i for i, n in enumerate(model.nodes) if n.name == room_name]
    if len(room_locals) != 1:
        raise AssemblyError(
            f"Walkway module must contain exactly one room named "
            f"{room_name!r}, found {len(room_locals)}."
        )
    room_local = room_locals[0]
    exit_locals = [i for i in range(len(model.nodes)) if i != room_local]
    if not exit_locals:
        raise AssemblyError(
            "Walkway module has no exit node to use as a template."
        )
    exit_local = exit_locals[0]
    exit_door_tpl = model.doors[model.door_for_node(exit_local)] \
        if model.door_for_node(exit_local) is not None else None
    if exit_door_tpl is None:
        raise AssemblyError(
            f"Walkway template exit {model.nodes[exit_local].name!r} has no "
            "row in [doors]."
        )

    near_y = min(v.y for v in model.verts)
    level_z = min(v.z for v in model.verts)
    far_y = near_y + params.width

    if params.exit_side == "auto":
        params.exit_side = _template_exit_side(model, exit_local, near_y, tol)
        logger.info("exit_side auto -> %r (podle modulu lavky)",
                    params.exit_side)
    disp_map = lookup_maps["[nodedisp]"][n_wagons]

    def add_node(tpl: Node, name: str, index: int) -> int:
        out.nodes.append(Node(
            name=name,
            disp=disp_map.get(tpl.disp, tpl.disp) if tpl.disp >= 0 else tpl.disp,
            f2=tpl.f2,
            hash=_stable_hash(0, n_wagons, index, name),
            path=tpl.path.split("->", 1)[0] + "->" + name
            if "->" in tpl.path else name,
        ))
        return len(out.nodes) - 1

    walkway_room = add_node(model.nodes[room_local], room_name, 0)

    # ---- boarding-door apertures already present on the near edge --------
    boarding: list[tuple[float, float, int, int]] = []   # x1, x2, v1, v2
    for door in out.doors:
        node_name = out.nodes[door.node].name
        if not pattern.search(node_name):
            continue
        if door.room_a is not None and door.room_b is not None:
            continue                       # already connected to something
        for e in out.edges:
            if e.door_node != door.node:
                continue
            p1, p2 = out.verts[e.v1], out.verts[e.v2]
            if abs(p1.y - near_y) > tol or abs(p2.y - near_y) > tol:
                raise AssemblyError(
                    f"Boarding door {node_name!r} sits at y={p1.y:.4f}, not on "
                    f"the walkway near edge y={near_y:.4f}."
                )
            lo_x, hi_x = sorted((p1.x, p2.x))
            v_lo, v_hi = (e.v1, e.v2) if p1.x <= p2.x else (e.v2, e.v1)
            boarding.append((lo_x, hi_x, v_lo, v_hi))
        if door.room_b is None:
            door.room_b = walkway_room
        else:
            door.room_a = walkway_room
    if not boarding:
        raise AssemblyError(
            f"No boarding door matched {pattern.pattern!r}; the walkway would "
            f"be unreachable. Door nodes present: "
            f"{sorted({n.name for n in out.nodes})}"
        )
    boarding.sort()

    # ---- exits ------------------------------------------------------------
    lo, hi = walkway_extent(params, train_lo, train_hi)
    exit_specs, exit_dist = exit_positions(params, train_lo, train_hi, lo, hi)
    exits = [(e1, e2) for e1, e2, _, _ in exit_specs]

    if params.exit_side == "near":
        for (ex1, ex2, name, _) in exit_specs:
            for (b1, b2, _, _) in boarding:
                if ex1 < b2 and b1 < ex2:
                    raise AssemblyError(
                        f"{name} at x=[{ex1:.2f}, {ex2:.2f}] overlaps the "
                        f"boarding door at x=[{b1:.2f}, {b2:.2f}]. Move the "
                        "exits to the far edge (exit_side: far) or change "
                        "exit_spacing / train_offset_ratio."
                    )

    # ---- vertex chains ----------------------------------------------------
    near_apertures = [(b1, b2) for b1, b2, _, _ in boarding]
    far_apertures: list[tuple[float, float]] = []
    if params.exit_side == "far":
        far_apertures += exits
    else:
        near_apertures += exits
    # Walked stretch: occupants board along the whole train and leave by the
    # exits, so they stay between the outermost train end or exit.
    refine = None
    if params.refine_pad is not None:
        refine = (min(train_lo, *(e1 for e1, _ in exits)) - params.refine_pad,
                  max(train_hi, *(e2 for _, e2 in exits)) + params.refine_pad)
    near_x = _walkway_chain(lo, hi, near_apertures, params.max_segment, refine)
    far_x = _walkway_chain(lo, hi, far_apertures, params.max_segment, refine)

    # Near-edge verts reuse the wagons' aperture verts -- sharing them is what
    # stitches the two navmeshes together.
    near_lookup = {round(v_lo_x, 6): v for v_lo_x, _, v, _ in boarding}
    near_lookup.update({round(v_hi_x, 6): v for _, v_hi_x, _, v in boarding})

    near_v: dict[float, int] = {}
    far_v: dict[float, int] = {}
    for x in near_x:
        existing = near_lookup.get(round(x, 6))
        if existing is not None:
            near_v[x] = existing
        else:
            near_v[x] = len(out.verts)
            out.verts.append(Vert(x, near_y, level_z))
    for x in far_x:
        far_v[x] = len(out.verts)
        out.verts.append(Vert(x, far_y, level_z))

    # ---- exit nodes, doors and apertures ---------------------------------
    aperture_near = {frozenset((near_v[b1], near_v[b2]))
                     for b1, b2, _, _ in boarding}
    aperture_far: set[frozenset] = set()
    side_v = far_v if params.exit_side == "far" else near_v

    for i, (e1, e2, name, available) in enumerate(exit_specs, start=1):
        node = add_node(model.nodes[exit_local], name, i)
        out.doors.append(Door(node=node, width=params.exit_width,
                              room_a=walkway_room, room_b=None,
                              rest=list(exit_door_tpl.rest)))
        v1, v2 = side_v[e1], side_v[e2]
        out.edges.append(Edge(kind="exit_door", door_node=node, v1=v1, v2=v2))
        if params.exit_side == "far":
            aperture_far.add(frozenset((v1, v2)))
        else:
            aperture_near.add(frozenset((v1, v2)))
        if not available:
            # Built, then shut at t=0 -- the same mechanism the modules use
            # for the track-side doors. The geometry is identical to the
            # available variant, so a scenario pair differs only in what
            # occupants may use, and Total_Use == 0 records it in the results.
            out.events.append(["0.0", "close_door", str(node), "-1.0"])
            logger.info("  %s marked UNAVAILABLE (close_door at t=0)", name)

    # ---- walls, end caps and triangles -----------------------------------
    for a, b in zip(near_x, near_x[1:]):
        if frozenset((near_v[a], near_v[b])) not in aperture_near:
            out.edges.append(Edge(kind="boundary", v1=near_v[a], v2=near_v[b]))
    for a, b in zip(far_x, far_x[1:]):
        if frozenset((far_v[a], far_v[b])) not in aperture_far:
            out.edges.append(Edge(kind="boundary", v1=far_v[a], v2=far_v[b]))
    out.edges.append(Edge(kind="boundary", v1=near_v[lo], v2=far_v[lo]))
    out.edges.append(Edge(kind="boundary", v1=near_v[hi], v2=far_v[hi]))

    # Zipper: walk both chains left to right, always closing the triangle
    # whose new vertex lies further back. Consecutive chain points become
    # triangle edges, so every aperture is exactly one edge of one triangle.
    # Orientation matches the old strip: CCW with near_y < far_y.
    i = j = 0
    n_tris = 0
    while i < len(near_x) - 1 or j < len(far_x) - 1:
        if j == len(far_x) - 1 or (i < len(near_x) - 1
                                   and near_x[i + 1] <= far_x[j + 1]):
            tri = (near_v[near_x[i]], near_v[near_x[i + 1]], far_v[far_x[j]])
            i += 1
        else:
            tri = (near_v[near_x[i]], far_v[far_x[j + 1]], far_v[far_x[j]])
            j += 1
        out.navmesh.append(Tri(room=walkway_room, state="open",
                               v1=tri[0], v2=tri[1], v3=tri[2]))
        n_tris += 1

    logger.info(
        "walkway generated: x=[%.1f, %.1f] = %.1f m ahead + %.1f m train + "
        "%.1f m behind, width %.2f m (y %.4f -> %.4f), %d boarding doors",
        lo, hi, params.length_ahead, train_hi - train_lo,
        params.length_behind, params.width, near_y, far_y, len(boarding),
    )
    logger.info(
        "  exits: %d x %.2f m on the %s edge, spacing %.1f m "
        "(TSI limit %.0f m), train offset %.2f",
        len(exit_specs), params.exit_width, params.exit_side,
        params.exit_spacing, TSI_MAX_EXIT_DISTANCE, params.train_offset_ratio,
    )
    for e1, e2, name, available in exit_specs:
        inside = e2 > train_lo and e1 < train_hi
        logger.info("    %-11s x=[%.1f, %.1f]  %-28s %s", name, e1, e2,
                    "ALONGSIDE the train" if inside else "clear of the train",
                    "available" if available else "UNAVAILABLE (shut at t=0)")
    logger.info(
        "  train %.1f m, gap %.1f m -> ahead %.1f m, behind %.1f m; "
        "nearest usable %.1f m (%d of 2 available, %d alongside)",
        train_hi - train_lo, exit_dist["gap"], exit_dist["ahead"],
        exit_dist["behind"], exit_dist["nearest_usable"],
        int(exit_dist["count_available"]), int(exit_dist["count_alongside"]),
    )
    logger.info("  mesh: %d near + %d far verts, %d triangles, "
                "max segment %.2f m over %s", len(near_x), len(far_x), n_tris,
                params.max_segment,
                f"x=[{refine[0]:.1f}, {refine[1]:.1f}]" if refine
                else "the whole walkway")

    # The spacing is what is set, so check the spacing; the two distances
    # follow from it and are reported, not asked for.
    starts = sorted(e1 for e1, _, _, _ in exit_specs)
    got_spacing = starts[1] - starts[0]
    if abs(got_spacing - params.exit_spacing) > 1e-6:
        raise AssemblyError(
            f"Apertures are {got_spacing:.3f} m apart but exit_spacing asks "
            f"for {params.exit_spacing:.3f} m."
        )
    # Realised distances are dataset features, so hand them back on the model
    # rather than re-deriving them downstream.
    out.exit_distances = dict(exit_dist)


def integrity_check(model: PathfinderModel, n_wagons: int) -> list[str]:
    """Structural self-check of a composed model.

    Renumbering is the part of composition that fails silently: a stale vert
    or node id still parses and still loads, it just puts geometry in the
    wrong place. These assertions are cheap and catch that class of bug
    before the file reaches Pathfinder.
    """
    problems: list[str] = []
    n_v, n_n = len(model.verts), len(model.nodes)

    for i, e in enumerate(model.edges):
        for label, v in (("v1", e.v1), ("v2", e.v2)):
            if not 0 <= v < n_v:
                problems.append(f"[edges] {i}: {label}={v} mimo 0..{n_v-1}")
        if e.door_node is not None and not 0 <= e.door_node < n_n:
            problems.append(f"[edges] {i}: door_node={e.door_node} mimo rozsah")

    for i, t in enumerate(model.navmesh):
        if not 0 <= t.room < n_n:
            problems.append(f"[navmesh] {i}: room={t.room} mimo rozsah")
        for label, v in (("v1", t.v1), ("v2", t.v2), ("v3", t.v3)):
            if not 0 <= v < n_v:
                problems.append(f"[navmesh] {i}: {label}={v} mimo rozsah")

    for i, d in enumerate(model.doors):
        if not 0 <= d.node < n_n:
            problems.append(f"[doors] {i}: node={d.node} mimo rozsah")
        for label, r in (("room_a", d.room_a), ("room_b", d.room_b)):
            if r is not None and not 0 <= r < n_n:
                problems.append(f"[doors] {i}: {label}={r} mimo rozsah")
        if d.room_a is not None and d.room_a == d.room_b:
            problems.append(f"[doors] {i}: spojuje mistnost samu se sebou")

    door_nodes = [d.node for d in model.doors]
    dupes = {n for n in door_nodes if door_nodes.count(n) > 1}
    if dupes:
        problems.append(f"[doors] vice radku na tentyz uzel: {sorted(dupes)}")

    hashes = [n.hash for n in model.nodes]
    if len(set(hashes)) != len(hashes):
        dup = {h for h in hashes if hashes.count(h) > 1}
        problems.append(
            f"[nodes] duplicitni hash u {len(dup)} uzlu - [hierarchy] je "
            "hashem adresovana, duplikat ji rozbije"
        )

    # Every wagon join must have produced exactly one INTERIOR aperture.
    # An unused interface on the last wagon legitimately stays exit_door, so
    # only kind == "door" counts as a join.
    seams = sum(
        1 for e in model.edges
        if e.kind == "door" and e.door_node is not None
        and "PRECHOD" in model.nodes[e.door_node].name.upper()
    )
    if seams != n_wagons - 1:
        problems.append(
            f"vnitrnich apertur rozhrani: {seams}, ocekavano {n_wagons - 1} "
            f"({n_wagons} vozu)"
        )

    # Orphan verts would mean the offset was applied to unused geometry.
    used = set()
    for e in model.edges:
        used.update((e.v1, e.v2))
    for t in model.navmesh:
        used.update((t.v1, t.v2, t.v3))
    orphans = set(range(n_v)) - used
    if orphans:
        problems.append(f"{len(orphans)} verts neodkazovanych z hran ani navmesh")

    # Unambiguous mesh defects. These are the only mesh properties worth
    # failing on: whether a mesh ROUTES well is not decidable from geometry
    # alone (the hand-built consist routes acceptably despite two 800 m fans),
    # so quality is reported by mesh_report and judged visually or by an
    # actual run -- see tools/validate_consist.py.
    seen_tris: dict[frozenset, int] = {}
    edge_use: dict[tuple[int, frozenset], int] = {}
    for i, t in enumerate(model.navmesh):
        vs = (t.v1, t.v2, t.v3)
        if len(set(vs)) < 3:
            problems.append(
                f"[navmesh] {i}: degenerovany trojuhelnik, opakovany vert {vs}"
            )
            continue
        a, b, c = (model.verts[v] for v in vs)
        # 3D area. A projected 2D area would flag the ramps' vertical faces,
        # of which the hand-built consist has fourteen perfectly good ones:
        # a ramp wall spans z from 0.5 to 1.5 at constant y, so its XY
        # projection is a line.
        ux, uy, uz = b.x - a.x, b.y - a.y, b.z - a.z
        vx, vy, vz = c.x - a.x, c.y - a.y, c.z - a.z
        cross = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
        area2 = sum(k * k for k in cross) ** 0.5
        if area2 < 1e-9:
            problems.append(
                f"[navmesh] {i}: nulova plocha ve 3D (verty {vs} v mistnosti "
                f"{model.nodes[t.room].name!r})"
            )
        key = frozenset(vs)
        if key in seen_tris:
            problems.append(
                f"[navmesh] {i}: duplikat trojuhelniku {seen_tris[key]}"
            )
        else:
            seen_tris[key] = i
        for pair in ((t.v1, t.v2), (t.v2, t.v3), (t.v3, t.v1)):
            k = (t.room, frozenset(pair))
            edge_use[k] = edge_use.get(k, 0) + 1
    for (room, pair), count in edge_use.items():
        if count > 2:
            problems.append(
                f"[navmesh] mistnost {model.nodes[room].name!r}: hrana "
                f"{sorted(pair)} sdilena {count} trojuhelniky (non-manifold)"
            )

    # Occupants must land inside the composed footprint.
    if model.occupants:
        lo, hi = model.x_extent()
        outside = [o for o in model.occupants if not lo - 1e-6 <= o.loc[0] <= hi + 1e-6]
        if outside:
            problems.append(
                f"{len(outside)} osob mimo rozsah soupravy x=[{lo:.3f},{hi:.3f}]"
            )

    # Mesh-level stitching. A door row saying "room A <-> room B" is not an
    # opening unless each room has a triangle whose EDGE is the aperture;
    # Pathfinder routes on the navmesh, not on the doors table. Checking only
    # the doors table (below) misses this entirely -- it is how a walkway
    # attached purely in the table passed as reachable while occupants could
    # not step onto it.
    #
    # Touching both aperture verts is NOT enough. If another breakpoint lands
    # strictly inside the aperture (a far-edge station exit overlapping a
    # boarding door in x), the room's triangles still reach both end verts,
    # but the aperture is split into two sub-edges that are written as walls.
    # The door is then shut on that side while the doors table still routes
    # occupants to it -- they walk up and get stuck (scenarios_v5/2004).
    # Exterior doors (one side "-") are checked for their one room, which is
    # what catches a station exit split the same way.
    room_edges: set[tuple[int, frozenset]] = set()
    for t in model.navmesh:
        for pair in ((t.v1, t.v2), (t.v2, t.v3), (t.v3, t.v1)):
            room_edges.add((t.room, frozenset(pair)))
    door_rows = {d.node: d for d in model.doors}
    for e in model.edges:
        if e.door_node is None:
            continue
        door = door_rows.get(e.door_node)
        if door is None:
            continue
        aperture = frozenset((e.v1, e.v2))
        for room in (door.room_a, door.room_b):
            if room is None or not 0 <= room < n_n:
                continue
            if (room, aperture) not in room_edges:
                a, b = model.verts[e.v1], model.verts[e.v2]
                problems.append(
                    f"dvere {model.nodes[e.door_node].name!r} "
                    f"x=[{min(a.x, b.x):.3f}, {max(a.x, b.x):.3f}] maji "
                    f"v [doors] mistnost {model.nodes[room].name!r}, ale "
                    "zadny jeji trojuhelnik nema aperturu jako hranu - "
                    "otvor je z te strany zazdeny"
                )

    # Room graph reachability: every room holding occupants must reach a room
    # with an exit_door. A composed model that looks fine but traps occupants
    # is the failure this catches.
    exit_rooms = set()
    for e in model.edges:
        if e.kind == "exit_door" and e.door_node is not None:
            for d in model.doors:
                if d.node == e.door_node:
                    exit_rooms.update(r for r in (d.room_a, d.room_b)
                                      if r is not None)
    if exit_rooms:
        adj: dict[int, set[int]] = {}
        for d in model.doors:
            if d.room_a is not None and d.room_b is not None:
                adj.setdefault(d.room_a, set()).add(d.room_b)
                adj.setdefault(d.room_b, set()).add(d.room_a)
        seen, stack = set(exit_rooms), list(exit_rooms)
        while stack:
            for nxt in adj.get(stack.pop(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        occupied = set()
        for occ in model.occupants:
            x, y, _ = occ.loc
            for t in model.navmesh:
                xs = [model.verts[v].x for v in (t.v1, t.v2, t.v3)]
                ys = [model.verts[v].y for v in (t.v1, t.v2, t.v3)]
                if min(xs) - 1e-6 <= x <= max(xs) + 1e-6 and                    min(ys) - 1e-6 <= y <= max(ys) + 1e-6:
                    occupied.add(t.room)
                    break
        trapped = sorted(occupied - seen)
        if trapped:
            problems.append(
                "mistnosti s osobami bez cesty k exitu: "
                + str([model.nodes[r].name for r in trapped])
            )
    problems += _check_walkway_profiles(model)
    problems += _check_vestibules(model, n_wagons)
    return problems


def _check_vestibules(model: PathfinderModel, n_wagons: int) -> list[str]:
    """Each occupant's `goto room` must name vestibules, and not the whole train.

    The model does not record which wagon an occupant came from, so this
    checks what it can. Every listed room must exist and be a vestibule.
    In a multi-wagon train, no occupant may target every vestibule at once:
    that is the train-wide list _localise_vestibules replaces. A train where
    one wagon falls back to its only neighbour would trip this falsely; no
    ICE3neo consist does.
    """
    problems: list[str] = []
    rows = _section_rows(model, "[behaviors]")
    all_vest = {i for i, n in enumerate(model.nodes) if _is_vestibule(n.name)}
    seen: set[int] = set()
    for occ in model.occupants:
        b = occ.data.get("behavior")
        if not isinstance(b, int) or not 0 <= b < len(rows) or b in seen:
            continue
        seen.add(b)
        rooms = _goto_rooms(rows[b])
        if not rooms:
            continue
        bad = [r for r in rooms if r not in all_vest]
        if bad:
            problems.append(f"[behaviors] {b}: goto room {bad} nejsou "
                            "vystupni prostory (VYSTUP)")
        if n_wagons > 1 and len(all_vest) > 1 and set(rooms) == all_vest:
            problems.append(f"[behaviors] {b}: goto room obsahuje vsechny "
                            f"vystupni prostory vlaku ({len(rooms)}); osoby "
                            "by prechazely mezi vozy")
    return problems


def _check_walkway_profiles(model: PathfinderModel) -> list[str]:
    """Each change_profile must land on a faithful walkway copy.

    The copy may differ from its base profile only in NAME and the
    door-choice keys of WALKWAY_OVERRIDABLE_KEYS. Any other difference
    would change speed, size or steering when occupants step onto the
    walkway, and the model would still load without complaint. See
    _commit_exit_on_walkway.
    """
    problems: list[str] = []
    dists = _section_rows(model, "[distributions]")
    profs = []
    for row in _section_rows(model, "[profiles]"):
        try:
            profs.append(json.loads(row.strip()))
        except json.JSONDecodeError:
            profs.append(None)
    by_name = {p.get("OccProfile.NAME"): p for p in profs if p}
    for i, row in enumerate(_section_rows(model, "[behaviors]")):
        for d in re.findall(r"change_profile (\d+)", row):
            d = int(d)
            try:
                urn = json.loads(dists[d])["urn"]
                targets = [int(u["val"]) for u in urn]
            except (IndexError, KeyError, TypeError, ValueError):
                problems.append(f"chovani {i}: change_profile {d} neukazuje "
                                "na rozdeleni profilu (urn)")
                continue
            for t in targets:
                lav = profs[t] if 0 <= t < len(profs) else None
                if lav is None:
                    problems.append(f"chovani {i}: change_profile -> "
                                    f"neexistujici profil {t}")
                    continue
                name = lav.get("OccProfile.NAME", "")
                base = by_name.get(name.removesuffix(WALKWAY_PROFILE_SUFFIX))
                if not name.endswith(WALKWAY_PROFILE_SUFFIX) or base is None:
                    problems.append(f"chovani {i}: cilovy profil {name!r} "
                                    "nema zakladni profil")
                    continue
                ignore = {"OccProfile.NAME"} | WALKWAY_OVERRIDABLE_KEYS
                diff = sorted(k for k in set(base) | set(lav) if k not in ignore
                              and base.get(k) != lav.get(k))
                if diff:
                    problems.append(f"profil {name!r} se od zakladniho lisi "
                                    f"i v {diff} - na lavce by se zmenila "
                                    "rychlost/tvar/chovani")
    return problems


def mesh_report(model: PathfinderModel, top: int = 6) -> list[str]:
    """Per-room navmesh quality statistics, for eyeballing before a run.

    Deliberately informational, not pass/fail. The bug that made occupants
    weave along the walkway was a fan triangulation whose centre sat behind
    the direction of travel -- and the hand-built consist contains two such
    fans and still routes acceptably, so no static threshold separates good
    from bad here. What these numbers do is make the shape of a room's mesh
    visible, so a suspicious room can be opened in the GUI:

    * fan_share -- largest fraction of a room's triangles meeting at ONE
      vertex. 1.00 means a pure fan; a strip or grid sits far lower.
    * portal_max -- longest edge shared by two triangles of the room, i.e.
      the longest gate a route may have to aim through. Long portals are
      where steering has the most freedom to wander.
    * aspect_max -- longest edge divided by the triangle's shortest altitude.
      Slivers score high.
    """
    from collections import Counter

    rooms: dict[int, list[Tri]] = {}
    for t in model.navmesh:
        rooms.setdefault(t.room, []).append(t)

    rows = []
    for room, tris in rooms.items():
        incident = Counter()
        edge_use: dict[frozenset, int] = {}
        aspect_max = 0.0
        for t in tris:
            vs = (t.v1, t.v2, t.v3)
            incident.update(vs)
            for pair in ((t.v1, t.v2), (t.v2, t.v3), (t.v3, t.v1)):
                k = frozenset(pair)
                edge_use[k] = edge_use.get(k, 0) + 1
            a, b, c = (model.verts[v] for v in vs)
            sides = [
                ((b.x - a.x) ** 2 + (b.y - a.y) ** 2) ** 0.5,
                ((c.x - b.x) ** 2 + (c.y - b.y) ** 2) ** 0.5,
                ((a.x - c.x) ** 2 + (a.y - c.y) ** 2) ** 0.5,
            ]
            area = abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2
            longest = max(sides)
            if area > 1e-12:
                # shortest altitude = 2*area / longest side
                aspect_max = max(aspect_max, longest ** 2 / (2 * area))

        portal_max = 0.0
        for pair, count in edge_use.items():
            if count >= 2:
                u, v = tuple(pair)
                pu, pv = model.verts[u], model.verts[v]
                portal_max = max(
                    portal_max,
                    ((pu.x - pv.x) ** 2 + (pu.y - pv.y) ** 2) ** 0.5,
                )

        share = incident.most_common(1)[0][1] / len(tris) if tris else 0.0
        rows.append((model.nodes[room].name, len(tris), share, portal_max,
                     aspect_max))

    rows.sort(key=lambda r: (-r[2], -r[3]))
    lines = [
        f"{'mistnost':44s} {'tri':>5s} {'fan_share':>10s} "
        f"{'portal_max':>11s} {'aspect_max':>11s}"
    ]
    for name, n, share, portal, aspect in rows[:top]:
        lines.append(f"{name:44s} {n:5d} {share:10.2f} {portal:9.1f} m "
                     f"{aspect:11.0f}")
    if len(rows) > top:
        lines.append(f"... a dalsich {len(rows) - top} mistnosti")
    return lines


def _renumber_node_f2(out: PathfinderModel) -> None:
    """Make the nodes' second field unique again across the composed model.

    That field is -1 on almost every node; in the ICE3neo modules only the
    track-side "_down" doors carry a value, and each module numbers its own
    from 0. The hand-built consist instead numbers all six of them 0..5
    sequentially in node order, i.e. the value is model-global, not
    module-local.

    Copying the module-local values verbatim therefore produced duplicates
    (0,1,0,1,0,0 instead of 0..5). What the field indexes is not documented in
    the export, so this reproduces the reference's convention rather than
    inventing one -- uniqueness is cheap and matching the file that is known
    to work is the conservative choice.
    """
    counter = 0
    changed = []
    for node in out.nodes:
        if node.f2 < 0:
            continue
        if node.f2 != counter:
            changed.append((node.name, node.f2, counter))
        node.f2 = counter
        counter += 1
    if counter:
        logger.info("[nodes] f2 renumbered 0..%d over %d nodes (%d changed)",
                    counter - 1, counter, len(changed))
        for name, old, new in changed:
            logger.debug("  f2 %s: %d -> %d", name, old, new)


def _normalise_door_edge_kinds(out: PathfinderModel) -> None:
    """Reclassify every door edge from what it connects, not from its origin.

    In a standalone module the wagon's open end, its boarding doors and its
    track-side doors are all tagged ``exit_door`` -- correctly, because on its
    own the wagon has nowhere else to send occupants. Once modules are
    composed, an aperture that now joins TWO rooms is an interior door, while
    one that still faces the exterior stays an exit.

    The invariant is therefore: two rooms -> ``door``, one room ->
    ``exit_door``. Checked against the hand-built consist, where exactly the
    six track-side "_down" doors and EXIT1 remain exit_door, while the three
    PRECHOD interfaces and the six boarding doors are plain doors.

    Getting this wrong is not cosmetic: every aperture left as exit_door is a
    place occupants can leave the model, so a composed consist would report a
    far shorter evacuation than reality.
    """
    door_by_node = {d.node: d for d in out.doors}
    changed = {"to_door": 0, "to_exit": 0}
    for edge in out.edges:
        if edge.door_node is None:
            continue
        door = door_by_node.get(edge.door_node)
        if door is None:
            logger.warning(
                "Edge references door node %d (%r) with no [doors] row.",
                edge.door_node, out.nodes[edge.door_node].name,
            )
            continue
        interior = door.room_a is not None and door.room_b is not None
        want = "door" if interior else "exit_door"
        if edge.kind != want:
            changed["to_door" if want == "door" else "to_exit"] += 1
            edge.kind = want

    exits = [out.nodes[e.door_node].name for e in out.edges
             if e.kind == "exit_door" and e.door_node is not None]
    logger.info(
        "door edges normalised: %d exit_door->door, %d door->exit_door; "
        "%d exit(s) remain: %s",
        changed["to_door"], changed["to_exit"], len(exits), sorted(set(exits)),
    )


def _premovement_curves(out: PathfinderModel,
                        profiles: dict | None) -> set[int]:
    """Distribution indices used as the PRE-MOVEMENT wait.

    Found through the behaviours: the first `curve N` of an evacuating
    behaviour's script is its pre-movement wait. A later curve in the same
    script is the ramp descent delay and must not be touched, and neither
    must the parked profile's own constant.
    """
    parked = set()
    if profiles:
        parked = {str(spec.get("pathfinder_behavior") or "").strip()
                  for spec in profiles.values()
                  if not spec.get("evacuates", True)}
        parked |= {""}          # profiles with no behaviour at all
    found: set[int] = set()
    for row in out.lookup("[behaviors]"):
        name = re.search(r'"name":"([^"]*)"', row)
        script = re.search(r'"script":"([^"]*)"', row)
        if not name or not script:
            continue
        if name.group(1).strip() in parked:
            continue
        if "goto" not in script.group(1):
            # A script that never goes anywhere is a parking behaviour
            # whatever it is called.
            continue
        first = re.search(r"curve (\d+)", script.group(1))
        if first:
            found.add(int(first.group(1)))
    return found


def _apply_premovement(out: PathfinderModel, profiles: dict | None,
                       spec: dict | None) -> dict | None:
    """Rewrite the pre-movement distribution to the given parameters.

    `spec` carries mean and stDev as mu and sigma in log-seconds -- the
    convention of both Pathfinder's logNorm row and Lovreglio's fits --
    plus the truncation bounds. A falsy spec leaves the modules' own
    distribution alone.
    """
    if not spec:
        return None
    curves = _premovement_curves(out, profiles)
    if not curves:
        logger.warning("no pre-movement curve found in [behaviors]; "
                       "distribution left as exported")
        return None
    if len(curves) > 1:
        logger.warning("behaviours reference %d different pre-movement "
                       "curves %s; patching all of them", len(curves),
                       sorted(curves))

    rows = list(out.lookup("[distributions]"))
    patched = []
    for idx in sorted(curves):
        if idx >= len(rows):
            raise AssemblyError(
                f"behaviour references distribution {idx} but the merged "
                f"table has {len(rows)} rows")
        row = rows[idx]
        if '"logNorm"' not in row:
            raise AssemblyError(
                f"pre-movement curve {idx} is not a logNorm row but "
                f"{row!r}; refusing to overwrite it")
        new = row
        for key, val in (("mean", spec["mean"]), ("stDev", spec["stDev"]),
                         ("min", spec["min"]), ("max", spec["max"])):
            new = re.sub(rf'"{key}":"[^"]*"', f'"{key}":"{val} s"', new)
        rows[idx] = new
        patched.append(idx)
    out.raw["[distributions]"] = [f"{i}: {r}" for i, r in enumerate(rows)]
    logger.info("pre-movement %s: mu %.3f, sigma %.3f, truncace "
                "[%.1f; %.1f] s, median %.1f s (krivky %s)",
                spec.get("name", "?"), spec["mean"], spec["stDev"],
                spec["min"], spec["max"],
                math.exp(spec["mean"]), patched)
    return dict(spec)


#: Room ids in a behaviour's `goto room` action (script text).
GOTO_ROOM_RE = re.compile(r"goto room [\d,\s]+")

#: Appended to a behaviour's name for its per-wagon copy (1-based wagon).
VESTIBULE_BEHAVIOUR_TAG = " [vuz {:02d}]"


def _is_vestibule(name: str) -> bool:
    """True for a wagon's VYSTUP room: the walkway-level landing at the foot
    of a boarding-door ramp, which is what `goto room` targets."""
    return "VYSTUP" in name.upper()


def _goto_rooms(script: str) -> list[int]:
    """Room ids of the first `goto room` action, [] when there is none."""
    m = GOTO_ROOM_RE.search(script)
    if not m:
        return []
    return [int(t) for t in re.findall(r"\d+", m.group(0))]


def _rebuild_behaviour(out: PathfinderModel, template: WagonModule,
                       dist_map: dict[int, int] | None = None) -> None:
    """Rewrite the 'goto room ...' list to the composed model's exit rooms.

    The behaviour script hard-codes room ids. Copying it from a module would
    send occupants to rooms that no longer exist or, worse, to rooms that do
    exist but are the wrong ones -- a failure that does not raise.

    This sets EVERY vestibule of the train, which is only the starting point:
    _localise_vestibules then narrows each occupant's list to its own wagon.
    """
    rows = [r for r in out.lookup("[behaviors]") if r.strip()]
    if not rows:
        return
    exits = [i for i, n in enumerate(out.nodes) if _is_vestibule(n.name)]
    if not exits:
        logger.warning("No _VYSTUP rooms found; [behaviors] left as-is.")
        out.raw["[behaviors]"] = [f"{i}: {r}" for i, r in enumerate(rows)]
        return
    room_list = ", ".join(str(i) for i in exits)
    rewritten = []
    for row in rows:
        new = GOTO_ROOM_RE.sub(f"goto room {room_list}", row)
        rewritten.append(new)
    out.raw["[behaviors]"] = [f"{i}: {r}" for i, r in enumerate(rewritten)]
    logger.info("[behaviors] goto room -> %d exit rooms: %s",
                len(exits), room_list)


def vestibule_targets(wagon_vestibules: list[list[int]],
                      wagon_x: list[tuple[float, float]],
                      vest_x: dict[int, float],
                      neighbour_gap: float | None
                      ) -> tuple[list[list[int]], list[tuple[int, int, int]]]:
    """Vestibules each wagon's occupants may target: own, plus a neighbour's
    across a gangway that has no own vestibule near it.

    For each gangway of wagon w: if every own vestibule lies further than
    ``neighbour_gap`` from it, and the neighbour's vestibule nearest to the
    gangway is nearer to it than any own one, that single vestibule is
    added. None keeps own vestibules only.

    Why: in scenarios_v6 the single-door rear car back_1 has its vestibule
    17.4 m behind its front gangway, and the next car's vestibule is 1.2 m
    in front of it. With own vestibules only, all ~45 occupants queued down
    one aisle to one door, and about 1 run in 20 jammed there. 5 runs were
    stuck at max_time and one cleared after 3400 s. That was 0.49 % of
    back_1 runs, against 0.02 % in v3 with the train-wide list.

    The two cars at one gangway can never both qualify. That would need each
    one's vestibule to be nearer to the gangway than the other's. Flow
    through a gangway is therefore one-way, and no counterflow in the 0.77 m
    aperture is introduced. Two-door cars have vestibules about 1 m from both
    gangways, so they never qualify at any sensible gap.

    Returns (targets per wagon, [(wagon, neighbour, room added)]).
    """
    targets = [list(v) for v in wagon_vestibules]
    added: list[tuple[int, int, int]] = []
    if neighbour_gap is None:
        return targets, added
    for w, own in enumerate(wagon_vestibules):
        if not own:
            continue
        for nb, seam in ((w - 1, wagon_x[w][0]), (w + 1, wagon_x[w][1])):
            if not 0 <= nb < len(wagon_vestibules) or not wagon_vestibules[nb]:
                continue
            d_own = min(abs(vest_x[r] - seam) for r in own)
            if d_own <= neighbour_gap:
                continue
            room = min(wagon_vestibules[nb], key=lambda r: abs(vest_x[r] - seam))
            if abs(vest_x[room] - seam) < d_own and room not in targets[w]:
                targets[w].append(room)
                added.append((w, nb, room))
    return [sorted(t) for t in targets], added


def _localise_vestibules(out: PathfinderModel,
                         wagon_vestibules: list[list[int]],
                         occ_wagon: list[int],
                         wagon_x: list[tuple[float, float]] | None = None,
                         neighbour_gap: float | None = None) -> dict[int, int]:
    """Send every occupant to the vestibules of its OWN wagon.

    Why, measured: with the train-wide list from _rebuild_behaviour, Goto
    Rooms sends an occupant to "the Room that takes them the least amount
    of time to reach" (Technical Reference, Goto Rooms). That time includes
    the queues on the way but nothing after the vestibule. Occupants
    therefore walked whole wagons away from a busy door and then back along
    the walkway. In scenarios_test_lavka_D/9080 r01, 34 of 738 walked
    >= 20 m inside the train away from the exit they finally used, at most
    92 m: from x=242 to the vestibule at x=149, then 214 m back past their
    start. Once the walkway itself was fixed, these occupants made up 37 of
    the last 70 to leave across 10 runs.

    Each single-wagon module lists only its own vestibules, so the
    train-wide list was a side effect of composition, not a calibrated
    choice. Choosing between the wagon's own doors (two in standard_2 and
    gastro_2) stays, by queue as calibrated. Door switching inside the
    wagon is intended; switching on the walkway is handled by
    _commit_exit_on_walkway.

    Fallback: a wagon without any vestibule borrows those of the nearest
    wagon(s) that have one, both neighbours on a tie. It is logged as a
    warning. No ICE3neo module needs it.

    With ``neighbour_gap`` set (walkway spec key vestibule_neighbour_gap),
    a single-door car also gets the neighbour's vestibule across a gangway
    it has no own vestibule near. This is the back_1 jam fix; see
    vestibule_targets.

    Implementation: every (behaviour, wagon) pair in use gets its own row
    named "<behaviour> [vuz NN]". The first pair keeps the original index,
    so the original row is never left orphaned. Call this after all other
    behaviour edits so that the copies inherit them.

    Returns {wagon index: occupants relocated}.
    """
    if len(occ_wagon) != len(out.occupants):
        raise AssemblyError(
            f"occupant-to-wagon map has {len(occ_wagon)} entries for "
            f"{len(out.occupants)} occupants; an occupant was added or removed "
            "after composition"
        )
    have = [w for w, rooms in enumerate(wagon_vestibules) if rooms]
    if not have:
        logger.warning("no VYSTUP rooms in any wagon; goto room left train-wide")
        return {}
    targets: list[list[int]] = []
    for w, rooms in enumerate(wagon_vestibules):
        if not rooms:
            gap = min(abs(j - w) for j in have)
            near = [j for j in have if abs(j - w) == gap]
            rooms = sorted(r for j in near for r in wagon_vestibules[j])
            logger.warning("wagon %d has no VYSTUP room; its occupants use "
                           "those of wagon(s) %s", w + 1, [j + 1 for j in near])
        targets.append(rooms)
    if neighbour_gap is not None:
        if wagon_x is None or len(wagon_x) != len(wagon_vestibules):
            raise AssemblyError("vestibule_neighbour_gap needs the wagon extents")
        pts: dict[int, list[float]] = {}
        for t in out.navmesh:
            pts.setdefault(t.room, []).extend(
                out.verts[v].x for v in (t.v1, t.v2, t.v3))
        vest_x = {r: sum(pts[r]) / len(pts[r]) for rooms in wagon_vestibules
                  for r in rooms}
        own_only = [t if wagon_vestibules[w] else [] for w, t in
                    enumerate(targets)]
        extended, added = vestibule_targets(own_only, wagon_x, vest_x,
                                            neighbour_gap)
        targets = [e if wagon_vestibules[w] else targets[w]
                   for w, e in enumerate(extended)]
        for w, nb, room in added:
            logger.info("vestibules wagon %02d: + %d of wagon %02d across the "
                        "gangway (own vestibule > %.1f m from it)",
                        w + 1, room, nb + 1, neighbour_gap)

    rows = _section_rows(out, "[behaviors]")
    base = list(rows)
    copies: dict[tuple[int, int], int] = {}
    kept: set[int] = set()
    counts: dict[int, int] = {}
    for occ, w in zip(out.occupants, occ_wagon):
        b = occ.data.get("behavior")
        if not isinstance(b, int) or not 0 <= b < len(base) \
                or not GOTO_ROOM_RE.search(base[b]):
            continue                     # parked, or no goto room at all
        if (b, w) not in copies:
            row = GOTO_ROOM_RE.sub(
                "goto room " + ", ".join(str(r) for r in targets[w]),
                base[b], count=1)
            row = re.sub(r'"name":"([^"]*)"',
                         lambda m: m.group(0)[:-1]
                         + VESTIBULE_BEHAVIOUR_TAG.format(w + 1) + '"',
                         row, count=1)
            if b not in kept:
                kept.add(b)
                rows[b] = row
                copies[(b, w)] = b
            else:
                rows.append(row)
                copies[(b, w)] = len(rows) - 1
        occ.data["behavior"] = copies[(b, w)]
        counts[w] = counts.get(w, 0) + 1
    out.raw["[behaviors]"] = [f"{i}: {r}" for i, r in enumerate(rows)]
    for w in sorted(counts):
        logger.info("vestibules wagon %02d: rooms %s, %3d occupants",
                    w + 1, targets[w], counts[w])
    logger.info("goto room per wagon: %d occupants, [behaviors] %d -> %d rows",
                sum(counts.values()), len(base), len(rows))
    return counts


# Profile name marking occupants who are not modelled as self-evacuating.
# Assisted evacuation is deliberately out of scope, so these occupants stay
# put for the whole run instead of walking to an exit at ambulant speed --
# which is what happened while they shared behaviour 0, and was physically
# impossible (78.8-115.8 s against a 267.7 s population average).
# Fallback only. The name comes from occupant_profiles.yaml -- the profile
# whose `evacuates` is false -- so a GUI rename is a config edit rather than
# a code edit. It was "OOSPO" in the first export and is "Wheelchair" now,
# and a stale name here silently parks nobody, which is the one outcome this
# must never produce quietly.
WHEELCHAIR_PROFILE = "Wheelchair"


def non_evacuating_names(profiles: dict | None) -> list[str]:
    """Pathfinder names of profiles the config marks as not self-evacuating."""
    if not profiles:
        return [WHEELCHAIR_PROFILE]
    names = [spec["pathfinder_name"] for spec in profiles.values()
             if spec.get("evacuates") is False and "pathfinder_name" in spec]
    return names or [WHEELCHAIR_PROFILE]

# The parked occupants' wait length is looked up by CONTENT, not by a fixed
# index: [distributions] is merged across modules now, so the numbering is
# whatever the union produced. The wait itself does not need to be long --
# the behaviour has no goto after it, so once it ends the occupant has
# nothing left to do and stays put until max_time.
ZERO_TIME_ROW = '{"val":"0.0 s","type":"cc"}'


def _find_or_add_dist(out: PathfinderModel, row: str) -> int:
    """Index of a [distributions] row, appending it if absent."""
    rows = [r for r in out.lookup("[distributions]") if r.strip()]
    want = " ".join(row.split())
    for i, have in enumerate(rows):
        if " ".join(have.split()) == want:
            return i
    out.raw["[distributions]"] = [
        f"{i}: {r}" for i, r in enumerate(rows + [row])
    ]
    logger.info("appended [distributions] row %d: %s", len(rows), row)
    return len(rows)


def _park_wheelchair_occupants(out: PathfinderModel,
                               profiles: dict | None = None) -> int:
    """Give wheelchair occupants a behaviour that never reaches an exit.

    Returns the number of occupants parked, which the caller records so the
    validator can tell deliberate non-completion from a geometry defect.

    Must run after _rebuild_behaviour, which overwrites raw["[behaviors]"].
    """
    prof_rows = out.lookup("[profiles]")
    wanted = non_evacuating_names(profiles)
    target = None
    matched = None
    for i, row in enumerate(prof_rows):
        squashed = row.replace(" ", "")
        for name in wanted:
            if f'"OccProfile.NAME":"{name.replace(" ", "")}"' in squashed:
                target, matched = i, name
                break
        if target is not None:
            break
    if target is None:
        present = sorted(
            m.group(1) for row in prof_rows
            if (m := re.search(r'"OccProfile\.NAME":"([^"]*)"', row))
        )
        logger.warning(
            "no %r profile found, so NO occupants were parked. Profiles "
            "present: %s. If one of these is the wheelchair profile, set "
            "WHEELCHAIR_PROFILE to its name -- otherwise wheelchair users "
            "evacuate at ambulant speed, which is what this exists to "
            "prevent.", wanted, present)
        return 0

    wait_idx_dist = _find_or_add_dist(out, ZERO_TIME_ROW)
    behaviours = out.lookup("[behaviors]")
    wait_idx = len(behaviours)
    # The parking behaviour is generated here, after _apply_profile_colors
    # has run, so it takes the colour itself -- otherwise the wheelchair
    # profile would be purple while its behaviour stayed unpainted.
    colour = ""
    for spec in (profiles or {}).values():
        if spec.get("pathfinder_name") == matched and spec.get("color"):
            lit = "[" + ",".join(_num(v) for v in spec["color"]) + "]"
            colour = f'"color":{lit},'
            break
    behaviours = list(behaviours) + [
        "{" + colour + '"name":"OOSPO wait in place",'
        f'"script":"wait mode AVOID curve {wait_idx_dist}"}}'
    ]
    out.raw["[behaviors]"] = [f"{i}: {r}" for i, r in enumerate(behaviours)]

    parked = 0
    for occ in out.occupants:
        if occ.data.get("profile") == target:
            occ.data["behavior"] = wait_idx
            parked += 1
    logger.info("parked %d occupant(s) of profile %d (%s) on behaviour %d",
                parked, target, matched, wait_idx)
    return parked


# Speed-density function indices in [functions]. Verified, not assumed:
# function 0 is the SFPE (Nelson-Mowrer) curve -- its slope -0.3116 per
# person/m2 matches the normalised -0.266/(1-0.266*0.54) = -0.3106, and it
# reaches 0.15 at D = 3.278 where the relation gives 3.2765. Function 2 is
# const 1.0, i.e. no reduction.
#
# The global [param] vel_from_density switch does NOT gate this: measured
# 424.7 s at both 0 and 1, while OccProfile.FUNDAMENTAL moved RSET to
# 509.1 s under either. So speed-density is a per-profile property here.
# Speed-density is a per-profile function index into [functions], and the
# tables are merged across modules, so the index is whatever the union
# produced -- never a constant. The two targets are found by SHAPE:
#
#   sfpe      the Nelson-Mowrer curve: a two-point line whose normalised
#             slope is -0.266/(1-0.266*0.54) = -0.311 per person/m2
#   constant  any function flat at 1.0, i.e. no reduction
#
# MEASURED: an absent OccProfile.FUNDAMENTAL already means the SFPE curve.
# Setting it explicitly on Child and Senior gave a bit-identical run, so
# Pathfinder writes the key only when it differs from that default. A
# profile that wants `constant` therefore MUST carry the key; one that
# wants `sfpe` may leave it out.
SFPE_SLOPE = -0.266 / (1 - 0.266 * 0.54)


def _function_index(out: PathfinderModel, kind: str) -> int:
    """Index in [functions] of the SFPE curve or of a no-reduction function."""
    for i, row in enumerate(out.lookup("[functions]")):
        if not row.strip():
            continue
        try:
            f = json.loads(row)
        except json.JSONDecodeError:
            continue
        if kind == "sfpe":
            if f.get("type") != "pw" or len(f.get("x", [])) != 2:
                continue
            (x0, x1), (y0, y1) = f["x"], f["y"]
            if x1 > x0 and abs(
                    (y1 - y0) / (x1 - x0) - SFPE_SLOPE
            ) / abs(SFPE_SLOPE) < 0.02:
                return i
        elif kind == "constant":
            if f.get("type") == "const" and abs(f.get("val", 0) - 1.0) < 1e-9:
                return i
            if f.get("type") == "pw" and set(f.get("y", [])) == {1.0}:
                return i
    raise AssemblyError(
        f"[functions] contains no {kind!r} function; the module exports must "
        f"provide one for speed_density to be set from the config"
    )

# Occupant rows carry their own copies of these, drawn by the GUI for the
# profile the occupant had at export time. They take precedence over the
# profile, so reassigning a profile without removing them leaves the new
# distribution inert.
PER_OCCUPANT_OVERRIDES = ("OccProfile.MAXVEL",)

# Value encodings differ per key and the reader is unforgiving about it:
# MAXVEL, SHAPE and FUNDAMENTAL take an index, MIN_SQUEEZE_FACTOR_CONST a
# quoted string. BOUNDARY_LAYER wants an index and throws ClassCastException
# on a string; OccProfile.GEOM_DIAMETER is silently ignored on a profile row,
# so the reduced diameter has to ride on the occshape instead.
PROFILE_COLORS = {
    "carrying_toddler": [0.9, 0.6, 0.2, 1.0],
    "with_disabilities": [0.8, 0.3, 0.8, 1.0],
    "children": [0.3, 0.7, 0.9, 1.0],
    "seniors": [0.6, 0.6, 0.6, 1.0],
}


def _section_rows(model: PathfinderModel, section: str) -> list[str]:
    return [r for r in model.lookup(section) if r.strip()]


def _append_lookup(model: PathfinderModel, section: str, row: str) -> int:
    """Append one row to a numbered lookup section, returning its index."""
    rows = _section_rows(model, section)
    idx = len(rows)
    model.raw[section] = [f"{i}: {r}" for i, r in enumerate(rows + [row])]
    return idx


def _dist_row(spec: dict) -> str:
    """Render one [distributions] row from an occupant_profiles.yaml block."""
    kind = spec.get("distribution", "constant")
    unit = spec.get("unit", "")
    if kind == "constant":
        return f'{{"val":"{spec["value"]} {unit}","type":"cc"}}'
    if kind == "truncated_normal":
        # Pathfinder's stdNorm requires both bounds: without them the parser
        # dies with a NullPointerException on a null value, which is a far
        # worse diagnostic than this line.
        missing = [k for k in ("min", "max") if k not in spec]
        if missing:
            raise AssemblyError(
                f"truncated_normal needs {' and '.join(missing)}; "
                f"Pathfinder rejects stdNorm without both bounds"
            )
        parts = [f'"mean":"{spec["mean"]} {unit}"',
                 f'"stDev":"{spec["std"]} {unit}"', '"type":"stdNorm"']
        if "min" in spec:
            parts.insert(0, f'"min":"{spec["min"]} {unit}"')
        if "max" in spec:
            parts.insert(1, f'"max":"{spec["max"]} {unit}"')
        return "{" + ",".join(parts) + "}"
    raise AssemblyError(f"Unsupported distribution kind {kind!r}.")


#: Keys copied verbatim from an existing profile when injecting a new one.
#: Each indexes [distributions], so a literal index here would be wrong the
#: moment the tables are merged in a different order.
INHERITED_PROFILE_KEYS = ("OccProfile.LOCAL_TRAVEL_TIME_FACTOR",
                          "OccProfile.ELEVATOR_WAIT_TIME_MAX",
                          "OccProfile.PROP_SOCIAL_DIST")


def _inherited_profile_fields(out: PathfinderModel) -> list[str]:
    """Boilerplate profile keys, lifted from a profile already in the model.

    Reads them off the existing rows rather than assuming an index, and
    stays silent about any that no profile defines -- an absent key falls
    back to the solver's own default, which is safer than a guessed index
    pointing at a distribution in the wrong unit.
    """
    found: dict[str, str] = {}
    for row in out.lookup("[profiles]"):
        for key in INHERITED_PROFILE_KEYS:
            if key in found:
                continue
            m = re.search(rf'"{re.escape(key)}":(\d+)', row)
            if m:
                found[key] = m.group(1)
    missing = [k for k in INHERITED_PROFILE_KEYS if k not in found]
    if missing:
        logger.info("no existing profile defines %s; left unset so the "
                    "solver default applies", ", ".join(missing))
    return [f'"{k}":{v}' for k, v in found.items()]


def inject_profiles(out: PathfinderModel, profiles: dict,
                    wanted: list[str]) -> dict[str, int]:
    """Add profiles from occupant_profiles.yaml to a composed model.

    Returns {yaml_name: profile_index}. Each profile gets its own occshape,
    because the reduced diameter lives there and differs per profile, and its
    own behaviour, because the jump delay is a wait inside the behaviour
    script rather than a profile field.

    Exists because the Pathfinder GUI refuses to save these two profiles, so
    they cannot come in through the module files the way the others do.
    """
    existing = {}
    for i, row in enumerate(_section_rows(out, "[profiles]")):
        m = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if m:
            existing[m.group(1)] = i

    added: dict[str, int] = {}
    for key in wanted:
        if key not in profiles:
            raise AssemblyError(f"Profile {key!r} not in occupant_profiles.")
        spec = profiles[key]
        pf_name = spec["pathfinder_name"]
        if pf_name in existing:
            logger.info("profile %r already present at index %d, skipped",
                        pf_name, existing[pf_name])
            added[key] = existing[pf_name]
            continue

        speed_idx = _append_lookup(out, "[distributions]",
                                   _dist_row(spec["speed"]))
        width_idx = _append_lookup(out, "[distributions]",
                                   _dist_row(spec["shoulder_width"]))

        shape_fields = [f'name="{pf_name}"', "type=cylinder",
                        f"diameterdist={width_idx}", "height=1.8288"]
        if "min_diameter" in spec:
            shape_fields.append(f"geomdiameter={spec['min_diameter']}")
        shape_idx = _append_lookup(out, "[occshapes]",
                                   ", ".join(shape_fields))

        sd = spec.get("speed_density", "constant")
        if sd not in ("sfpe", "constant"):
            raise AssemblyError(f"Unknown speed_density {sd!r} for {key!r}.")
        fund = _function_index(out, sd)
        fields = [f'"OccProfile.NAME":"{pf_name}"',
                  f'"OccProfile.SHAPE":{shape_idx}',
                  f'"OccProfile.MAXVEL":{speed_idx}',
                  f'"OccProfile.FUNDAMENTAL":{fund}']
        # The remaining keys are boilerplate that must still point at the
        # right [distributions] rows. Their indices used to be written out
        # literally, which broke as soon as the tables were merged: index 3
        # became a 0 s constant where LOCAL_TRAVEL_TIME_FACTOR needs a
        # dimensionless one, and the solver died with
        # "ConversionException: Cannot convert from s to .". Inheriting them
        # from a profile already in the model is correct under any ordering.
        fields += _inherited_profile_fields(out)
        if "squeeze_factor" in spec:
            fields.append('"OccProfile.MIN_SQUEEZE_FACTOR_CONST":'
                          f'"{spec["squeeze_factor"]}"')
        if key in PROFILE_COLORS:
            fields.append(f'"OccProfile.COLOR":{PROFILE_COLORS[key]}')
        prof_idx = _append_lookup(out, "[profiles]",
                                  "{" + ",".join(fields) + "}")
        added[key] = prof_idx
        logger.info("profile %r -> index %d (shape %d, speed dist %d, "
                    "width dist %d, fundamental %s)", pf_name, prof_idx,
                    shape_idx, speed_idx, width_idx, sd)
    return added


def assign_profile_behaviours(out: PathfinderModel, profiles: dict,
                              indices: dict[str, int]) -> dict[int, int]:
    """Clone the evacuating behaviour once per profile with its own delay.

    The jump delay is not a profile field -- it is a `wait` inside the
    behaviour script, keyed to a [distributions] index. Profiles with
    different delays therefore need different behaviours, so this copies
    behaviour 0 and rewrites the wait that follows `goto room`.
    """
    rows = _section_rows(out, "[behaviors]")
    if not rows:
        raise AssemblyError("No [behaviors] to clone.")
    template = rows[0]
    # The post-descent wait is the one after the goto that reaches VYSTUP.
    pattern = re.compile(r"(goto room [\d,\s]+;\s*wait mode \w+ curve )(\d+)")
    if not pattern.search(template):
        raise AssemblyError("Behaviour 0 has no post-descent wait to retarget.")

    out_map: dict[int, int] = {}
    for key, prof_idx in indices.items():
        spec = profiles[key]
        total = spec.get("jump_delay_total_1000mm")
        if total is None:
            continue
        delay_idx = _append_lookup(out, "[distributions]",
                                   f'{{"val":"{total} s","type":"cc"}}')
        script = pattern.sub(lambda m: f"{m.group(1)}{delay_idx}", template)
        script = re.sub(r'"name":"[^"]*"', f'"name":"Goto Any Exit ({key})"',
                        script)
        if '"name"' not in script:
            script = script[:-1] + f',"name":"Goto Any Exit ({key})"}}'
        beh_idx = _append_lookup(out, "[behaviors]", script)
        out_map[prof_idx] = beh_idx
        logger.info("behaviour %d for profile %d: jump delay %s s (dist %d)",
                    beh_idx, prof_idx, total, delay_idx)
    return out_map


def _apply_population_mix(out: PathfinderModel, profiles: dict | None,
                          mix: dict | None, seed: int) -> dict[str, int]:
    """Reassign evacuating occupants to hit a target profile composition.

    `mix` maps a profile's config key to its share of the EVACUATING
    population; shares are normalised, so they need not sum to one. A
    falsy mix leaves the modules' own composition untouched, which is the
    reference case: whatever the model author placed, exactly reproducible
    and needing no citation.

    Occupants of non-evacuating profiles are excluded -- a wheelchair
    occupant sits in a wheelchair bay, so moving it to an ordinary seat
    would be a geometry error rather than a change of composition.

    Must run BEFORE _pair_behaviours_to_profiles, so each reassigned
    occupant picks up the behaviour of its NEW profile.
    """
    if not mix or not profiles:
        return {}

    names = {key: str(spec.get("pathfinder_name", key)).strip()
             for key, spec in profiles.items()}
    parked = {names[k] for k, spec in profiles.items()
              if not spec.get("evacuates", True)}

    # Profile name -> index in the merged [profiles] table.
    index: dict[str, int] = {}
    for i, row in enumerate(out.lookup("[profiles]")):
        m = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if m:
            index.setdefault(m.group(1), i)

    targets: dict[int, float] = {}
    for key, share in mix.items():
        if share is None or float(share) <= 0:
            continue
        name = names.get(key, key)
        if name not in index:
            logger.warning(
                "population mix asks for profile %r (%s) which the model "
                "does not carry; its share is dropped", key, name)
            continue
        if name in parked:
            logger.warning(
                "population mix asks for the non-evacuating profile %r; "
                "ignored -- its occupants are tied to the wheelchair bays",
                key)
            continue
        targets[index[name]] = targets.get(index[name], 0.0) + float(share)
    if not targets:
        logger.warning("population mix matched no profile in the model; "
                       "composition left as exported")
        return {}

    total_share = sum(targets.values())
    eligible = [i for i, occ in enumerate(out.occupants)
                if _profile_name_of(out, occ, index) not in parked]
    if not eligible:
        return {}

    # Largest remainder: floor every quota, then hand the leftover seats
    # to the largest fractions, so the shares are as close as integers
    # allow and the headcount is exactly preserved.
    exact = {p: len(eligible) * s / total_share for p, s in targets.items()}
    counts = {p: int(v) for p, v in exact.items()}
    left = len(eligible) - sum(counts.values())
    for p, _ in sorted(exact.items(), key=lambda kv: kv[1] - int(kv[1]),
                       reverse=True)[:left]:
        counts[p] += 1

    rng = random.Random(seed)
    order = list(eligible)
    rng.shuffle(order)
    pos = 0
    realised: dict[str, int] = {}
    by_index = {v: k for k, v in index.items()}
    for prof, n in counts.items():
        for i in order[pos:pos + n]:
            data = out.occupants[i].data
            data["profile"] = prof
            # The GUI wrote each occupant's own MAXVEL when the speed was
            # drawn for the profile it had THEN, and that override wins
            # over the profile's distribution -- measured: occupants moved
            # to a constant-0.94 profile still ran at 1.069 m/s. Dropping
            # it lets the new profile's distribution apply.
            for key in PER_OCCUPANT_OVERRIDES:
                data.pop(key, None)
        pos += n
        realised[by_index.get(prof, str(prof))] = n

    logger.info("population mix over %d evacuating occupants: %s",
                len(eligible), ", ".join(
                    f"{k} {v} ({100 * v / len(eligible):.1f} %)"
                    for k, v in sorted(realised.items())))
    return realised


def _profile_name_of(out: PathfinderModel, occ, index: dict[str, int]) -> str:
    """Name of an occupant's current profile, '' when it cannot be read."""
    by_index = {v: k for k, v in index.items()}
    try:
        return by_index.get(int(occ.data.get("profile", -1)), "")
    except (TypeError, ValueError):
        return ""


def _pair_behaviours_to_profiles(out: PathfinderModel,
                                 profiles: dict | None) -> dict[str, int]:
    """Give every occupant the behaviour that belongs to its profile.

    The profile mix is a dataset variable, so the profile-to-behaviour
    pairing must be an invariant of the composed model rather than whatever
    the GUI assigned when the module was exported. Pairing is by name:
    occupant_profiles.yaml gives each profile a `pathfinder_behavior`, and
    the occupant gets the behaviour with that name.

    Occupants whose profile has no behaviour are left alone -- the wheelchair
    profile is the case, and _park_wheelchair_occupants handles it -- and
    every profile without a match is reported, because a silent miss means
    someone descends with the wrong delay.
    """
    # First occurrence wins, and any further row under the same name is
    # reported: if two modules exported a behaviour of one name with
    # different scripts, picking silently would hand some profiles a
    # different delay -- or, as happened here, a script missing its
    # pre-movement wait entirely.
    beh_index: dict[str, int] = {}
    variants: dict[str, list[str]] = {}
    for i, row in enumerate(out.lookup("[behaviors]")):
        m = re.search(r'"name":"([^"]*)"', row)
        if not m:
            continue
        name = m.group(1)
        script = re.search(r'"script":"([^"]*)"', row)
        norm = re.sub(r"goto room [\d,\s]+", "goto room *",
                      script.group(1) if script else "")
        variants.setdefault(name, [])
        if norm not in variants[name]:
            variants[name].append(norm)
        beh_index.setdefault(name, i)
    for name, vs in sorted(variants.items()):
        if len(vs) > 1:
            logger.warning(
                "behaviour %r exists in %d different versions across the "
                "modules; using the first and IGNORING the rest. Versions: "
                "%s", name, len(vs), " | ".join(vs))

    prof_name: dict[int, str] = {}
    for i, row in enumerate(out.lookup("[profiles]")):
        m = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if m:
            prof_name[i] = m.group(1)

    wanted: dict[str, str] = {}
    for spec in (profiles or {}).values():
        pf = spec.get("pathfinder_name")
        bh = spec.get("pathfinder_behavior")
        if pf and bh:
            wanted[pf] = bh

    counts: dict[str, int] = {}
    unmatched: dict[str, int] = {}
    changed = 0
    for occ in out.occupants:
        pidx = occ.data.get("profile")
        pname = prof_name.get(pidx)
        if pname is None:
            continue
        bname = wanted.get(pname)
        if bname is None or bname not in beh_index:
            unmatched[pname] = unmatched.get(pname, 0) + 1
            continue
        target = beh_index[bname]
        if occ.data.get("behavior") != target:
            changed += 1
        occ.data["behavior"] = target
        counts[f"{pname} -> {bname}"] = counts.get(f"{pname} -> {bname}", 0) + 1

    for pair, n in sorted(counts.items()):
        logger.info("behaviour paired: %-34s %4d osob", pair, n)
    if changed:
        logger.info("behaviour reassigned for %d of %d occupants; the module "
                    "exports had them paired differently", changed,
                    len(out.occupants))
    for pname, n in sorted(unmatched.items()):
        spec_bh = wanted.get(pname)
        logger.warning(
            "profile %r (%d occupants) has no behaviour to pair with: "
            "%s. Their descent delay is whatever the export left them.",
            pname, n,
            f"config asks for {spec_bh!r}, absent from [behaviors]"
            if spec_bh else "no pathfinder_behavior in occupant_profiles.yaml")
    return counts


#: Suffix of the walkway copy of a profile. 02_Dataset.py strips it, so a
#: run reports the population by base profile whichever copy is logged.
WALKWAY_PROFILE_SUFFIX = "_lavka"

#: Profile keys the walkway copy may override: the door-choice parameters
#: (Pathfinder 2026.2, Profiles > Door Choice tab). Nothing that moves or
#: sizes the body may differ, so speed, shape and steering stay what they
#: were in the wagon. The values come from train_modules.yaml
#: (walkway.<name>.profile_on_walkway); integrity_check enforces this set.
WALKWAY_OVERRIDABLE_KEYS = frozenset({
    "OccProfile.CURR_DOOR_PREF",              # Current Door Preference
    "OccProfile.LOCAL_QUEUE_TIME_FACTOR",     # Current Room Queue Time
    "OccProfile.LOCAL_TRAVEL_TIME_FACTOR",    # Current Room Travel Time
    "OccProfile.DIST_TRAVELLED_DOUBLE_DIST",  # Current Room Distance Penalty
})


def _commit_exit_on_walkway(out: PathfinderModel,
                            overrides: dict | None) -> dict[str, int]:
    """Switch evacuating occupants to walkway door-choice settings.

    Why, measured: door choice is made per room on entry and re-evaluated
    every second (Technical Reference, Door Choice). The walkway is ONE room
    holding both exits. With the wagon defaults, occupants kept re-weighing
    the exits by queue estimate. In scenarios_v5/2031 r29, 51 of 737
    turned, some after 48 m. Head-on meetings on a walkway too narrow for
    two then squeezed people abreast into the 1 s stop-go conflict cycle
    (scenarios_test_lavka r04: a trio crawled for 2500 s). The config
    typically sets Current Door Preference 100 % ("never switch doors once
    an initial door is chosen") and a zero queue-time weight. The exit is
    then the nearer one from where the occupant steps onto the walkway, so
    flows diverge from the midpoint and never meet head-on.

    Inside the wagon the profile's own settings stay, so occupants may still
    pick and switch doors by queue there. The switch is a profile change
    right after the behaviour's `goto room <VYSTUP...>`, i.e. in the
    vestibule just before the walkway. Change Profile Property cannot do
    it, because Current Door Preference is not among the properties the GUI
    offers for it.

    The walkway profile is a FULL copy of the occupant's profile; only NAME
    and keys from WALKWAY_OVERRIDABLE_KEYS differ. A partial profile would be
    a physics error, not a cosmetic one. After a profile change the occupant
    keeps its percentile but draws from the NEW profile's distributions
    (documentation, Change Profile Property), so a missing MAXVEL or SHAPE
    would change speed and body size mid-run. integrity_check enforces this.

    One caveat remains. Values customised on the occupant row
    (PRIORITY_LEVEL, REAC_TIME, ...) are replaced by the profile's on the
    switch (documentation, Customizing Occupants). That is inherent to
    Change Profile and applies only from the vestibule on.

    `overrides` maps a profile key to a constant {value, unit}. None or
    empty disables the switch, leaving the wagon settings on the walkway
    too.

    Returns {profile name: occupants switched}.
    """
    if not overrides:
        logger.warning("no profile_on_walkway in the walkway config: occupants "
                       "keep wagon door-choice settings on the walkway and may "
                       "turn back there")
        return {}
    bad = sorted(set(overrides) - WALKWAY_OVERRIDABLE_KEYS)
    if bad:
        raise AssemblyError(
            f"profile_on_walkway may only set door-choice keys "
            f"{sorted(WALKWAY_OVERRIDABLE_KEYS)}; got {bad}"
        )
    goto_room = re.compile(r"(goto room [\d,\s]+;\s*)")
    beh_rows = _section_rows(out, "[behaviors]")
    prof_rows = _section_rows(out, "[profiles]")

    users: dict[int, set[int]] = {}
    for occ in out.occupants:
        b, p = occ.data.get("behavior"), occ.data.get("profile")
        if isinstance(b, int) and isinstance(p, int):
            users.setdefault(b, set()).add(p)

    override_idx: dict[str, int] | None = None   # key -> [distributions] row
    lavka_dist: dict[int, int] = {}      # base profile -> urn distribution
    counts: dict[str, int] = {}
    retarget: dict[tuple[int, int], int] = {}   # (behaviour, profile) -> new

    for b in sorted(users):
        script = re.search(r'"script":"([^"]*)"', beh_rows[b])
        if not script or not goto_room.search(script.group(1)) \
                or "goto exit" not in script.group(1):
            continue                     # parked or non-evacuating
        if "change_profile" in script.group(1):
            raise AssemblyError(
                f"behaviour {b} already contains change_profile: "
                f"{script.group(1)!r}"
            )
        for p in sorted(users[b]):
            if p not in lavka_dist:
                try:
                    fields = json.loads(prof_rows[p].strip())
                except (IndexError, json.JSONDecodeError) as exc:
                    raise AssemblyError(
                        f"profile {p} is not a parseable JSON row: {exc}"
                    ) from exc
                name = fields.get("OccProfile.NAME", f"profile{p}")
                if override_idx is None:
                    # Rendered like any constant profile distribution: a
                    # unitless factor becomes "0.0 ", exactly as the GUI
                    # exports LOCAL_TRAVEL_TIME_FACTOR ("1.5 ").
                    override_idx = {
                        key: _append_lookup(out, "[distributions]", _dist_row(
                            {"distribution": "constant", **spec}))
                        for key, spec in sorted(overrides.items())
                    }
                fields["OccProfile.NAME"] = name + WALKWAY_PROFILE_SUFFIX
                fields.update(override_idx)
                lavka_idx = _append_lookup(
                    out, "[profiles]", json.dumps(fields, separators=(",", ":")))
                lavka_dist[p] = _append_lookup(
                    out, "[distributions]",
                    f'{{"urn":[{{"val":{lavka_idx},"weight":1.0}}],'
                    f'"type":"int"}}')
                logger.info("walkway profile %r -> profile %d (dist %d): %s",
                            name + WALKWAY_PROFILE_SUFFIX, lavka_idx,
                            lavka_dist[p],
                            ", ".join(f"{k.split('.')[-1]}={v['value']}"
                                      f"{(' ' + v['unit']) if v.get('unit') else ''}"
                                      for k, v in sorted(overrides.items())))
            row = goto_room.sub(
                lambda m, d=lavka_dist[p]: f"{m.group(1)}change_profile {d}; ",
                beh_rows[b], count=1)
            if len(users[b]) == 1:
                beh_rows[b] = row        # sole user: edit in place
            else:
                # A behaviour shared by several profiles must be split, since
                # change_profile names ONE target profile.
                pname = json.loads(prof_rows[p].strip()).get(
                    "OccProfile.NAME", str(p))
                row = re.sub(r'"name":"([^"]*)"',
                             lambda m: f'"name":"{m.group(1)} ({pname})"', row)
                beh_rows.append(row)
                retarget[(b, p)] = len(beh_rows) - 1

    for occ in out.occupants:
        key = (occ.data.get("behavior"), occ.data.get("profile"))
        if key in retarget:
            occ.data["behavior"] = retarget[key]
        p = occ.data.get("profile")
        if p in lavka_dist:
            name = json.loads(prof_rows[p].strip()).get("OccProfile.NAME", "")
            counts[name] = counts.get(name, 0) + 1
    out.raw["[behaviors]"] = [f"{i}: {r}" for i, r in enumerate(beh_rows)]
    for name, n in sorted(counts.items()):
        logger.info("exit commitment on walkway: %-20s %4d osob", name, n)
    if not counts:
        logger.warning("no evacuating behaviour with 'goto room ...; ... goto "
                       "exit' found; occupants may still turn on the walkway")
    return counts


def _apply_profile_colors(out: PathfinderModel,
                          profiles: dict | None) -> dict[str, str]:
    """Force one colour per profile, on the profile AND its behaviour.

    Colour is the only way to tell profiles apart in the viewer, and the
    modules arrived with a different palette per behaviour -- which is also
    what kept four copies of every behaviour alive through the merge until
    the dedup learned to ignore it. Setting it here means a GUI re-export
    cannot quietly change it back.

    Applies to [profiles] via OccProfile.COLOR and to [behaviors] via
    "color", matched by name through pathfinder_name and
    pathfinder_behavior.
    """
    by_profile: dict[str, list] = {}
    by_behaviour: dict[str, list] = {}
    for spec in (profiles or {}).values():
        rgba = spec.get("color")
        if not rgba:
            continue
        if spec.get("pathfinder_name"):
            by_profile[spec["pathfinder_name"]] = rgba
        if spec.get("pathfinder_behavior"):
            by_behaviour[spec["pathfinder_behavior"]] = rgba

    def paint(section: str, key: str, wanted: dict[str, list],
              name_pat: str) -> int:
        rows = [r for r in out.lookup(section) if r.strip()]
        n = 0
        for i, row in enumerate(rows):
            m = re.search(name_pat, row)
            if not m or m.group(1) not in wanted:
                continue
            rgba = wanted[m.group(1)]
            lit = "[" + ",".join(_num(v) for v in rgba) + "]"
            if f'"{key}":' in row:
                row = re.sub(rf'"{re.escape(key)}":\[[^]]*\]',
                             f'"{key}":{lit}', row)
            else:
                row = row.rstrip()
                assert row.endswith("}")
                row = f'{row[:-1]},"{key}":{lit}}}'
            rows[i] = row
            n += 1
        out.raw[section] = [f"{i}: {r}" for i, r in enumerate(rows)]
        return n

    n_p = paint("[profiles]", "OccProfile.COLOR", by_profile,
                r'"OccProfile\.NAME":"([^"]*)"')
    n_b = paint("[behaviors]", "color", by_behaviour, r'"name":"([^"]*)"')
    logger.info("colours applied: %d profile(s), %d behaviour(s)", n_p, n_b)
    missing = [spec.get("pathfinder_name") for spec in (profiles or {}).values()
               if not spec.get("color") and spec.get("pathfinder_name")]
    if missing:
        logger.info("no colour in config for %s; keeping what the module had",
                    ", ".join(sorted(m for m in missing if m)))
    return {k: str(v) for k, v in by_profile.items()}


def _rebuild_param(out: PathfinderModel, name: str) -> None:
    """Point the out_* parameters at the composed model's own name."""
    suffixes = {
        "out_occ_time_history": f'"{name}.pfd"',
        "out_geom_time_history": f'"{name}.pfg"',
        "out_room_usage": f'"{name}_rooms.csv"',
        "out_door_usage": f'"{name}_doors.csv"',
        "out_summary": f'"{name}_summary.txt"',
        "out_performance": f'"{name}_performance.txt"',
        "out_snapshot_base": f'"{name}"',
        "out_results": f'"{name}.pfr"',
        "views": f'"{name}_views.json"',
    }
    new_lines = []
    for line in out.raw.get("[param]", []):
        key = line.split()[0] if line.split() else ""
        if key in suffixes:
            new_lines.append(f"{key:<31s} {suffixes[key]}")
        elif key == "imported_geom":
            continue          # per-module CAD import does not survive a merge
        else:
            new_lines.append(line)
    out.raw["[param]"] = new_lines


def _rebuild_hierarchy(out: PathfinderModel, template: WagonModule) -> None:
    """Re-parent every node hash under its floor composite.

    [composites] maps a name to a hash; [hierarchy] maps a hash to its parent.
    Node hashes were regenerated per instance, so the hierarchy must be
    rebuilt rather than copied.
    """
    comp_lines = [l for l in template.model.raw.get("[composites]", []) if l.strip()]
    comp: dict[str, int] = {}
    for line in comp_lines:
        m = re.match(r'^\s*"(.*)"\s+(-?\d+)\s*$', line)
        if m:
            comp[m.group(1)] = int(m.group(2))
    if not comp:
        logger.warning("No [composites] found; [hierarchy] left as-is.")
        return

    # A ramp's door nodes carry no floor prefix in their path (their path is
    # just "<ramp name> door N"), so they must inherit the ramp's floor.
    # Leaving them out of [hierarchy] drops them from the model tree.
    floor_of_name = {n.name: n.floor for n in out.nodes if n.floor}
    ramp_door = re.compile(r"^(?P<owner>.+?) door \d+$")

    def resolve_floor(node: Node) -> str | None:
        if node.floor:
            return node.floor
        match = ramp_door.match(node.name)
        if match:
            return floor_of_name.get(match.group("owner"))
        return None

    root_name = next(iter(comp))
    root = comp[root_name]
    lines = [f"{root} 0"]
    placed = 0
    for floor_name, floor_hash in comp.items():
        if floor_name == root_name:
            continue
        lines.append(f"{floor_hash} {root}")
        for node in out.nodes:
            if resolve_floor(node) == floor_name:
                lines.append(f"{node.hash} {floor_hash}")
                placed += 1

    out.raw["[composites]"] = comp_lines
    out.raw["[hierarchy]"] = lines
    if placed != len(out.nodes):
        orphans = [n.name for n in out.nodes if resolve_floor(n) not in comp]
        logger.warning(
            "%d of %d nodes have no floor composite and are absent from "
            "[hierarchy]: %s",
            len(out.nodes) - placed, len(out.nodes), orphans,
        )
    else:
        logger.info("[hierarchy] rebuilt: %d nodes under %d floors",
                    placed, len(comp) - 1)


# --------------------------------------------------------------------------
# Verification against a known-good consist
# --------------------------------------------------------------------------


def _room_lengths(model: PathfinderModel) -> dict[str, float]:
    """x-extent of every room, keyed by room name, from its navmesh triangles."""
    spans: dict[str, list[float]] = {}
    for tri in model.navmesh:
        name = model.nodes[tri.room].name
        for v in (tri.v1, tri.v2, tri.v3):
            spans.setdefault(name, []).append(model.verts[v].x)
    return {k: max(v) - min(v) for k, v in spans.items()}


def _iface_pairs(model: PathfinderModel) -> set:
    out = set()
    for d in model.doors:
        name = model.nodes[d.node].name.upper()
        if "PRECHOD" in name and d.room_a is not None and d.room_b is not None:
            pair = tuple(sorted(
                (model.nodes[d.room_a].name, model.nodes[d.room_b].name)
            ))
            out.add((pair, round(d.width, 4)))
    return out


def _iface_edges(model: PathfinderModel) -> set:
    """Interface apertures as (room pair unordered, aperture width)."""
    out = set()
    for e in model.edges:
        if e.door_node is None:
            continue
        if "PRECHOD" not in model.nodes[e.door_node].name.upper():
            continue
        rooms = set()
        for tri in model.navmesh:
            if {e.v1, e.v2} & {tri.v1, tri.v2, tri.v3}:
                rooms.add(model.nodes[tri.room].name)
        dy = abs(model.verts[e.v1].y - model.verts[e.v2].y)
        out.add((tuple(sorted(rooms)), round(dy, 4)))
    return out


def verify_against(built: PathfinderModel, reference: Path,
                   tol: float = 5e-2,
                   parametric_rooms: set[str] | None = None
                   ) -> tuple[list[str], list[str]]:
    """Compare a composed consist to a hand-built one.

    Returns ``(failures, notes)``. Ids and absolute placement legitimately
    differ (the hand-built file was rigidly shifted by +0.0392 in x), and the
    reference additionally contains the LAVKA walkway that composition does
    not build yet -- so raw element counts are reported as notes, while the
    checks that must hold are failures.
    """
    ref = PathfinderModel.from_file(reference)
    failures: list[str] = []
    notes: list[str] = []

    # --- must hold ---------------------------------------------------------
    if len(built.occupants) != len(ref.occupants):
        failures.append(
            f"pocet osob: slozeno={len(built.occupants)} "
            f"reference={len(ref.occupants)}"
        )

    bp, rp = _iface_pairs(built), _iface_pairs(ref)
    if bp != rp:
        failures.append(
            "dvere rozhrani spojuji jine mistnosti\n"
            f"     slozeno jen:   {sorted(bp - rp)}\n"
            f"     reference jen: {sorted(rp - bp)}"
        )

    be, re_ = _iface_edges(built), _iface_edges(ref)
    if be != re_:
        failures.append(
            "apertury rozhrani (hrana + sousedni mistnosti) se lisi\n"
            f"     slozeno jen:   {sorted(be - re_)}\n"
            f"     reference jen: {sorted(re_ - be)}"
        )

    # Room-by-room length: catches a wrong x offset, which would otherwise
    # only show up as a distorted navmesh. Rooms whose extent is a PARAMETER
    # are excluded -- the walkway's length follows from exit spacing and
    # margin, so holding it against the reference's fixed 800 m would fail a
    # correct model. Its length is reported as a note instead.
    parametric_rooms = parametric_rooms or set()
    bl, rl = _room_lengths(built), _room_lengths(ref)
    for name in sorted(set(bl) & set(rl)):
        if abs(bl[name] - rl[name]) > tol:
            if name in parametric_rooms:
                notes.append(
                    f"delka mistnosti {name!r} je parametr: slozeno="
                    f"{bl[name]:.1f} m, reference {rl[name]:.1f} m"
                )
                continue
            failures.append(
                f"delka mistnosti {name!r}: slozeno={bl[name]:.4f} "
                f"reference={rl[name]:.4f}"
            )

    orphan_hier = [n.name for n in built.nodes
                   if not any(str(n.hash) in line.split()
                              for line in built.raw.get("[hierarchy]", []))]
    if orphan_hier:
        failures.append(f"uzly chybejici v [hierarchy]: {orphan_hier}")

    # --- informational ----------------------------------------------------
    ref_only = sorted({n.name for n in ref.nodes} - {n.name for n in built.nodes})
    if ref_only:
        notes.append(f"uzly jen v referenci (neimplementovano): {ref_only}")
    for label, a, b in (
        ("verts", len(built.verts), len(ref.verts)),
        ("nodes", len(built.nodes), len(ref.nodes)),
        ("doors", len(built.doors), len(ref.doors)),
        ("edges", len(built.edges), len(ref.edges)),
        ("navmesh", len(built.navmesh), len(ref.navmesh)),
    ):
        if a != b:
            notes.append(f"{label}: slozeno={a} reference={b} (delta {a-b:+d})")
    return failures, notes


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = base_parser(
        "Compose a Pathfinder train consist from per-wagon module files."
    )
    parser.add_argument(
        "--consist", required=True,
        help="Comma-separated wagon types front to rear, "
             "e.g. celo,standard,standard,gastro,oospo",
    )
    parser.add_argument(
        "--modules", type=Path, default=DEFAULT_MODULES_YAML,
        help="Wagon module catalogue.",
    )
    parser.add_argument(
        "--name", default=None,
        help="Consist name; also rewrites the out_* parameters. "
             "Defaults to the output file stem.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Where to write the composed .txt. Defaults to "
             "99_scratch/<name>.txt (git-ignored).",
    )
    parser.add_argument(
        "--tol", type=float, default=1e-2,
        help="Seam snapping tolerance in metres.",
    )
    parser.add_argument(
        "--walkway", default="lavka",
        help="Walkway module from the catalogue's 'walkway' section, or "
             "'none' to compose the train without an egress route.",
    )
    parser.add_argument(
        "--walkway-width", type=float, default=None,
        help="Walkway width in metres, measured AWAY from the train; the near "
             "edge is fixed by the wagons' boarding doors.",
    )
    parser.add_argument(
        "--walkway-length-ahead", type=float, default=None,
        help="Walkway extent ahead of the nose [m].",
    )
    parser.add_argument(
        "--walkway-length-behind", type=float, default=None,
        help="Walkway extent behind the rear [m], so evacuation can also go "
             "the other way.",
    )
    parser.add_argument(
        "--exit-spacing", type=float, default=None,
        help="Distance between the two exits [m] - the tunnel's cross-passage "
             "spacing. Railway practice is 300-500 m.",
    )
    parser.add_argument(
        "--train-offset-ratio", type=float, default=None,
        help="Where the train stopped between the two exits, in [0, 1]. "
             "0.5 centres it; the two distances follow.",
    )
    parser.add_argument(
        "--no-exit-ahead", action="store_true",
        help="Build the exit ahead but shut it at t=0.",
    )
    parser.add_argument(
        "--no-exit-behind", action="store_true",
        help="Build the exit behind but shut it at t=0.",
    )
    parser.add_argument(
        "--exit-width", type=float, default=None,
        help="Width of each exit aperture [m].",
    )
    parser.add_argument(
        "--exit-side", default=None, choices=["auto", "far", "near"],
        help="Which walkway edge the exits sit on.",
    )
    parser.add_argument(
        "--verify-against", type=Path, default=None,
        help="Compare the result to a known-good consist .txt.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, "train_assembly.py", args)

    with args.modules.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    catalogue = cfg["modules"]
    token = cfg.get("interface_token", "PRECHOD")

    consist = [c.strip() for c in args.consist.split(",") if c.strip()]
    logger.info("consist: %s", " -> ".join(consist))

    unknown = [c for c in consist if c not in catalogue]
    if unknown:
        logger.error("Unknown wagon type(s) %s. Available: %s",
                     unknown, sorted(catalogue))
        return 1

    walkways = cfg.get("walkway", {}) or {}
    walkway_spec = None
    if args.walkway and args.walkway.lower() != "none":
        if args.walkway not in walkways:
            logger.error("Unknown walkway %r. Available: %s",
                         args.walkway, sorted(walkways) or "(none defined)")
            return 1
        walkway_spec = walkways[args.walkway]
    else:
        logger.warning(
            "Composing without a walkway: the consist will have no route out "
            "of the train."
        )

    walkway_params = None
    if walkway_spec is not None:
        try:
            walkway_params = WalkwayParams.from_spec(walkway_spec)
        except AssemblyError as exc:
            logger.error("%s", exc)
            return 1
        for field, value in (
            ("width", args.walkway_width),
            ("length_ahead", args.walkway_length_ahead),
            ("length_behind", args.walkway_length_behind),
            ("exit_spacing", args.exit_spacing),
            ("train_offset_ratio", args.train_offset_ratio),
            ("exit_width", args.exit_width),
            ("exit_ahead_available",
             False if args.no_exit_ahead else None),
            ("exit_behind_available",
             False if args.no_exit_behind else None),
            ("exit_side", args.exit_side),
        ):
            if value is not None:
                setattr(walkway_params, field, value)
                logger.info("walkway %s overridden from CLI: %s", field, value)

    name = args.name or (args.output.stem if args.output else "consist")
    try:
        built = assemble(consist, catalogue, name=name, seed=args.seed,
                         token=token, tol=args.tol,
                         walkway_spec=walkway_spec,
                         walkway_params=walkway_params)
    except AssemblyError as exc:
        logger.error("%s", exc)
        return 1

    exit_code = 0
    logger.info("kvalita navmesh (informativni, ne pass/fail):")
    for line in mesh_report(built):
        logger.info("  %s", line)

    problems = integrity_check(built, len(consist))
    if problems:
        logger.error("Integritni kontrola NEPROSLA:")
        for p in problems:
            logger.error("  %s", p)
        exit_code = 1
    else:
        logger.info("Integritni kontrola prosla.")

    if args.verify_against:
        parametric = set()
        if walkway_spec:
            parametric.add(walkway_spec.get("room", "LAVKA"))
        failures, notes = verify_against(built, args.verify_against,
                                         tol=args.tol * 5,
                                         parametric_rooms=parametric)
        for note in notes:
            logger.info("  poznamka: %s", note)
        if failures:
            logger.error("Verifikace proti %s NEPROSLA:",
                         args.verify_against.name)
            for f in failures:
                logger.error("  %s", f)
            exit_code = 1
        else:
            logger.info("Verifikace proti %s PROSLA.", args.verify_against.name)

    out_path = args.output or (
        Path(__file__).resolve().parents[1] / "99_scratch" / f"{name}.txt"
    )
    if args.dry_run:
        logger.info("DRY RUN: would write %s", out_path)
    else:
        built.to_file(out_path)
        logger.info("written %s (%.1f kB)", out_path,
                    out_path.stat().st_size / 1024)
        # [param] points at "<name>_views.json"; the module files ship one
        # holding an empty list, so write the same rather than leaving
        # Pathfinder to resolve a missing path.
        views = out_path.with_name(f"{name}_views.json")
        views.write_text("[]", encoding="utf-8")
        logger.info("written %s", views)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
