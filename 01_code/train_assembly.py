"""Compose a Pathfinder train consist from per-wagon module files.

What this does
--------------
Given a list of wagon types, e.g. ``celo,standard,standard,gastro,oospo``,
it loads each module's .txt, shifts it along x, renumbers every id, welds the
PRECHOD interfaces into real openings and writes one consist file.

How the interface works (measured on the ICE3neo modules, not assumed)
----------------------------------------------------------------------
A wagon module's PRECHOD door is a STUB: the ``[nodes]`` row and the
``[doors]`` row exist, but no ``[edges]`` row references it, so the module on
its own has no opening there and the door node carries no coordinates at all.
The aperture is the wagon's whole end face -- exactly two verts at the end
plane, 0.77 m apart, matching the PRECHOD door width.

Welding two modules therefore means:

1. shift the successor by ``x_offset`` = the predecessor's rear plane x,
2. merge the successor's two front-plane verts onto the predecessor's two
   rear-plane verts (paired by y, snapped within tolerance),
3. emit ONE ``door`` edge on the predecessor's rear PRECHOD node spanning that
   merged vert pair,
4. collapse the two stub door rows into one door connecting both wagon rooms.

The hand-built ICE3neo consist does exactly this, which is what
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

Not implemented yet (deliberately, per user scope)
--------------------------------------------------
The LAVKA walkway room and its doors to each wagon's _VYSTUP room. Wagon
modules contain no walkway; the assembled consist gets one 800 m room. Until
that is added, a composed file has no egress route out of the train.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from logging_setup import base_parser, log_run_header, setup_logging
from pathfinder_model import Door, Edge, Node, PathfinderModel, Tri, Vert

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_MODULES_YAML = CONFIG_DIR / "train_modules.yaml"

#: Sections whose contents must be byte-identical across modules; a mismatch
#: means the modules came from different authoring sessions and silently
#: merging them would change simulation semantics.
MUST_MATCH = ("[version]", "[floors]", "[functions]", "[distributions]",
              "[component-restrictions]", "[attractor-filters]")

#: Lookup tables merged as an ordered union, with per-module index remapping.
MERGED_LOOKUPS = ("[nodedisp]", "[occshapes]", "[profiles]")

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


def _merge_lookups(modules: Iterable[WagonModule]) -> tuple[
    dict[str, list[str]], dict[str, list[dict[int, int]]]
]:
    """Ordered-union merge of the module-local lookup tables.

    Returns the merged rows per section and, per section, one old->new index
    map per module. [nodedisp] in particular is stored in a different ORDER by
    different exports, so copying indices instead of remapping them silently
    recolours node types.
    """
    modules = list(modules)
    merged: dict[str, list[str]] = {}
    maps: dict[str, list[dict[int, int]]] = {}
    for section in MERGED_LOOKUPS:
        rows: list[str] = []
        index_of: dict[str, int] = {}
        per_module: list[dict[int, int]] = []
        for mod in modules:
            local: dict[int, int] = {}
            for i, body in enumerate(mod.model.lookup(section)):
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
    return merged, maps


def _check_must_match(modules: list[WagonModule]) -> None:
    base = modules[0]
    for section in MUST_MATCH:
        want = [" ".join(l.split()) for l in base.model.raw.get(section, [])
                if l.strip()]
        for mod in modules[1:]:
            got = [" ".join(l.split()) for l in mod.model.raw.get(section, [])
                   if l.strip()]
            if got != want:
                raise AssemblyError(
                    f"Section {section} differs between modules "
                    f"{base.kind!r} and {mod.kind!r}. These modules were not "
                    "exported from the same setup; merging them would change "
                    "simulation semantics.\n"
                    f"  {base.kind}: {want}\n  {mod.kind}: {got}"
                )
    logger.info("sections identical across modules: %s", ", ".join(MUST_MATCH))


def assemble(consist: list[str], catalogue: dict, name: str, seed: int = 42,
             token: str = "PRECHOD", tol: float = 1e-2) -> PathfinderModel:
    """Compose a consist and return the merged model."""
    if not consist:
        raise AssemblyError("Empty consist.")

    modules = [load_module(kind, catalogue[kind], token, tol)
               for kind in consist]
    for kind in consist:
        if kind not in catalogue:
            raise AssemblyError(f"Unknown wagon type {kind!r}.")

    _check_must_match(modules)
    merged_lookups, lookup_maps = _merge_lookups(modules)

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
        logger.warning(
            "Last module %r exposes an unused rear interface %r; it stays a "
            "stub door to the exterior.",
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

        # The seam aperture. Neither module carries an edge for its PRECHOD
        # stub, so the opening only comes into existence here; without it the
        # navmesh is stitched but Pathfinder sees no door between the wagons.
        if idx > 0:
            prev_iface = modules[idx - 1].rear
            assert prev_iface is not None
            seam_node = node_maps[idx - 1][prev_iface.node]
            seam_v = sorted(absorbed.values(), key=lambda v: out.verts[v].y)
            out.edges.append(
                Edge(kind="door", door_node=seam_node,
                     v1=seam_v[0], v2=seam_v[1])
            )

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
            new.data["behavior"] = 0
            out.occupants.append(new)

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

    _rebuild_behaviour(out, modules[0])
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

    # Every wagon join must have produced exactly one aperture.
    seams = sum(
        1 for e in model.edges
        if e.door_node is not None
        and "PRECHOD" in model.nodes[e.door_node].name.upper()
    )
    if seams != n_wagons - 1:
        problems.append(
            f"apertur rozhrani: {seams}, ocekavano {n_wagons - 1} "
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

    # Occupants must land inside the composed footprint.
    if model.occupants:
        lo, hi = model.x_extent()
        outside = [o for o in model.occupants if not lo - 1e-6 <= o.loc[0] <= hi + 1e-6]
        if outside:
            problems.append(
                f"{len(outside)} osob mimo rozsah soupravy x=[{lo:.3f},{hi:.3f}]"
            )
    return problems


def _rebuild_behaviour(out: PathfinderModel, template: WagonModule) -> None:
    """Rewrite the 'goto room ...' list to the composed model's exit rooms.

    The behaviour script hard-codes room ids. Copying it from a module would
    send occupants to rooms that no longer exist or, worse, to rooms that do
    exist but are the wrong ones -- a failure that does not raise.
    """
    rows = template.model.lookup("[behaviors]")
    if not rows:
        return
    exits = [i for i, n in enumerate(out.nodes) if "VYSTUP" in n.name.upper()]
    if not exits:
        logger.warning("No _VYSTUP rooms found; [behaviors] left as-is.")
        out.raw["[behaviors]"] = [f"{i}: {r}" for i, r in enumerate(rows)]
        return
    room_list = ", ".join(str(i) for i in exits)
    rewritten = []
    for row in rows:
        new = re.sub(r"goto room [\d,\s]+", f"goto room {room_list}", row)
        rewritten.append(new)
    out.raw["[behaviors]"] = [f"{i}: {r}" for i, r in enumerate(rewritten)]
    logger.info("[behaviors] goto room -> %d exit rooms: %s",
                len(exits), room_list)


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
                   tol: float = 5e-2) -> tuple[list[str], list[str]]:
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
    # only show up as a distorted navmesh.
    bl, rl = _room_lengths(built), _room_lengths(ref)
    for name in sorted(set(bl) & set(rl)):
        if abs(bl[name] - rl[name]) > tol:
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

    name = args.name or (args.output.stem if args.output else "consist")
    try:
        built = assemble(consist, catalogue, name=name, seed=args.seed,
                         token=token, tol=args.tol)
    except AssemblyError as exc:
        logger.error("%s", exc)
        return 1

    exit_code = 0
    problems = integrity_check(built, len(consist))
    if problems:
        logger.error("Integritni kontrola NEPROSLA:")
        for p in problems:
            logger.error("  %s", p)
        exit_code = 1
    else:
        logger.info("Integritni kontrola prosla.")

    if args.verify_against:
        failures, notes = verify_against(built, args.verify_against,
                                         tol=args.tol * 5)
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
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
