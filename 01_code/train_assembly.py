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
apertures into the walkway mesh -- see ``_stitch_walkway_mesh``. Filling in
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
* ``_stitch_walkway_mesh`` assumes the walkway is a simple strip: many verts
  along the near edge, exactly two on the far edge. It raises rather than
  guessing if that does not hold.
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

#: Sections whose contents must agree across every module that has them; a
#: mismatch means the modules came from different authoring sessions and
#: silently merging them would change simulation semantics.
#:
#: [floors] is deliberately NOT here: the walkway module declares only
#: "Floor 0,0 m" while wagons declare two floors, so floors are merged as a
#: union (see _union_named_rows).
MUST_MATCH = ("[version]", "[functions]", "[distributions]",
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
             walkway_spec: dict | None = None) -> PathfinderModel:
    """Compose a consist and return the merged model."""
    if not consist:
        raise AssemblyError("Empty consist.")

    for kind in consist:
        if kind not in catalogue:
            raise AssemblyError(f"Unknown wagon type {kind!r}.")
    modules = [load_module(kind, catalogue[kind], token, tol)
               for kind in consist]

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
        _attach_walkway(out, walkway, walkway_spec or {}, len(modules),
                        lookup_maps, tol)

    out.raw["[floors]"] = [
        f"{i}: {row.split(':', 1)[1].strip()}"
        for i, row in enumerate(
            _union_named_rows(all_modules, "[floors]",
                              re.compile(r'^\d+:\s*"([^"]*)"'))
        )
    ]

    _normalise_door_edge_kinds(out)
    _renumber_node_f2(out)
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


def _attach_walkway(out: PathfinderModel, walkway: WagonModule, spec: dict,
                    n_wagons: int, lookup_maps: dict, tol: float) -> None:
    """Append the walkway and re-point every boarding door at its room.

    The wagon modules' boarding doors ("..._up_..._door") hang on the
    exterior: their [doors] row has ``-`` as the second room. Attaching the
    walkway means filling that in. The doors, their edges and the ramps down
    to z = 0.5 already exist in the wagon modules, so no geometry is
    generated here -- only the room reference is completed.

    The walkway is NOT shifted in x: its coordinates are absolute along the
    tunnel and its length (and the position of EXIT1 within it) is a property
    of the infrastructure, not of the consist.
    """
    model = walkway.model
    room_name = spec.get("room", "LAVKA")
    pattern = re.compile(spec.get("connect_doors", r"_up_.*door$"))

    local_rooms = [i for i, n in enumerate(model.nodes) if n.name == room_name]
    if len(local_rooms) != 1:
        raise AssemblyError(
            f"Walkway module must contain exactly one room named "
            f"{room_name!r}, found {len(local_rooms)}."
        )

    # A boarding-door aperture vert can sit exactly on a vert the walkway
    # already has: the standard wagon's left door opens at x = 0.677925 and
    # the walkway module happens to carry its own vert there. Appending both
    # puts two coincident verts in the near-edge chain, which collapses one
    # quad to zero width and yields degenerate triangles. Absorb the
    # walkway's copy into the wagon's, the same way a seam is welded -- the
    # wagon's vert is the one that stitches the two meshes.
    boarding_verts: dict[tuple, int] = {}
    for e in out.edges:
        if e.door_node is None:
            continue
        if not pattern.search(out.nodes[e.door_node].name):
            continue
        for v in (e.v1, e.v2):
            p = out.verts[v]
            boarding_verts[(round(p.x, 3), round(p.y, 3), round(p.z, 3))] = v

    vmap = {}
    absorbed_here = 0
    for i, v in enumerate(model.verts):
        key = (round(v.x, 3), round(v.y, 3), round(v.z, 3))
        existing = boarding_verts.get(key)
        if existing is not None:
            vmap[i] = existing
            absorbed_here += 1
            continue
        vmap[i] = len(out.verts)
        out.verts.append(Vert(v.x, v.y, v.z))
    if absorbed_here:
        logger.info(
            "walkway: %d vert(s) coincided with a boarding-door aperture and "
            "were absorbed into it", absorbed_here,
        )

    disp_map = lookup_maps["[nodedisp]"][n_wagons]   # walkway is last
    nmap = {}
    for i, n in enumerate(model.nodes):
        nmap[i] = len(out.nodes)
        out.nodes.append(
            Node(name=n.name,
                 disp=disp_map.get(n.disp, n.disp) if n.disp >= 0 else n.disp,
                 f2=n.f2,
                 hash=_stable_hash(0, n_wagons, i, n.name),
                 path=n.path)
        )
    walkway_room = nmap[local_rooms[0]]

    for d in model.doors:
        out.doors.append(
            Door(node=nmap[d.node], width=d.width,
                 room_a=nmap[d.room_a] if d.room_a is not None else None,
                 room_b=nmap[d.room_b] if d.room_b is not None else None,
                 rest=list(d.rest))
        )

    edge_start, tri_start = len(out.edges), len(out.navmesh)
    for e in model.edges:
        out.edges.append(
            Edge(kind=e.kind, v1=vmap[e.v1], v2=vmap[e.v2],
                 door_node=nmap[e.door_node] if e.door_node is not None else None)
        )
    for t in model.navmesh:
        out.navmesh.append(
            Tri(room=nmap[t.room], state=t.state,
                v1=vmap[t.v1], v2=vmap[t.v2], v3=vmap[t.v3])
        )

    # Complete the boarding doors in the doors table.
    connected: list[Door] = []
    for door in out.doors:
        node_name = out.nodes[door.node].name
        if not pattern.search(node_name):
            continue
        if door.room_a is None and door.room_b is None:
            raise AssemblyError(f"Boarding door {node_name!r} has no room.")
        if door.room_a is not None and door.room_b is not None:
            continue                     # already connected
        if door.room_b is None:
            door.room_b = walkway_room
        else:
            door.room_a = walkway_room
        connected.append(door)

    if not connected:
        raise AssemblyError(
            f"No boarding door matched {pattern.pattern!r}; the walkway would "
            "be unreachable. Door node names present: "
            f"{sorted({n.name for n in out.nodes})}"
        )

    _stitch_walkway_mesh(out, walkway_room, edge_start, tri_start,
                         connected, tol)

    exits = [out.nodes[e.door_node].name for e in out.edges[edge_start:]
             if e.kind == "exit_door" and e.door_node is not None]
    logger.info("walkway attached: room %r, %d boarding doors connected, "
                "exit(s): %s", room_name, len(connected), exits or "NONE")
    if not exits:
        logger.warning(
            "Walkway carries no exit_door; occupants can leave the train but "
            "not the tunnel."
        )


def _stitch_walkway_mesh(out: PathfinderModel, walkway_room: int,
                         edge_start: int, tri_start: int,
                         connected: list[Door], tol: float) -> None:
    """Weave the boarding-door apertures into the walkway mesh.

    Filling in the doors table is not enough. Pathfinder routes on the
    navmesh, so an aperture only exists where the two rooms' triangles SHARE
    its vertices. The walkway module is a bare rectangular strip whose long
    edge has no vertices at the door positions, so without this the composed
    model looks connected in the doors table while occupants cannot actually
    step out of the train -- and a doors-table reachability check does not
    notice.

    The reference consist does exactly this: its walkway's long edge carries
    the door aperture vertices in x order, each consecutive pair being either
    an aperture or a wall, and the strip is fan-triangulated from the two far
    corners.
    """
    wk_verts = sorted({v for t in out.navmesh[tri_start:]
                       for v in (t.v1, t.v2, t.v3)})
    ys = [out.verts[v].y for v in wk_verts]
    y_near, y_far = min(ys), max(ys)

    near = [v for v in wk_verts if abs(out.verts[v].y - y_near) < tol]
    far = [v for v in wk_verts if abs(out.verts[v].y - y_far) < tol]
    if len(far) != 2:
        raise AssemblyError(
            f"Walkway far edge has {len(far)} verts, expected 2. The mesh is "
            "not the simple strip this stitching assumes."
        )
    far.sort(key=lambda v: out.verts[v].x)

    # Aperture vert pairs: the walkway's own doors plus the boarding doors,
    # whose verts belong to the WAGON meshes -- sharing them is the stitch.
    door_nodes = {d.node for d in connected}
    door_nodes |= {d.node for d in out.doors
                   if walkway_room in (d.room_a, d.room_b)}
    apertures: set[frozenset] = set()
    aperture_verts: set[int] = set()
    for e in out.edges:
        if e.door_node in door_nodes:
            apertures.add(frozenset((e.v1, e.v2)))
            aperture_verts.update((e.v1, e.v2))

    drift = [abs(out.verts[v].y - y_near) for v in aperture_verts]
    if drift and max(drift) > tol:
        raise AssemblyError(
            f"A boarding-door aperture sits {max(drift)*1000:.1f} mm off the "
            f"walkway edge, above tolerance {tol*1000:.1f} mm."
        )

    chain = sorted(set(near) | aperture_verts, key=lambda v: out.verts[v].x)

    # Rebuild the near-edge walls: drop the strip's original plain boundary
    # edges along it, keep everything else (side walls, far wall, apertures).
    chain_set = set(chain)
    kept = [e for e in out.edges[edge_start:]
            if e.door_node is not None
            or not ({e.v1, e.v2} <= chain_set)]
    walls = []
    for a, b in zip(chain, chain[1:]):
        if frozenset((a, b)) not in apertures:
            walls.append(Edge(kind="boundary", v1=a, v2=b))
    out.edges[edge_start:] = kept + walls

    # Triangulate as a QUAD STRIP, not a fan.
    #
    # Fanning the whole 800 m strip from one corner makes every portal between
    # adjacent triangles radiate from that single vertex. An occupant walking
    # along the corridor then crosses portals that all point back at the fan
    # centre, and the steering weaves from side to side -- measurably: a fan
    # from the rear corner cost +55 % RSET and +103 m of travel per occupant
    # against the hand-built consist.
    #
    # Mirroring each near-edge vertex onto the far edge turns the strip into
    # quads whose portals are short and perpendicular to the direction of
    # travel, which is what a corridor should look like to a navmesh.
    y_far_val = out.verts[far[0]].y
    far_chain = [far[0]]
    for v in chain[1:-1]:
        far_chain.append(len(out.verts))
        out.verts.append(Vert(out.verts[v].x, y_far_val, out.verts[v].z))
    far_chain.append(far[1])

    tris = []
    for i in range(len(chain) - 1):
        a, b = chain[i], chain[i + 1]
        c, d = far_chain[i], far_chain[i + 1]
        tris.append(Tri(room=walkway_room, state="open", v1=a, v2=b, v3=d))
        tris.append(Tri(room=walkway_room, state="open", v1=a, v2=d, v3=c))
    out.navmesh[tri_start:] = tris

    # The far wall is now segmented too; its single original edge is gone.
    far_set = set(far_chain)
    out.edges[edge_start:] = [
        e for e in out.edges[edge_start:]
        if e.door_node is not None or not ({e.v1, e.v2} <= far_set)
    ] + [
        Edge(kind="boundary", v1=a, v2=b)
        for a, b in zip(far_chain, far_chain[1:])
    ]

    logger.info(
        "walkway mesh stitched: %d verts on the near edge (%d of them door "
        "apertures), %d mirrored on the far edge, %d triangles, max drift "
        "%.1f mm",
        len(chain), len(aperture_verts), len(far_chain), len(tris),
        max(drift) * 1000 if drift else 0.0,
    )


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
    # opening unless both rooms' triangles share the aperture's vertices;
    # Pathfinder routes on the navmesh, not on the doors table. Checking only
    # the doors table (below) misses this entirely -- it is how a walkway
    # attached purely in the table passed as reachable while occupants could
    # not step onto it.
    rooms_at_vert: dict[int, set[int]] = {}
    for t in model.navmesh:
        for v in (t.v1, t.v2, t.v3):
            rooms_at_vert.setdefault(v, set()).add(t.room)
    door_rows = {d.node: d for d in model.doors}
    for e in model.edges:
        if e.door_node is None:
            continue
        door = door_rows.get(e.door_node)
        if door is None or door.room_a is None or door.room_b is None:
            continue
        shared = rooms_at_vert.get(e.v1, set()) & rooms_at_vert.get(e.v2, set())
        for room in (door.room_a, door.room_b):
            if room not in shared:
                problems.append(
                    f"dvere {model.nodes[e.door_node].name!r} maji v [doors] "
                    f"mistnost {model.nodes[room].name!r}, ale jeji navmesh "
                    "nesdili verty apertury - otvor geometricky neexistuje"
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
        "--walkway", default="lavka",
        help="Walkway module from the catalogue's 'walkway' section, or "
             "'none' to compose the train without an egress route.",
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

    name = args.name or (args.output.stem if args.output else "consist")
    try:
        built = assemble(consist, catalogue, name=name, seed=args.seed,
                         token=token, tol=args.tol,
                         walkway_spec=walkway_spec)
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
        # [param] points at "<name>_views.json"; the module files ship one
        # holding an empty list, so write the same rather than leaving
        # Pathfinder to resolve a missing path.
        views = out_path.with_name(f"{name}_views.json")
        views.write_text("[]", encoding="utf-8")
        logger.info("written %s", views)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
