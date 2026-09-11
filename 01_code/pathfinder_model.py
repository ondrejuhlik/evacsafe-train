"""Reader/writer for the Pathfinder ASCII model format (.txt export).

The format is a sequence of ``[section]`` blocks. Most sections are tables of
``id: fields`` rows whose integer ids are referenced by other sections, so any
composition of two models is really an id-renumbering problem. This module
parses only the sections that carry cross-references or geometry and keeps
every other section as verbatim lines, so a round-trip is lossless.

Sections that matter for composition
------------------------------------
[verts]      ``id: x y z``
[nodes]      ``id: "name" disp, f2, hash, "path"``  -- rooms, doors and ramps
             share one id namespace; ``disp`` indexes [nodedisp]
[doors]      ``id: node width room_a room_b - - -`` -- ``-`` means exterior
[edges]      ``id: kind v1 v2`` or ``id: door door_node v1 v2``
[navmesh]    ``id: room state v1 v2 v3``
[occupants]  ``id: {json}``  -- "loc" is a coordinate triple in a string
[events]     ``time action [args] node time`` -- references NODE ids, not door
             ids; missing this is a silent way to break a composed model

Lookup tables ([nodedisp], [occshapes], [profiles], ...) are module-local and
their order is NOT stable between exports, so indices into them must be
remapped, not copied.

Written for the EvacSafe Train pipeline; see train_assembly.py for the
composition itself.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Sections holding "id: ..." tables that this module parses structurally.
TABLE_SECTIONS = ("[verts]", "[nodes]", "[doors]", "[edges]", "[navmesh]",
                  "[occupants]")

# Lookup tables: content is opaque, but the row ORDER is a module-local index
# that other sections reference.
LOOKUP_SECTIONS = ("[nodedisp]", "[occshapes]", "[profiles]", "[behaviors]",
                   "[functions]", "[distributions]", "[component-restrictions]",
                   "[attractor-filters]")

_NODE_RE = re.compile(
    r'^"(?P<name>.*?)"\s+'
    r"(?P<disp>-?\d+)\s*,\s*"
    r"(?P<f2>-?\d+)\s*,\s*"
    r"(?P<hash>-?\d+)\s*,\s*"
    r'"(?P<path>.*)"\s*$'
)
_ROW_RE = re.compile(r"^(\d+):\s*(.*)$")


@dataclass
class Vert:
    x: float
    y: float
    z: float

    def render(self) -> str:
        return f"{_num(self.x)} {_num(self.y)} {_num(self.z)}"


@dataclass
class Node:
    name: str
    disp: int
    f2: int
    hash: int
    path: str

    def render(self) -> str:
        return f'"{self.name}" {self.disp}, {self.f2}, {self.hash}, "{self.path}"'

    @property
    def floor(self) -> str | None:
        """Floor name encoded in the node path ("Floor 1,5 m->Name")."""
        return self.path.split("->", 1)[0] if "->" in self.path else None


@dataclass
class Door:
    node: int
    width: float
    room_a: int | None      # None encodes the exterior ("-")
    room_b: int | None
    rest: list[str] = field(default_factory=lambda: ["-", "-", "-"])

    def render(self) -> str:
        a = "-" if self.room_a is None else str(self.room_a)
        b = "-" if self.room_b is None else str(self.room_b)
        return " ".join([str(self.node), _num(self.width), a, b, *self.rest])


@dataclass
class Edge:
    kind: str
    v1: int
    v2: int
    door_node: int | None = None

    def render(self) -> str:
        if self.door_node is not None:
            return f"{self.kind:<9s} {self.door_node} {self.v1} {self.v2}"
        return f"{self.kind:<9s} {self.v1} {self.v2}"


@dataclass
class Tri:
    room: int
    state: str
    v1: int
    v2: int
    v3: int

    def render(self) -> str:
        return f"{self.room} {self.state} {self.v1} {self.v2} {self.v3}"


@dataclass
class Occupant:
    data: dict[str, Any]

    def render(self) -> str:
        return json.dumps(self.data, separators=(",", ":"))

    @property
    def loc(self) -> tuple[float, float, float]:
        return tuple(float(p) for p in self.data["loc"].split())  # type: ignore

    def offset_x(self, dx: float) -> None:
        x, y, z = self.loc
        self.data["loc"] = f"{_num(x + dx)} {_num(y)} {_num(z)}"


def _num(value: float) -> str:
    """Render a float the way the exporter does: shortest round-tripping form.

    Pathfinder writes full double precision; repr() round-trips exactly and
    drops trailing zeros, so a parse/serialise cycle does not perturb
    coordinates. The exponent is upper-cased because the exporter is Java
    ("8.32E-17"): the two forms parse identically, but keeping the exporter's
    spelling makes a git diff between a re-export and a composed file show
    only the real changes.
    """
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value)}.0"
    return repr(value).replace("e", "E")


class PathfinderModel:
    """A parsed Pathfinder .txt model.

    ``raw`` keeps every section's original lines in file order. Parsed
    sections are mirrored into the typed attributes; ``render`` writes the
    typed data back and passes everything else through untouched.
    """

    def __init__(self) -> None:
        self.order: list[str] = []
        self.raw: dict[str, list[str]] = {}
        self.verts: list[Vert] = []
        self.nodes: list[Node] = []
        self.doors: list[Door] = []
        self.edges: list[Edge] = []
        self.navmesh: list[Tri] = []
        self.occupants: list[Occupant] = []
        self.events: list[list[str]] = []
        self.source: Path | None = None
        #: Filled by train_assembly when a walkway is generated: the realised
        #: distances from the train to the nearest exit ahead / behind. They
        #: are dataset features, not geometry, so they ride along rather than
        #: being re-derived from the file.
        self.exit_distances: dict[str, float] = {}
        # Occupants deliberately given a non-evacuating behaviour, so
        # that "Did not Complete" can be read against an expectation
        # instead of being taken for a geometry defect.
        self.parked_occupants: int = 0
        #: Pre-movement distribution actually written, or None when the
        #: modules' own distribution was kept.
        self.premovement: dict | None = None
        #: Realised profile composition after mixing, profile name -> count.
        #: Empty when the modules' own composition was kept.
        self.population_mix: dict[str, int] = {}

    # -- reading ----------------------------------------------------------

    @classmethod
    def from_file(cls, path: Path | str) -> "PathfinderModel":
        path = Path(path)
        model = cls()
        model.source = path
        current: str | None = None
        with path.open(encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\n").rstrip("\r")
                stripped = line.strip()
                if stripped.startswith("[") and stripped.endswith("]"):
                    current = stripped
                    if current not in model.raw:
                        model.order.append(current)
                        model.raw[current] = []
                    continue
                if current is not None:
                    model.raw[current].append(line)
        model._parse()
        return model

    @staticmethod
    def _rows(lines: list[str]) -> list[tuple[int, str]]:
        rows = []
        for line in lines:
            match = _ROW_RE.match(line.strip())
            if match:
                rows.append((int(match.group(1)), match.group(2)))
        return rows

    def _parse(self) -> None:
        def expect_dense(rows, section):
            """Ids must be dense and 0-based, otherwise list indices lie."""
            ids = [i for i, _ in rows]
            if ids != list(range(len(ids))):
                raise ValueError(
                    f"{self.source}: {section} ids are not dense 0..n-1 "
                    f"(got {ids[:5]}...). Renumbering would corrupt references."
                )

        rows = self._rows(self.raw.get("[verts]", []))
        expect_dense(rows, "[verts]")
        for _, body in rows:
            parts = body.split()
            self.verts.append(Vert(*(float(p) for p in parts[:3])))

        rows = self._rows(self.raw.get("[nodes]", []))
        expect_dense(rows, "[nodes]")
        for _, body in rows:
            match = _NODE_RE.match(body.strip())
            if not match:
                raise ValueError(f"{self.source}: unparseable [nodes] row: {body!r}")
            self.nodes.append(
                Node(
                    name=match.group("name"),
                    disp=int(match.group("disp")),
                    f2=int(match.group("f2")),
                    hash=int(match.group("hash")),
                    path=match.group("path"),
                )
            )

        rows = self._rows(self.raw.get("[doors]", []))
        expect_dense(rows, "[doors]")
        for _, body in rows:
            parts = body.split()
            self.doors.append(
                Door(
                    node=int(parts[0]),
                    width=float(parts[1]),
                    room_a=None if parts[2] == "-" else int(parts[2]),
                    room_b=None if parts[3] == "-" else int(parts[3]),
                    rest=parts[4:] or ["-", "-", "-"],
                )
            )

        rows = self._rows(self.raw.get("[edges]", []))
        expect_dense(rows, "[edges]")
        for _, body in rows:
            parts = body.split()
            # Discriminate on arity, not on the kind name. Both "door" and
            # "exit_door" carry a node reference (kind node v1 v2), while
            # "boundary" does not (kind v1 v2). Matching on the literal "door"
            # silently drops exit_door's last token, and since every wagon
            # module contains an exit_door that corrupts the geometry.
            if len(parts) == 4:
                self.edges.append(
                    Edge(kind=parts[0], door_node=int(parts[1]),
                         v1=int(parts[2]), v2=int(parts[3]))
                )
            elif len(parts) == 3:
                self.edges.append(
                    Edge(kind=parts[0], v1=int(parts[1]), v2=int(parts[2]))
                )
            else:
                raise ValueError(
                    f"{self.source}: [edges] row has {len(parts)} tokens, "
                    f"expected 3 or 4: {body!r}"
                )

        rows = self._rows(self.raw.get("[navmesh]", []))
        expect_dense(rows, "[navmesh]")
        for _, body in rows:
            parts = body.split()
            self.navmesh.append(
                Tri(room=int(parts[0]), state=parts[1],
                    v1=int(parts[2]), v2=int(parts[3]), v3=int(parts[4]))
            )

        rows = self._rows(self.raw.get("[occupants]", []))
        expect_dense(rows, "[occupants]")
        for _, body in rows:
            self.occupants.append(Occupant(json.loads(body)))

        # [events] rows carry no id prefix.
        for line in self.raw.get("[events]", []):
            if line.strip():
                self.events.append(line.split())

    # -- convenience ------------------------------------------------------

    def lookup(self, section: str) -> list[str]:
        """Rows of a lookup table, in index order, without the 'id:' prefix."""
        return [body for _, body in self._rows(self.raw.get(section, []))]

    def param_lines(self) -> list[str]:
        return list(self.raw.get("[param]", []))

    def x_extent(self) -> tuple[float, float]:
        xs = [v.x for v in self.verts]
        return min(xs), max(xs)

    def verts_on_plane(self, x: float, tol: float = 1e-3) -> list[int]:
        return [i for i, v in enumerate(self.verts) if abs(v.x - x) < tol]

    def node_index(self, predicate) -> list[int]:
        return [i for i, n in enumerate(self.nodes) if predicate(n)]

    def door_for_node(self, node_id: int) -> int | None:
        for i, d in enumerate(self.doors):
            if d.node == node_id:
                return i
        return None

    # -- writing ----------------------------------------------------------

    def render(self) -> str:
        out: list[str] = []
        typed = {
            "[verts]": [v.render() for v in self.verts],
            "[nodes]": [n.render() for n in self.nodes],
            "[doors]": [d.render() for d in self.doors],
            "[edges]": [e.render() for e in self.edges],
            "[navmesh]": [t.render() for t in self.navmesh],
            "[occupants]": [o.render() for o in self.occupants],
        }
        for section in self.order:
            out.append(section)
            if section in typed:
                for i, body in enumerate(typed[section]):
                    out.append(f"{i}: {body}")
            elif section == "[events]":
                for tokens in self.events:
                    out.append(" ".join(tokens))
            else:
                out.extend(self.raw[section])
            out.append("")
        return "\n".join(out).rstrip("\n") + "\n"

    def to_file(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(self.render())
