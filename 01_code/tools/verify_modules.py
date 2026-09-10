"""Check the wagon modules against occupant_profiles.yaml and for defects.

Exists because the modules are authored in the Pathfinder GUI and exported
independently, so a change in one of them can disagree with the config, or
with the other modules, in ways the solver accepts without complaint. Every
class of problem checked here has actually occurred in this project:

  - profile parameters drifting from occupant_profiles.yaml
  - a profile renamed in the GUI (OOSPO -> Wheelchair), which silently
    stopped the wheelchair parking from matching anything
  - speed-density left unset on a profile whose speed is a FREE walking
    speed, so density never slows it
  - [functions] and [distributions] exported in different orders per
    module, making index references mean different things
  - collapsed navmesh triangles left over from splitting rooms

Reports per module and names it explicitly: an earlier round of this was
done by reading room names out of an assembled consist, which attributed
celo's collapsed triangles to gastro and sent the fix to the wrong file.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from pathfinder_model import PathfinderModel  # noqa: E402

logger = logging.getLogger("verify_modules")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

#: Below this a navmesh triangle carries no area and is a leftover, not a
#: surface. Compared in 3D: an XY projection flags legitimate vertical faces
#: such as the boarding ramps.
AREA_EPS = 1e-9

#: A room narrower than this in y, and long in x, is read as an aisle. Not a
#: defect either way -- the dining car's aisle is deliberately wider.
AISLE_MAX_WIDTH = 1.8
AISLE_MIN_LENGTH = 3.0

#: How closely a distribution in the model must match the YAML. Shoulder
#: widths are in cm and speeds in m/s, so the tolerance is relative.
REL_TOL = 1e-3


def parse_dist(row: str) -> dict | None:
    """Read one [distributions] row into numbers, units stripped."""
    try:
        raw = json.loads(row.replace("\\/", "/"))
    except json.JSONDecodeError:
        return None

    def num(v):
        if isinstance(v, (int, float)):
            return float(v)
        m = re.match(r"\s*(-?[\d.eE+-]+)", str(v))
        return float(m.group(1)) if m else None

    out = {"type": raw.get("type")}
    for key in ("val", "min", "max", "mean", "stDev"):
        if key in raw:
            out[key] = num(raw[key])
    return out


def close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-9)


def sfpe_function_index(model: PathfinderModel) -> int | None:
    """Index of the SFPE (Nelson-Mowrer) curve in [functions], if present.

    Identified by shape rather than by position, since the export order
    varies: a two-point piecewise line whose normalised slope matches
    -0.266/(1-0.266*0.54) = -0.311 per person/m2.
    """
    want_slope = -0.266 / (1 - 0.266 * 0.54)
    for i, row in enumerate(model.lookup("[functions]")):
        if not row.strip():
            continue
        try:
            f = json.loads(row)
        except json.JSONDecodeError:
            continue
        if f.get("type") != "pw" or len(f.get("x", [])) != 2:
            continue
        (x0, x1), (y0, y1) = f["x"], f["y"]
        if x1 <= x0:
            continue
        slope = (y1 - y0) / (x1 - x0)
        if math.isclose(slope, want_slope, rel_tol=0.02):
            return i
    return None


def no_reduction_indices(model: PathfinderModel) -> set[int]:
    """Every [functions] index that means "do not reduce speed".

    There is usually more than one: the exports here carry both a
    const 1.0 and a piecewise line flat at 1.0, and either is a correct
    target for a profile whose speed already embeds density. Returning only
    the first flagged a perfectly good Adult profile as wrong.
    """
    out: set[int] = set()
    for i, row in enumerate(model.lookup("[functions]")):
        if not row.strip():
            continue
        try:
            f = json.loads(row)
        except json.JSONDecodeError:
            continue
        if f.get("type") == "const" and close(f.get("val"), 1.0):
            out.add(i)
        elif f.get("type") == "pw" and set(f.get("y", [])) == {1.0}:
            out.add(i)
    return out


#: A profile deadlocks when its reduced diameter leaves too little room to
#: negotiate the narrowest aperture. MEASURED on the four-wagon consist with
#: a 53 cm aisle: geomdiameter 0.50 m stranded 71 of 206 occupants for good,
#: while 0.47 m and everything below cleared completely at a stable
#: 713-715 s. So the cliff sits between 0.943 and 0.887 of the aperture, and
#: the mechanism is one agent's steering clearance -- NOT two agents passing,
#: which would have put the limit near half the aperture.
DEADLOCK_RATIO = 0.90

#: Slivers left in the exports: each ramp door carries a 0.1 mm edge beside
#: its real 90 cm one. Harmless, but they must not be read as the aperture.
MIN_REAL_APERTURE = 0.01


def aperture_widths(model: PathfinderModel) -> list[tuple[float, str]]:
    """(width, door name) for every aperture wide enough to be one."""
    out = []
    for e in model.edges:
        if e.door_node is None:
            continue
        a, b = model.verts[e.v1], model.verts[e.v2]
        w = math.hypot(a.x - b.x, a.y - b.y)
        if w >= MIN_REAL_APERTURE:
            out.append((w, model.nodes[e.door_node].name))
    return sorted(out)


def degenerate_triangles(model: PathfinderModel) -> list[tuple]:
    out = []
    for k, t in enumerate(model.navmesh):
        a, b, c = model.verts[t.v1], model.verts[t.v2], model.verts[t.v3]
        ux, uy, uz = b.x - a.x, b.y - a.y, b.z - a.z
        vx, vy, vz = c.x - a.x, c.y - a.y, c.z - a.z
        cx = uy * vz - uz * vy
        cy = uz * vx - ux * vz
        cz = ux * vy - uy * vx
        area = 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
        if area < AREA_EPS:
            out.append((k, model.nodes[t.room].name, area,
                        (t.v1, t.v2, t.v3)))
    return out


def room_extents(model: PathfinderModel) -> dict[int, tuple]:
    per = defaultdict(list)
    for t in model.navmesh:
        per[t.room].extend((t.v1, t.v2, t.v3))
    out = {}
    for room, verts in per.items():
        xs = [model.verts[v].x for v in verts]
        ys = [model.verts[v].y for v in verts]
        out[room] = (max(xs) - min(xs), max(ys) - min(ys))
    return out


def profile_rows(model: PathfinderModel) -> dict[str, dict]:
    """Name -> {key: raw value} for every profile in the model."""
    out = {}
    for row in model.lookup("[profiles]"):
        if not row.strip():
            continue
        name = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if not name:
            continue
        fields = dict(re.findall(r'"(OccProfile\.[A-Z_]+)":("?[^",}]*"?)',
                                 row))
        out[name.group(1)] = {k: v.strip('"') for k, v in fields.items()}
    return out


def behaviour_rows(model: PathfinderModel) -> dict[int, tuple[str, str]]:
    """index -> (name, script) for [behaviors]."""
    out = {}
    for i, row in enumerate(model.lookup("[behaviors]")):
        if not row.strip():
            continue
        nm = re.search(r'"name":"([^"]*)"', row)
        sc = re.search(r'"script":"([^"]*)"', row)
        out[i] = (nm.group(1) if nm else f"<bez jmena {i}>",
                  sc.group(1) if sc else "")
    return out


def profile_index_names(model: PathfinderModel) -> dict[int, str]:
    out = {}
    for i, row in enumerate(model.lookup("[profiles]")):
        m = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if m:
            out[i] = m.group(1)
    return out


def check_module(kind: str, path: Path, profiles_cfg: dict,
                 spec: dict) -> tuple[list[str], list[str]]:
    """Return (problems, notes) for one module."""
    problems: list[str] = []
    notes: list[str] = []
    model = PathfinderModel.from_file(path)

    # --- collapsed triangles
    bad = degenerate_triangles(model)
    if bad:
        by_room: dict[str, int] = defaultdict(int)
        for _, room, _, _ in bad:
            by_room[room] += 1
        problems.append(
            f"{len(bad)} navmesh trojuhelniku s nulovou plochou ve 3D: "
            + ", ".join(f"{r} x{n}" for r, n in sorted(by_room.items()))
        )
        for k, room, area, verts in bad[:3]:
            p = [model.verts[v] for v in verts]
            same = all(close(q.x, p[0].x) and close(q.y, p[0].y) for q in p)
            problems.append(
                f"   tri {k} v {room}, verty {verts}, plocha {area:.1e}"
                + ("  (vsechny tri verty v jednom bode)" if same else "")
            )

    # --- interfaces declared in the catalogue must exist
    names = {n.name for n in model.nodes}
    for side in ("front", "rear"):
        want = spec.get(side)
        if want and want not in names:
            problems.append(f"rozhrani {side}={want!r} v modelu neexistuje")

    # --- aisle
    extents = room_extents(model)
    aisles = [(model.nodes[r].name, dx, dy) for r, (dx, dy) in extents.items()
              if dx >= AISLE_MIN_LENGTH and dy <= AISLE_MAX_WIDTH]
    if aisles:
        for nm, dx, dy in sorted(aisles, key=lambda a: -a[1])[:2]:
            two = 2 * 0.457
            notes.append(
                f"ulicka {nm}: {dx:.2f} x {dy:.2f} m -> dva prumerni "
                f"dospeli potrebuji {two:.2f} m, "
                + ("PROJDOU" if dy >= two else "jednorady pruchod")
            )
    else:
        notes.append("zadna mistnost neodpovida ulicce (dx>=%.0f, dy<=%.1f)"
                     % (AISLE_MIN_LENGTH, AISLE_MAX_WIDTH))

    # --- narrowest aperture, against which the reduced diameters are read
    apertures = aperture_widths(model)
    narrowest = apertures[0][0] if apertures else None
    if narrowest is not None:
        notes.append(
            f"nejuzsi apertura {narrowest * 100:.1f} cm ({apertures[0][1]}), "
            f"takze geomdiameter nad {narrowest * DEADLOCK_RATIO * 100:.1f} cm "
            f"hrozi zablokovanim")

    # --- profiles against the config
    dists = [parse_dist(r) for r in model.lookup("[distributions]")]
    shapes = [r for r in model.lookup("[occshapes]")]
    sfpe = sfpe_function_index(model)
    no_red = no_reduction_indices(model)
    by_name = profile_rows(model)

    wanted = {v["pathfinder_name"]: (k, v) for k, v in profiles_cfg.items()}
    for pf_name, fields in by_name.items():
        if pf_name not in wanted:
            notes.append(f"profil {pf_name!r} neni v occupant_profiles.yaml")
            continue
        key, cfg = wanted[pf_name]

        # speed
        want_speed = cfg.get("speed") or {}
        mv = fields.get("OccProfile.MAXVEL")
        if want_speed and mv is None:
            problems.append(f"profil {pf_name}: chybi MAXVEL")
        elif mv is not None and mv.isdigit():
            got = dists[int(mv)] if int(mv) < len(dists) else None
            if got is None:
                problems.append(f"profil {pf_name}: MAXVEL={mv} mimo tabulku")
            else:
                for fld, cfgk in (("mean", "mean"), ("stDev", "std"),
                                  ("min", "min"), ("max", "max")):
                    if cfgk in want_speed and not close(
                            got.get(fld), float(want_speed[cfgk])):
                        problems.append(
                            f"profil {pf_name}: rychlost {fld}="
                            f"{got.get(fld)} proti konfiguraci "
                            f"{want_speed[cfgk]}")

        # shoulder width, reached through the occshape
        want_w = cfg.get("shoulder_width") or {}
        sh = fields.get("OccProfile.SHAPE")
        if sh is not None and sh.isdigit() and int(sh) < len(shapes):
            dd = re.search(r"diameterdist=(\d+)", shapes[int(sh)])
            if dd and int(dd.group(1)) < len(dists):
                got = dists[int(dd.group(1))]
                for fld, cfgk in (("mean", "mean"), ("stDev", "std"),
                                  ("min", "min"), ("max", "max")):
                    if cfgk in want_w and not close(
                            got.get(fld), float(want_w[cfgk])):
                        problems.append(
                            f"profil {pf_name}: ramena {fld}="
                            f"{got.get(fld)} proti konfiguraci "
                            f"{want_w[cfgk]}")
            gd = re.search(r"geomdiameter=([\d.]+)", shapes[int(sh)])
            if "min_diameter" in cfg:
                if not gd or not close(float(gd.group(1)),
                                       float(cfg["min_diameter"])):
                    problems.append(
                        f"profil {pf_name}: geomdiameter="
                        f"{gd.group(1) if gd else 'chybi'} proti konfiguraci "
                        f"{cfg['min_diameter']}")
            elif gd:
                notes.append(f"profil {pf_name}: geomdiameter "
                             f"{gd.group(1)} m (konfigurace neurcuje)")
            if gd and narrowest is not None:
                val = float(gd.group(1))
                if val > narrowest * DEADLOCK_RATIO:
                    problems.append(
                        f"profil {pf_name}: geomdiameter {val * 100:.1f} cm je "
                        f"{val / narrowest:.3f} nejuzsi apertury "
                        f"({narrowest * 100:.1f} cm), tedy nad prahem "
                        f"{DEADLOCK_RATIO:.2f}. Merene: pri tomto podilu "
                        f"osoby v ulicce natrvalo uvaznou a zvyseni max_time "
                        f"nepomuze")

        # speed-density: the reason this check exists
        want_sd = cfg.get("speed_density")
        fu = fields.get("OccProfile.FUNDAMENTAL")
        # MEASURED: an absent key already means the SFPE curve. Setting it
        # explicitly on Child and Senior gave a bit-identical run, so
        # Pathfinder writes it only when it differs from that default.
        # Absence therefore SATISFIES sfpe and VIOLATES constant.
        if want_sd == "sfpe":
            if fu is None:
                notes.append(
                    f"profil {pf_name}: FUNDAMENTAL nenastaven, coz je "
                    f"default a ten je SFPE - konfiguraci odpovida")
            elif sfpe is not None and int(fu) != sfpe:
                problems.append(
                    f"profil {pf_name}: FUNDAMENTAL={fu}, ale konfigurace "
                    f"zada SFPE, coz je funkce {sfpe}"
                    + (" (nastaveno na funkci bez redukce)"
                       if int(fu) in no_red else ""))
        elif want_sd == "constant":
            if fu is None:
                problems.append(
                    f"profil {pf_name}: FUNDAMENTAL nenastaven, takze plati "
                    f"default SFPE, ale konfigurace zada ZADNOU redukci. "
                    f"Rychlost je merena v ulicce a hustotu uz obsahuje, "
                    f"takze SFPE by ji pocitala dvakrat"
                    + (f" (nastav funkci {sorted(no_red)})" if no_red
                       else ""))
            elif no_red and int(fu) not in no_red:
                problems.append(
                    f"profil {pf_name}: FUNDAMENTAL={fu}, ale konfigurace "
                    f"zada zadnou redukci; bez redukce jsou funkce "
                    f"{sorted(no_red)}")

        sq = fields.get("OccProfile.MIN_SQUEEZE_FACTOR_CONST")
        if "squeeze_factor" in cfg and (
                sq is None or not close(float(sq),
                                        float(cfg["squeeze_factor"]))):
            problems.append(
                f"profil {pf_name}: squeeze={sq or 'default 0,7'} proti "
                f"konfiguraci {cfg['squeeze_factor']}")

    for pf_name in wanted:
        if pf_name not in by_name:
            notes.append(f"profil {pf_name!r} z konfigurace v modulu neni")

    # --- occupants
    counts: dict[str, int] = defaultdict(int)
    prof_by_idx = {}
    for i, row in enumerate(model.lookup("[profiles]")):
        m = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if m:
            prof_by_idx[i] = m.group(1)
    for occ in model.occupants:
        counts[prof_by_idx.get(occ.data.get("profile"), "?")] += 1
    notes.append("osob: " + ", ".join(
        f"{k}={v}" for k, v in sorted(counts.items())) or "zadne")

    # --- profile x behaviour pairing in [occupants]
    # The profile mix becomes a dataset variable, so every occupant must
    # carry the behaviour belonging to its profile -- otherwise an adult
    # descends with a senior's delay and the mix means nothing.
    beh = behaviour_rows(model)
    pidx = profile_index_names(model)
    want_beh = {sp["pathfinder_name"]: sp.get("pathfinder_behavior")
                for sp in profiles_cfg.values() if "pathfinder_name" in sp}
    pairs: dict[tuple, int] = defaultdict(int)
    for occ in model.occupants:
        pn = pidx.get(occ.data.get("profile"))
        bn = beh.get(occ.data.get("behavior"), ("?", ""))[0]
        pairs[(pn, bn)] += 1
    bad = 0
    for (pn, bn), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        target = want_beh.get(pn)
        if target is None:          # e.g. wheelchair, paired at assembly
            continue
        if bn != target:
            bad += n
            problems.append(
                f"parovani profil x behavior: {n} osob ma profil {pn!r} "
                f"ale behavior {bn!r}; konfigurace zada {target!r}")
    if not bad and pairs:
        notes.append("parovani profil x behavior: v poradku u vsech "
                     f"{sum(pairs.values())} osob")

    # Behaviours of one name must not differ between modules; the assembler
    # keeps the first and ignores the rest, so a difference here silently
    # decides which delay a profile gets.
    seen: dict[str, set] = defaultdict(set)
    for name, script in beh.values():
        seen[name].add(re.sub(r"goto room [\d,\s]+", "goto room *", script))
    for name, scripts in sorted(seen.items()):
        if len(scripts) > 1:
            problems.append(f"behavior {name!r} ma v tomto modulu "
                            f"{len(scripts)} verze scriptu")
    # Pre-movement wait is the leading `wait` before any goto.
    for i, (name, script) in sorted(beh.items()):
        if not script:
            continue
        if not script.lstrip().startswith("wait"):
            problems.append(
                f"behavior {i} ({name!r}) nema premovement wait - osoba "
                f"vyrazi v t=0, zatimco ostatni cekaji podle distribuce")

    # --- colours: one per profile, so profiles are told apart in the viewer
    # Reported as a note, not a defect: the assembler forces them from the
    # config, so a module differing here only affects the standalone view.
    for row in model.lookup("[profiles]"):
        m = re.search(r'"OccProfile\.NAME":"([^"]*)"', row)
        if not m:
            continue
        spec = next((sp for sp in profiles_cfg.values()
                     if sp.get("pathfinder_name") == m.group(1)), None)
        want = (spec or {}).get("color")
        if not want:
            continue
        got = re.search(r'"OccProfile\.COLOR":\[([^]]*)\]', row)
        vals = [float(x) for x in got.group(1).split(",")] if got else None
        if vals is None or any(not close(a, b)
                               for a, b in zip(vals, want)):
            notes.append(
                f"profil {m.group(1)}: barva {vals} v modulu neodpovida "
                f"konfiguraci {want}; assembler ji pri skladani prepise")

    n_override = sum(1 for o in model.occupants
                     if "OccProfile.MAXVEL" in o.data)
    if n_override:
        notes.append(
            f"{n_override} z {len(model.occupants)} osob nese vlastni "
            f"MAXVEL, ktery PREBIJI distribuci profilu; assign_occupants ho "
            f"pri prirazeni jineho profilu maze")
    return problems, notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modules", type=Path,
                    default=CONFIG_DIR / "train_modules.yaml")
    ap.add_argument("--profiles", type=Path,
                    default=CONFIG_DIR / "occupant_profiles.yaml")
    ap.add_argument("--only", nargs="*", help="check just these module kinds")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.modules.open(encoding="utf-8") as fh:
        catalogue = yaml.safe_load(fh)["modules"]
    with args.profiles.open(encoding="utf-8") as fh:
        profiles_cfg = yaml.safe_load(fh)["profiles"]

    # Module paths in the catalogue are repo-relative, so the base is the
    # repo root -- derived from THIS file, not from how deep the catalogue
    # happens to sit. Deriving it from the catalogue silently resolved
    # against the wrong root for any catalogue outside 01_code/config,
    # which is exactly where a test catalogue goes.
    root = Path(__file__).resolve().parents[2]
    total = 0
    for kind, spec in catalogue.items():
        if args.only and kind not in args.only:
            continue
        path = root / spec["path"]
        print(f"=== {kind}  ({path.name}) ===")
        if not path.is_file():
            print(f"  CHYBI: {path}")
            total += 1
            continue
        problems, notes = check_module(kind, path, profiles_cfg, spec)
        for n in notes:
            print(f"  .  {n}")
        for p in problems:
            print(f"  !! {p}")
        total += len(problems)
        if not problems:
            print("  -> bez zavad")
        print()

    print(f"celkem zavad: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
