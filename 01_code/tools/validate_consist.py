"""Run a composed consist through Pathfinder and check the routes are sane.

Why this exists
---------------
Static checks in train_assembly verify that a composed model is topologically
sound: ids resolve, apertures are stitched, every occupied room reaches an
exit. None of that can tell whether the navmesh routes WELL. A fan
triangulation of the walkway once produced a model that passed every static
check while occupants wove from side to side and walked 103 m further than
necessary -- RSET came out 55 % high.

The symptom is measurable, so measure it: run the model and compare the
distance occupants actually travelled against the distance they would cover
going more or less straight to the exit they used.

    detour = travelled / reference

The reference distance per occupant is the best two-leg route: to a boarding
door, then along the walkway to an exit. It is not a strict geometric lower
bound -- a real route has to follow an aisle and a ramp -- but it is stable
and cheap. Measured on the 4-wagon ICE3neo consist, whose occupants walk
~230 m:

    hand-built reference      detour avg 1.067   max 1.135
    composed, fan walkway     detour avg 1.199   max 1.549   <- the bug
    composed, quad walkway    detour avg 1.062   max 1.134

Hence the default thresholds of 1.15 and 1.30.

The ratio is SCALE-DEPENDENT, though, so those thresholds do not generalise
on their own. Queueing at a door makes occupants mill about and the travel
distance counts that: over a 230 m walk it is a few per cent, over a 40 m
walk it dominates. A parametric walkway with an exit beside the nose measured
1.27 while routing perfectly -- every occupant used the nearest exit, nobody
walked the wrong way, no track-side door was touched. Enforcing 1.15 there
would have been a false alarm.

The thresholds are therefore applied only above --detour-min-reference
(default 100 m of mean reference distance); below it the numbers are reported
and left to judgement. For short walks the dependable check is --baseline:
run the same consist composed two ways and compare directly.

Usage
-----
    python tools/validate_consist.py --model 99_scratch/test3/ICE3neo_3vozy.txt
    python tools/validate_consist.py --model built.txt --baseline reference.txt

Each model runs in its own directory: Pathfinder writes its outputs next to
the input file using the names in [param], so two runs sharing a directory
overwrite each other's results.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "01_code"))

from pathfinder_model import PathfinderModel  # noqa: E402

logger = logging.getLogger("validate_consist")

DEFAULT_DETOUR_MEAN = 1.15
DEFAULT_DETOUR_MAX = 1.30


class ValidationError(RuntimeError):
    """Raised when the model cannot be run at all."""


def _cz_float(text: str) -> float:
    """Pathfinder writes decimal commas."""
    return float(text.strip().replace(",", "."))


def pathfinder_console() -> tuple[Path, str]:
    """Resolve the headless solver from config/paths.yaml."""
    cfg_path = REPO_ROOT / "01_code" / "config" / "paths.yaml"
    with cfg_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    pf = cfg.get("pathfinder") or {}
    exe = pf.get("console_exe")
    mainclass = pf.get("console_mainclass", "inferno/TestSim")
    if not exe or not Path(exe).is_file():
        raise ValidationError(
            f"Headless solver not found (paths.yaml pathfinder.console_exe = "
            f"{exe!r})."
        )
    return Path(exe), mainclass


def run_simulation(model_path: Path, workdir: Path, timeout: int) -> Path:
    """Copy the model into its own directory and run the solver there."""
    exe, mainclass = pathfinder_console()
    workdir.mkdir(parents=True, exist_ok=True)
    local = workdir / model_path.name
    shutil.copy2(model_path, local)

    # [param] names a views file; the modules ship one, so provide it.
    views = workdir / f"{model_path.stem}_views.json"
    if not views.exists():
        views.write_text("[]", encoding="utf-8")

    logger.info("running solver on %s", local)
    result = subprocess.run(
        [str(exe), f"-W-MainClass={mainclass}", local.name],
        cwd=workdir, capture_output=True, text=True, timeout=timeout,
    )
    log = workdir / "solver.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8",
                   errors="replace")
    if result.returncode != 0:
        raise ValidationError(
            f"Solver exited with {result.returncode}; see {log}"
        )
    return log


def parse_summary(log_text: str) -> dict:
    """Pull completion times, travel distances and door usage from the log."""
    out: dict = {"doors": {}}

    def block(header: str) -> dict:
        m = re.search(
            rf"{re.escape(header)}.*?Min:\s*([\d,.]+).*?Max:\s*([\d,.]+)"
            rf".*?Average:\s*([\d,.]+).*?StdDev:\s*([\d,.]+)",
            log_text, re.S,
        )
        if not m:
            return {}
        return {
            "min": _cz_float(m.group(1)), "max": _cz_float(m.group(2)),
            "avg": _cz_float(m.group(3)), "std": _cz_float(m.group(4)),
        }

    out["completion"] = block("Completion Times for All Occupants")
    out["travel"] = block("Travel Distances for All Occupants")

    m = re.search(r"Total Occupants:\s*(\d+)", log_text)
    out["occupants"] = int(m.group(1)) if m else None

    tail = re.findall(r"OCCS=\s*(\d+)", log_text)
    out["remaining"] = int(tail[-1]) if tail else None

    return out


def parse_door_usage(summary_path: Path) -> dict[str, int]:
    """Door Flow Rates from <name>_summary.txt.

    Read from the summary FILE rather than the solver's stdout: the file is
    the canonical, tab-separated form -- the same one 02_Dataset.py will parse
    for Total_Use, First_In and Last_Out, with Czech decimal commas and the
    "Floor 0,0 m->DoorXX" prefix.
    """
    if not summary_path.is_file():
        logger.warning("summary not found: %s", summary_path)
        return {}
    doors: dict[str, int] = {}
    in_block = False
    for line in summary_path.read_text(encoding="utf-8",
                                       errors="replace").splitlines():
        if line.startswith("Door Flow Rates"):
            in_block = True
            continue
        if in_block:
            if not line.strip():
                break
            cols = [c.strip() for c in line.split("\t")]
            if len(cols) < 5 or cols[0] in ("Door", ""):
                continue
            try:
                doors[cols[0]] = int(cols[4])
            except ValueError:
                continue
    return doors


def _open_exits(model: PathfinderModel) -> list[tuple[float, float, float, str, int]]:
    """Open exit apertures as (x, y, z, name, room).

    A door shut by a close_door event at t=0 is not a way out, so the
    track-side doors are excluded even though they are exit_door edges.
    """
    closed = {int(t[2]) for t in model.events
              if len(t) > 2 and t[1] == "close_door"}
    door_of = {d.node: d for d in model.doors}
    out = []
    for e in model.edges:
        if e.kind != "exit_door" or e.door_node is None:
            continue
        if e.door_node in closed:
            continue
        door = door_of.get(e.door_node)
        room = None
        if door is not None:
            room = door.room_a if door.room_a is not None else door.room_b
        a, b = model.verts[e.v1], model.verts[e.v2]
        out.append(((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2,
                    model.nodes[e.door_node].name, room))
    return out


def reference_distances(model: PathfinderModel) -> dict:
    """Per-occupant distance for a route that wastes nothing.

    A straight line to the exit is not a usable reference: occupants inside
    the train cannot walk towards an exit through the side of a carriage,
    they have to reach a boarding door first. With one exit 230 m away that
    constraint is lost in the noise, but with an exit beside the nose it
    dominates -- an early version of this metric flagged a perfectly good
    model because of it.

    So the reference is the best two-leg route: to a boarding door, then
    along the walkway to an exit. Occupants already in the exit's own room
    just go straight there.

        min over (door, exit) of |dx to door| + offsets + |dx door to exit|
    """
    exits = _open_exits(model)
    if not exits:
        raise ValidationError("Model has no open exit_door.")
    exit_rooms = {room for *_, room in exits if room is not None}

    # Transfer apertures: doors joining an exit-bearing room (the walkway) to
    # anywhere else. Derived from the door table, so no naming assumptions.
    transfers = []
    for d in model.doors:
        if d.room_a is None or d.room_b is None:
            continue
        if (d.room_a in exit_rooms) == (d.room_b in exit_rooms):
            continue
        for e in model.edges:
            if e.door_node != d.node:
                continue
            a, b = model.verts[e.v1], model.verts[e.v2]
            transfers.append(((a.x + b.x) / 2, (a.y + b.y) / 2,
                              (a.z + b.z) / 2))
    if not transfers:
        raise ValidationError(
            "No door joins the exit room to the rest of the model."
        )

    dists = []
    for occ in model.occupants:
        x, y, z = occ.loc
        direct = min(abs(x - ex) + abs(y - ey) + abs(z - ez)
                     for ex, ey, ez, _, _ in exits)
        via = min(
            abs(x - dx) + abs(y - dy) + abs(z - dz)
            + min(abs(dx - ex) for ex, *_ in exits)
            for dx, dy, dz in transfers
        )
        dists.append(min(direct, via))
    return {
        "exits": [name for _, _, _, name, _ in exits],
        "transfers": len(transfers),
        "avg": sum(dists) / len(dists) if dists else 0.0,
        "max": max(dists) if dists else 0.0,
        "n": len(dists),
    }


def validate(model_path: Path, workdir: Path, timeout: int,
             detour_mean: float, detour_max: float,
             min_reference: float = 100.0) -> tuple[list[str], dict]:
    model = PathfinderModel.from_file(model_path)
    ref = reference_distances(model)
    log = run_simulation(model_path, workdir, timeout)
    summary = parse_summary(log.read_text(encoding="utf-8", errors="replace"))
    summary["doors"] = parse_door_usage(
        workdir / f"{model_path.stem}_summary.txt"
    )

    problems: list[str] = []
    travel = summary.get("travel") or {}
    comp = summary.get("completion") or {}
    if not travel or not comp:
        problems.append("nepodarilo se vycist souhrn ze vystupu solveru")
        return problems, {"summary": summary, "reference": ref}

    if summary.get("remaining"):
        problems.append(
            f"{summary['remaining']} osob neevakuovalo do konce simulace"
        )
    if summary.get("occupants") != ref["n"]:
        problems.append(
            f"solver hlasi {summary.get('occupants')} osob, model ma {ref['n']}"
        )

    d_avg = travel["avg"] / ref["avg"] if ref["avg"] else float("inf")
    d_max = travel["max"] / ref["max"] if ref["max"] else float("inf")

    # The detour ratio is scale-dependent, and pretending otherwise produces
    # false alarms. Queueing at a door makes occupants mill about, which the
    # travel distance counts: over a 230 m walk that is a few per cent, over a
    # 40 m walk it dominates. A parametric walkway with an exit beside the
    # nose measured 1.27 while routing perfectly -- all 167 occupants used the
    # nearest exit and nobody walked the wrong way.
    #
    # So the absolute thresholds are only enforced where the walk is long
    # enough for congestion not to swamp them. Below that they are reported
    # and the real regression check is --baseline: the same consist composed
    # two ways, compared directly.
    enforce = ref["avg"] >= min_reference
    if not enforce:
        logger.info(
            "  objezd se NEVYNUCUJE: referencni draha %.1f m < %.1f m, na "
            "takove vzdalenosti do nej mluvi frontovani u dveri vic nez "
            "trasovani. Pouzij --baseline.", ref["avg"], min_reference,
        )
    elif d_avg > detour_mean:
        problems.append(
            f"prumerny objezd {d_avg:.3f} > {detour_mean:.2f} - osoby chodi "
            "delsi cestou, nez je treba (typicky spatna triangulace navmesh)"
        )
    if enforce and d_max > detour_max:
        problems.append(
            f"maximalni objezd {d_max:.3f} > {detour_max:.2f}"
        )

    exits_used = {k: v for k, v in (summary.get("doors") or {}).items()
                  if any(name in k for name in ref["exits"])}
    metrics = {
        "exits_used": exits_used,
        "RSET": comp["max"], "completion_avg": comp["avg"],
        "travel_avg": travel["avg"], "travel_max": travel["max"],
        "ref_avg": ref["avg"], "ref_max": ref["max"],
        "detour_avg": d_avg, "detour_max": d_max,
        "occupants": summary.get("occupants"),
        "exits": ref["exits"],
        "doors": summary.get("doors", {}),
    }
    return problems, metrics


def report(label: str, metrics: dict) -> None:
    logger.info("%s", label)
    logger.info("  osob                %s", metrics.get("occupants"))
    logger.info("  RSET                %.1f s", metrics["RSET"])
    logger.info("  prumerny cas        %.1f s", metrics["completion_avg"])
    logger.info("  usla draha  prum    %.1f m  (referencni %.1f m)",
                metrics["travel_avg"], metrics["ref_avg"])
    logger.info("  usla draha  max     %.1f m  (referencni %.1f m)",
                metrics["travel_max"], metrics["ref_max"])
    logger.info("  OBJEZD      prum    %.3f", metrics["detour_avg"])
    logger.info("  OBJEZD      max     %.3f", metrics["detour_max"])
    logger.info("  otevrene exity      %s", metrics["exits"])
    used = metrics.get("exits_used") or {}
    if used:
        logger.info("  pouzite exity       %s", used)
        unused = [e for e in metrics["exits"]
                  if not any(e in k and v for k, v in used.items())]
        if unused:
            logger.info("  nepouzite exity     %s (prilis daleko)", unused)
    seams = {k: v for k, v in metrics.get("doors", {}).items()
             if "PRECHOD" in k.upper()}
    if seams:
        logger.info("  prutok rozhranim    %s", seams)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True, type=Path,
                   help="Composed consist .txt to validate.")
    p.add_argument("--baseline", type=Path, default=None,
                   help="Second model to run and compare against.")
    p.add_argument("--workdir", type=Path, default=None,
                   help="Where to run; default is a temporary directory.")
    p.add_argument("--timeout", type=int, default=1800,
                   help="Solver timeout in seconds.")
    p.add_argument("--detour-mean", type=float, default=DEFAULT_DETOUR_MEAN,
                   help="Fail above this mean detour ratio.")
    p.add_argument("--detour-max", type=float, default=DEFAULT_DETOUR_MAX,
                   help="Fail above this maximum detour ratio.")
    p.add_argument("--detour-min-reference", type=float, default=100.0,
                   help="Enforce the detour thresholds only when the mean "
                        "reference distance reaches this many metres; shorter "
                        "walks are congestion-dominated, so the ratio is "
                        "reported but not enforced.")
    p.add_argument("--keep", action="store_true",
                   help="Keep the run directory even on success.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(levelname)-8s %(message)s")

    base = args.workdir or Path(tempfile.mkdtemp(prefix="validate_consist_"))
    exit_code = 0
    try:
        problems, metrics = validate(
            args.model, base / "model", args.timeout,
            args.detour_mean, args.detour_max, args.detour_min_reference,
        )
        report(f"MODEL {args.model.name}", metrics)

        if args.baseline:
            _, bm = validate(args.baseline, base / "baseline", args.timeout,
                             args.detour_mean, args.detour_max,
                             args.detour_min_reference)
            report(f"BASELINE {args.baseline.name}", bm)
            logger.info("ROZDIL model - baseline")
            for key, unit in (("RSET", "s"), ("travel_avg", "m"),
                              ("travel_max", "m"), ("detour_avg", ""),
                              ("detour_max", "")):
                logger.info("  %-14s %+.3f %s", key,
                            metrics[key] - bm[key], unit)

        if problems:
            logger.error("VALIDACE NEPROSLA:")
            for p in problems:
                logger.error("  %s", p)
            exit_code = 1
        else:
            logger.info("VALIDACE PROSLA.")
    except (ValidationError, subprocess.TimeoutExpired) as exc:
        logger.error("%s", exc)
        exit_code = 1
    finally:
        if args.workdir is None and not args.keep and exit_code == 0:
            shutil.rmtree(base, ignore_errors=True)
        else:
            logger.info("vystupy behu: %s", base)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
