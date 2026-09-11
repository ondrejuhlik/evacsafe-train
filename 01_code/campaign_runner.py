"""Execute the Monte Carlo runs of a generated campaign.

01_Simulace.py writes the scenario models and their run variants; this
executes them and records what each run produced. Kept apart from
generation so a campaign can be resumed, re-run, or run on another machine
without regenerating anything.

Resume is the reason this writes a per-run manifest rather than trusting
the directory: a campaign of a few thousand runs will be interrupted, and
a run is skipped only when its summary exists AND parses. A half-written
summary from a killed solver would otherwise be taken for a finished run.

Parallelism defaults to half the cores. Each run already lives in its own
directory with its own output names, so they cannot collide; the limit is
memory, since every worker is a separate JVM.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

SCRIPT = "campaign_runner.py"

#: Written next to the scenario manifest; one row per Monte Carlo run.
RUNS_MANIFEST = "runs.csv"

RE_RSET = re.compile(
    r"Completion Times for All Occupants.*?Max:\s*([\d,.]+)", re.S)
RE_MEAN = re.compile(
    r"Completion Times for All Occupants.*?Average:\s*([\d,.]+)", re.S)
RE_TRAVEL = re.compile(
    r"Travel Distances for All Occupants.*?Average:\s*([\d,.]+)", re.S)
RE_INCOMPLETE = re.compile(r"Did not Complete:\s*(\d+)")
RE_OCCUPANTS = re.compile(r"Number of Occupants:\s*(\d+)")


def _num(text: str | None) -> float:
    """Pathfinder writes Czech decimal commas in the summary."""
    if not text:
        return float("nan")
    return float(text.replace(",", "."))


@dataclass
class RunResult:
    Scenario: str
    Run: str
    status: str
    RSET: float = float("nan")
    MeanTime: float = float("nan")
    TravelMean: float = float("nan")
    NotCompleted: int = -1
    WallSeconds: float = float("nan")
    model: str = ""
    note: str = ""


def parse_summary(path: Path) -> dict | None:
    """Read one run's summary, or None if it is absent or truncated.

    A truncated summary is treated as absent so an interrupted run gets
    redone rather than silently entering the dataset.
    """
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    rset = RE_RSET.search(text)
    if not rset:
        return None
    return {
        "RSET": _num(rset.group(1)),
        "MeanTime": _num(RE_MEAN.search(text).group(1))
        if RE_MEAN.search(text) else float("nan"),
        "TravelMean": _num(RE_TRAVEL.search(text).group(1))
        if RE_TRAVEL.search(text) else float("nan"),
        "NotCompleted": int(RE_INCOMPLETE.search(text).group(1))
        if RE_INCOMPLETE.search(text) else 0,
    }


def discover_runs(out_dir: Path) -> list[Path]:
    """Every run MODEL in a generated campaign, in scenario then run order.

    The run number is matched exactly, not with a wildcard: `*_r*.txt` also
    catches the solver's own outputs, `2000_r01_performance.txt` and
    `2000_r01_summary.txt`, and handing a performance report to the solver
    as an input model fails with a bare ClassLoader trace that looks
    nothing like the real cause.
    """
    return sorted(out_dir.glob("*/runs/r[0-9][0-9]/*_r[0-9][0-9].txt"))


def _execute(model: Path, exe: str, mainclass: str, timeout: int,
             heap: str | None = None) -> RunResult:
    """Run one model in its own directory. Used by the worker processes.

    No heap cap by default. PathfinderConsole sizes its own JVM from total
    RAM -- here -Xmx32316m, i.e. 32 GB per instance -- and MEASURED, five
    such runs in parallel all succeed with bit-identical results and the
    same wall time as capped ones (56 s against 55 s). -Xmx is a ceiling on
    address space, not memory the JVM commits, so N x 32 GB against 63 GB
    of RAM is not the contradiction it looks like.

    Capping is therefore opt-in through --heap, for a machine where many
    parallel JVMs really do grow into physical RAM. It is not a safe
    default: too low a cap turns a large consist that works today into an
    OutOfMemoryError. The launcher forwards -J prefixed arguments to the
    JVM, which is what makes the option possible at all.
    """
    scenario = model.parent.parent.parent.name
    run = model.parent.name
    summary = model.parent / f"{model.stem}_summary.txt"

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [exe, *([f"-J-Xmx{heap}"] if heap else []),
             f"-W-MainClass={mainclass}", model.name],
            cwd=model.parent, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return RunResult(scenario, run, "timeout",
                         WallSeconds=time.perf_counter() - t0,
                         model=str(model),
                         note=f"solver prekrocil {timeout} s")
    wall = time.perf_counter() - t0

    parsed = parse_summary(summary)
    if parsed is None:
        # The whole output goes to a file next to the model: the last stderr
        # line is a stack frame, and the line that says what went wrong is
        # near the top. Diagnosing a failed campaign from the log alone was
        # not possible without this.
        out = (proc.stdout or "") + (proc.stderr or "")
        (model.parent / f"{model.stem}_solver.log").write_text(
            out, encoding="utf-8", errors="replace")
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        first = next((ln for ln in lines
                      if "Exception" in ln or "Error" in ln
                      or "error" in ln.lower()), "")
        note = (first or (lines[-1] if lines else "bez vystupu"))[:200]
        return RunResult(scenario, run, "failed", WallSeconds=wall,
                         model=str(model), note=note)
    return RunResult(scenario, run, "ok", WallSeconds=wall,
                     model=str(model), **parsed)


def run_campaign(out_dir: Path, exe: str, mainclass: str, jobs: int,
                 timeout: int, force: bool = False,
                 heap: str | None = None) -> list[RunResult]:
    """Execute every pending run and write the run manifest.

    Already-finished runs are reported rather than skipped silently, so a
    resumed campaign says what it inherited.
    """
    models = discover_runs(out_dir)
    if not models:
        raise FileNotFoundError(
            f"{out_dir} contains no run models; generate them with "
            f"01_Simulace.py first"
        )

    # Wall time uz spocitanych behu se cte z predchoziho runs.csv. Bez
    # toho resume prepsal casy vsech behu na prazdno - po nahrade dvou
    # scenaru zustaly casy jen u 60 z 3000 behu a naklady kampane uz
    # nesly zpetne spocitat.
    prior: dict[tuple[str, str], float] = {}
    csv_path = out_dir / "runs.csv"
    if csv_path.is_file():
        try:
            with csv_path.open(encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        prior[(row["Scenario"], row["Run"])] = float(
                            row["WallSeconds"])
                    except (KeyError, TypeError, ValueError):
                        continue
        except OSError as exc:                     # noqa: BLE001
            logger.debug("predchozi runs.csv nelze precist: %s", exc)

    pending, done = [], []
    for model in models:
        summary = model.parent / f"{model.stem}_summary.txt"
        parsed = None if force else parse_summary(summary)
        if parsed is None:
            pending.append(model)
        else:
            scen = model.parent.parent.parent.name
            run = model.parent.name
            done.append(RunResult(
                scen, run, "cached", model=str(model),
                WallSeconds=prior.get((scen, run), float("nan")),
                **parsed))

    logger.info("behu celkem %d: %d ke spusteni, %d uz hotovych",
                len(models), len(pending), len(done))
    if not pending:
        logger.info("nic ke spusteni; --force by je prepocital")

    results = list(done)
    t0 = time.perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {
                pool.submit(_execute, m, exe, mainclass, timeout, heap): m
                for m in pending}
            for n, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                results.append(res)
                if res.status == "ok":
                    logger.info("[%d/%d] %s %s  RSET %.1f s  nedok %d  "
                                "%.0f s", n, len(pending), res.Scenario,
                                res.Run, res.RSET, res.NotCompleted,
                                res.WallSeconds)
                else:
                    logger.error("[%d/%d] %s %s  %s: %s", n, len(pending),
                                 res.Scenario, res.Run, res.status, res.note)
    wall = time.perf_counter() - t0

    results.sort(key=lambda r: (r.Scenario, r.Run))
    manifest = out_dir / RUNS_MANIFEST
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        for res in results:
            writer.writerow(asdict(res))

    ok = [r for r in results if r.status in ("ok", "cached")]
    bad = [r for r in results if r.status not in ("ok", "cached")]
    logger.info("hotovo za %.0f s: %d ok, %d selhalo -> %s",
                wall, len(ok), len(bad), manifest)
    if bad:
        logger.error("selhalo %d behu; prvni tri:", len(bad))
        for res in bad[:3]:
            logger.error("  %s %s  %s: %s", res.Scenario, res.Run,
                         res.status, res.note)

    _report_scenarios(ok)
    return results


def _report_scenarios(ok: list[RunResult]) -> None:
    """Per-scenario spread, which is what the 30 runs are for."""
    import statistics
    by_scenario: dict[str, list[RunResult]] = {}
    for res in ok:
        by_scenario.setdefault(res.Scenario, []).append(res)
    if not by_scenario:
        return
    logger.info("")
    logger.info("ROZPTYL PRES BEHY")
    logger.info("  %-10s%6s%10s%9s%9s%8s%8s", "scenar", "behu", "RSET stred",
                "sd", "CV", "min", "max")
    for scenario, runs in sorted(by_scenario.items()):
        vals = [r.RSET for r in runs if r.RSET == r.RSET]
        if len(vals) < 2:
            continue
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals)
        logger.info("  %-10s%6d%10.1f%9.1f%8.1f%%%8.1f%8.1f",
                    scenario, len(vals), mean, sd, 100 * sd / mean,
                    min(vals), max(vals))
        # The standard error is what decides whether the run count suffices.
        logger.info("  %-10s%6s standardni chyba prumeru %.1f s (%.1f %%)",
                    "", "", sd / len(vals) ** 0.5,
                    100 * sd / len(vals) ** 0.5 / mean)


def _log_memory(jobs: int, heap: str) -> None:
    """Report an explicit --heap against RAM, before the campaign starts.

    Only called when the user asked for a cap. jobs x heap exceeding RAM is
    not by itself a failure: -Xmx is a ceiling, and the JVM commits lazily.
    The danger of a cap runs the other way -- too low and a large consist
    dies on OutOfMemoryError where the launcher's own 32 GB ceiling copes.
    """
    m = re.fullmatch(r"(\d+)([gGmM])", heap.strip())
    if not m:
        logger.warning("halda %r neni ve tvaru 4g nebo 4096m; predavam "
                       "beze zmeny", heap)
        return
    per_gb = int(m.group(1)) / (1 if m.group(2) in "gG" else 1024)
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        total_gb = st.ullTotalPhys / 1024 ** 3
    except Exception:
        return
    want = per_gb * jobs
    logger.info("  halda omezena na %s na beh: %d x %s = %.0f GB proti "
                "%.0f GB RAM (-Xmx je strop, ne rezervace)",
                heap, jobs, heap, want, total_gb)
    if per_gb < 2:
        logger.warning(
            "halda %s na beh je nizka; velka souprava muze spadnout na "
            "OutOfMemoryError, ktery by pri vychozim strope launcheru "
            "nenastal", heap)


def campaign_jobs(default: int) -> int:
    """Default parallelism from campaign.yaml, so it is not only a flag.

    The runner otherwise has no reason to read campaign.yaml, but leaving
    the setting purely on the command line means it is forgotten between
    invocations -- and on a 3000-run campaign the difference between 5 and
    24 workers is hours.
    """
    path = Path(__file__).resolve().parent / "config" / "campaign.yaml"
    try:
        with path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        return int((cfg.get("run") or {}).get("jobs", default))
    except Exception as exc:                       # noqa: BLE001
        logger.debug("campaign.yaml nelze precist (%s); jobs %d",
                     exc, default)
        return default


def build_parser() -> argparse.ArgumentParser:
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="slozka kampane; default data.raw/scenarios")
    parser.add_argument("--jobs", type=int, default=None,
                        help="paralelnich behu; default polovina jader")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="limit na jeden beh v sekundach")
    parser.add_argument("--force", action="store_true",
                        help="prepocitat i behy, ktere uz maji vysledek")
    parser.add_argument("--heap", default=None,
                        help="nepovinny limit haldy JVM na beh (-J-Xmx, "
                             "napr. 4g). Bez nej si kazdy solver vezme "
                             "-Xmx podle celkove RAM, coz paralelnim behum "
                             "nevadi -- overeno 5 soucasne. Pouzijte jen "
                             "kdyz je stroj pod tlakem na pamet")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)

    paths = resolve_paths(args.config)
    pf = paths.get("pathfinder") or {}
    exe = pf.get("console_exe")
    mainclass = pf.get("console_mainclass", "inferno/TestSim")
    if not exe or not Path(exe).is_file():
        logger.error("headless solver nenalezen (paths.yaml "
                     "pathfinder.console_exe = %r)", exe)
        return 1

    out_dir = args.out_dir or (Path(paths["data"]["raw"]) / "scenarios")
    jobs = args.jobs or campaign_jobs(max(1, (os.cpu_count() or 2) // 2))
    logger.info("solver %s, paralelne %d behu, halda %s, limit %d s na beh",
                Path(exe).name, jobs, args.heap or "vychozi launcheru",
                args.timeout)
    if args.heap:
        _log_memory(jobs, args.heap)

    try:
        results = run_campaign(out_dir, exe, mainclass, jobs, args.timeout,
                               args.force, args.heap)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    return 1 if any(r.status not in ("ok", "cached") for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
