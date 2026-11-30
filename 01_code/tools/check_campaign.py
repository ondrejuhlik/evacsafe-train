"""Check the runs of a simulation campaign: finished, valid, or not.

Run during a campaign to see progress and catch problems early, and after it
to decide what must be redrawn before 02_Dataset.py. Reads only what the
solver wrote; never deletes or rewrites anything.

Every run model (`*/runs/rNN/*_rNN.txt`) gets one status:

    ok          summary parses, every occupant who should evacuate did
    pending     no summary and no solver log: not run yet, or running now
    failed      no parseable summary but the solver left a log, or the
                runner recorded failed / timeout in runs.csv
    no_outputs  summary parses but occupants.csv or occupant_params.csv
                is missing -- 02_Dataset.py would skip the run
    stuck       occupants who should have evacuated did not (CountStuck > 0):
                RSET is censored, 02_Dataset.py marks RunValid = False
    max_time    the simulation ran into max_time -- a deadlock whatever the
                occupant count says
    lock        everyone evacuated, but the exits paused for at least
                --lock-gap s because the occupant at the front of the
                remaining crowd stood still (see find_lock): RSET is
                inflated by a steering artefact, not by the scenario

`stuck` is the "collision" that disqualifies a run: a jam the steering
algorithm does not resolve, so a few occupants oscillate until max_time.
It is decided exactly as 02_Dataset.py decides it, by importing its parsers:
not completed minus the deliberately parked profiles (occupant_profiles.yaml,
evacuates: false). A second definition here would drift from the dataset.

`lock` is the same kind of jam that the steering does resolve, late. On a
walkway narrower than two bodies a faster occupant draws level with a slower
one and the pair, each pinned between a wall and the other, crawls at
1-18 % of its speed for 21-42 min with free walkway ahead, while everyone
behind waits (scenarios_test_lavka_I, trajectories of 2120 r05, 2157 r01
and 2082 r05 from campaign v8). It needs no trajectories, so it also works
on pruned campaigns.

Warnings do not disqualify a run but are listed:

    parked != 2 x oospo   parked wheelchair users differ from the consist --
                          the post-campaign check in 05_docs/stav.md
    count mismatch        summary, occupants.csv and the manifest disagree
                          on how many occupants there are
    outlier               RSET far outside the other runs of its scenario
                          (robust z-score over median and MAD)
    short lock            a lock between --lock-warn-gap and --lock-gap s

A scenario where at least --scenario-threshold of the finished runs are
stuck is a property of the configuration, not of the draw: v1 (2016, 2051)
and v2 (2088) failed 30/30 and new seeds did not help. Such scenarios are
proposed for --replace-scenarios, isolated stuck runs for --replace-runs.
A `lock` run is always proposed for --replace-runs, however many runs of
its scenario lock: the scenario is valid, and replacing it would remove
exactly the narrow-walkway, long-queue configurations from the data (v8/2120
locked in 9 of 15 runs; its lock-free runs agree within 6 %).
Replacement must be generated where the campaign was generated, from the
same commit -- not on the machine that only runs the solver.

Output: a per-run table `check_runs.csv` next to the manifest and a summary
in the log. Exit code 0 when every run is finished and valid, 1 when any run
is failed or invalid, 2 when the only problem is runs still pending.
"""
from __future__ import annotations

import csv
import importlib
import logging
import math
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "01_code"))

from campaign_runner import RUNS_MANIFEST, discover_runs, parse_summary  # noqa: E402
from logging_setup import (CONFIG_DIR, base_parser, log_run_header,  # noqa: E402
                           resolve_paths, setup_logging)

# Module name starts with a digit, so it cannot be imported with a statement.
dataset = importlib.import_module("02_Dataset")

logger = logging.getLogger(__name__)

SCRIPT = "tools/check_campaign.py"
REPORT = "check_runs.csv"

#: Wheelchair places an oospo wagon carries; the expectation behind the
#: post-campaign check "NotCompleted = 2 x oospo" (05_docs/stav.md). Only
#: feeds a warning -- the disqualifying test counts parked profiles directly.
PARKED_PER_OOSPO = 2

#: Exit pause [s] from which a lock (find_lock) disqualifies the run, and
#: from which it is at least reported. Measured with share 0.8 over v7
#: (6000 runs) / v8 (3000 runs):
#:   pause >=  60 s   19 % / 22 % of runs -- ordinary jitter of the exits
#:   pause >= 120 s   2.3 % / 2.9 %, run RSET median +5.6 % / +2.9 %
#:   pause >= 200 s   0.35 % / 0.67 %, 18 / 10 scenarios
#:   pause >= 300 s   0.07 % / 0.47 %, run RSET median +26 % / +33 %
#: From 120 s the median effect on the run, +3-6 %, is about the Monte
#: Carlo spread of RSET (run CV 3-7 %); from 200 s single runs reach
#: +15-25 % (v7/2088 r01, 2247 r05, 2394 r13) and up to +117 % (v8/2120 r05).
LOCK_GAP_S = 200.0
LOCK_WARN_GAP_S = 120.0
#: Share of the pause the leader must have lost against free walking.
#: Any value in 0.6-1.0 separates the bimodal distribution the same way.
LOCK_SHARE = 0.8

INVALID = ("stuck", "max_time", "no_outputs", "lock")
TERMINAL = ("ok", "failed") + INVALID


@dataclass
class RunCheck:
    Scenario: str
    Run: str
    status: str
    RSET: float = math.nan
    CountOcc: int = -1
    NotCompleted: int = -1
    CountParked: int = -1
    CountStuck: int = -1
    LockGap: float = 0.0
    LockAt: float = math.nan
    warnings: list[str] = field(default_factory=list)


def find_lock(occ: dict, par: dict, min_gap: float,
              share: float) -> tuple[float, float]:
    """Longest exit pause caused by a stopped front, as (pause s, start s).

    A pause is the time between two consecutive exits, longer than min_gap.
    Its leader is the first occupant out after it: nobody of those still
    inside was ahead. The pause is a lock when the leader lost at least
    `share` x the pause against walking its own route at its drawn maxVel,
    i.e. active time - distance / maxVel. An ordinary pause -- the last
    group simply still walking towards a far exit -- has a leader that
    walked freely and lost next to nothing.

    Measured on v7 (6000 runs) and v8 (3000): the loss over the pause is
    bimodal. For pauses over 200 s, 187 of 239 lie below 0.4 and 35 above
    1.0. The three locks confirmed on trajectories score 1.4, 1.8 and 2.1;
    long pauses whose leader walked freely (v7/2216 r03 and r11, 581 and
    517 s) score 0.00-0.04. The leader's longest CONTINUOUS congestion is no
    substitute: a pair that crawls in stop-go steps breaks it into short
    episodes (v8/2082 r05: 0.31 of a confirmed 905 s lock).

    Returns (0.0, nan) when there is no lock.
    """
    done = sorted((o["finish"], oid) for oid, o in occ.items()
                  if o["completed"])
    best = (0.0, math.nan)
    for (t_prev, _), (t_next, oid) in zip(done, done[1:]):
        pause = t_next - t_prev
        if pause <= min_gap or pause <= best[0]:
            continue
        speed = (par.get(oid) or {}).get("speed", math.nan)
        o = occ[oid]
        if not speed > 0 or not math.isfinite(o["dist"]):
            continue
        active = o["finish"] - o["pre"]      # parse_occupants keeps pre = finish - active
        if active - o["dist"] / speed >= share * pause:
            best = (pause, t_prev)
    return best


def load_parked_profiles(path: Path) -> set[str]:
    """Profile names that never evacuate, as 02_Dataset.py reads them."""
    with path.open(encoding="utf-8") as fh:
        return dataset.non_evacuating_names(yaml.safe_load(fh))


def load_max_time(path: Path) -> float:
    with path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    return float((cfg.get("run") or {}).get("max_time", math.inf))


def runner_status(campaign: Path) -> dict[tuple[str, str], str]:
    """Status per run from the runner's manifest, if it has written one."""
    path = campaign / RUNS_MANIFEST
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {(r["Scenario"], r["Run"]): r.get("status", "")
                for r in csv.DictReader(fh)}


def classify_run(model: Path, parked_profiles: set[str], max_time: float,
                 runner: dict[tuple[str, str], str] | None = None,
                 lock_gap: float = LOCK_GAP_S,
                 lock_warn_gap: float = LOCK_WARN_GAP_S,
                 lock_share: float = LOCK_SHARE) -> RunCheck:
    """Status of one run from the files in its directory."""
    d = model.parent
    stem = model.stem
    res = RunCheck(Scenario=d.parent.parent.name, Run=d.name, status="ok")

    summary = parse_summary(d / f"{stem}_summary.txt")
    if summary is None:
        logged = runner.get((res.Scenario, res.Run), "") if runner else ""
        if (d / f"{stem}_solver.log").is_file() or logged in ("failed",
                                                              "timeout"):
            res.status = "failed"
        else:
            res.status = "pending"
        return res

    res.RSET = summary["RSET"]
    res.NotCompleted = summary["NotCompleted"]
    occ_file = d / f"{stem}_occupants.csv"
    par_file = d / f"{stem}_occupant_params.csv"
    if not occ_file.is_file() or not par_file.is_file():
        res.status = "no_outputs"
        return res

    occ = dataset.parse_occupants(occ_file)
    par = dataset.parse_params(par_file)
    res.CountOcc = len(occ)
    counts = Counter(p["profile"] for p in par.values())
    res.CountParked = sum(n for p, n in counts.items() if p in parked_profiles)
    not_done = sum(1 for o in occ.values() if not o["completed"])
    res.CountStuck = max(0, not_done - res.CountParked)

    if not_done != res.NotCompleted:
        res.warnings.append(f"summary hlasi nedokoncenych {res.NotCompleted},"
                            f" occupants.csv {not_done}")
    if res.CountStuck > 0:
        res.status = "stuck"
    if math.isfinite(max_time) and res.RSET >= max_time - 1.0:
        res.status = "max_time"
    if res.status == "ok":
        res.LockGap, res.LockAt = find_lock(occ, par, lock_warn_gap,
                                            lock_share)
        if res.LockGap >= lock_gap:
            res.status = "lock"
        elif res.LockGap > 0:
            res.warnings.append(f"kratke zablokovani {res.LockGap:.0f} s "
                                f"od {res.LockAt:.0f} s")
    return res


def check_scenario_level(checks: list[RunCheck], manifest: dict[str, dict],
                         outlier_z: float) -> None:
    """Warnings that need the manifest or the scenario's other runs."""
    by_scen: dict[str, list[RunCheck]] = {}
    for c in checks:
        by_scen.setdefault(c.Scenario, []).append(c)

    for scen, runs in by_scen.items():
        meta = manifest.get(scen)
        if meta:
            oospo = sum(1 for kind in meta.get("Consist", "").split("+")
                        if kind.startswith("oospo"))
            occ_manifest = _int(meta.get("CountOcc"))
            for c in runs:
                expected = PARKED_PER_OOSPO * oospo
                if c.CountParked >= 0 and c.CountParked != expected:
                    c.warnings.append(f"parkovanych {c.CountParked}, "
                                      f"ocekavano {PARKED_PER_OOSPO} x "
                                      f"{oospo} oospo")
                if c.CountOcc >= 0 and occ_manifest is not None \
                        and c.CountOcc != occ_manifest:
                    c.warnings.append(f"osob {c.CountOcc}, manifest "
                                      f"{occ_manifest}")

        valid = [c for c in runs if c.status == "ok"
                 and math.isfinite(c.RSET)]
        if len(valid) < 5:
            continue
        vals = [c.RSET for c in valid]
        med = statistics.median(vals)
        mad = statistics.median(abs(v - med) for v in vals)
        if mad <= 0:
            continue
        for c in valid:
            z = 0.6745 * (c.RSET - med) / mad
            if abs(z) > outlier_z:
                c.warnings.append(f"RSET {c.RSET:.1f} s mimo rozptyl "
                                  f"scenare (median {med:.1f} s, z {z:+.1f})")


def _int(value) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def read_manifest(campaign: Path) -> dict[str, dict]:
    path = campaign / "scenarios.csv"
    if not path.is_file():
        logger.warning("chybi %s; kontroly proti manifestu vynechany", path)
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {r["Scenario"]: r for r in csv.DictReader(fh)}


def write_report(campaign: Path, checks: list[RunCheck]) -> Path:
    path = campaign / REPORT
    fields = list(asdict(checks[0]))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for c in checks:
            row = asdict(c)
            row["warnings"] = "; ".join(c.warnings)
            writer.writerow(row)
    return path


def summarize(checks: list[RunCheck], threshold: float,
              campaign: Path) -> int:
    """Log the verdict and the replacement commands; return the exit code."""
    status = Counter(c.status for c in checks)
    total = len(checks)
    done = sum(status[s] for s in TERMINAL)
    logger.info("")
    logger.info("BEHY: %d celkem, %d dokoncenych (%.1f %%), %d ceka",
                total, done, 100 * done / total if total else 0,
                status["pending"])
    for s in ("ok", "lock", "stuck", "max_time", "no_outputs", "failed",
              "pending"):
        if status[s]:
            logger.info("  %-11s %6d", s, status[s])

    warned = [c for c in checks if c.warnings]
    if warned:
        logger.warning("VAROVANI u %d behu (nediskvalifikuji, viz %s):",
                       len(warned), REPORT)
        for c in warned[:20]:
            logger.warning("  %s %s  %s", c.Scenario, c.Run,
                           "; ".join(c.warnings))
        if len(warned) > 20:
            logger.warning("  ... a dalsich %d", len(warned) - 20)

    bad = [c for c in checks if c.status in INVALID or c.status == "failed"]
    if bad:
        logger.error("DISKVALIFIKOVANE A SELHANE BEHY: %d", len(bad))
        for c in bad[:30]:
            extra = (f"zaseklych {c.CountStuck}, RSET {c.RSET:.1f} s"
                     if c.status in ("stuck", "max_time") else
                     f"odchody stoji {c.LockGap:.0f} s od {c.LockAt:.0f} s, "
                     f"RSET {c.RSET:.1f} s" if c.status == "lock" else "")
            logger.error("  %s %s  %-10s %s", c.Scenario, c.Run, c.status,
                         extra)
        if len(bad) > 30:
            logger.error("  ... a dalsich %d", len(bad) - 30)

    # Replacement proposal. A scenario where most finished runs jam is a
    # configuration fault; isolated jams are the draw. Locked runs are
    # always replaced run by run (module docstring), so they neither count
    # towards nor get swept into a scenario replacement.
    by_scen: dict[str, list[RunCheck]] = {}
    for c in checks:
        by_scen.setdefault(c.Scenario, []).append(c)
    scen_replace, run_replace = [], []
    for scen, runs in sorted(by_scen.items()):
        finished = [c for c in runs if c.status in TERMINAL]
        run_replace += [f"{c.Scenario}:{c.Run}" for c in finished
                        if c.status == "lock"]
        broken = [c for c in finished if c.status not in ("ok", "lock")]
        if not broken:
            continue
        if len(broken) >= threshold * len(finished) and len(finished) >= 5:
            scen_replace.append(f"{scen} ({len(broken)}/{len(finished)})")
        else:
            run_replace += [f"{c.Scenario}:{c.Run}" for c in broken]

    if scen_replace or run_replace:
        logger.info("")
        logger.info("NAVRH NAHRAD - generovat LOKALNE z repozitare, ze ktereho "
                    "kampan vznikla, ne na stroji se solverem:")
        if scen_replace:
            logger.info("  scenare (selhava vetsina behu): %s",
                        ", ".join(scen_replace))
            ids = ",".join(s.split()[0] for s in scen_replace)
            logger.info("    python 01_code/01_Simulace.py --out-dir %s "
                        "--replace-scenarios %s", campaign, ids)
        if run_replace:
            logger.info("  jednotlive behy:")
            logger.info("    python 01_code/01_Simulace.py --out-dir %s "
                        "--replace-runs %s", campaign, ",".join(run_replace))
        if status["pending"]:
            logger.info("  (kampan jeste bezi - navrh se muze zmenit)")

    if bad:
        return 1
    if status["pending"]:
        return 2
    logger.info("VSECHNY BEHY DOKONCENE A PLATNE")
    return 0


def check_campaign(campaign: Path, config_dir: Path, outlier_z: float,
                   lock_gap: float = LOCK_GAP_S,
                   lock_warn_gap: float = LOCK_WARN_GAP_S,
                   lock_share: float = LOCK_SHARE) -> list[RunCheck]:
    models = discover_runs(campaign)
    if not models:
        raise FileNotFoundError(f"{campaign} neobsahuje zadne modely behu")
    parked = load_parked_profiles(config_dir / "occupant_profiles.yaml")
    max_time = load_max_time(config_dir / "campaign.yaml")
    runner = runner_status(campaign)
    logger.info("kampan %s: %d behu, parkovane profily %s, max_time %g s",
                campaign, len(models), sorted(parked), max_time)
    logger.info("zablokovani: vyrazuje od %g s, varuje od %g s, ztrata "
                "lidra >= %g x pauza", lock_gap, lock_warn_gap, lock_share)

    checks = []
    for i, model in enumerate(models, 1):
        checks.append(classify_run(model, parked, max_time, runner,
                                   lock_gap, lock_warn_gap, lock_share))
        if i % 2000 == 0:
            logger.info("  prochazim %d/%d", i, len(models))
    check_scenario_level(checks, read_manifest(campaign), outlier_z)
    return checks


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="slozka kampane (ta, kterou dostal "
                             "campaign_runner.py)")
    parser.add_argument("--scenario-threshold", type=float, default=0.5,
                        help="podil zaseklych behu scenare, od ktereho se "
                             "navrhuje prelosovat cely scenar")
    parser.add_argument("--outlier-z", type=float, default=5.0,
                        help="robustni z-skore RSET, nad kterym se beh "
                             "oznaci jako odlehly (jen varovani)")
    parser.add_argument("--lock-gap", type=float, default=LOCK_GAP_S,
                        help="pauza v odchodech [s], od ktere zablokovani "
                             "cela beh vyrazuje (stav lock)")
    parser.add_argument("--lock-warn-gap", type=float, default=LOCK_WARN_GAP_S,
                        help="pauza v odchodech [s], od ktere se zablokovani "
                             "aspon hlasi (jen varovani)")
    parser.add_argument("--lock-share", type=float, default=LOCK_SHARE,
                        help="podil pauzy, ktery musel prvni odchazejici "
                             "ztratit proti volne chuzi")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    resolve_paths(args.config)   # fail early on a broken paths.yaml

    try:
        checks = check_campaign(args.out_dir, CONFIG_DIR, args.outlier_z,
                                args.lock_gap, args.lock_warn_gap,
                                args.lock_share)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    if not args.dry_run:
        logger.info("tabulka behu: %s", write_report(args.out_dir, checks))
    return summarize(checks, args.scenario_threshold, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
