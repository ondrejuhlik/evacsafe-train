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

`stuck` is the "collision" that disqualifies a run: a jam the steering
algorithm does not resolve, so a few occupants oscillate until max_time.
It is decided exactly as 02_Dataset.py decides it, by importing its parsers:
not completed minus the deliberately parked profiles (occupant_profiles.yaml,
evacuates: false). A second definition here would drift from the dataset.

Warnings do not disqualify a run but are listed:

    parked != 2 x oospo   parked wheelchair users differ from the consist --
                          the post-campaign check in 05_docs/stav.md
    count mismatch        summary, occupants.csv and the manifest disagree
                          on how many occupants there are
    outlier               RSET far outside the other runs of its scenario
                          (robust z-score over median and MAD)

A scenario where at least --scenario-threshold of the finished runs are
stuck is a property of the configuration, not of the draw: v1 (2016, 2051)
and v2 (2088) failed 30/30 and new seeds did not help. Such scenarios are
proposed for --replace-scenarios, isolated stuck runs for --replace-runs.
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

INVALID = ("stuck", "max_time", "no_outputs")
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
    warnings: list[str] = field(default_factory=list)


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
                 runner: dict[tuple[str, str], str] | None = None) -> RunCheck:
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
    for s in ("ok", "stuck", "max_time", "no_outputs", "failed", "pending"):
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
                     if c.status in ("stuck", "max_time") else "")
            logger.error("  %s %s  %-10s %s", c.Scenario, c.Run, c.status,
                         extra)
        if len(bad) > 30:
            logger.error("  ... a dalsich %d", len(bad) - 30)

    # Replacement proposal. A scenario where most finished runs jam is a
    # configuration fault; isolated jams are the draw.
    by_scen: dict[str, list[RunCheck]] = {}
    for c in checks:
        by_scen.setdefault(c.Scenario, []).append(c)
    scen_replace, run_replace = [], []
    for scen, runs in sorted(by_scen.items()):
        finished = [c for c in runs if c.status in TERMINAL]
        broken = [c for c in finished if c.status != "ok"]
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


def check_campaign(campaign: Path, config_dir: Path,
                   outlier_z: float) -> list[RunCheck]:
    models = discover_runs(campaign)
    if not models:
        raise FileNotFoundError(f"{campaign} neobsahuje zadne modely behu")
    parked = load_parked_profiles(config_dir / "occupant_profiles.yaml")
    max_time = load_max_time(config_dir / "campaign.yaml")
    runner = runner_status(campaign)
    logger.info("kampan %s: %d behu, parkovane profily %s, max_time %g s",
                campaign, len(models), sorted(parked), max_time)

    checks = []
    for i, model in enumerate(models, 1):
        checks.append(classify_run(model, parked, max_time, runner))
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    resolve_paths(args.config)   # fail early on a broken paths.yaml

    try:
        checks = check_campaign(args.out_dir, CONFIG_DIR, args.outlier_z)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    if not args.dry_run:
        logger.info("tabulka behu: %s", write_report(args.out_dir, checks))
    return summarize(checks, args.scenario_threshold, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
