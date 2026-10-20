"""Delete the bulky viewer files of finished runs while a campaign runs.

A Pathfinder run writes ~165 MB, and ~150 MB of it is `*.snapshot` and
`*.pfd` -- files for viewing the run in Pathfinder Results. Neither
02_Dataset.py nor tools/check_campaign.py reads them, and campaign_runner.py
decides resume on the summary alone. Campaign v3 needs ~1.8 TB with them and
~250 GB without, so on a machine with ~500 GB free they have to go while the
campaign is still running. Meant to run unattended next to the runner:

    python 01_code/tools/prune_outputs.py --out-dir <campaign> --interval 30

Every --interval minutes it walks the campaign and, for each run whose
summary parses and is older than --min-age minutes (so the solver has
finished writing), classifies the run with tools/check_campaign.py:

    ok                        *.snapshot and *.pfd deleted
    stuck / max_time / ...    only *.snapshot deleted; the .pfd is KEPT,
                              because a jam is diagnosed by watching the run
                              in Pathfinder Results and that needs the .pfd
    pending / failed          nothing deleted

A run is handled once per summary: a file the solver still holds open is
retried on the next pass, and a run redrawn later (01_Simulace.py
--replace-runs) has a new summary and is handled again. The script stops by itself once no run is pending, after a final
pass, so it needs no watching. --once makes a single pass, --dry-run lists
what would be deleted. Restarting it is always safe.
"""
from __future__ import annotations

import logging
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "01_code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign_runner import discover_runs  # noqa: E402
from check_campaign import (classify_run, load_max_time,  # noqa: E402
                            load_parked_profiles, runner_status)
from logging_setup import (CONFIG_DIR, base_parser, log_run_header,  # noqa: E402
                           resolve_paths, setup_logging)

logger = logging.getLogger(__name__)

SCRIPT = "tools/prune_outputs.py"

ALWAYS = ("*.snapshot",)
VALID_ONLY = ("*.pfd",)


def _delete(run_dir: Path, patterns: tuple[str, ...], dry_run: bool
            ) -> tuple[int, int, bool]:
    """Delete matching files; return (count, bytes, all_gone)."""
    count, size, all_gone = 0, 0, True
    for pattern in patterns:
        for f in run_dir.glob(pattern):
            try:
                n = f.stat().st_size
                if not dry_run:
                    f.unlink()
                count += 1
                size += n
            except OSError as exc:
                # Typically still held open by the solver; next pass.
                logger.debug("%s nelze smazat: %s", f, exc)
                all_gone = False
    return count, size, all_gone


def prune_pass(campaign: Path, parked: set[str], max_time: float,
               handled: dict[Path, float | None], min_age: float,
               dry_run: bool) -> dict:
    """One walk over the campaign. Returns counters for the log."""
    models = discover_runs(campaign)
    runner = runner_status(campaign)
    now = time.time()
    stats = {"total": len(models), "pending": 0, "new": 0, "kept_pfd": 0,
             "files": 0, "bytes": 0}
    for model in models:
        summary = model.parent / f"{model.stem}_summary.txt"
        mtime = summary.stat().st_mtime if summary.is_file() else None
        if model in handled and handled[model] == mtime:
            continue
        if mtime is not None and now - mtime < min_age * 60:
            stats["pending"] += 1          # just written; solver may be busy
            continue
        check = classify_run(model, parked, max_time, runner)
        if check.status == "pending":
            stats["pending"] += 1
            continue
        if check.status == "failed":
            handled[model] = mtime         # keep everything for diagnosis
            continue
        patterns = ALWAYS + (VALID_ONLY if check.status == "ok" else ())
        if check.status != "ok":
            stats["kept_pfd"] += 1
            logger.warning("%s %s: %s, .pfd ponechan pro rozbor",
                           check.Scenario, check.Run, check.status)
        n, size, all_gone = _delete(model.parent, patterns, dry_run)
        stats["files"] += n
        stats["bytes"] += size
        if all_gone:
            handled[model] = mtime
            stats["new"] += 1
    return stats


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="slozka kampane (ta, kterou dostal "
                             "campaign_runner.py)")
    parser.add_argument("--interval", type=float, default=30.0,
                        help="minut mezi pruchody")
    parser.add_argument("--min-age", type=float, default=5.0,
                        help="minimalni stari summary v minutach, nez se "
                             "beh povazuje za dopsany")
    parser.add_argument("--once", action="store_true",
                        help="jen jeden pruchod a konec")
    parser.add_argument("--max-hours", type=float, default=0.0,
                        help="pojistka: skoncit po tolika hodinach "
                             "(0 = bez limitu)")
    parser.add_argument("--warn-free-gb", type=float, default=50.0,
                        help="varovat, kdyz volne misto klesne pod tuto mez")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    resolve_paths(args.config)   # fail early on a broken paths.yaml

    campaign = args.out_dir
    if not discover_runs(campaign):
        logger.error("%s neobsahuje zadne modely behu", campaign)
        return 1
    parked = load_parked_profiles(CONFIG_DIR / "occupant_profiles.yaml")
    max_time = load_max_time(CONFIG_DIR / "campaign.yaml")
    logger.info("kampan %s, pruchod kazdych %g min, summary starsi nez "
                "%g min; maze %s vzdy a %s jen u platnych behu",
                campaign, args.interval, args.min_age, ", ".join(ALWAYS),
                ", ".join(VALID_ONLY))

    handled: dict[Path, float | None] = {}
    freed_total = 0
    t0 = time.time()
    while True:
        try:
            st = prune_pass(campaign, parked, max_time, handled,
                            args.min_age, args.dry_run)
        except Exception:                            # noqa: BLE001
            # Unattended: one bad pass must not end the cleanup and let the
            # disk fill up. Log it and try again next interval.
            logger.exception("pruchod selhal; zkusim znovu za %g min",
                             args.interval)
            st = None
        if st is not None:
            freed_total += st["bytes"]
            free_gb = shutil.disk_usage(campaign).free / 1024 ** 3
            done = st["total"] - st["pending"]
            logger.info("hotovo %d/%d behu (%.1f %%), nove uklizeno %d, "
                        "smazano %d souboru %.1f GB (celkem %.1f GB), "
                        "volno %.0f GB%s",
                        done, st["total"], 100 * done / st["total"],
                        st["new"], st["files"], st["bytes"] / 1024 ** 3,
                        freed_total / 1024 ** 3, free_gb,
                        " [DRY RUN]" if args.dry_run else "")
            if free_gb < args.warn_free_gb:
                logger.warning("VOLNE MISTO %.0f GB je pod %g GB", free_gb,
                               args.warn_free_gb)
            if st["pending"] == 0:
                logger.info("zadny beh neceka, uklid konci")
                return 0
        if args.once:
            return 0
        if args.max_hours and time.time() - t0 > args.max_hours * 3600:
            logger.warning("dosazen limit %g h, uklid konci", args.max_hours)
            return 0
        time.sleep(args.interval * 60)


if __name__ == "__main__":
    raise SystemExit(main())
