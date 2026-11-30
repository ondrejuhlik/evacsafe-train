"""Measure how much of the run-to-run spread the per-run model reproduces.

Step towards a Monte Carlo (uncertainty) prediction: sample the per-run
inputs (DistWSmin, PreEvacmax, ...) and push them through the per-run model.
That can only reproduce the spread of RSET between the runs of a scenario
as far as those inputs explain it. This tool measures that share on the
runs the model has not seen (CV out of fold, holdout from the final model).

Reads run_predictions.csv of one 04_Train_RSET.py result folder:

    python 01_code/tools/run_spread.py --run 04_results/train_rset/<folder>

Per scenario (Campaign, Scenario) with at least --min-runs valid runs:

    sd_actual   spread of the target over its runs, what an uncertainty
                prediction has to reproduce
    sd_pred     spread of the per-run predictions, what Monte Carlo over the
                per-run inputs alone would give if the sampler reproduced
                their distribution exactly (the real runs are such a sample)
    sd_resid    spread of the within-scenario residual
                (actual - mean actual) - (pred - mean pred), the part the
                per-run inputs do not explain
    r_within    correlation of actual and predicted runs inside the scenario

Pooled per group:

    R2_within   1 - sum(resid^2) / sum((actual - mean actual)^2), the share
                of the within-scenario variance the model explains
    cover_mc    share of actual runs inside mean(pred) +- z * sd_pred, z for
                --coverage under a normal spread: the band of Monte Carlo
                over the inputs alone, scenario mean error included
    cover_res   the same band widened by a residual term sigma_rel * mean(pred),
                sigma_rel the pooled relative residual of the CV scenarios.
                A preview of the remedy, not a validation: on CV the
                residual comes from the same scenarios it is tested on (one
                pooled number, so the leak is small); holdout is out of sample.

Writes <run>/run_spread.csv (one row per scenario and target) unless
--dry-run. Pure standard library, so it also runs where pandas is missing.
"""

from __future__ import annotations

import csv
import logging
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "01_code"))

from logging_setup import (base_parser, log_run_header,  # noqa: E402
                           resolve_paths, setup_logging)

logger = logging.getLogger(__name__)

SCRIPT = "tools/run_spread.py"

#: Train length classes for the breakdown; holdout keeps its own wagon counts.
LENGTH_CLASSES = ((1, 6, "1-6 vozu"), (7, 13, "7-13 vozu"), (14, 15, "14-15 vozu"))


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="slozka vysledku 04_Train_RSET.py; vychozi nejnovejsi "
                             "s run_predictions.csv")
    parser.add_argument("--coverage", type=float, default=0.90,
                        help="nominalni pokryti pasma (normalni rozdeleni)")
    parser.add_argument("--min-runs", type=int, default=5,
                        help="scenare s mene platnymi behy se vynechaji")
    return parser


def latest_run() -> Path | None:
    root = REPO_ROOT / "04_results" / "train_rset"
    runs = [d for d in root.glob("*") if (d / "run_predictions.csv").is_file()]
    return max(runs, key=lambda d: d.stat().st_mtime, default=None)


def load_runs(path: Path) -> dict[tuple[str, str, str], list[dict]]:
    """Runs grouped by (Target, Campaign, Scenario)."""
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row["actual"] = float(row["actual"])
            row["pred"] = float(row["pred"])
            groups[(row["Target"], row["Campaign"], row["Scenario"])].append(row)
    return groups


def scenario_spread(runs: list[dict], z: float) -> dict:
    """Within-scenario spread of actual, prediction and residual."""
    a = [r["actual"] for r in runs]
    p = [r["pred"] for r in runs]
    ma, mp = statistics.fmean(a), statistics.fmean(p)
    resid = [(x - ma) - (y - mp) for x, y in zip(a, p)]
    sd_a, sd_p = statistics.stdev(a), statistics.stdev(p)
    r = statistics.correlation(a, p) if sd_a > 0 and sd_p > 0 else math.nan
    lo, hi = mp - z * sd_p, mp + z * sd_p
    return {
        "Split": runs[0]["Split"],
        "CountWagons": int(float(runs[0]["CountWagons"])),
        "runs": len(runs),
        "mean_actual": ma,
        "mean_pred": mp,
        "sd_actual": sd_a,
        "sd_pred": sd_p,
        "sd_resid": statistics.stdev(resid),
        "r_within": r,
        "ss_actual": sum((x - ma) ** 2 for x in a),
        "ss_resid": sum(e * e for e in resid),
        "ss_resid_rel": sum((e / ma) ** 2 for e in resid),
        "covered_mc": sum(lo <= x <= hi for x in a),
        "_actual": a,
    }


def residual_sigma_rel(scen: list[dict]) -> float:
    """Pooled relative within-scenario residual, sd over (runs - 1) per scenario."""
    dof = sum(s["runs"] - 1 for s in scen)
    return math.sqrt(sum(s["ss_resid_rel"] for s in scen) / dof) if dof else math.nan


def summarize(label: str, scen: list[dict], z: float, sigma_rel: float) -> None:
    if not scen:
        return
    n_runs = sum(s["runs"] for s in scen)
    r2 = 1.0 - sum(s["ss_resid"] for s in scen) / sum(s["ss_actual"] for s in scen)
    ratio = statistics.median(s["sd_pred"] / s["sd_actual"] for s in scen if s["sd_actual"] > 0)
    sd_pct = statistics.median(100 * s["sd_actual"] / s["mean_actual"] for s in scen)
    res_pct = statistics.median(100 * s["sd_resid"] / s["mean_actual"] for s in scen)
    corr = statistics.median(s["r_within"] for s in scen if not math.isnan(s["r_within"]))
    cover_mc = sum(s["covered_mc"] for s in scen) / n_runs
    covered = 0
    for s in scen:
        half = z * math.sqrt(s["sd_pred"] ** 2 + (sigma_rel * s["mean_pred"]) ** 2)
        covered += sum(s["mean_pred"] - half <= x <= s["mean_pred"] + half for x in s["_actual"])
    logger.info("%-26s scen %3d  behu %5d | sd skut. %4.1f %% | sd pred./skut. %.2f | "
                "R2 uvnitr %5.2f | r %5.2f | rezidua %4.1f %% | pokryti MC %5.1f %%, "
                "s rezidui %5.1f %%", label, len(scen), n_runs, sd_pct, ratio, r2, corr,
                res_pct, 100 * cover_mc, 100 * covered / n_runs)


def write_table(path: Path, rows: list[tuple[tuple[str, str, str], dict]]) -> None:
    cols = ["Target", "Campaign", "Scenario", "Split", "CountWagons", "runs", "mean_actual",
            "mean_pred", "sd_actual", "sd_pred", "sd_resid", "r_within", "covered_mc"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for (target, camp, scen), s in rows:
            w.writerow([target, camp, scen] + [
                round(s[c], 4) if isinstance(s[c], float) else s[c] for c in cols[3:]])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    resolve_paths(args.config)

    run = args.run or latest_run()
    if run is None or not (Path(run) / "run_predictions.csv").is_file():
        logger.error("Chybi run_predictions.csv (%s); trenink 04_Train_RSET.py je zapisuje "
                     "od 2026-11-27, starsi slozky je nemaji.", run)
        return 1
    run = Path(run)
    z = statistics.NormalDist().inv_cdf(0.5 + args.coverage / 2)
    groups = load_runs(run / "run_predictions.csv")
    logger.info("Beh %s: %d skupin (cil x scenar), pasmo %.0f %% = prumer +- %.3f sd",
                run.name, len(groups), 100 * args.coverage, z)

    rows = []
    skipped = 0
    for key, runs in sorted(groups.items()):
        if len(runs) < args.min_runs:
            skipped += 1
            continue
        rows.append((key, scenario_spread(runs, z)))
    logger.info("Vynechano %d skupin s mene nez %d behy", skipped, args.min_runs)

    for target in sorted({k[0] for k, _ in rows}):
        scen = [s for k, s in rows if k[0] == target]
        cv = [s for s in scen if s["Split"] == "cv"]
        sigma_rel = residual_sigma_rel(cv)
        logger.info("-" * 70)
        logger.info("%s: rezidualni clen sigma_rel z CV scenaru = %.2f %%", target,
                    100 * sigma_rel)
        summarize("CV vse", cv, z, sigma_rel)
        for lo, hi, name in LENGTH_CLASSES:
            summarize(f"CV {name}", [s for s in cv if lo <= s["CountWagons"] <= hi], z,
                      sigma_rel)
        holdout = [s for s in scen if s["Split"] == "holdout"]
        summarize("holdout vse", holdout, z, sigma_rel)
        for wagons in sorted({s["CountWagons"] for s in holdout}):
            summarize(f"holdout {wagons} vozu", [s for s in holdout if s["CountWagons"] == wagons],
                      z, sigma_rel)

    if args.dry_run:
        logger.info("Dry run: nic nezapsano.")
        return 0
    out = run / "run_spread.csv"
    write_table(out, rows)
    logger.info("Zapsano %s (%d radku)", out, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
