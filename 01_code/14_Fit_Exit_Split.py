"""Split of the evacuees between the two exits: calibrate the nearest-exit rule.

Occupants walk to the nearer exit once they stand on the walkway, so the
share of each exit is decided by WHERE along the train they step out. The
rule therefore needs one thing the scenario inputs do not carry: the place
where the occupants of a wagon reach the walkway.

    meeting point  m = (LenTrain + DistExitBehind - DistExitAhead) / 2
                   (same walking distance to both exits; x from the nose)
    wagon          its evacuating occupants split evenly over its EFFECTIVE
                   door positions (fractions of the wagon length, per module
                   kind); a door at x < m sends its share to the front exit

The effective positions are FITTED to the simulated use of the exits
(summary.json, door_flow_rates of EXIT_AHEAD / EXIT_BEHIND, mean over the
runs). They are not the surveyed door positions: they also absorb occupants
who leave through a neighbouring wagon. Measured on v7+v8 before fitting:

    uniform along the train        MAE 18 persons   (3.6 points of share)
    whole wagon by its centre      MAE 20 persons
    wagon split by length          MAE 10 persons
    fitted effective doors         MAE  6 persons   (1.5 points of share)

The run-to-run standard deviation of the simulation itself is about 2
persons, so the rest is model error of the rule.

Fit: coordinate descent on a grid of 0.02, minimising the mean absolute
error in persons over the scenarios with both exits open. --test-campaign
keeps one campaign out of the fit and reports the error on it.

Writes 04_results/exit_split/<campaigns>_<stamp>/ : exit_split.yaml (the
positions, read by tools/export_app_bundle.py), scenarios.csv.

    python 01_code/14_Fit_Exit_Split.py --log-file 04_results/logs/12_exit_split.log
"""

from __future__ import annotations

import csv
import glob
import importlib
import json
import logging
import statistics
import sys
from datetime import datetime
from pathlib import Path

import yaml

from logging_setup import (
    CONFIG_DIR,
    base_parser,
    log_run_header,
    resolve_paths,
    setup_logging,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
export_mod = importlib.import_module("export_app_bundle")

logger = logging.getLogger(__name__)

SCRIPT = "14_Fit_Exit_Split.py"

#: Grid of the fitted door positions (fraction of the wagon length).
GRID_STEP = 0.02
#: Passes of the coordinate descent; it settles after two.
PASSES = 4


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--campaigns", default="v7,v8",
                        help="Comma-separated campaigns of build_training.yaml.")
    parser.add_argument("--test-campaign", default="v8",
                        help="Campaign left out of a control fit; empty to skip the control.")
    return parser


def _num(text) -> float:
    return float(str(text).replace(",", "."))


def exit_use(run_files: list[str]) -> tuple[float, float, float]:
    """Mean persons through the front and the rear exit, and the run-to-run sd of the front."""
    ahead, behind = [], []
    for path in run_files:
        with open(path, encoding="utf-8") as fh:
            doors = json.load(fh)["door_flow_rates"]
        use = {d["door"].split("->")[-1]: d["total_use"] for d in doors if "EXIT_" in d["door"]}
        ahead.append(use.get("EXIT_AHEAD", 0))
        behind.append(use.get("EXIT_BEHIND", 0))
    return statistics.fmean(ahead), statistics.fmean(behind), statistics.pstdev(ahead)


def load_scenarios(campaigns: list[str], modules: dict) -> list[dict]:
    build = export_mod._load_yaml(CONFIG_DIR / "build_training.yaml")
    rows = []
    manifest = export_mod.manifests(build, campaigns)
    for (campaign, scen), row in sorted(manifest.items()):
        files = sorted(glob.glob(str(row["_dir"] / scen / "runs" / "r*" / f"{scen}_r*_summary.json")))
        if not files:
            continue
        kinds = row["Consist"].split("+")
        occupancy = export_mod.realised_population(row, modules)["occupancy"]
        wagons, x = [], 0.0
        for kind, occ in zip(kinds, occupancy):
            length = modules[kind]["LenWagon"]
            wagons.append((x, x + length, occ - modules[kind]["CountWheelchair"], kind))
            x += length
        ahead, behind, sd = exit_use(files)
        rows.append({
            "Campaign": campaign, "Scenario": scen, "CountWagons": len(kinds),
            "both": float(row["ExitAheadAvailable"]) > 0 and float(row["ExitBehindAvailable"]) > 0,
            "meet": (float(row["LenTrain"]) + float(row["DistExitBehind"])
                     - float(row["DistExitAhead"])) / 2.0,
            "wagons": wagons, "actual_ahead": ahead, "actual_behind": behind, "sd_ahead": sd,
            "runs": len(files),
        })
    return rows


def predict_ahead(row: dict, positions: dict) -> float:
    total = 0.0
    for start, end, occ, kind in row["wagons"]:
        doors = positions[kind]
        total += occ * sum(1 for p in doors if start + p * (end - start) < row["meet"]) / len(doors)
    return total


def mae(rows: list[dict], positions: dict) -> float:
    return statistics.fmean(abs(predict_ahead(r, positions) - r["actual_ahead"]) for r in rows)


def fit(rows: list[dict], modules: dict) -> dict:
    positions = {k: ([0.12, 0.88] if m["CountDoorsAvail"] >= 2 else [0.5])
                 for k, m in sorted(modules.items())}
    grid = [round(i * GRID_STEP, 4) for i in range(1, int(round(1 / GRID_STEP)))]
    best = mae(rows, positions)
    for _ in range(PASSES):
        for kind in positions:
            for j in range(len(positions[kind])):
                keep = positions[kind][j]
                for value in grid:
                    positions[kind][j] = value
                    loss = mae(rows, positions)
                    if loss < best - 1e-9:
                        best, keep = loss, value
                positions[kind][j] = keep
    return positions


def metrics(rows: list[dict], positions: dict) -> dict:
    err = [predict_ahead(r, positions) - r["actual_ahead"] for r in rows]
    share = sorted(abs(100.0 * e / (r["actual_ahead"] + r["actual_behind"]))
                   for e, r in zip(err, rows))
    return {"n": len(rows), "mae_persons": statistics.fmean(abs(e) for e in err),
            "bias_persons": statistics.fmean(err), "max_persons": max(abs(e) for e in err),
            "mae_share_pp": statistics.fmean(share), "p90_share_pp": share[int(0.9 * len(share))],
            "max_share_pp": share[-1]}


def log_metrics(name: str, m: dict) -> None:
    logger.info("%-26s n=%3d  MAE %5.1f persons  bias %+5.1f  max %3.0f  |  share MAE %4.2f pp  "
                "p90 %4.1f pp  max %4.1f pp", name, m["n"], m["mae_persons"], m["bias_persons"],
                m["max_persons"], m["mae_share_pp"], m["p90_share_pp"], m["max_share_pp"])


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    campaigns = [c.strip() for c in args.campaigns.split(",") if c.strip()]
    catalogue = export_mod._load_yaml(CONFIG_DIR / "train_modules.yaml")
    profiles = export_mod._load_yaml(CONFIG_DIR / "occupant_profiles.yaml")["profiles"]
    modules = export_mod.module_table(catalogue, profiles)

    rows = load_scenarios(campaigns, modules)
    both = [r for r in rows if r["both"]]
    logger.info("Campaigns %s: %d scenarios with exit counts, %d with both exits open",
                campaigns, len(rows), len(both))
    if not both:
        logger.error("No scenario with both exits open.")
        return 1
    one = [r for r in rows if not r["both"]]
    wrong = max((min(r["actual_ahead"], r["actual_behind"]) for r in one), default=0.0)
    logger.info("One exit open: %d scenarios, most persons through the closed side %.1f",
                len(one), wrong)
    sd = sorted(r["sd_ahead"] for r in both)
    logger.info("Run-to-run sd of persons through the front exit: median %.1f, p90 %.1f",
                statistics.median(sd), sd[int(0.9 * len(sd))])

    control = None
    test = [r for r in both if r["Campaign"] == args.test_campaign]
    train = [r for r in both if r["Campaign"] != args.test_campaign]
    if args.test_campaign and test and train:
        control_pos = fit(train, modules)
        log_metrics(f"fit without {args.test_campaign}, on the rest", metrics(train, control_pos))
        control = metrics(test, control_pos)
        log_metrics(f"fit without {args.test_campaign}, on {args.test_campaign}", control)

    positions = fit(both, modules)
    final = metrics(both, positions)
    log_metrics("fit on all", final)
    for kind, doors in positions.items():
        logger.info("  %-12s effective doors at %s of the wagon length", kind,
                    ", ".join(f"{p:.2f}" for p in doors))

    if args.dry_run:
        logger.info("Dry run: nothing written.")
        return 0
    out_dir = Path(paths["results"]) / "exit_split" \
        / f"{'+'.join(campaigns)}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "exit_split.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump({
            "script": SCRIPT, "created": datetime.now().isoformat(timespec="seconds"),
            "campaigns": campaigns, "rule": "nearest exit from the effective door positions",
            "door_positions": positions, "metrics": final,
            "control": {"left_out": args.test_campaign, **control} if control else None,
            "run_sd_persons_median": statistics.median(sd),
        }, fh, sort_keys=False, allow_unicode=True)
    with (out_dir / "scenarios.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Campaign", "Scenario", "CountWagons", "both_exits", "runs",
                         "actual_ahead", "actual_behind", "pred_ahead"])
        for r in rows:
            writer.writerow([r["Campaign"], r["Scenario"], r["CountWagons"], int(r["both"]),
                             r["runs"], round(r["actual_ahead"], 2), round(r["actual_behind"], 2),
                             round(predict_ahead(r, positions), 2) if r["both"] else ""])
    logger.info("Wrote %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
