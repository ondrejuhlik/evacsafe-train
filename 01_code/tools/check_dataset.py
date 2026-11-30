"""Check processed campaign datasets before they are stacked for training.

Runs between 02_Dataset.py and 03_Build_Training_Data.py, on the campaigns
named in build_training.yaml:

    python 01_code/tools/check_dataset.py --campaigns v3,v4

tools/check_campaign.py looks at the solver outputs of one campaign; this
looks at what 02_Dataset.py made of them, and across campaigns. Campaigns
are loaded through 03_Build_Training_Data.load_campaign and drop_flagged,
so the checks see exactly the frame the training set is built from
(premovement_fill for v1, PreEvacMin from the variant or the manifest,
scenarios flagged by check_campaign removed; --keep-flagged checks the
whole campaign).

Errors -- the data would enter training wrong, fix before 03_Build:

    duplicate_run       one (Scenario, Run) twice in a campaign
    missing_value       NaN in a column the anchors or targets need, in a
                        valid run
    rset_below_premove  RSET < PreEvacmax: the last person left before the
                        last reaction ended, which no simulation can do
    q90_above_rset      t(90 %) > RSET
    premove_truncation  realised pre-movement outside [PreEvacMin;
                        PreEvacCap] -- the solver did not use the
                        distribution the scenario declares
    stuck_scenario      at least --scenario-threshold of the runs are
                        censored: a property of the configuration, redraw
                        the scenario (01_Simulace.py --replace-scenarios)
    duplicate_scenario  identical scenario inputs in two campaigns (seeds
                        overlap) -- the same draw would count twice

Warnings -- listed, nothing is wrong with the data as such:

    missing_runs        fewer runs than RunsWritten (02_Dataset skipped some)
    censored_runs       some runs RunValid = False; 03_Build drops them
    parked              CountParked != 2 x oospo wagons (05_docs/stav.md)
    outlier             RSET of a run far from the rest of its scenario
                        (robust z over median and MAD, as check_campaign)
    drift               a scenario-level input or RSET is distributed
                        differently in two campaigns of the same reaction
                        regime (two-sample KS) -- they were meant to be
                        draws from one generator

Also logged, per campaign: the Monte Carlo standard error of the scenario
mean RSET, the floor that model error is read against (features_train.yaml
targets.rset.mc_floor_pct).

Output: issues.csv and scenarios.csv in 04_results/check_dataset/<tag>/.
Exit code 0 when there is no error, 1 otherwise.
"""
from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "01_code"))

import data_validation as dv  # noqa: E402
from logging_setup import (CONFIG_DIR, base_parser, log_run_header,  # noqa: E402
                           resolve_paths, setup_logging)

build_mod = importlib.import_module("03_Build_Training_Data")

logger = logging.getLogger(__name__)

SCRIPT = "tools/check_dataset.py"

#: Wheelchair places of one oospo wagon, as in tools/check_campaign.py.
PARKED_PER_OOSPO = 2

#: Seconds of slack on realised pre-movement against its truncation bounds.
#: PreEvac* is finish - active minus the ramp delay (02_Dataset.py), both
#: rounded in the solver output.
PREMOVE_TOL_S = 0.5

#: Columns the anchors and targets cannot do without.
REQUIRED = ["RSET", "TimeQ90", "PreEvacmax", "PreEvacmean", "WSmin", "DistWSmin",
            "CountOcc", "CountWagons"]

#: Scenario-level columns compared between campaigns of one regime.
DRIFT_COLUMNS = ["CountWagons", "LoadFactorRealised", "CountOcc", "WidthAisle",
                 "WidthWalkway", "ExitSpacing", "CountExitsAvailable",
                 "PreEvacMu", "PreEvacSigma", "PreEvacCap", "RSET"]

#: Columns that identify a draw but are not scenario inputs.
NOT_INPUTS = {"Campaign", "Scenario", "seed", "model", "status", "note",
              "RunsWritten"}


class Issues:
    """Collects findings as rows of issues.csv."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, severity: str, check: str, campaign: str, detail: str,
            scenario: str = "", run: str = "") -> None:
        self.rows.append({"severity": severity, "check": check,
                          "Campaign": campaign, "Scenario": scenario,
                          "Run": run, "detail": detail})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["severity", "check", "Campaign",
                                                "Scenario", "Run", "detail"])


def _per_row(issues: Issues, severity: str, check: str, rows: pd.DataFrame,
             detail) -> None:
    for _, r in rows.iterrows():
        issues.add(severity, check, r["Campaign"], detail(r), str(r["Scenario"]),
                   str(r["Run"]))


def check_runs(df: pd.DataFrame, issues: Issues, outlier_z: float) -> None:
    """Run-level consistency inside one campaign."""
    name = df["Campaign"].iloc[0]

    dup = df[df.duplicated(["Scenario", "Run"], keep=False)]
    _per_row(issues, "error", "duplicate_run", dup, lambda r: "radek dvakrat")

    valid = df[df["RunValid"]]
    present = [c for c in REQUIRED if c in valid.columns]
    for col in sorted(set(REQUIRED) - set(present)):
        issues.add("error", "missing_value", name, f"sloupec {col} v datasetu chybi")
    nan = valid[valid[present].isna().any(axis=1)]
    _per_row(issues, "error", "missing_value", nan,
             lambda r: "NaN v " + ", ".join(c for c in present if pd.isna(r[c])))

    low = valid[valid["RSET"] < valid["PreEvacmax"] - PREMOVE_TOL_S]
    _per_row(issues, "error", "rset_below_premove", low,
             lambda r: f"RSET {r['RSET']:.1f} s < PreEvacmax {r['PreEvacmax']:.1f} s")

    q90 = valid[valid["TimeQ90"] > valid["RSET"] + PREMOVE_TOL_S]
    _per_row(issues, "error", "q90_above_rset", q90,
             lambda r: f"TimeQ90 {r['TimeQ90']:.1f} s > RSET {r['RSET']:.1f} s")

    # Realised pre-movement must sit inside the declared truncation; in a
    # campaign without a cap column (none so far) the check is skipped.
    if {"PreEvacMin", "PreEvacCap"} <= set(df.columns):
        out = df[(df["PreEvacmin"] < df["PreEvacMin"] - PREMOVE_TOL_S)
                 | (df["PreEvacmax"] > df["PreEvacCap"] + PREMOVE_TOL_S)]
        _per_row(issues, "error", "premove_truncation", out,
                 lambda r: f"realizovano [{r['PreEvacmin']:.1f}; {r['PreEvacmax']:.1f}] s, "
                           f"deklarovano [{r['PreEvacMin']:.1f}; {r['PreEvacCap']:.1f}] s")
        logger.info("  %s: realizovana reakce v mezich truncace u %d z %d behu",
                    name, len(df) - len(out), len(df))

    # Parked occupants against the consist.
    oospo = df["Consist"].str.split("+").map(
        lambda kinds: sum(k.startswith("oospo") for k in kinds))
    bad = df[df["CountParked"] != PARKED_PER_OOSPO * oospo]
    _per_row(issues, "warning", "parked", bad,
             lambda r: f"CountParked {int(r['CountParked'])}, ocekavano "
                       f"{PARKED_PER_OOSPO} x oospo")

    # Robust outliers within a scenario, valid runs only.
    def robust_z(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median()
        return 0.6745 * (s - med) / mad if mad > 0 else s * 0.0

    z = valid.groupby("Scenario")["RSET"].transform(robust_z)
    out = valid[z.abs() > outlier_z]
    _per_row(issues, "warning", "outlier", out.assign(z=z[out.index]),
             lambda r: f"RSET {r['RSET']:.1f} s, robust z {r['z']:+.1f}")


def check_scenarios(df: pd.DataFrame, issues: Issues, threshold: float) -> pd.DataFrame:
    """Scenario-level table: runs, censoring, Monte Carlo error of the mean."""
    name = df["Campaign"].iloc[0]
    agg = df.groupby("Scenario").agg(
        Consist=("Consist", "first"),
        CountWagons=("CountWagons", "first"),
        PreEvacVariant=("PreEvacVariant", "first"),
        runs=("Run", "size"),
        runs_written=("RunsWritten", "first"),
        censored=("RunValid", lambda s: int((~s).sum())),
    )
    valid = df[df["RunValid"]].groupby("Scenario")["RSET"]
    agg["rset_mean"] = valid.mean()
    agg["rset_sd"] = valid.std()
    agg["mc_se_pct"] = 100.0 * agg["rset_sd"] / np.sqrt(valid.size()) / agg["rset_mean"]
    agg.insert(0, "Campaign", name)

    for scen, r in agg.iterrows():
        if r["runs"] < r["runs_written"]:
            issues.add("warning", "missing_runs", name,
                       f"{int(r['runs'])} z {int(r['runs_written'])} behu", str(scen))
        if r["censored"] and r["censored"] >= threshold * r["runs"]:
            issues.add("error", "stuck_scenario", name,
                       f"{int(r['censored'])}/{int(r['runs'])} behu zaseknuto; "
                       f"--replace-scenarios {scen}", str(scen))
        elif r["censored"]:
            issues.add("warning", "censored_runs", name,
                       f"{int(r['censored'])}/{int(r['runs'])} behu zaseknuto", str(scen))

    se = agg["mc_se_pct"].dropna()
    floor = float(dv.FEATURE_SPEC["targets"]["rset"]["mc_floor_pct"])
    logger.info("  %s: %d scenaru, %d behu, %d cenzorovanych; MC chyba prumeru RSET "
                "median %.2f %%, p90 %.2f %%, max %.2f %% (mc_floor_pct %.1f %%)",
                name, len(agg), len(df), int(agg["censored"].sum()),
                se.median(), se.quantile(0.9), se.max(), floor)
    return agg.reset_index()


def scenario_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """One row of manifest inputs per scenario (constant over its runs)."""
    first = df.groupby("Scenario").first()
    const = [c for c in df.columns
             if c not in NOT_INPUTS and c in first.columns
             and df.groupby("Scenario")[c].nunique(dropna=False).max() <= 1]
    return first[const]


def check_across(frames: dict[str, pd.DataFrame], issues: Issues,
                 drift_p: float) -> None:
    """Duplicate draws and distribution drift between campaigns."""
    names = list(frames)
    inputs = {n: scenario_inputs(frames[n]) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cols = sorted(set(inputs[a].columns) & set(inputs[b].columns))
            key_a = inputs[a][cols].round(4).astype(str).agg("|".join, axis=1)
            key_b = inputs[b][cols].round(4).astype(str).agg("|".join, axis=1)
            same = set(key_a) & set(key_b)
            for scen in key_a[key_a.isin(same)].index:
                issues.add("error", "duplicate_scenario", a,
                           f"vstupy shodne se scenarem kampane {b}", str(scen))
            shared = len(set(inputs[a]["Consist"]) & set(inputs[b]["Consist"]))
            logger.info("  %s x %s: %d shodnych scenaru, %d spolecnych skladeb soupravy "
                        "(split je podle skladby, takze to neni leakage)",
                        a, b, len(same), shared)

            regime_a = set(frames[a]["PreEvacVariant"].unique())
            regime_b = set(frames[b]["PreEvacVariant"].unique())
            if regime_a != regime_b:
                logger.info("  %s x %s: jiny rezim reakce, drift se neporovnava", a, b)
                continue
            rset = {n: frames[n][frames[n]["RunValid"]].groupby("Scenario")["RSET"].mean()
                    for n in (a, b)}
            for col in DRIFT_COLUMNS:
                xa = rset[a] if col == "RSET" else inputs[a].get(col)
                xb = rset[b] if col == "RSET" else inputs[b].get(col)
                if xa is None or xb is None:
                    continue
                res = ks_2samp(xa.dropna(), xb.dropna())
                level = "warning" if res.pvalue < drift_p else "info"
                logger.log(logging.WARNING if level == "warning" else logging.DEBUG,
                           "  %s x %s %-20s KS D %.3f, p %.4f", a, b, col,
                           res.statistic, res.pvalue)
                if level == "warning":
                    issues.add("warning", "drift", f"{a}x{b}",
                               f"{col}: KS D {res.statistic:.3f}, p {res.pvalue:.4f}")


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--campaigns", default=None,
                        help="kampane z build_training.yaml oddelene carkou "
                             "(napr. 'v3,v4'); vychozi default_campaigns")
    parser.add_argument("--keep-flagged", action="store_true",
                        help="nevyrazovat scenare oznacene check_campaign "
                             "(jinak se kontroluje presne to, co pujde do 03_Build)")
    parser.add_argument("--scenario-threshold", type=float, default=0.5,
                        help="podil zaseknutych behu, od ktereho je to chyba scenare")
    parser.add_argument("--outlier-z", type=float, default=5.0,
                        help="robust z, nad kterym se RSET behu hlasi jako odlehly")
    parser.add_argument("--drift-p", type=float, default=0.01,
                        help="p-hodnota KS testu, pod kterou se hlasi drift")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    build = yaml.safe_load(build_mod.BUILD_YAML.read_text(encoding="utf-8"))
    campaign_cfg = yaml.safe_load((CONFIG_DIR / "campaign.yaml").read_text(encoding="utf-8"))
    names = args.campaigns.split(",") if args.campaigns else build["default_campaigns"]
    variant_bounds = build_mod.variant_bounds_from(campaign_cfg)

    filter_on = build["scenario_filter"]["drop_flagged"] and not args.keep_flagged
    frames = {}
    for n in names:
        spec = build["campaigns"][n]
        frames[n], _ = build_mod.drop_flagged(
            build_mod.load_campaign(n, spec, variant_bounds), n, spec, filter_on)
    issues = Issues()
    tables = []
    for name, df in frames.items():
        check_runs(df, issues, args.outlier_z)
        tables.append(check_scenarios(df, issues, args.scenario_threshold))
    if len(frames) > 1:
        check_across(frames, issues, args.drift_p)

    report = issues.frame()
    counts = report.groupby(["severity", "check"]).size()
    if counts.empty:
        logger.info("Zadne nalezy.")
    else:
        logger.info("Nalezy:\n%s", counts.to_string())
        for _, r in report[report["severity"] == "error"].head(30).iterrows():
            logger.error("%s %s %s %s: %s", r["check"], r["Campaign"], r["Scenario"],
                         r["Run"], r["detail"])

    if not args.dry_run:
        out_dir = paths["results"] / "check_dataset" / "+".join(names)
        out_dir.mkdir(parents=True, exist_ok=True)
        report.to_csv(out_dir / "issues.csv", index=False)
        pd.concat(tables, ignore_index=True).to_csv(out_dir / "scenarios.csv", index=False)
        logger.info("Zapsano %s", out_dir)

    n_err = int((report["severity"] == "error").sum())
    logger.info("Vysledek: %d chyb, %d varovani", n_err,
                int((report["severity"] == "warning").sum()))
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
