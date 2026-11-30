"""Parse Pathfinder outputs of a campaign into the unified dataset.

Reads a campaign directory written by 01_Simulace.py and executed by
campaign_runner.py -- scenarios.csv plus one output set per Monte Carlo
run -- and produces four artefacts in data.processed:

  unified_dataset.parquet   one row per RUN: scenario inputs, realized
                            population statistics, and the RSET target
  evac_curves.parquet       long form (Scenario, Run, Time, Exited);
                            the raw curve, kept for forensics
  curve_quantiles.parquet   long form (Scenario, Run, Fraction, Time): the
                            curve reduced to a fixed fraction grid
  curve_targets.parquet     the same averaged over the runs of each
                            scenario, which is what 05_Train_EvacCurve.py
                            predicts
  exit_usage.parquet        one row per (Scenario, Run, Door), the
                            row-per-exit target of 06_Train_ExitProp.py
  dataset_manifest.yaml     feature coverage against features_train.yaml,
                            observed ranges, counts, parser version

Formats, all VERIFIED against the outputs of a real run rather than
assumed:

  * summary.txt uses CZECH DECIMAL COMMAS ("439,7"). The companion CSV
    files do NOT -- they are dot-decimal ("427.525"). Both go through
    _num(), which accepts either, so a future change of locale cannot
    silently truncate values at the comma.
  * Door keys in summary.txt carry a floor prefix, "Floor 0,0 m->DoorXX".
    The prefix itself contains a decimal comma, which is why the door
    table is split on TABS and never on commas.
  * occupants.csv reports "exit time(s)" as inf for an occupant that never
    leaves. Parked wheelchair occupants are exactly that by design, so inf
    is expected data, not corruption -- but it makes every mean inf if fed
    to a plain average.
  * There is no pre-movement column. finish time - active time gives the
    total time an occupant spent NOT moving, which is pre-movement plus
    the profile's exit delay on the ramp -- MEASURED: that quantity
    reaches 123,7 s where the pre-movement distribution (`wait ... curve
    8`, logNorm 5-120 s) caps at 120,0 s, and the excess is exactly the
    3,65 s ramp delay of the Child and Senior profiles. PreEvac* is
    therefore the difference minus the profile's jump_delay_total_1000mm
    from occupant_profiles.yaml, which is pre-travel activity time in the
    sense of PD 7974-6; the undivided figure is kept as WaitTotal*.
  * The evacuation curve needs no reconstruction from per-door passages:
    doors.csv carries "Time" and "Exited (Total)" columns directly. Its
    first three lines are series names, door names and door ids; data
    starts on line 6 and has a leading empty field.

Occupants that do not complete are excluded from every statistic, and
counted in two kinds. CountParked are the deliberately non-evacuating
profiles (occupant_profiles.yaml, evacuates: false). CountStuck is the
remainder -- an occupant that should have evacuated and did not, which
censors RSET from below. Such a run gets RunValid = False; it must not be
averaged into a scenario silently, which is what a bare "did not
complete: 2" in the summary would let happen. A run that
tools/check_campaign.py marked as a walkway lock (status lock in
check_runs.csv) gets RunValid = False and RunLock = True as well: everyone
evacuated, but RSET is inflated by a steering artefact.

Status: extraction only. Derived features (kind: derived in
features_train.yaml) are computed downstream in 03_Build_Training_Data.py,
which is where the tunnel project also pruned its feature set.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "02_Dataset.py"

#: Bump whenever parsing changes in a way that alters extracted values, so
#: a dataset can be told apart from one built by an older parser.
PARSER_VERSION = 1

#: Manifest columns renamed on the way in. 01_Simulace.py wrote
#: CountOccupants while features_train.yaml calls the feature CountOcc;
#: without the alias the count of people would be dropped from the dataset
#: without any error at all. The generator now writes CountOcc, so this
#: only rescues campaigns generated before that fix.
COLUMN_ALIASES = {"CountOccupants": "CountOcc"}

#: Which occupant_profiles.yaml entries count towards which ratio feature.
#: Keys are config keys, never Pathfinder profile names -- those are read
#: from the config's pathfinder_name, so renaming a profile in the GUI
#: cannot silently empty a ratio.
#:   RatioPRM per TSI PRM (EU 1300/2014): reduced mobility, which covers
#:   the wheelchair and mobility-aid profiles but NOT an adult carrying a
#:   child, who is unencumbered in the mobility sense and is counted
#:   separately as RatioCarrying.
RATIO_GROUPS = {
    "RatioChildren": ("children",),
    "RatioElderly": ("seniors",),
    "RatioPRM": ("wheelchair", "with_disabilities"),
    "RatioCarrying": ("carrying_toddler",),
}

#: Station exits, as named in the assembled model. Everything else in the
#: door table is a wagon door, a gangway or a ramp.
STATION_EXIT_NAMES = ("EXIT_AHEAD", "EXIT_BEHIND")


#: Per-run table that tools/check_campaign.py writes into the campaign.
CHECK_RUNS = "check_runs.csv"


class DatasetError(RuntimeError):
    """Raised when a campaign cannot be turned into a dataset at all."""


#: What read_flagged drops, recorded in the manifest so a dataset extracted
#: under another rule is recognisable. "_lock_per_run": runs with status
#: lock are dropped one by one (RunValid = False), not with their scenario.
FLAG_RULE = "status_not_ok_lock_per_run"

#: check_campaign statuses that invalidate only their own run. A lock is a
#: steering artefact on the walkway that the solver resolved late
#: (tools/check_campaign.find_lock): the scenario is valid, and its
#: lock-free runs are exactly the target without the artefact. Dropping
#: such scenarios whole would remove the narrow-walkway, long-queue
#: configurations from the data (v8/2120 locked in 9 of 15 runs).
RUN_LEVEL_STATUSES = ("lock",)


def read_flagged(path: Path) -> dict[str, str]:
    """Defective scenarios in check_runs.csv, with the reason.

    The single definition of a flagged scenario, shared by this script and
    03_Build_Training_Data.py: any run with a status other than ok (stuck,
    max_time, no_outputs, failed, pending), except the statuses in
    RUN_LEVEL_STATUSES, which read_locked_runs handles run by run. The whole
    scenario is flagged -- the model learns the mean over its runs, and a
    mean over a subset is not the same target.

    Warnings (parked count, occupant count mismatch, RSET outlier) do not
    flag a scenario; check_campaign itself treats them as non-disqualifying.
    In campaigns v3/v4 every warning was an RSET outlier, i.e. one unlucky
    run of an otherwise ordinary scenario, and those scenarios do not differ
    from the rest in their inputs. Dropping them whole removed 74 of 597
    scenarios and cut into the long right tail of RSET, the cases the model
    matters most for. Warned runs therefore stay in the data.
    """
    runs = _read_csv(path)
    total = Counter(r["Scenario"] for r in runs)
    bad: dict[str, list[dict]] = {}
    for r in runs:
        if r.get("status") not in ("ok",) + RUN_LEVEL_STATUSES:
            bad.setdefault(r["Scenario"], []).append(r)
    out = {}
    for scen, rows in sorted(bad.items()):
        status = Counter(r["status"] for r in rows)
        out[scen] = "; ".join(f"{st} {n}/{total[scen]}" for st, n in status.most_common())
    return out


def read_locked_runs(path: Path) -> set[tuple[str, str]]:
    """(Scenario, Run) of the runs check_runs.csv invalidates one by one.

    Shared with 03_Build_Training_Data.py, which uses it to refuse a dataset
    extracted before these runs were marked.
    """
    return {(r["Scenario"], r["Run"]) for r in _read_csv(path)
            if r.get("status") in RUN_LEVEL_STATUSES}


# ----------------------------------------------------------------------
# scalar parsing
# ----------------------------------------------------------------------

def _num(text: str | None) -> float:
    """Parse a Pathfinder number from either decimal convention.

    summary.txt writes "439,7" and the CSV files write "427.525"; a
    parser that assumes one of them silently mangles the other. Returns
    nan for a blank, and inf for the literal the solver writes when an
    occupant never exits.
    """
    if text is None:
        return math.nan
    s = text.strip().strip('"')
    if not s:
        return math.nan
    if s.lower().lstrip("+-").startswith("inf"):
        return math.inf if not s.startswith("-") else -math.inf
    # A comma is a decimal separator here, never a thousands separator:
    # Pathfinder does not group digits.
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return math.nan


def _finite(values) -> list[float]:
    """Drop nan and inf. Non-finishers must not poison a mean."""
    return [v for v in values if math.isfinite(v)]


def _stats(values, prefix: str) -> dict[str, float]:
    """min/mean/max/std under the naming of features_train.yaml."""
    vals = _finite(values)
    if not vals:
        return {f"{prefix}{k}": math.nan
                for k in ("min", "mean", "max", "std")}
    return {
        f"{prefix}min": min(vals),
        f"{prefix}mean": statistics.fmean(vals),
        f"{prefix}max": max(vals),
        f"{prefix}std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
    }


# ----------------------------------------------------------------------
# summary.txt
# ----------------------------------------------------------------------

#: "  Max:              439,7 "ICE3neo_2trida"" -- label, value, optional
#: name of the occupant holding it.
_SUMMARY_STAT = re.compile(r"^\s*(Min|Max|Average|StdDev):\s*([-\d,.]+)")


def _summary_block(text: str, heading: str) -> dict[str, float]:
    """Read the Min/Max/Average/StdDev block that follows a heading."""
    i = text.find(heading)
    if i < 0:
        return {}
    out: dict[str, float] = {}
    for line in text[i + len(heading):].splitlines()[1:]:
        m = _SUMMARY_STAT.match(line)
        if not m:
            if out:
                break
            continue
        out[m.group(1)] = _num(m.group(2))
    return out


def parse_door_table(text: str) -> list[dict]:
    """Parse the Door Flow Rates table.

    Split on tabs only. The door key contains "Floor 0,0 m->", whose comma
    would split a comma-based parse straight through the middle of the
    door name.
    """
    i = text.find("Door Flow Rates:")
    if i < 0:
        return []
    rows: list[dict] = []
    for line in text[i:].splitlines()[1:]:
        if not line.strip():
            if rows:
                break
            continue
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) < 5:
            break
        if cells[0] in ("Door", "") or cells[1] in ("(s)", ""):
            continue  # header and unit rows
        rows.append({
            "Door": cells[0],
            "First_In": _num(cells[1]),
            "Last_Out": _num(cells[2]),
            "Total_Use": _num(cells[4]),
            "Flow_Avg": _num(cells[5]) if len(cells) > 5 else math.nan,
        })
    return rows


def parse_summary(path: Path) -> dict:
    """Extract the run-level results from summary.txt."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out: dict = {}

    times = _summary_block(text, "Completion Times for All Occupants (s):")
    dists = _summary_block(text, "Travel Distances for All Occupants (m):")
    # RSET is the last completion, which is what the paper predicts. The
    # solver already excludes non-finishers from these tables, so this is
    # the last EVACUATING occupant -- see RunValid for why that matters.
    out["RSET"] = times.get("Max", math.nan)
    out["TimeMin"] = times.get("Min", math.nan)
    out["TimeMean"] = times.get("Average", math.nan)
    out["TimeStd"] = times.get("StdDev", math.nan)
    out["TravelMin"] = dists.get("Min", math.nan)
    out["TravelMean"] = dists.get("Average", math.nan)
    out["TravelMax"] = dists.get("Max", math.nan)
    out["TravelStd"] = dists.get("StdDev", math.nan)

    # NOTE the Completed / Did not Complete lines are ABSENT when every
    # occupant finishes -- verified on a run where all 76 left: the summary
    # jumps straight from "Total Occupants: 76" to the completion times.
    # They are read here only as a cross-check; the authoritative counts
    # come from occupants.csv, which always lists every occupant.
    for label, key in (("Total Occupants:", "CountOccSim"),
                       ("Completed:", "_SummaryCompleted"),
                       ("Did not Complete:", "_SummaryNotCompleted"),
                       ("Triangles:", "CountTriangles")):
        m = re.search(rf"{re.escape(label)}\s*([\d,.]+)", text)
        out[key] = _num(m.group(1)) if m else math.nan
    m = re.search(r"CPU Time:\s*([\d,.]+)", text)
    out["CpuSeconds"] = _num(m.group(1)) if m else math.nan

    out["_doors"] = parse_door_table(text)
    if not out["_doors"]:
        logger.warning("%s: chybi tabulka Door Flow Rates", path.name)
    return out


# ----------------------------------------------------------------------
# occupant CSVs
# ----------------------------------------------------------------------

def _read_csv(path: Path) -> list[dict]:
    """Read a solver CSV. utf-8-sig: the files carry a BOM."""
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_occupants(path: Path) -> dict:
    """Per-occupant completion, pre-movement and travelled distance.

    Pre-movement is not a column; it is finish time - active time. Checked
    against the model: the minimum over a run lands inside the
    logNorm 5-120 s band the behaviours draw from.
    """
    rows = _read_csv(path)
    out = {}
    for r in rows:
        oid = r.get("id", "")
        finish = _num(r.get("finish time(s)"))
        active = _num(r.get("active time(s)"))
        exit_t = _num(r.get("exit time(s)"))
        completed = math.isfinite(exit_t)
        out[oid] = {
            "finish": finish if completed else math.nan,
            "pre": (finish - active) if completed else math.nan,
            "dist": _num(r.get("distance (m)")) if completed else math.nan,
            "congestion": _num(r.get("congestion time total(s)")),
            "completed": completed,
        }
    return out


def parse_params(path: Path) -> dict:
    """Per-occupant profile, behaviour and the speed actually drawn.

    maxVel is the realized draw from the profile's distribution, which is
    what WSmin/WSmean must describe -- the profile's nominal mean would
    describe the input, not this run.
    """
    rows = _read_csv(path)
    # The assembler switches evacuating occupants to a walkway copy of their
    # profile, named with this suffix (train_assembly.WALKWAY_PROFILE_SUFFIX).
    # The output is not known to log the start profile rather than the
    # current one, so map back to the base profile either way.
    return {r.get("id", ""): {
        "profile": (r.get("profile") or "").strip().removesuffix("_lavka"),
        "behavior": (r.get("behavior") or "").strip(),
        "speed": _num(r.get("maxVel(m/s)")),
        "room": (r.get("room") or "").strip(),
    } for r in rows}


# ----------------------------------------------------------------------
# evacuation curve
# ----------------------------------------------------------------------

def parse_evac_curve(path: Path) -> list[tuple[float, float, float]]:
    """Read (Time, Exited, Remaining) from doors.csv.

    Layout, verified on a real file: line 1 series names (triple-quoted),
    line 2 door names, line 3 door ids, line 4 quantity kinds, line 5
    units, data from line 6. Every row has a leading empty field, so
    columns are located by name in line 1 rather than by position.
    """
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        try:
            names = [c.strip().strip('"') for c in next(reader)]
        except StopIteration:
            return []
        try:
            i_t = names.index("Time")
            i_ex = names.index("Exited (Total)")
            i_rem = names.index("Remaining (Total)")
        except ValueError:
            logger.warning("%s: chybi sloupce Time / Exited (Total)",
                           path.name)
            return []
        for _ in range(4):  # door names, ids, kinds, units
            next(reader, None)
        out = []
        for row in reader:
            if len(row) <= max(i_t, i_ex, i_rem):
                continue
            t = _num(row[i_t])
            if not math.isfinite(t):
                continue
            out.append((t, _num(row[i_ex]), _num(row[i_rem])))
    return out


#: How many equally spaced fractions the curve is reduced to. 50 gives an
#: rms reconstruction error of 5,6 s against a Monte Carlo spread of
#: 31 to 61 s between runs of one scenario -- see this module's notes.
DEFAULT_CURVE_POINTS = 50


def quantile_times(curve: list[tuple[float, float, float]],
                   n_points: int = DEFAULT_CURVE_POINTS
                   ) -> list[tuple[float, float]]:
    """(fraction, time) at which each fraction of occupants has left.

    The inverse of the evacuation curve, sampled on a fixed fraction
    grid. The plateau of the curve is the denominator -- the number who
    actually left -- so the last point is the time the last of them got
    out, which is RSET.

    Returns an empty list for a curve nobody appears on.
    """
    if n_points < 1:
        raise DatasetError(f"n_points must be at least 1, got {n_points}")
    if not curve:
        return []
    times = [t for t, _, _ in curve]
    # The solver's counter can only rise; enforce it, so a hiccup in the
    # output cannot make the inverse non-monotone.
    exited, running = [], 0.0
    for _, e, _ in curve:
        running = max(running, e if math.isfinite(e) else running)
        exited.append(running)
    total = exited[-1]
    if total <= 0:
        return []

    # Trim the flat tail: once everyone is out the curve carries nothing,
    # and leaving it in would put the last quantile at the end of the
    # simulation rather than at the last exit.
    end = next(i for i, e in enumerate(exited) if e >= total)
    times, exited = times[:end + 1], exited[:end + 1]

    out = []
    for k in range(1, n_points + 1):
        target = total * k / n_points
        # Linear interpolation on the step curve; both arrays are sorted.
        t = times[-1]
        for i in range(1, len(exited)):
            if exited[i] >= target:
                lo_e, hi_e = exited[i - 1], exited[i]
                lo_t, hi_t = times[i - 1], times[i]
                t = (lo_t if hi_e == lo_e else
                     lo_t + (hi_t - lo_t) * (target - lo_e) / (hi_e - lo_e))
                break
        out.append((k / n_points, t))
    return out


def time_at_fraction(curve: list[tuple[float, float, float]],
                     fraction: float) -> float:
    """Time at which `fraction` of the occupants have left.

    Separate from quantile_times because the interpretable scalars are
    not tied to the grid: with 50 points the grid holds 0,94 and 0,96 but
    NOT 0,95, so picking a fraction off the grid returned nan for every
    row -- silently, which is the worst way for a dataset column to be
    wrong. This interpolates from the curve instead, so the scalars stay
    the same whatever --curve-points is set to.
    """
    qs = quantile_times(curve, n_points=1000)
    if not qs:
        return math.nan
    fracs = [f for f, _ in qs]
    times = [t for _, t in qs]
    if fraction <= fracs[0]:
        return times[0]
    for i in range(1, len(fracs)):
        if fracs[i] >= fraction:
            f0, f1 = fracs[i - 1], fracs[i]
            t0, t1 = times[i - 1], times[i]
            return (t0 if f1 == f0 else
                    t0 + (t1 - t0) * (fraction - f0) / (f1 - f0))
    return times[-1]


def aggregate_quantiles(rows: list[dict]) -> list[dict]:
    """Average the quantile times over the runs of each scenario.

    One run is one Monte Carlo draw, so the scenario mean is the level a
    surrogate should predict; the spread across runs is reported beside it
    rather than thrown away. Censored runs are already filtered out by the
    caller -- their curve ends early and would bias the tail low.
    """
    per: dict[tuple[str, float], list[float]] = {}
    for r in rows:
        per.setdefault((r["Scenario"], r["Fraction"]), []).append(r["Time"])
    out = []
    for (scen, frac), vals in sorted(per.items()):
        out.append({
            "Scenario": scen,
            "Fraction": frac,
            "TimeMean": statistics.fmean(vals),
            "TimeStd": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "TimeMin": min(vals),
            "TimeMax": max(vals),
            "Runs": len(vals),
        })
    return out


# ----------------------------------------------------------------------
# per-run assembly
# ----------------------------------------------------------------------

def profile_groups(profiles_cfg: dict) -> dict[str, set[str]]:
    """Map each ratio feature to the Pathfinder profile names it counts.

    Names come from the config, so a profile renamed in the GUI shows up
    as a warning here rather than as a ratio that is quietly zero.
    """
    entries = profiles_cfg.get("profiles", profiles_cfg)
    out: dict[str, set[str]] = {}
    for feature, keys in RATIO_GROUPS.items():
        names = set()
        for key in keys:
            entry = entries.get(key)
            if not isinstance(entry, dict):
                logger.warning("occupant_profiles.yaml nema zaznam %r pro "
                               "%s", key, feature)
                continue
            name = entry.get("pathfinder_name")
            if name:
                names.add(str(name).strip())
        out[feature] = names
    return out


def exit_delays(profiles_cfg: dict) -> dict[str, float]:
    """Ramp delay per Pathfinder profile name, from the profile config.

    Subtracted from (finish - active) to leave pre-movement alone. Read
    from the config rather than from the model's [distributions], because
    the delay is a property of the profile; a run whose profile is missing
    here would otherwise carry its ramp delay inside PreEvac silently.
    """
    entries = profiles_cfg.get("profiles", profiles_cfg)
    out = {}
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("pathfinder_name", "")).strip()
        delay = entry.get("jump_delay_total_1000mm")
        if name and delay is not None:
            out[name] = float(delay)
    return out


def non_evacuating_names(profiles_cfg: dict) -> set[str]:
    """Profile names deliberately parked for the whole simulation."""
    entries = profiles_cfg.get("profiles", profiles_cfg)
    return {str(v.get("pathfinder_name", "")).strip()
            for v in entries.values()
            if isinstance(v, dict) and not v.get("evacuates", True)}


def extract_run(model: Path, groups: dict[str, set[str]],
                parked_profiles: set[str],
                delays: dict[str, float] | None = None) -> dict | None:
    """Build one dataset row from one run's output files."""
    stem = model.stem
    d = model.parent
    summary = d / f"{stem}_summary.txt"
    occ_file = d / f"{stem}_occupants.csv"
    par_file = d / f"{stem}_occupant_params.csv"
    for f in (summary, occ_file, par_file):
        if not f.is_file():
            logger.warning("%s: chybi %s, beh vynechan", stem, f.name)
            return None

    row: dict = {"Scenario": model.parent.parent.parent.name,
                 "Run": model.parent.name}
    row.update({k: v for k, v in parse_summary(summary).items()
                if not k.startswith("_")})
    doors = parse_summary(summary)["_doors"]

    occ = parse_occupants(occ_file)
    par = parse_params(par_file)
    if not occ or not par:
        logger.warning("%s: prazdne occupant soubory, beh vynechan", stem)
        return None

    finished = [o for o in occ.values() if o["completed"]]
    row["CountOccParsed"] = len(occ)
    row["CountCompleted"] = len(finished)
    row["CountNotCompleted"] = len(occ) - len(finished)
    for key, mine in (("_SummaryCompleted", row["CountCompleted"]),
                      ("_SummaryNotCompleted", row["CountNotCompleted"])):
        theirs = row.pop(key, math.nan)
        if math.isfinite(theirs) and int(theirs) != mine:
            logger.warning("%s: summary hlasi %s = %d, occupants.csv %d",
                           stem, key.replace("_Summary", ""),
                           int(theirs), mine)
    if math.isfinite(row.get("CountOccSim", math.nan)) and             int(row["CountOccSim"]) != len(occ):
        logger.warning("%s: summary hlasi %d osob, occupants.csv ma %d",
                       stem, int(row["CountOccSim"]), len(occ))

    # The completion times are taken from the summary, which is the
    # published quantity. Recomputing them from occupants.csv would give a
    # second set of columns saying the same thing, so they are used as a
    # CHECK instead: a disagreement means the summary and the per-occupant
    # file describe different populations, which would make RSET and the
    # realized statistics incomparable.
    recomputed = _stats([o["finish"] for o in finished], "")
    for key, mine in (("RSET", recomputed["max"]),
                      ("TimeMean", recomputed["mean"]),
                      ("TimeMin", recomputed["min"])):
        theirs = row.get(key, math.nan)
        if math.isfinite(theirs) and math.isfinite(mine)                 and abs(theirs - mine) > 0.1:
            logger.warning("%s: %s ze summary je %.1f, z occupants.csv "
                           "%.1f", stem, key, theirs, mine)
    # (finish - active) is pre-movement PLUS the ramp delay; split them,
    # so PreEvac* means pre-travel activity time and nothing else.
    delays = delays or {}
    unknown = set()
    pre_only = []
    for oid, o in occ.items():
        if not o["completed"]:
            continue
        profile = par.get(oid, {}).get("profile", "")
        if profile not in delays:
            unknown.add(profile)
        pre_only.append(o["pre"] - delays.get(profile, 0.0))
    if unknown:
        logger.warning("%s: profily bez jump_delay_total_1000mm v configu "
                       "(%s); jejich zdrzeni na rampe zustane v PreEvac",
                       stem, ", ".join(sorted(unknown)))
    row.update(_stats([o["pre"] for o in finished], "WaitTotal"))
    row.update(_stats(pre_only, "PreEvac"))
    row.update(_stats([o["dist"] for o in finished], "Dist"))
    row.update(_stats([p["speed"] for p in par.values()], "WS"))
    row["CongestionMean"] = statistics.fmean(
        _finite([o["congestion"] for o in finished])) if finished else math.nan

    # Distance of the slowest occupant, and of the last to start moving.
    # NOTE this is the distance actually TRAVELLED, not the geometric
    # distance to the nearest usable door that features_train.yaml
    # describes. The travelled path is the better quantity for the
    # AnalyticalRSET travel term -- it is the real route rather than a
    # straight line -- but it is an output, so 03_Build_Training_Data.py
    # must decide whether the anchor may use it. Recorded under the YAML
    # name to keep one vocabulary; the deviation is stated in the manifest.
    both = [(par[i]["speed"], occ[i]) for i in occ if i in par
            and occ[i]["completed"] and math.isfinite(par[i]["speed"])]
    if both:
        row["DistWSmin"] = min(both, key=lambda kv: kv[0])[1]["dist"]
        pre_ok = [kv for kv in both if math.isfinite(kv[1]["pre"])]
        row["DistPreEvacmax"] = (max(pre_ok, key=lambda kv: kv[1]["pre"])[1]
                                 ["dist"] if pre_ok else math.nan)
    else:
        row["DistWSmin"] = row["DistPreEvacmax"] = math.nan

    # Realized population mix. These are four of the features the campaign
    # does not yet vary; parsing them now means the dataset already carries
    # them when profile mixing is switched on, instead of needing a rebuild.
    counts = Counter(p["profile"] for p in par.values())
    total = sum(counts.values()) or 1
    for feature, names in groups.items():
        row[feature] = sum(counts[n] for n in names) / total
    for name, n in sorted(counts.items()):
        row[f"CountProfile_{name}"] = n

    # Two kinds of non-completion, which the summary conflates.
    parked = sum(n for p, n in counts.items() if p in parked_profiles)
    not_done = sum(1 for o in occ.values() if not o["completed"])
    row["CountParked"] = parked
    row["CountStuck"] = max(0, not_done - parked)
    row["RunValid"] = row["CountStuck"] == 0
    if not row["RunValid"]:
        logger.warning("%s/%s: %d osob se zaseklo (mimo %d parkovanych); "
                       "RSET je cenzorovany, RunValid=False",
                       row["Scenario"], row["Run"], row["CountStuck"], parked)

    # Exit usage -> the exit-proportion target.
    completed = sum(1 for o in occ.values() if o["completed"]) or 1
    exits = [dr for dr in doors
             if any(dr["Door"].endswith(n) for n in STATION_EXIT_NAMES)]
    for dr in exits:
        tag = next(n for n in STATION_EXIT_NAMES if dr["Door"].endswith(n))
        short = "Ahead" if tag == "EXIT_AHEAD" else "Behind"
        row[f"Use{short}"] = dr["Total_Use"]
        row[f"Share{short}"] = dr["Total_Use"] / completed
        row[f"FirstIn{short}"] = dr["First_In"]
        row[f"LastOut{short}"] = dr["Last_Out"]
    if not exits:
        logger.warning("%s: v tabulce dveri nejsou stanicni vychody %s",
                       stem, STATION_EXIT_NAMES)

    row["_doors"] = doors
    row["_curve"] = parse_evac_curve(d / f"{stem}_doors.csv")
    if not row["_curve"]:
        logger.warning("%s: evakuacni krivka je prazdna", stem)
    return row


# ----------------------------------------------------------------------
# campaign level
# ----------------------------------------------------------------------

def read_scenarios(path: Path) -> dict[str, dict]:
    """Read scenarios.csv, applying the column aliases."""
    rows = _read_csv(path)
    out = {}
    for r in rows:
        rec = {COLUMN_ALIASES.get(k, k): v for k, v in r.items()}
        for k, v in list(rec.items()):
            if k in ("Scenario", "Consist", "status", "model", "note"):
                continue
            n = _num(v)
            if math.isfinite(n) or (v or "").strip() == "":
                rec[k] = n
        out[str(rec.get("Scenario", "")).strip()] = rec
    return out


def discover_runs(campaign: Path) -> list[Path]:
    """Input models of every run, excluding the solver's own outputs.

    The glob is anchored on the r NN directory and the r NN suffix; a bare
    "*_r*.txt" also matches _performance.txt and _summary.txt, which the
    campaign runner learned the hard way.
    """
    return sorted(campaign.glob("*/runs/r[0-9][0-9]/*_r[0-9][0-9].txt"))


def feature_coverage(features_cfg: dict, columns: set[str]) -> dict:
    """Which declared features the dataset actually carries."""
    sections = ("geometry_rolling_stock", "doors", "egress_target",
                "occupancy", "distances", "behavioral", "derived_physics")
    present, derived, missing = [], [], []
    for sec in sections:
        for f in features_cfg.get(sec) or []:
            if not isinstance(f, dict) or "name" not in f:
                continue
            name = f["name"]
            if name in columns:
                present.append(name)
            elif f.get("kind") == "derived":
                derived.append(name)
            else:
                missing.append(name)
    return {"present": sorted(present), "derived_downstream": sorted(derived),
            "missing": sorted(missing)}


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument("--campaign-dir", type=Path, default=None,
                        help="slozka kampane se scenarios.csv; vychozi je "
                             "data.raw/scenarios z paths.yaml")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="kam zapsat dataset; vychozi data.processed")
    parser.add_argument("--n-runs", type=int, default=None,
                        help="ocekavany pocet behu na scenar; odchylky se "
                             "hlasi, nic se nezahazuje")
    parser.add_argument("--curve-points", type=int, default=None,
                        help="na kolik pevnych podilu se redukuje "
                             "evakuacni krivka; vychozi "
                             f"{DEFAULT_CURVE_POINTS}, mereno jako "
                             "dostatecne proti Monte Carlo rozptylu")
    parser.add_argument("--keep-flagged", action="store_true",
                        help="zpracovat i scenare oznacene v check_runs.csv; "
                             "jinak se jejich behy vubec nectou")
    parser.add_argument("--jobs", type=int, default=8,
                        help="kolik behu cist soubezne; cteni je vazane na "
                             "disk, ne na CPU, proto vlakna")
    parser.add_argument("--profiles", type=Path, default=None,
                        help="occupant_profiles.yaml; urcuje, ktere profily "
                             "jsou parkovane a jak se skladaji Ratio*")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    campaign = args.campaign_dir or Path(paths["data"]["raw"]) / "scenarios"
    out_dir = args.out_dir or Path(paths["data"]["processed"])
    cfg_dir = Path(__file__).resolve().parent / "config"
    prof_path = args.profiles or cfg_dir / "occupant_profiles.yaml"
    n_points = args.curve_points or DEFAULT_CURVE_POINTS

    manifest_csv = campaign / "scenarios.csv"
    if not manifest_csv.is_file():
        raise DatasetError(f"chybi manifest kampane: {manifest_csv}")
    scenarios = read_scenarios(manifest_csv)
    profiles_cfg = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
    features_cfg = yaml.safe_load(
        (cfg_dir / "features_train.yaml").read_text(encoding="utf-8"))
    groups = profile_groups(profiles_cfg)
    parked_profiles = non_evacuating_names(profiles_cfg)
    delays = exit_delays(profiles_cfg)

    models = discover_runs(campaign)
    logger.info("kampan %s: %d scenaru v manifestu, %d behu na disku",
                campaign, len(scenarios), len(models))
    if not models:
        raise DatasetError(
            f"v {campaign} nejsou zadne behy; spustte campaign_runner.py")

    # Scenarios that tools/check_campaign.py flagged are dropped whole by
    # 03_Build anyway, so their runs are not even read -- a deadlocked run
    # that hit max_time leaves a doors.csv long enough to take minutes.
    flagged: dict[str, str] = {}
    filter_applied = False
    check_csv = campaign / CHECK_RUNS
    if args.keep_flagged:
        logger.info("--keep-flagged: zpracuji i oznacene scenare")
    elif check_csv.is_file():
        flagged = read_flagged(check_csv)
        filter_applied = True
        before = len(models)
        models = [m for m in models if m.parent.parent.parent.name not in flagged]
        logger.info("%s: %d oznacenych scenaru vynechano (%d -> %d behu); "
                    "seznam v dataset_manifest.yaml", CHECK_RUNS, len(flagged),
                    before, len(models))
    else:
        logger.warning("chybi %s - spustte tools/check_campaign.py; "
                       "zpracuji vsechny behy", check_csv)
    # Locked runs are kept in the dataset but marked invalid, whether or not
    # flagged scenarios are filtered: the lock is an artefact of the run.
    locked = read_locked_runs(check_csv) if check_csv.is_file() else set()
    if locked:
        logger.info("%s: %d zablokovanych behu ve %d scenarich dostane "
                    "RunValid=False", CHECK_RUNS, len(locked),
                    len({s for s, _ in locked}))

    def work(model: Path) -> dict | None:
        return extract_run(model, groups, parked_profiles, delays)

    rows, curves, door_rows, quantiles = [], [], [], []
    skipped = 0
    pool = ThreadPoolExecutor(max_workers=max(1, args.jobs))
    for i, (model, row) in enumerate(zip(models, pool.map(work, models)), 1):
        if i % 500 == 0 or i == len(models):
            logger.info("  zpracovano %d/%d behu", i, len(models))
        if row is None:
            skipped += 1
            continue
        scen = row["Scenario"]
        meta = scenarios.get(scen)
        if meta is None:
            logger.warning("scenar %s neni v manifestu; beh %s vynechan",
                           scen, row["Run"])
            skipped += 1
            continue
        # Before the quantiles below: they carry RunValid into the curve
        # targets, which must not average a locked run either.
        row["RunLock"] = (scen, row["Run"]) in locked
        if row["RunLock"]:
            row["RunValid"] = False
        raw = row.pop("_curve")
        for t, exited, remaining in raw:
            curves.append({"Scenario": scen, "Run": row["Run"], "Time": t,
                           "Exited": exited, "Remaining": remaining})
        qs = quantile_times(raw, n_points)
        for frac, t in qs:
            quantiles.append({"Scenario": scen, "Run": row["Run"],
                              "Fraction": frac, "Time": t,
                              "RunValid": row.get("RunValid", True)})
        # A few interpretable times ride along in the main table so they
        # need no join: half out, and the two points either side of the
        # straggler tail. Interpolated from the curve, NOT picked off the
        # quantile grid -- 0,95 is not on a 50-point grid at all.
        for frac in (0.5, 0.9, 0.95):
            row[f"TimeQ{int(frac * 100)}"] = time_at_fraction(raw, frac)
        if qs and math.isfinite(row.get("RSET", math.nan)):
            # The last quantile is by construction the last exit, so it
            # must agree with RSET; a mismatch means the curve and the
            # summary describe different populations.
            if abs(qs[-1][1] - row["RSET"]) > 2.0:
                logger.warning(
                    "%s/%s: posledni kvantil krivky %.1f s se lisi od RSET "
                    "%.1f s", scen, row["Run"], qs[-1][1], row["RSET"])
        for dr in row.pop("_doors"):
            door_rows.append({
                "Scenario": scen, "Run": row["Run"], **dr,
                "IsStationExit": any(dr["Door"].endswith(n)
                                     for n in STATION_EXIT_NAMES)})
        merged = {k: v for k, v in meta.items()
                  if k not in ("status", "model", "note")}
        merged.update(row)
        rows.append(merged)

    pool.shutdown()

    if not rows:
        raise DatasetError("zadny beh se nepodarilo zpracovat")

    per_scenario = Counter(r["Scenario"] for r in rows)
    if args.n_runs:
        for scen, n in sorted(per_scenario.items()):
            if n != args.n_runs:
                logger.warning("scenar %s ma %d behu, ocekavano %d",
                               scen, n, args.n_runs)
    invalid = [r for r in rows if not r.get("RunValid", True)]
    n_lock = sum(1 for r in rows if r.get("RunLock"))
    logger.info("zpracovano %d behu z %d scenaru (%d vynechano, %d "
                "cenzorovanych zasekem, %d zablokovanych)", len(rows),
                len(per_scenario), skipped, len(invalid) - n_lock, n_lock)
    missing = locked - {(r["Scenario"], r["Run"]) for r in rows}
    if missing:
        logger.warning("%d zablokovanych behu z %s v datasetu neni "
                       "(scenar vyrazeny nebo beh nezpracovan)", len(missing),
                       CHECK_RUNS)

    if args.dry_run:
        logger.info("dry-run: nic se nezapisuje")
        return 0

    # pandas is imported here, not at module import time: the extraction
    # above is pure stdlib and stays testable without it.
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = pd.DataFrame(rows).sort_values(["Scenario", "Run"])
    curve_df = pd.DataFrame(curves)
    doors_df = pd.DataFrame(door_rows)

    ds_path = Path(paths["data"]["unified_dataset"])
    if args.out_dir:
        ds_path = out_dir / ds_path.name
    ds.to_parquet(ds_path, index=False)
    curve_path = out_dir / "evac_curves.parquet"
    doors_path = out_dir / "exit_usage.parquet"
    quant_path = out_dir / "curve_quantiles.parquet"
    target_path = out_dir / "curve_targets.parquet"
    curve_df.to_parquet(curve_path, index=False)
    doors_df.to_parquet(doors_path, index=False)
    quant_df = pd.DataFrame(quantiles)
    quant_df.to_parquet(quant_path, index=False)
    # Only uncensored runs feed the scenario average: a stuck occupant
    # ends the curve early, which would read as a faster evacuation.
    valid = [q for q in quantiles if q.get("RunValid", True)]
    dropped = len(quantiles) - len(valid)
    if dropped:
        logger.warning("z prumeru vynechano %d kvantilovych bodu z "
                       "cenzorovanych behu", dropped)
    target_df = pd.DataFrame(aggregate_quantiles(valid))
    target_df.to_parquet(target_path, index=False)

    cov = feature_coverage(features_cfg, set(ds.columns))
    numeric = ds.select_dtypes("number")
    manifest = {
        "parser_version": PARSER_VERSION,
        "campaign_dir": str(campaign),
        "runs": int(len(ds)),
        "scenarios": int(len(per_scenario)),
        "runs_per_scenario": {k: int(v) for k, v in
                              sorted(per_scenario.items())},
        "runs_skipped": int(skipped),
        # True only when check_runs.csv was read: the dataset then carries
        # the outcome of the campaign check and 03_Build needs nothing else.
        "scenario_filter_applied": filter_applied,
        "scenario_filter_rule": FLAG_RULE,
        "scenarios_skipped_flagged": flagged,
        "runs_censored_by_stuck_occupants": int(len(invalid) - n_lock),
        "runs_invalid_walkway_lock": int(n_lock),
        "seeds": sorted({int(r["seed"]) for r in rows
                         if math.isfinite(_num(str(r.get("seed", ""))))}),
        "feature_coverage": cov,
        "deviations": {
            "PreEvac*": "(finish - active) minus the profile's ramp delay; "
                        "the undivided figure is WaitTotal*",
            "DistWSmin": "travelled distance of the slowest occupant, not "
                         "geometric distance to the nearest usable door",
            "DistPreEvacmax": "travelled distance, as above",
        },
        "observed_ranges": {
            c: [float(numeric[c].min()), float(numeric[c].max())]
            for c in numeric.columns if numeric[c].notna().any()},
        "curve_points": int(n_points),
        "targets": {"rset": "RSET",
                    "evac_curve_raw": str(curve_path.name),
                    "evac_curve_quantiles": str(quant_path.name),
                    "evac_curve_target": str(target_path.name),
                    "exit_proportion": str(doors_path.name)},
    }
    man_path = out_dir / Path(paths["data"]["dataset_manifest"]).name
    man_path.write_text(
        yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False),
        encoding="utf-8")

    logger.info("dataset:  %s  (%d radku x %d sloupcu)",
                ds_path, len(ds), len(ds.columns))
    logger.info("krivky:   %s  (%d bodu)", curve_path, len(curve_df))
    logger.info("kvantily: %s  (%d bodu, %d na beh)", quant_path,
                len(quant_df), n_points)
    logger.info("cil:      %s  (%d radku = %d scenaru x %d podilu)",
                target_path, len(target_df),
                len(target_df) // max(n_points, 1), n_points)
    logger.info("dvere:    %s  (%d radku)", doors_path, len(doors_df))
    logger.info("manifest: %s", man_path)
    logger.info("features: %d v datasetu, %d dopocita 03_Build, %d chybi",
                len(cov["present"]), len(cov["derived_downstream"]),
                len(cov["missing"]))
    if cov["missing"]:
        logger.info("  chybi: %s", ", ".join(cov["missing"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
