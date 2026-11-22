"""Sample evacuation scenarios and materialise one Pathfinder model each.

What a scenario is
------------------
A draw from the declared parameter ranges, turned into a consist .txt by
train_assembly. Every sampled variable is a feature in
config/features_train.yaml, and its range is read from there through
data_validation -- CONTEXT.md 5.2 makes that the single source of thresholds,
so this script never carries bounds of its own.

Sampled here
------------
WidthWalkway         walkway width, growing away from the train
WidthStationExit     width of each emergency exit aperture
ExitSpacing          cross-passage spacing of the tunnel (300-500 m)
TrainOffsetRatio     where the train stopped between the two of them
ExitAheadAvailable   whether the exit ahead is usable (0/1)
ExitBehindAvailable  ditto behind
CountWagons          consist length, and which wagon types make it up

Only two exits are modelled, one each way, and at most one may be shut --
both shut would trap everyone. Availability is drawn so that the
single-exit case, the expected worst case, gets a deliberate share of the
scenarios rather than turning up by accident.

DistExitAhead, DistExitBehind and DistToStation are derived, not sampled.
The first two follow from the spacing, the train length and the offset, which
is what keeps them physically consistent: two independently drawn distances
could imply a spacing no tunnel has. They go NEGATIVE when the train is
longer than the spacing, meaning the cross-passage lies alongside the train --
the normal case for a maximum-length consist.

The first two vary the pair that decides which bottleneck binds: a wide exit
on a narrow walkway is never the constraint, and vice versa. That interaction
is why they are sampled together rather than held at the module's values.

NOT sampled yet, and it matters
-------------------------------
Occupant load, door availability and the behavioural inputs (walking speeds,
pre-evacuation times) all come from the wagon modules as authored, so every
scenario currently carries the same 167 people with the same speeds. Until
those vary too, a dataset from this script spans geometry only -- it cannot
train the occupancy or behavioural response the requirement catalogue asks
for. Occupant sampling needs the modules to expose a distribution rather than
a fixed occupant list.

Provenance
----------
RNG follows CONTEXT.md 5.2: MT19937 for the parametric variates, PCG64 for
the discrete consist composition. Both seeds are derived from --seed and
written into the manifest, so any scenario can be regenerated exactly.
"""

from __future__ import annotations

import csv
import logging
import math
import re
import shutil
import statistics
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from module_geometry import consist_geometry, measure_catalogue
from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging
from train_assembly import (
    AssemblyError,
    WalkwayParams,
    allocate_occupancy,
    assemble,
    integrity_check,
    module_capacity,
    write_run_variants,
)

logger = logging.getLogger(__name__)


DEFAULT_CAMPAIGN_YAML = (Path(__file__).resolve().parent / "config"
                         / "campaign.yaml")


def compact_consist(consist: "list[str] | str") -> str:
    """celo+standard+standard+... -> celo+2x standard+..., so the plan table
    stays readable at 16 wagons."""
    parts = consist.split("+") if isinstance(consist, str) else list(consist)
    out = []
    for kind in parts:
        if out and out[-1][0] == kind:
            out[-1][1] += 1
        else:
            out.append([kind, 1])
    return "+".join(k if n == 1 else f"{n}x{k}" for k, n in out)


#: Columns of the per-scenario plan, in the order they are printed.
PLAN_COLUMNS = [
    ("Scenario", "{:>8}", "scenar"),
    ("CountWagons", "{:>4}", "voz"),
    ("ConsistShort", "{:<30}", "skladba"),
    ("LoadFactor", "{:>6.3f}", "LF"),
    ("CountOcc", "{:>6}", "osob"),
    ("CountOccPerWagonMax", "{:>5}", "max/v"),
    ("CountOccPerWagonStd", "{:>6.1f}", "std/v"),
    ("WidthWalkway", "{:>6.2f}", "lavka"),
    ("WidthStationExit", "{:>6.2f}", "exit"),
    ("ExitSpacing", "{:>7.1f}", "rozest"),
    ("TrainOffsetRatio", "{:>6.3f}", "poloha"),
    ("ExitAheadAvailable", "{:>4.0f}", "vpred"),
    ("ExitBehindAvailable", "{:>4.0f}", "vzad"),
]


def print_plan(rows: list[dict]) -> None:
    """The parameter table, and what the draws actually came out as."""
    header = " ".join(
        lbl.rjust(len(fmt.format(0 if ":" in fmt and "s" not in fmt else "")))
        if False else lbl
        for _, fmt, lbl in PLAN_COLUMNS)
    logger.info("")
    logger.info("PLAN KAMPANE - co se meni scenar od scenare")
    widths = []
    for key, fmt, lbl in PLAN_COLUMNS:
        try:
            sample = fmt.format(0 if "f" in fmt or "d" in fmt else "")
        except (ValueError, TypeError):
            sample = fmt.format("")
        widths.append(max(len(sample), len(lbl)))
    logger.info("  " + " ".join(lbl.rjust(w)
                                for (_, _, lbl), w in zip(PLAN_COLUMNS,
                                                          widths)))
    for r in rows:
        r = {**r, "ConsistShort": compact_consist(r.get("Consist", ""))}
        cells = []
        for (key, fmt, _), w in zip(PLAN_COLUMNS, widths):
            v = r.get(key, "")
            try:
                cells.append(fmt.format(v).rjust(w))
            except (ValueError, TypeError):
                cells.append(str(v).rjust(w))
        logger.info("  " + " ".join(cells))

    ok = [r for r in rows if r.get("LoadFactor") is not None]
    if not ok:
        return
    lf = sorted(float(r["LoadFactor"]) for r in ok)
    n = len(lf)
    logger.info("")
    logger.info("REALIZOVANE ROZDELENI (%d scenaru)", n)
    logger.info("  LoadFactor   min %.3f  median %.3f  max %.3f",
                lf[0], lf[n // 2], lf[-1])
    logger.info("               nad 0,8 %.0f %%   nad 0,9 %.0f %%   "
                "pod 0,6 %.0f %%",
                100 * sum(x > 0.8 for x in lf) / n,
                100 * sum(x > 0.9 for x in lf) / n,
                100 * sum(x < 0.6 for x in lf) / n)
    wag = [int(r["CountWagons"]) for r in ok if r.get("CountWagons")]
    if wag:
        logger.info("  vagonu       min %d  median %d  max %d",
                    min(wag), sorted(wag)[len(wag) // 2], max(wag))
    occ = [int(r["CountOcc"]) for r in ok
           if r.get("CountOcc") not in (None, "")]
    if occ:
        logger.info("  osob         min %d  median %d  max %d  celkem %d",
                    min(occ), sorted(occ)[len(occ) // 2], max(occ), sum(occ))
    blocked = sum(1 for r in ok
                  if r.get("ExitAheadAvailable") == 0.0
                  or r.get("ExitBehindAvailable") == 0.0)
    logger.info("  zablokovany exit v %d z %d scenaru (%.0f %%)",
                blocked, n, 100 * blocked / n)


#: Retired outputs of replaced scenarios and runs go here. Outside the
#: `*/runs/rNN/*_rNN.txt` glob of campaign_runner and 02_Dataset, so a
#: retired run is neither executed again nor read into the dataset, but
#: its summary, s_doors and stuck report stay for the record.
REPLACED_DIR = "_replaced"

#: One row per replaced scenario or run, appended, never rewritten.
REPLACEMENTS_CSV = "replacements.csv"


def retire_outputs(path: Path, out_dir: Path, tag: str) -> Path | None:
    """Move an old scenario or run directory under `_replaced/`.

    The runner treats any run whose summary exists and parses as finished,
    so leaving the old outputs in place would make it inherit the results
    of a geometry that no longer exists. Moving instead of deleting keeps
    the deadlocked runs as forensic material.
    """
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = out_dir / REPLACED_DIR / f"{tag}_{stamp}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest))
    logger.info("stare vystupy %s odlozeny do %s", path.name, dest)
    return dest


def record_replacements(out_dir: Path, rows: list[dict]) -> None:
    """Append what was replaced, with what seed, and where the old went."""
    if not rows:
        return
    path = out_dir / REPLACEMENTS_CSV
    fields = ["When", "Scenario", "Run", "Kind", "Seed", "Offset", "RetiredTo"]
    new_file = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    logger.info("zaznam nahrad: %s (+%d)", path, len(rows))


def parse_run_spec(spec: str) -> list[tuple[int, int]]:
    """'2013:r19,2036:r27' -> [(2013, 19), (2036, 27)]."""
    out = []
    for item in spec.replace(" ", "").split(","):
        if not item:
            continue
        scen, _, run = item.partition(":")
        if not run:
            raise ValueError(f"run spec {item!r} must look like 2013:r19")
        out.append((int(scen), int(run.lstrip("rR"))))
    return out


def replace_runs(out_dir: Path, specs: list[tuple[int, int]], camp: dict,
                 offset: int) -> int:
    """Redraw the per-occupant seeds of single runs, in place.

    For a run that deadlocked while its 29 siblings did not, the fault is
    the draw, not the configuration, so the scenario model stays and only
    the run variant is rewritten from a shifted seed. The run keeps its
    number so the campaign stays at runs_per_scenario per scenario.
    """
    n_runs = camp["runs_per_scenario"]
    records, failures = [], 0
    for scenario, run in specs:
        i = scenario - 2000
        model = out_dir / f"{scenario}" / f"{scenario}.txt"
        if not model.is_file():
            logger.error("scenar %d: model %s neexistuje", scenario, model)
            failures += 1
            continue
        # Seed of the original variants is camp seed + i; shifted by a
        # separate stride so it cannot collide with a replaced SCENARIO
        # (seed + offset) nor with a neighbouring scenario (seed + i + 1).
        seed = camp["seed"] + i + 1000 * offset
        retired = retire_outputs(model.parent / "runs" / f"r{run:02d}",
                                 out_dir, f"{scenario}_r{run:02d}")
        try:
            written = write_run_variants(model, n_runs, seed, runs=[run])
        except AssemblyError as exc:
            logger.error("scenar %d beh r%02d: %s", scenario, run, exc)
            failures += 1
            continue
        logger.warning("scenar %d beh r%02d prelosovan se seedem %d -> %s",
                       scenario, run, seed, written[0])
        records.append({
            "When": datetime.now().isoformat(timespec="seconds"),
            "Scenario": scenario, "Run": f"r{run:02d}", "Kind": "run",
            "Seed": seed, "Offset": offset,
            "RetiredTo": str(retired) if retired else "",
        })
    record_replacements(out_dir, records)
    return failures


def load_campaign(path: Path) -> dict:
    """Campaign-wide knobs. Feature ranges stay in features_train.yaml.

    Kept apart on purpose: a range belongs next to its normative citation,
    while these govern the campaign as a whole and a reader should be able
    to see them without opening Python.
    """
    with path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    run = cfg.get("run") or {}
    occ = cfg.get("occupancy") or {}
    exits = cfg.get("exits") or {}
    return {
        "n_scenarios": int(run.get("n_scenarios", 10)),
        "seed": int(run.get("seed", 42)),
        "min_wagons": int(run.get("min_wagons", 3)),
        "max_wagons": int(run.get("max_wagons", 16)),
        "max_time": float(run.get("max_time", 10000.0)),
        "runs_per_scenario": int(run.get("runs_per_scenario", 30)),
        "p_one_blocked": float(exits.get("p_one_blocked", 0.3)),
        "occ_min_factor": float(occ.get("min_factor", 0.2)),
        "occ_dispersion": float(occ.get("dispersion", 60.0)),
        # Skladba soupravy. Prazdny slovnik = vychozi hodnoty
        # sample_consist, tedy jedna jidelni a jedna oospo na jednotku.
        "composition": cfg.get("composition") or {},
        # Skladba populace. Prazdny slovnik = zadne michani, tedy
        # skladba, kterou nesou moduly.
        "population": cfg.get("population") or {},
        # Doba pred pohybem. Prazdny slovnik = zadna variace, tedy
        # rozdeleni, ktere nesou moduly.
        "premovement": cfg.get("premovement") or {},
        # Zamereni kampane na podoblast. Prazdny slovnik = cely prostor.
        "focus": cfg.get("focus") or {},
    }


def sample_population_mix(rng: np.random.Generator, population: dict,
                          weights: dict | None = None) -> tuple[str, dict | None]:
    """Draw one named mix and jitter it around its preset.

    The name is drawn uniformly over the mixes, so every corner of the
    design gets the same number of scenarios. The shares are then drawn
    from a Dirichlet centred on the preset, which keeps the mean where the
    config put it and gives continuous coverage between the corners
    instead of five discrete points -- with a categorical mix alone, a
    ratio feature would take five values and its effect could not be
    estimated as a continuous response.

    A preset of None means "leave the composition the modules carry",
    which is the reference case and is returned as (name, None).
    """
    mixes = (population or {}).get("mixes") or {}
    if not mixes:
        return "as_exported", None
    names = sorted(mixes)
    if weights:
        # Focused campaign: some corners drawn more often. Without weights
        # the original uniform draw stays, so older campaigns reproduce.
        p = np.array([float(weights.get(n, 1.0)) for n in names])
        name = names[int(rng.choice(len(names), p=p / p.sum()))]
    else:
        name = names[int(rng.integers(len(names)))]
    preset = mixes[name]
    if not preset:
        return name, None
    conc = float((population or {}).get("concentration", 40.0))
    lo = float((population or {}).get("min_share", 0.10))
    hi = float((population or {}).get("max_share", 0.70))
    keys = sorted(preset)
    alpha = np.array([max(float(preset[k]), 1e-6) * conc for k in keys])
    # Clip and renormalise. The Dirichlet tails reach further than the
    # presets intend -- measured over 20000 draws they touch 0,03 and
    # 0,84 -- and a scenario at 84 % children is both unlike any real
    # train and a leverage point in the regression. Clipping keeps the
    # corners meaningful while still never putting a group at 0 or 100 %.
    drawn = np.clip(rng.dirichlet(alpha), lo, hi)
    for _ in range(8):
        drawn = drawn / drawn.sum()
        if drawn.min() >= lo - 1e-9 and drawn.max() <= hi + 1e-9:
            break
        drawn = np.clip(drawn, lo, hi)
    drawn = drawn / drawn.sum()
    return name, {k: float(v) for k, v in zip(keys, drawn)}


def sample_premovement(rng: np.random.Generator, cfg: dict
                       ) -> tuple[str, dict | None]:
    """Draw one named pre-movement variant and jitter it.

    mu is shifted additively in log-seconds, which is multiplicative on
    the median, and sigma relatively. The truncation bounds move with mu
    by the same factor, so a jittered variant keeps the shape of the fit
    it came from instead of being squeezed against a fixed cap -- the
    defect the old constant 120 s cap had.

    With `truncate_quantiles: [lo, hi]` the bounds are instead the lo and
    hi quantiles of the jittered lognormal itself, so every scenario cuts
    exactly the same probability mass whatever its jitter. The draws are
    the same either way, so the generator sequence does not change.
    """
    variants = (cfg or {}).get("variants") or {}
    if not variants:
        return "as_exported", None
    names = sorted(variants)
    w = (cfg or {}).get("weights") or {}
    pw = np.array([float(w.get(n, 1.0)) for n in names], dtype=float)
    if pw.sum() <= 0:
        pw = np.ones(len(names))
    name = names[int(rng.choice(len(names), p=pw / pw.sum()))]
    v = dict(variants[name])
    jm = float((cfg or {}).get("jitter_mu", 0.0))
    js = float((cfg or {}).get("jitter_sigma", 0.0))
    dmu = float(rng.uniform(-jm, jm)) if jm > 0 else 0.0
    fs = 1.0 + (float(rng.uniform(-js, js)) if js > 0 else 0.0)
    scale = math.exp(dmu)
    mu = round(float(v["mean"]) + dmu, 4)
    sigma = round(max(float(v["stDev"]) * fs, 1e-3), 4)
    quantiles = (cfg or {}).get("truncate_quantiles")
    if quantiles:
        q_lo, q_hi = (float(q) for q in quantiles)
        if not 0.0 < q_lo < q_hi < 1.0:
            raise ValueError(f"truncate_quantiles {quantiles} must satisfy "
                             "0 < lo < hi < 1")
        z = statistics.NormalDist()
        lo = math.exp(mu + sigma * z.inv_cdf(q_lo))
        hi = math.exp(mu + sigma * z.inv_cdf(q_hi))
    else:
        lo = float(v["min"]) * scale
        hi = float(v["max"]) * scale
    return name, {
        "name": name,
        "mean": mu,
        "stDev": sigma,
        "min": round(lo, 2),
        "max": round(hi, 2),
    }


def module_capacity_of(catalogue: dict, kind: str, cache: dict) -> int:
    """Seat capacity of a wagon type, read once per type.

    Read from the module rather than a table in the config: capacity is
    whatever the authored model contains, and a table would drift the moment
    a wagon is re-exported with a different seat count.
    """
    if kind not in cache:
        from train_assembly import load_module
        mod = load_module(kind, catalogue[kind], "PRECHOD", 1e-2)
        cache[kind] = module_capacity(mod)
    return cache[kind]

SCRIPT = "01_Simulace.py"

# Parametry kampane ziji v config/campaign.yaml, ne zde: kampan se ma dat
# spustit a precist bez otevirani Pythonu. load_campaign() je nacte a
# hodnoty z prikazove radky je prebijeji. Odvodneni kazde z nich, vcetne
# merenych cisel, je v komentarich toho souboru.
#
# Rozsahy a rozdeleni jednotlivych features tam NEJSOU - ty patri do
# features_train.yaml ke svym normativnim citacim (pravidlo 1 a 3 v
# CLAUDE.md).

#: The single max_time line in [param].
MAX_TIME_RE = re.compile(r"(?m)^(max_time\s+)\S+$")

#: Sampled walkway variable -> WalkwayParams field.
WALKWAY_VARS = {
    "WidthWalkway": "width",
    "WidthStationExit": "exit_width",
    "ExitSpacing": "exit_spacing",
    "TrainOffsetRatio": "train_offset_ratio",
}

#: Share of scenarios in which one exit is shut. CONTEXT.md 5.2 asks for
#: congested strata to be planned from the start rather than patched in
#: later, and a single usable exit is the congested case: the whole consist
#: leaves one way.
P_ONE_EXIT_BLOCKED = 0.3


def feature_ranges(names) -> dict[str, tuple[float, float, str, float]]:
    """Range and sampling distribution per feature, from features_train.yaml.

    The distribution belongs next to the range and its justification, not in
    this script: ExitStep is declared log_uniform because its measured RSET
    response is strongly non-linear, and uniform sampling would spend over
    half the scenarios above 250 m where the parameter changes nothing.
    """
    import data_validation as dv

    spec_by_name = {}
    for group in dv._FEATURE_GROUPS:
        for item in dv.FEATURE_SPEC[group]:
            spec_by_name[item["name"]] = item

    out = {}
    for name in names:
        bounds = dv.MODEL_VALIDITY_RANGES.get(name)
        if bounds is None:
            raise AssemblyError(
                f"Feature {name!r} has no range in features_train.yaml, so it "
                "cannot be sampled. Add one with a normative source."
            )
        spec = spec_by_name.get(name) or {}
        dist = spec.get("sampling", "uniform")
        if dist not in ("uniform", "log_uniform", "power"):
            raise AssemblyError(
                f"Feature {name!r} declares sampling {dist!r}; known: "
                "uniform, log_uniform, power."
            )
        exponent = float(spec.get("sampling_exponent", 1.0))
        if dist == "power" and exponent == 1.0:
            logger.warning(
                "Feature %r is declared sampling power but no "
                "sampling_exponent, so it draws uniformly", name)
        if dist == "log_uniform" and bounds[0] <= 0:
            raise AssemblyError(
                f"Feature {name!r} is log_uniform but its range starts at "
                f"{bounds[0]}; a log scale needs a positive lower bound."
            )
        out[name] = (bounds[0], bounds[1], dist, exponent)
    return out


def apply_focus(ranges: dict, focus: dict) -> dict:
    """Narrow sampling ranges to the sub-ranges a focused campaign asks for.

    A focus only ever narrows: a sub-range reaching outside the range in
    features_train.yaml is an error, because that range carries the
    normative source and the model's validity (CLAUDE.md rules 1 and 3).
    The sampling distribution of the feature is kept.
    """
    out = dict(ranges)
    for name, sub in ((focus or {}).get("ranges") or {}).items():
        if name not in out:
            continue
        lo, hi, dist, expo = out[name]
        flo, fhi = float(sub[0]), float(sub[1])
        if not (lo <= flo < fhi <= hi):
            raise AssemblyError(
                f"focus {name} [{flo}, {fhi}] is not inside the range "
                f"[{lo}, {hi}] of features_train.yaml")
        out[name] = (flo, fhi, dist, expo)
    return out


def draw(rng: np.random.Generator, lo: float, hi: float, dist: str,
         exponent: float = 1.0) -> float:
    """One variate for a scenario parameter.

    `power` skews toward the upper bound: lo + (hi-lo) * u**(1/k) for
    u ~ U[0,1], so k > 1 concentrates draws near hi while still reaching lo.
    It exists for LoadFactor, where the error to be reduced sits at high
    occupancy but the low end must stay inside the model's validity.
    """
    if dist == "log_uniform":
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    if dist == "power":
        if exponent <= 0:
            raise AssemblyError(
                f"sampling power needs a positive exponent, got {exponent}")
        u = float(rng.uniform(0.0, 1.0))
        return float(lo + (hi - lo) * u ** (1.0 / exponent))
    return float(rng.uniform(lo, hi))


def module_roles(catalogue: dict) -> dict[str, list[str]]:
    """Group module kinds by their declared role, checking consistency.

    The role is cross-checked against the interfaces: a head must have no
    front interface and a tail no rear one, or the assembler would leave
    an open gangway at the end of the train.
    """
    by_role: dict[str, list[str]] = {}
    for kind, spec in catalogue.items():
        role = spec.get("role")
        if not role:
            raise AssemblyError(
                f"module {kind!r} has no role in the catalogue; the sampler "
                f"needs it to build a realistic formation")
        if role == "head" and spec.get("front") not in (None, "none"):
            raise AssemblyError(f"module {kind!r} is declared head but has "
                                f"a front interface")
        if role == "tail" and spec.get("rear") not in (None, "none"):
            raise AssemblyError(f"module {kind!r} is declared tail but has "
                                f"a rear interface")
        by_role.setdefault(role, []).append(kind)
    for role in ("head", "tail", "intermediate"):
        if role not in by_role:
            raise AssemblyError(f"catalogue has no module with role {role!r}")
    return by_role


def sample_consist(rng: np.random.Generator, catalogue: dict,
                   min_wagons: int, max_wagons: int,
                   composition: dict | None = None) -> list[str]:
    """Draw a consist shaped like a real unit.

    Counts follow the formation -- one catering car and one PRM car per
    unit, first class contiguous at one end, a cab car at both ends. What
    the formation does not fix is sampled: which end carries first class
    (a unit couples either way round) and where in the second-class block
    the PRM car sits.

    Intermediate slots are filled in the order PRM, catering, first class,
    plain second class, so a consist too short to hold everything keeps
    the wheelchair spaces rather than the bistro.
    """
    comp = composition or {}
    unit = int(comp.get("unit_wagons", 8))
    n_catering = int(comp.get("catering_per_unit", 1))
    n_prm = int(comp.get("prm_per_unit", 1))
    n_first = int(comp.get("first_class_intermediate_per_unit", 1))
    p_first_leading = float(comp.get("p_first_class_leading", 0.5))

    roles = module_roles(catalogue)
    by_class = lambda role, cls: [
        k for k in roles.get(role, [])
        if int(catalogue[k].get("travel_class", 2)) == cls]

    n = int(rng.integers(min_wagons, max_wagons + 1))
    units = max(1, -(-n // unit))          # ceil: a 16-car train is two

    first_leading = rng.random() < p_first_leading
    heads = by_class("head", 1 if first_leading else 2)
    tails = by_class("tail", 2 if first_leading else 1)
    if not heads or not tails:
        # No first class in the catalogue for that end; fall back to any.
        heads = heads or roles["head"]
        tails = tails or roles["tail"]
    head = heads[int(rng.integers(len(heads)))]
    tail = tails[int(rng.integers(len(tails)))]

    slots = max(0, n - 2)
    prm = by_class("prm", 2) or roles.get("prm", [])
    catering = by_class("catering", 2) or roles.get("catering", [])
    first_mid = by_class("intermediate", 1)
    second_mid = by_class("intermediate", 2) or roles["intermediate"]

    # Priority order, capped by the slots actually available.
    want: list[tuple[list[str], int]] = [
        (prm, n_prm * units),
        (catering, n_catering * units),
        (first_mid, n_first * units),
    ]
    picked: dict[str, list[str]] = {"prm": [], "catering": [], "first": []}
    for (pool, count), key in zip(want, ("prm", "catering", "first")):
        if not pool:
            continue
        take = min(count, slots - sum(len(v) for v in picked.values()))
        for _ in range(max(0, take)):
            picked[key].append(pool[int(rng.integers(len(pool)))])

    rest = slots - sum(len(v) for v in picked.values())
    plain = [second_mid[int(rng.integers(len(second_mid)))]
             for _ in range(max(0, rest))]

    # First class sits against its own end. The catering and PRM cars are
    # SPREAD through the second-class block rather than piled together: at
    # 16 wagons the counts double, and two bistros standing next to each
    # other is not a formation anyone runs. Each special car gets its own
    # segment of the block and a random position inside it, which keeps
    # them apart while leaving the position itself drawn.
    # Interleave the types, then drop each special into a DISTINCT gap
    # between plain cars: one special per gap makes two of them adjacent
    # impossible, which piling them in order did not (measured 36,6 % of
    # consists had two identical special cars side by side). With more
    # specials than gaps -- a very short consist -- adjacency is
    # unavoidable and they simply queue up.
    specials: list[str] = []
    cat_q, prm_q = list(picked["catering"]), list(picked["prm"])
    while cat_q or prm_q:
        if cat_q:
            specials.append(cat_q.pop(0))
        if prm_q:
            specials.append(prm_q.pop(0))
    body = list(plain)
    if specials:
        gaps = len(body) + 1
        if len(specials) <= gaps:
            at = sorted(rng.choice(gaps, size=len(specials), replace=False),
                        reverse=True)
            for pos, mod in zip(at, reversed(specials)):
                body.insert(int(pos), mod)
        else:
            body.extend(specials)
    middles = list(picked["first"]) + body
    if not first_leading:
        middles.reverse()
    return [head, *middles, tail]


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    # base_parser defaults --seed to 42, which made `args.seed is not None`
    # always true and silently overrode run.seed in campaign.yaml: v3 was
    # generated twice with seed 43 in the file and came out with 42. None
    # here means "take the file"; an explicit --seed still wins.
    parser.set_defaults(seed=None)
    parser.add_argument("--replace-scenarios", default=None,
                        help="prelosovat jen uvedene scenare, napr. "
                             "2016,2051. Ostatni zustanou nedotcene "
                             "vcetne svych vystupu. Losuje se z jineho "
                             "offsetu seedu, takze tahy jsou jine; nove "
                             "seedy TEHOZ scenare nepomohou, kdyz je "
                             "zavada vlastnosti konfigurace a ne behu")
    parser.add_argument("--replace-offset", type=int, default=1,
                        help="o kolik posunout seed pri prelosovani; "
                             "zvys, kdyz i nove tahy selzou")
    parser.add_argument("--replace-runs", default=None,
                        help="prelosovat jen uvedene BEHY existujicich "
                             "scenaru, napr. 2013:r19,2036:r27. Model "
                             "scenare zustava, beh dostane nove rseed a "
                             "orientSeed ze seedu posunuteho o "
                             "1000 x --replace-offset. Pro beh, ktery se "
                             "zasekl sam, zatimco zbylych 29 ne; kdyz "
                             "selhavaji vsechny behy, pouzij "
                             "--replace-scenarios")
    parser.add_argument("--run", action="store_true",
                        help="po vygenerovani hned spustit simulace, tedy "
                             "navazat campaign_runner.py. Bez nej se jen "
                             "zapisi modely a bezi se pozdeji zvlast, coz "
                             "umoznuje pustit vypocet na jinem stroji nebo "
                             "kampan obnovit po preruseni")
    parser.add_argument("--n-scenarios", type=int, default=None,
                        help="Number of scenarios to sample.")
    parser.add_argument("--modules", type=Path,
                        default=Path(__file__).resolve().parent
                        / "config" / "train_modules.yaml",
                        help="Wagon module catalogue.")
    parser.add_argument("--campaign", type=Path,
                        default=DEFAULT_CAMPAIGN_YAML,
                        help="campaign.yaml s parametry kampane")
    parser.add_argument("--profiles", type=Path, default=None,
                        help="occupant_profiles.yaml; default je soubor "
                             "vedle --modules")
    parser.add_argument("--walkway", default="lavka",
                        help="Walkway module from the catalogue.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Where to write the models; default is "
                             "03_data/00_raw/scenarios (git-ignored).")
    parser.add_argument("--min-wagons", type=int, default=None)
    parser.add_argument(
        "--max-wagons", type=int, default=None,
        help="16 vozu = ~392 m, tedy limit delky interoperabilni "
             "vysokorychlostni soupravy 400 m (TSI INF).",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    with args.modules.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    catalogue = cfg["modules"]
    token = cfg.get("interface_token", "PRECHOD")

    # Every module is measured once here, not per scenario: the files do
    # not change during a campaign, and re-reading four navmeshes for each
    # of hundreds of scenarios would dominate generation.
    module_geom = measure_catalogue(cfg)
    logger.info("geometrie modulu:")
    for kind, g in module_geom.items():
        logger.info("  %-9s delka %6.3f m, ulicka %5.3f m (%s), dvere "
                    "%.2f m, %d z toho %d k lavce, sedadel %d",
                    kind, g.LenWagon, g.WidthAisle, g.aisle_room,
                    g.WidthDoor, g.CountDoorsExterior, g.CountDoorsAvail,
                    g.CountSeats)
    walkway_spec = (cfg.get("walkway") or {}).get(args.walkway)

    # Profile definitions travel with the model: the pairing, the wheelchair
    # parking and the colour palette are all driven from here.
    profiles_path = args.profiles or (
        args.modules.parent / "occupant_profiles.yaml")
    with profiles_path.open(encoding="utf-8") as fh:
        profiles_cfg = yaml.safe_load(fh)["profiles"]
    logger.info("profily: %s (%s)", ", ".join(
        spec.get("pathfinder_name", k) for k, spec in profiles_cfg.items()),
        profiles_path.name)
    camp = load_campaign(args.campaign)
    # CLI wins over the file; both are reported so a run can be reproduced
    # from the log alone.
    for key, flag in (("n_scenarios", args.n_scenarios),
                      ("min_wagons", args.min_wagons),
                      ("max_wagons", args.max_wagons)):
        if flag is not None:
            camp[key] = flag
    if args.seed is not None:
        camp["seed"] = args.seed
    focus = camp["focus"]
    if focus:
        for key in ("min_wagons", "max_wagons"):
            if key in focus:
                camp[key] = int(focus[key])
        if not (3 <= camp["min_wagons"] <= camp["max_wagons"]):
            logger.error("focus: neplatny rozsah vagonu %d-%d",
                         camp["min_wagons"], camp["max_wagons"])
            return 1
        logger.warning("ZAMERENA KAMPAN '%s': %s", focus.get("name", "focus"),
                       focus.get("reason", "").strip())
    logger.info("kampan: %s", args.campaign.name)
    logger.info("  scenaru %d po %d Monte Carlo bezich, seed %d, "
                "vagonu %d-%d, max_time %g s",
                camp["n_scenarios"], camp["runs_per_scenario"], camp["seed"],
                camp["min_wagons"], camp["max_wagons"], camp["max_time"])
    logger.info("  jeden exit zablokovan s p=%.2f; obsazenost vagonu v "
                "[%.2f, 1.0] kapacity, dispersion %g",
                camp["p_one_blocked"], camp["occ_min_factor"],
                camp["occ_dispersion"])

    if walkway_spec is None:
        logger.error("Unknown walkway %r. Available: %s", args.walkway,
                     sorted((cfg.get("walkway") or {})))
        return 1

    out_dir = args.out_dir or (Path(paths["data"]["raw"]) / "scenarios")

    if args.replace_runs:
        specs = parse_run_spec(args.replace_runs)
        logger.warning("prelosovavam behy %s, offset %d; modely scenaru "
                       "zustavaji",
                       ", ".join(f"{sc}:r{r:02d}" for sc, r in specs),
                       args.replace_offset)
        if args.dry_run:
            return 0
        failures = replace_runs(out_dir, specs, camp, args.replace_offset)
        if failures:
            return 1
        if not args.replace_scenarios:
            if args.run:
                import campaign_runner
                logger.info("navazuji simulace (campaign_runner)")
                return campaign_runner.main(["--out-dir", str(out_dir)])
            logger.info("behy prepsany, ale NESPUSTENE. Runner je dopocita:")
            logger.info("    python 01_code/campaign_runner.py --out-dir %s",
                        out_dir)
            return 0

    # MT19937 for the parametric variates, PCG64 for discrete composition.
    # Prelosovani: seed se posune, takze vsechny tahy jsou jine, ale
    # generator zustava tentyz a kampan reprodukovatelna z (seed, offset).
    replace = None
    if args.replace_scenarios:
        replace = {int(x) for x in args.replace_scenarios.replace(" ", "").split(",") if x}
        logger.warning("prelosovavam scenare %s se seedem %d + offset %d; "
                       "ostatni scenare a jejich vystupy zustavaji",
                       sorted(replace), camp["seed"], args.replace_offset)
    eff_seed = camp["seed"] + (args.replace_offset if replace else 0)
    param_rng = np.random.Generator(np.random.MT19937(eff_seed))
    consist_rng = np.random.Generator(np.random.PCG64(eff_seed))
    occ_rng = random.Random(camp["seed"])
    logger.info("RNG: MT19937(seed=%d) parametry, PCG64(seed=%d) skladba, "
                "Random(seed=%d) obsazenost", camp["seed"], camp["seed"],
                camp["seed"])

    try:
        ranges = apply_focus(feature_ranges(WALKWAY_VARS), focus)
    except AssemblyError as exc:
        logger.error("%s", exc)
        return 1
    for name, (lo, hi, dist, expo) in ranges.items():
        logger.info("  %-18s [%g, %g] %-11s%s -> WalkwayParams.%s",
                    name, lo, hi, dist,
                    f" k={expo:g}" if dist == "power" else "",
                    WALKWAY_VARS[name])

    try:
        load_lo, load_hi, load_dist, load_expo = apply_focus(feature_ranges(
            {"LoadFactor": None}), focus)["LoadFactor"]
    except AssemblyError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("  %-18s [%g, %g] %-11s%s -> obsazenost, kazdy vagon v "
                "[%g, 1.0] kapacity", "LoadFactor", load_lo, load_hi,
                load_dist, f" k={load_expo:g}" if load_dist == "power" else "",
                camp["occ_min_factor"])
    if load_lo < camp["occ_min_factor"]:
        logger.warning(
            "LoadFactor lower bound %g is below the per-wagon floor %g, so "
            "scenarios under the floor get clamped and the declared range is "
            "not what gets sampled", load_lo, camp["occ_min_factor"])

    base_params = WalkwayParams.from_spec(walkway_spec)
    cap_cache: dict[str, int] = {}
    rows: list[dict] = []
    failures = 0

    for i in range(camp["n_scenarios"]):
        scenario = 2000 + i
        if replace is not None and scenario not in replace:
            # Tahy se MUSI provest i pro preskocene scenare, aby zustala
            # posloupnost generatoru stejna jako pri plne kampani - jinak
            # by se prelosovanim zmenily i scenare, ktere mely zustat.
            _ = {name: draw(param_rng, lo, hi, dist, expo)
                 for name, (lo, hi, dist, expo) in ranges.items()}
            _ = sample_consist(consist_rng, catalogue, camp["min_wagons"],
                               camp["max_wagons"], camp["composition"])
            _ = sample_population_mix(param_rng, camp["population"],
                                      focus.get("mix_weights"))
            _ = sample_premovement(param_rng, camp["premovement"])
            continue
        drawn = {name: draw(param_rng, lo, hi, dist, expo)
                 for name, (lo, hi, dist, expo) in ranges.items()}
        consist = sample_consist(consist_rng, catalogue,
                                 camp["min_wagons"], camp["max_wagons"],
                                 camp["composition"])

        params = WalkwayParams(**{**base_params.__dict__})
        for name, field in WALKWAY_VARS.items():
            setattr(params, field, drawn[name])

        capacities = [module_capacity_of(catalogue, kind, cap_cache)
                      for kind in consist]
        load_factor = draw(param_rng, load_lo, load_hi, load_dist,
                           load_expo)
        occupancy = allocate_occupancy(capacities, load_factor, occ_rng,
                                       camp["occ_dispersion"],
                                       camp["occ_min_factor"])
        drawn["LoadFactor"] = load_factor

        blocked = None
        if param_rng.random() < camp["p_one_blocked"]:
            blocked = "ahead" if param_rng.random() < 0.5 else "behind"
            params.exit_ahead_available = blocked != "ahead"
            params.exit_behind_available = blocked != "behind"
        drawn["ExitAheadAvailable"] = float(params.exit_ahead_available)
        drawn["ExitBehindAvailable"] = float(params.exit_behind_available)

        # Geometry follows from the consist, so it is MEASURED from the
        # same module files the assembler reads -- never sampled, never
        # copied into a config by hand. Measured once per module and
        # aggregated per consist; see module_geometry for what the files
        # answer and what they do not.
        geom = consist_geometry(consist, module_geom)
        pop_name, pop_mix = sample_population_mix(param_rng, camp["population"],
                                                  focus.get("mix_weights"))
        pre_name, pre_spec = sample_premovement(param_rng, camp["premovement"])

        row = {
            "Scenario": scenario,
            "Consist": "+".join(consist),
            "CountWagons": len(consist),
            **{k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in geom.items()},
            **{k: round(v, 4) for k, v in drawn.items()},
            "PopulationMix": pop_name,
            "PreEvacVariant": pre_name,
            **({} if not pre_spec else {
                "PreEvacMu": pre_spec["mean"],
                "PreEvacSigma": pre_spec["stDev"],
                "PreEvacMedian": round(math.exp(pre_spec["mean"]), 2),
                "PreEvacMin": pre_spec["min"],
                "PreEvacCap": pre_spec["max"],
            }),
            **{f"Req{k.capitalize()}": round(v, 4)
               for k, v in (pop_mix or {}).items()},
            "seed": camp["seed"],
        }

        if args.dry_run:
            rows.append({
                **row,
                "CountOcc": sum(occupancy),
                "CountOccPerWagonMean": round(
                    statistics.mean(occupancy), 2),
                "CountOccPerWagonMax": max(occupancy),
                "CountOccPerWagonStd": round(
                    statistics.pstdev(occupancy) if len(occupancy) > 1
                    else 0.0, 2),
                "LoadFactorRealised": round(
                    sum(occupancy) / sum(capacities), 4),
                "status": "dry-run", "model": "",
            })
            continue

        target = out_dir / f"{scenario}" / f"{scenario}.txt"
        if replace is not None:
            # Without this the runner would take the old summaries as
            # finished runs of the NEW geometry.
            retired = retire_outputs(target.parent, out_dir, str(scenario))
            record_replacements(out_dir, [{
                "When": datetime.now().isoformat(timespec="seconds"),
                "Scenario": scenario, "Run": "", "Kind": "scenario",
                "Seed": eff_seed, "Offset": args.replace_offset,
                "RetiredTo": str(retired) if retired else "",
            }])
        try:
            # `profiles` is not optional in practice. Without it assemble
            # skips the profile-to-behaviour pairing, and the modules are
            # exported with that pairing scrambled: measured 151 of 206
            # occupants carrying another profile's behaviour, so adults
            # descended with a senior's 3.65 s delay. It also skips the
            # colour palette, leaving profiles indistinguishable in the
            # viewer.
            model = assemble(consist, catalogue, name=str(scenario),
                             seed=camp["seed"], token=token, tol=args.tol
                             if hasattr(args, "tol") else 1e-2,
                             walkway_spec=walkway_spec,
                             walkway_params=params,
                             profiles=profiles_cfg,
                             occupancy=occupancy,
                             occupancy_seed=camp["seed"] + i,
                             population=pop_mix,
                             premovement=pre_spec)
            problems = integrity_check(model, len(consist))
            if problems:
                raise AssemblyError("; ".join(problems[:3]))
            model.to_file(target)
            # The modules ship max_time 3600 s and the worst sampled corner
            # comes within 1.29x of it. A censored RSET looks like a valid
            # number, and it would land on exactly the high-density rows.
            txt = target.read_text(encoding="utf-8")
            txt, n_mt = re.subn(MAX_TIME_RE,
                                lambda m: f'{m.group(1)}{camp["max_time"]}',
                                txt)
            if n_mt != 1:
                raise AssemblyError(
                    f"expected one max_time line in [param], found {n_mt}")
            target.write_text(txt, encoding="utf-8", newline=chr(10))
            # Monte Carlo variants. Each gets fresh per-occupant seeds AND
            # loses the materialised MAXVEL; measured, either alone
            # reproduces the base run exactly, so both are needed for the
            # runs to differ in anything but conflict resolution.
            n_runs = camp["runs_per_scenario"]
            runs = write_run_variants(target, n_runs, camp["seed"] + i)
            (target.parent / f"{scenario}_views.json").write_text(
                "[]", encoding="utf-8"
            )
            d = model.exit_distances
            rows.append({
                **row,
                "DistExitAhead": round(d.get("ahead", float("nan")), 3),
                "DistExitBehind": round(d.get("behind", float("nan")), 3),
                "DistToStation": round(d.get("nearest_usable", float("nan")), 3),
                "CountExitsAvailable": int(d.get("count_available", 0)),
                "CountExitsAlongside": int(d.get("count_alongside", 0)),
                "CountOcc": len(model.occupants),
                "CountOccPerWagonMean": round(statistics.mean(occupancy), 2),
                "CountOccPerWagonMax": max(occupancy),
                "CountOccPerWagonStd": round(
                    statistics.pstdev(occupancy) if len(occupancy) > 1
                    else 0.0, 2),
                "LoadFactorRealised": round(
                    sum(occupancy) / sum(capacities), 4),
                "RunsWritten": len(runs),
                "status": "ok",
                "model": str(target),
            })
            logger.info(
                "scenar %d: %s, lavka %.2f m, exit %.2f m, rozestup %.0f m, "
                "offset %.2f -> vpred %+.0f m / vzad %+.0f m, %d podel, %s "
                "-> nejblizsi %.0f m -> %s",
                scenario, "+".join(consist), drawn["WidthWalkway"],
                drawn["WidthStationExit"], drawn["ExitSpacing"],
                drawn["TrainOffsetRatio"], d.get("ahead", float("nan")),
                d.get("behind", float("nan")),
                int(d.get("count_alongside", 0)),
                "oba dostupne" if blocked is None
                else f"ZAVRENY {blocked}",
                d.get("nearest_usable", float("nan")), target.name,
            )
        except AssemblyError as exc:
            failures += 1
            rows.append({**row, "status": f"FAILED: {exc}", "model": ""})
            logger.error("scenar %d selhal: %s", scenario, exc)

    manifest = out_dir / "scenarios.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    # Prelosovani ma NAHRADIT radky, ne manifest prepsat: zbyle scenare
    # maji na disku hotove vysledky a prijit o svuj zaznam nesmi.
    if replace is not None and manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as fh:
            kept = [r for r in csv.DictReader(fh)
                    if int(r.get("Scenario", -1)) not in replace]
        fields = list(dict.fromkeys(
            [k for r in kept for k in r] + list(fields)))
        rows = sorted(kept + rows, key=lambda r: int(r["Scenario"]))
        logger.info("manifest: %d radku zachovano, %d nahrazeno",
                    len(kept), len(rows) - len(kept))
        backup = manifest.with_suffix(".csv.bak")
        backup.write_bytes(manifest.read_bytes())
        logger.info("zaloha puvodniho manifestu: %s", backup)

    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print_plan(rows)
    logger.info("manifest: %s (%d scenaru, %d selhalo)",
                manifest, len(rows), failures)

    if args.run and not args.dry_run:
        # Navazani je zamerne opt-in, ne default: generovani je otazka
        # sekund, kdezto behy jsou hodiny, a rozdeleni dovoluje kampan
        # obnovit nebo spocitat jinde. Ale ptat se na druhy prikaz po
        # kazdem generovani je past, do ktere se snadno spadne.
        import campaign_runner
        logger.info("navazuji simulace (campaign_runner)")
        return campaign_runner.main(["--out-dir", str(out_dir)])
    if not args.dry_run:
        logger.info("modely zapsany, ale NESPUSTENY. Simulace spustis:")
        logger.info("    python 01_code/campaign_runner.py")
        logger.info("  nebo priste rovnou: 01_Simulace.py --run")

    if failures:
        logger.warning(
            "%d scenaru se nepodarilo sestavit; radky se statusem FAILED v "
            "manifestu ukazuji duvod. Nesmi projit do datasetu.", failures,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
