"""One entry point for the whole workflow, from scenarios to model results.

Started without arguments (or by EvacSafe.bat) it shows what is present on
this machine and a menu of the six steps:

    n  new        register a new standard campaign      (this file)
                  and sample its scenarios              01_Simulace.py
    1  define     sample scenarios of a campaign       01_Simulace.py
    2  simulate   run the Monte Carlo runs              campaign_runner.py
                                                        (+ tools/prune_outputs.py)
    3  check      classify runs, drop flagged           tools/check_campaign.py
                  scenarios, extract the dataset        02_Dataset.py
    4  analyse    consistency and exploratory analysis  tools/check_dataset.py
                                                        tools/eda_dataset.py
    5  train      features, split, XGBoost              03_Build_Training_Data.py
                                                        04_Train_RSET.py
    6  results    benchmark and failure analysis      08_Diagnostics.py

Steps 1-3 work on one campaign and need the Pathfinder outputs, so they
run where the simulations run. Steps 4-6 work on a set of campaigns and
need only the processed datasets. `export` packs what steps 4-6 need from
one campaign into a single zip, `import` unpacks it on the other machine:

    python 01_code/pipeline.py                  interactive menu
    python 01_code/pipeline.py status
    python 01_code/pipeline.py new              next vN, 400 scenarios, no focus
    python 01_code/pipeline.py new --scenarios 600 --run --jobs 5
    python 01_code/pipeline.py check v4
    python 01_code/pipeline.py export v4
    python 01_code/pipeline.py import 03_data/transfer/v4.zip
    python 01_code/pipeline.py analyse v3,v4
    python 01_code/pipeline.py train v3,v4

Nothing is computed here: every step starts the pipeline script named
above as a subprocess, with a log file in 04_results/logs/, and stops at
the first one that fails. Campaign folders come from build_training.yaml
(campaign_dir, dataset). `new` adds the entry itself and writes the
campaign's own copy of campaign.yaml into its folder (new seed, focus
null), so a standard campaign needs no file to be edited by hand. A
focused campaign is still set up by hand: focus block in campaign.yaml,
entry in build_training.yaml, then `define`.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import socket
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import yaml

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
BUILD_YAML = CODE_DIR / "config" / "build_training.yaml"
CAMPAIGN_YAML = CODE_DIR / "config" / "campaign.yaml"
LOG_DIR = REPO_ROOT / "04_results" / "logs"
TRANSFER_DIR = REPO_ROOT / "03_data" / "transfer"

#: Name of the campaign's own copy of campaign.yaml, in its campaign_dir.
#: `define` prefers it to the shared file, so the shared file never has to
#: be edited for a standard campaign.
CAMPAIGN_COPY = "campaign.yaml"

#: Scenarios of a new standard campaign unless --scenarios says otherwise;
#: v6 and v7, the representative campaigns, had 400.
NEW_SCENARIOS = 400

#: Campaign names `new` can number: v<integer>.
CAMPAIGN_NAME = re.compile(r"v(\d+)$")

#: Files of a campaign folder that steps 4-6 read, next to the processed
#: dataset. The run outputs themselves stay where they were simulated.
CAMPAIGN_FILES = ("scenarios.csv", "runs.csv", "check_runs.csv")

#: Only these top-level folders may be written by `import`.
IMPORT_ROOTS = ("03_data",)

#: check_campaign.py exit codes: 0 all runs valid, 1 some runs flagged (the
#: scenarios are dropped downstream), 2 runs still pending.
CHECK_PENDING = 2

STEPS = [
    ("n", "new", "Nova standardni kampan (bez zamereni) a jeji scenare",
     "stroj se simulacemi"),
    ("1", "define", "Definovat scenare", "jedna kampan, stroj se simulacemi"),
    ("2", "simulate", "Spustit simulace", "jedna kampan, stroj se simulacemi"),
    ("3", "check", "Zkontrolovat simulace, vyradit vadne, zpracovat dataset",
     "jedna kampan, stroj se simulacemi"),
    ("4", "analyse", "Analyzovat data", "sada kampani, staci zpracovany dataset"),
    ("5", "train", "Trenovat model", "sada kampani, staci zpracovany dataset"),
    ("6", "results", "Vysledky ML", "posledni trenink sady"),
    ("e", "export", "Export kampane do zipu pro prenos na jiny stroj", ""),
    ("i", "import", "Import zipu z jineho stroje", ""),
]


class StepFailed(RuntimeError):
    """A pipeline script returned a non-zero exit code."""


# ----------------------------------------------------------------------
# Configuration and state
# ----------------------------------------------------------------------


def load_build() -> dict:
    return yaml.safe_load(BUILD_YAML.read_text(encoding="utf-8"))


def campaign_paths(build: dict, name: str) -> tuple[Path, Path]:
    """(campaign folder with the runs, folder of the processed dataset)."""
    try:
        spec = build["campaigns"][name]
    except KeyError:
        known = ", ".join(build["campaigns"])
        raise SystemExit(f"Kampan {name!r} neni v build_training.yaml (jsou tam: "
                         f"{known}). Novou kampan nejdriv pridejte tam.") from None
    if not spec.get("campaign_dir"):
        raise SystemExit(f"Kampan {name}: v build_training.yaml chybi campaign_dir.")
    return REPO_ROOT / spec["campaign_dir"], (REPO_ROOT / spec["dataset"]).parent


def tag_of(names: list[str]) -> str:
    return "+".join(names)


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _stamp(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m. %H:%M")


def campaign_state(build: dict, name: str) -> dict:
    """What exists of one campaign on this machine."""
    raw, processed = campaign_paths(build, name)
    state = {"scenarios": "-", "runs": "-", "check": "-", "dataset": "-"}
    if (raw / "scenarios.csv").is_file():
        state["scenarios"] = str(len(_rows(raw / "scenarios.csv")))
    if (raw / "runs.csv").is_file():
        runs = _rows(raw / "runs.csv")
        done = sum(r.get("status") in ("ok", "cached") for r in runs)
        state["runs"] = f"{done}/{len(runs)}"
    if (raw / "check_runs.csv").is_file():
        # Same rule as 02_Dataset.read_flagged: only defective runs flag a
        # scenario, warnings do not, and a locked run drops only itself.
        checked = _rows(raw / "check_runs.csv")
        bad = {r["Scenario"] for r in checked
               if r.get("status") not in ("ok", "lock")}
        locks = sum(r.get("status") == "lock" for r in checked)
        state["check"] = f"{len(bad)} vyrazeno" + (f", {locks} behu zablok."
                                                   if locks else "")
    dataset = processed / "unified_dataset.parquet"
    if dataset.is_file():
        state["dataset"] = _stamp(dataset)
    return state


def latest_training(tag: str | None = None) -> Path | None:
    """Newest result folder of 04_Train_RSET.py, optionally of one tag."""
    root = REPO_ROOT / "04_results" / "train_rset"
    # Folder = <tag><suffix>_<date>_<time>; the suffixes are the ones
    # 04_Train_RSET.py appends (_noweights, _ratio for target normalization).
    names = {tag, f"{tag}_noweights", f"{tag}_ratio", f"{tag}_noweights_ratio"}
    runs = [d for d in root.glob("*") if (d / "metrics.yaml").is_file()
            and (tag is None or d.name.rsplit("_", 2)[0] in names)]
    return max(runs, key=lambda d: d.stat().st_mtime, default=None)


def print_status(build: dict) -> None:
    print()
    print(f"EvacSafe Train - stav na stroji {socket.gethostname()}  ({REPO_ROOT})")
    print("-" * 78)
    print(f"{'kampan':<8}{'scenare':>8}{'behy hotove':>15}{'kontrola':>15}"
          f"{'dataset':>16}")
    for name in build["campaigns"]:
        s = campaign_state(build, name)
        print(f"{name:<8}{s['scenarios']:>8}{s['runs']:>15}{s['check']:>15}"
              f"{s['dataset']:>16}")
    print("-" * 78)
    frames = sorted((REPO_ROOT / build["output_dir"]).glob("*/training_frame.parquet"))
    print("trenovaci sady: " + (", ".join(f"{f.parent.name} ({_stamp(f)})"
                                           for f in frames) or "-"))
    last = latest_training()
    print("posledni trenink: " + (last.name if last else "-"))
    print(f"vychozi sada kampani: {','.join(build['default_campaigns'])}")
    print()


# ----------------------------------------------------------------------
# Running scripts
# ----------------------------------------------------------------------


def run(step: str, label: str, script: str, *args, ok_codes=(0,)) -> int:
    """Run one pipeline script with a log file; raise when it fails."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = LOG_DIR / f"{step}_{label}_{Path(script).stem}_{stamp}.log"
    cmd = [sys.executable, str(CODE_DIR / script), *map(str, args), "--log-file", str(log)]
    print(f"\n>>> {script} {' '.join(map(str, args))}\n    log: {log}\n", flush=True)
    code = subprocess.run(cmd, cwd=REPO_ROOT).returncode
    if code not in ok_codes:
        raise StepFailed(f"{script} skoncil s kodem {code}; viz {log}")
    return code


def campaign_config(raw: Path) -> Path:
    """campaign.yaml that defines a campaign: its own copy, else the shared one."""
    own = raw / CAMPAIGN_COPY
    return own if own.is_file() else CAMPAIGN_YAML


def step_define(build: dict, name: str, assume_yes: bool) -> None:
    raw, _ = campaign_paths(build, name)
    config = campaign_config(raw)
    full = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg, focus = full["run"], full.get("focus")
    print(f"Kampan {name} -> {raw}")
    print(f"{config}: seed {cfg['seed']}, {cfg['n_scenarios']} scenaru x "
          f"{cfg['runs_per_scenario']} behu, "
          + (f"ZAMERENA ({focus.get('name', 'focus')})" if focus
             else "standardni (bez zamereni)") + ".")
    if (raw / "scenarios.csv").is_file():
        # Regenerating would silently replace scenarios that may already
        # have been simulated.
        raise SystemExit(f"{raw} uz scenare obsahuje; generovani by je prepsalo. "
                         "Pro novou kampan zalozte v build_training.yaml novou "
                         "polozku, pro nahradu vadnych scenaru pouzijte "
                         "01_Simulace.py --replace-scenarios.")
    if not assume_yes and not confirm("Vygenerovat scenare s temito parametry?"):
        return
    run("1_define", name, "01_Simulace.py", "--out-dir", raw, "--campaign", config)


def next_campaign(build: dict) -> tuple[str, int]:
    """Name and seed of the next campaign: v<N+1> and a seed never used.

    Seeds are taken from the shared campaign.yaml and from every campaign's
    own copy; the campaigns before `new` kept the convention seed = 40 + N
    (v5 46, v7 47, v8 48), which is honoured as a lower bound too, so the
    seed of an older campaign whose copy does not exist is not reused.
    """
    numbers = [int(m.group(1)) for n in build["campaigns"]
               if (m := CAMPAIGN_NAME.match(n))]
    number = max(numbers, default=0) + 1
    seeds = [40 + n for n in numbers]
    configs = [CAMPAIGN_YAML] + [REPO_ROOT / spec["campaign_dir"] / CAMPAIGN_COPY
                                 for spec in build["campaigns"].values()
                                 if spec.get("campaign_dir")]
    for path in configs:
        if path.is_file():
            run_cfg = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("run") or {}
            if "seed" in run_cfg:
                seeds.append(int(run_cfg["seed"]))
    return f"v{number}", max(seeds, default=0) + 1


def register_campaign(name: str, note: str) -> None:
    """Append a campaign entry to build_training.yaml, keeping its comments.

    The entry goes after the last campaign, before the comment block of
    default_campaigns. The file is parsed again afterwards and restored
    when the result is not what was meant.
    """
    original = BUILD_YAML.read_bytes()
    newline = "\r\n" if b"\r\n" in original else "\n"
    lines = original.decode("utf-8").splitlines()
    anchor = next((i for i, line in enumerate(lines)
                   if line.startswith("default_campaigns:")), None)
    if anchor is None:
        raise SystemExit(f"{BUILD_YAML}: chybi radek default_campaigns.")
    while anchor > 0 and (lines[anchor - 1].startswith("#") or not lines[anchor - 1].strip()):
        anchor -= 1
    entry = [f"  {name}:",
             f"    # {note}",
             f"    dataset: 03_data/02_processed_{name}/unified_dataset.parquet",
             f"    campaign_dir: 03_data/00_raw/scenarios_{name}",
             f"    check_runs: 03_data/00_raw/scenarios_{name}/check_runs.csv",
             "    premovement_fill: null"]
    lines[anchor:anchor] = entry
    BUILD_YAML.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    try:
        spec = load_build()["campaigns"][name]
        ok = spec["campaign_dir"] == f"03_data/00_raw/scenarios_{name}"
    except Exception:  # noqa: BLE001 - any parse failure means restore
        ok = False
    if not ok:
        BUILD_YAML.write_bytes(original)
        raise SystemExit(f"Zapis kampane {name} do {BUILD_YAML} se nepovedl; "
                         "soubor je vraceny do puvodniho stavu.")


def step_new(build: dict, n_scenarios: int, seed: int | None, assume_yes: bool,
             simulate: bool = False, jobs: int | None = None) -> str:
    """Register the next standard campaign and sample its scenarios.

    Standard means the shared campaign.yaml as it is, with focus null (no
    oversampling of a sub-region), a new seed and n_scenarios. The copy
    written into the campaign folder records exactly what was sampled.
    """
    name, auto_seed = next_campaign(build)
    seed = auto_seed if seed is None else seed
    cfg = yaml.safe_load(CAMPAIGN_YAML.read_text(encoding="utf-8"))
    cfg["run"]["seed"] = seed
    cfg["run"]["n_scenarios"] = n_scenarios
    cfg["focus"] = None
    raw = REPO_ROOT / "03_data" / "00_raw" / f"scenarios_{name}"
    print(f"Nova kampan {name}: {n_scenarios} scenaru x "
          f"{cfg['run']['runs_per_scenario']} behu, seed {seed}, bez zamereni.")
    print(f"  slozka:  {raw}")
    print(f"  ostatni nastaveni ze {CAMPAIGN_YAML}")
    if raw.exists() and any(raw.iterdir()):
        raise SystemExit(f"{raw} uz existuje a neni prazdna; nic se nezmenilo.")
    if not assume_yes and not confirm(f"Zalozit kampan {name} a vygenerovat scenare?"):
        return name
    raw.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    header = (f"# Konfigurace kampane {name}, zapsana pipeline.py new {stamp}.\n"
              f"# Kopie config/campaign.yaml s run.seed {seed}, run.n_scenarios "
              f"{n_scenarios} a focus null.\n"
              "# Krok define cte tento soubor misto sdileneho; needitovat po "
              "vygenerovani scenaru.\n")
    (raw / CAMPAIGN_COPY).write_text(
        header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=False),
        encoding="utf-8")
    register_campaign(name, f"STANDARDNI kampan (pipeline.py new {stamp}): seed {seed}, "
                            f"{n_scenarios} scenaru, focus null; nastaveni v "
                            f"campaign_dir/{CAMPAIGN_COPY}.")
    build = load_build()
    step_define(build, name, assume_yes=True)
    if simulate:
        step_simulate(build, name, jobs, prune=False)
        step_check(build, name)
    else:
        print(f"\nDalsi kroky: 2 (simulate) a 3 (check) pro kampan {name}, "
              f"nebo EvacSafe.bat simulate {name}")
    print(f"Pro trenink s ni upravte default_campaigns v {BUILD_YAML} "
          f"nebo zadejte sadu kampani rucne (napr. v7,{name}).")
    return name


def step_simulate(build: dict, name: str, jobs: int | None, prune: bool) -> None:
    raw, _ = campaign_paths(build, name)
    if not (raw / "scenarios.csv").is_file():
        raise SystemExit(f"{raw} nema scenarios.csv; nejdriv krok 1 (define).")
    if prune:
        # Deletes snapshots and .pfd of finished runs while the campaign
        # runs; in its own window so that it outlives nothing but the runner.
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen([sys.executable, str(CODE_DIR / "tools" / "prune_outputs.py"),
                          "--out-dir", str(raw)], cwd=REPO_ROOT, creationflags=flags)
        print("prune_outputs.py bezi ve vlastnim okne.")
    extra = ["--jobs", jobs] if jobs else []
    # The runner resumes: finished runs are skipped, so this step can be
    # started again after an interruption.
    run("2_simulate", name, "campaign_runner.py", "--out-dir", raw, *extra)


def step_check(build: dict, name: str) -> None:
    raw, processed = campaign_paths(build, name)
    code = run("3_check", name, "tools/check_campaign.py", "--out-dir", raw,
               ok_codes=(0, 1, CHECK_PENDING))
    if code == CHECK_PENDING:
        raise StepFailed("Nektere behy jeste nedobehly; dokoncete krok 2 (simulate).")
    run("3_check", name, "02_Dataset.py", "--campaign-dir", raw, "--out-dir", processed)
    print(f"\nHotovo. Pro prenos na jiny stroj: export {name}")


def filter_args(build: dict, names: list[str], keep_flagged: bool | None) -> list[str]:
    """Extra arguments that decide whether flagged scenarios are dropped.

    The filter needs to know the flagged scenarios of every campaign
    (filter_known). When it cannot, the scripts stop, on purpose;
    keep_flagged=True goes on without the filter (censored runs are still
    dropped), None asks.
    """
    if not build["scenario_filter"]["drop_flagged"]:
        return []
    missing = [n for n in names if not filter_known(build["campaigns"][n])]
    if keep_flagged:
        return ["--keep-flagged"]
    if not missing:
        return []
    print(f"Kampane {', '.join(missing)}: dataset vznikl bez vyrazeni vadnych scenaru "
          "(starsi 02_Dataset) a check_runs.csv tu neni. Bud znovu krok 3 na stroji "
          "se simulacemi a prenest slozku datasetu, nebo pokracovat bez filtru "
          "scenaru - zaseknute behy se vyradi i tak, ale scenar s nekolika vadnymi "
          "behy v datech zustane.")
    if keep_flagged is None and confirm("Pokracovat bez filtru scenaru?"):
        return ["--keep-flagged"]
    raise SystemExit("Zruseno (z prikazove radky: pridejte --keep-flagged).")


def filter_known(spec: dict) -> bool:
    """Can flagged scenarios of this campaign be told on this machine?

    Mirrors 03_Build_Training_Data.flagged_scenarios: check_runs.csv, or a
    dataset whose manifest says the filter was applied at extraction.
    """
    if not spec.get("check_runs"):
        return True
    if (REPO_ROOT / spec["check_runs"]).is_file():
        return True
    manifest = (REPO_ROOT / spec["dataset"]).parent / "dataset_manifest.yaml"
    if not manifest.is_file():
        return False
    data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    # Same rule string as 02_Dataset.FLAG_RULE: a dataset extracted under an
    # older rule lacks the scenarios that had only warnings, or does not mark
    # the locked runs.
    return bool(data.get("scenario_filter_applied")
                and data.get("scenario_filter_rule") == "status_not_ok_lock_per_run")


def step_analyse(build: dict, names: list[str], keep_flagged: bool | None = False) -> None:
    label, arg = tag_of(names), ",".join(names)
    extra = filter_args(build, names, keep_flagged)
    # check_dataset returns 1 on findings; the analysis is still wanted.
    run("4_analyse", label, "tools/check_dataset.py", "--campaigns", arg, *extra,
        ok_codes=(0, 1))
    run("4_analyse", label, "tools/eda_dataset.py", "--campaigns", arg, *extra)
    print(f"\nVystupy: {REPO_ROOT / '04_results' / 'check_dataset' / label}\n"
          f"         {REPO_ROOT / '04_results' / 'eda' / label}\n"
          f"Souhrn:  {REPO_ROOT / '04_results' / 'eda' / label / 'summary.md'}")


def step_train(build: dict, names: list[str], keep_flagged: bool | None = False) -> None:
    label = tag_of(names)
    extra = filter_args(build, names, keep_flagged)
    run("5_train", label, "03_Build_Training_Data.py", "--campaigns", ",".join(names),
        *extra)
    run("5_train", label, "04_Train_RSET.py", "--dataset", label)
    step_results(names)


def step_results(names: list[str]) -> None:
    last = latest_training(tag_of(names))
    if last is None:
        raise SystemExit(f"Pro sadu {tag_of(names)} neni zadny trenink; krok 5 (train).")
    run("6_results", tag_of(names), "08_Diagnostics.py", "--run", last)
    print(f"\nPosledni trenink sady {tag_of(names)}: {last}")
    print("Soubory: " + ", ".join(sorted(p.name for p in last.iterdir())))
    models = sorted((last / "models").glob("*.ubj")) if (last / "models").is_dir() else []
    if models:
        print(f"Modely ({last / 'models'}): " + ", ".join(p.name for p in models)
              + "\n  ke kazdemu .yaml se vstupy, metrikami a puvodem dat")
    print(f"Vyhodnoceni: {last / 'diagnostics' / 'report.md'}\n"
          "  (benchmark, grafy, kde model funguje a kde selhava)")


def step_export(build: dict, name: str) -> Path:
    raw, processed = campaign_paths(build, name)
    if not (processed / "unified_dataset.parquet").is_file():
        raise SystemExit(f"{processed} nema dataset; nejdriv krok 3 (check).")
    files = sorted(p for p in processed.iterdir() if p.is_file())
    files += [raw / f for f in CAMPAIGN_FILES if (raw / f).is_file()]
    TRANSFER_DIR.mkdir(parents=True, exist_ok=True)
    target = TRANSFER_DIR / f"{name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, path.relative_to(REPO_ROOT).as_posix())
    size = target.stat().st_size / 1e6
    print(f"\n{len(files)} souboru -> {target} ({size:.0f} MB)")
    print("Na druhem stroji ho ulozte kamkoli a spustte: import <cesta k zipu>")
    return target


def step_import(archive: Path, overwrite: bool | None = False) -> None:
    """Unpack an export; overwrite=None asks before replacing files."""
    if not archive.is_file():
        raise SystemExit(f"{archive} neexistuje.")
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        for n in names:
            parts = Path(n).parts
            if Path(n).is_absolute() or ".." in parts or parts[0] not in IMPORT_ROOTS:
                raise SystemExit(f"{archive}: {n} miri mimo {IMPORT_ROOTS}; "
                                 "tohle neni export z tohoto nastroje.")
        existing = [n for n in names if (REPO_ROOT / n).exists()]
        if existing and not overwrite:
            print(f"{len(existing)} z {len(names)} souboru uz na tomto stroji je, napr. "
                  f"{existing[0]}")
            if overwrite is False or not confirm("Prepsat je?"):
                raise SystemExit("Import zrusen, nic se nezmenilo "
                                 "(z prikazove radky: import <zip> --overwrite).")
        zf.extractall(REPO_ROOT)
    print(f"\n{len(names)} souboru rozbaleno do {REPO_ROOT}:")
    for folder in sorted({str(Path(n).parent) for n in names}):
        print(f"  {folder}")


# ----------------------------------------------------------------------
# Interactive menu
# ----------------------------------------------------------------------


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    return input(f"{prompt}{suffix}: ").strip() or default


def confirm(prompt: str) -> bool:
    return ask(f"{prompt} (a/n)", "n").lower() in ("a", "ano", "y")


def ask_campaign(build: dict) -> str:
    # Steps 1-3 and export work on one campaign, usually the newest one.
    return ask("Kampan", list(build["campaigns"])[-1])


def ask_campaigns(build: dict) -> list[str]:
    return ask("Kampane oddelene carkou", ",".join(build["default_campaigns"])).split(",")


def menu() -> int:
    while True:
        build = load_build()
        print_status(build)
        for key, _, title, note in STEPS:
            print(f"  {key}  {title}" + (f"   ({note})" if note else ""))
        print("  q  Konec\n")
        choice = ask("Volba").lower()
        if choice in ("q", ""):
            return 0
        try:
            if choice == "n":
                name, _ = next_campaign(build)
                n = ask(f"Pocet scenaru kampane {name}", str(NEW_SCENARIOS))
                go = confirm("Po vygenerovani hned spustit simulace a kontrolu (kroky 2-3)?")
                step_new(build, int(n), None, assume_yes=False, simulate=go)
            elif choice == "1":
                step_define(build, ask_campaign(build), assume_yes=False)
            elif choice == "2":
                name = ask_campaign(build)
                jobs = ask("Soubeznych behu (prazdne = vychozi runneru)")
                prune = confirm("Spustit i prubezne mazani velkych vystupu (prune_outputs)?")
                step_simulate(build, name, int(jobs) if jobs else None, prune)
            elif choice == "3":
                step_check(build, ask_campaign(build))
            elif choice == "4":
                step_analyse(build, ask_campaigns(build), keep_flagged=None)
            elif choice == "5":
                step_train(build, ask_campaigns(build), keep_flagged=None)
            elif choice == "6":
                step_results(ask_campaigns(build))
            elif choice == "e":
                step_export(build, ask_campaign(build))
            elif choice == "i":
                step_import(Path(ask("Cesta k zipu").strip('"')), overwrite=None)
            else:
                print(f"Neznama volba {choice!r}.")
                continue
        except (StepFailed, SystemExit) as exc:
            print(f"\nCHYBA: {exc}")
        except KeyboardInterrupt:
            print("\nPreruseno.")
        input("\nEnter pro navrat do menu...")


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        epilog="Bez argumentu se otevre menu.")
    sub = parser.add_subparsers(dest="step")
    sub.add_parser("status", help="co je na tomto stroji")
    p = sub.add_parser("new", help="nova standardni kampan (bez zamereni) + krok 1")
    p.add_argument("--scenarios", type=int, default=NEW_SCENARIOS,
                   help=f"pocet scenaru (vychozi {NEW_SCENARIOS})")
    p.add_argument("--seed", type=int, default=None,
                   help="vychozi: o 1 vyssi nez nejvyssi dosud pouzity")
    p.add_argument("--run", action="store_true",
                   help="hned navazat kroky 2 (simulate) a 3 (check)")
    p.add_argument("--jobs", type=int, default=None,
                   help="soubeznych behu pro --run")
    p.add_argument("--yes", action="store_true", help="neptat se na potvrzeni")
    p = sub.add_parser("define", help="krok 1")
    p.add_argument("campaign")
    p.add_argument("--yes", action="store_true", help="neptat se na potvrzeni")
    p = sub.add_parser("simulate", help="krok 2")
    p.add_argument("campaign")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--prune", action="store_true",
                   help="spustit vedle i tools/prune_outputs.py")
    for name, text in (("check", "krok 3"), ("export", "zip pro prenos")):
        sub.add_parser(name, help=text).add_argument("campaign")
    for name, text in (("analyse", "krok 4"), ("train", "krok 5"), ("results", "krok 6")):
        p = sub.add_parser(name, help=text)
        p.add_argument("campaigns", nargs="?", default=None,
                       help="napr. v3,v4; vychozi default_campaigns")
        if name != "results":
            p.add_argument("--keep-flagged", action="store_true",
                           help="nevyrazovat scenare oznacene check_campaign "
                                "(nutne, kdyz na stroji chybi check_runs.csv)")
    p = sub.add_parser("import", help="rozbalit zip z exportu")
    p.add_argument("archive", type=Path)
    p.add_argument("--overwrite", action="store_true",
                   help="prepsat soubory, ktere uz na tomto stroji jsou")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(REPO_ROOT)
    if args.step is None:
        return menu()
    build = load_build()
    names = None
    if args.step in ("analyse", "train", "results"):
        names = args.campaigns.split(",") if args.campaigns else build["default_campaigns"]
    try:
        if args.step == "status":
            print_status(build)
        elif args.step == "new":
            step_new(build, args.scenarios, args.seed, args.yes, args.run, args.jobs)
        elif args.step == "define":
            step_define(build, args.campaign, args.yes)
        elif args.step == "simulate":
            step_simulate(build, args.campaign, args.jobs, args.prune)
        elif args.step == "check":
            step_check(build, args.campaign)
        elif args.step == "export":
            step_export(build, args.campaign)
        elif args.step == "import":
            step_import(args.archive, args.overwrite)
        elif args.step == "analyse":
            step_analyse(build, names, args.keep_flagged)
        elif args.step == "train":
            step_train(build, names, args.keep_flagged)
        elif args.step == "results":
            step_results(names)
    except StepFailed as exc:
        print(f"\nCHYBA: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
