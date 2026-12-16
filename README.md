# EvacSafe Train — surogační model evakuace železniční soupravy

Tréninkové prostředí pro surogační ML model, který v milisekundách predikuje
výstupy mikroskopické simulace evakuace (Pathfinder) místo samotné simulace.
Trénink na syntetických datech z hromadně generovaných simulací.

Toto je **vlaková** varianta. Tunelová varianta je hotová a publikovaná —
*Safety Science* 203 (2026) 107348 (50 910 runů / 1 697 scénářů /
23 vstupních proměnných / XGBoost / speedup ~5·10⁴ vs. Pathfinder) — a leží
v [`00_publikace/`](00_publikace/) jako referenční archiv. Prostředí je nové
(jiná geometrie, jiný feature set), architektura pipeline stejná.

**Aktuální stav a další krok: [`05_docs/stav.md`](05_docs/stav.md).**

Zadání a věcná pravidla přenesená z tunelového projektu: [`CONTEXT.md`](CONTEXT.md).
Konvence pro práci v repozitáři: [`CLAUDE.md`](CLAUDE.md).

---

## Cílové výstupy modelu (MVP)

Celkový čas evakuace (RSET) · evakuační křivka v čase · rozložení osob na
jednotlivé východy/dveře · lokalizace front · vliv obsazenosti · worst-case
scénář · tabulkové srovnání scénářů · export.

## Čtyři režimy evakuace

Souprava se neevakuuje jedním způsobem, a ty způsoby se fyzikálně liší
(výškový rozdíl, šířka cíle, navazná trasa). Feature `EgressMode` má proto
čtyři úrovně:

| Úroveň | Význam |
|---|---|
| `walkway_to_station` | skrze evakuační lávku do stanice |
| `train_exterior_only` | pouze ven z vlaku (do prostoru tunelu / kolejiště) |
| `adjacent_wagon` | do jiného vagonu |
| `direct_to_station` | přímo do stanice (souprava u nástupiště) |

Nahrazuje tunelovou binární `Entrance` (portál blokován / dostupný).

---

## Instalace

```bash
conda env create -f environment.yml
conda activate evacsafe-train
```

Fallback: `pip install -r requirements.txt`.

Verze jádra (`numpy`, `pandas`, `pyarrow`, …) jsou zafixované (`==`) —
reprodukovatelnost je u tohoto projektu součástí obhajitelnosti výsledku.
ML balíčky (`torch`, `xgboost`, `lightgbm`, `shap`, `optuna`) mají zatím
minimální verzi (`>=`), protože na stroji ještě nejsou; zafixovat po první
úspěšné instalaci.

> **Pozor na `pandas` 3.x.** Prostředí staví na `pandas==3.0.3`, zatímco
> referenční tunelový kód v `00_publikace/code` byl psán pro 2.x. Při
> přenosu parsovací logiky hlídat copy-on-write, výstupy `.apply`/`.groupby`
> a dtype inference v `read_csv`. Referenční kód neupravovat — je to archiv.

---

## Spuštění pipeline

### Nová kampaň bez úprav souborů

Standardní (reprezentativní) kampaň, tedy bez zaměření (`focus: null`),
se zakládá jedním příkazem. Nic se ručně neupravuje:

```bat
EvacSafe.bat new                          :: další vN, 400 scénářů, nový seed, jen krok 1
EvacSafe.bat new --scenarios 600 --run    :: rovnou i simulace a kontrola (kroky 2-3)
EvacSafe.bat simulate v9                  :: krok 2 později / po přerušení
EvacSafe.bat check v9                     :: krok 3
```

V menu (dvojklik na `EvacSafe.bat`) je to volba `n`. Příkaz:

- vezme další volné jméno (`v9`, `v10` …) a seed o 1 vyšší než dosud nejvyšší,
- zapíše do složky kampaně `03_data/00_raw/scenarios_vN/campaign.yaml`, tedy
  kopii `config/campaign.yaml` se změněným seedem a počtem scénářů a
  s `focus: null`. Sdílený `config/campaign.yaml` zůstane beze změny a krok
  `define` pro tuto kampaň čte její kopii,
- připíše kampaň do `campaigns` v `config/build_training.yaml`,
- vygeneruje scénáře (krok 1).

Menu u kroků 1–3 a exportu nabízí jako výchozí nejnovější kampaň. Ruční
zásah zbývá jen pro trénink: kampaň přidat do `default_campaigns`, nebo
sadu zadat při spuštění (`EvacSafe.bat train v7,v9`). Zaměřená kampaň
(oversampling podoblasti) se dál nastavuje ručně: blok `focus`
v `config/campaign.yaml`, položka v `build_training.yaml`, pak `define`.

### Jednotlivé skripty

Skripty se spouští v pořadí. Všechny přijímají `--help`, `--log-level`,
`--log-file`, `--seed` a `--dry-run`.

```bash
cd 01_code

python 01_Simulace.py --n-scenarios 1000 --n-runs 30   # generování scénářů
python 02_Dataset.py                                    # parsování → parquet + manifest
python 03_Build_Training_Data.py                        # features, filtry, split
python 04_Train_RSET.py --models mlp,xgboost,lightgbm   # skalární RSET
python 05_Train_EvacCurve.py                            # evakuační křivka
python 06_Train_ExitProp.py                             # rozložení na východy
python 08_Diagnostics.py --model <release-name>          # metriky, verdikt
python 09_SHAP_from_pretrained.py --model <release-name> # interpretabilita
```

Predikce nad konfigurací konkrétního objektu:

```bash
python 07_Inference.py --model 02_model/release/rset-mlp-v0.1.pth \
                       --input <konfigurace_zakaznika.yaml>
```

> **Stav: skeletony.** Skripty `01_`–`09_` mají docstringy, CLI a osnovu
> kroků, ale zatím **žádnou implementační logiku** — struktura má být
> schválena dřív, než se do ní píše (`CONTEXT.md` 7.7). Spuštění skončí
> `NotImplementedError`. Funkční už jsou `data_validation.py`,
> `logging_setup.py` a `tools/register_model.py`.

---

## Struktura a co se verzuje

```
SURROGATE_TRAIN/
├─ 00_publikace/         # referenční archiv tunelové varianty
│  ├─ code/              # VERZOVÁNO (9 skriptů)
│  ├─ data/              # ignorováno (27 MB xlsx)
│  └─ paper/             # ignorováno (6 MB PDF)
├─ 01_code/              # VERZOVÁNO
│  ├─ data_validation.py         # centrální validace — jediný zdroj prahů
│  ├─ logging_setup.py           # jednotné logování + CLI
│  ├─ 01_…09_*.py                # pipeline
│  ├─ config/                    # paths / features_train / train_rset
│  └─ tools/register_model.py    # manifest + volitelný auto-commit
├─ 02_model/
│  ├─ release/           # VERZOVÁNO — *.pth, *.ubj, *.txt, *.json, *.yaml
│  └─ checkpoints/       # ignorováno — průběžné epochy, optuna trials
├─ 03_data/              # ignorováno — Pathfinder výstupy, parquet, xlsx
├─ 04_results/           # ignorováno — obrázky, tabulky, reporty
├─ 05_docs/              # VERZOVÁNO — *.md
└─ 99_scratch/           # ignorováno
```

`.gitignore` je **whitelist** (ignoruj vše, pak explicitně povol). U tohoto
typu projektu je to jediný bezpečný přístup — Pathfinder generuje tisíce
souborů s nepředvídatelnými příponami a blacklist by dřív nebo později
propustil data.

Prázdné ignorované složky drží `.gitkeep`, přidaný jednorázově přes
`git add -f`. Sledovaný soubor už `.gitignore` nepodléhá, takže struktura
přežije `clone`, zatímco nové soubory v těch složkách zůstávají ignorované.

---

## Verzování modelů

`.gitignore` sám jen *dovolí* `.pth` sledovat. Aby bylo verzování dohledatelné:

1. **Manifest u každého modelu.** `tools/register_model.py` zapíše vedle
   `.pth` soubor `<model>.yaml`: timestamp, git commit kódu (+ příznak
   `dirty`), SHA-256 datasetu, seed, hyperparametry, feature order, metriky
   na held-out foldu a rozsahy validity vstupů. Bez manifestu je verzovaný
   `.pth` neinterpretovatelný artefakt, proto je tento skript jediná
   sankcionovaná cesta do `release/`.
2. **Prahové metriky.** Promoce z `checkpoints/` do `release/` proběhne jen
   při splnění `release_gates` v `config/train_rset.yaml`.
3. **Auto-commit je opt-in** (`--autocommit`), nikdy default.
4. **Tagy** místo hledání v historii: `git tag model/rset-v0.3`.
5. **Git LFS nezavádět preventivně.** Registrace varuje, až když některý
   `.pth` překročí ~50 MB nebo `release/` přesáhne ~20 verzí.

Release jsou **immutable** — stejné jméno podruhé skript odmítne, dokud
nedostane `--force`.

```bash
python 01_code/tools/register_model.py \
    --checkpoint 02_model/checkpoints/rset_mlp_e187.pth \
    --name rset-mlp-v0.1 \
    --metrics '{"r2": 0.981, "mae": 9.4, "mape": 3.1}' \
    --gates 01_code/config/train_rset.yaml \
    --hyperparams 01_code/config/train_rset.yaml \
    --dataset 03_data/02_processed/unified_dataset.parquet \
    --features feature_order.json --seed 42 \
    --autocommit --tag model/rset-v0.1
```

---

## Provenience trénovacích dat — tvrdé pravidlo

Podklady zákazníka (Správa železnic) vstupují **do held-out validace a do
konfigurace pilotu. Nikdy do tréninku.** Váhy se nikdy nefinetunují na
konkrétní geometrii zákazníka.

Důsledky, které jsou zadrátované do kódu, ne jen do dokumentace:

- prodávaný artefakt je **generická váhová sada** (`02_model/release/*.pth`),
- geometrie konkrétního objektu je **vstupní konfigurační soubor**
  validovaný proti `MODEL_VALIDITY_RANGES` — žádné hard-coded rozměry
  v modelu,
- rozsahy parametrů datasetu se odvozují z **normy a veřejných datasheetů**,
  ne ze zákaznického CAD.

Normativní kotvy: TSI LOC&PAS (EU 1302/2014), TSI SRT (EU 1303/2014),
TSI PRM (EU 1300/2014), TSI INF, ČSN 73 7508, veřejné datasheety Siemens
Viaggio Comfort. Behaviorální vstupy: Fruin, Predtechenskii & Milinskii,
SFPE Handbook, PD 7974-6, Ronchi et al.

Každý rozsah v `config/features_train.yaml` nese pole `source` s citací —
`data_validation.validity_domain_table()` z toho vyrobí tabulku provenience
pro model card i pro článek.

---

## Feature set

`config/features_train.yaml` — **68 kandidátních features** v sedmi
skupinách, plus 27 tunelových features s doloženým důvodem, proč vypadly
(`dropped_from_tunnel`).

Sada je záměrně široká. **Prořezávání (korelační analýza) patří do
`03_Build_Training_Data.py`, ne do návrhu** — v tunelovém projektu zbylo
z 32 raw sloupců po prořezání 23 finálních.

Fyzikální kotva odstraňuje „black-box" námitku v safety aplikaci:

```
AnalyticalRSETWalk = PreEvacmax + DistWSmin / WSmin           # tunelová podoba
AnalyticalRSET     = PreEvacmax + DistWSmin / WSmin
                     + max(QueueTimeDoor, QueueTimeAisle)
                     + EgressStepTime                          # vlaková podoba
```

Tunelová podoba je zachována beze změny pro srovnatelnost mezi prostředími,
ale u soupravy sama nestačí: neobsahuje frontový člen, a kongesce je zde
dominantní režim. `max()` místo součtu je záměr — hrdla se v čase překrývají,
váže to užší; sčítání by systematicky nadhodnocovalo.

---

## Kritická rozhodnutí přenesená z tunelu

Neměnit bez měřeného důvodu:

- **Hard filtr `WSmin ≥ 0,3 m/s`** — pod touto hranicí je chůze fyzikálně
  nerealistická. Prahy žijí výhradně v `data_validation.py`.
- **`GroupKFold` by `Scenario`** — nikdy náhodný split, jinak leakage mezi
  30 runy téhož scénáře.
- **Row-per-exit** pro rozložení na východy (jeden řádek = jedny dveře), ne
  fixed-slot multi-output: žádný slot-ordering bias, žádná sparsity
  z paddingu, a generalizace na soupravu s jiným počtem dveří.
- **Per-run predikce + agregace na scénář** (Approach B) překonává přímou
  per-scenario predikci.
- **Vzdálenosti počítat jen k použitelným dveřím.** Tunelová obdoba téhle
  chyby kontaminovala ~67 % řádků, než ji `features.py` v5 vyřešila přes
  `usable_exits()`.
- **Známý failure mode:** extrémně kongescované scénáře. V tunelu 0,5 % dat
  při MAE 57 s, převažují **podhodnocení** — což je nebezpečný směr, proto
  `08_Diagnostics.py` reportuje residuály znaménkově. U soupravy bude
  kongesce dominantní režim, proto je stratifikovaný oversampling
  naplánovaný hned, ne jako pozdější oprava.
- **YAML manifest datasetu** generuje `02_Dataset.py` automaticky.
- **RNG:** MT19937 pro parametrické variáty, PCG64 pro rozmístění východů;
  seed vždy logovat.

---

## Otevřené otázky

- **Rozsah filtru `WSmin`:** `CONTEXT.md` 5.2 ho popisuje řádkově (3,36 %
  řádků), publikovaný kód ho aplikuje scénářově
  (`Konvergence_obecna_TUNEL.py:13`). Rozdíl není kosmetický — na testovacích
  datech odstranil scénářový rozsah 33 % řádků proti 8 % u řádkového.
  Default je zatím `scenario` (shoda s kódem, který vyrobil publikovaný
  výsledek), přepínač `WS_MIN_POLICY` v `data_validation.py`.
- **`EgressMode`: jeden model, nebo čtyři?** Čtyři režimy se chovají
  fyzikálně odlišně; jeden model je může zprůměrovat. Rozhodnout po první
  diagnostice.
- **Remote:** repozitář je zatím jen lokální. Obsahuje komerčně citlivý
  model → default privátní.
- **Umístění Pathfinder výstupů** pro soupravy (lokální vs. síťový disk) —
  určí `config/paths.yaml`, zatím relativní cesty.
