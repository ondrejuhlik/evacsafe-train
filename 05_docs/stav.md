# Stav projektu — kde navázat

Stav k **15. 10. 2026**. Tenhle soubor je jediné místo, kde je zapsané, co
právě běží a co je otevřené. Detaily *proč* jsou v commit messages a
v komentářích konfigurací — tady je jen orientace a další krok.

---

## Další krok

**XGBoost baseline na RSET a t(90 %) je hotový** — výsledky a jejich čtení
v [`baseline_xgb.md`](baseline_xgb.md). Na v2 (split podle skladby
soupravy): scénářová MAPE RSET 8,5 % v CV, 4,4 % na held-out formacích
8 a 16 vozů, kotva sama 17,6 %; release gates nesplněny. Slabé místo je
režim s frontami (rychlé varianty 15,5 %), který se zlepšuje s počtem
scénářů (v1+v2: 8,1 %). Proto:

1. dokončit kampaň v3 (běží na vzdáleném PC, viz níže), stáhnout výstupy,
   udělat kontrolu záseků a trénink zopakovat na v2+v3,
2. oversampling v `train_rset.yaml` vypnout, dokud nebudou prahy změřené —
   ve všech srovnáních škodí,
3. diagnostika t(90 %), který je horší než RSET.

Z předchozího kroku je hotové: rozsahy `LenWagon`, `WidthAisle`, `CountOcc`
podle modulů, `mc_floor_pct` 2,6 %, kotva `AnalyticalPreEvacMax`.

**Pro další kampaň (v4) je reakce rozhodnutá a nastavená, kampaň zatím
není vygenerovaná:** jediná lognormála `pa_prompt` truncovaná na
[p5; p95], seed 44 (viz níže).

---

## Co je hotové

| | stav |
|---|---|
| `01_Simulace.py` | generuje scénáře a Monte Carlo běhy, `--run` naváže simulace |
| `campaign_runner.py` | spouští běhy paralelně, resume, `runs.csv` |
| `02_Dataset.py` | extrakce do parquetů + kvantilové cíle křivky |
| `03_Build_Training_Data.py` | skládá kampaně, derivované features, filtry, prořezání, split podle soupravy → `03_data/03_training/<tag>` |
| `04_Train_RSET.py` | **jen XGBoost**; CV + held-out, metriky po variantách; MLP, LightGBM a promoce do `release/` chybí |
| `05_` až `09_` | **kostry končící na `NotImplementedError`** |

### Pre-evacuation time — režimy po kampaních

| kampaň | reakce | truncace | seed |
|---|---|---|---|
| v1 | konstantní, vlastní kalibrace modulů (μ 4,0, σ 0,7) | [5; 120] s | 42 |
| v2, v3 | 5 Lovregliových variant, váhy 3/3/3/1,5/1, jitter | [p0,1; p99,9], spodní mez ≥ 5 s | 42 / 43 |
| další (v4) | **jen `pa_prompt`** (μ 3,429, σ 0,248, medián 30,8 s), jitter zachován | **[p5; p95]** po jitteru: 17,0–24,8 / 38,3–56,1 s | 44 |

Truncaci řídí `truncate_quantiles` v `campaign.yaml`; ostatní varianty
mají váhu 0, ale zůstávají v souboru, protože z nich `03_Build` čte
dolní mez pro v2 a v3. Nové kampaně nesou `PreEvacMin` přímo
v manifestu. Seed 44 má 0 shodných scénářů s v1–v3, ověřeno.

### Kampaň v1 — hotová

`03_data/00_raw/scenarios`, dataset v `03_data/02_processed`.
100 scénářů × 30 běhů, 0 zaseknutých, 30 běhů na každý scénář,
RSET 232–3731 s. Pokrytí features: 49 v datasetu, 21 dopočítá `03_Build`,
12 chybí.

**Reakční doba je v ní konstantní** a to nastavení (μ=4,0, σ=0,7,
truncace [5; 120] s) není žádná z Lovregliových variant, ale vlastní
kalibrace modulů. Proto je v2 samostatná kampaň, ne doplněk — sloučit je
by znamenalo šest různě zdrojovaných režimů reakce.

Scénáře 2016 a 2051 byly přelosovány: měly exity podél soupravy a
zasekávaly lidi v čelním voze ve všech 30 bězích. Náhrada je slabší než
původní scénáře (viz commit), pokrytí 14–16 vozů kleslo z 21 na 19.

### Kampaň v2 — hotová

`03_data/00_raw/scenarios_v2`. Totéž plus **variabilní reakční doba** dle
Lovreglia (corrigendum), 5 variant s vahami 3/3/3/1,5/1 →
31/21/24/15/9 scénářů. Čas solveru 70 h, 3000 běhů, 0 zaseknutých.

První průchod měl 32 vadných běhů ve třech scénářích, nahrazeny 14. 9.:

- **2088** selhal 30/30 stejným mechanismem jako 2016 a 2051 v v1
  (zadní vůz `back_2`, oba exity podél soupravy, 10–16 osob uvízlo ve
  vlastním voze). Přelosován `--replace-scenarios 2088`; náhrada je
  třináctivozová (602 osob, opět exity podél, zadní zavřený) a prošla
  30/30. Pokrytí 14–16 vozů kleslo z 21 na 20 scénářů.
- **2013 r19** (4 osoby v uličce 0,53 m) a **2036 r27** (13 osob na holé
  lávce 60 m za soupravou) byly ojedinělé záseky řídicího algoritmu,
  1 z 30. Přelosovány jen tyto běhy: `--replace-runs 2013:r19,2036:r27`,
  nové RSET leží uvnitř rozptylu scénáře.

Staré výstupy jsou odložené v `scenarios_v2/_replaced/`, mimo glob
runneru i datasetu, a co, kdy a s jakým seedem se nahradilo, je
v `scenarios_v2/replacements.csv`. Kontrola po kampani: `NotCompleted`
musí být přesně 2 × počet vozů `oospo` v soupravě.

Ze sedmi zbylých scénářů s exity podél soupravy neselhal žádný — mez
záseku není z geometrie předvídatelná, kontrola po každé kampani je
proto povinná.

### Kampaň v3 — běží na vzdáleném PC

`03_data/00_raw/scenarios_v3`, seed 43, 400 scénářů × 30 běhů = 12 000.
Stejný režim reakce jako v2 (5 variant, 100/121/101/43/35 scénářů),
0 shodných scénářů s v1 a v2. 88 scénářů se 14–16 vozy (v2: 20),
51 held-out (8 a 16 vozů), 28 s exity podél soupravy (v2: 8) — kontrola
záseků bude o to důležitější.

Spuštěna **5. 10. 12:15** na vzdáleném PC (RustDesk + VPN) v
`E:\SURROGATE_TRAIN`, kód z bundlu `d23b3e3`, `--jobs 16`, log
`04_results\campaign_v3.log`. Zkouška na scénáři 2000 prošla (RSET
671–803 s, `nedok` 4 = 2 × 2 vozy `oospo`, 59–91 s na běh). Odhad
19–23 h. **Doběhnutí a výsledek zatím nejsou ověřené.**

Na disku E bylo jen 517 GB volných proti ~1,8 TB, které by kampaň
zabrala. Vedle runneru proto běží ruční úklid v PowerShellu: u hotových
běhů maže `*.snapshot` a `*.pfd` (~150 z ~165 MB na běh), `.pfd` nechává
jen u 28 scénářů s exity podél kvůli forenznímu rozboru záseků. Dataset
ani kontrola záseků je nečtou.

Postup po doběhnutí:

1. kontrola `NotCompleted` = 2 × počet vozů `oospo`, vadné běhy přelosovat
   **lokálně** (`--replace-runs` / `--replace-scenarios`) a poslat zpět,
2. stáhnout jen `*.txt` a `*.csv` (`robocopy … *.txt *.csv /S /Z`,
   ~240 GB) do `03_data/00_raw/scenarios_v3`,
3. `02_Dataset.py --campaign-dir 03_data/00_raw/scenarios_v3 --out-dir
   03_data/02_processed_v3`, doplnit v3 do `build_training.yaml`.

---

## Otevřené věci

**Velké:**

- Přesnost v režimu s frontami (rychlé varianty reakce) — viz
  `baseline_xgb.md`. Měřítkem je, jak se zlepší s kampaní v3.
- Chyba při inferenci: baseline dostává realizované statistiky běhu
  (`PreEvacmax`, `WSmin`, `DistWSmin`). Pro uživatele se musí nasamplovat,
  takže skutečná chyba bude vyšší než změřená — změřit.

**Menší:**

- `inject_profiles` se v kampani nevolá, takže široké profily
  (`Carrying_child`, `Crunches`) se nedistribuují a `RatioCarrying` je
  nula. Apertury na ně už připravené jsou (všech osm modulů 53,0 cm).
- Šestnáctivozová souprava je modelovaná jako jeden průchozí vlak
  s výbavou dvou jednotek. Reálné spojené jednotky průchozí nejsou a
  assembler `celo` bez předního rozhraní navařit neumí — věrná dvojitá
  trakce je samostatná úloha.
- 12 features zůstává nezměřitelných z exportů (vestibul není samostatný
  room, výškové údaje nejsou vlastnost navmeshe) nebo jsou režimové
  konstanty (`EgressMode`, `PlatformHeight`).
- Ruční úklid disku pro vzdálené PC (výše) žije jen jako skript
  v PowerShellu mimo repozitář; pokud se osvědčí, převést do
  `01_code/tools/`.
- `--dry-run` v `01_Simulace.py` přesto zapíše `scenarios.csv` do
  výstupní složky, i když slibuje, že nic nezapíše.
- `RatioChildren` je u 3 scénářů v2 (90 běhů) pod deklarovanou mezí
  0,10 — realizovaný podíl po celočíselném rozdělení osob, ne chyba
  návrhu. Rozhodnout, zda mez v YAML rozšířit, nebo podíl v generátoru
  hlídat.
- Prostředí (base anaconda, 13. 10.): numpy 2.1.3 a pandas 2.2.3, tedy
  **ne** verze deklarované v `environment.yml` (1.26.4 / 3.0.3). Povýšeny
  `numexpr`, `bottleneck` a `scikit-learn` (1.5.1 byl binárně
  nekompatibilní s numpy 2), nainstalován `xgboost` 3.4.1.

---

## Čekající rozhodnutí

Obojí čeká na podklad, který v repu není, a **záměrně tam není vymyšlené
číslo** (CLAUDE.md, pravidlo 3):

- **Tabulka 2 publikace** — složení populace. Reference je zatím mix
  `as_exported`, tedy skladba, kterou nesou moduly (Child 24,9 %,
  Adult 47,4 %, Senior 27,2 %). Až bude tabulka k ruce, patří do
  `campaign.yaml` jako další pojmenovaný mix.
- **`min_diameter` širokých profilů** — 0,47 m je odvozené
  z antropometrie; při apertuře 53,0 cm to vychází na podíl 0,887, kde
  měření prošlo, takže konflikt je vyřešený. Rozhodnutí bude potřeba až
  se profily začnou distribuovat.

---

## Kde hledat odůvodnění

Tenhle soubor záměrně nekopíruje důvody. Když potřebuješ vědět *proč*:

- **commit messages** — každá netriviální změna nese, co se měřilo a co
  z toho vyšlo, včetně vyvrácených hypotéz,
- **`config/campaign.yaml`** — skladba soupravy, obsazenost, populace,
  reakční doba, vždy s citací a s tím, co je návrh experimentu a ne
  normativní hodnota,
- **`config/features_train.yaml`** — features, rozsahy, cíle, šumová
  podlaha pro RSET,
- **`config/occupant_profiles.yaml`** — profily, rychlosti, šířky ramen,
  zdržení na rampě,
- **`05_docs/exit_delay.md`** — zdržení při sestupu, kalibrace proti
  Najmanové.
