# Stav projektu — kde navázat

Stav k **22. 11. 2026**. Tenhle soubor je jediné místo, kde je zapsané, co
právě běží a co je otevřené. Detaily *proč* jsou v commit messages a
v komentářích konfigurací — tady je jen orientace a další krok.

---

## Další krok

**Spustit zaměřenou kampaň v8** (nakonfigurovaná 22. 11.) přes
`EvacSafe.bat`, krok 1 a pak 2:
- 200 scénářů × 15 běhů, seed 48, `focus: v8_fronta_uzka_lavka`
  (`campaign.yaml`): lávka 0,80–0,95 m, obsazenost 0,80–1,00, 11–16 vozů,
- míří na slabé místo modelu v7: fronta na lávce přes 318 s při lávce
  do 0,937 m (25 scénářů, průměrná chyba 8,0 %, 32 % podhodnoceno o víc
  než 10 %). Ve v7 leží v tomto rozsahu 59 % scénářů ve slabém místě,
  v celé v7 jen 6 %,
- `default_campaigns: [v7, v8]`; menu u kroků 1–3 nabízí v8, kroky 4–6
  do jejího zpracování skončí chybou (samotná v7 jde přes
  `--campaigns v7`),
- výpočet zhruba 280 h čistého času (běhy v tomto rozsahu mají ve v7
  medián 244 s), tedy asi 2,5–3,3 dne podle počtu souběžných běhů,
- v8 není reprezentativní, trénuje se jen spolu s v7.

**Model na v7** (`04_results/train_rset/v7_20261122_145346/`, 400 scénářů):
RSET v křížové validaci MAPE 3,75 % (v3+v4: 5,03 %), R² 0,969, MAE 27,5 s,
na držených soupravách MAPE 3,71 %. Splněny podmínky MAPE ≤ 4 %
a podhodnocení ≤ 5 %, R² ≥ 0,97 chybí o 0,0006. TimeQ90 MAPE 4,83 %.
Šum simulace (medián chyby průměru 11,9 s) je 2,3× pod chybou modelu.

**Generování kampaní znovu opraveným generátorem.** Ve všech kampaních
v1–v5 se lidé na lávce otáčeli, potkávali čelem a zasekávali (oddíl
*Lávka* níže), v6 zasekávala zadní vůz. Do tréninku nepatří. **v7 je první
kampaň bez artefaktů:** 6000 běhů ze 400 scénářů, 0 uvízlých, 10 odlehlých
běhů (0,17 %; nenahrazeny, zůstaly v datech).

**v7 nahrazuje v6.** v6 (stejný seed i scénáře) běžela s `goto room` jen
do vlastního vozu. Zadní vůz `back_1` má ale jediný výstupní prostor až
na konci a v 0,49 % jeho běhů se v něm dav zasekl. Oprava
`vestibule_neighbour_gap: 5.0` (`train_modules.yaml`) přidá
jednodveřovému vozu výstupní prostor souseda u přechodu. Ověřeno
spárovaným testem `scenarios_test_lavka_H`: Pathfinder je deterministický,
všech 6 zaseknutí zmizelo a RSET se ve scénáři 2010 zvýšil o 2 %, protože
se sdílejí dveře sousedních vozů. Hotové běhy v6 zůstávají jako spárované
srovnání, do tréninku nepatří.

**15 běhů místo 30:** v7 změřila směrodatnou chybu průměru RSET scénáře
v mediánu 1,86 % (p90 2,97 %). v3 a v4 měly při 30 bězích 1,5–1,6 %.
Původní odhad ze scénáře 2031 (0,4–0,8 %) byl příliš optimistický, protože
u malých scénářů rozhoduje nejpomalejší jednotlivec. `mc_floor_pct` ve
`features_train.yaml` je stále 2,6 % (v2, 30 běhů) a čeká na přepsání na
hodnotu z v7 (TODO). Scénáře s vysokou chybou průměru lze doplnit běhy
16–30 beze změny hotových.

Postup po v8:
1. Zkontrolovat a zpracovat (krok 3). Zvážit nahrazení odlehlých běhů v7
   a v8 přes `--replace-runs`, kontrola je jen hlásí a v datech zůstávají.
2. Trénink na v7+v8 (krok 5) a diagnostika (krok 6): změnila se chyba ve
   slabém místě a dotáhlo se R² přes 0,97?

Předchozí stav ML části: XGBoost baseline na RSET a t(90 %)
([`baseline_xgb.md`](baseline_xgb.md)), trénink na v3+v4 (11. a 16. 11.,
`04_results/train_rset/`). Diagnostika v3+v4 ukázala podhodnocení dlouhých
evakuací s frontou na lávce. Proto vznikla zaměřená kampaň v5 a při jejím
rozboru se našly artefakty lávky.

---

## Lávka — oprava generátoru (18. 11.)

Všechno je v `train_assembly.py` a `config/train_modules.yaml`. Každá
změna je ověřená spárovanými testy v `03_data/00_raw/scenarios_test_lavka*`:
stejné osoby i semínka, mění se jen jedna věc.

| artefakt | příčina | oprava |
|---|---|---|
| zazděné nástupní dveře (v5/2004) | bod exitu na protější hraně rozdělil aperturu dveří | každá hrana lávky má vlastní řetězec bodů; integritní kontrola hlídá apertury po hranách |
| otáčení na lávce (v5/2031: 108 změn exitu za 10 běhů) | lávka je jedna místnost s oběma exity, volba se přehodnocuje každou sekundu podle front | ve výstupním prostoru přepnutí na profil `<profil>_lavka` (preference dveří 100 %, váha fronty 0) |
| čelní střety a zaseknutí trojic (až 2500 s) | protiběžné proudy na lávce pro jednu osobu | totéž: k bližšímu exitu, proudy se od středu rozcházejí |
| plížení u dveří s volnou lávkou (osoby 618, 472) | protáhlé trojúhelníky sítě (až 1005 m) | síť lávky s úseky 1 m (`max_segment`) |
| chůze vlakem až 92 m od vlastního exitu | `goto room` mířil na všech 20 výstupních prostorů vlaku | `goto room` jen do výstupních prostorů vlastního vozu |
| lávka 0,70–0,80 m (zaseknutí ≥ 120 s ve 24–32 % běhů v2 pod 0,90 m) | mez neodpovídala normě | `WidthWalkway` od 0,80 m podle TSI SRT čl. 4.2.1.6 |

Výsledek na 0,80 m, scénář 9181 (konečné nastavení), 10 běhů:
- 0 změn exitu, 0 čelních střetů, 0 plížení u dveří,
- zaseknutí dvou osob vedle sebe celkem 65 s, nejdelší 23 s,
- RSET 1085–1124 s bez odlehlých běhů (v5/2031: 1202–2492 s).

**Vyvrácené a zamítnuté:**
- Hrubší síť: úseky 3 m zrychlí výpočet o 44 %, ale zaseknutí vedle sebe
  přibude 17× a vrátí se plížení u dveří.
- Srovnání uzlů obou hran lávky nepomohlo a z generátoru vypadlo.
- Hypotéza „síť za plížení nemůže“ (podle zaseknutí trojice na jemné síti)
  byla chybná, trojice měla jiný mechanismus.

**Cena a předpoklady:**
- Na lávce jde každý k bližšímu exitu a exity si zátěž nerozdělí. Ve
  scénáři 2031 vede ke vzdálenějšímu exitu 390 proti 347 osobám a jedna
  větev končí asi o 145 s později. Vyvážení nejde mít bez protisměru;
  jako předpoklad je to zapsané v `train_modules.yaml`.
- Síť 1 m ve frontách mírně kličkuje: o 20 % víc výkyvů ≥ 5 cm než síť
  3 m a o 2 % delší chůze. RSET se nemění.
- Síť se zjemňuje jen mezi exity (`refine_pad: 20`). Za exity
  v 50 bězích nevstoupil nikdo; výpočet je díky tomu o 14 % kratší.
- Lidé nemohou použít dveře sousedního vozu. Ve 2031 má 124 ze 738 osob
  bližší dveře v sousedním voze, nejvýš o 17 m.

---

## Co je hotové

| | stav |
|---|---|
| `train_assembly.py` | skládá soupravu z modulů vozů a generuje lávku; od 18. 11. s opravami lávky (viz výše) |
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
| v2 | 5 Lovregliových variant, váhy 3/3/3/1,5/1, jitter | [p0,1; p99,9], spodní mez ≥ 5 s | 42 |
| v3 | **jen `pa_prompt`** (μ 3,429, σ 0,248, medián 30,8 s), jitter zachován | **[p5; p95]** po jitteru: 17,0–24,8 / 38,3–56,1 s | 44 |
| v4 | jako v3 | jako v3 | 45 |
| v5 | jako v3, zaměřená kampaň (`focus: v5_fronty`) | jako v3 | 46 |

Truncaci řídí `truncate_quantiles` v `campaign.yaml`; ostatní varianty
mají váhu 0, ale zůstávají v souboru, protože z nich `03_Build` čte
dolní mez pro v2. Od v3 nese `PreEvacMin` přímo manifest.

Původní v3 (seed 43, pět variant, vygenerovaná 2. 10.) je **zahozená**:
lokálně odložená v `03_data/00_raw/_retired/scenarios_v3_seed43_5variant`,
na vzdáleném PC z ní mohla být od 5. 10. spočítaná část běhů.
Do tréninku nepatří.

> **Kampaně v1–v5 jsou nahrazené.** Vznikly generátorem s artefakty lávky
> (oddíl *Lávka* výše) a vygenerují se znovu. Popisy níže zůstávají jako
> historie a kvůli postupům (náhrady běhů, vzdálené PC, úklid výstupů).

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

### Kampaně v3, v4 a v5 — doběhlé

v3 (400 scénářů, seed 44) a v4 (seed 45) jsou zpracované
v `03_data/02_processed_v3` a `_v4` a byl na nich trénink
(`default_campaigns: [v3, v4]` v `build_training.yaml`). v5 (200 scénářů,
seed 46) je zaměřená na úzkou lávku, vysoké obsazení, 9+ vozů a převahu
seniorů. Surová data jsou v `03_data/00_raw/scenarios_v5`, zpracovaná
není. Při jejím rozboru se našly artefakty lávky.

Původní příprava v3 na vzdálené PC (z 15. 10.) zůstává jako postup:

`03_data/00_raw/scenarios_v3`, seed 44, 400 scénářů × 30 běhů = 12 000,
vygenerováno 15. 10. (log `04_results/gen_v3_pa_prompt.log`, 0 chyb).
Reakce jen `pa_prompt`: medián 26,6–35,8 s, truncace 17,0–24,6 /
38,6–55,5 s, u všech 400 scénářů rovná [p5; p95] po jitteru.
0 shodných scénářů s v1, v2 i zahozenou v3. 86 scénářů se 14–16 vozy
(v2: 20), 56 held-out (8 a 16 vozů), 31 s exity podél soupravy (v2: 8)
— kontrola záseků bude o to důležitější.

Poběží na vzdáleném PC (RustDesk + VPN) v `E:\SURROGATE_TRAIN`. Runner
je beze změny od `d23b3e3`, který tam leží; měnit se musí jen složka
scénářů (`scenarios_v3.zip`). Zkouška solveru na tom stroji prošla
5. 10. (59–91 s na běh při `--jobs 2`), kampaň s `--jobs 16`.

Na disku E bylo jen 517 GB volných proti ~1,8 TB, které by kampaň
zabrala. Vedle runneru proto běží `tools/prune_outputs.py`: každých
30 min u hotových běhů maže `*.snapshot` a `*.pfd` (~150 z ~165 MB na
běh), u zaseknutých běhů `.pfd` nechává kvůli forenznímu rozboru,
a skončí sám, když žádný běh nečeká. Dataset ani kontrola je nečtou.

Postup po doběhnutí:

1. `tools/check_campaign.py --out-dir …` — stavy běhů (ok / stuck /
   max_time / no_outputs / failed), zásek rozhoduje stejně jako
   `02_Dataset.py`, varuje při parkovaných ≠ 2 × `oospo`. Navržené
   náhrady (`--replace-runs` / `--replace-scenarios`) přelosovat
   **lokálně** a poslat zpět,
2. stáhnout jen `*.txt` a `*.csv` (`robocopy … *.txt *.csv /S /Z`,
   ~240 GB) do `03_data/00_raw/scenarios_v3`,
3. `02_Dataset.py --campaign-dir 03_data/00_raw/scenarios_v3 --out-dir
   03_data/02_processed_v3`, doplnit v3 do `build_training.yaml`.

---

## Otevřené věci

**Velké:**

- Přesnost v režimu s frontami — viz `baseline_xgb.md` a diagnostika
  v3+v4. Měřit se bude znovu na nových kampaních bez artefaktů lávky.
- Chyba při inferenci: baseline dostává realizované statistiky běhu
  (`PreEvacmax`, `WSmin`, `DistWSmin`). Pro uživatele se musí nasamplovat,
  takže skutečná chyba bude vyšší než změřená — změřit.

- **Kontrola artefaktů lávky po kampani není v repu.** Metriky z testů
  lávky existují jen jako jednorázové skripty: změny exitu, čelní
  střety, plížení s volnou lávkou, zaseknutí vedle sebe, chůze vlakem od
  exitu. Čtou trajektorie z `.pfd`, jejichž formát je odvozený
  zpětně. Patří do `tools/check_campaign.py`, prahy do
  `data_validation.py`. Pozor: `prune_outputs.py` maže `.pfd`
  u hotových běhů, takže kontrola musí proběhnout dřív.

**Menší:**

- Lávka: zbytková zaseknutí dvou osob vedle sebe jsou na síti 1 m
  vzácná, ale nenulová (nejvýš 27 s ve 40 bězích). Nevysvětlené zůstává,
  proč stará síť ve v5 kličkovala 2× méně než nové sítě při stejné šířce.
- `WidthWalkway`: ČSN 73 7508 zatím není ověřená (TODO u zdroje).
- `02_model/ICE3neo/ICE3neo_standard_2/ICE3neo_standard_2/` je ruční
  export z GUI s `change_profile`. Katalog ho nečte a generátor teď
  přepnutí profilu dělá sám, takže je to jen podklad.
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
- **`config/train_modules.yaml`** — lávka: síť, volba exitu na lávce,
  měřené výsledky testů,
- **`05_docs/exit_delay.md`** — zdržení při sestupu, kalibrace proti
  Najmanové.
