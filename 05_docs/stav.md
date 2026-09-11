# Stav projektu — kde navázat

Stav k **11. 9. 2026**. Tenhle soubor je jediné místo, kde je zapsané, co
právě běží a co je otevřené. Detaily *proč* jsou v commit messages a
v komentářích konfigurací — tady je jen orientace a další krok.

---

## Další krok

Kampaň **v2 je vygenerovaná, ale nespuštěná**:

```bash
python 01_code/campaign_runner.py --out-dir 03_data/00_raw/scenarios_v2
python 01_code/02_Dataset.py --campaign-dir 03_data/00_raw/scenarios_v2 \
                             --out-dir 03_data/02_processed_v2
```

Odhad 13–17 h při `jobs 5`, ~225 GB. Runner umí resume — po přerušení
dopočítá jen to, co chybí, a běh přeskočí jen když jeho summary existuje
**a dá se přečíst**.

Po ní přijde na řadu **EDA**, na kterou se zatím nesáhlo.

---

## Co je hotové

| | stav |
|---|---|
| `01_Simulace.py` | generuje scénáře a Monte Carlo běhy, `--run` naváže simulace |
| `campaign_runner.py` | spouští běhy paralelně, resume, `runs.csv` |
| `02_Dataset.py` | extrakce do parquetů + kvantilové cíle křivky |
| `03_` až `09_` | **kostry končící na `NotImplementedError`** |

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

### Kampaň v2 — připravená, nespuštěná

`03_data/00_raw/scenarios_v2`. Totéž plus **variabilní reakční doba** dle
Lovreglia (corrigendum), 5 variant s vahami 3/3/3/1,5/1 →
31/21/24/15/9 scénářů.

---

## Otevřené věci

**Velké:**

- `03_Build_Training_Data.py` a dál — z parquetů se ještě netrénuje.
  `03` má dopočítat 21 derivovaných features včetně kotvy `AnalyticalRSET`,
  prořezat korelovanou sadu a použít `validation_wagon_counts: [8, 16]`
  na held-out split.
- EDA nad datasetem v1 (nebo v2, až doběhne).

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
- `mc_floor_pct: 1,7 %` u cíle `rset` je spočítané ze dvou scénářů;
  přepočítat na celé kampani.
- Prostředí: `pandas` vypisuje při každém importu chyby o `numexpr`
  a `bottleneck` zkompilovaných proti NumPy 1.x. Funguje, ale zaplevelí
  log — spraví `pip install -U numexpr bottleneck`.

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
