# Feature set surogačního modelu evakuace železniční soupravy

Podrobný popis všech vstupních proměnných: **na čem je nastavení založené**,
**jaká je jejich charakteristika**, **jak se mění**, **v jakém rozsahu** a
**jaký vliv na predikci se čeká**.

Zdrojem pravdy je [`01_code/config/features_train.yaml`](../01_code/config/features_train.yaml).
Tento dokument ho vysvětluje, nenahrazuje — při rozporu platí YAML. Prahy a
rozsahy se čtou přes [`data_validation.py`](../01_code/data_validation.py),
což je podle `CONTEXT.md` 5.2 jediný zdroj prahů.

Stav k 2026-09-08: **77 features** v sedmi skupinách, z toho 36 s deklarovaným
rozsahem. Dále 27 tunelových features záměrně vypuštěných (sekce 9).

---

## 1. Jak dokument číst

### Druh proměnné (`kind`)

| kind | význam | kdy hodnota vznikne |
|---|---|---|
| `scenario_param` | vstup do generátoru scénářů | před simulací, `01_Simulace.py` |
| `realized_stat` | skutečná realizace v daném runu | po simulaci, z occupant souborů |
| `derived` | dopočítaná z ostatních | v `03_Build_Training_Data.py` |
| `categorical` | kategoriální, one-hot při tréninku | před simulací |

Rozdíl mezi `scenario_param` a `realized_stat` je podstatný. Scénář *zadá*
rozdělení rychlostí chůze; `WSmin` je pak *naměřená* nejnižší rychlost, která
v tom konkrétním runu padla. Model se učí na realizacích, ne na zadání —
proto je 30 runů na scénář (viz sekce 8).

### Původ rozsahu

- **norma** — TSI, ČSN; hodnota je citovaná
- **datasheet** — veřejný datasheet Siemens Viaggio Comfort
- **literatura** — Fruin, Predtechenskii & Milinskii, SFPE, PD 7974-6
- **měřeno** — hodnota vzešla z běhu tohoto modelu (uvedeno číslo a podmínky)
- **`TODO`** — podklad ještě chybí; hranice je provizorní

`CONTEXT.md` 5.1 zakazuje odvozovat rozsahy ze zákaznického CAD. Kde chybí
normativní podklad, je v YAML `TODO` a **hranice se nesmí brát jako
obhájená** — to platí i pro hodnoty, které jsem uvedl „z praxe".

### Očekávaný vliv

Sloupec „vliv" rozlišuje:

- **měřeno** — číslo z běhu, s uvedením konfigurace
- **z tunelu** — přeneseno z publikované varianty (Safety Science 203 (2026) 107348)
- **čekaný** — fyzikální úvaha, dosud neověřená

---

## 2. Stav: co se dnes skutečně mění

Toto je nejdůležitější tabulka v dokumentu. Většina features je
**deklarovaná, ale nevariuje** — hodnotu má zapečenou v modulech Pathfinderu,
jak jsou nakreslené.

| skupina | features | dnes vzorkováno |
|---|---|---|
| geometrie soupravy | 12 | **1** (`CountWagons` přes skladbu) |
| dveře | 8 | 0 |
| cíl evakuace | 17 | **5** |
| obsazenost | 12 | 0 |
| vzdálenosti | 6 | — (realized) |
| behaviorální | 8 | — (realized) |
| derivované | 14 | — (derived) |

Skutečně vzorkovaných proměnných je **šest** plus skladba soupravy:

```
WidthWalkway         ExitSpacing         ExitAheadAvailable
WidthStationExit     TrainOffsetRatio    ExitBehindAvailable
+ skladba soupravy (typ a počet vozů)
```

**Důsledek, který je nutné brát vážně:** dataset z dnešního generátoru
pokrývá geometrii lávky a délku soupravy. **Nemůže naučit vliv obsazenosti
ani behaviorální odezvu**, které katalog požadavků žádá, protože každý
scénář nese tytéž osoby s týmiž rychlostmi. Chybějící variace je popsaná
v sekci 10.

---

## 3. Geometrie soupravy

Fyzická geometrie vozu. Dnes ji plně určují moduly v `02_model/ICE3neo/`;
změna vyžaduje překreslení v Pathfinderu, ne parametr.

| feature | jed. | kind | rozsah | podklad | variace | vliv |
|---|---|---|---|---|---|---|
| `CountWagons` | – | scen | 1–16 | norma: 400 m limit délky interoperabilní VRT soupravy (TSI INF); 16 vozů ICE3neo = 391,7 m. `TODO` ověřit 400 m v textu TSI INF | **vzorkuje se** — skladba se skládá z modulů: vést smí jen modul bez předního rozhraní, uzavřít jen modul bez zadního | **měřeno**: 130 osob při 3 vozech → 820 při 14, tedy dominantní driver `CountOcc` |
| `LenWagon` | m | scen | 26,45–26,85 | datasheet: délka přes narážníky 26 850 / 26 500 / 26 450 mm | fixní v modulu | **čekaný**: slabý; přes délku soupravy vstupuje do `DistExitAhead` |
| `WidthWagon` | m | scen | 2,65–2,90 | datasheet: 2 825 mm | fixní v modulu | **čekaný**: zanedbatelný, evakuace je 1D podél průchodu |
| `WidthAisle` | m | scen | 0,55–1,20 | datasheet: průchod 1 100 mm; TSI LOC&PAS průchodné profily | fixní v modulu | **čekaný silný**: jednorozměrné hrdlo, obdoba `Lanes` v tunelu, ale fyzikálně přísnější. Vstupuje do `QueueTimeAisle` |
| `WidthGangway` | m | scen | 0,55–1,10 | TSI LOC&PAS, průchod mezi vozy | fixní v modulu (0,77 m) | **měřeno**: rozhraními prošlo 23–30 osob ze 206, takže kanál je reálně využitý, ne okrajový |
| `CountVestibulesPerWagon` | – | scen | 1–2 | TSI LOC&PAS; uspořádání Viaggio Comfort | fixní v modulu | **čekaný**: středně silný přes tvorbu front před dveřmi |
| `LenVestibule` | m | scen | 1,5–4,0 | **`TODO`** datasheety | fixní v modulu | **čekaný**: bufferová zóna, tlumí špičku průtoku dveřmi |
| `SeatPitch` | m | scen | 0,85–2,10 | **`TODO`** datasheety (2. / 1. třída) | fixní v modulu | **čekaný slabý**: ovlivňuje čas vstávání z místa, ne hrdlo |
| `CountSeatsPerRow` | – | scen | 3–4 | uspořádání 2+1 / 2+2 | fixní v modulu | **čekaný**: přes obsazenost, ne samostatně |
| `CountSeatsPerWagon` | – | scen | 40–110 | **`TODO`** datasheety | fixní v modulu | jmenovatel `LoadFactor` |
| `CountSeatsTotal` | – | **derived** | `CountWagons × CountSeatsPerWagon` | — | dopočet | jmenovatel `LoadFactor` |
| `HeightFloorToTOR` | m | scen | 0,60–1,30 | datasheet: podlaha 1 250 mm nad TK; nízkopodlažní ~600 mm | fixní v modulu | **čekaný**: vstupuje do `StepDrop`; relevantní až pro `EgressMode = train_exterior_only` |

---

## 4. Dveře soupravy

| feature | jed. | kind | rozsah | podklad | variace | vliv |
|---|---|---|---|---|---|---|
| `CountDoorsPerWagon` | – | scen | 1–4 | TSI LOC&PAS | fixní v modulu | **čekaný silný**: přes `WidthEgressEff` |
| `WidthDoor` | m | scen | 0,70–1,70 | datasheet 2 × 850 mm; TSI LOC&PAS min. šířka | fixní v modulu (0,90 m) | **čekaný silný**: jmenovatel frontového členu `QueueTimeDoor` |
| `CountDoorsTotal` | – | **derived** | `CountWagons × CountDoorsPerWagon` | — | dopočet | — |
| `CountDoorsAvail` | – | scen | 1–32 | scénářová variace: blokace (porucha, strana do kolejiště) | **nevzorkuje se**; detekovat summary-based pravidlem `Total_Use > 0` v ≥ 1 z 30 runů (`CONTEXT.md` 5.3) | **čekaný velmi silný**, analogie `CountSideExit` z tunelu |
| `RatioDoorsAvail` | – | **derived** | `CountDoorsAvail / CountDoorsTotal` | — | dopočet | normalizovaná forma předchozí |
| `DoorStep` | m | scen | 3–30 | odvozeno z `LenWagon` a `CountDoorsPerWagon` | fixní v modulu | **z tunelu**: pro `CountDoorsAvail == 1` je bezvýznamný a nahrazoval se `NaN` |
| `DoorOrigin` | m | **derived** | 0–215 | — | dopočet | podélná pozice nejbližších použitelných dveří |
| `WidthEgressEff` | m | **derived** | `CountDoorsAvail × WidthDoor` | — | dopočet | **klíčový**: jmenovatel `QueueTimeDoor` ve fyzikální kotvě |

---

## 5. Cíl evakuace

Nejaktivnější skupina — sem míří většina dosavadní práce a všechny měřené
výsledky.

### 5.1 Režim evakuace

| feature | kind | úrovně | podklad | variace | vliv |
|---|---|---|---|---|---|
| `EgressMode` | categorical | `walkway_to_station`, `train_exterior_only`, `adjacent_wagon`, `direct_to_station` | rozhodnutí uživatele; TSI SRT scénáře evakuace v tunelu | **implementovaná je jen `walkway_to_station`** — v katalogu je jediný modul lávky | **čekaný velmi silný**: čtyři režimy se liší výškovým rozdílem, šířkou cíle i navaznou trasou |

**Otevřená otázka:** jeden model s touto feature, nebo čtyři separátní modely.
Rozhodnout po první diagnostice — jeden model může tři fyzikálně odlišné
režimy zprůměrovat do nesmyslu.

### 5.2 Lávka a nouzové východy

| feature | jed. | kind | rozsah | podklad | variace | vliv |
|---|---|---|---|---|---|---|
| `WidthWalkway` | m | scen | 0,70–1,50 | norma: TSI SRT (EU 1303/2014) lávka min. 0,75 m; ČSN 73 7508 | **vzorkuje se** uniformně; realizuje `walkway.geometry.width`, pás roste **od vlaku** (bližší hrana je dána nástupními dveřmi a nehýbe se) | **měřeno nepřímo**: 167 osob na 1 km po 1,2 m pásu = 5458 s, tj. průměrná rychlost **0,26 m/s**. Pás je při plné obsazenosti dominantní hrdlo. **Přímý sweep šířky dosud neproveden** |
| `WidthStationExit` | m | scen | 1,0–4,0 | **`TODO`** ověřit min. šířku dveří přechodu dle TSI SRT; horní hranice je z modulu (3,0 m) | **vzorkuje se** uniformně | **čekaný podmíněný**: při širokém exitu a úzké lávce se exit nikdy neuplatní — skript na to varuje. S `WidthWalkway` určuje, které hrdlo váže |
| `ExitSpacing` | m | scen | 300–500 | praxe u bázových tunelů: Eurotunel ~375 m, Gotthard Base ~325 m, Lötschberg ~333 m, Brenner ~333 m; strop 500 m dle TSI SRT. **`TODO`** ověřit z dokumentace tunelů | **vzorkuje se** uniformně | **měřeno** (na dřívějším mřížovém modelu, 16 vozů / 1155 osob / lávka 1,20 m): 35 m → 225 s, 100 m → 408 s, 200 m → 537 s, 400 m → 540 s. **Nad ~200 m saturuje** |
| `TrainOffsetRatio` | – | scen | 0–1 | kde souprava zastavila; bez normy | **vzorkuje se** uniformně | **měřeno**: rozděluje volnou mezeru mezi konce soupravy; při straddlující soupravě dělí provoz skoro na půl (405 / 415 osob) |
| `DistExitAhead` | m | **derived** | `TrainOffsetRatio × (ExitSpacing − WidthStationExit − LenTrain)` | — | dopočet, **může být záporná** | **měřeno silný**: nejbližší použitelný východ řídí evakuaci |
| `DistExitBehind` | m | **derived** | `(1 − TrainOffsetRatio) × gap` | — | dopočet, může být záporná | totéž od zádi |
| `CountExitsAlongside` | – | **derived** | 0–2 | — | dopočet | **měřeno**: u 392 m soupravy a rozestupu < ~395 m leží obě propojky podél vlaku — normální stav, ne výjimka |
| `ExitAheadAvailable` | – | scen | 0–1 | scénářová variace: kouř, zavalení, porucha | **vzorkuje se**; jeden východ zavřený v **30 %** scénářů (ověřeno 35 % na 200 scénářích) | **měřeno velmi silný** — viz 5.3 |
| `ExitBehindAvailable` | – | scen | 0–1 | totéž | totéž | totéž |
| `CountExitsAvailable` | – | **derived** | `ExitAheadAvailable + ExitBehindAvailable` | — | dopočet, 1 nebo 2 | při 1 se celá souprava evakuuje jedním směrem — očekávaný worst-case |
| `DistToStation` | m | **derived** | `min` přes **dostupné** východy | — | dopočet | **klíčový**: závisí i na dostupnosti, ne jen na vzdálenosti |
| `CountStationExits` | – | **derived** | — | — | dopočet, dnes vždy 2 | drží se pro zpětnou kompatibilitu popisu |

Záporná hodnota `DistExitAhead` znamená, že propojka leží tolik metrů od
nosu **dovnitř** rozsahu soupravy. Osoby u ní vycházejí bokem, ne podél
lávky.

### 5.3 Měřený vliv dostupnosti východu

Nejsilnější zmereny efekt v celém setu. Souprava 3 vozy, 167 osob,
vpřed 120 m, vzad 380 m:

| konfigurace | použitý východ | RSET |
|---|---|---|
| oba dostupné | `EXIT_AHEAD` (167 osob) | 389,4 s |
| přední zavřený | `EXIT_BEHIND` (167 osob) | **974,8 s** |

Zavření bližšího východu žene celou soupravu 380 m opačným směrem a
**RSET se zvýší o 150 %**. Proto je jeden zavřený východ záměrně
stratifikovaná část vzorku, ne náhoda — `CONTEXT.md` 5.2 žádá plánovat
kongescované straty hned.

### 5.4 Nástupiště a výškový rozdíl

Relevantní pro režimy, které dosud nejsou implementované.

| feature | jed. | kind | rozsah | podklad | variace | vliv |
|---|---|---|---|---|---|---|
| `HeightWalkwayToTOR` | m | scen | 0,20–1,30 | ČSN 73 7508; TSI SRT | fixní v modulu | vstupuje do `StepDrop` |
| `PlatformHeight` | m | scen | 0,00–0,76 | norma: TSI INF, 550 a 760 mm nad TK | **nevzorkuje se**; 0 = evakuace na úroveň kolejiště | **čekaný silný** pro `direct_to_station` |
| `WidthPlatform` | m | scen | 2,0–12,0 | TSI INF / ČSN; **`TODO`** potvrdit rozsah pro pilot | nevzorkuje se | **čekaný**: cílová plocha, ne hrdlo |
| `StepDrop` | m | **derived** | `HeightFloorToTOR − výška cílové plochy` | — | dopočet | až ~1,25 m (seskok) pro `train_exterior_only`, ~0,5 m pro `direct_to_station`, 0 pro `adjacent_wagon` |

---

## 6. Obsazenost a skladba populace

**Celá skupina se dnes nevzorkuje.** Hodnoty jsou dané occupant seznamy
v modulech; `CountOcc` se mění jen nepřímo s počtem vozů.

| feature | jed. | kind | rozsah | podklad | variace | vliv |
|---|---|---|---|---|---|---|
| `CountOcc` | os. | scen | 10–900 | kapacita × `LoadFactor` | **jen nepřímo** přes `CountWagons`; měřeno 130–820 osob | **měřeno velmi silný**: hlavní driver kongesce. Katalog požadavků žádá „vliv obsazenosti" jako výstup |
| `LoadFactor` | – | scen | 0,10–1,60 | provozní obsazenost; > 1,0 = stojící | nevzorkuje se | **čekaný velmi silný** |
| `CountOccPerWagonMean` | os. | realized | — | — | z occupant souborů | — |
| `CountOccPerWagonMax` | os. | realized | — | — | z occupant souborů | **čekaný silný**: kritický vůz určuje frontu |
| `CountOccPerWagonStd` | os. | realized | — | — | z occupant souborů | nerovnoměrnost obsazení |
| `RatioStanding` | – | scen | 0–0,60 | odvozeno z `LoadFactor > 1` | nevzorkuje se | **čekaný**: stojící nemají čas vstávání, ale zabírají průchod |
| `RatioPRM` | – | scen | 0–0,15 | norma: TSI PRM (EU 1300/2014) | nevzorkuje se | **měřeno nepřímo**: modul `oospo` nese 2 osoby s profilem OOSPO a invalidním vozíkem; jejich čas 258,8–303,4 s vs. 204,2–708,9 s u ostatních |
| `RatioLuggage` | – | scen | 0–0,80 | **`TODO`** dálková vs. příměstská doprava | nevzorkuje se | **čekaný**: snižuje efektivní šířku průchodu a rychlost ve dveřích |
| `RatioChildren` | – | scen | 0–0,30 | **`TODO`** | nevzorkuje se | **čekaný slabý** samostatně, přes rychlosti |
| `RatioElderly` | – | scen | 0–0,40 | **`TODO`** | nevzorkuje se | **čekaný**: přes `WSmin`, tedy do fyzikální kotvy |
| `DensAisle` | os./m² | **derived** | `CountOcc / (CountWagons × LenWagon × WidthAisle)` | — | dopočet | obdoba `DensPerLane` z tunelu; jmenovatel je plocha průchodu, ne podlahy |
| `DensWagonMax` | os./m² | **derived** | `CountOccPerWagonMax / (LenWagon × WidthAisle)` | — | dopočet | špičková hustota |

---

## 7. Vzdálenosti a behaviorální vstupy (realizované)

Tyto hodnoty **nevzorkujeme** — parsují se z výstupů Pathfinderu po každém
runu. Jsou to skutečné realizace, které v tom běhu padly.

### 7.1 Vzdálenosti

Všechny se počítají **jen k použitelným dveřím**. Tunelová obdoba téhle
chyby kontaminovala ~67 % řádků, než ji `features.py` v5 vyřešila přes
`usable_exits()` — viz `00_publikace/code/features.py`.

| feature | jed. | popis | vliv |
|---|---|---|---|
| `Distmean`, `Diststd`, `Distmin`, `Distmax` | m | statistiky vzdálenosti osob k nejbližším použitelným dveřím | **z tunelu**: `Distmax` prošel korelačním prořezáním do finální 23 |
| `DistPreEvacmax` | m | vzdálenost osoby s **maximálním** pre-evacuation časem | **z tunelu**: v finální sadě |
| `DistWSmin` | m | vzdálenost **nejpomalejší** osoby | **klíčový**: čitatel dochozího členu fyzikální kotvy |

### 7.2 Behaviorální

| feature | jed. | rozsah | podklad | vliv |
|---|---|---|---|---|
| `WSmin` | m/s | 0,30–1,80 | literatura: Predtechenskii & Milinskii, Fruin — dolní hranice chůze 0,3 m/s | **klíčový**: jmenovatel dochozího členu. **Hard filtr** — pod 0,3 m/s je chůze fyzikálně nerealistická |
| `WSmean` | m/s | 0,30–1,80 | literatura: Fruin, SFPE Handbook | středně silný |
| `WSstd`, `WSmax` | m/s | — | — | slabý |
| `PreEvacmin` | s | — | — | slabý |
| `PreEvacmean` | s | 0–600 | literatura: PD 7974-6, pre-travel activity time | silný |
| `PreEvacstd` | s | — | — | střední |
| `PreEvacmax` | s | 0–900 | literatura: PD 7974-6 | **klíčový**: aditivní člen fyzikální kotvy |

**Hard filtr `WSmin ≥ 0,3 m/s`** je jediný aktivní tvrdý filtr. Otevřená
otázka jeho rozsahu: `CONTEXT.md` 5.2 ho popisuje řádkově (3,36 % řádků),
publikovaný kód ho aplikuje scénářově (`Konvergence_obecna_TUNEL.py:13`).
Na testovacích datech to je rozdíl **33 % vs. 8 %** odstraněných řádků.
Default je `scenario` — shoda s kódem, který vyrobil publikovaný výsledek.

---

## 8. Derivované physics-informed features

Tato skupina odstraňuje „black-box" námitku v safety aplikaci. Je to to,
čím se obhajuje použití surogátu místo simulace.

### 8.1 Fyzikální kotva

```
AnalyticalRSETWalk = PreEvacmax + DistWSmin / WSmin

AnalyticalRSET     = PreEvacmax + DistWSmin / WSmin
                     + max(QueueTimeDoor, QueueTimeAisle)
                     + EgressStepTime
```

| feature | jed. | kind | podklad | variace | vliv |
|---|---|---|---|---|---|
| `AnalyticalRSETWalk` | s | derived | rovnice 1, Safety Science 203 (2026) 107348 | dopočet | **z tunelu**: v publikované variantě prošel prořezáním do finální 23 |
| `AnalyticalRSET` | s | derived | rovnice 1 rozšířená hydraulickým frontovým členem (SFPE) | dopočet | **klíčový, čekaný nejsilnější prediktor**: nese fyziku a činí model interpretovatelným |

`AnalyticalRSETWalk` je **tunelová podoba beze změny** (rovnice 1 z článku),
držená pro srovnatelnost mezi prostředími. U soupravy sama nestačí —
neobsahuje frontový člen a kongesce je zde dominantní režim.

`max()` místo součtu je záměr: hrdla se v čase překrývají, váže to užší;
sčítání by systematicky nadhodnocovalo. **Rozhodnutí k ověření** — porovnat
`max()` vs. `sum()` na prvním datasetu.

**Při čtení SHAP pozor:** kotva vypadá marginalizovaně, protože si ji model
rekonstruuje z konstituentních features. Neznamená to, že je nedůležitá —
`09_SHAP_from_pretrained.py` má na to přepínač `--group-anchor`.

### 8.2 Ostatní derivované

| feature | jed. | vzorec | vliv |
|---|---|---|---|
| `QueueTimeDoor` | s | `CountOcc / (Fs × WidthEgressEff)` | **klíčový**: SFPE hydraulický model, u soupravy typicky vázající člen |
| `QueueTimeAisle` | s | `CountOccPerWagonMax / (Fs × WidthAisle)` | druhý kandidát na hrdlo |
| `EgressStepTime` | s | `step_time_model(StepDrop, RatioPRM, EgressMode)` | **měřeno**: konstanty z Najmanová et al. (2022), Safety Science 146, 105523 — zpoždění po profilech 0–3,0 s pro seskok 750 mm. Viz [`exit_delay.md`](exit_delay.md) |
| `TravelTimeCritical` | s | `DistWSmin / WSmin` | dochozí čas nejpomalejší osoby |
| `PreEvacRSETRatio` | – | `PreEvacmax / AnalyticalRSET` | podíl pre-evakuační fáze |
| `BottleneckRatio` | – | `WidthEgressEff / WidthAisle` | **interpretační**: < 1 váží dveře, > 1 průchod |
| `AisleBottleIndex` | os./m | `CountOccPerWagonMax / WidthAisle` | dominantní kongesční režim soupravy |
| `DoorFlowIndex` | os./m | `CountOcc / WidthEgressEff` | obdoba `FlowBottleIndex`, přepočtená na šířku |
| `DoorDensPressure` | os. | `CountOcc / max(CountDoorsAvail, 1)` | obdoba `ExitDensPressure` včetně ošetření dělení nulou |
| `MobilityRatio` | – | `(1/PreEvacmean) × (1/DensAisle)` | z tunelového precedentu |
| `PreEvacDensImpact` | – | `PreEvacmean × DensAisle` | z tunelového precedentu |
| `CongestionPenalty` | s | `RSET − AnalyticalRSET` | **není vstupní feature** — target-derived diagnostika |

`CongestionPenalty` slouží jako stratifikační proměnná pro oversampling a
k identifikaci známého failure modu. V tunelu: penalty > 200 s bylo 0,5 %
dat s MAE 57 s a **převažujícím podhodnocením**. Podhodnocení evakuačního
času je nebezpečný směr chyby, proto `08_Diagnostics.py` reportuje residuály
znaménkově.

### 8.3 Fyzikální konstanty

| konstanta | hodnota | jednotka | zdroj |
|---|---|---|---|
| `specific_flow` (Fs) | 1,30 | os./(m·s) | SFPE Handbook, specific flow level route / doorway |
| `ws_min_physical` | 0,30 | m/s | Predtechenskii & Milinskii; Fruin |

---

## 9. Záměrně vypuštěné tunelové features

27 features z publikované tunelové varianty do železnice nepřechází. Plný
seznam s důvody je v YAML pod `dropped_from_tunnel`. Hlavní skupiny:

| tunelová feature | důvod vypuštění |
|---|---|
| `LaneWidth`, `Lanes`, `SidewalkWidth` | silniční pruh a chodník nemají v železničním kontextu obdobu; `Lanes` nahrazeno `WidthAisle` jako 1D hrdlo |
| `LenTraffic` | délka kolony vozidel → `CountWagons × LenWagon` |
| `CountCars/Trucks/Buses`, `CountOcc*`, `Ratio*` | skladba vozidel neexistuje; nahrazeno skladbou populace (`RatioPRM`, `RatioLuggage`, …) |
| `DistBus*`, `DistTruck*`, `DistCar*` | vzdálenosti per typ vozidla → `Dist*` bez stratifikace typem |
| `DensGlobal`, `DensPerLane` | → `DensAisle`, `DensWagonMax` |
| `Entrance` | binární blokace portálu → čtyřúrovňový `EgressMode` |

**Kolize názvu, na kterou pozor:** `CountCars` znamená v tunelovém datasetu
počet osobních automobilů. Počet vozů soupravy je proto `CountWagons`, aby
čtenář obou repozitářů nebyl zmatený.

---

## 10. Prořezávání a stav připravenosti

### Prořezávání patří do pipeline, ne do návrhu

Úvodní sada je **záměrně široká**. Korelační prořezávání je krok
`03_Build_Training_Data.py`, ne rozhodnutí při návrhu. V tunelovém projektu
zbylo z 32 raw sloupců po prořezání **23 finálních**
(`00_publikace/data/50910.xlsx`).

Kandidáti na vypadnutí podle dosavadních měření:

- `CountStationExits` — dnes vždy 2, nulová variance
- `WidthWagon` — evakuace je 1D podél průchodu
- `RatioChildren` — pravděpodobně pohlcený `WSmean`

### Co musí přijít, než bude dataset použitelný

1. **Vzorkování obsazenosti.** Vyžaduje, aby moduly vystavily *rozdělení*
   osob místo fixního occupant seznamu. Bez toho nelze naučit „vliv
   obsazenosti", který katalog požadavků žádá.
2. **Vzorkování behaviorálních vstupů** (`WSmean`, `PreEvac*` rozdělení).
3. **Vzorkování dostupnosti dveří** (`CountDoorsAvail`).
4. **Zbylé režimy `EgressMode`** — dnes je implementovaný jeden ze čtyř.
5. **30 runů na scénář** s Ronchi konvergencí (1 % mean / 10 % std).
   Všechna čísla v tomto dokumentu jsou z **jednoho** běhu na konfiguraci,
   takže rozdíly pod ~5 % jsou pod rozlišením.

### Cenzura RSET

Moduly nesou `max_time = 3600 s`. Naměřeno: 167 osob na 1 km po 1,2 m pásu
potřebuje **5458 s**, a při 3600 s zbývá 100 osob venku, zatímco souhrn
hlásí max 3355,9 s **jako by to byl výsledek**. Takový RSET je cenzurovaný
a v trénovacích datech by byl neviditelný jed.

`tools/validate_consist.py` to rozlišuje podle koncového času simulace, ne
podle RSET — souhrn nedokončené osoby z tabulek vylučuje, takže RSET
truncovaného běhu leží *pod* limitem. Se stropem `ExitSpacing` 500 m vychází
RSET ~1900 s, tedy pod výchozím limitem; kontrola zůstává jako pojistka.

---

## 11. Provenience trénovacích dat

Tvrdé pravidlo z `CONTEXT.md` 5.1, které se odráží v kódu:

- podklady zákazníka (Správa železnic) vstupují **jen** do held-out validace
  a konfigurace pilotu, **nikdy** do tréninku;
- váhy se nikdy nefinetunují na konkrétní geometrii zákazníka;
- prodávaný artefakt je **generická váhová sada**, geometrie objektu je
  **vstupní konfigurační soubor** validovaný proti `MODEL_VALIDITY_RANGES`;
- rozsahy se odvozují z **normy a veřejných datasheetů**, ne ze zákaznického
  CAD.

Každý rozsah v YAML nese pole `source`. `data_validation.validity_domain_table()`
z toho vyrobí tabulku provenience pro model card i pro článek.

---

## 12. Odkazy

- [`01_code/config/features_train.yaml`](../01_code/config/features_train.yaml) — zdroj pravdy
- [`01_code/config/train_modules.yaml`](../01_code/config/train_modules.yaml) — katalog modulů a geometrie lávky
- [`01_code/data_validation.py`](../01_code/data_validation.py) — jediný zdroj prahů
- [`01_code/01_Simulace.py`](../01_code/01_Simulace.py) — vzorkování scénářů
- [`01_code/train_assembly.py`](../01_code/train_assembly.py) — skládání soupravy
- [`CONTEXT.md`](../CONTEXT.md) — zadání a přenesená pravidla
- [`05_docs/exit_delay.md`](exit_delay.md) — zpoždění při výstupu na lávku, podklad z Najmanová et al. (2022)
- `00_publikace/` — publikovaná tunelová varianta, Safety Science 203 (2026) 107348
