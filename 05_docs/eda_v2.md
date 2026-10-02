# EDA kampaně v2 — shrnutí pro trénink

Stav k **14. 9. 2026**. Plný report s grafy je publikovaný jako artefakt
(soukromý odkaz u autora: `claude.ai/code/artifact/28356374-…`); tento
soubor drží jen čísla a závěry, na které se navazuje v `03_Build` a `04_Train`.
Zdroj: `03_data/02_processed_v2/*.parquet`, `scenarios_v2/{scenarios,runs}.csv`.

## Kampaň

100 scénářů × 30 běhů = 3 000 běhů, 70,1 h solveru, 0 zaseknutých
(po náhradě scénáře 2088 a běhů 2013 r19, 2036 r27), 0 běhů u `max_time`.
RSET běhů 241–4 674 s; scénářový průměr 295–3 522 s, medián 1 297 s,
šikmost 0,62. Osob 89–929 na soupravu, 1,32 mil. agent-běhů celkem.

Zastoupení: vozy 3–16 po 3–10 scénářích (6 vozů jen 3); varianty reakce
31/21/24/15/9 (pa_prompt / pa_standard / tunnel_alarm / ship_alarm /
late_announcement); východy oba 61, jen vpřed 21, jen vzad 18; exity podél
soupravy 8; held-out 8 + 16 vozů = 5 + 6 = 11 scénářů.

## Hlavní zjištění

1. **Doba před pohybem přebíjí geometrii.** ρ(PreEvacmax, RSET) = 0,88.
   U tunnel_alarm / ship_alarm / late_announcement tvoří poslední reakce
   89 / 92 / 94 % RSET a sd (RSET − PreEvacmax) klesá z 230–435 s na
   50–72 s. Ve 48 scénářích je PreEvacmax > t(90 %), fronta nevznikne.
   tunnel_alarm patří svou σ = 1,24 k pomalým variantám, i když má medián
   45 s; odhad z campaign.yaml („signál zůstává“) platil pro jeden běh,
   ne pro maximum přes stovky osob.
2. **Monte Carlo podlaha je 2,6 %, ne 1,7 %.** SE scénářového průměru RSET
   z 30 běhů: medián 2,64 %, p90 4,44 %, max 6,12 %; rychlé varianty
   1,7–1,9 %, pomalé 3,4–3,6 %. CV RSET přes běhy medián 14,4 %
   (2,5–33,5 %). Nejstabilnější bod křivky je podíl 0,90 (CV 7,7 %),
   začátek 11,5 % při podílu 0,02.
3. **Blok velikosti soupravy je jedna proměnná.** CountWagons ~ LenTrain
   ~ CountDoors* ~ CountSeatsTotal ρ 0,995–1,000; s CountOcc 0,96.
   CountOcc ~ RatioPRM −0,85 (RatioPRM je 2 vozíčkáři na oospo / N).
4. **Dvě deklarované meze nesouhlasí s moduly.** `LenWagon` YAML
   [26,45; 26,85] m vs. moduly 23,6–24,5 m; `WidthAisle` YAML [0,55; 1,20] m
   vs. moduly 0,53 m. `CountOcc` přesahuje horní mez 900 (max 929).
   `data_validation.py` by trénovací data odmítl.
5. **Konstanty:** WidthWagon, WidthAisle, WidthApertureMin, WidthDoor,
   WidthGangway (vlastnosti modulů), RatioCarrying = 0 (inject_profiles se
   nevolá), RatioPRM jen 0,4–2,3 %.
6. **Analytická kotva maxima reakce funguje.** Kvantil 1 − 1/(N+1)
   truncovaného lognormálu (PreEvacMu, PreEvacSigma, meze varianty, N)
   předpovídá realizované PreEvacmax s ρ 0,994; realizace je o 3–13 %
   vyšší. Kandidát na derivovanou feature `AnalyticalPreEvacMax`.
7. **Východy:** ShareAhead ~ TrainOffsetRatio ρ −0,83 (61 scénářů s oběma
   východy). U rychlých variant zvedne zablokování jednoho východu medián
   RSET z 656 na 975–985 s (+49 %). Přes celou kampaň to není vidět,
   pomalé varianty efekt přebíjejí.
8. **v1 → v2:** 97 shodných geometrií, poměr RSET v2/v1 medián 1,47;
   pa_standard 1,03, pa_prompt 1,20, tunnel 2,33, ship 3,20, late 4,88.

## Připravenost na trénink

| | stav |
|---|---|
| GroupKFold by Scenario, 100 skupin | v pořádku |
| Cenzura (stuck, max_time) | v pořádku, 0 |
| Provenience (žádná zákaznická geometrie) | v pořádku |
| `mc_floor_pct` 1,7 % | **přepsat na 2,6 %**, vést po variantách |
| Rozsahy `LenWagon`, `WidthAisle`, strop `CountOcc` | **opravit před tréninkem** |
| Cíl RSET nese geometrii jen u 52 rychlých scénářů | rozhodnout o vahách variant, přidat kotvu |
| 100 scénářů (tunel: 1 697) | XGB baseline ano, MLP až po rozšíření |
| Kolinearita bloku velikosti | prořezat v `03_Build` |
| Křivka (50 podílů) a ShareAhead | použitelné |

## Doporučené kroky

1. Opravit deklarované rozsahy `LenWagon`, `WidthAisle`, `CountOcc` v
   `features_train.yaml` (se `source`), ne v Pythonu.
2. `mc_floor_pct: 2.6` + poznámka po variantách.
3. Přidat `AnalyticalPreEvacMax` do derivovaných features vedle
   `AnalyticalRSET`.
4. Rozhodnout váhy variant reakce pro v3; tunnel_alarm počítat mezi pomalé.
5. Rozšířit kampaň na 300–500 scénářů (100 scénářů = 70 h při 5 jobs).
6. XGBoost baseline na RSET a t(90 %) už na v2, MLP odložit.
7. inject_profiles až ve v3; do té doby RatioCarrying a RatioPRM z první
   sady vyřadit.
