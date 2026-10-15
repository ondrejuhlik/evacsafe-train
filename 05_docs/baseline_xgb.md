# XGBoost baseline na kampaních v1 a v2

Stav k **13. 10. 2026**. První trénink surogátu soupravy. Čísla jsou
z `04_results/train_rset/*`, logy v `04_results/logs/0[34]_*.log`.
Spuštění:

```bash
python 03_Build_Training_Data.py --campaigns v2          # nebo v1,v2
python 04_Train_RSET.py --dataset v2 --no-weights        # nebo --dataset v1+v2
```

## Nastavení

- **Dataset:** v2 (100 scénářů × 30 běhů), srovnávací experiment v1+v2
  (200 scénářů). U v1 jsou parametry reakce doplněné z `stav.md`
  (μ 4,0, σ 0,7, [5; 120] s) a jsou vstupem modelu.
- **Split:** held-out jsou celé reálné formace ICE3neo (8 a 16 vozů,
  11 souprav); zbytek GroupKFold 5× **podle skladby soupravy**, ne podle
  scénáře. Ve v2 je 100 scénářů jen 57 různých souprav a v1 sdílí s v2
  skladbu u 97 ID, takže split podle scénáře pouštěl tutéž soupravu do
  tréninku i testu. Seskupení podle skladby zhoršilo CV MAPE u v2
  z 6,9 na 8,5 %; to je cena poctivého testu na neviděném vlaku.
- **Features:** 62 kandidátů z `features_train.yaml` → 42 (v2) / 44 (v1+v2)
  po prořezání |r| > 0,95. Kotvy `AnalyticalRSET` a `AnalyticalPreEvacMax`
  chráněné. `EgressStepTime` se nepočítá (model kroku je TODO).
- **Model:** XGBoost 3.4.1, `reg:absoluteerror`, early stopping na vnitřním
  group splitu tréninkové části. Pseudo-Huber z původního `train_rset.yaml`
  divergoval (viz komentář v YAML).
- **Metrika:** chyba **scénářového průměru** (30 běhů), Approach B.

## Výsledky — RSET, bez vah oversamplingu

| | v2: CV | v2: held-out | v1+v2: CV | v1+v2: held-out |
|---|---|---|---|---|
| scénářů | 89 | 11 | 179 | 21 |
| R² | 0,977 | 0,995 | 0,982 | 0,985 |
| MAE | 70 s | 38 s | 55 s | 43 s |
| MAPE | **8,5 %** | **4,4 %** | **6,0 %** | **4,1 %** |
| rychlé varianty (MAPE) | 15,5 % | 7,3 % | 8,1 % | 3,9 % |
| pomalé varianty (MAPE) | 1,1 % | 0,9 % | 1,6 % | 0,7 % |
| kotva `AnalyticalRSET` sama | 17,6 % | | 15,6 % | |

Release gates (`R² ≥ 0,97`, `MAE ≤ 12 s`, `MAPE ≤ 4 %`) **nesplněny**.

## Co z toho plyne

1. **Model funguje a kotvu poráží dvojnásobně** (8,5 % proti 17,6 %), ale
   proti MC podlaze 2,6 % je na 3,3násobku. Do release ne.
2. **Slabé místo je režim s frontami.** U rychlých variant reakce, kde RSET
   nese geometrie, je MAPE 15,5 % a R² 0,73. Pomalé varianty jsou
   z většiny „poslední reakce + konstanta“ (eda_v2.md bod 1).
3. **Víc scénářů pomáhá přesně tam.** Přidání v1 (90 scénářů s rychlou
   reakcí) srazilo chybu rychlých variant z 15,5 na 8,1 %. To je přímý
   argument pro kampaň v3 (400 scénářů).
4. **Held-out vychází lépe než CV** (4,4 vs 8,5 %). Je to 11 souprav,
   tedy hlučný odhad, ne důkaz, že reálné formace jsou snazší. Šestnáct
   vozů je přitom extrapolace (trénink končí na 15).
5. **Výsledky pomalých variant pod MC podlahou jsou artefakt.** Model
   dostává realizované `PreEvacmax` daného běhu, takže sdílí Monte Carlo
   šum s cílem. Při inferenci se tyto statistiky musí nasamplovat a chyba
   pod ~2,6 % se tam reálně čekat nedá.
6. **Oversampling škodí** ve všech čtyřech srovnáních (v2 CV 9,1 vs 8,5 %,
   v1+v2 7,6 vs 6,0 %). Prahy v `train_rset.yaml` jsou TODO a nejvyšší
   strata (> 200 s) tvoří 17 % řádků, ne okrajový ohon jako v tunelu.
7. **t(90 %) je horší než RSET** (v2 CV MAPE 14,5 %), přestože je to
   nejstabilnější bod křivky. Pravděpodobně proto, že vstupy per běh
   (`PreEvacmax`, `WSmin`, `DistWSmin`) popisují posledního, ne tok;
   `PreEvacmean` vypadl při prořezání (|r| 0,957 s `PreEvacMu`). Otevřené.

## Další krok

- spustit kampaň v3 a trénink zopakovat na v2+v3,
- oversampling vypnout, dokud prahy nebudou změřené na vlakovém datasetu,
- diagnostika t(90 %): chránit `PreEvacmean`, zkusit vstupy toku,
- inference s nasamplovanými statistikami běhů, aby se změřila skutečná
  chyba pro uživatele, ne chyba při známé realizaci.
