# EvacSafe – Train: zadání pro přípravu tréninkového prostředí

**Účel tohoto souboru:** handoff pro Claude Code. Popisuje, co má vzniknout (repozitář pro trénink surogačního modelu evakuace **železničních souprav**), jak_ má být verzováno a jaká věcná pravidla z předchozího (tunelového) projektu platí i tady. Čti celý soubor, než začneš zakládat soubory.

Jazyk: komentáře a identifikátory v kódu **anglicky**, dokumentace a commit messages česky nebo anglicky konzistentně v rámci repa.

----------

## 1. Kontext projektu (minimum, které stačí ke kódování)

-   **Produkt:** surogační ML model, který v milisekundách predikuje výstupy simulace evakuace místo samotné mikroskopické simulace (Pathfinder). Trénink na syntetických datech z hromadně generovaných simulací.
-   **Existující (hotová, publikovaná) varianta:** tunely. Safety Science 203 (2026) 107348. 50 910 runů / 1 697 scénářů, 23 vstupních proměnných, 30 runů na scénář, XGBoost + Huber/XGB, speedup ~5·10⁴ vs. Pathfinder. Kód, data a článek umístěny ve složce 00_publikace.
-   **Nová varianta = tento repozitář:** **vlaková souprava** (interiér vozů, dveře, průchody, nástupiště). Jde o nové prostředí (jiná geometrie, jiné feature sety), ale **stejnou architekturu pipeline**.
-   **Cílové výstupy modelu (MVP, dle katalogu požadavků odběratele):** celkový čas evakuace (RSET), evakuační křivka v čase, rozložení osob na jednotlivé východy/dveře, lokalizace front, vliv obsazenosti, worst-case scénář, tabulkové srovnání scénářů, export.
-   **Framework modelu:** ANN/MLP, sekvenční model pro evakuační křivku. Gradient-boosting varianty (XGBoost / LightGBM) drž jako baseline pro skalární RSET – v tunelovém projektu byly na skalárech lepší než MLP.

----------

## 2. Struktura repozitáře, kterou vytvoř

```
EvacSafe_Train/
├─ .gitignore                    # viz sekce 3 – povinně jako první
├─ README.md                     # co repo je, jak spustit pipeline
├─ CLAUDE.md                     # konvence + odkaz na tento dokument
├─ requirements.txt              # nebo environment.yml (conda, viz sekce 6)
│
├─ 01_code/                      # VERZOVÁNO (skripty, konfigurace)
│  ├─ data_validation.py         # centrální validace vstupů (viz 5.2)
│  ├─ 01_Simulace.py             # generování/dávkování Pathfinder scénářů
│  ├─ 02_Dataset.py              # parsování výstupů → unified dataset + YAML manifest
│  ├─ 03_Build_Training_Data.py  # feature engineering, hard filtry, split
│  ├─ 04_Train_RSET.py           # skalární RSET (PyTorch MLP + XGB/LGBM baseline)
│  ├─ 05_Train_EvacCurve.py      # evakuační křivka
│  ├─ 06_Train_ExitProp.py       # rozložení na východy (row-per-exit, viz 5.2)
│  ├─ 07_Inference.py            # načtení pre-trained modelu, predikce
│  ├─ 08_Diagnostics.py          # metriky, density scatter, residuály
│  ├─ 09_SHAP_from_pretrained.py # interpretabilita bez retrainingu
│  ├─ config/
│  │  ├─ paths.yaml              # cesty k datům (lokální, mimo git – viz 3)
│  │  ├─ features_train.yaml     # definice feature setu soupravy
│  │  └─ train_rset.yaml         # hyperparametry
│  └─ tools/
│     └─ register_model.py       # zápis manifestu k novému .pth (viz 4)
│
├─ 02_model/                     # VERZOVÁNO: release modely + manifesty
│  ├─ release/                   # *.pth, *.json (scaler/feature order), model_card.md
│  └─ checkpoints/               # IGNOROVÁNO – průběžné epochy, optuna trials
│
├─ 03_data/                      # IGNOROVÁNO – Pathfinder výstupy, parquet, xlsx
│  ├─ 00_raw/                    # {sim}_{run}_dataset.csv, _summary.txt, _s_doors.csv
│  ├─ 01_interim/
│  └─ 02_processed/              # unified_dataset.parquet + dataset_manifest.yaml
│
├─ 04_results/                   # IGNOROVÁNO – obrázky, tabulky, reporty
├─ 05_docs/                      # VERZOVÁNO – *.md (poznámky, rozhodnutí, model cards)
└─ 99_scratch/                   # IGNOROVÁNO
```

Prázdné ignorované složky doplň `.gitkeep` a v `.gitignore` je povol (viz níže), aby struktura po `git clone` existovala.

----------

## 3. `.gitignore` – požadavek uživatele

**Zadání:** automaticky verzovat nové modely `.pth` ve složce `02_model`, skripty ve `01_code` a `.md` soubory. Vše ostatní (data, simulace, cache, výsledky) do gitu nepatří.

Použij **whitelist** přístup (ignoruj vše, pak explicitně povol) – u tohoto typu projektu je jediný bezpečný, protože Pathfinder generuje tisíce souborů s nepředvídatelnými příponami:

gitignore

```gitignore
# ============================================================
# EvacSafe Train – whitelist .gitignore
# Verzuje se: kód v 01_code, release modely v 02_model, *.md
# ============================================================

# 1) Ignoruj vše
*

# 2) ...ale procházej podsložky (jinak by whitelist níže nefungoval)
!*/

# 3) Těžké složky vůbec neprocházej (rychlost + jistota)
03_data/
04_results/
99_scratch/
02_model/checkpoints/
**/__pycache__/
**/.ipynb_checkpoints/
.venv/
.idea/
.vscode/

# 4) Povolené soubory v rootu
!.gitignore
!.gitattributes
!README.md
!CLAUDE.md
!requirements.txt
!environment.yml
!pyproject.toml

# 5) Kód a konfigurace
!01_code/**/*.py
!01_code/**/*.yaml
!01_code/**/*.yml
!01_code/**/*.toml
!01_code/**/*.ipynb

# 6) Modely – pouze release, ne checkpointy
!02_model/release/**/*.pth
!02_model/release/**/*.json      # scaler, feature order, metriky
!02_model/release/**/*.yaml      # manifest modelu
!02_model/release/**/*.txt       # LightGBM booster dump
!02_model/release/**/*.ubj       # XGBoost native

# 7) Dokumentace kdekoli
!**/*.md

# 8) Struktura ignorovaných složek přežije clone
!**/.gitkeep

# 9) Nikdy – i kdyby whitelist propustil
*.env
*.key
*credentials*
```

Poznámky, které dodrž:

-   Poslední shoda vyhrává; proto sekce 3 (ignorované složky) stojí **před** whitelisty a whitelisty ji neruší, protože ignorovaná složka se vůbec neprochází.
-   `02_model/checkpoints/` je ignorováno záměrně: verzovat každou epochu zbytečně nafukuje historii. Do gitu jde jen model, který prošel diagnostikou (sekce 4).
-   Přidej `.gitattributes` s `* text=auto eol=lf`; stroj je Windows a CRLF v `.py` dělá šum v diffech.

----------

## 4. „Automatické verzování“ modelů – jak to udělat prakticky

Samotný `.gitignore` jen dovolí `.pth` sledovat. Aby verzování bylo skutečně automatické a dohledatelné, udělej tři věci:

1.  **Manifest u každého modelu.** `01_code/tools/register_model.py` po tréninku zapíše vedle `.pth` soubor `<model>.yaml`: timestamp, git commit hash kódu, hash datasetu (`unified_dataset.parquet`), seed, hyperparametry, feature order, metriky na held-out foldu, rozsahy validity vstupů. Bez manifestu je verzovaný `.pth` neinterpretovatelný artefakt.
2.  **Auto-commit po úspěšném tréninku.** Volitelný krok v `04_Train_*.py`: pokud model splní prahové metriky, zkopíruj ho z `checkpoints/` do `release/`, zapiš manifest a proveď `git add 02_model/release && git commit -m "model(rset): <metrika> @ <dataset hash>"`. Ať je to za přepínačem `--autocommit`, ne default.
3.  **Velikost.** MLP surogát bude jednotky MB – čistý git zvládne. Pokud některý `.pth` překročí ~50 MB nebo bude release víc než ~20 verzí, zaveď **Git LFS** (`git lfs track "02_model/release/**/*.pth"` v `.gitattributes`). Nezavádět preventivně; zavést, až bude důvod.
4.  **Tagy místo hledání v historii.** Release model = `git tag model/rset-v0.3`.

----------

## 5. Věcná pravidla přenesená z tunelového projektu (neměnit bez důvodu)

### 5.1 Provenience trénovacích dat – tvrdé pravidlo

Podklady zákazníka (Správa železnic) vstupují **do validace (held-out) a do konfigurace pilotu. Nikdy do tréninku.** Nikdy nefinetunovat váhy na konkrétní geometrii zákazníka.

Architektonický důsledek, který se musí odrazit v kódu:

-   prodávaný artefakt = **generická váhová sada** (`02_model/release/*.pth`),
-   geometrie konkrétního objektu = **vstupní konfigurační soubor**, který dodá zákazník (`01_code/config/` schéma + validátor, ne hard-coded rozměry v modelu),
-   rozsah parametrů datasetu se odvozuje z **normy a veřejných datasheetů**, ne ze zákaznického CAD.

Normativní kotvy rozsahů pro soupravy: TSI LOC&PAS (EU 1302/2014), TSI SRT (EU 1303/2014), ČSN 73 7508, veřejné datasheety Siemens Viaggio Comfort (dveře 2 × 850 mm, průchod 1 100 mm, šířka vozu 2 825 mm, délka přes narážky 26 850/26 500/26 450 mm, podlaha 1 250 mm nad TK). Behaviorální vstupy: Fruin, Predtechenskii & Milinskii (dolní hranice chůze 0,3 m/s), SFPE Handbook, PD 7974-6 (pre-travel activity time), Ronchi et al. (konvergence 1 % mean / 10 % std).

### 5.2 Ověřená technická rozhodnutí

-   **Hard filtr `ws_min ≥ 0,3 m/s`** – pod touto hranicí je chůze fyzikálně nerealistická. V tunelovém datasetu odstranilo 3,36 % řádků a zlepšilo model.
-   **`data_validation.py` jako centrální modul:** `MODEL_VALIDITY_RANGES`, `TRAINING_HARD_FILTERS`, `validate_inference_inputs(mode='strict'|'warn'|'silent')`, `InputValidationError`. Importovat ze _všech_ pipeline skriptů, ne duplikovat prahy.
-   **`GroupKFold` by scenario** – nikdy náhodný split, jinak leakage mezi 30 runy téhož scénáře.
-   **Row-per-exit architektura** pro rozložení na východy (jeden řádek = jeden východ), ne fixed-slot multi-output: žádný slot-ordering bias, žádná sparsity z paddingu.
-   **Per-run predikce + agregace na scénář** (Approach B) překonává přímou per-scenario predikci.
-   **Baseline feature:** analytický odhad (AnalyticalRSET) jako vstupní feature – dělá model interpretovatelným a odstraňuje „black-box“ námitku v safety aplikaci. Pozor při čtení SHAP: baseline vypadá marginalizovaně, protože model ho rekonstruuje z konstituentních features.
-   **Známý failure mode:** extrémně kongescované scénáře (congestion penalty > 200 s) = 0,5 % dat, MAE 57 s, převažují podhodnocení. U soupravy bude kongesce dominantní režim (úzké průchody), proto **stratifikovaný oversampling naplánuj hned**, ne až jako opravu.
-   **YAML manifest datasetu** generovat automaticky v `02_Dataset.py` (rozsahy všech features, počty runů/scénářů, seed, verze parseru). Slouží i jako podklad pro tabulku provenience.
-   **RNG:** MT19937 (NumPy/stdlib) pro parametrické variáty, PCG64 pro rozmístění východů; seed logovat.

### 5.3 Parsování Pathfinder výstupů

-   `summary.txt` – Door Flow Rates: `Total_Use`, `First_In`, `Last_Out`; **české desetinné čárky**; prefix ve tvaru `Floor 0,0 m->DoorXX`.
-   Další soubory: `occupants.csv`, `occupant_params.csv`, `dataset.csv`, `_performance.txt`, `s_doors.csv` (time-series průchodů per dveře – forenzní nástroj a zdroj evakuační křivky).
-   Dostupnost dveří detekovat **summary-based „any run" pravidlem** (`Total_Use > 0` v ≥ 1 z 30 runů); PFD soubory dostupnost neposkytují parsovatelně.
-   Excel: `openpyxl` místo `pandas.read_excel`, pokud se má zachovat formátování. Subscripty v názvech sloupců `pd.read_excel()` nepřežijí – konverze na matplotlib mathtext při plotování regexem `^(.+?)(max|min|mean|std)$`.

----------

## 6. Prostředí

Stroj: **Windows x64**, uživatel má `anaconda3`, PyCharm (`PycharmProjects/`), CUDA GPU (RTX 4060).

```
python >= 3.10
torch                 # GPU build dle CUDA na stroji
xgboost, lightgbm     # baseline
numpy, pandas, pyarrow, scipy, scikit-learn
pyyaml, openpyxl
shap
matplotlib
optuna                # volitelně, ladění hyperparametrů
```

Doporučení: `environment.yml` pro conda (uživatel je na Anaconda), `requirements.txt` jako fallback. Verze zafixovat (`==`) – reprodukovatelnost je u tohoto projektu součást obhajitelnosti výsledku.

----------

## 7. Postup, který má Claude Code provést

1.  Založit repozitář v cílové složce (uživatel potvrdí cestu; pravděpodobně `C:\Users\<user>\PycharmProjects\EvacSafe_Train`), `git init`.
2.  **Vytvořit `.gitignore` a `.gitattributes` dřív než cokoli jiného** a udělat první commit, aby se do historie nedostala data.
3.  Vytvořit strukturu složek ze sekce 2 včetně `.gitkeep`.
4.  Napsat `01_code/data_validation.py` – prahy a rozsahy zatím jako placeholder s `TODO`, dokud nebude znám feature set soupravy.
5.  Napsat `README.md` (co repo je, jak spustit pipeline, co je a není verzováno) a `CLAUDE.md` (konvence z tohoto dokumentu, aby je nebylo nutné opakovat).
6.  `environment.yml` + `requirements.txt`.
7.  Skeleton pipeline skriptů `01_`–`09_` s docstringy, CLI (`argparse`) a jednotným logováním – zatím bez implementační logiky, ať je struktura schválena dřív, než se do ní píše.
8.  `01_code/tools/register_model.py` (manifest + volitelný auto-commit).
9.  **Verifikace:** `git status` musí být čistý po nakopírování testovacího souboru do `03_data/` a testovacího `.pth` do `02_model/checkpoints/`, a naopak musí ukázat nový soubor v `02_model/release/` a v `01_code/`. Toto ověřit reálně, ne odhadem.

----------

## 8. Otevřené otázky – zeptat se uživatele, neodhadovat

1.  **Cílová cesta** repozitáře a jméno (`EvacSafe_Train`?). Vzniká nový repozitář, nebo větev/podsložka existujícího tunelového projektu? (Sdílení `data_validation.py` mezi prostředími by mluvilo pro monorepo.)
2.  **Remote:** GitHub/GitLab (a veřejné vs. privátní), nebo jen lokální git? Repozitář obsahuje komerčně citlivý model → default privátní.
3.  **Feature set soupravy** – existuje už seznam vstupních proměnných pro vlak (obdoba 23 tunelových), nebo ho má tento repozitář definovat od nuly?
4.  **Kde leží / budou ležet Pathfinder výstupy** pro soupravy – lokální disk, síťový disk? Určí to `config/paths.yaml`.
5.  Má se `.pth` skutečně použít pro RSET (PyTorch), nebo je PyTorch určen jen pro evakuační křivku a RSET zůstane na XGBoost/LightGBM (což bylo v tunelu měřitelně lepší)?
6.  Verzovat i baseline modely (`.ubj`, `.txt` LightGBM), nebo výhradně `.pth`?
