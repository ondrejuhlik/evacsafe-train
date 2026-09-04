# Konvence repozitáře EvacSafe Train

Pracovní pravidla pro tento repozitář. Věcné zadání a jeho odůvodnění je
v [`CONTEXT.md`](CONTEXT.md), přehled projektu v [`README.md`](README.md) —
tento soubor je nezopakovává, jen shrnuje, co je při psaní kódu závazné.

---

## Jazyk

| Kde | Jazyk |
|---|---|
| Python — identifikátory, docstringy, komentáře | **anglicky** |
| YAML konfigurace — komentáře | česky, **bez diakritiky** |
| `.md` dokumentace | česky, s diakritikou |
| Commit messages | česky, bez diakritiky, s conventional prefixem |

Bez diakritiky v `.py` a `.yaml` záměrně — sjednocuje to s referenčním
tunelovým kódem v `00_publikace/code` a odstraňuje třídu problémů
s kódováním na Windows.

Názvy features jsou vždy anglicky a v `CamelCase` (`WidthAisle`,
`CountDoorsAvail`, `AnalyticalRSET`) — shoda s konvencí publikovaného
článku (Table 3).

---

## Tvrdá pravidla

**1. Prahy a rozsahy žijí jen v `data_validation.py`.**
Importovat ze *všech* pipeline skriptů, nikdy nekopírovat hodnotu na místo
použití. Samotné rozsahy se čtou z `config/features_train.yaml`, kde každý
nese pole `source` s normativní citací — proto se nová hranice přidává do
YAML, ne do Pythonu.

**2. Provenience trénovacích dat.**
Podklady zákazníka (Správa železnic) → **jen** held-out validace a
konfigurace pilotu. Nikdy do tréninku, nikdy finetuning na zákaznické
geometrii. V praxi to znamená: žádný rozměr konkrétního objektu se nesmí
objevit jako konstanta v kódu. Geometrie je vstup, ne kód.

**3. Rozsahy parametrů z normy, ne ze zákaznického CAD.**
Když chybí normativní podklad, napiš `TODO` a nech to prázdné. Vymyšlená
hranice v souboru, který má být auditovatelný, je horší než chybějící.

**4. Split výhradně `GroupKFold` by `Scenario`.**
Náhodný split způsobí leakage mezi 30 runy téhož scénáře. Toto není
optimalizační volba.

**5. Do `02_model/release/` jen přes `tools/register_model.py`.**
Ruční `cp` do `release/` obchází manifest a vyrobí neinterpretovatelný
artefakt. Auto-commit zůstává opt-in (`--autocommit`).

**6. Referenční kód v `00_publikace/code` neupravovat.**
Je to archiv publikované varianty a podklad k dohledatelnosti článku.
Čti z něj, kopíruj do `01_code/`, ale needituj ho.

---

## Co se verzuje

Whitelist `.gitignore`: `01_code/**` (`.py`, `.yaml`, `.toml`, `.ipynb`),
`00_publikace/code/**/*.py`, `02_model/release/**` (`.pth`, `.ubj`, `.txt`,
`.json`, `.yaml`), `**/*.md`, a několik souborů v rootu.

Neverzuje se nic z `03_data/`, `04_results/`, `99_scratch/`,
`02_model/checkpoints/`, `00_publikace/data/`, `00_publikace/paper/` — tyto
složky git vůbec neprochází.

Před přidáním nového typu souboru do gitu ověř `git status`, ne odhadem.
Whitelist propustí jen to, co je v něm výslovně uvedené, takže nová přípona
v `01_code/` (např. `.json`) je *ignorovaná*, dokud se nepovolí.

---

## Struktura skriptů

Každý pipeline skript:

- odvozuje CLI z `logging_setup.base_parser()` → dostane `--config`,
  `--log-level`, `--log-file`, `--seed`, `--dry-run` zdarma,
- volá `setup_logging()` a `log_run_header()` jako první dvě věci v `main()`,
- cesty bere z `logging_setup.resolve_paths(args.config)`, nikdy je nemá
  napsané v těle,
- vrací exit kód z `main()`, spouští se přes `raise SystemExit(main())`.

Logovat vždy seed a počty řádků před/po každém filtru — bez toho není
výsledek rekonstruovatelný.

---

## Feature engineering

Úvodní sada v `config/features_train.yaml` je **záměrně široká** (68
kandidátů). Prořezávání je krok pipeline v `03_Build_Training_Data.py`, ne
rozhodnutí při návrhu. Nová feature se přidává do YAML s `unit`, `kind`,
a buď `range` + `source` (normativní kotva), nebo `formula` (derivovaná).

Fyzikální kotva `AnalyticalRSET` je povinná součást sady — je to to, co
odpovídá na „black-box" námitku v safety aplikaci. Při čtení SHAP počítej
s tím, že kotva vypadá marginalizovaně, protože si ji model rekonstruuje
z konstituentních features; to neznamená, že je nedůležitá.

---

## Parsování Pathfinder výstupů

- `summary.txt`, Door Flow Rates: `Total_Use`, `First_In`, `Last_Out`;
  **české desetinné čárky**; prefix `Floor 0,0 m->DoorXX`.
- Dostupnost dveří jen **summary-based „any run"** pravidlem
  (`Total_Use > 0` v ≥ 1 z 30 runů). PFD soubory dostupnost neposkytují
  parsovatelně.
- `s_doors.csv` = time-series průchodů per dveře → zdroj evakuační křivky
  a forenzní nástroj.
- Excel: `openpyxl` místo `pandas.read_excel`, má-li se zachovat
  formátování. Subscripty v názvech sloupců `read_excel` nepřežijí —
  konverze na matplotlib mathtext regexem `^(.+?)(max|min|mean|std)$`.
- Vzdálenosti počítat **jen k použitelným dveřím** (obdoba `usable_exits()`
  v `00_publikace/code/features.py` v5).

---

## Verifikace

Tvrzení o gitu ověřuj příkazem, ne odhadem. Minimální kontrola po zásahu
do `.gitignore`:

```bash
# data a checkpointy musi zustat nevidene
echo x > 03_data/00_raw/test.csv && head -c 100 /dev/urandom > 02_model/checkpoints/t.pth
git status --short --untracked-files=all   # nesmi je vypsat
rm 03_data/00_raw/test.csv 02_model/checkpoints/t.pth
```

Nový kód v `01_code/` a nový release v `02_model/release/` se naopak
v `git status` objevit **musí**.
