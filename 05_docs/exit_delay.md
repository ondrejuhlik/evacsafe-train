# Zpoždění při výstupu z vlaku na sníženou lávku

Podklad pro nastavení Pathfinderu místo standardní funkce zpomalení na
schodišti. Výchozím zdrojem je publikace v
[`00_publikace/paper/experiment_vlak.pdf`](../00_publikace/paper/experiment_vlak.pdf).

**Zdroj:** Najmanová H., Kuklík L., Pešková V., Bukáček M., Hrabák P.,
Vašata D. (2022): *Evacuation trials from a double-deck electric train unit:
Experimental data and sensitivity analysis.* Safety Science **146**, 105523.
DOI 10.1016/j.ssci.2021.105523

**Experiment:** plnorozměrné řízené zkoušky, Praha 2018, jednotka 471
CityElefant, **91 účastníků**, 15 zkoušek / 30 scénářů. Tři typy výstupu:
na vysoké nástupiště, po schůdcích na volnou trať (3 stupně, výška 200 mm,
šířka 500 mm, sklon 22°), a **seskok 750 mm bez pomůcek**. Šířky východu
650 / 750 / 900 / 1100 / 1340 mm.

---

## 1. Odpověď: není to konstanta, je to rozdělení podle skupiny

Tabulka 11 publikace, výškový rozdíl **750 mm** na terén:

| skupina | zpoždění **před** výstupem [s] | zpoždění **po** výstupu [s] | celkem [s] |
|---|---|---|---|
| **Dospělí bez omezení** | **0** | **0** | **0** |
| Děti 3–10 let | 2,5 | 0,5 | 3,0 |
| Dospělý nesoucí dítě | 1,5 | 0,5 | 2,0 |
| Senioři 60+ | 2,0 | 1,0 | 3,0 |
| Osoby s omezenou pohyblivostí¹ | 1,5 | 0,75 | 2,25 |

¹ Jeden účastník s berlemi, instruovaný nepoužívat aktivně jednu nohu.

**U dospělých bez omezení nebylo naměřeno žádné zpoždění.** Citace ze sekce
3.3.6: *„No complications or delays were observed for the homogeneous (HOM)
group. Most participants stepped off the railcar simply using one large step
followed by a jump to the surrounding terrain."* Tato strategie se
v literatuře označuje **Jumper** (Oswald et al., 2010).

Rozdělení tedy není spojité — je to **diskrétní hodnota podle profilu
osoby**. To se dobře snáší s tím, že Pathfinder profily už používá
(`[profiles]`, náš modul `oospo` nese profil OOSPO).

---

## 2. Srovnání se současným nastavením 3 s

Vážené střední zpoždění pro realistické složení příměstské populace
(Tabulka 2 publikace: 76 % bez omezení včetně adolescentů, 10 % dětí 3–10,
8 % seniorů, 4 % nesených dětí, 2 % PRM):

| skupina | podíl | celkem [s] | příspěvek [s] |
|---|---|---|---|
| bez omezení (11–60 let) | 0,76 | 0,00 | 0,000 |
| děti 3–10 | 0,10 | 3,00 | 0,300 |
| nesené děti → nosič | 0,04 | 2,00 | 0,080 |
| senioři 60+ | 0,08 | 3,00 | 0,240 |
| osoby s omezením | 0,02 | 2,25 | 0,045 |
| **vážený průměr** | 1,00 | | **0,665** |

```
současné paušální nastavení   3,00 s
vážený průměr populace        0,67 s   -> přestřeleno 4,5×
homogenní skupina dospělých   0,00 s
nejhorší skupina              3,00 s
```

**Tvoje 3 s odpovídá hodnotě pro děti a seniory, aplikované na celou
populaci.** Pro čistě dospělou populaci je to přestřelené o celé 3 s na
osobu; pro smíšenou o 2,3 s.

Rozdíl není zanedbatelný. Nástupní dveře 900 mm jsou jednořadé (sekce 3),
takže zpoždění se řadí do série za sebou: paušální 3 s na osobu přidá
u ~50 osob na jedny dveře řádově 150 s, zatímco vážený průměr populace
by dal ~33 s. Na RSET celé soupravy to jsou stovky sekund rozdílu.

---

## 3. Kapacita stupně: pro naše dveře 900 mm ji řešit nemá smysl

Sekce 4.1.1 publikace popisuje, že samotná výška stupně v Pathfinderu
**neovlivňuje pohyb ani rychlost agentů** — *„the step itself in Pathfinder
does not affect the motion or speed of the agents (such a step serves mainly
for illustration purposes)"*. To je přesně problém, který se řeší.

Najmanová et al. proto zavedli **tři** úpravy: kapacitu stupně 2 osoby,
zpoždění před seskokem a zpoždění po seskoku.

**Kapacitu stupně ale u našich 900 mm dveří zavádět nemá smysl** — omezení
je nezávazné, protože ho už drží geometrie a steering:

| šířka dveří | efektivní šířka¹ | osob vedle sebe² |
|---|---|---|
| 0,77 m (`PRECHOD`) | 0,47 m | 1,03 |
| **0,90 m (nástupní)** | **0,60 m** | **1,31** |
| 1,10 m | 0,80 m | 1,75 |
| 1,34 m (nejšiřší v experimentu) | 1,04 m | 2,28 |
| 1,70 m (horní hranice `WidthDoor`) | 1,40 m | 3,06 |

¹ po odečtení `boundary_layer` 0,15 m na každou stranu (z `[param]`)
² při průměrné šířce ramen 45,7 cm (Tab. 13 publikace)

Argument drží i bez boundary layer: **2 × 45,7 cm = 91,4 cm > 90 cm**, takže
dvě osoby se vedle sebe do nástupních dveří nevejdou ani geometricky.

Publikace to potvrzuje vlastním pozorováním: šířky **nad 1100 mm** dovolily
výstup dvou osob vedle sebe, **pod 900 mm** byl výstup jednořadý nebo
prostřídaný. Najmanová kapacitu 2 zaváděla proto, že měřila šířky **až
1340 mm**, kde se dvě osoby vejdou — u nás ta situace nenastane.

**Kapacita stupně tedy není samostatný parametr, je funkcí `WidthDoor`.**
Omezovat ji má smysl teprve, kdyby se `WidthDoor` skutečně vzorkovala nad
~1,1 m; dnes je fixní na 900 mm. Feature `ExitStepCapacity` byla proto
z feature setu odstraněna jako redundantní a zjištění je zaznamenané
v `note` u `WidthDoor`.

### Validační cíl

Tabulka 5, průtok východem při seskoku 750 mm [os./s]:

| šířka [mm] | HOM (dospělí) | HET (smíšená) |
|---|---|---|
| 650 | 0,86 | 0,71 |
| 750 | 0,91 | 0,73 |
| 900 | 0,95 | 0,69 |
| 1100 | 1,14 | 0,75 |
| 1340 | 1,27 | 1,00 |

Toto jsou čísla, proti kterým se dá nastavení ověřit — u našich dveří
900 mm tedy **0,95 os./s** pro dospělou a **0,69 os./s** pro smíšenou
populaci. Pro srovnání: náš pilotní běh 3 vozů dával přes jedny dveře
0,21–0,29 os./s, což je výrazně méně, ale tam vázala lávka, ne stupeň.

---

## 3b. Převodní tabulka pro standardní výškové rozdíly

Experiment měřil **jedinou výšku (750 mm)**. Tabulka níže ji rozšiřuje na
ostatní standardní výšky a je nutné číst, **které řádky jsou měřené a které
extrapolované**.

### Podklad pro extrapolaci

Jediné srovnání dvou výšek na **témže setupu** v literatuře, kterou publikace
cituje (Tabulka 1) — Fridolf et al. (2014), laboratoř, východ 1700 mm,
84 studentů 18–40 let, bez použití žebříků:

| výškový rozdíl | průtok [os./s] | čas na osobu |
|---|---|---|
| 700 mm | 0,491–0,536 | 1,95 s |
| 1400 mm | 0,228–0,301 | 3,78 s |

Zdvojnásobení výšky **zhruba půlí průtok**; přírůstek je 1,83 s na 0,700 m,
tedy **sklon ≈ 2,6 s/m**. To je jediné, co k závislosti na výšce máme, a
přenáší se z *malorozměrné laboratorní* studie se studenty na plnorozměrný
vlak. Absolutní průtoky se mezi těmito studiemi liší asi 2×, takže přenášet
lze rozumně jen **přírůstek**, ne absolutní hodnotu.

### Tabulka: zpoždění celkem (před + po) [s]

| případ | výška | bez omezení | děti 3–10 | nesoucí dítě | senioři 60+ | s omezením | podklad |
|---|---|---|---|---|---|---|---|
| vysoké nástupiště 760 mm | 490 mm | 0 | 0 | 0 | 0 | 0 | **měřeno**, typ 0 |
| nízké nástupiště 550 mm | 700 mm | 0 | 2,9 | 1,9 | 2,9 | 2,1 | extrapolace |
| **terén (experiment)** | **750 mm** | **0** | **3,0** | **2,0** | **3,0** | **2,25** | **měřeno**, typ 2, Tab. 11 |
| lávka, náš model | 1000 mm | 0,7 | 3,7 | 2,7 | 3,7 | 2,9 | extrapolace |
| kolejiště bez pomůcky | 1250 mm | 1,3 | 4,3 | 3,3 | 4,3 | 3,6 | extrapolace |

Výšky odvozené od podlahy Viaggio Comfort 1250 mm nad TK; nástupiště
550 a 760 mm dle TSI INF.

### Vážený průměr populace (složení dle Tabulky 2 publikace)

| výška | vážený průměr | podklad |
|---|---|---|
| 490 mm | **0,00 s** | měřeno |
| 700 mm | 0,63 s | extrapolace |
| **750 mm** | **0,67 s** | **měřeno** |
| **1000 mm** | **1,32 s** | extrapolace — **náš model** |
| 1250 mm | 1,97 s | extrapolace |

**Pro model s 1000 mm tedy 1,32 s jako jedna konstanta**, nebo hodnoty po
profilech ze sloupců výše. Nikoli 3 s.

### Nezávislá podpora směru

Pro velké výšky existují absolutní průtoky z tunelových experimentů, které
extrapolaci nezávisle podpírají:

- Oswald et al. (2010), VD **1150 mm**, 439 osob: 0,325 os./s
- Fridolf et al. (2016), VD **1400 mm**, 135 osob, částečně žebříky: 0,19–0,22 os./s

Obě leží hluboko pod Najmanové 0,95 os./s (900 mm dveře, 750 mm výška), což
je s rostoucím zpožděním konzistentní. Nejde ale o tentýž setup, takže je to
podpora **směru**, ne kalibrace hodnoty.

### Povrch působí stejně silně jako výška

Nález, který stojí za pozornost víc než extrapolace sama. Markos & Pollard
(2015), **týž experiment**, schůdky:

| poslední stupeň na | výška | průtok |
|---|---|---|
| nízké nástupiště | 380 mm | 0,69 os./s |
| terén (se stupátkem) | 410 mm | 0,34 os./s |

Prakticky **stejná výška, poloviční průtok**. Rozdíl nedělá výška, ale
**povrch** — nástupiště je rovná definovaná plocha, terén je štěrkové lože.

**Důsledek pro nás:** snížená evakuační lávka je rovná definovaná plocha,
tedy blíž nástupišti než terénu. Zpoždění z Tabulky 11, měřená při seskoku
na **terén**, jsou proto pro lávku pravděpodobně **konzervativní** — podle
tohoto srovnání možná až o faktor 2.

Extrapolace na výšku (nahoru) a konzervativnost povrchu (dolů) **působí
proti sobě** a jejich souhrnná chyba není z dostupných dat rozhodnutelná.
Jestli má být model v safety aplikaci na bezpečné straně, je vhodnější
nekrátit o povrch a extrapolaci na výšku ponechat.

---

## 4. Tři výhrady, které je nutné vzít v úvahu

### 4.1 Výškový rozdíl: 750 mm vs. našich 1000 mm

Experiment měřil **750 mm**. Náš model ICE3neo má podlahu na z = 1,5 a lávku
na z = 0,5, tedy **1000 mm**, o třetinu víc. Přepočet je v sekci 3b a stojí na
sklonu 2,6 s/m z Fridolf et al. (2014). Je to **extrapolace, ne měření** —
jediný stejno-setupový pár dvou výšek v literatuře, přenesený
z malorozměrné laboratoře na plnorozměrný vlak.

### 4.2 Jaký mechanismus model vlastně používá

Experiment typu 2 byl **volný seskok na terén** bez pomůcky. Pilotní model
řeší výškový rozdíl jinak, ale **konzistentně se seskokem** — ne rampou, jak
jsem původně tvrdil. Ověřeno po trojúhelnících navmesh:

| místnost | sklon | z | role |
|---|---|---|---|
| `..._up_ramp` | **90°** | 0,5 → 1,5 | samotný výškový rozdíl, ne pochozí rampa |
| `..._VYSTUP` | 0° | 0,5 | zdržení při sestupu, na úrovni lávky |

Jméno `up_ramp` je zavádějící — oba trojúhelníky jsou **svislé**. Je to
propojení mezi podlahou a úrovní lávky, ne plocha, po které se chodí.
Výškový rozdíl je tedy zastoupen **dobou zdržení v `VYSTUP`**, což je přesně
ta veličina, kterou tento dokument kvantifikuje.

> **Oprava:** dřívější verze tohoto dokumentu uváděla sklon 48° a
> doporučovala rampu revidovat. Ta hodnota vznikla z obálky místnosti
> (1,0 m převýšení na 0,9 m rozsahu x), ale 0,9 m je **šířka** té svislé
> plochy, ne vodorovný běh. Doporučení bylo bezpředmětné.

#### `VYSTUP` na úrovni lávky je záměr, ne nedodělek

Místnost `VYSTUP` je umístěná na úrovni lávky (z = 0,5) a s lávkou se stýká
přesně na y = 1,0678:

```
VYSTUP:  y = 0,9173 .. 1,0678    hloubka 0,1505 m
LAVKA:   y = 1,0678 .. 2,2678
```

Hloubka 0,15 m je **menší než průměr agenta** (0,457 m u dospělého), takže
agent stojící ve `VYSTUP` do místnosti nevejde a nutně **přesahuje na
lávku** — až 0,229 m z její 1,20 m šířky, tedy blokuje ~19 % průřezu.

Tím je sestupující osoba zároveň **překážkou pro ostatní**, což odpovídá
realitě: člověk slézající na úzkou lávku ji skutečně blokuje. Obstrukce je
tedy řešená **geometricky**, nikoli parametrem.

To nezávisle potvrzuje závěr sekce 3: kapacitu stupně zavádět netřeba,
protože omezení průchodnosti drží geometrie a steering.

### 4.3 Kalibrace je známě optimistická

Publikace sama v sekci 4.2.3 uvádí, že i **s** těmito parametry Pathfinder
u smíšené populace se seskokem **podhodnocoval** celkový evakuační čas:
*„for the HET group, a high variance in simulation results can be observed
over larger exit widths… the simulations underestimate the total evacuation
time"*. Na obrázku 16 (vpravo dole) leží experimentální křivka zřetelně nad
simulační.

To je pro safety aplikaci **nebezpečný směr chyby** a přesně ten failure
mode, který byl znám z tunelového modelu (podhodnocení v kongescovaných
scénářích). Přebíráme-li tuto kalibraci, dědíme i její optimismus.

---

## 5. Doporučené nastavení

### Varianta A — po profilech, věrná experimentu

**Rozhodnuto:** tři věkové skupiny (děti / dospělí / senioři), dělení podle
pohlaví zamítnuto. Závazná podoba profilů včetně rozdělení rychlosti a šířky
ramen je v [`01_code/config/occupant_profiles.yaml`](../01_code/config/occupant_profiles.yaml).

| profil | rychlost [m/s] | ramena [cm] | speed–density | zdržení před/po [s] |
|---|---|---|---|---|
| děti 3–10 | 1,32 ± 0,40 ⟨0,52; 2,12⟩ | 28,5 ± 3,5 ⟨25; 32⟩ | SFPE | 2,5 / 0,5 |
| dospělí 11–60 | 0,95 ± 0,25 ⟨0,64; 1,56⟩ | 45,7 ± 5,0 ⟨38; 58⟩ | **konstantní** | 0 / 0 |
| senioři 61+ | 0,70 ± 0,20 ⟨0,30; 1,10⟩ | 40,0 ± 4,4 ⟨31,2; 48,8⟩ | SFPE | 2,0 / 1,0 |

Všechna rozdělení jsou zkrácená normální. Co je měřené a co dopočítané:

| hodnota | provenience |
|---|---|
| dospělí: rychlost i ramena, obě zkrácení | **měřeno** (Najmanová Tab. 13) |
| děti: rychlost i σ | **měřeno** (Hamilton et al. 2017) |
| děti: ramena | **konstrukce** — z dvou hodnot 25 a 32 cm jako střed a polorozsah |
| senioři: střední rychlost 0,70 a ramena 40 cm | **měřeno** |
| senioři: obě σ | **konstrukce** — z variačního koeficientu (0,283 pro rychlost, 0,109 pro ramena) |

Dolní hranice rychlosti seniorů je zvednutá z −2 σ přesně na **0,30 m/s**,
tedy na hard filtr `WS_MIN_PHYSICAL`, aby vzorkování nevyrobilo řádek, který
by filtr pak zahodil.

#### Past, na kterou pozor: dvojí počítání kongesce

Rychlost dospělých 0,95 m/s je **měřená v uličce během zkoušek**, takže už
v sobě nese vliv front a lokální hustoty. Proto má `speed_density: constant`,
tedy **SFPE křivku vypnutou**. Kdyby se u ní SFPE zapnula, kongesce by se
počítala dvakrát a RSET by vyšel nadhodnocený.

Rychlosti dětí a seniorů jsou naopak **volné** rychlosti z literatury — u těch
SFPE křivka platit má. Ta asymetrie není nedodělek, je záměr publikace.

#### Původní tabulka publikace (pro srovnání)

Podle Tabulky 13 publikace, včetně rychlostí a šířek ramen:

| profil | šířka ramen [cm] | rychlost [m/s] | speed–density | před [s] | po [s] |
|---|---|---|---|---|---|
| bez omezení | 45,7 ± 5,0 | 0,94 ± 0,25 | konstantní | – | – |
| děti | 25 a 32 | 1,32 | SFPE | 2,5 | 0,5 |
| nesoucí dítě | 62 | 0,94 | konstantní | 1,5 | 0,5 |
| senioři | 40 | 0,70 | SFPE | 2,0 | 1,0 |
| s omezením | 71 | 0,94 | SFPE | 1,5 | 0,75 |

Rychlosti bez omezení jsou zkrácené normální rozdělení (průměr 0,95,
std 0,25, min 0,64, max 1,56 m/s). **Kapacitu stupně nastavovat netřeba** —
viz sekce 3.

Publikace navíc upravila stlačitelnost (squeeze factor 0,7 → 0,6) a
minimální průměr (0,33 → 0,5 m) pro nosiče dětí a osoby s berlemi.

### Varianta B — jedna konstanta, když profily nejsou k dispozici

Chceš-li zůstat u jedné hodnoty, použij **0,7 s** (vážený průměr) a nikoli
3 s — a v model cardu uveď, že platí pro složení populace dle Tabulky 2
publikace. Konzervativní alternativa je **3,0 s** jako hodnota **nejhorší
skupiny**, ale pak je nutné napsat, že to je horní obálka, ne střední
hodnota, jinak bude RSET systematicky nadhodnocený.

Doporučuji **A**. Profily už v modelu jsou (`oospo` nese OOSPO), zpoždění po
profilech je věrnější a navíc dá surogátu dvě smysluplné features
(`RatioPRM`, `RatioElderly`) reálný fyzikální kanál, kterým na RSET působí —
dnes jsou obě deklarované, ale bez mechanismu.

---

## 6. Co z toho jde do feature setu

Zavedeno do [`features_train.yaml`](../01_code/config/features_train.yaml):

| feature | rozsah | zdroj |
|---|---|---|
| `ExitDelayBeforeJump` | 0–2,5 s | měřeno, Tab. 11 a 13 |
| `ExitDelayAfterJump` | 0–1,0 s | měřeno, Tab. 11 a 13 |

`ExitStepCapacity` byla zavedena a **zase odstraněna** — u dveří 900 mm je
nezávazná, protože kapacitu drží geometrie a steering (sekce 3). Zjištění
je zaznamenané v `note` u `WidthDoor`.

Tím se `EgressStepTime` z derivovaných physics-informed features mění
z `TODO: kalibrovat` na hodnotu s empirickým podkladem. Vzorec zůstává
`step_time_model(StepDrop, RatioPRM, EgressMode)` — nově s tím, že
konstanty v něm jsou z Najmanové, ne odhad.

Vedlejší zisk: Tabulka 13 dává i **rychlosti chůze po profilech**, což je
podklad pro dosud nevzorkované behaviorální vstupy (`WSmean` a spol.) —
viz `features.md`, sekce 10.

---

## 6. Validace proti Tabulce 5: dosahujeme měřených intenzit?

Tabulka 5 publikace udává **průměrný průtok hlavním východem**. Pro naše
dveře 900 mm a seskok na volnou trať:

| šířka | HOM | **HET** |
|---|---|---|
| 900 mm | 0,95 os./s | **0,69 os./s** |

Naše populace je smíšená, takže **HET je ta kotva**. Náš výškový rozdíl je
navíc 1000 mm proti měřeným 750 mm, takže bychom měli být spíš mírně níž.

### Průměr za běh srovnávat nelze

Publikace měřila **jedny nasycené dveře** — 46 osob z jednoho vozu šlo
všech jedním hlavním východem, takže východ byl hrdlem po celou dobu. U nás
se 206 osob dělí na 6 nástupních dveří a většina se nikdy nenasytí; dveře
vozu oospo prošlo 9 osob a nasycení nedosáhnou ani teoreticky. Průměr za
běh proto vychází 0,05–0,30 os./s a **neměří kapacitu dveří, ale přítok
z uličky**.

Srovnatelná je **nejvyšší udržená intenzita** na nejzatíženějších dveřích,
v okně 20 s.

### Měřeno, souprava čelo+standard+gastro+oospo, 206 osob

| zdržení při seskoku | ø peak 20 s | **nejlepší dveře** | / HET | RSET |
|---|---|---|---|---|
| **3,00 s** *(současné nastavení)* | 0,35 | **0,45 os./s** | **0,65** | 702,0 s |
| 1,32 s *(extrapolace na 1000 mm, sekce 3b)* | 0,39 | 0,55 | 0,80 | 696,6 s |
| 0,67 s *(vážený průměr, měřeno při 750 mm)* | 0,44 | 0,65 | 0,94 | 696,9 s |
| 0,00 s *(horní mez)* | 0,51 | **0,70** | 1,01 | 685,8 s |

**Kapacita dveří v modelu publikaci odpovídá.** Bez zdržení dávají
nejzatíženější dveře 0,70 os./s proti HET 0,69, tedy shodu. Se zdržením
0,67 s, které publikace sama naměřila, vychází 0,65, tedy rozdíl 6 %.

**Se současnými 3 s jsme 35 % pod publikací.** To je ta nejsilnější
námitka proti té hodnotě, jakou zatím máme — sekce 2 ji odvozovala z Tab. 11
jako přestřelení 4,5×, tady se to projeví přímo na měřitelné intenzitě.

### Serializace přes VYSTUP neplatí

Očekával jsem, že zdržení jako `wait` uvnitř místnosti VYSTUP (0,15 × 0,90 m,
tedy na jednu osobu) tok serializuje na 1/zdržení, tedy 0,33 os./s při 3 s.
Měření to **vyvrací**: nejlepší dveře dávají při 3 s 0,45 os./s, tedy nad
tím stropem, takže VYSTUP pustí víc než jednu osobu zároveň. Vztah je
monotónní, ale ne 1/t.

### Pozor: na RSET to skoro nepůsobí

Změna zdržení z 3,00 na 0,67 s posune RSET o **0,7 %** (702,0 → 696,9 s), a
i úplné odstranění jen o 2,3 %. V tomto scénáři RSET dominuje **chůze
k exitům** na vzdálenost přes 190 m, ne vyprazdňování vlaku. Zdržení je
tedy otázka věrnosti **v místě dveří**, ne hlavní páka na RSET — což ale
platí jen dokud jsou exity daleko. Ve scénáři s blízkými exity, kde
rozhoduje vyprázdnění soupravy, se poměr obrátí a ta 35% chyba v intenzitě
se do RSET propíše.

