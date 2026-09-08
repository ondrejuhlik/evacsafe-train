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

Při 800 osobách a kapacitě stupně 2 to není zanedbatelný rozdíl — zpoždění
se řadí do série, takže paušální 3 s přidá řádově stovky sekund k RSET.

---

## 3. Podstatnější než zpoždění: kapacita stupně

Sekce 4.1.1 publikace popisuje, že samotná výška stupně v Pathfinderu
**neovlivňuje pohyb ani rychlost agentů** — *„the step itself in Pathfinder
does not affect the motion or speed of the agents (such a step serves mainly
for illustration purposes)"*. To je přesně problém, který řešíš.

Najmanová et al. proto zavedli **tři** úpravy, ne jednu:

1. **Kapacita stupně = 2 osoby** — nejvýše dvě osoby seskakují současně.
   Zdůvodnění: ani při nejširším východu 1340 mm nebyly pozorovány více než
   dvě osoby seskakující zároveň.
2. Zpoždění **před** seskokem, podle profilu.
3. Zpoždění **po** seskoku, podle profilu.

**Propustnost omezuje bod 1, ne body 2–3.** Paušální zpoždění bez omezení
kapacity se chová jinak: agenti se zdrží každý sám za sebe, ale mohou
procházet libovolně mnoho zároveň. Doporučuji nastavit obojí.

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

## 4. Tři výhrady, které je nutné vzít v úvahu

### 4.1 Výškový rozdíl: 750 mm vs. našich 1000 mm

Experiment měřil **750 mm**. Náš model ICE3neo má podlahu na z = 1,5 a lávku
na z = 0,5, tedy **1000 mm**, o třetinu víc. Zpoždění z Tabulky 11 jsou
proto **dolní odhad**; publikace vztah zpoždění na výšce nemeří a
extrapolace na 1,0 m není podložená.

### 4.2 Jiný mechanismus: seskok na terén vs. rampa

Experiment typu 2 byl **volný seskok na terén** bez jakékoli pomůcky.
Náš pilotní model má mezi podlahou a lávkou **rampu**: místnost
`ICE3neo_2trida_celo_up_ramp` je dlouhá 0,9 m a překonává 1,0 m, tedy sklon
**48°**. To není ani experimentální 22° schůdek, ani volný seskok — je to
geometrie, kterou publikace nepokrývá.

Doporučení: rozhodnout, co model má představovat.

- Má-li to být **seskok na lávku**, jsou hodnoty z Tabulky 11 správný
  podklad, ale rampa by se měla nahradit stupněm o dané výšce.
- Má-li to být **schůdek nebo výsuvný stupátko**, patří sem hodnoty pro
  typ 1 (schůdky 22°), kde publikace naopak žádné dodatečné zpoždění
  nezaváděla — *„exiting to a platform or using stairs can be simulated
  using standard Pathfinder tools"*.

Sklon 48 ° je fyzikálně na hranici chůze a stojí za revizi bez ohledu na
zpoždění.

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

Podle Tabulky 13 publikace, včetně rychlostí a šířek ramen:

| profil | šířka ramen [cm] | rychlost [m/s] | speed–density | před [s] | po [s] |
|---|---|---|---|---|---|
| bez omezení | 45,7 ± 5,0 | 0,94 ± 0,25 | konstantní | – | – |
| děti | 25 a 32 | 1,32 | SFPE | 2,5 | 0,5 |
| nesoucí dítě | 62 | 0,94 | konstantní | 1,5 | 0,5 |
| senioři | 40 | 0,70 | SFPE | 2,0 | 1,0 |
| s omezením | 71 | 0,94 | SFPE | 1,5 | 0,75 |

Plus **kapacita stupně 2**. Rychlosti bez omezení jsou zkrácené normální
rozdělení (průměr 0,95, std 0,25, min 0,64, max 1,56 m/s).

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
| `ExitStepCapacity` | 1–3 os. | měřeno, sekce 4.1.1 |

Tím se `EgressStepTime` z derivovaných physics-informed features mění
z `TODO: kalibrovat` na hodnotu s empirickým podkladem. Vzorec zůstává
`step_time_model(StepDrop, RatioPRM, EgressMode)` — nově s tím, že
konstanty v něm jsou z Najmanové, ne odhad.

Vedlejší zisk: Tabulka 13 dává i **rychlosti chůze po profilech**, což je
podklad pro dosud nevzorkované behaviorální vstupy (`WSmean` a spol.) —
viz `features.md`, sekce 10.
