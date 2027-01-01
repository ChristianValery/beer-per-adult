# Recorded beer consumption per adult

[![Tests](https://github.com/ChristianValery/beer-per-adult/actions/workflows/tests.yml/badge.svg)](https://github.com/ChristianValery/beer-per-adult/actions/workflows/tests.yml)

How has recorded beer consumption per adult changed since the 1960s in Cameroon, Germany and Belgium, and what can really be concluded from the comparison?

**[Open the interactive application](https://beer-per-adult.streamlit.app/)** · [Résumé en français](#résumé-en-français)

![Recorded beer consumption per adult in Cameroon, Germany and Belgium, 1961-2022](docs/levels.png)

## Results

1. **Germany and Belgium have been declining for about fifty years.** Since their peaks of the 1970s, recorded consumption has fallen by 49% in Germany and 58% in Belgium. These figures cross changes of source, but the decline also appears within each period.
2. **Cameroon has no single trend.** Consumption rose until 1985, then fell until the end of the 1990s. No change of trend is established since 2000.
3. **Levels have moved closer since 2000, but Cameroon is not catching up.** Recorded consumption per adult in Germany was 3.3 times that of Cameroon in 2000 and 2.0 times in 2022, because it declined in Germany. Most of this happened before 2013.
4. **The decline seen in Germany and Belgium is not the rule worldwide.** Among the 165 countries that can be compared since 2000, the average rate is positive in 109 and negative in 56. A trend is statistically established in only nine of them, including Germany and Belgium.
5. **No worldwide convergence is established.** Between 2000-2004 and 2018-2022, the relative dispersion between countries changes by -3% (95% interval: -10% to +8%). The convergence of the three main countries does not extend to the world.
6. **A change of source explains part of the story.** More than a third of the fall in the ratio of Germany to Cameroon since 1961 comes from the single step between 1999 and 2000, when the data source changes.

The WHO has since revised its values from 2000 onwards. The conclusions about that period hold with the revised values too, with one exception: the decline of Belgium since 2000, taken alone, is no longer statistically established.

![World map of the change in recorded beer consumption per adult since 2000](docs/change_map.png)

The application shows this map and the level of every year since 1961. Countries recorded as zero, without data, or whose source changes after 2000 are shown apart.

It also ranks countries, continents and subregions, by level (mean of 2018-2022) or by change since 2000. A region is described by its median country, which is not the consumption of its average adult: that would require the population of each country.

## What cannot be concluded

- **Total consumption.** The indicator covers *recorded* alcohol. Most home-made drinks escape it, and their share differs between countries.
- **The size of the change across 2000.** All countries studied change source that year. Trends are therefore fitted separately before and after.
- **Causes.** Crises, prices or habits are hypotheses; nothing here tests them.
- **The absence of convergence.** Not established does not mean disproved: a moderate convergence remains possible. Countries recorded as zero or whose source changes are left out, and each country counts the same, whatever its population.

## Method

| Notebook | Question | Main tools |
|---|---|---|
| [1. Data quality](notebooks/01_quality.ipynb) | Which variations come from the source or the method? | Documented sources, jumps, suspect zeros, comparison with national statistics |
| [2. Trends by country](notebooks/02_countries.ipynb) | When did consumption rise and fall? | Piecewise log-linear trends, breaks chosen by BIC, autocorrelated errors, simulations |
| [3. Comparison](notebooks/03_comparison.ipynb) | Do levels converge? | Ratios, dispersion of logs, indices, with and without the period before 2000 |
| [4. World](notebooks/04_world.ipynb) | Where does consumption rise or fall, and do countries converge? | Trend tests by simulation, correction for multiple tests, dispersion with bootstrap, robustness checks |

Suspect values are flagged, never corrected or interpolated.

## Run the project

You need Git and Python 3.11 or later. Run every command from the project folder.

**1. Get the code and create an environment**

```
git clone https://github.com/ChristianValery/beer-per-adult.git
cd beer-per-adult
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

or on macOS and Linux:

```bash
source .venv/bin/activate
```

**2. Install, download and check**

```
python -m pip install -e ".[dev]"
python -m beer_per_adult.download
python -m beer_per_adult.checks
python -m pytest
```

The installation can take several minutes. The third command compares the data with known values and should end with `All control values match.`

**3. Run the notebooks and the application**

```
python -m nbconvert --to notebook --execute --inplace notebooks/01_quality.ipynb notebooks/02_countries.ipynb notebooks/03_comparison.ipynb notebooks/04_world.ipynb
python -m streamlit run app/streamlit_app.py
```

**If the numbers differ.** The published results use the data updated on 22 May 2026. The source is expected to change around May 2027. The check above then reports the differences; the notebooks in this repository keep the original results.

## Structure

```
src/beer_per_adult/   download, cleaning, checks, analysis, rankings, figures, country outlines
notebooks/            the four studies, with their results
app/                  Streamlit application
tests/                offline tests, on fictitious data
docs/                 figures of this page
data/                 created by the download, not included
```

## Data and licences

- **Code:** [MIT licence](LICENSE).
- **Data:** not included and not covered by that licence. World Health Organization, Global Health Observatory (2026), with minor processing by [Our World in Data](https://ourworldindata.org/grapher/beer-consumption-per-person). They remain subject to the [WHO terms of use](https://www.who.int/about/policies/publishing/data-policy/terms-and-conditions). The WHO does not endorse this project.
- **Country outlines:** `world.geojson` is simplified from [Natural Earth](https://www.naturalearthdata.com/) 5.1.2 (public domain). Its borders are those of Natural Earth, not a position of this project.
- **Unit:** litres of pure alcohol per adult aged 15 and over. Litres of beer are an equivalent at 5% alcohol, not the volume actually drunk.

## Résumé en français

**Question.** Comment la consommation enregistrée de bière par adulte a-t-elle évolué depuis les années 1960 au Cameroun, en Allemagne et en Belgique, et que peut-on réellement conclure de la comparaison ?

**Résultats**

- En Allemagne et en Belgique, elle baisse depuis environ cinquante ans : -49 % et -58 % par rapport aux maximums des années 1970.
- Au Cameroun, elle augmente jusqu'en 1985, puis baisse jusqu'à la fin des années 1990. Depuis 2000, aucun changement de tendance n'est établi.
- Les niveaux se rapprochent depuis 2000, mais le Cameroun ne rattrape pas l'Europe : ce sont l'Allemagne et la Belgique qui baissent.
- Dans le monde, la baisse n'est pas la règle : parmi les 165 pays comparables depuis 2000, le taux moyen est positif dans 109 et négatif dans 56. Mais une tendance n'est statistiquement établie que dans neuf pays. Aucune convergence mondiale n'est établie.
- Plus d'un tiers de la réduction du rapport entre l'Allemagne et le Cameroun depuis 1961 vient d'un changement de source, entre 1999 et 2000.

**Limites.** Les boissons artisanales échappent en grande partie à l'indicateur, et les causes restent des hypothèses.

**[Ouvrir l'application](https://beer-per-adult.streamlit.app/)** (en anglais)
