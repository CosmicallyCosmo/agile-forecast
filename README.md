# agile-forecast

A week-ahead forecast of [Octopus Agile](https://octopus.energy/smart/agile/) half-hourly electricity prices for every region of Great Britain. It makes the forecast on [agiledashboard.co.uk](https://www.agiledashboard.co.uk), which also shows [how accurate it has been](https://www.agiledashboard.co.uk/accuracy).

## Credit

The model is based on [AgilePredict](https://github.com/fboundy/agile_predict) by fboundy, used under the MIT licence. `agile_forecast/agilepredict.py` is a port of its steps. The forecast also uses Amazon's [Chronos-3](https://huggingface.co/amazon/chronos-3-small), under the Apache License 2.0.

## How it works

It forecasts the wholesale price of each half hour, then applies each region's Agile formula.

1. **Inputs.** Each run fetches public forecasts of demand, wind, solar, power station availability and weather, with gas prices, French nuclear output and recent wholesale prices. It keeps them in an archive, so that later training sees them as they were.
2. **Residual load.** Small models forecast how much power Britain, Germany and France will need beyond their own wind and solar, from three weather models.
3. **The shape of the day.** Each half hour is compared with the rest of its day, as storage and power stations plan around the whole day.
4. **Two sets of tree models.** One learns from the last 60 days. The other learns from up to two years, with prices as a multiple of the gas price. Their forecasts are averaged.
5. **Chronos-3.** This pretrained model reads the last year of prices beside the main inputs. Its forecast is averaged with that of the trees, for prices that aren't out yet.
6. **Recent miss.** The last forecast's miss is carried forward, and fades.
7. **Range.** The range around each price is set from how far out past forecasts were, by days ahead.

Once the morning's hourly auction is out, its prices take the place of the model's for the next day.

It also writes:

- **EDF FreePhase Dynamic prices**, by putting the same wholesale forecast through EDF's formula.
- **The chance of free hours on FreePhase**, from two small logistic regressions on demand, wind, sun and recent prices. It covers only the free hours that come from low wholesale prices.

If an input is missing, the forecast is made without it or from another source, and says so.

## Things tried

Helped, and in use:

- Learning from two years as well as 60 days
- Prices as a multiple of the gas price
- Residual loads of Britain, Germany and France
- The shape of the day
- Averaging with Chronos-3

Didn't clearly help, so not in use:

- A separate model for EDF's hourly auction
- Correcting the price for past misses beyond the last one
- Pushing the forecast further when prices are changing fast
- The day of the week, beyond weekends and bank holidays
- A larger size of Chronos-3
- A third model, TabICLv2, in the average
- Several other inputs and models for the chance of free hours

Kept beside the live forecast, to be judged on new days:

- A range that widens and narrows with the price
- Adjustments to the forecast when prices are low

## Usage

Requires Python 3.12.

```sh
uv venv --python 3.12 .venv && uv pip install -r requirements.txt -e .
.venv/bin/agile-forecast --help
```

Fill an empty archive with `backfill`, `backfill-continent` and `backfill-residual`. Then run `update` a few times a day: it fetches the latest inputs, trains, and writes a forecast file for each region. `score` tests the model on the past.

Chronos-3 is optional. To use it, put its weights in the folder that `update` runs in, or set `AGILE_CHRONOS` to their path, and set `AGILE_SHOW_CHRONOS=1`:

```sh
curl -fL -o chronos-3.safetensors https://huggingface.co/amazon/chronos-3-small/resolve/970fce788f2d59b637d65c748afc6e6ee580a14c/model.safetensors
echo "db823149c223b1c164acac77a93ad1878589a5ba95d89d74ca56c6f2e97dd6d4  chronos-3.safetensors" | sha256sum -c
```

## Public API

`https://api.agiledashboard.co.uk/api/C` gives the forecast for a region by its letter, in the shape of AgilePredict's API. It is for personal, non-commercial use, on [these terms](https://www.agiledashboard.co.uk/forecast-api).

## Data sources

| Data | Source | Terms |
|---|---|---|
| Demand, wind, solar, plant availability, day-ahead auction prices | [NESO](https://www.neso.energy/data-portal) | NESO Open Data Licence |
| Demand, wind farm and nuclear output, interconnector flows, and plant availability when NESO's is old | [Elexon](https://bmrs.elexon.co.uk) | BMRS data licence |
| Weather | [Open-Meteo](https://open-meteo.com) | CC BY 4.0; free tier for non-commercial use |
| French nuclear output, demand, wind and solar | RTE, via [ODRÉ](https://odre.opendatasoft.com) | Licence Ouverte 2.0 |
| Germany's residual load | Bundesnetzagentur \| [SMARD.de](https://www.smard.de) | CC BY 4.0 |
| Generation mix and carbon intensity, for `why` | [Carbon Intensity API](https://carbonintensity.org.uk) | CC BY 4.0 |
| Gas price | [National Gas](https://data.nationalgas.com) | Published as open data |
| FreePhase Dynamic prices | [EDF](https://www.edfenergy.com) | Public API |
| Agile prices | [Octopus Energy](https://developer.octopus.energy) | Public API |
| Bank holidays of England and Wales | [GOV.UK](https://www.gov.uk/bank-holidays) | Open Government Licence v3.0 |

Contains BMRS data © Elexon Limited copyright and database right 2026. Supported by National Energy SO Open Data.

## Licence

MIT. See `LICENSE`. `agile_forecast/chronos_model.py` is a changed part of Amazon's chronos-forecasting, under the Apache License 2.0: see `agile_forecast/chronos_LICENSE.txt`.
