# agile-forecast

A week-ahead forecast of [Octopus Agile](https://octopus.energy/smart/agile/) half-hourly electricity prices for every region of Great Britain.

It predicts the day-ahead wholesale price from public forecasts of demand, wind and solar, nuclear output, gas prices and the weather in Britain and nearby countries, then applies each region's Agile formula.

## Credit

The model is a port of [AgilePredict](https://github.com/fboundy/agile_predict) by fboundy, used under the MIT licence. `agile_forecast/agilepredict.py` follows its steps exactly: given the same inputs, it produces the same prices, which has been checked against AgilePredict's own output.

One input is new: a forecast of Germany's residual load, its demand less its wind and solar, which moves the price that Britain's interconnectors bring. `agile_forecast/continent.py` makes it from the weather forecast at each run. An archive without it gives AgilePredict's model unchanged.

This project adds a command-line interface in place of the web application, an archive of each run's inputs so that later training sees them as they were, and fallbacks for missing inputs.

## Usage

Requires Python 3.12.

```sh
uv venv --python 3.12 .venv && uv pip install -r requirements.txt -e .
.venv/bin/agile-forecast --help
```

| Command | Purpose |
|---|---|
| `backfill` | Fill an empty archive with past inputs from public sources |
| `backfill-continent` | Add what the forecast of Germany's residual load needs to an archive that has the rest |
| `update` | Fetch the latest inputs, train, and write a forecast file for each region |
| `score` | Test the model on the past, training and predicting as if on each day |
| `files` | Write each region's published Agile prices as static files |
| `why` | Write what moved each day's price away from the usual, and what powered Britain |
| `health` | Report the age of the prices, the forecast and the model |

`train` and `predict` in `agile_forecast/model.py` are the only functions the rest of the code depends on, so another model can replace this one.

## Data sources

| Data | Source | Terms |
|---|---|---|
| Demand, wind, solar, plant availability, day-ahead auction prices | [NESO](https://www.neso.energy/data-portal) | NESO Open Data Licence |
| Demand, wind farm and nuclear output, interconnector flows | [Elexon](https://bmrs.elexon.co.uk) | BMRS data licence |
| Weather | [Open-Meteo](https://open-meteo.com) | CC BY 4.0; free tier for non-commercial use |
| French nuclear output | RTE, via [ODRÉ](https://odre.opendatasoft.com) | Licence Ouverte 2.0 |
| Germany's residual load | Bundesnetzagentur \| [SMARD.de](https://www.smard.de) | CC BY 4.0 |
| Generation mix and carbon intensity, for `why` | [Carbon Intensity API](https://carbonintensity.org.uk) | CC BY 4.0 |
| Gas price | [National Gas](https://data.nationalgas.com) | Published as open data |
| Agile prices | [Octopus Energy](https://developer.octopus.energy) | Public API |

Contains BMRS data © Elexon Limited copyright and database right 2026. Supported by National Energy SO Open Data.

## Licence

MIT. See `LICENSE`.
