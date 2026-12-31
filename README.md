# COVID-19 SIR Model Estimation

SIR model estimation on the JHU CSSE COVID-19 dataset.

This repository started in March 2020 as a community effort to fit a simple
SIR model to the first weeks of the pandemic. It has been revised in
December 2026 against the full record. See [REVISION.md](REVISION.md) for
what changed and why.

## Usage

Dependencies are resolved with [Pipenv](https://pipenv.kennethreitz.org/en/latest/)
or pip:

```
$ pip install numpy scipy pandas matplotlib
$ python solver.py --countries Italy --prediction-days 90
```

Options
```
usage: solver.py [-h] [--countries COUNTRY_CSV] [--download-data]
                 [--start-date START_DATE] [--prediction-days PREDICT_RANGE]
                 [--S_0 S_0] [--I_0 I_0] [--R_0 R_0]
                 [--beta-window BETA_WINDOW]

  --countries COUNTRY_CSV   Countries on CSV format. Must match JHU names.
  --download-data           Download fresh data, then run (default: on)
  --start-date START_DATE   Start date MM/DD/YY, default first day available
  --prediction-days N       Days to project, default 150
  --S_0 S_0                 Initial susceptible. Defaults to the country
                            population from data/population.csv
  --I_0 I_0                 Initial infected, default 2
  --R_0 R_0                 Initial recovered, default 0
  --beta-window BETA_WINDOW Days per beta window, default 14
  --backtest DAYS           Hold out the last DAYS, fit on the rest and report
                            the projection error for those days
```

## Checking it

The model reports its own fit error and can check itself out of-sample:

```
$ python solver.py --countries Italy --backtest 90
```

This fits on everything except the last 90 days, then prints projected versus
actual cumulative cases at +30, +60, +90 days. It is the number the 2020
version never reported.

## What the model does

A standard SIR, in population fractions, with `beta` piecewise-constant over
`--beta-window` days and fitted jointly with `gamma`. The plot shows the fit
over the history and a projection that holds `beta` at the last fitted
window. The projection is a scenario, not a forecast: `beta` is set by
behaviour and policy, and no model can read the next value from case counts.

## Data Sources

- [CSSEGISandData/COVID-19](https://github.com/CSSEGISandData/COVID-19)
- Population: `data/population.csv` (194 countries)
