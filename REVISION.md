# 2026 revision: what changed and why

This is a rework of `solver.py` made in December 2026, six years after the
model was written. It is not a correction of anyone's work from March 2020 —
nobody had the data in March 2020, that was the point of the exercise. It is
what the same code looks like when it is checked against what actually
happened, and when the two things that made its projections meaningless are
fixed.

## What the 2020 model did

A constant-parameter SIR, fitted to cumulative confirmed cases with
`S_0 = 75,000`, `I_0 = 2`, `R_0 = 10`, over a window starting 22 Jan 2020 and
projecting 150 days. The fitted `beta` and `gamma` were two scalars for the
whole run.

Two hard limits made any projection from it wrong on the day it was printed:

1. **`S_0 = 75,000` was a hard ceiling on cumulative infections.** Italy
   crossed 75,000 confirmed cases on 29 March 2020 and ended 2021 at 5.6
   million. From 29 March onward the model could not, arithmetically, be
   right about anything. (The same number also appears in the README as the
   default, so every run had it.)
2. **`beta` was constant.** A constant `beta` cannot represent growth *and* a
   plateau. Fitting it to the growth phase and rolling it forward is an
   unmitigated-epidemic projection, which is why the committed Italy plot
   shows a peak of ~11,700 in late March and the epidemic over by April,
   against an actual peak of 805,947 on 22 November 2020.

There was also a numerical problem that is worth recording: at the defaults
(`beta = gamma = 0.001`, `S_0 = 75,000`), the ODE overflows on the first
`solve_ivp` call, `minimize` receives `NaN`, never moves, and the program
prints `beta=0.00100000, gamma=0.00100000, r0:1.00000000`. The committed code
could not reproduce the committed `Italy.png`.

Finally, `solver.py` at HEAD carried a `dR` term of `max(0, 1 - (dS + dI))`
instead of `gamma * I` (introduced in April 2020 by a different contributor).
In counts that adds one recovery per day to the real term and breaks
`S + I + R` conservation. The original March 2020 code (`gamma * I`) was
correct.

## What this revision does

1. **`S_0` defaults to the country population** from `data/population.csv`
   (a new file, 194 countries, sourced from the OWID population column).
   The model runs in fractions, so `beta` is per-day and `R0 = beta / gamma`
   is dimensionless. `--S_0` still overrides it.
2. **`beta` is piecewise constant**, one value per `--beta-window` days
   (default 14), fitted jointly with `gamma`. This is the change that lets
   the model produce growth and a plateau; the fit to Italy's full 1,143-day
   record reaches log10 RMSE 0.11 on cumulative cases.
3. **The loss is on `log10(cumulative)`**, not on RMSE of active cases and
   recovered. In 2020 the loss put weight 0.9 on the JHU `recovered` series,
   the noisiest and most definition-dependent column in the dataset.
4. **The province aggregation is rewritten.** The 2020 version used
   `np.asfarray` (removed in NumPy 2.0), compared each row only with its
   immediate successor, and skipped the last row of the file. The new one
   groups by `Country/Region` and sums in one pass.
5. **The plot is labelled for what it is.** The projection holds `beta` at
   the last fitted window and the caption says so: a scenario, not a
   forecast. The old plot showed a single line with no such disclaimer.
6. **`matplotlib` uses the `Agg` backend**, so the script runs headless.

## What this revision does NOT do

- It does not make the model a forecast. With `beta` frozen at the last
  window, the projection is a scenario; with `beta` fitted per window, the
  fit is a description. There is no way to know the next `beta` from this
  model, because `beta` is a property of behaviour and policy, not of the
  virus.
- It does not add an exposed/latent compartment, age structure, or
  hospitalisation lag. Those make the model better and much larger; the
  point here is to fix what made the original numbers wrong, not to rebuild
  it.

## How to reproduce

```
pip install numpy scipy pandas matplotlib
python solver.py --countries Italy --prediction-days 90
```

It downloads the JHU global series, aggregates provinces, fits, and writes
`modelSIR_Italy.png`.

## A note on the timing of this change

This exists because the data now exists. A constant-`beta` SIR fitted to
three weeks of Italian case counts in March 2020 was the standard method at
the time and its R0 estimate (2.5-3) was right. The error was in the
extrapolation, and no version of this code could have done better without
knowing that a national lockdown was about to change `beta` by a factor of
forty — which, to be fair, was the news of the day, but not something a
two-parameter fit could represent.
