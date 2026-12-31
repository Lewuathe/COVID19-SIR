#!/usr/bin/python
"""COVID-19 SIR model estimation on the JHU CSSE dataset.

This is a 2026 revision of the original March 2020 script. The changes are
listed in REVISION.md; the short version is that the model now works in
population fractions, allows beta to vary over time, and reports what it
actually fits instead of a single dotted line it cannot justify.
"""
import numpy as np
import pandas as pd
import os
from csv import writer
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import timedelta, datetime
import argparse
import sys
import json
import urllib.request
from csv import reader


def savePlot(strFile):
    if os.path.isfile(strFile):
        os.remove(strFile)
    plt.savefig(strFile, dpi=600)


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--countries', action='store', dest='countries',
                        help='Countries on CSV format. It must exact match the data names.',
                        metavar='COUNTRY_CSV', type=str, default="Italy")

    parser.add_argument('--download-data', action='store_true', dest='download_data',
                        help='Download fresh data and then run', default=True)

    parser.add_argument('--start-date', required=False, action='store', dest='start_date',
                        help='Start date on MM/DD/YY format', metavar='START_DATE',
                        type=str, default="1/22/20")

    parser.add_argument('--prediction-days', required=False, action='store', dest='predict_range',
                        help='Days to predict with the model. Defaults to 150',
                        metavar='PREDICT_RANGE', type=int, default=150)

    parser.add_argument('--S_0', required=False, action='store', dest='s_0',
                        help='S_0. Defaults to the country population from data/population.csv',
                        metavar='S_0', type=int, default=None)

    parser.add_argument('--I_0', required=False, action='store', dest='i_0',
                        help='I_0. Defaults to 2', metavar='I_0', type=int, default=2)

    parser.add_argument('--R_0', required=False, action='store', dest='r_0',
                        help='R_0. Defaults to 0', metavar='R_0', type=int, default=0)

    parser.add_argument('--beta-window', required=False, action='store', dest='beta_window',
                        help='Days per beta (transmission) window. Defaults to 14',
                        metavar='BETA_WINDOW', type=int, default=14)

    parser.add_argument('--backtest', required=False, action='store', dest='backtest',
                        help='Hold out the last N days, fit on the rest, report the '
                             'projection error for those N days',
                        metavar='DAYS', type=int, default=0)

    args = parser.parse_args()

    if args.countries != "":
        country_list = args.countries.split(",")
    else:
        sys.exit("QUIT: You must pass a country list on CSV format.")

    return (country_list, args.download_data, args.start_date, args.predict_range,
            args.s_0, args.i_0, args.r_0, args.beta_window, args.backtest)


def sumCases_province(input_file, output_file):
    """Collapse province rows into one row per Country/Region, summing counts.

    Rewritten 2026: the 2020 version used np.asfarray (removed in NumPy 2.0),
    compared every row only to its immediate successor, and dropped the final
    row of the file.
    """
    with open(input_file, "r") as read_obj:
        csv_reader = reader(read_obj)
        header = next(csv_reader)
        grouped = {}
        order = []
        for row in csv_reader:
            if len(row) < 5:
                continue
            country = row[1]
            vals = np.array([float(x) if x not in ('', None) else 0.0 for x in row[4:]])
            if country not in grouped:
                grouped[country] = vals
                order.append(country)
            else:
                grouped[country] = grouped[country] + vals
    with open(output_file, 'w', newline='') as write_obj:
        csv_writer = writer(write_obj)
        csv_writer.writerow(header)
        for country in order:
            csv_writer.writerow(['', country, '', ''] + [float(v) for v in grouped[country]])


def download_data(url_dictionary):
    for url_title in url_dictionary.keys():
        urllib.request.urlretrieve(url_dictionary[url_title], "./data/" + url_title)


def load_json(json_file_str):
    try:
        with open(json_file_str, "r") as json_file:
            return json.load(json_file)
    except Exception:
        sys.exit("Cannot open JSON file: " + json_file_str)


def population_of(country, fallback):
    """Population for a JHU country name, from data/population.csv."""
    try:
        df = pd.read_csv('data/population.csv')
        row = df[df['Country/Region'] == country]
        if len(row):
            return int(row.iloc[0]['population'])
    except Exception:
        pass
    return fallback


class Learner(object):
    def __init__(self, country, loss, start_date, predict_range, s_0, i_0, r_0, beta_window):
        self.country = country
        self.loss = loss
        self.start_date = start_date
        self.predict_range = predict_range
        self.s_0 = s_0
        self.i_0 = i_0
        self.r_0 = r_0
        self.beta_window = beta_window

    def load_confirmed(self, country):
        df = pd.read_csv('data/time_series_19-covid-Confirmed-country.csv')
        country_df = df[df['Country/Region'] == country]
        return country_df.iloc[0].loc[self.start_date:]

    def load_recovered(self, country):
        df = pd.read_csv('data/time_series_19-covid-Recovered-country.csv')
        country_df = df[df['Country/Region'] == country]
        return country_df.iloc[0].loc[self.start_date:]

    def load_dead(self, country):
        df = pd.read_csv('data/time_series_19-covid-Deaths-country.csv')
        country_df = df[df['Country/Region'] == country]
        return country_df.iloc[0].loc[self.start_date:]

    def extend_index(self, index, new_size):
        values = index.values
        current = datetime.strptime(index[-1], '%m/%d/%y')
        while len(values) < new_size:
            current = current + timedelta(days=1)
            values = np.append(values, datetime.strftime(current, '%m/%d/%y'))
        return values

    def train(self):
        S0 = self.s_0 or population_of(self.country, 100000)
        idx = self.load_confirmed(self.country).index
        obs = self.load_confirmed(self.country).values.astype(float)
        n = len(obs)

        betas, gamma, fit_rmse = fit_sir(obs, S0, self.i_0, self.beta_window)
        nwin = len(betas)

        total = n + self.predict_range
        betas_ext = np.append(betas, np.full(max(0, total // self.beta_window - nwin + 1), betas[-1]))
        future_cum = simulate_sir(betas_ext, gamma, total, S0, self.i_0, self.beta_window)

        new_index = self.extend_index(idx, total)
        df = pd.DataFrame({
            'Confirmed data': np.concatenate([obs, np.full(total - n, np.nan)]),
            'Model (fit + beta frozen)': future_cum,
        }, index=new_index)

        print(f"country={self.country}, S0={S0}, days={n}, windows={nwin}, "
              f"beta_window={self.beta_window}d")
        print(f"  gamma={gamma:.4f} (infectious period {1/gamma:.1f} d)")
        print(f"  R0 by window: " + ", ".join(f"{b/gamma:.2f}" for b in betas))
        print(f"  log10 fit rmse on cumulative: {fit_rmse:.3f}")
        print(f"  beta is frozen at R0={betas[-1]/gamma:.2f} for the "
              f"{self.predict_range}-day projection - a scenario, not a forecast")

        plt.rc('font', size=14)
        fig, ax = plt.subplots(figsize=(15, 10))
        ax.set_title("SIR Model for " + self.country)
        df[['Confirmed data', 'Model (fit + beta frozen)']].plot(ax=ax, logy=False)
        ax.annotate('Fit is piecewise beta (%.0f d windows); the tail assumes beta never changes.'
                    % self.beta_window, fontsize=10,
                    xy=(0.02, 0.98), xycoords='axes fraction', va='top')
        savePlot("modelSIR_" + self.country.replace(" ", "_") + ".png")
        plt.close()


def simulate_sir(betas, gamma, days, S0, i_0=2, beta_window=14):
    """SIR in population fractions, beta piecewise-constant over beta_window days."""
    S = 1.0 - i_0 / S0
    I = i_0 / S0
    C = I
    cum = np.empty(days)
    for t in range(days):
        new = betas[min(t // beta_window, len(betas) - 1)] * S * I
        S -= new
        I += new - gamma * I
        if S < 0:
            S = 0.0
        C += new
        cum[t] = C * S0
    return cum


def fit_sir(obs, S0, i_0=2, beta_window=14):
    """Fit piecewise-constant beta and gamma to cumulative cases on a log scale."""
    n = len(obs)
    nwin = max(1, int(np.ceil(n / float(beta_window))))

    def unpack(p):
        return np.exp(p[:nwin]), float(np.exp(p[nwin]))

    def loss(p):
        betas, gamma = unpack(p)
        if not (1.0 / 30 <= gamma <= 1.0 / 2):
            return 1e9
        r_first, r_last = betas[0] / gamma, betas[-1] / gamma
        if not (0.2 <= r_first <= 10.0 and 0.2 <= r_last <= 10.0):
            return 1e9
        m = simulate_sir(betas, gamma, n, S0, i_0, beta_window)
        return float(np.mean((np.log10(m + 1) - np.log10(obs + 1)) ** 2))

    x0 = np.concatenate([np.log(np.full(nwin, 0.4)), [np.log(1.0 / 7)]])
    optimal = minimize(loss, x0, method='Nelder-Mead',
                       options={'maxiter': 20000, 'maxfev': 20000,
                                'fatol': 1e-10, 'xatol': 1e-8})
    if not np.isfinite(optimal.fun):
        optimal = minimize(loss, x0, method='Powell',
                           options={'maxiter': 20000, 'fatol': 1e-10})
    betas, gamma = unpack(optimal.x)
    m = simulate_sir(betas, gamma, n, S0, i_0, beta_window)
    rmse = float(np.sqrt(np.mean((np.log10(m + 1) - np.log10(obs + 1)) ** 2)))
    return betas, gamma, rmse



def backtest(country, horizon, S0, beta_window=14, i_0=2):
    """Fit on all but the last `horizon` days, then score the projection.

    This is the number the 2020 repo never reported: how wrong is a 30/60/90
    day projection, measured on data the fit never saw.
    """
    df = pd.read_csv('data/time_series_19-covid-Confirmed-country.csv')
    row = df[df['Country/Region'] == country]
    if not len(row):
        sys.exit("Country not found in data: " + country)
    obs = row.iloc[0].values[4:].astype(float)
    dates = df.columns[4:]
    n = len(obs)
    if horizon >= n - 30:
        sys.exit("Horizon too large for this series (%d days)" % n)

    cut = n - horizon
    train = obs[:cut]
    betas, gamma, fit_rmse = fit_sir(train, S0, i_0, beta_window)
    nwin = len(betas)
    total = n
    betas_ext = np.append(betas, np.full(max(0, total // beta_window - nwin + 1), betas[-1]))
    proj = simulate_sir(betas_ext, gamma, total, S0, i_0, beta_window)

    print("backtest: %s, fit on first %d days (%s), project %d days to %s"
          % (country, cut, dates[0], horizon, dates[-1]))
    print("  fit rmse (log10): %.3f, R0 last window: %.2f" % (fit_rmse, betas[-1] / gamma))
    print("  %-6s %12s %12s %8s" % ("days", "projected", "actual", "ratio"))
    for k in sorted(set([x for x in (30, 60, 90, horizon) if x <= horizon])):
        p = proj[cut + k - 1]
        a = obs[cut + k - 1]
        print("  +%-5d %12.0f %12.0f %8.2fx" % (k, p, a, p / a if a else float('nan')))


def loss(point, data, recovered, s_0, i_0, r_0):
    """Kept for backwards compatibility with the CLI; no longer used by train()."""
    size = len(data)
    beta, gamma = point

    def SIR(t, y):
        S, I, R = y
        return [-beta * S * I, beta * S * I - gamma * I, gamma * I]

    solution = solve_ivp(SIR, [0, size], [s_0, i_0, r_0], t_eval=np.arange(0, size, 1), vectorized=True)
    l1 = np.sqrt(np.mean((solution.y[1] - data) ** 2))
    l2 = np.sqrt(np.mean((solution.y[2] - recovered) ** 2))
    alpha = 0.1
    return alpha * l1 + (1 - alpha) * l2


def main():
    countries, download, startdate, predict_range, s_0, i_0, r_0, beta_window, backtest_days = parse_arguments()

    if download:
        data_d = load_json("./data_url.json")
        download_data(data_d)

    sumCases_province('data/time_series_19-covid-Confirmed.csv', 'data/time_series_19-covid-Confirmed-country.csv')
    sumCases_province('data/time_series_19-covid-Recovered.csv', 'data/time_series_19-covid-Recovered-country.csv')
    sumCases_province('data/time_series_19-covid-Deaths.csv', 'data/time_series_19-covid-Deaths-country.csv')

    for country in countries:
        if backtest_days:
            S0 = s_0 or population_of(country, 100000)
            backtest(country, backtest_days, S0, beta_window, i_0)
        else:
            learner = Learner(country, loss, startdate, predict_range, s_0, i_0, r_0, beta_window)
            learner.train()


if __name__ == '__main__':
    main()
