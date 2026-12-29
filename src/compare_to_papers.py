"""
Compare our returns with the published numbers. Writes four tables to _output:

- palhares_table1.csv: mean and standard error of the 20 portfolios, Palhares (2014)
- palhares_long_short.csv: the 3Y minus the 10Y portfolio of each quintile, his main result
- hkm_posted_comparison.csv: the 20 portfolios of He, Kelly, and Manela (2017, HKM) next to
  the series they post
- hkm_tables_4_and_5.csv: the CDS column of tables 4 and 5 of HKM

Each has our main series (`ftsfr_*`) and the replication, which gets closer to the paper with
choices that we do not think are right. See "Where we deviate, and why" in the notes.
"""

import sys

sys.path.insert(0, "./src")

import numpy as np
import pandas as pd

import chartbook
from calc_cds_returns import TENOR_YEARS
from pull_he_kelly_manela import MONTHLY, QUARTERLY

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
OUTPUT_DIR = BASE_DIR / "_output"

# Palhares (2014), table 1: spread-sorted portfolios (rows) and tenors of 3, 5, 7 and 10
# years (columns). Basis points a year, April 2002 to February 2013.
PALHARES_SAMPLE = slice("2002-04-01", "2013-02-28")
PALHARES_MEAN = np.array(
    [
        [19.59, -0.66, -10.27, -16.71],
        [75.91, 55.35, 31.29, 24.13],
        [112.91, 73.87, 37.10, 24.95],
        [214.36, 193.71, 138.42, 124.92],
        [597.28, 545.85, 459.22, 467.33],
    ]
)
PALHARES_SE = np.array(
    [
        [27.61, 26.40, 24.79, 23.87],
        [37.61, 34.84, 33.16, 31.36],
        [68.57, 63.58, 59.56, 54.63],
        [126.36, 115.38, 106.78, 99.93],
        [263.41, 242.75, 227.87, 214.27],
    ]
)

# Column L-S of the same table: 3 years minus 10 years, by quintile, and its standard errors
PALHARES_LONG_SHORT = np.array([36.29, 51.78, 87.96, 89.44, 129.95])
PALHARES_LONG_SHORT_SE = np.array([12.25, 17.37, 25.75, 42.46, 77.19])

# HKM (2017), the CDS column of tables 4 and 5. Percent a quarter, 2001Q2 to 2012Q4.
HKM_SAMPLE = slice("2001Q2", "2012Q4")
HKM_PAPER = {
    "mean excess return": 0.28,
    "dispersion of mean excess returns": 0.52,
    "mean beta on capital": 0.06,
    "dispersion of betas on capital": 0.04,
    "mean beta on the market": 0.04,
    "dispersion of betas on the market": 0.03,
    "mean R2": 0.63,
    "price of capital risk": 11.08,
    "price of market risk": 1.11,
    "cross-sectional R2": 0.67,
}


def newey_west_se(x, lags=12):
    """Standard error of the mean, with Bartlett weights."""
    e = np.asarray(x) - np.mean(x)
    n = len(e)
    variance = e @ e / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return np.sqrt(variance / n)


def palhares_table1(portfolios):
    """Table 1 of Palhares from our 20 portfolios (one column each, months in rows)."""
    sample = portfolios.loc[PALHARES_SAMPLE]
    rows = []
    for q in range(1, 6):
        volatility = sample[f"5Y_Q{q}"].std()
        for j, tenor in enumerate(TENOR_YEARS):
            r = sample[f"{tenor}_Q{q}"]
            r = r * volatility / r.std() * 12e4  # scaled inside this sample
            rows.append(
                {
                    "portfolio": f"{tenor}_Q{q}",
                    "mean": r.mean(),
                    "mean_paper": PALHARES_MEAN[q - 1, j],
                    "se": newey_west_se(r),
                    "se_paper": PALHARES_SE[q - 1, j],
                }
            )
    return pd.DataFrame(rows).set_index("portfolio")


def palhares_long_short(portfolios):
    """The 3Y portfolio minus the 10Y portfolio of each quintile, next to his."""
    mean = palhares_table1(portfolios)["mean"]
    ours = np.array([mean[f"3Y_Q{q}"] - mean[f"10Y_Q{q}"] for q in range(1, 6)])
    table = pd.DataFrame(
        {
            "mean": ours,
            "mean_paper": PALHARES_LONG_SHORT,
            "se_paper": PALHARES_LONG_SHORT_SE,
        },
        index=pd.Index([f"Q{q}" for q in range(1, 6)], name="quintile"),
    )
    return table.assign(gap_in_se=(table["mean"] - table["mean_paper"]) / table["se_paper"])


def load_posted(data_dir=DATA_DIR):
    """The posted CDS portfolios of HKM, less the riskless rate that they include."""
    posted = pd.read_csv(data_dir / MONTHLY).dropna(subset=["yyyymm"])
    posted.index = pd.to_datetime(posted["yyyymm"].astype(int).astype(str), format="%Y%m")
    return posted.filter(regex=r"^CDS_\d\d$").sub(posted["rf"], axis=0).dropna()


def compare_with_posted(ours, posted, start="2002-01-01"):
    """
    One row per portfolio, in basis points a month.

    From 2002, because in 2001 a portfolio can have one member.
    """
    months = posted.index.intersection(ours.index)
    months = months[months >= start]
    a, b = ours.loc[months, posted.columns] * 1e4, posted.loc[months] * 1e4
    return pd.DataFrame(
        {
            "correlation": a.corrwith(b),
            "mean": a.mean(),
            "mean_posted": b.mean(),
            "volatility": a.std(),
            "volatility_posted": b.std(),
            "oct_2008": a.loc["2008-10-01"],
            "oct_2008_posted": b.loc["2008-10-01"],
        }
    )


def load_factors(data_dir=DATA_DIR):
    factors = pd.read_csv(data_dir / QUARTERLY)
    quarter = factors["yyyyq"].astype(int).astype(str)
    factors.index = pd.PeriodIndex(quarter.str[:4] + "Q" + quarter.str[4:], freq="Q")
    return factors[["intermediary_capital_risk_factor", "mkt_rf"]]


def _ols(y, x):
    x = np.column_stack([np.ones(len(x)), x])
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ coefficients
    return coefficients, 1 - residuals.var() / np.var(y)


def hkm_tables(monthly, factors):
    """The rows of tables 4 and 5 of HKM for a set of monthly excess returns."""
    quarterly = (1 + monthly).groupby(monthly.index.to_period("Q")).prod() - 1
    quarterly = quarterly.loc[HKM_SAMPLE]
    x = factors.loc[quarterly.index].to_numpy()
    fits = [_ols(quarterly[c].to_numpy(), x) for c in quarterly]
    betas = np.array([coefficients[1:] for coefficients, _ in fits])
    means = quarterly.mean().to_numpy() * 100
    prices, r2 = _ols(means, betas)
    values = [
        means.mean(),
        means.std(ddof=1),
        betas[:, 0].mean(),
        betas[:, 0].std(ddof=1),
        betas[:, 1].mean(),
        betas[:, 1].std(ddof=1),
        np.mean([fit[1] for fit in fits]),
        prices[1],
        prices[2],
        r2,
    ]
    return pd.Series(values, index=list(HKM_PAPER))


def load_wide(path, sort, column="excess_return"):
    """One column per portfolio, from cds_portfolio_returns."""
    df = pd.read_parquet(path)
    return df[df["sort"] == sort].pivot(index="date", columns="portfolio", values=column)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.options.display.width = 200

    path = DATA_DIR / "cds_portfolio_returns.parquet"
    paper_method = "excess_return_paper_method"
    palhares = load_wide(path, "palhares")
    palhares_replication = load_wide(path, "palhares", paper_method)
    table1 = palhares_table1(palhares).join(
        palhares_table1(palhares_replication)[["mean", "se"]].add_suffix("_replication")
    )
    table1.round(2).to_csv(OUTPUT_DIR / "palhares_table1.csv")
    print(table1.round(1))
    long_short = palhares_long_short(palhares).join(
        palhares_long_short(palhares_replication)[["mean", "gap_in_se"]].add_suffix(
            "_replication"
        )
    )
    long_short.round(2).to_csv(OUTPUT_DIR / "palhares_long_short.csv")
    print(long_short.round(1))

    ours = load_wide(path, "hkm")
    replication = load_wide(path, "hkm", paper_method)
    all_quotes = pd.read_parquet(DATA_DIR / "hkm_portfolios_all_quotes.parquet")
    posted = load_posted()
    columns = ["correlation", "mean", "volatility", "oct_2008"]
    comparison = (
        compare_with_posted(ours, posted)
        .join(compare_with_posted(replication, posted)[columns].add_suffix("_replication"))
        .join(compare_with_posted(all_quotes, posted)[columns].add_suffix("_all_quotes"))
    )
    comparison.round(3).to_csv(OUTPUT_DIR / "hkm_posted_comparison.csv")
    print(comparison.round(2))

    factors = load_factors()
    inside = posted.index
    tables = pd.DataFrame(
        {
            "paper": pd.Series(HKM_PAPER),
            "posted data": hkm_tables(posted, factors),
            "replication": hkm_tables(replication.loc[inside], factors),
            "replication, all quotes": hkm_tables(all_quotes.loc[inside], factors),
            "ours": hkm_tables(ours.loc[inside], factors),
            "ours, sort of Palhares": hkm_tables(palhares.loc[inside[1:]], factors),
        }
    )
    tables.round(3).to_csv(OUTPUT_DIR / "hkm_tables_4_and_5.csv")
    print(tables.round(2))


if __name__ == "__main__":
    main()
