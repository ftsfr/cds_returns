"""
Replicate the 20 CDS portfolios that He, Kelly, and Manela (2017, HKM) post.

This is the replication, not the version to use. `ftsfr_cds_hkm_portfolio_returns` has
the same 20 portfolios with all quotes and all losses: see "Where we deviate" in the notes.

HKM (section 3.1.2) sort single names into 20 portfolios on the spread, with 5Y
contracts only. The daily excess return to selling protection is

    return = S[t-1]/250 - (S[t] - S[t-1]) * RD[t-1]

They print a plus sign before the second term; their text and their posted returns agree
with a minus sign.

Two rules are not in the paper. We infer them from the posted returns:
- Losses are missing from them. We throw out quotes above 6%, so the day on which a name
  passes 6% has no return and its loss is lost. With all quotes the 20th portfolio has
  three times the volatility that HKM post. Other rules that lose losses fit as well or
  better: see "Comparison with He, Kelly, and Manela" in the notes.
- The names are those with a link to CRSP.

Because losing days are thrown out with hindsight, the returns of the riskiest portfolios
are too high and too calm.
"""

import sys

sys.path.insert(0, "./src")

import numpy as np
import pandas as pd
import polars as pl

import chartbook
import pull_fed_yield_curve
import pull_fred
from calc_cds_returns import calc_discount_factors, calc_risky_duration

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"

N_PORTFOLIOS = 20
CARRY_DAYS = 250
MAX_QUOTE = 0.06
MIN_NAME_RATIO = 50


def select_linked_quotes(cds_spreads, link, min_name_ratio=MIN_NAME_RATIO):
    """One 5Y par spread per date and ticker, for the names with a link to CRSP."""
    linked = link.loc[link["nameRatio"] >= min_name_ratio, "redcode"].dropna().unique()
    newest_clause_first = pl.col("parspread").sort_by(
        ["docclause", "parspread"], descending=[True, False]
    )
    return (
        cds_spreads.lazy()
        .filter(
            (pl.col("tenor") == "5Y")
            & (pl.col("tier") == "SNRFOR")
            & (pl.col("parspread") > 0)
            & pl.col("redcode").is_in(list(linked))
        )
        .group_by(["date", "ticker"])
        .agg(newest_clause_first.first())
        .collect()
        .to_pandas()
        .pivot(index="date", columns="ticker", values="parspread")
        .sort_index()
    )


def calc_daily_returns(spreads, discount_factors, max_quote=MAX_QUOTE):
    """Daily returns by name (columns) and date (rows). A gap gives no return."""
    if max_quote is not None:
        spreads = spreads.where(spreads <= max_quote)
    risky_duration = np.full(spreads.shape, np.nan)
    for i in range(spreads.shape[1]):
        quoted = spreads.iloc[:, i].notna().to_numpy()
        if quoted.any():
            risky_duration[quoted, i] = calc_risky_duration(
                spreads.iloc[quoted, i], discount_factors[quoted], 5
            )
    risky_duration = pd.DataFrame(
        risky_duration, index=spreads.index, columns=spreads.columns
    )
    carry = spreads.shift() / CARRY_DAYS
    return carry - spreads.diff() * risky_duration.shift()


def assign_portfolios(spreads, n=N_PORTFOLIOS, max_quote=MAX_QUOTE):
    """Portfolio of each name in each month, from its first quote of the month."""
    if max_quote is not None:
        spreads = spreads.where(spreads <= max_quote)
    first = spreads.groupby(spreads.index.to_period("M")).first()
    rank = first.rank(axis=1, method="first")
    return np.ceil(rank.div(first.notna().sum(axis=1), axis=0) * n)


def calc_hkm_portfolios(spreads, discount_factors, max_quote=MAX_QUOTE):
    """Monthly returns of the 20 portfolios: the mean of the members' returns."""
    daily = calc_daily_returns(spreads, discount_factors, max_quote)
    monthly = (1 + daily).groupby(daily.index.to_period("M")).prod(min_count=1) - 1
    portfolio = assign_portfolios(spreads, max_quote=max_quote)
    returns = pd.DataFrame(
        {
            f"CDS_{i:02d}": monthly.where(portfolio == i).mean(axis=1)
            for i in range(1, N_PORTFOLIOS + 1)
        }
    )
    returns.index = returns.index.to_timestamp()
    returns.index.name = "ds"
    return returns


def main():
    spreads = select_linked_quotes(
        pl.scan_parquet(DATA_DIR / "markit_cds.parquet"),
        pd.read_parquet(DATA_DIR / "markit_red_crsp_link.parquet"),
    )
    discount_factors = calc_discount_factors(
        pull_fed_yield_curve.load_fed_yield_curve(data_dir=DATA_DIR),
        pull_fred.load_fred(data_dir=DATA_DIR),
        spreads.index,
    ).values
    returns = calc_hkm_portfolios(spreads, discount_factors)
    long = returns.stack().rename("y").rename_axis(["ds", "unique_id"]).reset_index()
    long = long[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"])
    path = DATA_DIR / "cds_hkm_replication.parquet"
    long.reset_index(drop=True).to_parquet(path, index=False)
    print(f">> Saved {path.name}: {long['unique_id'].nunique()} portfolios")

    # The same without the 6% rule, to show what the rule does
    kept = calc_hkm_portfolios(spreads, discount_factors, max_quote=None)
    kept.to_parquet(DATA_DIR / "hkm_portfolios_all_quotes.parquet")


if __name__ == "__main__":
    main()
