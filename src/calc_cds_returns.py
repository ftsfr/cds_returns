"""
Calculate monthly excess returns to selling CDS protection, as in Palhares (2014).

One month of selling a contract with N years to maturity, struck at the spread S0 at
the end of month t-1 and valued at the end of month t (Palhares, equations 1 and 2):

    return = S0/12 - (S1 - S0) * RD1

- S0/12: the premium of one month
- S1: the spread at the end of month t for the maturity that is left, N years less one
  month, interpolated between two tenors
- RD1: the risky duration at the end of month t, for the same maturity and spread

The risky duration falls when the spread rises, so this loss cannot pass the loss given
default. If the company defaults, the return is minus the loss given default, from the
auction that settled the contracts (Palhares, section 2.3).

He, Kelly, and Manela (2017) use the duration of the day before, daily returns
and no change of maturity: see replicate_hkm.py.

Steps:
1. One quote per ticker, tenor and date; quotes that do not fit their curve are dropped
2. The last quote of each month
3. One-month holding returns by contract
4. Losses at default
5. Credit quintiles from the last 5Y quote of the previous month
6. Portfolio return = equal-weight mean of the returns of the members
7. Each portfolio scaled to the volatility of the 5Y portfolio of its quintile
"""

import sys
from pathlib import Path

sys.path.insert(0, "./src")

import numpy as np
import pandas as pd
import polars as pl
from scipy.interpolate import CubicSpline

import chartbook
import pull_fed_yield_curve
import pull_fred
import pull_markit_cds

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"

START_DATE = pull_markit_cds.START_DATE
END_DATE = pull_markit_cds.END_DATE

TENOR_YEARS = {"3Y": 3, "5Y": 5, "7Y": 7, "10Y": 10}
QUOTED_YEARS = {"1Y": 1, **TENOR_YEARS}
NEXT_SHORTER = {"3Y": "1Y", "5Y": "3Y", "7Y": "5Y", "10Y": "7Y"}
LOSS_GIVEN_DEFAULT = 0.6

# Our choices; the paper does not state them (see "Where we deviate" in the notes)
FORMATION_WINDOW_DAYS = 7  # the opening quote is at most this far from month-end
MAX_FORMATION_SPREAD = 0.10  # names above this 5Y spread are not put in a portfolio
MAX_CURVE_RATIO = 3  # a 3Y, 7Y or 10Y spread within this factor of the 5Y spread
MAX_SILENT_DAYS = 90  # a default counts if the name was quoted this shortly before it
MAX_CURVE_AGE_DAYS = 7  # Treasury curves are carried forward over holidays only


def select_quotes(
    cds_spreads, start_date=START_DATE, end_date=END_DATE, country="United States"
):
    """
    Keep one par spread (a decimal) per date, ticker and tenor.

    The quotes are for senior debt without restructuring. Where Markit gives both, the
    clause with the 2014 definitions (XR14) comes before the older one (XR).
    `country=None` keeps the names of all countries.
    """
    newest_clause_first = pl.col("parspread").sort_by(
        ["docclause", "parspread"], descending=[True, False]
    )
    quotes = cds_spreads.lazy().filter(
        (pl.col("date") >= start_date)
        & (pl.col("date") <= end_date)
        & (pl.col("tenor").is_in(list(QUOTED_YEARS)))
        & (pl.col("tier") == "SNRFOR")
        & (pl.col("parspread") > 0)
    )
    if country is not None:
        quotes = quotes.filter(pl.col("country") == country)
    return (
        quotes.group_by(["date", "ticker", "tenor"])
        .agg(newest_clause_first.first())
        .sort(["ticker", "tenor", "date"])
        .collect()
    )


def drop_broken_curves(quotes, max_ratio=MAX_CURVE_RATIO):
    """
    Drop a 3Y, 7Y or 10Y quote more than `max_ratio` times above or below the 5Y quote.

    Delta Air Lines on 30 April 2007 has 1% at 5 years and 51% at 10 years: two curves
    in one. Such a quote makes a monthly return of 239%. A quote without a 5Y quote on
    the same day is dropped too, because it cannot be checked. The 1Y quote is not
    tested: it is often far below the 5Y quote.
    """
    spread_5y = quotes.filter(pl.col("tenor") == "5Y").select(
        ["ticker", "date", pl.col("parspread").alias("spread_5y")]
    )
    ratio = pl.col("parspread") / pl.col("spread_5y")
    return (
        quotes.join(spread_5y, on=["ticker", "date"], how="inner")
        .filter((pl.col("tenor") == "1Y") | ratio.is_between(1 / max_ratio, max_ratio))
        .drop("spread_5y")
        .sort(["ticker", "tenor", "date"])
    )


def calc_discount_factors(raw_rates, short_rates, dates):
    """
    Discount factors for 0.25, 0.5, ..., 10 years on each date.

    Constant-maturity Treasury yields for 3 and 6 months and Gurkaynak-Sack-Wright
    zero-coupon yields for 1 to 10 years, both in percent, interpolated with a cubic
    spline.
    A date without a curve (a bond market holiday) uses the last available one.
    """
    years = np.arange(1, 11)
    short_rates = short_rates[["DGS3MO", "DGS6MO"]].dropna().sort_index()
    zero_yields = raw_rates[[f"SVENY{y:02d}" for y in years]].dropna().sort_index()

    dates = pd.DatetimeIndex(dates)
    tolerance = pd.Timedelta(days=MAX_CURVE_AGE_DAYS)
    short_rates = short_rates.reindex(dates, method="ffill", tolerance=tolerance) / 100
    zero_yields = zero_yields.reindex(dates, method="ffill", tolerance=tolerance) / 100
    if short_rates.isna().any(axis=None) or zero_yields.isna().any(axis=None):
        raise ValueError("Some quote dates have no recent Treasury curve.")

    # The short yields compound twice a year; the zero-coupon yields are continuous
    rates = np.hstack([2 * np.log1p(short_rates.values / 2), zero_yields.values])
    quarters = np.arange(0.25, 10.25, 0.25)
    rates = CubicSpline(np.r_[0.25, 0.5, years], rates, axis=1)(quarters)
    return pd.DataFrame(np.exp(-rates * quarters), index=dates, columns=quarters)


def calc_risky_duration(spread, discount_factors, tenor_years):
    """
    RD = 1/4 * sum over the 4M quarters of survival probability x discount factor.

    The hazard rate is flat and comes from the spread: 4 * log(1 + S / (4L)), as in He,
    Kelly, and Manela (2017, footnote 27). `discount_factors` has one row per spread and
    one column per quarter.
    """
    hazard_rate = 4 * np.log1p(np.asarray(spread) / (4 * LOSS_GIVEN_DEFAULT))
    risky_duration = np.zeros(len(hazard_rate))
    for j in range(1, 4 * tenor_years + 1):
        risky_duration += np.exp(-j * hazard_rate / 4) * discount_factors[:, j - 1]
    risky_duration = risky_duration / 4
    if not (risky_duration > 0).all():
        raise ValueError("Risky duration is missing or not positive.")
    return risky_duration


def get_month_end_quotes(quotes):
    """
    The last quote of each contract in each month.

    `opens` says whether a position can start from it: it must be within
    FORMATION_WINDOW_DAYS of the last quote date of the month in the whole market.
    """
    window = pl.duration(days=FORMATION_WINDOW_DAYS)
    return (
        quotes.with_columns(pl.col("date").dt.truncate("1mo").alias("Month"))
        .sort("date")
        .group_by(["ticker", "tenor", "Month"])
        .agg(pl.col("date").last(), pl.col("parspread").last())
        .with_columns(
            (pl.col("date").max().over("Month") - pl.col("date") <= window).alias("opens")
        )
        .sort(["ticker", "tenor", "Month"])
    )


def calc_monthly_contract_returns(month_ends, raw_rates, short_rates):
    """
    One-month excess return to selling protection, by contract (ticker and tenor).

    The position opens at the last quote of month t-1 and is valued at the last quote of
    month t. When the quotes stop inside month t, that is the last quote before they
    stop. A contract with no quote in month t has no return. book_defaults comes next.
    """
    opening = month_ends.filter(pl.col("opens")).select(
        "ticker",
        "tenor",
        pl.col("Month").dt.offset_by("1mo"),
        pl.col("parspread").alias("open_spread"),
    )
    shorter = month_ends.select(
        "ticker",
        pl.col("tenor").alias("shorter_tenor"),
        "date",
        pl.col("parspread").alias("shorter_spread"),
    )
    positions = (
        month_ends.filter(pl.col("tenor").is_in(list(TENOR_YEARS)))
        .join(opening, on=["ticker", "tenor", "Month"], how="inner")
        .with_columns(
            pl.col("tenor").replace_strict(NEXT_SHORTER).alias("shorter_tenor"),
            pl.col("tenor").replace_strict(TENOR_YEARS).alias("years"),
        )
        .join(shorter, on=["ticker", "shorter_tenor", "date"], how="left")
        .with_columns(
            (
                pl.col("years")
                - pl.col("shorter_tenor").replace_strict(QUOTED_YEARS)
            ).alias("gap_years")
        )
        # The spread for one month less; the same spread if there is no shorter quote
        .with_columns(
            (
                pl.col("parspread")
                - (pl.col("parspread") - pl.col("shorter_spread"))
                / pl.col("gap_years")
                / 12
            )
            .fill_null(pl.col("parspread"))
            .alias("close_spread")
        )
        .sort(["ticker", "tenor", "Month"])
    )

    dates = positions["date"].unique().sort()
    discount_factors = calc_discount_factors(
        raw_rates, short_rates, dates.to_pandas()
    ).values
    risky_duration = np.empty(len(positions))
    spread = positions["close_spread"].to_numpy()
    rows = np.searchsorted(dates.to_numpy(), positions["date"].to_numpy())
    tenors = positions["tenor"].to_numpy()
    for tenor, years in TENOR_YEARS.items():
        is_tenor = tenors == tenor
        discount = discount_factors[rows[is_tenor]]
        full = calc_risky_duration(spread[is_tenor], discount, years)
        # Take away the last month of premiums
        survival = (1 + spread[is_tenor] / (4 * LOSS_GIVEN_DEFAULT)) ** (-4 * years)
        risky_duration[is_tenor] = full - survival * discount[:, 4 * years - 1] / 12

    return positions.with_columns(
        pl.Series("risky_duration", risky_duration)
    ).select(
        "ticker",
        "tenor",
        "Month",
        (
            pl.col("open_spread") / 12
            - (pl.col("close_spread") - pl.col("open_spread")) * pl.col("risky_duration")
        ).alias("monthly_return"),
    )


def find_defaults(cds_spreads, credit_events):
    """
    Tickers that defaulted while they were quoted: ticker, default date, loss.

    The loss is 1 less the auction price of the senior debt, and never negative: a buyer
    of protection does not pay if the bonds are worth more than par. A restructuring is
    not a credit event under the no-restructuring clause.
    """
    events = (
        pl.DataFrame(credit_events)
        .filter(
            (pl.col("crdauc_tier") == "SNR")
            & pl.col("event_type").is_in(["BANKRUPTCY", "FAILURE TO PAY"])
            & pl.col("auctionprice").is_not_null()
        )
        .group_by("redcode", "defaultdate")
        .agg((1 - pl.col("auctionprice").mean() / 100).clip(lower_bound=0).alias("loss"))
    )
    silent = pl.col("defaultdate") - pl.col("date")
    return (
        cds_spreads.lazy()
        .filter(
            (pl.col("tenor") == "5Y")
            & (pl.col("tier") == "SNRFOR")
            & (pl.col("parspread") > 0)
            & pl.col("redcode").is_in(events["redcode"].unique().to_list())
        )
        .select("ticker", "redcode", "date")
        .unique()
        .collect()
        .join(events, on="redcode")
        .filter(silent.is_between(pl.duration(days=0), pl.duration(days=MAX_SILENT_DAYS)))
        .group_by("ticker", "defaultdate")
        .agg(pl.col("loss").mean())
        .sort("ticker", "defaultdate")
    )


def book_defaults(contract_returns, month_ends, defaults):
    """
    Set the return of the last position before a default to minus the loss.

    The last position is the one from the last month-end quote before the default. If the
    quotes stop in the middle of a month, and the default comes in a later month, nobody
    could leave that position at a month-end price, so it bears the loss. The loss
    replaces the return to the last quote, if there is one. Quotes can go on for some
    days after the default; the position that they would open is dropped.
    """
    default_month = pl.col("defaultdate").dt.truncate("1mo")
    last_positions = (
        month_ends.filter(pl.col("opens") & pl.col("tenor").is_in(list(TENOR_YEARS)))
        .select("ticker", "tenor", pl.col("Month").dt.offset_by("1mo"))
        .join(defaults, on="ticker")
        .filter(
            (pl.col("Month") <= default_month)
            & (pl.col("Month") >= default_month.dt.offset_by("-3mo"))
        )
        .sort("Month")
        .group_by("ticker", "tenor", "defaultdate")
        .last()
        .select("ticker", "tenor", "Month", (-pl.col("loss")).alias("monthly_return"))
        .with_columns(pl.lit(True).alias("default"))
    )
    after = defaults.select("ticker", default_month.dt.offset_by("1mo").alias("Month"))
    key = ["ticker", "tenor", "Month"]
    return pl.concat(
        [
            contract_returns.join(last_positions, on=key, how="anti")
            .join(after, on=["ticker", "Month"], how="anti")
            .with_columns(pl.lit(False).alias("default")),
            last_positions.select([*contract_returns.columns, "default"]).with_columns(
                pl.col("Month").cast(contract_returns["Month"].dtype)
            ),
        ]
    ).sort(key)


def assign_credit_quintiles(month_ends, max_spread=MAX_FORMATION_SPREAD):
    """
    Credit quintile of each ticker in each month (1 = safest, 5 = riskiest).

    The sort for month t uses the last 5Y quote of month t-1, so it is known before
    the return begins. That quote must be able to open a position and be at most
    `max_spread`.
    """
    formation = month_ends.filter(
        (pl.col("tenor") == "5Y")
        & pl.col("opens")
        & (pl.col("parspread") <= max_spread)
    ).with_columns(pl.col("Month").dt.offset_by("1mo"))

    cuts = formation.group_by("Month").agg(
        pl.col("parspread").quantile(q / 5, "linear").alias(f"cut{q}")
        for q in range(1, 5)
    )
    quintile = 1 + sum(
        (pl.col("parspread") > pl.col(f"cut{q}")).cast(pl.Int32) for q in range(1, 5)
    )
    return (
        formation.join(cuts, on="Month")
        .select("ticker", "Month", quintile.alias("credit_quantile"))
        .sort(["ticker", "Month"])
    )


def calculate_portfolio_returns(monthly_contract_returns):
    """
    Equal-weight mean of the members' monthly returns, one column per portfolio.
    """
    names = [f"{tenor}_Q{q}" for tenor in TENOR_YEARS for q in range(1, 6)]
    portfolios = (
        monthly_contract_returns.filter(pl.col("credit_quantile").is_not_null())
        .with_columns(
            pl.format("{}_Q{}", pl.col("tenor"), pl.col("credit_quantile")).alias("name")
        )
        .group_by(["Month", "name"])
        .agg(pl.col("monthly_return").mean())
        .pivot(on="name", index="Month", values="monthly_return")
        .sort("Month")
    )
    return portfolios.select(["Month"] + [n for n in names if n in portfolios.columns])


def scale_to_5y_volatility(portfolios):
    """
    Scale each portfolio to the volatility of the 5Y portfolio of the same quintile.

    Palhares (2014, section 3). One factor per portfolio, from the full sample.
    """
    return portfolios.with_columns(
        [
            pl.col(name) * (pl.col("5Y_" + name.split("_")[1]).std() / pl.col(name).std())
            for name in portfolios.columns
            if name != "Month"
        ]
    )


def run_cds_calculation(
    raw_rates,
    short_rates,
    cds_spreads,
    credit_events,
    start_date=START_DATE,
    end_date=END_DATE,
):
    """
    Main entry point for CDS return calculation.

    Returns the monthly contract returns and the scaled monthly portfolio returns.
    """
    quotes = select_quotes(cds_spreads, start_date, end_date)
    print(f">> {len(quotes):,} quotes")
    clean = drop_broken_curves(quotes)
    print(f">> {len(quotes) - len(clean):,} dropped: they do not fit their curve")

    month_ends = get_month_end_quotes(clean)
    defaults = find_defaults(cds_spreads, credit_events)
    marked = calc_monthly_contract_returns(month_ends, raw_rates, short_rates)
    contract_returns = (
        book_defaults(marked, month_ends, defaults)
        .join(assign_credit_quintiles(month_ends), on=["ticker", "Month"], how="left")
        .select(
            ["ticker", "tenor", "Month", "credit_quantile", "monthly_return", "default"]
        )
        .sort(["ticker", "tenor", "Month"])
    )
    booked = contract_returns.filter(pl.col("default"))["ticker"].n_unique()
    print(f">> {len(contract_returns):,} monthly contract returns, {booked} defaults")

    portfolio_returns = scale_to_5y_volatility(
        calculate_portfolio_returns(contract_returns)
    )
    print(f">> {len(portfolio_returns.columns) - 1} portfolios")
    return contract_returns, portfolio_returns


def load_portfolio(data_dir=DATA_DIR):
    file_path = Path(data_dir) / "markit_cds_returns.parquet"
    return pd.read_parquet(file_path)


def load_contract_returns(data_dir=DATA_DIR):
    file_path = Path(data_dir) / "markit_cds_contract_returns.parquet"
    return pd.read_parquet(file_path)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    contract_returns, portfolio_returns = run_cds_calculation(
        raw_rates=pull_fed_yield_curve.load_fed_yield_curve(data_dir=DATA_DIR),
        short_rates=pull_fred.load_fred(data_dir=DATA_DIR),
        cds_spreads=pl.scan_parquet(DATA_DIR / "markit_cds.parquet"),
        credit_events=pull_markit_cds.load_credit_events(data_dir=DATA_DIR),
    )
    contract_returns.write_parquet(DATA_DIR / "markit_cds_contract_returns.parquet")
    portfolio_returns.write_parquet(DATA_DIR / "markit_cds_returns.parquet")
    print(">> Saved the contract and portfolio returns")


if __name__ == "__main__":
    main()
