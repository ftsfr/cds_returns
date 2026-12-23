"""
Calculate monthly excess returns to selling CDS protection.

The return formula is from He, Kelly, and Manela (2017, p. 10 and footnote 27).
The portfolios are from Palhares (2014, section 3): 4 tenors x 5 credit quintiles.

Daily excess return to the protection seller:

    CDS_Return_t = CDS_{t-1}/250 - ΔCDS_t * RD_{t-1}

- CDS_{t-1}/250: carry, one day of the premium that the seller receives
- ΔCDS_t * RD_{t-1}: the seller loses when the spread rises. He, Kelly, and Manela
  print a plus sign here, which does not agree with their own description of a short
  CDS position, nor with equation 2 of Palhares.
- RD_{t-1}: risky duration, the value of one unit of spread paid until maturity

Steps:
1. One quote per ticker, tenor and date
2. Daily returns by contract, compounded to months
3. Credit quintiles from the last 5Y quote of the previous month
4. Portfolio return = equal-weight mean of the monthly returns of the members
5. Each portfolio scaled to the volatility of the 5Y portfolio of its quintile
"""

import sys
from pathlib import Path
import time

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
LOSS_GIVEN_DEFAULT = 0.6
CARRY_DAYS = 250

# Our choices; the papers do not state them (see README)
FORMATION_WINDOW_DAYS = 7  # the opening quote is at most this far from month-end
MAX_FORMATION_SPREAD = 0.5  # names above this 5Y spread are not put in a portfolio
MAX_CURVE_AGE_DAYS = 7  # Treasury curves are carried forward over holidays only


def _format_elapsed_time(seconds):
    """Format elapsed time in a human-readable format."""
    if seconds < 60:
        return f"{seconds:.1f} sec"
    elif seconds < 3600:
        return f"{seconds / 60:.1f} min"
    else:
        return f"{seconds / 3600:.1f} hours"


def select_quotes(cds_spreads, start_date=START_DATE, end_date=END_DATE):
    """
    Keep US names and one par spread (a decimal) per date, ticker and tenor.

    The quotes are for senior debt without restructuring. Where Markit gives both, the
    clause with the 2014 definitions (XR14) comes before the older one (XR).
    """
    newest_clause_first = pl.col("parspread").sort_by(
        ["docclause", "parspread"], descending=[True, False]
    )
    return (
        cds_spreads.lazy()
        .filter(
            (pl.col("date") >= start_date)
            & (pl.col("date") <= end_date)
            & (pl.col("country") == "United States")
            & (pl.col("tenor").is_in(list(TENOR_YEARS)))
            & (pl.col("tier") == "SNRFOR")
            & (pl.col("parspread") > 0)
        )
        .group_by(["date", "ticker", "tenor"])
        .agg(newest_clause_first.first())
        .sort(["ticker", "tenor", "date"])
        .collect()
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


def calc_risky_duration(spread_5y, discount_factors, tenor_years):
    """
    RD = 1/4 * sum over the 4M quarters of survival probability x discount factor.

    The hazard rate is flat and comes from the 5Y spread: 4 * log(1 + CDS / (4L)).
    `discount_factors` has one row per spread and one column per quarter.
    """
    hazard_rate = 4 * np.log1p(np.asarray(spread_5y) / (4 * LOSS_GIVEN_DEFAULT))
    risky_duration = np.zeros(len(hazard_rate))
    for j in range(1, 4 * tenor_years + 1):
        risky_duration += np.exp(-j * hazard_rate / 4) * discount_factors[:, j - 1]
    risky_duration = risky_duration / 4
    if not (risky_duration > 0).all():
        raise ValueError("Risky duration is missing or not positive.")
    return risky_duration


def calc_daily_contract_returns(quotes, raw_rates, short_rates):
    """
    Daily excess return to selling protection, by contract (ticker and tenor).

    A position for month t opens at the last quote of month t-1, if that is within
    FORMATION_WINDOW_DAYS of the end of the month, or else at the first quote of month t.
    It is held over gaps in the quotes: the first quote after a gap books the whole
    change in the spread and the carry of each weekday since the last quote. The return
    is null on the quote that opens a position.

    The capital loss is at most the loss given default. The formula is linear in the
    spread and can pass that when a name jumps towards default.
    """
    spread_5y = quotes.filter(pl.col("tenor") == "5Y").select(
        ["ticker", "date", pl.col("parspread").alias("spread_5y")]
    )
    quotes = quotes.join(spread_5y, on=["ticker", "date"], how="inner")

    dates = quotes["date"].unique().sort()
    discount_factors = calc_discount_factors(
        raw_rates, short_rates, dates.to_pandas()
    ).values

    frames = []
    for tenor, tenor_years in TENOR_YEARS.items():
        contracts = quotes.filter(pl.col("tenor") == tenor)
        rows = np.searchsorted(dates.to_numpy(), contracts["date"].to_numpy())
        risky_duration = np.empty(len(contracts))
        for i in range(0, len(contracts), 500_000):  # in pieces, to save memory
            piece = slice(i, i + 500_000)
            risky_duration[piece] = calc_risky_duration(
                contracts["spread_5y"].to_numpy()[piece],
                discount_factors[rows[piece]],
                tenor_years,
            )
        frames.append(
            contracts.with_columns(pl.Series("risky_duration", risky_duration))
        )

    contract = ["ticker", "tenor"]
    last_date = pl.col("date").shift(1).over(contract)
    days = pl.business_day_count(last_date.dt.date(), pl.col("date").dt.date())
    carry = pl.col("parspread").shift(1).over(contract) / CARRY_DAYS * days
    spread_change = pl.col("parspread") - pl.col("parspread").shift(1).over(contract)
    capital_loss = spread_change * pl.col("risky_duration").shift(1).over(contract)
    capital_loss = capital_loss.clip(upper_bound=LOSS_GIVEN_DEFAULT)

    month = pl.col("date").dt.truncate("1mo")
    month_ends = (
        quotes.group_by(month.dt.offset_by("1mo").alias("Month"))
        .agg(pl.col("date").max().alias("last_month_end"))
    )
    window_start = pl.col("last_month_end") - pl.duration(days=FORMATION_WINDOW_DAYS)
    is_held = (last_date >= pl.col("Month")) | (last_date >= window_start)
    return (
        pl.concat(frames)
        .with_columns(month.alias("Month"))
        .join(month_ends, on="Month", how="left")
        .sort(["ticker", "tenor", "date"])
        .with_columns(pl.when(is_held).then(carry - capital_loss).alias("daily_return"))
        .select(["ticker", "tenor", "date", "daily_return"])
    )


def calculate_monthly_contract_returns(daily_contract_returns):
    """
    Compound the daily returns of each contract within the month.
    """
    return (
        daily_contract_returns.filter(pl.col("daily_return").is_not_null())
        .with_columns(pl.col("date").dt.truncate("1mo").alias("Month"))
        .group_by(["ticker", "tenor", "Month"])
        .agg(((pl.col("daily_return") + 1).product() - 1).alias("monthly_return"))
        .sort(["ticker", "tenor", "Month"])
    )


def assign_credit_quintiles(quotes):
    """
    Credit quintile of each ticker in each month (1 = safest, 5 = riskiest).

    The sort for month t uses the last 5Y quote of month t-1, so it is known before
    the return begins. That quote must be within a week of the last quote date of the
    month and at most MAX_FORMATION_SPREAD.
    """
    formation = (
        quotes.filter(pl.col("tenor") == "5Y")
        .with_columns(pl.col("date").dt.truncate("1mo").alias("Month"))
        .sort("date")
        .group_by(["ticker", "Month"])
        .agg([pl.col("date").last(), pl.col("parspread").last()])
        .with_columns(pl.col("date").max().over("Month").alias("month_end"))
        .filter(
            (
                pl.col("month_end") - pl.col("date")
                <= pl.duration(days=FORMATION_WINDOW_DAYS)
            )
            & (pl.col("parspread") <= MAX_FORMATION_SPREAD)
        )
        .with_columns(pl.col("Month").dt.offset_by("1mo"))
    )

    credit_quantiles = formation.group_by("Month").agg(
        [
            pl.col("parspread").quantile(0.2).alias("q1"),
            pl.col("parspread").quantile(0.4).alias("q2"),
            pl.col("parspread").quantile(0.6).alias("q3"),
            pl.col("parspread").quantile(0.8).alias("q4"),
        ]
    )

    return (
        formation.join(credit_quantiles, on="Month")
        .with_columns(
            pl.when(pl.col("parspread") <= pl.col("q1"))
            .then(1)
            .when(pl.col("parspread") <= pl.col("q2"))
            .then(2)
            .when(pl.col("parspread") <= pl.col("q3"))
            .then(3)
            .when(pl.col("parspread") <= pl.col("q4"))
            .then(4)
            .otherwise(5)
            .alias("credit_quantile")
        )
        .select(["ticker", "Month", "credit_quantile"])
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
    start_date=START_DATE,
    end_date=END_DATE,
):
    """
    Main entry point for CDS return calculation.

    Returns the monthly contract returns and the scaled monthly portfolio returns.
    """
    start_time = time.time()

    print("\n1. Selecting one quote per ticker, tenor and date...")
    quotes = select_quotes(cds_spreads, start_date, end_date)
    print(f"   Kept {len(quotes):,} quotes")

    print("\n2. Calculating contract returns...")
    daily_returns = calc_daily_contract_returns(quotes, raw_rates, short_rates)
    contract_returns = (
        calculate_monthly_contract_returns(daily_returns)
        .join(assign_credit_quintiles(quotes), on=["ticker", "Month"], how="left")
        .select(["ticker", "tenor", "Month", "credit_quantile", "monthly_return"])
        .sort(["ticker", "tenor", "Month"])
    )
    print(f"   Generated {len(contract_returns):,} monthly contract returns")

    print("\n3. Calculating portfolio returns...")
    portfolio_returns = scale_to_5y_volatility(
        calculate_portfolio_returns(contract_returns)
    )
    print(f"   Generated returns for {len(portfolio_returns.columns) - 1} portfolios")
    print(f"\nTotal time: {_format_elapsed_time(time.time() - start_time)}")

    return contract_returns, portfolio_returns


def load_portfolio(data_dir=DATA_DIR):
    file_path = Path(data_dir) / "markit_cds_returns.parquet"
    return pd.read_parquet(file_path)


def load_contract_returns(data_dir=DATA_DIR):
    file_path = Path(data_dir) / "markit_cds_contract_returns.parquet"
    return pd.read_parquet(file_path)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\nCDS Return Calculation Script")
    print(f"Data directory: {DATA_DIR}")

    print("\nLoading interest rate data...")
    raw_rates = pull_fed_yield_curve.load_fed_yield_curve(data_dir=DATA_DIR)
    short_rates = pull_fred.load_fred(data_dir=DATA_DIR)

    print("Loading CDS spread data...")
    cds_spreads = pl.scan_parquet(DATA_DIR / "markit_cds.parquet")

    contract_returns, portfolio_returns = run_cds_calculation(
        raw_rates=raw_rates,
        short_rates=short_rates,
        cds_spreads=cds_spreads,
        start_date=START_DATE,
        end_date=END_DATE,
    )

    print("\nSaving results...")
    contract_returns.write_parquet(DATA_DIR / "markit_cds_contract_returns.parquet")
    print("  Saved contract returns")

    portfolio_returns.write_parquet(DATA_DIR / "markit_cds_returns.parquet")
    print("  Saved portfolio returns")

    print("\nCalculation complete!")


if __name__ == "__main__":
    main()
