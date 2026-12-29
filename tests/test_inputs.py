"""
Do the pulled data look like the CDS market? Checks on the files in _data.

The limits come from how this market works and from public events. If a new pull fails
one of them, look at the data before changing the limit.
"""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from calc_cds_returns import (
    calc_discount_factors,
    calc_risky_duration,
    drop_broken_curves,
    get_month_end_quotes,
    select_quotes,
)
from compare_to_papers import load_posted
from pull_fed_yield_curve import load_fed_yield_curve
from pull_fred import load_fred


@pytest.fixture(scope="module")
def raw(data):
    return pl.scan_parquet(data("markit_cds.parquet"))


@pytest.fixture(scope="module")
def quotes(raw):
    """One par spread per date, US name and tenor, before the curve check."""
    return select_quotes(raw)


@pytest.fixture(scope="module")
def five(quotes):
    return quotes.filter(pl.col("tenor") == "5Y")


def spread(five, ticker, date):
    """The last 5Y spread of a name on or before a date."""
    q = five.filter((pl.col("ticker") == ticker) & (pl.col("date") <= pd.Timestamp(date)))
    return q.sort("date")["parspread"][-1]


# ---- shape of the pull --------------------------------------------------------------


def test_spreads_are_positive_decimals_on_weekdays(raw):
    facts = raw.select(
        (pl.col("parspread") <= 0).sum().alias("not_positive"),
        pl.col("parspread").median().alias("median"),
        (pl.col("date").dt.weekday() > 5).sum().alias("weekend"),
        pl.col("parspread").is_null().mean().alias("missing"),
    ).collect()
    assert facts["not_positive"][0] == 0
    # A typical name pays between 0.2% and 5%. A median of 80 would be basis points
    assert 0.002 < facts["median"][0] < 0.05
    assert facts["weekend"][0] == 0
    # Some distressed names are quoted upfront only
    assert facts["missing"][0] < 0.01


def test_only_senior_debt_without_restructuring(raw):
    assert raw.select(pl.col("tier").unique()).collect()["tier"].to_list() == ["SNRFOR"]
    clauses = raw.select(pl.col("docclause").unique()).collect()["docclause"]
    assert set(clauses) <= {"XR", "XR14"}


def test_repeated_rows_carry_the_same_spread(raw):
    """Markit repeats a quote for each coupon. The par spread must not depend on it."""
    different = (
        raw.group_by("date", "ticker", "redcode", "tenor", "docclause")
        .agg(pl.col("parspread").n_unique().alias("n"))
        .filter(pl.col("n") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    assert different <= 10  # 3 of 21 million


def test_no_year_is_missing_or_thin(five):
    years = (
        five.group_by(pl.col("date").dt.year().alias("year"))
        .agg(pl.col("ticker").n_unique().alias("names"), pl.col("date").n_unique().alias("days"))
        .sort("year")
    )
    assert years["year"].to_list() == list(range(2001, 2024))
    assert years["days"].min() >= 258  # Markit quotes on every weekday
    assert years.filter(pl.col("year") >= 2003)["names"].min() > 500


def test_later_quotes_are_not_stale(five):
    """In 2001 half of the quotes repeat the day before. From 2010 this must be rare."""
    same = pl.col("parspread") == pl.col("parspread").shift().over("ticker")
    share = (
        five.sort("ticker", "date")
        .with_columns(same.alias("same"), pl.col("date").dt.year().alias("year"))
        .group_by("year")
        .agg(pl.col("same").mean())
    )
    assert share.filter(pl.col("year") >= 2010)["same"].max() < 0.03


# ---- known events -------------------------------------------------------------------


@pytest.mark.parametrize(
    "ticker,filing",
    [
        ("DPH", "2005-10-08"),  # Delphi
        ("LEH", "2008-09-15"),  # Lehman Brothers
        ("WM", "2008-09-26"),  # Washington Mutual
        ("TRB", "2008-12-08"),  # Tribune
        ("IAR", "2009-03-31"),  # Idearc
        ("VC", "2009-05-28"),  # Visteon
        ("GM", "2009-06-01"),  # General Motors
        ("LEA", "2009-07-07"),  # Lear
        ("AMR", "2011-11-29"),  # American Airlines
        ("EK", "2012-01-19"),  # Eastman Kodak
    ],
)
def test_quotes_stop_at_the_bankruptcy(five, ticker, filing):
    last = five.filter(pl.col("ticker") == ticker)["date"].max()
    assert abs((pd.Timestamp(last) - pd.Timestamp(filing)).days) <= 30


@pytest.mark.parametrize(
    "redcode,date,price",
    [
        ("576D98", "2008-09-15", 8.625),  # Lehman Brothers
        ("9CCC54", "2008-09-27", 57.0),  # Washington Mutual
        ("3A7486", "2009-06-01", 12.5),  # General Motors
        ("0A18DB", "2011-11-29", 23.5),  # American Airlines
        ("29EBA7", "2012-01-19", 23.875),  # Eastman Kodak
    ],
)
def test_auction_prices_are_the_public_results(data, redcode, date, price):
    """Creditex publishes the final price of each auction."""
    events = pd.read_parquet(data("markit_credit_events.parquet"))
    event = events[(events["redcode"] == redcode) & (events["defaultdate"] == date)]
    assert event["auctionprice"].iloc[0] == pytest.approx(price)


def test_auctions_look_like_auctions(data):
    events = pd.read_parquet(data("markit_credit_events.parquet"))
    held = events.dropna(subset=["auctionprice", "auctiondate"])
    # A price per 100 of face value; a little above 100 is possible
    assert held["auctionprice"].between(0, 110).all()
    wait = (held["auctiondate"] - held["defaultdate"]).dt.days
    assert wait.min() > 0 and wait.median() < 45
    # Senior creditors get back about 30% on average, less than the usual 40%
    assert 20 < held.loc[held["crdauc_tier"] == "SNR", "auctionprice"].median() < 50


def test_spreads_of_known_names_in_known_episodes(five):
    assert spread(five, "GM", "2009-05-22") > 1  # days before it filed
    assert spread(five, "F", "2008-11-20") > 0.2  # asking Congress for a rescue
    assert spread(five, "GE", "2009-03-12") > 0.05  # fears about GE Capital
    assert spread(five, "WMT", "2007-01-31") < 0.002  # as safe as a company gets
    assert spread(five, "LEH", "2007-01-31") < 0.004  # nobody saw it coming
    assert spread(five, "LEH", "2008-09-12") > 0.04


def test_the_median_spread_follows_the_credit_cycle(five):
    median = (
        five.group_by(pl.col("date").dt.truncate("1mo").alias("month"))
        .agg(pl.col("parspread").median() * 1e4)
        .sort("month")
        .to_pandas()
        .set_index("month")["parspread"]
    )
    assert median.idxmax() in pd.date_range("2008-11-01", "2009-03-01", freq="MS")
    assert 200 < median.max() < 500
    calm = median["2004":"2007-06"]
    assert median["2004":].idxmin() in calm.index
    assert calm.median() < 60
    assert median["2020-03-01"] > 1.2 * median["2020-01-01"]


# ---- shape of the credit curve ------------------------------------------------------


@pytest.fixture(scope="module")
def curves(quotes):
    return drop_broken_curves(quotes).pivot(
        on="tenor", index=["ticker", "date"], values="parspread"
    )


@pytest.mark.parametrize("short,long", [("1Y", "3Y"), ("3Y", "5Y"), ("5Y", "7Y"), ("7Y", "10Y")])
def test_curves_of_safe_names_slope_up(curves, short, long):
    """A safe name can only get worse, so longer protection costs more."""
    safe = curves.filter(pl.col("5Y") < 0.01).drop_nulls([short, long])
    assert (safe[long] >= safe[short]).mean() > 0.95


def test_curves_of_distressed_names_slope_down(curves):
    """If default is near, the first years carry the risk."""
    distressed = curves.filter(pl.col("5Y") > 0.1).drop_nulls(["5Y", "10Y"])
    assert (distressed["10Y"] < distressed["5Y"]).mean() > 0.8


def test_few_quotes_do_not_fit_their_curve(quotes):
    """About 1 in 2,000. Many more would mean that two curves are mixed in the pull."""
    assert 1 - len(drop_broken_curves(quotes)) / len(quotes) < 0.002


# ---- rates, and Markit's own numbers ---------------------------------------------------


def test_treasury_yields_are_in_percent(data):
    data("fed_yield_curve.parquet"), data("fred.parquet")
    zero = load_fed_yield_curve()["SVENY05"].dropna()["2001":"2023"]
    bills = load_fred()["DGS3MO"].dropna()["2001":"2023"]
    assert 4 < zero["2001-01"].mean() < 6  # 5% before the cuts of 2001
    assert zero["2020-08"].mean() < 0.5  # near zero in the pandemic
    assert zero["2020-08"].mean() > 0.1  # would fail if it were a decimal
    assert 5 < bills["2023-08"].mean() < 6


def test_risky_duration_agrees_with_markit(raw, data):
    """
    Markit publishes the value of the premium leg (`riskypv01`) from 2008.

    Ours is a little lower, because Markit's contract runs up to three months longer.
    Above a 10% spread the two drift apart, because Markit then also lowers the recovery.
    See test_returns_agree_with_the_durations_of_markit for what that means for returns.
    """
    markit = (
        raw.filter(
            (pl.col("tenor") == "5Y")
            & (pl.col("country") == "United States")
            & (pl.col("parspread") < 0.1)
            & pl.col("riskypv01").is_not_null()
        )
        .select("date", "parspread", "riskypv01")
        .collect()
        .sample(200_000, seed=0)
    )
    dates = markit["date"].unique().sort()
    discount = calc_discount_factors(
        load_fed_yield_curve(), load_fred(), dates.to_pandas()
    ).to_numpy()
    rows = np.searchsorted(dates.to_numpy(), markit["date"].to_numpy())
    ours = calc_risky_duration(markit["parspread"].to_numpy(), discount[rows], 5)
    ratio = ours / markit["riskypv01"].to_numpy()
    assert 0.93 < np.median(ratio) < 1.0
    assert np.mean(np.abs(ratio - 1) < 0.12) > 0.97


def test_returns_agree_with_the_durations_of_markit(raw, quotes, data):
    """
    The value change of a contract with a 5% coupon, with our durations and with Markit's.
    Its spread starts between 3% and 30%, where upfront payments are large.
    """
    markit = (
        raw.filter(
            (pl.col("tenor") == "5Y")
            & (pl.col("country") == "United States")
            & pl.col("riskypv01").is_not_null()
        )
        .group_by("date", "ticker")
        .agg(pl.col("riskypv01").sort_by("docclause", descending=True).first())
        .collect()
    )
    ends = (
        get_month_end_quotes(quotes)
        .filter((pl.col("tenor") == "5Y") & pl.col("opens"))
        .join(markit, on=["date", "ticker"])
    )
    dates = ends["date"].unique().sort()
    discount = calc_discount_factors(
        load_fed_yield_curve(), load_fred(), dates.to_pandas()
    ).to_numpy()
    rows = np.searchsorted(dates.to_numpy(), ends["date"].to_numpy())
    ours = calc_risky_duration(ends["parspread"].to_numpy(), discount[rows], 5)
    above_coupon = pl.col("parspread") - 0.05
    ends = ends.with_columns(
        ours=above_coupon * pl.Series(ours), markit=above_coupon * pl.col("riskypv01")
    )
    pairs = ends.join(
        ends.with_columns(pl.col("Month").dt.offset_by("-1mo")),
        on=["ticker", "Month"],
        suffix="_next",
    ).filter(pl.col("parspread").is_between(0.03, 0.30))
    assert len(pairs) > 5_000
    a = pairs["ours"] - pairs["ours_next"]
    b = pairs["markit"] - pairs["markit_next"]
    assert np.corrcoef(a, b)[0, 1] > 0.95
    assert abs((a - b).mean()) < 0.002  # a month; the standard deviation is about 6%


def test_the_history_was_relabelled_after_the_papers(raw):
    """
    The clause XR14 belongs to contracts from September 2014 on. Nearly all older quotes
    have it, so Markit rebuilt the history after Palhares (2014) pulled it. If this fails,
    the vintage has changed again: compare the results with the notes.
    """
    old = raw.filter((pl.col("tenor") == "5Y") & (pl.col("date") < pl.datetime(2014, 9, 1)))
    share = old.select((pl.col("docclause") == "XR14").mean()).collect().item()
    assert share > 0.95


def test_posted_portfolios_are_the_file_we_know(data):
    """The benchmark itself: 20 portfolios from February 2001 to December 2012."""
    data("He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv")
    posted = load_posted()
    assert posted.shape == (143, 20)
    assert posted.index[0] == pd.Timestamp("2001-02-01")
    assert posted.index[-1] == pd.Timestamp("2012-12-01")
    assert posted["CDS_20"].mean() * 1e4 == pytest.approx(71.1, abs=0.1)
