"""Rules of the return calculation, on made-up quotes with known answers. No data needed."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from calc_cds_returns import (
    LOSS_GIVEN_DEFAULT,
    QUOTED_YEARS,
    TENOR_YEARS,
    assign_credit_quintiles,
    book_defaults,
    calc_discount_factors,
    calc_monthly_contract_returns,
    calc_risky_duration,
    drop_broken_curves,
    find_defaults,
    get_month_end_quotes,
    run_cds_calculation,
    select_quotes,
)

DATES = pd.bdate_range("2020-01-01", "2020-04-30")
MARCH = pd.Timestamp("2020-03-01")


def make_rates(level=0.0, dates=DATES):
    """Flat curves at `level` percent: zero-coupon yields and short yields."""
    zero_yields = pd.DataFrame(
        level, index=dates, columns=[f"SVENY{y:02d}" for y in range(1, 31)]
    )
    bills = pd.DataFrame(level, index=dates, columns=["DGS3MO", "DGS6MO"])
    return zero_yields, bills


def make_quotes(spreads, dates=DATES, slope=0.0):
    """
    Quotes for each ticker in `spreads`: a number, or one spread per date.

    `slope` is the rise of the spread per year of maturity, 0 at 5 years.
    """
    frames = [
        pd.DataFrame(
            {
                "date": dates,
                "ticker": ticker,
                "redcode": "RED" + ticker,
                "tenor": tenor,
                "parspread": np.broadcast_to(path, len(dates)) + slope * (years - 5),
                "country": "United States",
                "tier": "SNRFOR",
                "docclause": "XR14",
            }
        )
        for ticker, path in spreads.items()
        for tenor, years in QUOTED_YEARS.items()
    ]
    return pl.from_pandas(pd.concat(frames, ignore_index=True).dropna())


@pytest.fixture
def market():
    """Twenty names whose spreads move every day."""
    rng = np.random.default_rng(0)
    return make_quotes(
        {
            f"N{i:02d}": 0.002 * (i + 1) * np.exp(rng.normal(0, 0.02, len(DATES)).cumsum())
            for i in range(20)
        }
    )


def contract_returns(quotes, rates=None):
    return calc_monthly_contract_returns(
        get_month_end_quotes(quotes), *(rates or make_rates())
    )


def one_return(quotes, tenor="5Y", month=MARCH, ticker="A", rates=None):
    row = contract_returns(quotes, rates).filter(
        (pl.col("ticker") == ticker) & (pl.col("tenor") == tenor) & (pl.col("Month") == month)
    )
    assert len(row) == 1
    return row["monthly_return"][0]


def make_events(*events):
    """Credit events from (ticker, default date, auction price, type, tier)."""
    return pd.DataFrame(
        [("RED" + t, pd.Timestamp(d), p, kind, tier) for t, d, p, kind, tier in events],
        columns=["redcode", "defaultdate", "auctionprice", "event_type", "crdauc_tier"],
    ).astype({"defaultdate": "datetime64[ns]", "auctionprice": float})


NO_EVENTS = make_events(("NOBODY", "2020-03-01", 40.0, "BANKRUPTCY", "SNR"))


def run(quotes, rates=None, events=NO_EVENTS):
    zero_yields, bills = rates or make_rates(2.0)
    return run_cds_calculation(
        zero_yields, bills, quotes, events, start_date=DATES[0], end_date=DATES[-1]
    )


def step(before, after, month=MARCH):
    """A spread that jumps at the start of `month`."""
    return np.where(DATES < month, before, after)


# ---- the return of one contract ---------------------------------------------------


@pytest.mark.parametrize("tenor", TENOR_YEARS)
def test_flat_curve_that_does_not_move_earns_one_month_of_premium(tenor):
    assert one_return(make_quotes({"A": 0.012}), tenor) == pytest.approx(0.001)


@pytest.mark.parametrize("tenor,years", TENOR_YEARS.items())
def test_return_is_the_premium_less_the_change_times_the_new_duration(tenor, years):
    """Closed form with zero rates: survival is (1 + S/(4L))^-quarters."""
    r = one_return(make_quotes({"A": step(0.01, 0.02)}), tenor)
    survival = (1 + 0.02 / (4 * 0.6)) ** -np.arange(1.0, 4 * years + 1)
    duration = survival.sum() / 4 - survival[-1] / 12
    assert r == pytest.approx(0.01 / 12 - 0.01 * duration)


def test_seller_loses_when_the_spread_rises_and_gains_when_it_falls():
    assert one_return(make_quotes({"A": step(0.01, 0.02)})) < -0.03
    assert one_return(make_quotes({"A": step(0.02, 0.01)})) > 0.03


def test_loss_is_never_more_than_the_loss_given_default():
    """With the duration of the day before, this loss would be more than 1000%."""
    for after in (0.5, 5.0, 50.0):
        r = one_return(make_quotes({"A": step(0.05, after)}))
        assert -LOSS_GIVEN_DEFAULT < r < -0.35


def test_upward_curve_earns_the_roll_down():
    """One month less of maturity is worth slope/12 of spread, times the duration."""
    slope = 0.001
    flat = one_return(make_quotes({"A": 0.01}))
    upward = one_return(make_quotes({"A": 0.01}, slope=slope))
    assert upward - flat == pytest.approx(slope / 12 * 4.8, rel=0.05)
    assert one_return(make_quotes({"A": 0.01}, slope=-slope)) < flat


def test_without_a_shorter_quote_there_is_no_roll_down():
    quotes = make_quotes({"A": 0.01}, slope=0.001).filter(pl.col("tenor") != "3Y")
    assert one_return(quotes) == pytest.approx(0.01 / 12)


def test_position_opens_only_near_the_end_of_the_month():
    late = np.where((DATES < "2020-02-26") | (DATES >= "2020-03-01"), 0.01, np.nan)
    early = np.where((DATES < "2020-02-12") | (DATES >= "2020-03-01"), 0.01, np.nan)
    returns = contract_returns(make_quotes({"A": late, "B": early, "C": 0.01}))
    march = returns.filter(pl.col("Month") == MARCH)
    assert set(march["ticker"]) == {"A", "C"}


def test_quotes_that_stop_inside_the_month_book_the_loss_so_far():
    path = np.where(DATES < "2020-03-01", 0.05, 0.60)
    path = np.where(DATES > "2020-03-10", np.nan, path)
    assert one_return(make_quotes({"A": path, "B": 0.01})) < -0.3
    april = contract_returns(make_quotes({"A": path, "B": 0.01})).filter(
        pl.col("Month") > MARCH
    )
    assert set(april["ticker"]) == {"B"}


# ---- defaults -----------------------------------------------------------------------


def default_returns(path, events):
    """5Y returns of ticker A by month, after the defaults are booked."""
    quotes = make_quotes({"A": path, "B": 0.01})
    marked = contract_returns(quotes)
    booked = book_defaults(
        marked, get_month_end_quotes(quotes), find_defaults(quotes, events)
    )
    a = booked.filter((pl.col("ticker") == "A") & (pl.col("tenor") == "5Y"))
    return dict(zip(a["Month"].dt.month(), a["monthly_return"]))


def quoted_until(date, spread=0.05):
    return np.where(DATES <= date, spread, np.nan)


def bankruptcy(date, price=20.0, kind="BANKRUPTCY", tier="SNR"):
    return make_events(("A", date, price, kind, tier))


def test_default_costs_one_less_the_auction_price():
    returns = default_returns(quoted_until("2020-03-10"), bankruptcy("2020-03-11"))
    assert returns[3] == pytest.approx(-0.8)
    assert returns[2] == pytest.approx(0.05 / 12)
    assert 4 not in returns


def test_default_after_the_last_quote_is_booked_on_the_last_position():
    """The quotes stop at the end of February and the company files in May."""
    returns = default_returns(quoted_until("2020-02-28"), bankruptcy("2020-05-15"))
    assert returns[3] == pytest.approx(-0.8)
    assert 4 not in returns


def test_a_position_that_cannot_be_left_bears_the_default():
    """
    Great Lakes in 2009: the quotes stop in the middle of a month, and the default comes
    in a later one. There is no month-end price at which to leave the position.
    """
    returns = default_returns(quoted_until("2020-02-14"), bankruptcy("2020-04-06"))
    assert returns[2] == pytest.approx(-0.8)
    assert 3 not in returns and 4 not in returns


def test_bonds_above_par_give_no_gain():
    """The buyer of protection does not have to pay if the bonds are worth more than par."""
    returns = default_returns(quoted_until("2020-03-10"), bankruptcy("2020-03-11", price=105.75))
    assert returns[3] == 0


def test_quotes_after_the_default_open_no_position():
    returns = default_returns(quoted_until("2020-04-10"), bankruptcy("2020-03-20"))
    assert returns[3] == pytest.approx(-0.8)
    assert 4 not in returns


@pytest.mark.parametrize(
    "event",
    [
        bankruptcy("2020-03-11", kind="RESTRUCTURING"),  # not covered by the XR clause
        bankruptcy("2020-03-11", tier="SUB"),  # another debt class
        bankruptcy("2020-03-11", price=None),  # no auction was held
        bankruptcy("2020-06-25"),  # long after the last quote
        bankruptcy("2019-12-15"),  # before the first quote
    ],
)
def test_other_events_are_not_booked(event):
    returns = default_returns(quoted_until("2020-03-10"), event)
    assert returns[3] == pytest.approx(0.05 / 12)


def test_default_reaches_the_portfolio(market):
    bad = make_quotes({"BAD": quoted_until("2020-03-10")})
    events = make_events(("BAD", "2020-03-11", 0.0, "BANKRUPTCY", "SNR"))
    quotes = pl.concat([market, bad])
    contracts, _ = run(quotes, events=events)
    march = contracts.filter(
        (pl.col("Month") == MARCH)
        & (pl.col("tenor") == "5Y")
        & (pl.col("credit_quantile") == 5)
    )
    assert march.filter(pl.col("ticker") == "BAD")["monthly_return"].to_list() == [-1.0]
    assert march["default"].sum() == 1


# ---- duration and discounting -----------------------------------------------------


@pytest.mark.parametrize("years", TENOR_YEARS.values())
def test_risky_duration_is_the_tenor_without_rates_or_default(years):
    assert calc_risky_duration([0.0], np.ones((1, 40)), years) == pytest.approx(years)


def test_risky_duration_falls_with_the_spread_and_with_rates():
    spreads = np.array([0.001, 0.01, 0.05, 0.2, 1.0])
    durations = calc_risky_duration(spreads, np.ones((5, 40)), 5)
    assert (np.diff(durations) < 0).all()
    discount = calc_discount_factors(*make_rates(5.0), DATES[:1]).to_numpy()
    assert calc_risky_duration([0.01], discount, 5) < calc_risky_duration(
        [0.01], np.ones((1, 40)), 5
    )


def test_rates_are_read_in_percent():
    discount_factors = calc_discount_factors(*make_rates(4.0), DATES)
    assert discount_factors[5.0].iloc[0] == pytest.approx(np.exp(-0.2))
    assert discount_factors[10.0].iloc[0] == pytest.approx(np.exp(-0.4))


def test_missing_curve_raises():
    zero_yields, bills = make_rates(2.0, DATES[:20])
    with pytest.raises(ValueError):
        calc_discount_factors(zero_yields, bills, DATES)


def test_bond_market_holiday_uses_the_curve_of_the_day_before():
    zero_yields, bills = make_rates(2.0)
    last = pd.Timestamp("2020-03-31")
    quotes = make_quotes({"A": np.linspace(0.01, 0.02, len(DATES))})
    with_holiday = one_return(quotes, rates=(zero_yields.drop(last), bills.drop(last)))
    assert with_holiday == pytest.approx(one_return(quotes, rates=(zero_yields, bills)))


# ---- which quotes are used ---------------------------------------------------------


def test_quotes_that_do_not_fit_their_curve_are_dropped():
    quotes = make_quotes({"DAL": 0.01, "OK": 0.01}).with_columns(
        pl.when((pl.col("ticker") == "DAL") & (pl.col("tenor") == "10Y"))
        .then(0.51)
        .otherwise(pl.col("parspread"))
        .alias("parspread")
    )
    clean = drop_broken_curves(quotes)
    dropped = quotes.join(clean, on=["ticker", "tenor", "date"], how="anti")
    assert set(dropped.select("ticker", "tenor").unique().rows()) == {("DAL", "10Y")}


def test_a_broken_curve_makes_no_return(market):
    """Delta in 2007: the 10Y quote is 51% on the last day of the month, then 1% again."""
    delta = make_quotes({"DAL": 0.01}).with_columns(
        pl.when((pl.col("tenor") == "10Y") & (pl.col("date") == pd.Timestamp("2020-02-28")))
        .then(0.51)
        .otherwise(pl.col("parspread"))
        .alias("parspread")
    )
    contracts, _ = run(pl.concat([market, delta]))
    returns = contracts.filter(pl.col("ticker") == "DAL")["monthly_return"]
    assert returns.abs().max() < 0.01


def test_a_steep_one_year_quote_is_kept():
    quotes = make_quotes({"A": 0.01}).with_columns(
        pl.when(pl.col("tenor") == "1Y").then(0.001).otherwise(0.01).alias("parspread")
    )
    assert len(drop_broken_curves(quotes)) == len(quotes)


def test_order_duplicates_and_other_debt_do_not_matter(market):
    cheap = market.with_columns(pl.col("parspread") * 0.5)
    subordinated = cheap.with_columns(pl.lit("SUBLT2").alias("tier"))
    old_clause = cheap.with_columns(pl.lit("XR").alias("docclause"))
    foreign = cheap.with_columns(pl.lit("Canada").alias("country"))
    doubled = pl.concat([subordinated, old_clause, foreign, market, market]).sample(
        fraction=1.0, shuffle=True, seed=1
    )
    for clean, other in zip(run(market), run(doubled)):
        pd.testing.assert_frame_equal(clean.to_pandas(), other.to_pandas())


# ---- the sort and the portfolios ---------------------------------------------------


def test_distressed_foreign_and_stale_names_are_not_sorted(market):
    stale = np.where(DATES < "2020-02-15", 0.01, np.nan)
    stale = np.where(DATES >= "2020-03-01", 0.01, stale)
    extra = make_quotes({"DISTRESSED": 0.11, "STALE": stale})
    foreign = make_quotes({"FOREIGN": 0.01}).with_columns(pl.lit("Canada").alias("country"))
    contracts, _ = run(pl.concat([market, extra, foreign]))
    march = contracts.filter(pl.col("Month") == MARCH)
    in_portfolio = march.filter(pl.col("credit_quantile").is_not_null())["ticker"].unique()
    assert set(in_portfolio) == {f"N{i:02d}" for i in range(20)}
    assert "DISTRESSED" in march["ticker"].to_list()
    assert "FOREIGN" not in contracts["ticker"].to_list()


def test_a_name_that_blows_up_after_the_sort_stays_in_its_portfolio(market):
    """The distress limit looks at the day of the sort only, not at what comes next."""
    contracts, _ = run(pl.concat([market, make_quotes({"BAD": step(0.05, 2.0)})]))
    bad = contracts.filter(
        (pl.col("ticker") == "BAD") & (pl.col("Month") == MARCH) & (pl.col("tenor") == "5Y")
    )
    assert bad["credit_quantile"][0] == 5
    assert bad["monthly_return"][0] < -0.3


def test_quintiles_ignore_quotes_of_the_return_month(market):
    changed = market.with_columns(
        pl.when(pl.col("date") >= MARCH)
        .then(0.05 - pl.col("parspread"))
        .otherwise(pl.col("parspread"))
        .alias("parspread")
    )
    before, after = [
        assign_credit_quintiles(get_month_end_quotes(quotes)).filter(
            pl.col("Month") == MARCH
        )
        for quotes in (market, changed)
    ]
    assert before.equals(after)
    assert before["credit_quantile"].value_counts()["count"].to_list() == [4] * 5
    last = market.filter(
        (pl.col("date") == pd.Timestamp("2020-02-28")) & (pl.col("tenor") == "5Y")
    )
    joined = before.join(last, on="ticker").sort("parspread")
    assert joined["credit_quantile"].is_sorted()


def test_portfolio_is_the_mean_of_members_in_the_right_month(market):
    contracts, portfolios = run(market)
    expected = (
        contracts.filter((pl.col("tenor") == "5Y") & (pl.col("credit_quantile") == 3))
        .group_by("Month")
        .agg(pl.col("monthly_return").mean())
        .sort("Month")
    )
    assert portfolios["Month"].to_list() == expected["Month"].to_list()
    np.testing.assert_allclose(portfolios["5Y_Q3"], expected["monthly_return"])


def test_late_portfolio_stays_in_its_month(market):
    """The 10Y quotes start in February: the other months are missing, not shifted."""
    late = market.filter(
        (pl.col("tenor") != "10Y") | (pl.col("date") >= pd.Timestamp("2020-02-03"))
    )
    portfolios = run(late)[1]
    assert portfolios["Month"].dt.month().to_list() == [2, 3, 4]
    assert portfolios["10Y_Q1"].is_null().to_list() == [True, False, False]


def test_portfolios_have_the_volatility_of_the_5y_portfolio(market):
    portfolios = run(market)[1]
    for tenor in TENOR_YEARS:
        assert portfolios[f"{tenor}_Q2"].std() == pytest.approx(portfolios["5Y_Q2"].std())


def test_select_quotes_prefers_the_newest_clause():
    new = make_quotes({"A": 0.02})
    old = make_quotes({"A": 0.01}).with_columns(pl.lit("XR").alias("docclause"))
    assert set(select_quotes(pl.concat([old, new]), DATES[0], DATES[-1])["parspread"]) == {
        0.02
    }
