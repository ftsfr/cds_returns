"""Rules of the return calculation, on made-up quotes with known answers. No data needed."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from calc_cds_returns import (
    LOSS_GIVEN_DEFAULT,
    PALHARES_MAX_SPREAD,
    QUOTED_YEARS,
    TENOR_YEARS,
    assign_credit_quintiles,
    book_defaults,
    calc_discount_factors,
    calc_monthly_contract_returns,
    calc_openings,
    calc_risky_duration,
    calculate_spread_portfolios,
    drop_broken_curves,
    find_defaults,
    get_month_end_quotes,
    palhares_replication,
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
    month_ends = get_month_end_quotes(quotes)
    rates = rates or make_rates()
    openings = calc_openings(month_ends, *rates)
    return calc_monthly_contract_returns(month_ends, openings, *rates)


def one_return(
    quotes, tenor="5Y", month=MARCH, ticker="A", rates=None, value="monthly_return"
):
    row = contract_returns(quotes, rates).filter(
        (pl.col("ticker") == ticker) & (pl.col("tenor") == tenor) & (pl.col("Month") == month)
    )
    assert len(row) == 1
    return row[value][0]


def make_events(*events):
    """Credit events from (ticker, default date, auction price, type, tier)."""
    return pd.DataFrame(
        [("RED" + t, pd.Timestamp(d), p, kind, tier) for t, d, p, kind, tier in events],
        columns=["redcode", "defaultdate", "auctionprice", "event_type", "crdauc_tier"],
    ).astype({"defaultdate": "datetime64[ns]", "auctionprice": float})


NO_EVENTS = make_events(("NOBODY", "2020-03-01", 40.0, "BANKRUPTCY", "SNR"))


def run_all(quotes, rates=None, events=NO_EVENTS):
    """Contract returns, portfolio returns and month-end quotes."""
    zero_yields, bills = rates or make_rates(2.0)
    return run_cds_calculation(
        zero_yields, bills, quotes, events, start_date=DATES[0], end_date=DATES[-1]
    )


def run(quotes, rates=None, events=NO_EVENTS):
    return run_all(quotes, rates, events)[:2]


def step(before, after, month=MARCH):
    """A spread that jumps at the start of `month`."""
    return np.where(DATES < month, before, after)


# ---- the return of one contract ---------------------------------------------------


@pytest.mark.parametrize("tenor", TENOR_YEARS)
def test_flat_curve_that_does_not_move_earns_one_month_of_premium(tenor):
    quotes = make_quotes({"A": 0.012})
    assert one_return(quotes, tenor, value="par_return") == pytest.approx(0.001)
    # The traded contract gets the difference to its coupon upfront, so a little less
    assert one_return(quotes, tenor) == pytest.approx(0.001, rel=0.05)


def survival_after(spread, quarters):
    return (1 + spread / (4 * LOSS_GIVEN_DEFAULT)) ** -np.arange(1.0, quarters + 1)


@pytest.mark.parametrize("before,after,coupon", [(0.02, 0.01, 0.01), (0.20, 0.35, 0.05)])
@pytest.mark.parametrize("tenor,years", TENOR_YEARS.items())
def test_traded_contract_is_coupon_and_upfront_payments(before, after, coupon, tenor, years):
    """Closed form with zero rates: coupon + upfront received - upfront paid to leave."""
    r = one_return(make_quotes({"A": step(before, after)}), tenor)
    received = (before - coupon) * survival_after(before, 4 * years).sum() / 4
    left = survival_after(after, 4 * years)
    paid = (after - coupon) * (left.sum() / 4 - left[-1] / 12)
    assert r == pytest.approx(coupon / 12 + received - paid)


def test_interest_is_earned_on_the_upfront_payment():
    """One month at a bill rate of 6% a year."""
    rates = make_rates(6.0)
    discount = calc_discount_factors(*rates, DATES[:1]).to_numpy()
    upfront = 0.15 * calc_risky_duration([0.20], discount, 5)[0]
    openings = calc_openings(get_month_end_quotes(make_quotes({"A": 0.20})), *rates)
    march = openings.filter((pl.col("tenor") == "5Y") & (pl.col("Month") == MARCH))
    assert march["upfront"][0] == pytest.approx(upfront * 1.005)


@pytest.mark.parametrize("spread", [0.005, 0.02, 0.08, 0.20, 0.50, 1.0, 2.0])
@pytest.mark.parametrize("value", ["monthly_return", "par_return"])
@pytest.mark.parametrize("rate", [0.0, 4.0])
def test_a_fair_contract_earns_nothing_on_average(spread, value, rate):
    """
    If defaults come as often as the spread says, a seller gains nothing on average:
    a small gain in most months and a large loss with a small probability.
    """
    quotes = make_quotes({"A": spread})
    rates = make_rates(rate)
    survives = one_return(quotes, value=value, rates=rates)
    openings = calc_openings(get_month_end_quotes(quotes), *rates).filter(
        (pl.col("tenor") == "5Y") & (pl.col("Month") == MARCH)
    )
    upfront = openings["upfront"][0] if value == "monthly_return" else 0.0
    default = (1 + spread / (4 * LOSS_GIVEN_DEFAULT)) ** (-4 / 12)
    default = 1 - default  # the probability of a default within a month
    average = (1 - default) * survives + default * (upfront - LOSS_GIVEN_DEFAULT)
    # Payments are quarterly in the duration, so this is not exact for very wide spreads
    assert abs(average) < 0.02 * default * LOSS_GIVEN_DEFAULT + spread**2 / 80


def test_safe_names_had_no_upfront_payment_before_april_2009():
    dates = pd.bdate_range("2008-01-01", "2008-04-30")
    month = pd.Timestamp("2008-03-01")
    move = np.where(dates < month, 0.0, 0.01)
    quotes = make_quotes({"SAFE": 0.02 + move, "RISKY": 0.08 + move}, dates=dates)
    rates = make_rates(3.0, dates)
    for ticker, same in [("SAFE", True), ("RISKY", False)]:
        traded, par = [
            one_return(quotes, month=month, ticker=ticker, rates=rates, value=v)
            for v in ("monthly_return", "par_return")
        ]
        assert (traded == pytest.approx(par, abs=1e-12)) == same


def test_nobody_gains_more_than_the_upfront_payment_and_the_premium():
    """
    A spread that falls from 200% to 1%. Without an upfront payment the gain would be
    almost ten times the most that a seller can lose, and nobody sells such a contract.
    """
    quotes = make_quotes({"A": step(2.0, 0.01)})
    assert one_return(quotes, value="par_return") > 5
    assert 0.4 < one_return(quotes) < 0.6 + 0.05 * 5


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


def default_returns(path, events, value="monthly_return"):
    """
    5Y returns of ticker A by month, after the defaults are booked. The coupon of a name at
    5% is 5%, so nothing is paid upfront and the return at default is minus the loss.
    """
    quotes = make_quotes({"A": path, "B": 0.01})
    openings = calc_openings(get_month_end_quotes(quotes), *make_rates())
    booked = book_defaults(
        contract_returns(quotes), openings, find_defaults(quotes, events)
    )
    a = booked.filter((pl.col("ticker") == "A") & (pl.col("tenor") == "5Y"))
    return dict(zip(a["Month"].dt.month(), a[value]))


def quoted_until(date, spread=0.05):
    return np.where(DATES <= date, spread, np.nan)


def bankruptcy(date, price=20.0, kind="BANKRUPTCY", tier="SNR"):
    return make_events(("A", date, price, kind, tier))


def test_default_costs_one_less_the_auction_price():
    returns = default_returns(quoted_until("2020-03-10"), bankruptcy("2020-03-11"))
    assert returns[3] == pytest.approx(-0.8)
    assert returns[2] == pytest.approx(0.05 / 12)
    assert 4 not in returns


def test_the_upfront_payment_is_kept_at_a_default():
    """At a spread of 50% the seller has 40% before the default, and the loss is 80%."""
    path = quoted_until("2020-03-10", spread=0.50)
    events = bankruptcy("2020-03-11")
    upfront = 0.45 * survival_after(0.50, 20).sum() / 4
    assert upfront > 0.4
    assert default_returns(path, events)[3] == pytest.approx(upfront - 0.8)
    assert default_returns(path, events, "par_return")[3] == pytest.approx(-0.8)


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


def test_foreign_and_stale_names_are_not_sorted_but_distressed_names_are(market):
    stale = np.where(DATES < "2020-02-15", 0.01, np.nan)
    stale = np.where(DATES >= "2020-03-01", 0.01, stale)
    extra = make_quotes({"DISTRESSED": 0.11, "STALE": stale})
    foreign = make_quotes({"FOREIGN": 0.01}).with_columns(pl.lit("Canada").alias("country"))
    contracts, _ = run(pl.concat([market, extra, foreign]))
    march = contracts.filter(pl.col("Month") == MARCH)
    in_portfolio = march.filter(pl.col("credit_quantile").is_not_null())["ticker"].unique()
    assert set(in_portfolio) == {f"N{i:02d}" for i in range(20)} | {"DISTRESSED"}
    distressed = march.filter(pl.col("ticker") == "DISTRESSED")
    assert distressed["credit_quantile"].unique().to_list() == [5]
    assert "FOREIGN" not in contracts["ticker"].to_list()


def test_a_name_that_blows_up_after_the_sort_stays_in_its_portfolio(market):
    """The sort looks at the end of the month before, not at what comes next."""
    contracts, _ = run(pl.concat([market, make_quotes({"BAD": step(0.05, 2.0)})]))
    bad = contracts.filter(
        (pl.col("ticker") == "BAD") & (pl.col("Month") == MARCH) & (pl.col("tenor") == "5Y")
    )
    assert bad["credit_quantile"][0] == 5
    assert bad["monthly_return"][0] < -0.3


def test_only_the_replication_of_palhares_has_a_limit(market):
    """A name at twice the limit moves the main portfolio, and not the replication."""
    high = 2 * PALHARES_MAX_SPREAD
    distressed = make_quotes({"BAD": step(high, 2 * high)})
    alone, both = run_all(market), run_all(pl.concat([market, distressed]))
    march = pl.col("Month") == MARCH
    main = [result[1].filter(march)["5Y_Q5"][0] for result in (alone, both)]
    assert main[1] < main[0] - 0.02
    limited = [palhares_replication(result[0], result[2]) for result in (alone, both)]
    assert limited[0].equals(limited[1])


def test_the_replication_of_palhares_uses_his_contract(market):
    """Above a spread of 5% the traded contract has an upfront payment, and his does not."""
    steps = {f"N{i}": step(0.07 + 0.002 * i, 0.07 + 0.003 * i) for i in range(1, 11)}
    returns, _, month_ends = run_all(make_quotes(steps))
    march = pl.col("Month") == MARCH
    contracts = returns.filter(march & (pl.col("tenor") == "5Y"))
    par = contracts["par_return"].mean()
    assert abs(par - contracts["monthly_return"].mean()) > 1e-4
    portfolios = palhares_replication(returns, month_ends).filter(march)
    five_year = [name for name in portfolios.columns if name.startswith("5Y_")]
    mean = sum(portfolios[name][0] for name in five_year) / len(five_year)
    assert mean == pytest.approx(par, abs=1e-9)


def test_twenty_portfolios_by_spread(market):
    """The sort of He, Kelly, and Manela, with our returns: 20 names, one in each."""
    contracts, _, month_ends = run_all(market)
    portfolios = calculate_spread_portfolios(contracts, month_ends).filter(
        pl.col("ds") == MARCH
    )
    assert portfolios["unique_id"].to_list() == [f"CDS_{i:02d}" for i in range(1, 21)]
    february = month_ends.filter(
        (pl.col("Month") == pd.Timestamp("2020-02-01")) & (pl.col("tenor") == "5Y")
    ).sort("parspread")
    members = contracts.filter((pl.col("Month") == MARCH) & (pl.col("tenor") == "5Y"))
    expected = february.select("ticker").join(members, on="ticker", maintain_order="left")
    np.testing.assert_allclose(portfolios["y"], expected["monthly_return"])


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
