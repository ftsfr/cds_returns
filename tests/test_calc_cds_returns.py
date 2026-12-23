"""CDS return rules, checked on synthetic quotes. The last tests use files on disk."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calc_cds_returns import (  # noqa: E402
    TENOR_YEARS,
    assign_credit_quintiles,
    calc_daily_contract_returns,
    calc_discount_factors,
    calc_risky_duration,
    calculate_monthly_contract_returns,
    run_cds_calculation,
    select_quotes,
)

DATES = pd.bdate_range("2020-01-01", "2020-04-30")
PORTFOLIOS = ROOT / "_data" / "ftsfr_cds_portfolio_returns.parquet"
HKM = ROOT / "_data" / "He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv"


def make_rates(level=0.0, dates=DATES):
    """Flat curves at `level` percent: zero-coupon yields and short yields."""
    zero_yields = pd.DataFrame(
        level, index=dates, columns=[f"SVENY{y:02d}" for y in range(1, 31)]
    )
    bills = pd.DataFrame(level, index=dates, columns=["DGS3MO", "DGS6MO"])
    return zero_yields, bills


def make_quotes(spreads, dates=DATES):
    """The same spread path at every tenor for each ticker in `spreads`."""
    frames = [
        pd.DataFrame(
            {
                "date": dates,
                "ticker": ticker,
                "tenor": tenor,
                "parspread": np.broadcast_to(path, len(dates)).astype(float),
                "country": "United States",
                "tier": "SNRFOR",
                "docclause": "XR14",
            }
        )
        for ticker, path in spreads.items()
        for tenor in TENOR_YEARS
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


def daily(quotes, rates=None):
    return calc_daily_contract_returns(quotes, *(rates or make_rates()))


def run(quotes, rates=None):
    zero_yields, bills = rates or make_rates(2.0)
    return run_cds_calculation(
        zero_yields, bills, quotes, start_date=DATES[0], end_date=DATES[-1]
    )


def test_seller_earns_the_carry_and_loses_when_the_spread_rises():
    path = np.full(len(DATES), 0.01)
    path[10:] = 0.02
    returns = daily(make_quotes({"A": path})).filter(pl.col("tenor") == "5Y")
    r = returns["daily_return"].to_numpy()
    assert np.isnan(r[0])
    assert r[1] == pytest.approx(0.01 / 250)
    risky_duration = calc_risky_duration([0.01], np.ones((1, 40)), 5)[0]
    assert r[10] == pytest.approx(0.01 / 250 - 0.01 * risky_duration)
    assert r[10] < 0


@pytest.mark.parametrize("years", TENOR_YEARS.values())
def test_risky_duration_is_the_tenor_without_rates_or_default(years):
    assert calc_risky_duration([0.0], np.ones((1, 40)), years) == pytest.approx(years)


def test_rates_are_read_in_percent():
    discount_factors = calc_discount_factors(*make_rates(4.0), DATES)
    assert discount_factors[5.0].iloc[0] == pytest.approx(np.exp(-0.2))
    assert discount_factors[10.0].iloc[0] == pytest.approx(np.exp(-0.4))


def test_missing_curve_raises():
    zero_yields, bills = make_rates(2.0, DATES[:20])
    with pytest.raises(ValueError):
        calc_discount_factors(zero_yields, bills, DATES)


def test_bond_market_holiday_does_not_void_the_month():
    quotes = make_quotes({"A": np.linspace(0.01, 0.02, len(DATES))})
    zero_yields, bills = make_rates(2.0)
    holiday = pd.Timestamp("2020-02-17")
    rates = zero_yields.drop(holiday), bills.drop(holiday)
    returns = daily(quotes, rates)
    assert returns["daily_return"].null_count() == len(TENOR_YEARS)
    pd.testing.assert_frame_equal(
        returns.to_pandas(), daily(quotes, (zero_yields, bills)).to_pandas()
    )


def test_a_held_position_books_the_whole_change_over_a_gap():
    path = np.full(len(DATES), 0.01)
    path[20:30] = np.nan  # last quote 28 January, next quote 12 February
    path[30:] = 0.03
    returns = daily(make_quotes({"A": path})).filter(pl.col("tenor") == "5Y")
    after_gap = returns.filter(pl.col("date") == DATES[30])["daily_return"][0]
    risky_duration = calc_risky_duration([0.01], np.ones((1, 40)), 5)[0]
    assert after_gap == pytest.approx(11 * 0.01 / 250 - 0.02 * risky_duration)


def test_a_quote_before_the_formation_window_does_not_open_a_position():
    path = np.full(len(DATES), 0.01)
    path[10:30] = np.nan  # last quote 14 January, next quote 12 February
    path[30:] = 0.03
    returns = daily(make_quotes({"A": path, "B": 0.01}))
    after_gap = returns.filter(
        (pl.col("ticker") == "A") & (pl.col("date") == DATES[30])
    )
    assert after_gap["daily_return"].null_count() == len(TENOR_YEARS)


def test_capital_loss_is_at_most_the_loss_given_default():
    path = np.full(len(DATES), 0.10)
    path[10:] = 5.0
    returns = daily(make_quotes({"A": path}))
    assert returns["daily_return"].min() == pytest.approx(0.10 / 250 - 0.6)


def test_hazard_rate_comes_from_the_5y_spread_and_a_loss_of_60_percent():
    quotes = make_quotes({"A": np.linspace(0.02, 0.03, len(DATES))}).with_columns(
        pl.when(pl.col("tenor") == "10Y")
        .then(pl.col("parspread") * 2)
        .otherwise(pl.col("parspread"))
        .alias("parspread")
    )
    r = daily(quotes).filter(pl.col("tenor") == "10Y")["daily_return"][1]
    survival = (1 + 0.02 / (4 * 0.6)) ** -np.arange(1.0, 41.0)
    step = 0.01 / (len(DATES) - 1)
    assert r == pytest.approx(0.04 / 250 - 2 * step * survival.sum() / 4)


def test_distressed_foreign_and_stale_names_are_not_sorted(market):
    dates = pd.Series(DATES)
    stale = np.where(dates < "2020-02-15", 0.01, np.nan)
    extra = make_quotes({"DISTRESSED": 0.6, "STALE": stale})
    foreign = make_quotes({"FOREIGN": 0.01}).with_columns(pl.lit("Canada").alias("country"))
    contracts, _ = run(pl.concat([market, extra, foreign]))
    march = contracts.filter(pl.col("Month") == pd.Timestamp("2020-03-01"))
    sorted_names = march.filter(pl.col("credit_quantile").is_not_null())["ticker"].unique()
    assert set(sorted_names) == {f"N{i:02d}" for i in range(20)}
    assert "DISTRESSED" in march["ticker"].to_list()
    assert "FOREIGN" not in contracts["ticker"].to_list()
    quintiles = assign_credit_quintiles(select_quotes(extra, DATES[0], DATES[-1]))
    assert quintiles.filter(pl.col("Month") == pd.Timestamp("2020-03-01")).is_empty()


def test_portfolios_have_the_volatility_of_the_5y_portfolio(market):
    portfolios = run(market)[1]
    for tenor in TENOR_YEARS:
        assert portfolios[f"{tenor}_Q2"].std() == pytest.approx(portfolios["5Y_Q2"].std())


def test_order_and_duplicate_quotes_do_not_matter(market):
    cheap = market.with_columns(pl.col("parspread") * 0.5)
    subordinated = cheap.with_columns(pl.lit("SUBLT2").alias("tier"))
    old_clause = cheap.with_columns(pl.lit("XR").alias("docclause"))
    doubled = pl.concat([subordinated, old_clause, market, market]).sample(
        fraction=1.0, shuffle=True, seed=1
    )
    for clean, other in zip(run(market), run(doubled)):
        pd.testing.assert_frame_equal(clean.to_pandas(), other.to_pandas())


def test_quintiles_ignore_quotes_of_the_return_month(market):
    march = pd.Timestamp("2020-03-01")
    changed = market.with_columns(
        pl.when(pl.col("date") >= march)
        .then(0.05 - pl.col("parspread"))
        .otherwise(pl.col("parspread"))
        .alias("parspread")
    )
    before, after = [
        assign_credit_quintiles(quotes).filter(pl.col("Month") == march)
        for quotes in (market, changed)
    ]
    assert before.equals(after)
    assert before["credit_quantile"].unique().sort().to_list() == [1, 2, 3, 4, 5]
    last = market.filter((pl.col("date") == pd.Timestamp("2020-02-28")) & (pl.col("tenor") == "5Y"))
    assert before.join(last, on="ticker").sort("parspread")["credit_quantile"].is_sorted()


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
    """The 10Y quotes start in March: the other months are missing, not shifted."""
    late = market.filter(
        (pl.col("tenor") != "10Y") | (pl.col("date") >= pd.Timestamp("2020-03-02"))
    )
    portfolios = run(late)[1]
    assert portfolios["Month"].dt.month().to_list() == [2, 3, 4]
    assert portfolios["10Y_Q1"].is_null().to_list() == [True, False, False]


def test_monthly_returns_compound(market):
    returns = daily(market)
    monthly = calculate_monthly_contract_returns(returns)
    one = returns.to_pandas().query("ticker == 'N00' and tenor == '5Y'")
    one = one[one["date"].dt.month == 3]["daily_return"]
    actual = monthly.filter(
        (pl.col("ticker") == "N00")
        & (pl.col("tenor") == "5Y")
        & (pl.col("Month") == pd.Timestamp("2020-03-01"))
    )["monthly_return"][0]
    assert actual == pytest.approx((1 + one).prod() - 1)


def load_portfolios():
    return pd.read_parquet(PORTFOLIOS).pivot(index="ds", columns="unique_id", values="y")


@pytest.mark.skipif(not PORTFOLIOS.exists(), reason="needs the pipeline output")
def test_volatility_rises_with_credit_risk():
    volatility = load_portfolios()[[f"5Y_Q{q}" for q in range(1, 6)]].std()
    assert volatility.is_monotonic_increasing


@pytest.mark.skipif(
    not (PORTFOLIOS.exists() and HKM.exists()),
    reason="needs the pipeline output and the he_kelly_manela repository",
)
def test_correlation_with_the_posted_portfolios():
    """HKM post 20 portfolios sorted on the 5Y spread, with the riskless rate added."""
    posted = pd.read_csv(HKM).dropna(subset=["yyyymm"])
    posted.index = pd.to_datetime(posted["yyyymm"].astype(int).astype(str), format="%Y%m")
    excess = posted.filter(like="CDS_").sub(posted["rf"], axis=0).dropna()
    portfolios = load_portfolios()
    for q in range(1, 6):
        columns = [f"CDS_{i:02d}" for i in range(4 * q - 3, 4 * q + 1)]
        benchmark = excess[columns].mean(axis=1)
        assert portfolios[f"5Y_Q{q}"].corr(benchmark) > 0.8
