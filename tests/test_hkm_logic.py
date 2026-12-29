"""Rules of the replication of He, Kelly, and Manela, on made-up quotes."""

import numpy as np
import pandas as pd
import pytest
from calc_cds_returns import calc_risky_duration
from compare_to_papers import HKM_PAPER, hkm_tables, newey_west_se
from replicate_hkm import assign_portfolios, calc_daily_returns, calc_hkm_portfolios

DATES = pd.bdate_range("2020-01-01", "2020-03-31")
DISCOUNT = np.ones((len(DATES), 40))


def names(**paths):
    return pd.DataFrame(
        {k: np.broadcast_to(v, len(DATES)) for k, v in paths.items()}, index=DATES
    ).astype(float)


def test_daily_return_uses_the_duration_of_the_day_before():
    path = np.where(np.arange(len(DATES)) < 10, 0.01, 0.02)
    r = calc_daily_returns(names(A=path), DISCOUNT)["A"]
    assert np.isnan(r.iloc[0])
    assert r.iloc[1] == pytest.approx(0.01 / 250)
    duration = calc_risky_duration([0.01], np.ones((1, 40)), 5)[0]
    assert r.iloc[10] == pytest.approx(0.01 / 250 - 0.01 * duration)


def test_the_six_percent_rule_throws_out_the_losing_day():
    """This is why the posted riskiest portfolio is so calm."""
    path = np.where(np.arange(len(DATES)) < 10, 0.055, 0.20)
    with_rule = calc_daily_returns(names(A=path), DISCOUNT)["A"]
    without = calc_daily_returns(names(A=path), DISCOUNT, max_quote=None)["A"]
    assert with_rule.min() > 0
    assert without.min() < -0.5


def test_portfolios_are_equal_in_size_and_ordered_by_spread():
    spreads = names(**{f"N{i:02d}": 0.001 * (i + 1) for i in range(40)})
    portfolio = assign_portfolios(spreads)
    assert (portfolio.iloc[0].value_counts() == 2).all()
    assert portfolio.iloc[0].is_monotonic_increasing


def test_portfolio_return_is_the_mean_of_its_members():
    spreads = names(**{f"N{i:02d}": 0.001 * (i + 1) for i in range(40)})
    returns = calc_hkm_portfolios(spreads, DISCOUNT)
    days = (DATES.to_period("M") == "2020-02").sum()
    expected = np.mean([(1 + s / 250) ** days - 1 for s in (0.001, 0.002)])
    assert returns.loc["2020-02-01", "CDS_01"] == pytest.approx(expected)


def test_newey_west_is_the_usual_standard_error_without_lags():
    x = np.random.default_rng(0).normal(size=500)
    assert newey_west_se(x, lags=0) == pytest.approx(x.std() / np.sqrt(500))


def test_tables_recover_known_betas_and_prices():
    """Portfolios made from two factors, with a price of risk that we choose."""
    rng = np.random.default_rng(1)
    months = pd.date_range("2001-04-01", "2012-12-01", freq="MS")
    quarters = months.to_period("Q").unique()
    factors = pd.DataFrame(rng.normal(0, 0.1, (len(quarters), 2)), index=quarters)
    factors -= factors.mean()
    beta = rng.uniform(0, 1, (20, 2))
    quarterly = 0.05 * beta[:, 0] + factors.to_numpy() @ beta.T
    monthly = pd.DataFrame(0.0, index=months, columns=range(20))
    monthly.iloc[::3] = quarterly
    tables = hkm_tables(monthly, factors)
    assert list(tables.index) == list(HKM_PAPER)
    assert tables["price of capital risk"] == pytest.approx(5.0)
    assert tables["price of market risk"] == pytest.approx(0.0, abs=1e-8)
    assert tables["mean beta on capital"] == pytest.approx(beta[:, 0].mean())
