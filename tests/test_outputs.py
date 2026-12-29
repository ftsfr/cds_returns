"""
Do the finished datasets agree with the published numbers, and do they make sense?

"Published" is Palhares (2014), table 1, and He, Kelly, and Manela (2017, HKM), posted returns
and tables 4 and 5. The main files (`ftsfr_*`) must be close to them. The replications, with
choices that we make only to get closer, must be closer in what the notes say.
"""

import numpy as np
import pandas as pd
import pytest
from compare_to_papers import (
    HKM_PAPER,
    PALHARES_MEAN,
    compare_with_posted,
    hkm_tables,
    load_factors,
    load_posted,
    load_wide,
    palhares_long_short,
    palhares_table1,
)


@pytest.fixture(scope="module")
def portfolios(data):
    return load_wide(data("cds_portfolio_returns.parquet"), "palhares")


@pytest.fixture(scope="module")
def palhares_replication(data):
    return load_wide(data("cds_portfolio_returns.parquet"), "palhares", "excess_return_paper_method")


@pytest.fixture(scope="module")
def hkm_sort(data):
    return load_wide(data("cds_portfolio_returns.parquet"), "hkm")


@pytest.fixture(scope="module")
def contracts(data):
    return pd.read_parquet(data("ftsfr_cds_contract_returns.parquet"))


@pytest.fixture(scope="module")
def replication(data):
    return load_wide(data("cds_portfolio_returns.parquet"), "hkm", "excess_return_paper_method")


@pytest.fixture(scope="module")
def posted(data):
    data("He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv")
    return load_posted()


@pytest.fixture(scope="module")
def factors(data):
    data("He_Kelly_Manela_Factors_And_Test_Assets.csv")
    return load_factors()


# ---- the files ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,series",
    [
        ("ftsfr_cds_portfolio_returns", 20),
        ("ftsfr_cds_contract_returns", None),
    ],
)
def test_file_format(data, name, series):
    df = pd.read_parquet(data(f"{name}.parquet"))
    assert list(df.columns) == ["unique_id", "ds", "y"]
    assert not df.duplicated(["unique_id", "ds"]).any()
    assert np.isfinite(df["y"]).all()
    assert (df["ds"].dt.day == 1).all()
    if series:
        assert df["unique_id"].nunique() == series


def test_table_of_all_versions(data):
    df = pd.read_parquet(data("cds_portfolio_returns.parquet"))
    assert not df.duplicated(["sort", "portfolio", "date"]).any()
    assert df.groupby("sort")["portfolio"].nunique().to_dict() == {"hkm": 20, "palhares": 20}
    assert set(df.loc[df["sort"] == "hkm", "tenor"]) == {5}
    assert set(df.loc[df["sort"] == "palhares", "tenor"]) == {3, 5, 7, 10}
    # Its main column has the values of the FTSFR file
    ours = df[df["sort"] == "palhares"].dropna(subset=["excess_return"])
    ftsfr = pd.read_parquet(data("ftsfr_cds_portfolio_returns.parquet"))
    both = ftsfr.merge(
        ours, left_on=["unique_id", "ds"], right_on=["portfolio", "date"], validate="one_to_one"
    )
    assert len(both) == len(ftsfr) == len(ours)
    assert (both["y"] == both["excess_return"]).all()


def test_no_month_is_missing(portfolios, hkm_sort):
    for returns in (portfolios, hkm_sort):
        months = pd.date_range(returns.index[0], returns.index[-1], freq="MS")
        assert returns.index.equals(months)
        # In 2001 some portfolios have no member
        assert returns["2002":].notna().all(axis=None)


# ---- Palhares (2014), table 1 ------------------------------------------------------------


def test_means_are_close_to_palhares(portfolios, palhares_replication):
    """27 basis points a year on average for our file, 15 for the replication."""
    for returns, largest_mean_gap in [(portfolios, 35), (palhares_replication, 20)]:
        table = palhares_table1(returns)
        gap = table["mean"] - table["mean_paper"]
        # Each of the 20 means is within one of his standard errors
        assert (gap.abs() < table["se_paper"]).all(), table
        # The means go from -17 to 597
        assert gap.abs().mean() < largest_mean_gap
        assert np.corrcoef(table["mean"], table["mean_paper"])[0, 1] > 0.98


def test_standard_errors_are_close_to_palhares(portfolios, palhares_replication):
    ratio = palhares_table1(palhares_replication).eval("se / se_paper")
    assert ratio.between(0.85, 1.45).all(), ratio
    # He seems to have fewer distressed names, so ours move more
    ratio = palhares_table1(portfolios).eval("se / se_paper")
    assert ratio.between(0.95, 1.65).all(), ratio


def test_long_minus_short_contracts(portfolios, palhares_replication):
    """
    His main result. Ours is higher in every quintile, by up to 1.2 of his standard errors.
    """
    for returns in (portfolios, palhares_replication):
        table = palhares_long_short(returns)
        assert (table["mean"] > 0).all()
        assert table["gap_in_se"].abs().max() < 1.5, table
    assert (table["mean_paper"].diff().dropna() > 0).all()  # the numbers of the paper
    # The column of the paper is the difference of two others
    assert np.allclose(table["mean_paper"], PALHARES_MEAN[:, 0] - PALHARES_MEAN[:, 3], atol=0.02)


@pytest.fixture(scope="module")
def limits(data):
    """Results by limit on the spread, for each contract, all names, defaults booked."""
    path = data("spread_limits.csv", folder="_output")
    table = pd.read_csv(path, keep_default_na=False)
    assert len(table) == 44
    table = table[(table["defaults"] == "yes") & (table["names"] == "all")]
    return {c: t.set_index("limit") for c, t in table.groupby("contract")}


def test_no_spread_limit_is_needed_for_the_traded_contract(limits):
    """
    This is why the main file drops no names: from a limit of 8% to none, nothing much
    changes. Without an upfront payment the riskiest names take over.
    """
    wide = ["8%", "10%", "12%", "15%", "20%", "30%", "50%", "none"]
    traded, par = limits["traded"].loc[wide], limits["par"].loc[wide]
    assert (traded["largest_gap_in_se"] < 0.8).all(), traded
    assert np.ptp(traded["mean_5Y_Q5"]) < 120, traded
    assert np.ptp(par["mean_5Y_Q5"]) > 300, par
    assert par.loc["none", "largest_gap_in_se"] > 1.5


def test_limit_file_is_not_from_an_older_version(limits, portfolios, palhares_replication):
    for returns, contract, limit in [
        (portfolios, "traded", "none"),
        (palhares_replication, "par", "10%"),
    ]:
        gap = palhares_table1(returns).eval("mean - mean_paper").abs().mean()
        assert limits[contract].loc[limit, "mean_gap"] == pytest.approx(gap, abs=0.01)
    assert limits["par"]["mean_gap"].idxmin() == "10%"  # his table fits best there


def test_short_tenors_earn_more_and_risky_names_earn_more(portfolios):
    """The two results of the paper, on the whole sample to 2023."""
    mean = portfolios.mean()
    for q in range(1, 6):
        assert mean[f"3Y_Q{q}"] > mean[f"10Y_Q{q}"]
    for tenor in ("3Y", "5Y", "7Y", "10Y"):
        assert mean[[f"{tenor}_Q{q}" for q in range(1, 6)]].is_monotonic_increasing


# ---- He, Kelly, and Manela (2017) ------------------------------------------------------------


def test_replicates_the_posted_portfolios(replication, posted):
    table = compare_with_posted(replication, posted)
    assert table["correlation"].mean() > 0.87  # 0.89
    assert table["correlation"].min() > 0.75  # portfolio 19
    assert (table["mean"] - table["mean_posted"]).abs().mean() < 3  # basis points a month
    ratio = table["volatility"] / table["volatility_posted"]
    assert ratio.between(0.7, 1.2).all(), ratio
    # October 2008: the riskiest portfolio lost less than the nine before it
    assert abs(table.loc["CDS_20", "oct_2008"] - table.loc["CDS_20", "oct_2008_posted"]) < 100


@pytest.mark.parametrize("start,end,floor", [("2002", "2006", 0.70), ("2007", "2012", 0.88)])
def test_replication_holds_in_each_half(replication, posted, start, end, floor):
    a, b = replication.loc[start:end], posted.loc[start:end]
    assert a.corrwith(b).mean() > floor


def test_posted_data_give_the_tables_of_the_paper(posted, factors):
    """Our code for tables 4 and 5, on their data: every number to two decimals."""
    tables = hkm_tables(posted, factors)
    for name, value in HKM_PAPER.items():
        assert tables[name] == pytest.approx(value, abs=0.02), name


def test_replication_gives_table_4(replication, posted, factors):
    tables = hkm_tables(replication.loc[posted.index], factors)
    assert tables["mean excess return"] == pytest.approx(0.28, abs=0.05)
    assert tables["dispersion of mean excess returns"] == pytest.approx(0.52, abs=0.08)
    assert tables["mean beta on capital"] == pytest.approx(0.06, abs=0.03)
    assert tables["mean beta on the market"] == pytest.approx(0.04, abs=0.03)
    assert tables["price of capital risk"] > 5  # table 5: 11.08, here 7.8


def test_our_returns_in_their_sort(hkm_sort, posted, factors):
    """
    With all names and all losses, and no rule taken from their data, we are as close in
    correlation as the replication. The riskiest portfolios move more than theirs.
    """
    table = compare_with_posted(hkm_sort, posted)
    assert table["correlation"].mean() > 0.86  # 0.89, the same as the replication
    assert table["correlation"].min() > 0.70  # portfolio 20
    safe = (table["volatility"] / table["volatility_posted"]).iloc[:7]
    assert safe.between(0.8, 1.25).all(), table
    risky = (table["volatility"] / table["volatility_posted"]).iloc[15:]
    assert risky.between(1.3, 2.0).all(), table
    tables = hkm_tables(hkm_sort.loc[posted.index], factors)
    assert tables["dispersion of mean excess returns"] == pytest.approx(0.52, abs=0.08)
    assert tables["mean beta on capital"] == pytest.approx(0.06, abs=0.03)


def test_their_formula_needs_a_filter(data, posted):
    """Their formula with all quotes: the risky portfolios are far too volatile."""
    all_quotes = pd.read_parquet(data("hkm_portfolios_all_quotes.parquet"))
    table = compare_with_posted(all_quotes, posted)
    assert table.loc["CDS_20", "volatility"] > 2 * table.loc["CDS_20", "volatility_posted"]


# ---- common sense ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def flagged(data):
    """Contract returns with their quintile and a mark for a default."""
    return pd.read_parquet(data("markit_cds_contract_returns.parquet"))


def test_nobody_loses_more_than_the_loss_given_default(flagged):
    """And no gain is above the most that is paid upfront, plus some premium."""
    defaults = flagged[flagged["default"]]
    alive = flagged.loc[~flagged["default"], ["monthly_return", "par_return"]]
    assert (alive.min() > -0.6).all()
    assert alive["monthly_return"].max() < 0.75
    assert alive["par_return"].max() > 4  # why the main file does not use this contract
    assert defaults["par_return"].between(-1, 0).all()
    # A safe name pays its coupon upfront as well (Lehman: a spread below 5%)
    assert defaults["monthly_return"].between(-1, 0.6).all()


def test_defaults_were_mostly_expected(flagged):
    """
    The month before a default, the spread was wide and the seller had received a lot. So
    most sellers lose far less than the loss given default, and some gain.
    """
    five = flagged[flagged["default"] & (flagged["tenor"] == "5Y")]
    assert -0.80 < five["par_return"].mean() < -0.60  # auctions: 71%
    assert -0.35 < five["monthly_return"].mean() < -0.15
    assert (five["monthly_return"] > 0).mean() < 0.2


@pytest.mark.parametrize(
    "ticker,month,loss",
    [("LEH", "2008-09", 0.91375), ("GM", "2009-06", 0.875), ("AMR", "2011-11", 0.765)],
)
def test_known_defaults_are_booked(flagged, ticker, month, loss):
    rows = flagged[(flagged["ticker"] == ticker) & flagged["default"]]
    assert len(rows) >= 3
    assert (rows["par_return"] + loss).abs().max() < 1e-9
    assert (pd.Timestamp(month) - rows["Month"]).dt.days.between(0, 31).all()


def test_defaults_come_in_bad_years(flagged):
    """More names default in 2009 than in any other year. Nearly all are in a portfolio."""
    five = flagged[flagged["default"] & (flagged["tenor"] == "5Y")]
    assert 50 < len(five) < 120
    assert five["Month"].dt.year.mode()[0] == 2009
    assert five["credit_quantile"].notna().mean() > 0.95
    assert (five["credit_quantile"] == 5).mean() > 0.9


def test_no_name_is_dropped_for_its_spread(flagged):
    """Every return of a 5Y contract is in a portfolio."""
    five = flagged[flagged["tenor"] == "5Y"]
    assert five["credit_quantile"].notna().all()


def test_traded_and_par_contracts_agree_below_distress(flagged):
    """In the riskiest quintile they do not: a few distressed names dominate there."""
    five = flagged[(flagged["tenor"] == "5Y") & ~flagged["default"]]
    for quintile, floor in [(1, 0.98), (2, 0.98), (3, 0.98), (4, 0.98)]:
        q = five[five["credit_quantile"] == quintile]
        assert q["monthly_return"].corr(q["par_return"]) > floor, quintile


def test_large_contract_returns_are_rare(contracts):
    """More than 50% in a month happens only to names that were close to default."""
    assert (contracts["y"].abs() > 0.5).mean() < 0.0001
    assert contracts["y"].abs().median() < 0.005


def test_the_crisis_months_are_the_worst(portfolios):
    five = portfolios.loc["2002":, [f"5Y_Q{q}" for q in range(1, 6)]]
    average = five.mean(axis=1)
    worst = set(average.nsmallest(5).index)
    assert pd.Timestamp("2008-10-01") in worst  # after Lehman
    assert pd.Timestamp("2020-03-01") in worst  # the pandemic
    # Everybody who sells protection loses in October 2008, the riskiest the most
    assert (five.loc["2008-10-01"] < 0).all()
    assert five.loc["2008-10-01"].is_monotonic_decreasing


def test_volatility_rises_with_credit_risk(portfolios):
    volatility = portfolios[[f"5Y_Q{q}" for q in range(1, 6)]].std()
    assert volatility.is_monotonic_increasing
    # A year of the safest names moves less than 2%, of the riskiest less than 20%
    assert volatility["5Y_Q1"] * np.sqrt(12) < 0.02
    assert volatility["5Y_Q5"] * np.sqrt(12) < 0.20


def test_portfolios_move_together(portfolios):
    """Credit has one large common factor."""
    correlation = portfolios.loc["2002":].corr().to_numpy()
    assert correlation[np.triu_indices(20, 1)].min() > 0.4


def test_tenors_of_a_quintile_are_scaled_alike(portfolios):
    for q in range(1, 6):
        volatility = portfolios[[f"{t}_Q{q}" for t in ("3Y", "5Y", "7Y", "10Y")]].std()
        assert volatility.max() / volatility.min() == pytest.approx(1, abs=1e-6)
