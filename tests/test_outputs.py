"""
Do the finished datasets agree with the published numbers, and do they make sense?

"Published" is Palhares (2014), table 1, for the 20 recommended portfolios, and He, Kelly,
and Manela (2017, HKM), posted returns and tables 4 and 5, for the replication.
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
    return load_wide(data("ftsfr_cds_portfolio_returns.parquet"))


@pytest.fixture(scope="module")
def contracts(data):
    return pd.read_parquet(data("ftsfr_cds_contract_returns.parquet"))


@pytest.fixture(scope="module")
def replication(data):
    return load_wide(data("ftsfr_cds_hkm_portfolio_returns.parquet"))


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
        ("ftsfr_cds_hkm_portfolio_returns", 20),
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


def test_no_month_is_missing(portfolios):
    months = pd.date_range(portfolios.index[0], portfolios.index[-1], freq="MS")
    assert portfolios.index.equals(months)
    # In 2001 some portfolios have no member
    assert portfolios["2002":].notna().all(axis=None)


# ---- Palhares (2014), table 1 ------------------------------------------------------------


def test_replicates_the_means_of_palhares(portfolios):
    table = palhares_table1(portfolios)
    gap = table["mean"] - table["mean_paper"]
    # Each of the 20 means is within one of his standard errors
    assert (gap.abs() < table["se_paper"]).all(), table
    # 15 basis points a year on average, for means between -17 and 597
    assert gap.abs().mean() < 25
    assert np.corrcoef(table["mean"], table["mean_paper"])[0, 1] > 0.98


def test_replicates_the_standard_errors_of_palhares(portfolios):
    ratio = palhares_table1(portfolios).eval("se / se_paper")
    assert ratio.between(0.85, 1.45).all(), ratio


def test_long_minus_short_contracts(portfolios):
    """
    His main result. Ours is higher in every quintile, by up to 1.2 of his standard errors.
    """
    table = palhares_long_short(portfolios)
    assert (table["mean"] > 0).all()
    assert table["gap_in_se"].abs().max() < 1.5, table
    assert (table["mean_paper"].diff().dropna() > 0).all()  # the numbers of the paper
    # The column of the paper is the difference of two others
    assert np.allclose(table["mean_paper"], PALHARES_MEAN[:, 0] - PALHARES_MEAN[:, 3], atol=0.02)


def test_what_the_notes_say_about_the_spread_limit(data, portfolios):
    """
    For all names, 10% is the limit that fits best, and 8% to 15% are nearly as good. For
    public companies, each mean is within one standard error with any limit from 8% up.
    """
    path = data("spread_limits.csv", folder="_output")
    table = pd.read_csv(path, keep_default_na=False).query("defaults == 'yes'")
    assert len(table) == 20
    everyone = table[table["names"] == "all"].set_index("limit")
    assert everyone["mean_gap"].idxmin() == "10%"
    assert (everyone.loc[["8%", "12%", "15%"], "mean_gap"] < 25).all(), everyone
    public = table[(table["names"] == "public") & ~table["limit"].isin(["5%", "6%"])]
    assert (public["largest_gap_in_se"] < 1).all(), public
    # The file is not from an older version of the code
    gap = palhares_table1(portfolios).eval("mean - mean_paper").abs().mean()
    assert everyone.loc["10%", "mean_gap"] == pytest.approx(gap, abs=0.01)


def test_booking_defaults_brings_us_closer_without_a_limit(data):
    path = data("spread_limits.csv", folder="_output")
    table = pd.read_csv(path, keep_default_na=False).query("limit == 'none'")
    gap = table.pivot(index="names", columns="defaults", values="mean_gap")
    assert (gap["yes"] < 0.8 * gap["no"]).all(), table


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


def test_the_six_percent_rule_is_needed(data, posted):
    """Without it the risky portfolios are far more volatile than the posted ones."""
    all_quotes = pd.read_parquet(data("hkm_portfolios_all_quotes.parquet"))
    table = compare_with_posted(all_quotes, posted)
    assert table.loc["CDS_20", "volatility"] > 2 * table.loc["CDS_20", "volatility_posted"]


# ---- common sense ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def flagged(data):
    """Contract returns with their quintile and a mark for a default."""
    return pd.read_parquet(data("markit_cds_contract_returns.parquet"))


def test_nobody_loses_more_than_the_loss_given_default(flagged):
    defaults = flagged[flagged["default"]]
    assert flagged.loc[~flagged["default"], "monthly_return"].min() > -0.6
    assert defaults["monthly_return"].between(-1, 0).all()


@pytest.mark.parametrize(
    "ticker,month,loss",
    [("LEH", "2008-09", 0.91375), ("GM", "2009-06", 0.875), ("AMR", "2011-11", 0.765)],
)
def test_known_defaults_are_booked(flagged, ticker, month, loss):
    rows = flagged[(flagged["ticker"] == ticker) & flagged["default"]]
    assert len(rows) >= 3
    assert (rows["monthly_return"] + loss).abs().max() < 1e-9
    assert (pd.Timestamp(month) - rows["Month"]).dt.days.between(0, 31).all()


def test_defaults_come_in_bad_years(flagged):
    """More names default in 2009 than in any other year. Few are in a portfolio."""
    five = flagged[flagged["default"] & (flagged["tenor"] == "5Y")]
    assert 50 < len(five) < 120
    assert five["Month"].dt.year.mode()[0] == 2009
    assert five["credit_quantile"].notna().sum() < 10


@pytest.mark.parametrize("tenor,years", [("3Y", 3), ("5Y", 5), ("7Y", 7), ("10Y", 10)])
def test_members_of_a_portfolio_never_gain_too_much(flagged, tenor, years):
    """
    Members start with a 5Y spread of at most 10%. If a 10% spread goes away, the gain is
    at most 10% for each year. More means that a bad quote came through.
    """
    members = flagged[flagged["tenor"] == tenor].dropna(subset=["credit_quantile"])
    assert members["monthly_return"].max() < 0.10 * years


def test_large_contract_returns_are_rare(contracts):
    """More than 50% in a month happens only to names that were close to default."""
    assert (contracts["y"].abs() > 0.5).mean() < 0.001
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
