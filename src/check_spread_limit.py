"""
Would it matter if we left out names with a wide spread?

The main portfolios keep all names. Writes _output/spread_limits.csv: the distance to table 1
of Palhares (2014) for several limits on the spread at the sort, for the contract as traded
(`traded`, our main series) and the contract without an upfront payment (`par`, his
approximation). For all US names and for public companies only (a close name match in CRSP, as
Palhares uses CRSP and Compustat), and without a limit also without the losses at default.
Also the price of capital risk of He, Kelly, and Manela (2017) in these portfolios.
"""

import sys

sys.path.insert(0, "./src")

import pandas as pd
import polars as pl

import calc_cds_returns as calc
import chartbook
import pull_fed_yield_curve
import pull_fred
import pull_markit_cds
from compare_to_papers import hkm_tables, load_factors, load_posted, palhares_table1

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
OUTPUT_DIR = BASE_DIR / "_output"

LIMITS = [0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50, None]
CONTRACTS = {"traded": "monthly_return", "par": "par_return"}
CLOSE_NAME_MATCH = 90


def main():
    cds = pl.scan_parquet(DATA_DIR / "markit_cds.parquet")
    quotes = calc.drop_broken_curves(calc.select_quotes(cds))
    month_ends = calc.get_month_end_quotes(quotes)
    rates = (
        pull_fed_yield_curve.load_fed_yield_curve(data_dir=DATA_DIR),
        pull_fred.load_fred(data_dir=DATA_DIR),
    )
    openings = calc.calc_openings(month_ends, *rates)
    marked = calc.calc_monthly_contract_returns(month_ends, openings, *rates)
    defaults = calc.find_defaults(cds, pull_markit_cds.load_credit_events(DATA_DIR))
    booked = calc.book_defaults(marked, openings, defaults)

    link = pull_markit_cds.load_cds_crsp_link(DATA_DIR)
    codes = link.loc[link["nameRatio"] >= CLOSE_NAME_MATCH, "redcode"].dropna().unique()
    public = (
        cds.filter((pl.col("tenor") == "5Y") & pl.col("redcode").is_in(list(codes)))
        .select(pl.col("ticker").unique())
        .collect()["ticker"]
    )

    factors = load_factors()
    hkm_months = load_posted().index[1:]
    rows = []
    for names, sample in [
        ("all", month_ends),
        ("public", month_ends.filter(pl.col("ticker").is_in(public.to_list()))),
    ]:
        for limit in LIMITS:
            quintiles = calc.assign_credit_quintiles(sample, max_spread=limit)
            cases = {"yes": booked} if limit else {"yes": booked, "no": marked}
            for losses, returns in cases.items():
                members = returns.join(quintiles, on=["ticker", "Month"], how="left")
                for contract, value in CONTRACTS.items():
                    portfolios = (
                        calc.scale_to_5y_volatility(
                            calc.calculate_portfolio_returns(members, value)
                        )
                        .to_pandas()
                        .set_index("Month")
                    )
                    table = palhares_table1(portfolios)
                    hkm = hkm_tables(portfolios.loc[hkm_months], factors)
                    gap = (table["mean"] - table["mean_paper"]).abs()
                    rows.append(
                        {
                            "contract": contract,
                            "names": names,
                            "limit": "none" if limit is None else f"{limit:.0%}",
                            "defaults": losses,
                            "mean_gap": gap.mean(),
                            "largest_gap_in_se": (gap / table["se_paper"]).max(),
                            "mean_5Y_Q5": table.loc["5Y_Q5", "mean"],
                            "price_of_capital_risk": hkm["price of capital risk"],
                        }
                    )
    result = pd.DataFrame(rows).round(2).sort_values(["contract", "names"], kind="stable")
    result.to_csv(OUTPUT_DIR / "spread_limits.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
