"""
Create FTSFR standardized datasets for CDS returns.

Outputs:
- ftsfr_cds_portfolio_returns.parquet: 20 portfolios (4 tenors x 5 credit quintiles)
- ftsfr_cds_contract_returns.parquet: one series per contract (ticker_tenor)
- cds_portfolio_returns.parquet: both sorts into portfolios, with our method and with the
  one closest to the paper, side by side

`y` is the monthly excess return to selling protection. `ds` is the first day of the
month in which the return is earned.
"""

import sys
from pathlib import Path

sys.path.insert(0, "./src")

import pandas as pd

import chartbook
import calc_cds_returns

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"


def combine_portfolios(main, spread_sort, palhares, hkm):
    """One row per sort, portfolio and month; our return beside the one closest to the paper."""
    parts = []
    for sort, ours, paper in [("palhares", main, palhares), ("hkm", spread_sort, hkm)]:
        both = ours.rename(columns={"y": "excess_return"}).merge(
            paper.rename(columns={"y": "excess_return_paper_method"}),
            on=["unique_id", "ds"],
            how="outer",
            validate="one_to_one",
        )
        both.insert(0, "sort", sort)
        parts.append(both)
    df = pd.concat(parts, ignore_index=True).rename(
        columns={"ds": "date", "unique_id": "portfolio"}
    )
    quintiles = df["sort"] == "palhares"
    df["tenor"] = df["portfolio"].str.extract(r"^(\d+)Y_", expand=False).fillna("5").astype(int)
    df["credit_group"] = df["portfolio"].str.extract(r"(\d+)$", expand=False).astype(int)
    assert df.loc[quintiles, "credit_group"].between(1, 5).all()
    columns = ["date", "sort", "portfolio", "tenor", "credit_group"]
    columns += ["excess_return", "excess_return_paper_method"]
    return df[columns].sort_values(columns[1:3] + ["date"]).reset_index(drop=True)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Portfolio-level returns
    # =========================================================================
    print(">> Creating ftsfr_cds_portfolio_returns...")
    df_portfolios = calc_cds_returns.load_portfolio(data_dir=DATA_DIR)

    # Convert from wide to long format for ftsfr standard
    df_portfolio_long = df_portfolios.melt(
        id_vars=["Month"], var_name="unique_id", value_name="y"
    )

    # Rename columns to match ftsfr standard
    df_portfolio_long = df_portfolio_long.rename(columns={"Month": "ds"})

    # Sort by portfolio and date
    df_portfolio_long = df_portfolio_long.sort_values(
        by=["unique_id", "ds"]
    ).reset_index(drop=True)
    df_portfolio_long = df_portfolio_long[["unique_id", "ds", "y"]]

    # Check for duplicates
    duplicates = df_portfolio_long.duplicated(subset=["unique_id", "ds"])
    num_duplicates = duplicates.sum()
    if num_duplicates > 0:
        print(
            f"   Warning: Found {num_duplicates} duplicate (unique_id, ds) pairs in portfolio returns."
        )
        df_portfolio_long = df_portfolio_long.drop_duplicates(
            subset=["unique_id", "ds"]
        )
    else:
        print("   No duplicate (unique_id, ds) pairs found.")

    # Save as ftsfr dataset
    df_portfolio_long = df_portfolio_long.dropna()
    output_path = DATA_DIR / "ftsfr_cds_portfolio_returns.parquet"
    df_portfolio_long.to_parquet(output_path, index=False)
    print(f"   Saved: {output_path.name}")
    print(f"   Records: {len(df_portfolio_long):,}")
    print(f"   Portfolios: {df_portfolio_long['unique_id'].nunique()}")

    # =========================================================================
    # Contract-level returns
    # =========================================================================
    print("\n>> Creating ftsfr_cds_contract_returns...")
    df_contracts = calc_cds_returns.load_contract_returns(data_dir=DATA_DIR)

    # Create unique_id by combining ticker and tenor
    df_contracts["unique_id"] = df_contracts["ticker"] + "_" + df_contracts["tenor"]

    # Select and rename columns to match ftsfr standard
    df_contract_long = df_contracts[["unique_id", "Month", "monthly_return"]].rename(
        columns={"Month": "ds", "monthly_return": "y"}
    )

    # Sort by contract and date
    df_contract_long = df_contract_long.sort_values(
        by=["unique_id", "ds"]
    ).reset_index(drop=True)

    # Check for duplicates
    duplicates = df_contract_long.duplicated(subset=["unique_id", "ds"])
    num_duplicates = duplicates.sum()
    if num_duplicates > 0:
        print(
            f"   Warning: Found {num_duplicates} duplicate (unique_id, ds) pairs in contract returns."
        )
        df_contract_long = df_contract_long.drop_duplicates(subset=["unique_id", "ds"])
    else:
        print("   No duplicate (unique_id, ds) pairs found.")

    # Save as ftsfr dataset
    df_contract_long = df_contract_long.dropna()
    output_path = DATA_DIR / "ftsfr_cds_contract_returns.parquet"
    df_contract_long.to_parquet(output_path, index=False)
    print(f"   Saved: {output_path.name}")
    print(f"   Records: {len(df_contract_long):,}")
    print(f"   Unique contracts: {df_contract_long['unique_id'].nunique()}")

    # =========================================================================
    # Every version of the portfolios, in one table
    # =========================================================================
    print("\n>> Creating cds_portfolio_returns...")
    names = ["markit_cds_spread_portfolios", "replication_palhares", "replication_hkm"]
    df_versions = combine_portfolios(
        df_portfolio_long, *(pd.read_parquet(DATA_DIR / f"{name}.parquet") for name in names)
    )
    df_versions.to_parquet(DATA_DIR / "cds_portfolio_returns.parquet", index=False)
    print(f"   Records: {len(df_versions):,}")


if __name__ == "__main__":
    main()
