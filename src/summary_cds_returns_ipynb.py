# %%
"""
# CDS Returns Summary

This notebook summarizes the monthly excess returns to selling CDS protection.
"""

# %%
import sys
sys.path.insert(0, "./src")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import chartbook

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"

# %%
"""
## Data Overview

The portfolios are those of Palhares (2014), with the returns of the contract that is traded:

- **20 portfolios**: 4 tenors (3Y, 5Y, 7Y, 10Y) × 5 credit quintiles (Q1-Q5)
- **Tenor**: CDS contract maturity
- **Credit quintile**: Based on the last 5Y spread of the previous month (Q1=safest, Q5=riskiest)

### CDS Return Formula

$$
\\text{Return} = \\frac{C}{12} + U_0 \\left(1 + \\frac{r}{12}\\right) - U_1, \\qquad U = (S - C) \\times \\text{RD}
$$

Where:
- $C$ is the coupon of the contract, and $U$ the upfront payment to the seller, with interest at the bill rate $r$
- $S_0$ is the spread at the end of the month before, and $S_1$ the spread at the end of the month for the maturity that is left
- RD is the risky duration on the same date
- At a default the seller keeps $U_0$ and pays the loss given default

### Data Sources

- WRDS Markit CDS data (US names, USD contracts, XR restructuring clause)
- Federal Reserve zero-coupon yield curve (GSW model)
- FRED Treasury yields for short maturities
"""

# %%
"""
## Comparison with the Papers

Means and standard errors next to table 1 of Palhares (2014), in basis points a year. The columns
`_replication` use his formula and leave out names above a spread of 10%, which gets closer to his table:
"""

# %%
pd.read_csv(BASE_DIR / "_output" / "palhares_table1.csv", index_col=0).round(0)

# %%
"""
Our replication of the CDS portfolios of He, Kelly, and Manela (2017), next to the CDS column of
their tables 4 and 5, in percent a quarter:
"""

# %%
pd.read_csv(BASE_DIR / "_output" / "hkm_tables_4_and_5.csv", index_col=0).round(2)

# %%
"""
## Portfolio Returns
"""

# %%
df_portfolio = pd.read_parquet(DATA_DIR / "ftsfr_cds_portfolio_returns.parquet")
print(f"Shape: {df_portfolio.shape}")
print(f"Columns: {df_portfolio.columns.tolist()}")
print(f"\nDate range: {df_portfolio['ds'].min()} to {df_portfolio['ds'].max()}")
print(f"Number of portfolios: {df_portfolio['unique_id'].nunique()}")

# %%
# Show portfolio IDs
print("\nPortfolio IDs:")
for pid in sorted(df_portfolio['unique_id'].unique()):
    print(f"  {pid}")

# %%
"""
### Portfolio Return Statistics
"""

# %%
# Pivot to wide format for analysis
portfolio_wide = df_portfolio.pivot(index='ds', columns='unique_id', values='y')
portfolio_stats = portfolio_wide.describe().T
portfolio_stats['skewness'] = portfolio_wide.skew()
portfolio_stats['kurtosis'] = portfolio_wide.kurtosis()
print(portfolio_stats[['mean', 'std', 'min', 'max', 'skewness', 'kurtosis']].round(4).to_string())

# %%
"""
### Portfolio Return Time Series
"""

# %%
# Plot select portfolios
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Representative portfolios
portfolios = [
    ('5Y_Q1', '5Y CDS - Q1 (Safest)'),
    ('5Y_Q5', '5Y CDS - Q5 (Riskiest)'),
    ('3Y_Q3', '3Y CDS - Q3 (Middle)'),
    ('10Y_Q3', '10Y CDS - Q3 (Middle)')
]

for ax, (port_id, label) in zip(axes.flat, portfolios):
    if port_id in portfolio_wide.columns:
        ax.plot(portfolio_wide.index, portfolio_wide[port_id], alpha=0.7)
        ax.set_title(f'{label}')
        ax.set_ylabel('Monthly Excess Return')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(DATA_DIR.parent / "_output" / "cds_portfolio_returns.png", dpi=150, bbox_inches='tight')
plt.show()

# %%
"""
### Cumulative Returns by Credit Quintile (5Y Tenor)
"""

# %%
fig, ax = plt.subplots(figsize=(12, 6))

quintile_cols = [f'5Y_Q{i}' for i in range(1, 6)]
for col in quintile_cols:
    if col in portfolio_wide.columns:
        cumret = (1 + portfolio_wide[col]).cumprod() - 1
        ax.plot(portfolio_wide.index, cumret, label=col, alpha=0.8)

ax.set_title('Cumulative Excess Returns: 5Y CDS by Credit Quintile')
ax.set_ylabel('Cumulative Excess Return')
ax.legend()
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='r', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig(DATA_DIR.parent / "_output" / "cds_cumulative_returns.png", dpi=150, bbox_inches='tight')
plt.show()

# %%
"""
### Correlation Heatmap
"""

# %%
fig, ax = plt.subplots(figsize=(12, 10))
corr = portfolio_wide.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax,
            annot_kws={'size': 8})
ax.set_title('CDS Portfolio Correlations')
plt.tight_layout()
plt.savefig(DATA_DIR.parent / "_output" / "cds_correlation.png", dpi=150, bbox_inches='tight')
plt.show()

# %%
"""
## Contract-Level Returns
"""

# %%
df_contracts = pd.read_parquet(DATA_DIR / "ftsfr_cds_contract_returns.parquet")
print(f"Shape: {df_contracts.shape}")
print(f"Columns: {df_contracts.columns.tolist()}")
print(f"\nDate range: {df_contracts['ds'].min()} to {df_contracts['ds'].max()}")
print(f"Number of unique contracts: {df_contracts['unique_id'].nunique()}")

# %%
df_contracts.describe()

# %%
"""
## Data Definitions

### Portfolio Returns (ftsfr_cds_portfolio_returns)

| Variable | Description |
|----------|-------------|
| unique_id | Portfolio identifier (e.g., 5Y_Q1 = 5-year tenor, quintile 1) |
| ds | First day of the month in which the return is earned |
| y | Monthly excess return, scaled to the 5Y volatility of the quintile |

### Contract Returns (ftsfr_cds_contract_returns)

| Variable | Description |
|----------|-------------|
| unique_id | Contract identifier (ticker_tenor) |
| ds | First day of the month in which the return is earned |
| y | Monthly excess return, not scaled |

### Portfolio Naming Convention

- Format: `{tenor}_Q{quintile}`
- Tenor: 3Y, 5Y, 7Y, 10Y
- Quintile: 1 (safest) to 5 (riskiest)
"""
