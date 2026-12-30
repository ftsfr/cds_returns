# CDS Returns

Monthly excess returns to selling protection on US companies with single-name credit default swaps (CDS), from 2001 to 2023.

**Replication.** The portfolios follow Palhares (2014), Table 1: each of the 20 average returns is within one of his standard errors. `cds_portfolio_returns` also has the 20 portfolios of He, Kelly, and Manela (2017), Table 4, with a mean correlation of 0.89 with the returns that they post. Where our method differs from the papers, the [replication notes](docs_src/replication_notes.md#where-we-deviate-and-why) say why.

## What you get

| File in `_data/` | Content |
|---|---|
| `ftsfr_cds_portfolio_returns.parquet` | 20 portfolios: 3, 5, 7 and 10 years by credit quintile, Q1 (safest) to Q5 (riskiest) |
| `ftsfr_cds_contract_returns.parquet` | One series per contract (`ticker_tenor`) |
| `cds_portfolio_returns.parquet` | These portfolios and the 20 by spread of He, Kelly, and Manela, each with our method and with the one closest to the paper |

Columns of the `ftsfr_` files: `unique_id`, `ds` (first day of the month) and `y` (return, as a decimal).

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a WRDS account with Markit CDS. Keep your WRDS password in `~/.pgpass`.

```bash
uv tool install chartbook-cli  # once, for every project
git clone https://github.com/ftsfr/cds_returns.git
cd cds_returns
cp .env.example .env
```

Set `WRDS_USERNAME` in `.env`, then pull the data and build everything:

```bash
uv run doit
```

The files are written to `_data/`, and a site with charts and documentation to `docs/index.html`.

### Check that your data match ours

To match the data used on the current version of the FTSFR website, run:

```bash
uv run chartbook lock --check
```

It compares your files with the hashes in `chartbook.lock`. They match if every line has a ✓: `exact match`, or
`rows match through <date>` if your pull has newer rows. A ✗ names the dates that differ, for example because the source
has revised its data.

## Before you use the data

- **Returns are already in excess of the riskless rate.** A CDS needs no funding, so do not subtract the rate again.
- **`ds` is the first day of the month in which the return is earned.**
- **Losses at default are included from 2005,** when the auctions that settle these contracts begin.
- **The return is that of the contract that is traded,** with a fixed coupon and an upfront payment. It is close to the usual formula for spreads to 10%, and very different for distressed names.
- **No name is left out for its spread.** Expect large moves in the riskiest portfolios.
- **The portfolios by tenor are scaled to equal volatility within a quintile** with a number from the full sample, which is not known in real time.
- **In 2001 there are few names,** and a portfolio can have only one member.

## Method

1. Take the par spreads of US names on senior unsecured debt with at least 3 contributors.
2. Compute the seller's return over the month: the coupon, plus the upfront payment received at the start, less the one paid to leave the contract. If the company defaults, the seller keeps the upfront payment and pays the loss given default.
3. Sort names each month on their 5-year spread at the end of the month before, and average the returns of each group.

The sort is that of Palhares (2014). The [replication notes](docs_src/replication_notes.md#where-we-deviate-and-why) list where we deviate, and why.

## Data sources

- **WRDS Markit CDS:** par spreads, and the auction prices of defaulted bonds
- **Federal Reserve and FRED:** Treasury yields, for discounting

## References

- He, Z., B. Kelly, and A. Manela (2017). "Intermediary Asset Pricing: New Evidence from Many Asset Classes." *Journal of Financial Economics* 126(1), 1-35.
- Palhares, D. (2014). "Cash-Flow Maturity and Risk Premia in CDS Markets." Working paper.

## More

- [Documentation of each file](docs_src/dataframes/): what it holds and how it is computed
- [Replication notes](docs_src/replication_notes.md): the method in detail, comparisons with the papers, and limits of the data
- [Changelog](CHANGELOG.md): changes to the data
