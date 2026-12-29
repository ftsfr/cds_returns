Monthly excess returns to selling protection with single-name credit default swaps (CDS) on US companies, 2001 to 2023, in two sets of 20 portfolios. One is sorted as in Palhares (2014), the other as in He, Kelly, and Manela (2017), "HKM" below. Each has our method next to the one that comes closest to the paper. We compute the returns from Markit spreads in WRDS.

## Columns

One row is one portfolio of one sort in one month.

| Column | Description |
|---|---|
| `date` | **First** day of the month in which the return is earned |
| `sort` | `palhares`: four maturities by five groups of credit risk. `hkm`: 5-year contracts in 20 groups of credit risk |
| `portfolio` | `3Y_Q1` to `10Y_Q5`, or `CDS_01` to `CDS_20` |
| `tenor` | Maturity in years: 3, 5, 7 or 10 |
| `credit_group` | 1 is the safest. The riskiest is 5 for `palhares` and 20 for `hkm` |
| `excess_return` | Return with our method, as a decimal |
| `excess_return_paper_method` | Return with the method closest to the paper, as a decimal |

## Before you use it

- **Use `excess_return`.** The other column is for comparisons with the papers. It needs choices that we think are wrong.
- **Returns are already in excess of the riskless rate.** Do not subtract it again.
- **The `palhares` portfolios are scaled** to the volatility of the 5-year portfolio of their group, computed from the full sample. The `hkm` portfolios are not scaled.
- **A few returns are missing** in the first months of 2001.

## How it is built

**Our method.** Protection is sold at the end of a month and bought back at the end of the next. The contract pays a fixed coupon $C$, and the difference to the market spread $S$ is paid upfront. With $r^f$ the bill rate and $RD$ the risky duration:

$$
r = \frac{C}{12} + U_0 \left( 1 + \frac{r^f}{12} \right) - U_1, \qquad U = (S - C) \times RD
$$

All names and all losses at default are kept. Names are sorted on their 5-year spread at the end of the month before, and a portfolio is the equal-weighted mean. The documentation of `ftsfr_cds_contract_returns` has the details. For `palhares`, the result is `ftsfr_cds_portfolio_returns`.

**Closest to Palhares.** Nothing is paid upfront, and we leave out names with a spread above 10%. With $S_0$ the spread at the start of the month and $S_1$ at the end:

$$
r = \frac{S_0}{12} - (S_1 - S_0) \times RD_1
$$

For distressed names this formula gives gains that are not possible.

**Closest to HKM.** These are names with a link to CRSP, sorted on their first spread of the month. The returns of each day $d$ are compounded over the month:

$$
r_d = \frac{S_{d-1}}{250} - (S_d - S_{d-1}) \times RD_{d-1}
$$

Quotes above 6% are left out on the day they appear, and the loss of that day with them. The riskiest portfolios then look too good. HKM do not mention such a rule. We infer it from the returns that they post.

## How close it is to the papers

- **Palhares, Table 1.** The average gap is 27 basis points a year with our method, and 15 with the one closest to the paper.
- **HKM, posted returns.** The mean correlation is 0.89 with both methods.

The [replication notes](../replication_notes.md) have the comparisons and the reasons for our choices.

## References

- He, Z., B. Kelly, and A. Manela (2017). "Intermediary Asset Pricing: New Evidence from Many Asset Classes." *Journal of Financial Economics* 126(1), 1-35.
- Palhares, D. (2014). "Cash-Flow Maturity and Risk Premia in CDS Markets." Working paper.
