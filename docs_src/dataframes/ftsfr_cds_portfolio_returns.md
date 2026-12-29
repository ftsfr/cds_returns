Monthly excess returns to selling protection with single-name credit default swaps (CDS) on US companies, in 20 portfolios, February 2001 to December 2023: four maturities by five groups of credit risk. The sort is that of Palhares (2014). We compute the returns from Markit spreads in WRDS.

## Columns

One row is one portfolio in one month.

| Column | Description |
|---|---|
| `unique_id` | Portfolio, as `{tenor}_{quintile}`. `5Y_Q1` holds five-year contracts on the safest names, `5Y_Q5` on the riskiest |
| `ds` | **First** day of the month in which the return is earned |
| `y` | Excess return to the seller of protection, as a decimal, scaled as described below |

## Before you use it

- **Returns are already in excess of the riskless rate.** A CDS needs no funding, so do not subtract the rate again.
- **The scale uses the full sample,** so it is not known in real time. It does not change Sharpe ratios.
- **Losses at default are included from 2005,** when the auctions that settle CDS begin. Earlier defaults are missing.
- **In 2001 there are few names,** and a portfolio can have only one member.

## How it is built

**Contracts.** The returns are those of `ftsfr_cds_contract_returns`. Protection is sold at the end of a month and bought back at the end of the next. The contract pays a fixed coupon $C$, and the difference to the market spread $S$ is paid upfront:

$$
r = \frac{C}{12} + U_0 \left( 1 + \frac{r^f}{12} \right) - U_1, \qquad U = (S - C) \times RD
$$

$U_0$ is received at the start and $U_1$ is paid at the end. $r^f$ is the bill rate and $RD$ the risky duration, the value of a premium of 1 a year until the contract ends or the company defaults. If it defaults, the seller keeps $U_0$ and pays the loss.

**Sort.** Names go into five groups of equal number by their 5-year spread at the end of the month before. The group is known before the return starts. No name is left out for a high spread.

**Average and scale.** A portfolio is the equal-weighted mean of its $N$ contracts. It is then scaled to the volatility of the 5-year portfolio in the same quintile $q$, so that the four maturities can be compared:

$$
y_{\tau,q} = \frac{\sigma_{5,q}}{\sigma_{\tau,q}} \times \frac{1}{N} \sum_{i=1}^{N} r_i
$$

$\sigma_{\tau,q}$ is the full-sample standard deviation of the mean for maturity $\tau$. The 5-year portfolios are not changed by this.

## How close it is to the paper

In Table 1 of Palhares, April 2002 to February 2013, each of our 20 averages is within one of his standard errors. The average gap is 27 basis points a year. The [replication notes](../replication_notes.md) have the comparison and say where we deviate, and why.

## Reference

Palhares, D. (2014). "Cash-Flow Maturity and Risk Premia in CDS Markets." Working paper.
