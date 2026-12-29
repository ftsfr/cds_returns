Monthly excess returns to selling protection with single-name credit default swaps (CDS) on US companies, by contract, February 2001 to December 2023. There are 3, 5, 7 and 10-year contracts on 1,635 names. We compute the returns from Markit spreads in WRDS.

## Columns

One row is one contract in one month.

| Column | Description |
|---|---|
| `unique_id` | Contract, as `{ticker}_{tenor}`. `IBM_5Y` is five-year protection on IBM |
| `ds` | **First** day of the month in which the return is earned |
| `y` | Excess return to the seller of protection, as a decimal, per dollar of protection sold |

## Before you use it

- **Returns are already in excess of the riskless rate.** A CDS needs no funding, so do not subtract the rate again.
- **Losses at default are included from 2005,** when the auctions that settle CDS begin. Earlier defaults are missing.
- **Above a spread of 30% the returns depend on the assumed recovery** of 40%.

## How it is built

**Data.** Markit par spreads on senior unsecured debt, in US dollars, without the restructuring clause. We leave out days with fewer than 3 contributors to the 5-year quote of a name, and spreads that differ from the 5-year spread of the same day by more than a factor of 3. Treasury yields discount the payments.

**The contract.** It pays a fixed coupon $C$, and the difference to the market spread $S$ is paid upfront. The seller receives

$$
U = (S - C) \times RD
$$

The coupon is 5% for spreads above 3%. For the others it is 1% since April 2009. Before that it is the spread itself, so nothing is paid upfront.

**Risky duration.** $RD$ is the value of a premium of 1 a year, paid quarterly until the contract ends or the company defaults. With $B_j$ the discount factor and $M$ the maturity in years:

$$
RD = \frac{1}{4} \sum_{j=1}^{4M} \left( 1 + \frac{S}{4 \times 0.6} \right)^{-j} B_j
$$

The first factor in the sum is the probability that the company survives quarter $j$, for a loss given default of 60%.

**Return.** Protection is sold at the last quote of a month, for $U_0$, and bought back at the last quote of the next month, for $U_1$. With $r^f$ the three-month bill rate:

$$
y = \frac{C}{12} + U_0 \left( 1 + \frac{r^f}{12} \right) - U_1
$$

$U_1$ uses the new spread for the maturity that is left, one month less.

**Default.** The seller keeps the upfront payment and pays the loss, which is 1 minus the auction price of the bonds:

$$
y = U_0 \left( 1 + \frac{r^f}{12} \right) - \text{loss}
$$

There are 73 defaults. If quotes stop for another reason, the return ends at the last quote.

## How close it is to the paper

Palhares (2014) uses the same design, without the upfront payment. The two agree closely for spreads to 10%. The [replication notes](../replication_notes.md) have the comparison and the reasons for our choice.

## Reference

Palhares, D. (2014). "Cash-Flow Maturity and Risk Premia in CDS Markets." Working paper.
