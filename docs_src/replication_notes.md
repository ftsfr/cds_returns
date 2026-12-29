# Replication notes: CDS returns

The method in detail, comparisons with the papers, and limits of the data. For how to get the data, see the [README](../README.md).

There are two sets of portfolios. Both use the same returns, those of the contracts that are traded, and both keep all names and all losses:

- **`palhares`** is the sort of Palhares (2014): 4 tenors by 5 credit quintiles.
- **`hkm`** is the sort of He, Kelly, and Manela (2017, HKM): 5-year contracts in 20 portfolios by spread.

Both are in `cds_portfolio_returns`, and the first one also in `ftsfr_cds_portfolio_returns`. The column `excess_return_paper_method` shows how close we can get to the papers. **It is for comparisons only,** because it needs choices that we think are wrong:

- **`palhares`** treats contracts as if nothing was paid upfront, and leaves out names above a spread of 10%.
- **`hkm`** uses the formula of HKM, and leaves out quotes above 6%, with their losses.

## Method

**1. Quotes.** US names, USD contracts on senior unsecured debt (`SNRFOR`), no-restructuring clause (XR14 where it exists, otherwise XR), at least 3 contributors to the 5Y composite. One par spread per ticker, date and tenor. The last quote of each month is used.

**2. The contract.** It pays a coupon $C$, and the difference to the spread is paid upfront:

$$
U = (S - C) \times RD
$$

A name with a spread above 3% has a coupon of 5%. The others have 1% since April 8, 2009, when the market moved to standard coupons. Before that their coupon was the spread itself, so nothing was paid upfront (Palhares, section 2.3).

**3. Monthly excess return to the protection seller**

$$
r = \frac{C}{12} + U_0 \left(1 + \frac{r^f}{12}\right) - U_1
$$

The seller gets the coupon and the upfront payment $U_0$, with interest at the 3-month bill rate, and pays $U_1$ to leave the contract. $U_1$ uses the spread at the end of the month for the maturity that is left, one month less, interpolated between two tenors. The risky duration for a maturity of M years is

$$
RD = \frac{1}{4}\sum_{j=1}^{4M} e^{-j\lambda/4}\, e^{-j r^{j/4}/4}, \qquad \lambda = 4\log\left(1+\frac{S}{4L}\right), \quad L = 0.6
$$

and for $U_1$ less the last month of premiums. The rates are constant-maturity Treasury yields for 3 and 6 months and the zero-coupon yields of Gurkaynak, Sack, and Wright for 1 to 10 years, joined with a cubic spline.

**4. Defaults.** When a company defaults, the return is $U_0$ with interest, minus the loss given default: 1 less the price of its senior bonds in the auction that settled the contracts. The prices are those of the Creditex auctions, through Markit. The loss is booked on the last position that the quotes opened before the default. If the quotes stop in the middle of a month, that position has no month-end price at which one could leave it, and the loss is booked in that month, one to three months before the default (14 of 73 companies). A price above par counts as no loss. A restructuring does not trigger these contracts.

**5. Sorts.** Names are sorted each month on their last 5Y spread of the previous month. No name is left out for its spread.

**6. Portfolio return.** The equal-weight mean of the monthly returns of the members.

**7. Scaling.** In the file with the sort of Palhares, each portfolio is scaled to the volatility of the 5Y portfolio of its quintile, as in his paper. The scale is one number per portfolio, computed from the full sample, so it is not known in real time. It does not change Sharpe ratios.

## Where we deviate, and why

We take the most correct method that we can, and not the one that is closest to a paper.

| Subject | Papers | Here | Why ours is more correct |
|---|---|---|---|
| Contract | Palhares: nothing is paid upfront. He calls it an approximation, and reports that upfront contracts give "the same" results | The contract that was traded at the time | For spreads to 10% it hardly matters. For distressed names nobody trades his contract, and its returns are impossible: a seller who can lose at most 60% "gains" up to 437% in a month |
| Duration in the return | HKM: of the day before | At the new spread, as in Palhares | With the old duration a seller can "lose" 606% in a month |
| Distressed names | Neither paper mentions a limit. Table 1 of Palhares fits best if we leave out names above 10%, and HKM's posted returns fit better if we lose some losses | All names are kept | With the traded contract nothing has to be left out. A rule that drops a quote on the day it gets bad also drops the loss |
| Defaults | Palhares: loss given default from Moody's, CRSP, Compustat and Creditex | The same, with Creditex auctions only | We do not have the others. See "Limits" |
| Sign | HKM print a plus sign before the change in the spread (p. 10) | Minus | Their text describes a seller, who loses when the spread rises, and their posted returns agree with the minus sign |
| Holding period | HKM: daily returns, compounded | One contract for the month | Daily returns assume a new contract each day at no cost |
| Names | Palhares: CRSP and Compustat firms | All US names | The link to CRSP is a match on names, which is not reliable |
| Loss given default for the duration | Palhares: 40% in the text. HKM: 60% | 60% | The market convention for senior debt |

Two more choices of ours concern bad data:

- **Quotes that do not fit their curve are dropped.** A 3Y, 7Y or 10Y spread must be within a factor of 3 of the 5Y spread of the same day. This removes 7,668 of 16.6 million quotes. Example: Delta Air Lines on April 30, 2007 has 1% at 5 years and 51% at 10 years. A few steep but genuine curves of very safe names go with them. Without the rule, no average in the table below moves by more than 2 basis points a year.
- **At least 3 contributors to a quote.**

**What the choice of the contract does,** by the spread at the start of the month (5Y, 2001 to 2023, without defaults):

| Spread | Contracts | Mean return, traded | Mean return, nothing upfront | Largest gain, traded | Largest gain, nothing upfront |
|---|---|---|---|---|---|
| to 3% | 133,322 | 0.1% | 0.1% | 10% | 11% |
| 3% to 10% | 21,104 | 0.6% | 0.6% | 24% | 27% |
| 10% to 20% | 2,786 | 0.7% | 1.2% | 23% | 35% |
| 20% to 30% | 775 | 1.3% | 2.8% | 56% | 98% |
| 30% to 50% | 457 | 1.9% | 5.9% | 67% | 210% |
| 50% to 100% | 228 | 1.6% | 11.5% | 37% | 258% |
| above 100% | 70 | 1.3% | 20.0% | 38% | 304% |

**A limit on the spread is not needed any more.** This is how the results move if names above a limit are left out (`_output/spread_limits.csv`). The gap is the average distance to Table 1 of Palhares, in basis points a year:

| Limit | 8% | 10% | 12% | 15% | 20% | 30% | 50% | None |
|---|---|---|---|---|---|---|---|---|
| Traded: average gap | 18 | 17 | 19 | 20 | 20 | 24 | 29 | **27** |
| Traded: return of 5Y_Q5 | 514 | 515 | 517 | 522 | 545 | 590 | 618 | **591** |
| Nothing upfront: average gap | 16 | **15** | 17 | 20 | 31 | 53 | 77 | 94 |
| Nothing upfront: return of 5Y_Q5 | 517 | 533 | 551 | 572 | 629 | 730 | 846 | 935 |

**How sure are we of the traded returns?**

- A seller who holds a fair contract earns nothing on average, if defaults come as often as the spread says. Our formula gives this for spreads from 0.5% to 200% (`test_a_fair_contract_earns_nothing_on_average`).
- Markit publishes its own durations from 2008. For spreads between 3% and 30%, returns computed with them have a correlation above 0.95 with ours. Above 30% it is 0.7 or less, probably because Markit also lowers the recovery of such names. These are 0.5% of the contract-months.
- With a loss given default of 40% or 80% in the durations, the 5Y return of the riskiest quintile is 558 or 613 basis points a year, and not 591.
- The choice of the coupon matters a little: an upfront payment is a loan, and its value moves with interest rates. A coupon of 5% for all names would add 34 to 56 basis points a year to the safest quintile. Nobody traded that contract for safe names.

## Comparison with Palhares (2014)

Table 1, average returns in basis points a year, April 2002 to February 2013. Volatility is scaled within this sample.

| | 3Y | 5Y | 7Y | 10Y | 3Y, paper | 5Y | 7Y | 10Y | 3Y, replication | 5Y | 7Y | 10Y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 29 | 10 | -1 | -9 | 20 | -1 | -10 | -17 | 24 | 4 | -6 | -14 |
| Q2 | 83 | 51 | 22 | 10 | 76 | 55 | 31 | 24 | 85 | 50 | 23 | 11 |
| Q3 | 147 | 99 | 48 | 32 | 113 | 74 | 37 | 25 | 133 | 87 | 39 | 27 |
| Q4 | 303 | 247 | 181 | 171 | 214 | 194 | 138 | 125 | 273 | 213 | 149 | 135 |
| Q5 | 659 | 591 | 478 | 439 | 597 | 546 | 459 | 467 | 633 | 533 | 435 | 430 |

- **Ours:** each of the 20 averages is within 0.7 of his standard errors. The average gap is 27 basis points a year. His standard errors are large (214 to 263 for Q5), so this alone is not a strict test.
- **The replication** is closer, with an average gap of 15. Part of that is a fitted number: 10% is the limit that fits this table best.
- As in the paper, average returns fall with the tenor and rise with credit risk. Both hold in the full sample to 2023.
- Our standard errors (Newey-West, 12 lags) are 1.02 to 1.53 times his. The replication has 1.01 to 1.35.

**His main result is the spread between short and long contracts,** 3Y minus 10Y. Ours is higher in every quintile, and in Q2 to Q5 by one standard error or a little more:

| 3Y minus 10Y | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| Ours | 38 | 73 | 114 | 132 | 220 |
| Replication | 38 | 73 | 106 | 138 | 203 |
| Paper | 36 | 52 | 88 | 89 | 130 |
| Ours less paper, in his standard errors | 0.2 | 1.2 | 1.0 | 1.0 | 1.2 |

`_output/palhares_table1.csv` and `_output/palhares_long_short.csv` have all the numbers.

## Comparison with He, Kelly, and Manela (2017)

**The posted returns,** month by month from 2002, less the riskless rate that they include:

| | Ours | Replication | Their formula, all quotes |
|---|---|---|---|
| Mean correlation of the 20 portfolios | 0.89 | 0.89 | 0.88 |
| Lowest correlation | 0.73 | 0.80 | 0.69 |
| Volatility of portfolio 20, ours / posted | 1.7 | 0.8 | 2.8 |

With all names, all losses and no rule taken from their data, our returns are as close to theirs in correlation as the replication. **But theirs are calmer from portfolio 7 on.** Portfolio 18 loses 10.4% here in October 2008, and 6.1% in their data.

**Something like a filter is in their returns, and we do not know what.** The paper does not mention one. With their formula and all quotes, portfolio 20 has almost three times the posted volatility. We compared rules that could explain it, 2002 to 2012, all with their formula:

| Rule | Mean correlation | Lowest | Average error, bp a month | Volatility of portfolio 20, ours / posted | Price of capital risk |
|---|---|---|---|---|---|
| Drop quotes above 6% on the day they appear (**the replication file**) | 0.89 | 0.80 | 34 | 0.81 | 7.8 |
| The same with 8% | 0.89 | 0.80 | 37 | 1.01 | -1.0 |
| Drop a name if it is above 10% on any day of the sample | 0.93 | 0.91 | 27 | 0.74 | 1.4 |
| The same with 15% | 0.91 | 0.85 | 30 | 0.97 | 7.2 |
| A name leaves for good after its first day above 10%, and its loss counts | 0.90 | 0.81 | 35 | 1.10 | 0.8 |
| Keep all quotes | 0.88 | 0.69 | 62 | 2.76 | 2.6 |

The first four use hindsight, so they make the riskiest portfolios look too good. Our main file uses none of them.

**The CDS column of Tables 4 and 5,** in percent a quarter, 2001Q2 to 2012Q4:

| | Paper | Their posted data | Replication | Ours | Ours, sort of Palhares |
|---|---|---|---|---|---|
| Mean excess return | 0.28 | 0.28 | 0.29 | 0.42 | 0.39 |
| Dispersion of mean excess returns | 0.52 | 0.52 | 0.54 | 0.52 | 0.46 |
| Mean beta on capital | 0.06 | 0.06 | 0.04 | 0.06 | 0.06 |
| Mean beta on the market | 0.04 | 0.04 | 0.05 | 0.10 | 0.10 |
| Price of capital risk | 11.08 | 11.09 | 7.75 | 1.39 | 3.34 |
| Price of market risk | 1.11 | 1.10 | 4.14 | 3.96 | 3.16 |
| Cross-sectional R² | 0.67 | 0.67 | 0.40 | 0.87 | 0.94 |

**The price of capital risk in CDS is not pinned down by these data.** The paper has 11.08, with a t-statistic of 3.44. Ours is positive and much smaller. The rules above give -1 to 8, and limits on the spread in the portfolios of Palhares -5 to 9. Most of the risk of these portfolios moves with the market, so the regression can hardly tell the two factors apart. These are point estimates; we have not computed their standard errors. We would not read them as evidence for or against the paper.

## Why our numbers cannot equal theirs

- **The data have changed since.** 99% of the US quotes from before September 2014 have the contract clause XR14 in the file on WRDS. That clause belongs to the 2014 definitions of ISDA and did not exist when Palhares pulled his data: the first version of his paper is of April 2013, and his sample ends in February 2013. HKM's sample ends in 2012. So Markit has processed the whole history again. We cannot see what else changed: names may have been added, and quotes revised.
- **We cannot check the number of names.** Neither paper reports it. We have about 300 a month in 2002, 700 to 770 from 2005 to 2008, and 500 in 2023. The [CDS-bond basis](https://github.com/ftsfr/cds_bond_basis/blob/main/docs_src/replication_notes.md) gives a hint for a related source: there the authors' file shows its number of bonds, which is well below ours before 2014.
- **Palhares has other inputs:** the riskless curve of OptionMetrics, and more sources of defaults.
- **It is not our choice of the contract clause.** In December 2026 we repeated the replication of HKM with quotes for three restructuring clauses (XR, MR, CR), with and without the minimum of 3 contributors, and with all US names or only those in CRSP. In each of the 12 versions, portfolio 20 has 2.8 to 5.2 times the posted volatility if all quotes are kept.

## Limits

- **Defaults without an auction.** They are missing. Auctions start in 2005, so defaults from 2001 to 2004 are not booked, nor are names whose quotes stop more than 90 days before the default. This makes the riskiest portfolios look too good in those years. Booking the defaults that have an auction lowers the average return of 5Y_Q5 by 60 basis points a year in the sample of Palhares.
- **Spreads above 30%.** The upfront payment depends on the recovery that one assumes, and we take 40% for all names.
- **Early sample.** In 2001 about half of the quotes repeat the day before, and there are few names. A portfolio can have only one member.
- **Coverage.** In 2002 to 2009, no-restructuring quotes with 3 contributors exist on about two thirds of the days that have modified-restructuring quotes, then the standard clause in the US.

## Tests

`uv run pytest` checks three things. Tests that need the licensed data are skipped if the files in `_data/` are missing.

- **The code** (`test_returns_logic.py`, `test_hkm_logic.py`): made-up quotes with known answers.
- **The input** (`test_inputs.py`): units, coverage and stale quotes, the credit cycle, the shape of the credit curve, the last quotes of ten companies that went bankrupt, and known auction prices.
- **The output** (`test_outputs.py`): Table 1 of Palhares, the posted returns and Tables 4 and 5 of HKM, for the main files and for the replications, and limits that any CDS return must respect.
