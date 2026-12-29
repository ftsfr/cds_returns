# Replication notes: CDS returns

The method in detail, comparisons with the papers, and limits of the data. For how to get the data, see the [README](../README.md).

There are two sets of portfolios:

- **`ftsfr_cds_portfolio_returns`** follows Palhares (2014): 4 tenors by 5 credit quintiles. This is the version to use.
- **`ftsfr_cds_hkm_portfolio_returns`** replicates the 20 portfolios of He, Kelly, and Manela (2017, HKM): 5-year contracts only, sorted on the spread. It is for comparisons with that paper only.

HKM write that their "definition of CDS returns follows Palhares (2013)" (section 3.1.2), but the portfolios and the return formula differ. Compare each file with its own paper.

## Method

**1. Quotes.** US names, USD contracts on senior unsecured debt (`SNRFOR`), no-restructuring clause (XR14 where it exists, otherwise XR), at least 3 contributors to the 5Y composite. One par spread per ticker, date and tenor. The last quote of each month is used.

**2. Monthly return to the protection seller** (Palhares, equations 1 and 2)

$$
r = \frac{S_0}{12} - (S_1 - S_0) \times RD_1
$$

$S_0$ is the spread at the end of the month before. $S_1$ is the spread at the end of the month for the maturity that is left, one month less, interpolated between two tenors. The seller earns the premium, gains when the contract moves down an upward-sloping curve, and loses when the spread rises. The risky duration at the end of the month, for a maturity of M years, is

$$
RD = \frac{1}{4}\sum_{j=1}^{4M} e^{-j\lambda/4}\, e^{-j r^{j/4}/4}, \qquad \lambda = 4\log\left(1+\frac{S_1}{4L}\right), \quad L = 0.6
$$

less the last month of premiums. The rates are constant-maturity Treasury yields for 3 and 6 months and the zero-coupon yields of Gurkaynak, Sack, and Wright for 1 to 10 years, joined with a cubic spline.

**3. Defaults.** When a company defaults, the return is minus the loss given default: 1 less the price of its senior bonds in the auction that settled the contracts. The prices are those of the Creditex auctions, through Markit. The loss is booked on the last position that the quotes opened before the default. If the quotes stop in the middle of a month, that position has no month-end price at which one could leave it, and the loss is booked in that month, one to three months before the default (14 of 73 companies). A price above par counts as no loss. A restructuring does not trigger these contracts.

**4. Credit quintiles.** Names are sorted each month on their last 5Y spread of the previous month.

**5. Portfolio return.** The equal-weight mean of the monthly returns of the members.

**6. Scaling.** Each portfolio is scaled to the volatility of the 5Y portfolio of its quintile, as in Palhares. The scale is one number per portfolio, computed from the full sample, so it is not known in real time. It does not change Sharpe ratios.

## Comparison with Palhares (2014)

Table 1, average returns in basis points a year, April 2002 to February 2013. Volatility is scaled within this sample.

| | 3Y | 5Y | 7Y | 10Y | 3Y, paper | 5Y | 7Y | 10Y |
|---|---|---|---|---|---|---|---|---|
| Q1 | 24 | 4 | -6 | -14 | 20 | -1 | -10 | -17 |
| Q2 | 85 | 50 | 23 | 11 | 76 | 55 | 31 | 24 |
| Q3 | 133 | 87 | 39 | 27 | 113 | 74 | 37 | 25 |
| Q4 | 273 | 213 | 149 | 135 | 214 | 194 | 138 | 125 |
| Q5 | 633 | 533 | 435 | 430 | 597 | 546 | 459 | 467 |

- Each of the 20 averages is within one of his standard errors. The average gap is 15 basis points a year. His standard errors are large (214 to 263 for Q5), so this alone is not a strict test.
- As in the paper, average returns fall with the tenor and rise with credit risk. Both hold in the full sample to 2023.
- Our standard errors (Newey-West, 12 lags) are 1.01 to 1.35 times his.
- We leave out names with a spread above 10%, which is our choice, and it is also the limit that fits this table best (see below). So part of the match is a fitted number.

**His main result is the spread between short and long contracts,** 3Y minus 10Y. Ours is higher in every quintile, and in Q2 and Q4 by more than one standard error:

| 3Y minus 10Y | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| Ours | 38 | 73 | 106 | 138 | 203 |
| Paper | 36 | 52 | 88 | 89 | 130 |
| Gap, in his standard errors | 0.2 | 1.2 | 0.7 | 1.1 | 0.9 |

`_output/palhares_table1.csv` has all the numbers.

## Comparison with He, Kelly, and Manela (2017)

**The CDS column of Tables 4 and 5,** in percent a quarter, 2001Q2 to 2012Q4.

| | Paper | Their posted data | Our replication | Our replication, all quotes | Palhares portfolios |
|---|---|---|---|---|---|
| Mean excess return | 0.28 | 0.28 | 0.29 | 0.22 | 0.36 |
| Dispersion of mean excess returns | 0.52 | 0.52 | 0.54 | 0.30 | 0.43 |
| Mean beta on capital | 0.06 | 0.06 | 0.04 | 0.07 | 0.05 |
| Mean beta on the market | 0.04 | 0.04 | 0.05 | 0.10 | 0.10 |
| Price of capital risk | 11.08 | 11.09 | 7.75 | 2.69 | -0.37 |
| Price of market risk | 1.11 | 1.10 | 4.14 | 0.59 | 4.23 |
| Cross-sectional R² | 0.67 | 0.67 | 0.40 | 0.80 | 0.94 |

**The posted returns,** month by month from 2002, less the riskless rate that they include. The mean correlation of our 20 portfolios with theirs is 0.89 (lowest: 0.80). Average returns differ by 1.6 basis points a month.

**Losses are missing from the posted returns.** With all quotes kept, the riskiest portfolio has three times the posted volatility, and loses 12.7% in October 2008 where the posted one loses 2.0%. The posted portfolio 20 loses less in that month than each of the nine portfolios before it. The paper does not mention a filter. We compared rules that could explain it with the posted returns, 2002 to 2012:

| Rule | Mean correlation | Lowest | Average error, bp a month | Volatility of portfolio 20, ours / posted | Price of capital risk |
|---|---|---|---|---|---|
| Drop quotes above 6% on the day they appear (**our file**) | 0.89 | 0.80 | 34 | 0.81 | 7.8 |
| The same with 8% | 0.89 | 0.80 | 37 | 1.01 | -1.0 |
| Drop a name if it is above 10% on any day of the sample | 0.93 | 0.91 | 27 | 0.74 | 1.4 |
| The same with 15% | 0.91 | 0.85 | 30 | 0.97 | 7.2 |
| A name leaves for good after its first day above 10%, and its loss counts | 0.90 | 0.81 | 35 | 1.10 | 0.8 |
| Keep all quotes | 0.88 | 0.69 | 62 | 2.76 | 2.6 |

- **We do not know the true rule.** Dropping a name that ever becomes distressed fits best in each part of the sample, better than the 6% rule. Another version of the Markit data could have the same effect as a rule.
- **The first four rules use hindsight,** so the riskiest portfolios look too good. The fifth does not, and its average returns are 6 basis points a month away from the posted ones, against 2 with the rules that lose losses.
- We keep the 6% rule in our file because it needs no choice of an end date: a rule on "any day of the sample" would change the past with each new year of data.
- It does not come from our choice of quotes. In December 2026 we repeated the replication with quotes for three restructuring clauses (XR, MR, CR), with and without the minimum of 3 contributors, and with all US names or only those in CRSP. In each of the 12 versions, portfolio 20 has 2.8 to 5.2 times the posted volatility if all quotes are kept.

**The price of capital risk in CDS is not pinned down by these data.** The paper has 11.08, with a t-statistic of 3.44. Rules that fit the posted returns about equally well give -1 to 13. In the Palhares portfolios it moves with our limit on the spread (`_output/spread_limits.csv`):

| Limit | 5% | 6% | 8% | 10% | 12% | 15% | 20% | 30% | 50% | None |
|---|---|---|---|---|---|---|---|---|---|---|
| All names | 5.2 | -2.0 | -4.1 | -0.4 | 1.7 | 2.9 | 3.6 | 4.6 | 6.5 | 9.2 |
| Public companies | 7.8 | 4.7 | 2.8 | 4.9 | 5.9 | 5.7 | 5.9 | 5.1 | 5.3 | 3.6 |

So the value of -0.37 in the table above is no evidence against the paper: it is positive for public companies at every limit. All of these are point estimates; we have not computed their standard errors.

**The posted returns are therefore not a test of whether CDS returns are right.** We use them to check our replication, and Palhares's table to check the recommended portfolios.

## Where we deviate, and why

From Palhares, in `ftsfr_cds_portfolio_returns`:

- **Names above 10% are left out.** A name with a 5Y spread above 10% at the sort is not in a portfolio that month. The paper does not mention a limit. Above 10% the data are poor: contracts trade with a large upfront payment, few dealers quote them, and our risky duration is no longer close to the one that Markit publishes. The limit looks only at the day of the sort, so a name that passes 10% later in the month stays, with its loss. This is how far we are from Table 1, in basis points a year, with other limits (`_output/spread_limits.csv`):

  | Limit | 5% | 6% | 8% | 10% | 12% | 15% | 20% | 30% | 50% | None |
  |---|---|---|---|---|---|---|---|---|---|---|
  | All names: average gap | 48 | 31 | 16 | 15 | 17 | 20 | 31 | 53 | 77 | 94 |
  | All names: largest gap, in standard errors | 1.11 | 0.78 | 0.46 | 0.46 | 0.57 | 0.64 | 0.73 | 0.80 | 1.26 | 1.62 |
  | Public companies: average gap | 57 | 43 | 35 | 37 | 31 | 27 | 28 | 26 | 37 | 58 |
  | Public companies: largest gap, in standard errors | 1.33 | 1.07 | 0.78 | 0.75 | 0.91 | 0.86 | 0.94 | 0.80 | 0.87 | 0.96 |

  For all names, 10% gives the smallest gap. Any limit from 8% to 15% gives nearly the same. For public companies, each average is within one standard error with every limit from 8% up, and without a limit.

  Public companies are names with a close match in CRSP. Palhares uses CRSP and Compustat, so his sample may be nearer to this one. We keep all names, because the match on names is not reliable.
- **Other inputs.** He discounts with the riskless curve of OptionMetrics, we with Treasury yields. We ask for 3 contributors to a quote, and he does not mention a minimum. He takes defaults and recoveries from Moody's, CRSP and Compustat as well as Creditex.
- **Quotes that do not fit their curve are dropped.** A 3Y, 7Y or 10Y spread must be within a factor of 3 of the 5Y spread of the same day. This removes 7,668 of 16.6 million quotes. Example: Delta Air Lines on April 30, 2007 has 1% at 5 years and 51% at 10 years, which makes a return of 239% in a month. The rule also drops quotes at the end of a month in which a position is open. Testing only the opening quote would move no average in the table by more than 3 basis points.
- **Loss given default is 60%.** Palhares gives 40% in the text. We use the 60% of HKM, the market convention for senior debt.
- **Quintiles can be small in 2001,** with only one member in some months. His table starts in April 2002.

From HKM, in `ftsfr_cds_hkm_portfolio_returns`:

- **Minus sign.** They print a plus sign before the change in the spread (p. 10). Their text describes the return on a short CDS position, which falls when the spread rises. Their posted returns agree with the minus sign.
- **The 6% rule and the names.** We keep names with a link to CRSP and drop quotes above 6%. Both are our inference, as above.
- **Treasury yields** in place of swap rates for 3 and 6 months.

What the recommended portfolios do not take from HKM:

- **Their duration.** HKM multiply the change in the spread by the duration of the day before. For a large move this gives impossible numbers: a seller cannot lose more than the loss given default of 60%, but their formula gives a loss of 606% in one month. With the duration at the new spread, as in Palhares, the worst monthly loss before a default is 51%.
- **Daily compounding.** It assumes a new contract each day at no cost, and adds a gain for names whose spread moves up and down a lot. We hold a contract for the month.

## Limits

- **Defaults without an auction.** They are missing. Auctions start in 2005, so defaults from 2001 to 2004 are not booked, nor are names whose quotes stop more than 90 days before the default. For the portfolios this matters little: most names pass 10% and leave long before they default. Booking the defaults with an auction lowers the average return of 5Y_Q5 by 6 basis points a year in his sample. All of it is one name: Great Lakes (GLK), whose quotes stop on January 19, 2009, before its default in March.
- **Contracts above 10%.** They are in the contract file. The par spread is then a convention, since such trades have a large upfront payment, and returns above 100% occur (American Axle, August 2009).
- **Early sample.** In 2001 about half of the quotes repeat the day before, and there are few names.
- **Coverage.** In 2002 to 2009, no-restructuring quotes with 3 contributors exist on about two thirds of the days that have modified-restructuring quotes, then the standard clause in the US.

## Tests

`uv run pytest` checks three things. Tests that need the licensed data are skipped if the files in `_data/` are missing.

- **The code** (`test_returns_logic.py`, `test_hkm_logic.py`): made-up quotes with known answers.
- **The input** (`test_inputs.py`): units, coverage and stale quotes, the credit cycle, the shape of the credit curve, the last quotes of ten companies that went bankrupt, and known auction prices.
- **The output** (`test_outputs.py`): Table 1 of Palhares, the posted returns and Tables 4 and 5 of HKM, and limits that any CDS return must respect.
