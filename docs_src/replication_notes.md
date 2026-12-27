# Replication notes: CDS returns

The method in detail, comparisons with the papers, and limits of the data. For how to get the data, see the [README](../README.md).

## Method

**1. Quotes.** US names, USD contracts on senior unsecured debt (`SNRFOR`), no-restructuring clause (XR), at least 3 contributors to the 5Y composite. One par spread per ticker, date and tenor.

**2. Daily return to the protection seller**

$$
r_t = \frac{CDS_{t-1}}{250} - \Delta CDS_t \times RD_{t-1}
$$

The seller earns the premium and loses when the spread rises. After a gap in the quotes, the premium counts each weekday since the last quote (see the limits below). The risky duration for a tenor of M years is

$$
RD_t = \frac{1}{4}\sum_{j=1}^{4M} e^{-j\lambda_t/4}\, e^{-j r_t^{j/4}/4}, \qquad \lambda_t = 4\log\left(1+\frac{CDS^{5Y}_t}{4L}\right), \quad L = 0.6
$$

The rates are constant-maturity Treasury yields for 3 and 6 months and the zero-coupon yields of Gurkaynak, Sack, and Wright for 1 to 10 years, joined with a cubic spline. A bond market holiday uses the last available curve.

**3. Monthly contract return.** Daily returns are compounded within the month.

**4. Credit quintiles.** Names are sorted each month on their last 5Y spread of the previous month.

**5. Portfolio return.** The equal-weight mean of the monthly returns of the members.

**6. Scaling.** Each portfolio is scaled to the volatility of the 5Y portfolio of its quintile, as in Palhares. The scale is one number per portfolio, computed from the full sample, so it is not known in real time. It does not change Sharpe ratios.

## Notes on the papers

- Palhares is the source of the method. He, Kelly, and Manela write: "Our definition of CDS returns follows Palhares (2013)" (section 3.1.2). We use the version of November 2014.
- He, Kelly, and Manela print a plus sign before the change in the spread (p. 10). Their text describes the return on a short CDS position, which falls when the spread rises, and equation 2 of Palhares has the minus sign. We use the minus sign. Their posted returns agree with it.
- He, Kelly, and Manela use 20 portfolios sorted on the 5Y spread, with 5Y contracts only. The 4 by 5 design here is the one in Palhares.
- Their posted CDS returns include the riskless rate. Subtract it before a comparison: this gives the mean and the dispersion in their Table 4 (0.28% and 0.52% a quarter).
- They use swap rates for 3 and 6 months. We use constant-maturity Treasury yields.
- Palhares gives a loss given default of 40% in the text. We use the 60% of He, Kelly, and Manela.

## Our choices and their limits

- **Clause.** Markit has two versions of the no-restructuring clause, with the 2003 (XR) and the 2014 (XR14) definitions. We use XR14 where it exists, and XR otherwise. After this, 191 of 13.3 million quotes still have more than one spread, and we take the lowest.
- **Gaps.** A position opens at the last quote of the previous month, if that is within 7 days of the end of the month, or else at the first quote of the month. It is held over gaps: the first quote after a gap books the whole change in the spread and the premium of each weekday. If the quotes stop inside a month and resume in a later one, the position ends at the last quote and nothing later is booked. This happens about 16,000 times in the portfolios (counted before the pull of December 23, 2026, as are the averages that follow). On average the change in the spread that is not booked is a loss of 0.5%, and the premium that is not booked is 0.9%.
- **Bad quotes.** We do not screen the quotes. For DRRA-OpCo in September 2006 the 10Y spread is 212% while the 5Y spread is 11%, and the 10Y return of that month (+129%) has no meaning.
- **Partial months.** A contract whose quotes start or stop inside a month has a return for the days with quotes.
- **Distressed names.** A name with a 5Y spread above 50% at the end of the previous month is not in a portfolio. The same holds for a name without a 5Y quote in the last 7 days of the previous month. Their contract returns stay in the contract file.
- **First-order formula.** The capital gain is linear in the spread, with the risky duration of the day before. It is a poor approximation for a large jump. Our limit: the capital loss of a day is at most 60% of the notional, the loss given default. It applies to 113 contract-days.
- **Defaults.** Losses at default are not included. The return ends with the last quote: for Lehman Brothers this is 15 September 2008. Average returns are therefore too high for risky names in this respect.
- **Carry.** The papers divide the spread by 250. We book this for every weekday, about 261 a year, so the carry is about 4% too high.
- **Early sample.** In 2001 a portfolio can have only one member, and some are empty in February 2001. The first portfolio month is February 2001, because the sort needs the month before.

## Comparison with the papers

Posted returns of He, Kelly, and Manela, less the riskless rate, February 2001 to December 2012. Each 5Y quintile is compared with the mean of the four posted portfolios that cover it.

| 5Y portfolio | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| Correlation | 0.95 | 0.81 | 0.95 | 0.89 | 0.86 |
| Mean, basis points a month | -1.7 | -1.6 | 3.1 | 10.6 | 17.2 |
| Posted mean | -1.5 | 1.7 | 2.4 | 6.5 | 36.4 |
| Volatility, basis points a month | 23 | 44 | 72 | 128 | 327 |
| Posted volatility | 22 | 32 | 48 | 84 | 133 |

The time series agree. The 0.81 of Q2 comes from February 2001, when the portfolio has one member. From 2002 the mean correlation of the 20 portfolios is 0.94. **The level of Q5 does not agree:** it has more than twice the posted volatility and about half the posted mean. The paper does not state its filters or its treatment of defaults, so we cannot say why.

Average returns in basis points a year, April 2002 to February 2013, next to Table 1 of Palhares. Volatility is scaled within this sample.

| | 3Y | 5Y | 7Y | 10Y | 3Y, Palhares | 5Y | 7Y | 10Y |
|---|---|---|---|---|---|---|---|---|
| Q1 | 7 | -13 | -16 | -25 | 20 | -1 | -10 | -17 |
| Q2 | 42 | 11 | -3 | -13 | 76 | 55 | 31 | 24 |
| Q3 | 90 | 44 | 16 | -3 | 113 | 74 | 37 | 25 |
| Q4 | 215 | 149 | 121 | 98 | 214 | 194 | 138 | 125 |
| Q5 | 441 | 304 | 285 | 220 | 597 | 546 | 459 | 467 |

As in the paper, average returns fall with the tenor and rise with credit risk. Our averages are lower in every cell but one (3Y, Q4). We read his numbers for these portfolios as annual, which fits their standard errors.
