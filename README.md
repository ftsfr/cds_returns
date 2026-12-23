# CDS Returns

Monthly excess returns to selling single-name credit default swap (CDS) protection, by contract and for 20 portfolios.

The return formula is from He, Kelly, and Manela (2017). The portfolios, 4 tenors by 5 credit quintiles, are from Palhares (2014).

## Outputs

| File | Content |
|---|---|
| `ftsfr_cds_portfolio_returns.parquet` | 20 portfolios: tenors 3Y, 5Y, 7Y, 10Y by credit quintiles Q1 (safest) to Q5 (riskiest) |
| `ftsfr_cds_contract_returns.parquet` | One series per contract (`ticker_tenor`) |

Both have the columns `unique_id`, `ds` and `y`. `ds` is the first day of the month in which the return is earned. `y` is a decimal return in excess of the riskless rate: a CDS needs no funding, so do not subtract the riskless rate again.

## Method

**1. Quotes.** US names, USD contracts, no-restructuring clause (XR), at least 3 contributors to the 5Y composite. One par spread per ticker, date and tenor.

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

- He, Kelly, and Manela print a plus sign before the change in the spread (p. 10). Their text describes the return on a short CDS position, which falls when the spread rises, and equation 2 of Palhares has the minus sign. We use the minus sign. Their posted returns agree with it.
- He, Kelly, and Manela use 20 portfolios sorted on the 5Y spread, with 5Y contracts only. The 4 by 5 design here is the one in Palhares.
- Their posted CDS returns include the riskless rate. Subtract it before a comparison: this gives the mean and the dispersion in their Table 4 (0.28% and 0.52% a quarter).
- They use swap rates for 3 and 6 months. We use constant-maturity Treasury yields.
- Palhares gives a loss given default of 40% in the text. We use the 60% of He, Kelly, and Manela.

## Our choices and their limits

- **Seniority.** For about 6% of dates, tickers and tenors the raw file has two or more different spreads, and the pull does not keep the columns that tell them apart. We take the lowest, separately at each tenor, as a stand-in for senior debt. It was the senior quote in 81% of these cases. We checked this against `_data/markit_cds.parquet` of the `cds_bond_basis` repository, which holds senior quotes only (`tier = 'SNRFOR'`), by looking for the same spread on the same date, ticker and tenor. See "Proposed change to the pull".
- **Gaps.** A position opens at the last quote of the previous month, if that is within 7 days of the end of the month, or else at the first quote of the month. It is held over gaps: the first quote after a gap books the whole change in the spread and the premium of each weekday. If the quotes stop inside a month and resume in a later one, the position ends at the last quote and nothing later is booked. This happens about 16,000 times in the portfolios. On average the change in the spread that is not booked is a loss of 0.5%, and the premium that is not booked is 0.9%.
- **Bad quotes.** We do not screen the quotes. For DRRA-OpCo in September 2006 the 10Y spread is 212% while the 5Y spread is 11%, and the 10Y return of that month (+129%) has no meaning.
- **Partial months.** A contract whose quotes start or stop inside a month has a return for the days with quotes.
- **Distressed names.** A name with a 5Y spread above 50% at the end of the previous month is not in a portfolio. The same holds for a name without a 5Y quote in the last 7 days of the previous month. Their contract returns stay in the contract file.
- **First-order formula.** The capital gain is linear in the spread, with the risky duration of the day before. It is a poor approximation for a large jump. Our limit: the capital loss of a day is at most 60% of the notional, the loss given default. It applies to 140 contract-days.
- **Defaults.** Losses at default are not included. The return ends with the last quote: for Lehman Brothers this is 15 September 2008. Average returns are therefore too high for risky names in this respect.
- **Carry.** The papers divide the spread by 250. We book this for every weekday, about 261 a year, so the carry is about 4% too high.
- **Early sample.** In 2001 a portfolio can have only one member, and some are empty in February 2001. The first portfolio month is February 2001, because the sort needs the month before.

## Comparison with the papers

Posted returns of He, Kelly, and Manela, less the riskless rate, February 2001 to December 2012. Each 5Y quintile is compared with the mean of the four posted portfolios that cover it.

| 5Y portfolio | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| Correlation | 0.95 | 0.81 | 0.95 | 0.89 | 0.85 |
| Mean, basis points a month | -1.7 | -1.6 | 2.9 | 8.2 | 10.9 |
| Posted mean | -1.5 | 1.7 | 2.4 | 6.5 | 36.4 |
| Volatility, basis points a month | 23 | 44 | 72 | 130 | 331 |
| Posted volatility | 22 | 32 | 48 | 84 | 133 |

The time series agree. The 0.81 of Q2 comes from February 2001, when the portfolio has one member. From 2002 the mean correlation of the 20 portfolios is 0.93. **The level of Q5 does not agree:** it has more than twice the posted volatility and a much lower mean. The paper does not state its filters or its treatment of defaults, so we cannot say why.

Average returns in basis points a year, April 2002 to February 2013, next to Table 1 of Palhares. Volatility is scaled within this sample.

| | 3Y | 5Y | 7Y | 10Y | 3Y, Palhares | 5Y | 7Y | 10Y |
|---|---|---|---|---|---|---|---|---|
| Q1 | 7 | -14 | -17 | -25 | 20 | -1 | -10 | -17 |
| Q2 | 41 | 11 | -3 | -14 | 76 | 55 | 31 | 24 |
| Q3 | 86 | 42 | 14 | -5 | 113 | 74 | 37 | 25 |
| Q4 | 196 | 118 | 94 | 81 | 214 | 194 | 138 | 125 |
| Q5 | 374 | 221 | 187 | 128 | 597 | 546 | 459 | 467 |

As in the paper, average returns fall with the tenor and rise with credit risk. Our averages are lower in every cell. We read his numbers for these portfolios as annual, which fits their standard errors.

## Corrections of December 2026

Both files published before this date were wrong. Do not use them.

- **Portfolio returns had no capital gain.** A date comparison matched no dates, the risky duration became zero, and only the carry was left. No return was negative.
- **Portfolio months were shuffled.** Twenty unsorted tables were placed side by side without a join on the month. Only one portfolio, 3Y_Q1, was in the right order.
- **Sign.** The contract returns used the plus sign, which is neither side of the trade.
- **Risky duration.** The rate was 25 times too high, and all tenors used 20 years of payments.
- **Lost months.** One bond market holiday removed a contract's whole month: 201,830 contract-months were published, and there are now 655,771.
- **Averages.** The portfolio return was the change of an average spread, so each new sort looked like a gain or a loss. It is now the average of the members' returns.
- **Timing.** The sort used the first quote of the return month. It now uses the last quote of the month before.
- **Duplicates.** Several quotes for one contract and day were treated as consecutive days.

The mean correlation of the 20 portfolios with the posted returns (less the riskless rate) went from 0.01 to 0.91 (0.93 from 2002).

## Proposed change to the pull

This needs a new pull from WRDS and has not been made. In `src/pull_markit_cds.py`, add `tier` and `docclause` to the selected columns and `tier = 'SNRFOR'` to the conditions. Then keep one clause for each date (XR14 where it exists, XR before that) in place of the lowest spread.

## Data Sources

- **WRDS Markit CDS**: single-name CDS par spreads, 2001 to 2023
- **Federal Reserve**: zero-coupon yield curve of Gurkaynak, Sack, and Wright (2007)
- **FRED**: constant-maturity Treasury yields (3 and 6 months)

## Requirements

- WRDS account with access to Markit CDS data
- Python 3.12, which uv installs if it is missing

## Setup

1. Copy `.env.example` to `.env` and add your WRDS username
2. Ensure your WRDS password is in `~/.pgpass`
3. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). On the first run it installs Python and every
   package, at the versions in `uv.lock`
4. Run pipeline: `uv run doit`

`uv run python -m pytest tests` checks the rules on synthetic quotes, without licensed data. Two checks of the output run only when the files are on disk.

## Academic References

- **He, Kelly, and Manela (2017)** - "Intermediary Asset Pricing: New Evidence from Many Asset Classes", Journal of Financial Economics 126(1): 1-35. Data section, p. 10 and footnote 27.
- **Palhares (2014)** - "Cash-Flow Maturity and Risk Premia in CDS Markets", working paper, first version April 2013. Sections 2.3 and 3, Table 1.
