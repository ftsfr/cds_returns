# Changelog

## December 29, 2026

The main files now use the method that we think is the most correct, and no choice that only gets us closer to a paper.

- **Returns are those of the contract that is traded.** It has a fixed coupon, and the difference to the spread is paid upfront. Before, the formula of Palhares had no upfront payment. It gives almost the same for spreads to 10%, and impossible gains of up to 437% in a month for distressed names.
- **No name is left out.** The limit of 10% on the spread is gone. The 5Y return of the riskiest quintile from April 2002 to February 2013 goes from 533 to 591 basis points a year (paper: 546), and the average gap to Table 1 of Palhares from 15 to 27.
- **`ftsfr_cds_hkm_portfolio_returns.parquet` has all losses.** It has the sort of He, Kelly, and Manela with our returns. Before, it left out quotes above 6%, with their losses. The mean correlation with the posted returns stays at 0.89. The volatility of the riskiest portfolio goes from 0.8 to 1.7 times the posted one.
- **New files:** `cds_palhares_replication.parquet` and `cds_hkm_replication.parquet` have the earlier versions, for comparisons with the papers.

## December 28, 2026

New method for both files, and a third file.

- **Returns.** One contract is held for the month and valued with the risky duration at the new spread, as in Palhares (2014). Before, daily returns with the duration of the day before were compounded, as in He, Kelly, and Manela (2017). That formula could lose more than the loss given default, and it left out the gain from the shorter maturity.
- **Defaults.** When a company defaults, the return is minus the loss given default, from the auction price. There are 73. A price above par counts as no loss. Before, the return ended with the last quote.
- **Distressed names.** The limit for a portfolio is a 5Y spread of 10%, not 50%.
- **Broken curves.** Quotes that do not fit the credit curve of their day are dropped.
- **Result.** The average gap to Table 1 of Palhares goes from 60 to 15 basis points a year. The 5Y return of the riskiest quintile goes from 304 to 533 (paper: 546). The 10% limit is part of this: it is the limit that fits the table best.
- **New file:** `ftsfr_cds_hkm_portfolio_returns.parquet` replicates the 20 portfolios of He, Kelly, and Manela.
- **Contract-months:** 627,122, from 653,389. A contract now needs a quote at the end of the month before.

## December 2026

Both files published before this date were wrong. Do not use them.

- **Portfolio returns had no capital gain.** A date comparison matched no dates, the risky duration became zero, and only the carry was left. No return was negative.
- **Portfolio months were shuffled.** Twenty unsorted tables were placed side by side without a join on the month. Only one portfolio, 3Y_Q1, was in the right order.
- **Sign.** The contract returns used the plus sign, which is neither side of the trade.
- **Risky duration.** The rate was 25 times too high, and all tenors used 20 years of payments.
- **Lost months.** One bond market holiday removed a contract's whole month: 201,830 contract-months were published, and there are now 653,389.
- **Averages.** The portfolio return was the change of an average spread, so each new sort looked like a gain or a loss. It is now the average of the members' returns.
- **Timing.** The sort used the first quote of the return month. It now uses the last quote of the month before.
- **Duplicates.** Several quotes for one contract and day were treated as consecutive days.
- **Seniority** (December 23, 2026). The pull did not separate senior from subordinated debt, and 6% of the quotes had several spreads. We took the lowest. The pull now asks for senior debt only. The mean of the riskiest 5Y quintile goes from 10.9 to 17.2 basis points a month.

The mean correlation of the 20 portfolios with the posted returns (less the riskless rate) went from 0.01 to 0.91 (0.94 from 2002).
