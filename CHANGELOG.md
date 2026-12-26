# Changelog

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
