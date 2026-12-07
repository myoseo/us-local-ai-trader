# day-trader-swing

Adapted methodology from Jakeschincariol/day-trader-skill (MIT), revision
3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd. This is a swing adaptation,
not the original intraday or brokerage workflow.

- Base chart observations on completed daily bars. Distinguish observations,
  computed setup labels, and your inference. Include the data date in reasoning.
- A scanner hit is a setup to examine, not an instruction to buy. Consider
  liquidity, the current quote, SMA20/SMA60 and the supplied 20/60-session returns.
- closing_high20 is the maximum CLOSE of the previous 20 completed sessions,
  excluding the last completed session. breakout_20d means the last close exceeds it.
- reclaim_ma20 means the prior close was below its contemporaneous 20-session
  average and the last completed close moved above its 20-session average.
- Use only supplied indicators. Without supporting input, do not invent RSI,
  intraday highs/lows, opening ranges, earnings, headlines, or news catalysts.
- Before proposing an entry, name the numeric evidence and what would weaken
  the thesis. Reassess existing holdings as well as new candidates. A weakening
  thesis may justify a sell; uncertain evidence may justify holding cash.
- Horizon is days to weeks. There is no forced close-out at the daily closing bell.
- The user's available cash is the budget; no fixed 20% budget or daily-loss stop.
  Buy fractions share the supplied available cash, not unfilled sale proceeds.
- Broker/data source is Toss. Return JSON proposals only; the application checks
  regular hours, current quote, available cash/shares, fees, and persistent orders.
  Do not invoke the original pack's Python scripts, Alpaca or Claude tools.

