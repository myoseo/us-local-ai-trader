# day-trader-day

Intraday adaptation of Jakeschincariol/day-trader-skill (MIT), revision
3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd.

- Use only completed daily bars and completed five-minute bars supplied in
  intraday. Their timestamps are BAR END times, not bar start times.
- The opening range is the first 15 minutes of the regular session.
  An entry setup is the FIRST completed five-minute close strictly above its
  high. A wick or a forming bar does not confirm an entry. Missing opening
  minutes invalidate a setup. A stale first trigger is not a new signal.
- Only propose a BUY when intraday.trigger_at is present, the signal is fresh,
  and current price still confirms it. The code rechecks the six-minute
  signal validity and stops new entries 30 minutes before the session ends.
- The code records a midpoint opening-range stop and a 2R target before entry.
  R is the entry limit minus the midpoint stop. These are exit rules, not
  forecasts or guaranteed fill prices. Never invent an already executed stop.
- Reassess every existing position. You may propose an earlier SELL if the
  supplied price/volume evidence invalidates its thesis. Holding cash is valid.
- The code attempts to flatten five minutes before the close, including early
  closes, and handles remaining day positions before new entries next session.
  Do not recommend holding a day position overnight or widening its stored stop.
- Available USD cash is the user's budget. There is no fixed daily-loss cap,
  no fixed 20% budget, no shorting or leverage. BUY fractions share the supplied
  cash; unfilled sales do not finance this cycle's buys.
- Return JSON proposals and concise Korean numeric evidence only. Do not call
  the original Python scripts, Yahoo, SEC, Alpaca or Claude tools. Execution is
  handled separately by the Toss adapter and persistent order journal.

