# vortex-dema-scanner
10-min scanner (Upstox): Vortex(5) VI+/VI- cross near 1.0 on candle N, then DEMA10/DEMA35 cross in same direction on candle N+1 -> Telegram alert.

Setup: add repo secrets UPSTOX_TOKEN, TG_TOKEN, TG_CHAT; edit symbols.txt; runs automatically Mon-Fri.
Test anytime: Actions > vortex-dema-scan > Run workflow (set TEST_MODE=1 locally to ignore market hours).

## Strategies
- S1 Vortex>DEMA: Vortex(5) cross near 1.0 on candle N, DEMA10/35 cross (same direction) on candle N+1.
- S2 DEMA>Vortex<1: DEMA10/35 cross on candle N, Vortex(5) cross (same direction) on candle N+1 with the rising vortex line <= 1.0.

## Filters (env vars, all optional; defaults loosened)
- VORTEX_ZONE (0.25) S1 vortex cross within 1.0 +/- zone
- VOL_MULT (1.2) confirmation-candle volume vs 20-candle average
- MIN_RR (0.8) min reward:risk (stop = signal-candle extreme, target = prev-day pivot R/S)
- MOM_TOP (0.4) price momentum (12m, skip 1m): BUY only top 40%, SELL only bottom 40%; 1 = off
- DONCHIAN_T (10) S1 price must break prior 10-candle high/low; 0 = off
- S2_ENABLED (1), S2_VMAX (1.0), S2_DONCHIAN (0)
- SIDES (BUY,SELL)

## Backtest
`backtest.py` (workflow vortex-dema-backtest, runs every Saturday + manual) replays S1/S2 on the last ~30 days of 10m data for all symbols,
compares filter presets and sends the report + backtest_signals.csv to Telegram.

## ORB / end-of-day reversal test
`orb_test.py` (workflow orb-eod-test, Saturdays + manual): Opening Range Breakout on stocks in play (targets 1% / 1.5% / 2% / none)
and end-of-day reversal, net of COST_PCT (default 0.10), report + trades CSV to Telegram.

## Line-break bias + Supertrend test
`lbs_test.py` (workflow linebreak-supertrend-test, Saturdays + manual): last colour of the 1-min 3-line-break chart sets the next day's bias,
Supertrend(10,1.4) flip on 5-min triggers entry, target 1.5% / stop 1%, flat 15:15. Needs orb_test.py (shared 1-min fetch).

## Intraday squeeze test
`sqz_test.py` (workflow squeeze-test, Saturdays + manual): does a 5-min volatility contraction (ATR10 <= 0.6 x ATR75 for >= 6 bars)
precede a bigger next-hour move, and does the first close outside the squeeze box give direction? Compared with plain range breakouts. Needs orb_test.py.

## EOD "before the move" test
`eod_edge_test.py` (workflow eod-before-move-test, Saturdays + manual): signals computed at the close (volume thrust, 52-week breakout,
upper-circuit-ish, dry-up-then-thrust) on ALL liquid NSE stocks, ~3 years of daily data; reports what happens next day. Needs orb_test.py.

## Signal C live alerts (eod-live workflow)
`eod_live.py`: evening watchlist (stocks up >= 4.8% that closed at the high) -> 09:16 BUY LIST (only stocks with open gap <= 2%: buy limit, SL-M trigger, target) -> 15:25 paper-trade result.
Optional TRACK=1: target-hit alerts + 15:10 square-off reminder. SL_PCT default 5 (tighter stops get hit by normal dips - see eod_signals analysis). State is committed to `state/`. Needs orb_test.py and eod_edge_test.py.
