# vortex-dema-scanner
10-min scanner (Upstox): Vortex(5) VI+/VI- cross near 1.0 on candle N, then DEMA10/DEMA35 cross in same direction on candle N+1 -> Telegram alert.

Setup: add repo secrets UPSTOX_TOKEN, TG_TOKEN, TG_CHAT; edit symbols.txt; runs automatically Mon-Fri.
Test anytime: Actions > vortex-dema-scan > Run workflow (set TEST_MODE=1 locally to ignore market hours).

## Filters (env vars, all optional)
- VORTEX_ZONE (0.15) Vortex cross must be within 1.0 +/- zone
- VOL_MULT (1.5) confirmation-candle volume vs 20-candle average
- MIN_RR (1.0) min reward:risk (stop = signal-candle extreme, target = prev-day pivot R/S)
- MOM_TOP (0.3) price momentum (12m, skip 1m): BUY only top 30%, SELL only bottom 30% of the list; 1 = off
- DONCHIAN_T (20) price must break the prior 20-candle high (BUY) / low (SELL); 0 = off
- SIDES (BUY,SELL)
