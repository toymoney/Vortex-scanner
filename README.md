# vortex-dema-scanner
10-min scanner (Upstox): Vortex(5) VI+/VI- cross near 1.0 on candle N, then DEMA10/DEMA35 cross in same direction on candle N+1 -> Telegram alert.

Setup: add repo secrets UPSTOX_TOKEN, TG_TOKEN, TG_CHAT; edit symbols.txt; runs automatically Mon-Fri.
Test anytime: Actions > vortex-dema-scan > Run workflow (set TEST_MODE=1 locally to ignore market hours).
