"""Intraday volatility-squeeze test on the last ~30 days of Nifty-200 1-minute data (5-min candles, net of costs).
Squeeze = volatility contraction: ATR(10) <= 0.6 x ATR(75) on 5-min bars for >= N consecutive bars within one session.
TEST 1 (size):      does the hour after a squeeze contain a bigger move than a random hour (same time of day)?
TEST 2 (direction): trade the first close outside the squeeze box; compare with ordinary (non-squeeze) range breakouts."""
import os, requests, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import scanner as sc
from orb_test import fetch_1m_raw, fetch_daily_full

COST = float(os.getenv("COST_PCT", "0.10"))
N_SQ = int(os.getenv("SQUEEZE_BARS", "6"))                 # 6 x 5min = 30 minutes of compression
FWD = 12                                                   # 12 x 5min = 1 hour
BOX_BARS = 6
COMBOS = [(1.0, 1.0), (1.5, 1.0)]                          # (target %, stop %)
EXIT = 15 * 60 + 15

SQ_FAST, SQ_SLOW, SQ_RATIO = 10, 75, float(os.getenv("SQ_RATIO", "0.6"))

def indicators(f5):
    """volatility contraction: ATR(10) of 5-min bars <= 0.6 x ATR(75) (about one session) => compressed.
    (A Bollinger-inside-Keltner squeeze was tried first; on trending/random-walk prices it almost never fires.)"""
    c, h, l = f5.c, f5.h, f5.l
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    ratio = tr.rolling(SQ_FAST).mean() / tr.rolling(SQ_SLOW, min_periods=SQ_SLOW).mean()
    return (ratio <= SQ_RATIO).fillna(False).values

def tpsl(side, entry, tp, sl, H, L, C, M, j0):
    t = entry * (1 + side * tp / 100); s = entry * (1 - side * sl / 100); last = entry
    for j in range(j0 + 1, len(M)):
        if M[j] > EXIT: break
        if side > 0:
            if L[j] <= s: return -sl - COST, "S"
            if H[j] >= t: return tp - COST, "T"
        else:
            if H[j] >= s: return -sl - COST, "S"
            if L[j] <= t: return tp - COST, "T"
        last = C[j]
    return side * (last - entry) / entry * 100 - COST, "E"

def one_stock(sym, m1):
    m1 = m1.between_time("09:15", "15:29")
    if len(m1) < 1000: return [], []
    f5 = m1.resample("5min", origin="start_day", offset="9h15min").agg({"o":"first","h":"max","l":"min","c":"last"}).dropna()
    sq = indicators(f5); h5, l5, c5 = f5.h.values, f5.l.values, f5.c.values
    d5 = f5.index.date; t5 = f5.index
    H, L, C = m1.h.values, m1.l.values, m1.c.values; M = (m1.index.hour * 60 + m1.index.minute).values; t1 = m1.index
    size_rows, brk_rows = [], []
    dates = sorted(set(d5))
    for d in dates[2:]:
        idx = np.where(d5 == d)[0]; i_lo, i_hi = idx[0], idx[-1]
        run, start, done, taken_nsq = 0, None, False, 0
        for i in range(i_lo, i_hi + 1):
            hh = (t5[i].hour * 60 + t5[i].minute + 5) // 60
            j_end = min(i + FWD, i_hi); have = j_end - i
            fr = (h5[i+1:j_end+1].max() - l5[i+1:j_end+1].min()) / c5[i] * 100 if have >= 6 else np.nan
            prev_run = run
            run = run + 1 if sq[i] else 0
            if run == 1: start, done = i, False
            size_rows.append((sym, d, hh, fr, run == N_SQ))
            if i - i_lo < BOX_BARS: continue
            if prev_run >= N_SQ and not done:                       # box = the whole squeeze so far
                kind, bh, bl = "SQUEEZE", h5[start:i].max(), l5[start:i].min()
            elif not sq[i - BOX_BARS:i].any() and taken_nsq < 3:    # ordinary range break, no squeeze in the box
                kind, bh, bl = "PLAIN", h5[i - BOX_BARS:i].max(), l5[i - BOX_BARS:i].min()
            else:
                continue
            side = 1 if c5[i] > bh else -1 if c5[i] < bl else 0
            if not side: continue
            if kind == "SQUEEZE": done = True
            else: taken_nsq += 1
            j0 = np.searchsorted(t1, t5[i] + pd.Timedelta(minutes=4))
            if j0 + 1 >= len(M): continue
            entry = C[j0]; valid = np.where(M[j0:] <= EXIT)[0]
            if valid.size == 0: continue
            end1h = j0 + min(60, valid[-1])
            if end1h <= j0: continue
            fwdH, fwdL = H[j0+1:end1h+1].max(), L[j0+1:end1h+1].min()
            mfe = ((fwdH - entry) if side > 0 else (entry - fwdL)) / entry * 100
            row = dict(kind=kind, sym=sym, date=d, side="BUY" if side > 0 else "SELL", hh=hh, run=prev_run, mfe1h=mfe,
                       ret1h=side * (C[end1h] - entry) / entry * 100 - COST)
            for tp, sl in COMBOS:
                p, how = tpsl(side, entry, tp, sl, H, L, C, M, j0); row[f"p{tp}_{sl}"] = p; row[f"x{tp}_{sl}"] = how
            brk_rows.append(row)
    return size_rows, brk_rows

def dayt(x_by_date):
    dm = x_by_date.dropna()
    return dm.mean() / (dm.std() / np.sqrt(len(dm))) if len(dm) > 2 else float("nan")

def send(text, csv=None):
    for i in range(0, len(text), 3900):
        requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendMessage", data={"chat_id": sc.TG_CHAT, "text": text[i:i+3900]}, timeout=30)
    if csv: requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendDocument", data={"chat_id": sc.TG_CHAT}, files={"document": ("squeeze_events.csv", csv)}, timeout=60)

def main():
    symbols = [s.strip().upper() for s in open("symbols.txt") if s.strip() and not s.startswith("#")]
    keys, _ = sc.load_keys(symbols)
    with ThreadPoolExecutor(8) as ex:
        m1 = dict(zip(keys, ex.map(fetch_1m_raw, keys.values())))
    ok = [s for s in keys if len(m1[s]) > 1000]
    cov = f"data coverage: {len(ok)}/{len(keys)} stocks"
    S, B = [], []
    for s in ok:
        try:
            a, b = one_stock(s, m1[s]); S += a; B += b
        except Exception as e: print("ERR", s, e)
    S = pd.DataFrame(S, columns=["sym", "date", "hh", "fr", "ep"]); B = pd.DataFrame(B)
    ndays = S.date.nunique(); L = [f"INTRADAY SQUEEZE TEST | {ndays} sessions | squeeze = ATR(10) <= {SQ_RATIO}x ATR(75) for >= {N_SQ} x 5min bars | cost {COST:.2f}%", cov, ""]
    # ---- TEST 1: size
    base = S.dropna(subset=["fr"]).groupby("hh").fr.mean()
    ev = S[S.ep].dropna(subset=["fr"]).copy(); ev["rel"] = ev.fr - ev.hh.map(base)
    allb = S.dropna(subset=["fr"]); p_all = (allb.fr >= 1.0).mean() * 100; p_ev = (ev.fr >= 1.0).mean() * 100
    L += ["TEST 1 - does a squeeze precede a bigger move? (next-hour high-low range, % of price)",
          f"after squeeze: n={len(ev)} avg range {ev.fr.mean():.2f}% | random same-hour bars: {allb.fr.mean():.2f}% | ratio {ev.fr.mean()/ev.hh.map(base).mean():.2f}x | dayT of difference {dayt(ev.groupby('date').rel.mean()):+.1f}",
          f"share of hours with a >=1% range: after squeeze {p_ev:.0f}% vs random {p_all:.0f}%", ""]
    # ---- TEST 2: direction
    L.append("TEST 2 - trade the first close outside the box (net % per trade after cost; BUY above, SELL below)")
    if B.empty:
        L.append("no breakout events")
    else:
        days = sorted(B.date.unique()); cut = days[len(days) // 2]
        def line(d, lab, col):
            if d.empty: return f"{lab}: no trades"
            dm = d.groupby("date")[col].mean()
            return (f"{lab}: n={len(d)} net {d[col].mean():+.3f}% [1st half {d[d.date<cut][col].mean():+.3f}, 2nd {d[d.date>=cut][col].mean():+.3f}] dayT {dayt(dm):+.1f}")
        for kind in ("SQUEEZE", "PLAIN"):
            d = B[B.kind == kind]
            L.append(f"{kind} breakouts (n={len(d)}) | best-move-in-direction 1h {d.mfe1h.mean():.2f}%")
            L.append("   " + line(d, "hold 1 hour", "ret1h"))
            for tp, sl in COMBOS:
                col = f"p{tp}_{sl}"
                L.append("   " + line(d, f"target {tp}% / stop {sl}%", col) + f" | hit target {100*(d[f'x{tp}_{sl}']=='T').mean():.0f}% stop {100*(d[f'x{tp}_{sl}']=='S').mean():.0f}%")
    L += ["", "Reading it: TEST 1 ratio well above 1 with |dayT|>2 means squeezes do announce bigger moves (size, not direction).",
          "TEST 2 needs net > 0 in both halves and |dayT| > 2 to claim direction. Squeeze breakouts must beat PLAIN breakouts to say squeeze adds anything."]
    text = "\n".join(L); print(text)
    send(text, B.to_csv(index=False).encode() if not B.empty else None)

if __name__ == "__main__":
    main()
