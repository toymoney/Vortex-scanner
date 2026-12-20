"""Line-Break bias + Supertrend(10,1.4) strategy test on the last ~30 days of Nifty-200 1-minute data (net of costs).
Rule tested:
  1) Build a 1-minute 3-line-break chart. Take the colour of the LAST line of the previous trading day.
  2) Red  -> next day wait for Supertrend(10,1.4) on the 5-min chart to flip DOWN (break downside) -> SELL.
     Green -> wait for Supertrend to flip UP -> BUY.
  3) Target 1.5%, stop-loss 1%, flat by 15:15. One trade per stock per day (first qualifying flip, 09:20-14:30).
Also reports: same flips ignoring the bias (does the line-break filter add anything) and the reverse of the bias."""
import os, requests, numpy as np, pandas as pd
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import scanner as sc
from orb_test import fetch_1m_raw, fetch_daily_full

COST = float(os.getenv("COST_PCT", "0.10"))
TP = float(os.getenv("TP_PCT", "1.5")); SL = float(os.getenv("SL_PCT", "1.0"))
ST_N, ST_M, LB_N = 10, 1.4, 3
ENTRY_FROM, ENTRY_UNTIL, EXIT = 9 * 60 + 20, 14 * 60 + 30, 15 * 60 + 15

def linebreak(c, n=LB_N):
    """colour (+1 green / -1 red) of the latest line after each 1-min close; classic n-line break."""
    col = np.zeros(len(c), dtype=np.int8); last = deque(maxlen=n); cur = 0
    for i in range(1, len(c)):
        x = c[i]
        if not last:
            if x != c[i - 1]: last.append((c[i - 1], x))
        else:
            o, cl = last[-1]; hi = max(max(a, b) for a, b in last); lo = min(min(a, b) for a, b in last)
            if cl > o:
                if x > cl: last.append((cl, x))
                elif x < lo: last.append((o, x))
            else:
                if x < cl: last.append((cl, x))
                elif x > hi: last.append((o, x))
        if last: cur = 1 if last[-1][1] > last[-1][0] else -1
        col[i] = cur
    return col

def supertrend_dir(h, l, c, n=ST_N, m=ST_M):
    N = len(c); d = np.zeros(N, dtype=np.int8)
    if N <= n: return d
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    atr = np.zeros(N); atr[n - 1] = tr[:n].mean()
    for i in range(n, N): atr[i] = (atr[i - 1] * (n - 1) + tr[i]) / n
    hl2 = (h + l) / 2; ub, lb = hl2 + m * atr, hl2 - m * atr
    fub, flb = ub.copy(), lb.copy(); d[n - 1] = 1
    for i in range(n, N):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if d[i - 1] == -1: d[i] = 1 if c[i] > fub[i] else -1
        else:              d[i] = -1 if c[i] < flb[i] else 1
    return d

def simulate(side, entry, H, L, C, M, i0):
    tp = entry * (1 + TP / 100) if side > 0 else entry * (1 - TP / 100)
    sl = entry * (1 - SL / 100) if side > 0 else entry * (1 + SL / 100)
    last = entry; out = "T"
    for j in range(i0 + 1, len(M)):
        if M[j] > EXIT: break
        if side > 0:
            if L[j] <= sl: return -SL - COST, "S"
            if H[j] >= tp: return TP - COST, "T"
        else:
            if H[j] >= sl: return -SL - COST, "S"
            if L[j] <= tp: return TP - COST, "T"
        last = C[j]
    return side * (last - entry) / entry * 100 - COST, "E"

def stock_trades(sym, m1, dd):
    m1 = m1.between_time("09:15", "15:29")
    if len(m1) < 1000: return []
    colr = linebreak(m1.c.values)
    f5 = m1.resample("5min", origin="start_day", offset="9h15min").agg({"o":"first","h":"max","l":"min","c":"last"}).dropna()
    d5 = supertrend_dir(f5.h.values, f5.l.values, f5.c.values)
    dates = sorted(set(m1.index.date)); dts1 = m1.index.date
    last_col = {}
    for d in dates:
        idx = np.where(dts1 == d)[0]; last_col[d] = colr[idx[-1]]
    H, L, C = m1.h.values, m1.l.values, m1.c.values; M = (m1.index.hour * 60 + m1.index.minute).values
    t1 = m1.index; t5 = f5.index; out = []
    for k, d in enumerate(dates):
        if k < 2: continue                                # warm-up for line break + supertrend
        bias = last_col[dates[k - 1]]
        prior = dd[dd.index < pd.Timestamp(d)]
        if len(prior) < 15: continue
        trr = pd.concat([prior.h - prior.l, (prior.h - prior.c.shift()).abs(), (prior.l - prior.c.shift()).abs()], axis=1).max(axis=1)
        atrp = trr.iloc[-14:].mean() / prior.c.iloc[-1] * 100                       # 14-day ATR as % of price
        day_open = m1.o.values[np.where(dts1 == d)[0][0]]
        gap = (day_open / prior.c.iloc[-1] - 1) * 100
        sel = np.where(t5.date == d)[0]
        flips = []
        for i in sel:
            if i == 0 or d5[i] == 0 or d5[i - 1] == 0 or d5[i] == d5[i - 1]: continue
            end_min = t5[i].hour * 60 + t5[i].minute + 5
            if ENTRY_FROM <= end_min <= ENTRY_UNTIL: flips.append((i, int(d5[i]), end_min))
        if not flips: continue
        picks = {"RULE (flip with bias)": next((f for f in flips if f[1] == bias), None),
                 "ANY flip, bias ignored": flips[0],
                 "REVERSE (flip against bias)": next((f for f in flips if f[1] == -bias), None)}
        for name, f in picks.items():
            if not f: continue
            i, side, end_min = f
            i0 = np.searchsorted(t1, t5[i] + pd.Timedelta(minutes=4))   # last 1-min candle of the flip bar
            if i0 >= len(t1) or M[i0] != end_min - 1: continue
            pnl, how = simulate(side, C[i0], H, L, C, M, i0)
            out.append(dict(variant=name, date=d, sym=sym, side="BUY" if side > 0 else "SELL", bias="green" if bias > 0 else "red", atrp=atrp, gap=gap, pnl=pnl, exit=how))
    return out

def summarize(tr, label, ndays):
    if tr.empty: return f"{label}: no trades"
    days = sorted(tr.date.unique()); cut = days[len(days) // 2]
    dm = tr.groupby("date").pnl.mean(); t = dm.mean() / (dm.std() / np.sqrt(len(dm))) if len(dm) > 2 else float("nan")
    return (f"{label}: n={len(tr)} ({len(tr)/ndays:.1f}/day) target {100*(tr.exit=='T').mean():.0f}% stop {100*(tr.exit=='S').mean():.0f}% time {100*(tr.exit=='E').mean():.0f}% | "
            f"net {tr.pnl.mean():+.3f}%/trade [1st half {tr[tr.date<cut].pnl.mean():+.3f}, 2nd {tr[tr.date>=cut].pnl.mean():+.3f}] dayT {t:+.1f}")

def send(text, csv=None):
    for i in range(0, len(text), 3900):
        requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendMessage", data={"chat_id": sc.TG_CHAT, "text": text[i:i+3900]}, timeout=30)
    if csv: requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendDocument", data={"chat_id": sc.TG_CHAT}, files={"document": ("lbs_trades.csv", csv)}, timeout=60)

def main():
    symbols = [s.strip().upper() for s in open("symbols.txt") if s.strip() and not s.startswith("#")]
    keys, _ = sc.load_keys(symbols)
    with ThreadPoolExecutor(8) as ex:
        m1 = dict(zip(keys, ex.map(fetch_1m_raw, keys.values())))
        dl = dict(zip(keys, ex.map(fetch_daily_full, keys.values())))
    rows = []
    for s, df in m1.items():
        try: rows += stock_trades(s, df, dl[s])
        except Exception as e: print("ERR", s, e)
    T = pd.DataFrame(rows)
    if T.empty: send("LBS TEST: no trades"); return
    ndays = T.date.nunique()
    be = (SL + COST) / (TP + SL) * 100
    L = [f"LINE-BREAK BIAS + SUPERTREND(10,1.4) TEST | {ndays} sessions | target {TP}% stop {SL}% | cost {COST:.2f}% | break-even win rate ~{be:.0f}%", ""]
    slices = [("ALL stocks", T.atrp >= 0), ("ATR>=2.0% of price", T.atrp >= 2.0), ("ATR>=2.5%", T.atrp >= 2.5), ("ATR>=3.0%", T.atrp >= 3.0),
              ("gap >=1% (either way)", T.gap.abs() >= 1.0), ("gap >=2%", T.gap.abs() >= 2.0),
              ("ATR>=2.5% AND gap>=1%", (T.atrp >= 2.5) & (T.gap.abs() >= 1.0))]
    short = {"RULE (flip with bias)": "RULE", "ANY flip, bias ignored": "ANY ", "REVERSE (flip against bias)": "REV "}
    for name, m in slices:
        sub = T[m]
        L.append(f"[{name}] stock-days: {sub[sub.variant.str.startswith('RULE')].shape[0]}")
        for v in short:
            L.append("  " + summarize(sub[sub.variant == v], short[v], ndays))
        L.append("")
    best = T[T.variant.str.startswith("RULE") & (T.atrp >= 2.5)]
    if not best.empty:
        L.append("RULE with ATR>=2.5% by side: " + " | ".join(f"{sd}: n={len(g)} net {g.pnl.mean():+.3f}%" for sd, g in best.groupby("side")))
    L += ["", "Rules: 3-line-break on 1-min closes (colour of last line of previous day), Supertrend ATR(10) x1.4 on 5-min candles,",
          "entry at the close of the flip candle (09:20-14:30), exit target/stop on 1-min candles (stop first if both), else 15:15. One trade per stock per day.",
          "Need net > 0 in both halves and |dayT| > 2 before trusting it. Slices are chosen after seeing the data, so a good-looking one is partly luck."]
    text = "\n".join(L); print(text); send(text, T.to_csv(index=False).encode())

if __name__ == "__main__":
    main()
