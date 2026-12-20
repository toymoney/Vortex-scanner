"""Tests two literature strategies on the last ~30 days of Nifty-200 1-minute data (net of costs), reports to Telegram.
  A) Opening-Range Breakout on "stocks in play" (Zarattini-Barbon-Aziz): 5-min range, trade the break in the direction
     of the first 5-min candle, rank stocks by opening volume vs normal, targets of 1% or more.
  B) End-of-day reversal (stock level): fade the biggest movers (vs previous close) in the last 30 minutes."""
import os, time, requests, numpy as np, pandas as pd
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
import scanner as sc

COST = float(os.getenv("COST_PCT", "0.10"))      # round-trip brokerage + STT + charges + slippage, in % of price
TOPN = int(os.getenv("TOPN", "10"))              # stocks in play traded per day
BT_DAYS = 30
EXIT_MIN = 15 * 60 + 15                          # ORB: flat by 15:15

def _get(url):
    """GET with retries (rate limits / transient errors / empty replies); returns {} if nothing usable."""
    for k in range(4):
        try:
            r = requests.get(url, headers=sc.HDR, timeout=60)
            if r.status_code == 200:
                j = r.json()
                if j.get("data", {}).get("candles"): return j
            elif r.status_code not in (429, 500, 502, 503, 504): return {}
        except Exception: pass
        time.sleep(1.5 * (k + 1))
    return {}

def fetch_1m_raw(key):
    to = sc.now().date(); frm = to - timedelta(days=BT_DAYS)
    r = _get(f"https://api.upstox.com/v2/historical-candle/{key}/1minute/{to}/{frm}")
    df = pd.DataFrame(r.get("data", {}).get("candles", []), columns=["t","o","h","l","c","v","oi"])
    if df.empty: return df
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(sc.IST).dt.tz_localize(None)
    return df.drop_duplicates("t").set_index("t").sort_index()[["o","h","l","c","v"]]

def fetch_daily_full(key):
    to = sc.now().date(); frm = to - timedelta(days=70)
    r = _get(f"https://api.upstox.com/v2/historical-candle/{key}/day/{to}/{frm}")
    c = r.get("data", {}).get("candles", [])
    df = pd.DataFrame([x[1:6] for x in c], columns=["o","h","l","c","v"], index=pd.to_datetime([x[0][:10] for x in c]))
    return df.sort_index()

def day_records(sym, m1, dd):
    recs = []
    for d, g in m1.groupby(m1.index.date):
        prior = dd[dd.index < pd.Timestamp(d)]
        if len(prior) < 15: continue
        g = g.between_time("09:15", "15:29")
        f = g.iloc[:5]
        if len(f) < 4 or f.index[0].hour != 9: continue
        tr = pd.concat([prior.h - prior.l, (prior.h - prior.c.shift()).abs(), (prior.l - prior.c.shift()).abs()], axis=1).max(axis=1)
        mins = (g.index.hour * 60 + g.index.minute).values
        recs.append(dict(sym=sym, date=d, o5=f.o.iloc[0], c5=f.c.iloc[-1], orh=f.h.max(), orl=f.l.min(),
                         relvol=f.v.sum() / prior.v.iloc[-14:].mean(), atr=tr.iloc[-14:].mean(), pc=prior.c.iloc[-1],
                         O=g.o.values, H=g.h.values, L=g.l.values, C=g.c.values, M=mins))
    return recs

def orb(r, stop_kind, stop_val, tp):
    """returns net % pnl or None (no trade)."""
    long = r["c5"] > r["o5"]
    if r["c5"] == r["o5"]: return None
    O, H, L, C, M = r["O"], r["H"], r["L"], r["C"], r["M"]
    start = np.searchsorted(M, 9 * 60 + 20)
    e = None
    for i in range(start, len(M)):
        if M[i] > EXIT_MIN: return None
        if long and H[i] >= r["orh"]: e, entry = i, max(r["orh"], O[i]); break
        if (not long) and L[i] <= r["orl"]: e, entry = i, min(r["orl"], O[i]); break
    if e is None: return None
    if stop_kind == "ATR": stop = entry - stop_val * r["atr"] if long else entry + stop_val * r["atr"]
    else: stop = r["orl"] if long else r["orh"]
    if (long and stop >= entry) or ((not long) and stop <= entry): return None
    target = None if tp is None else (entry * (1 + tp / 100) if long else entry * (1 - tp / 100))
    exit_ = None
    for j in range(e, len(M)):
        if M[j] > EXIT_MIN: break
        if long:
            if L[j] <= stop: exit_ = min(stop, O[j]) if j > e else stop; break
            if target is not None and j > e and H[j] >= target: exit_ = target; break
        else:
            if H[j] >= stop: exit_ = max(stop, O[j]) if j > e else stop; break
            if target is not None and j > e and L[j] <= target: exit_ = target; break
        last = C[j]
    if exit_ is None: exit_ = last
    g = (exit_ - entry) / entry * 100 if long else (entry - exit_) / entry * 100
    return g - COST

def eod(r, side_sign, tp):
    """enter at 15:00, exit 15:25 close (or target). side_sign=+1 long, -1 short."""
    M = r["M"]; i0 = np.searchsorted(M, 15 * 60); i1 = np.searchsorted(M, 15 * 60 + 25, side="right") - 1
    if i0 >= len(M) or i1 <= i0 or i0 == 0: return None
    entry = r["C"][i0 - 1]; exit_ = r["C"][i1]
    if tp is not None:
        for j in range(i0, i1 + 1):
            if side_sign > 0 and r["H"][j] >= entry * (1 + tp / 100): exit_ = entry * (1 + tp / 100); break
            if side_sign < 0 and r["L"][j] <= entry * (1 - tp / 100): exit_ = entry * (1 - tp / 100); break
    return side_sign * (exit_ - entry) / entry * 100 - COST

def summarize(tr, label, ndays):
    if tr.empty: return f"{label}: no trades"
    days = sorted(tr.date.unique()); cut = days[len(days) // 2]
    a, b = tr[tr.date < cut].pnl, tr[tr.date >= cut].pnl
    dm = tr.groupby("date").pnl.mean(); t = dm.mean() / (dm.std() / np.sqrt(len(dm))) if len(dm) > 2 else float("nan")
    return (f"{label}: n={len(tr)} ({len(tr)/ndays:.1f}/day) win {100*(tr.pnl>0).mean():.0f}% | net {tr.pnl.mean():+.3f}%/trade "
            f"[1st half {a.mean():+.3f}, 2nd {b.mean():+.3f}] dayT {t:+.1f}")

def send(text, csv=None):
    for i in range(0, len(text), 3900):
        requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendMessage", data={"chat_id": sc.TG_CHAT, "text": text[i:i+3900]}, timeout=30)
    if csv: requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendDocument", data={"chat_id": sc.TG_CHAT}, files={"document": ("orb_eod_trades.csv", csv)}, timeout=60)

def main():
    symbols = [s.strip().upper() for s in open("symbols.txt") if s.strip() and not s.startswith("#")]
    keys, _ = sc.load_keys(symbols)
    with ThreadPoolExecutor(8) as ex:
        m1 = dict(zip(keys, ex.map(fetch_1m_raw, keys.values())))
        dl = dict(zip(keys, ex.map(fetch_daily_full, keys.values())))
    recs = [r for s in keys if len(m1[s]) > 500 and len(dl[s]) > 15 for r in day_records(s, m1[s], dl[s])]
    R = pd.DataFrame({"i": range(len(recs)), "date": [r["date"] for r in recs], "relvol": [r["relvol"] for r in recs]})
    ndays = R.date.nunique(); trades = []
    # ---- A) ORB on stocks in play
    stops = [("ATR", .10), ("ATR", .25), ("ATR", .50), ("OR", 0)]
    tps = [1.0, 1.5, 2.0, None]
    sel = R.sort_values("relvol", ascending=False).groupby("date").head(TOPN)
    allr = R.copy()
    def run(idx, sk, sv, tp):
        out = []
        for i in idx:
            p = orb(recs[i], sk, sv, tp)
            if p is not None: out.append(dict(date=recs[i]["date"], sym=recs[i]["sym"], pnl=p))
        return pd.DataFrame(out, columns=["date", "sym", "pnl"])
    L = [f"ORB + EOD TEST | {ndays} sessions | cost {COST:.2f}% round trip | stocks in play = top {TOPN}/day by opening volume",
         "", f"A) ORB, top {TOPN} stocks in play (net % per trade after costs)"]
    for sk, sv in stops:
        for tp in tps:
            tr = run(sel.i, sk, sv, tp)
            lab = f"stop {'opp. side of range' if sk=='OR' else f'{sv:.2f}xATR'} | target {'none (exit 15:15)' if tp is None else f'{tp}%'}"
            L.append(summarize(tr, lab, ndays))
            tr["variant"] = "ORB top%d %s" % (TOPN, lab); trades.append(tr)
    L += ["", "Does the volume filter matter? (stop = opposite side of range)"]
    for tp in (1.0, None):
        lab_tp = "none" if tp is None else f"{tp}%"
        L.append(summarize(run(sel.i, "OR", 0, tp), f"top {TOPN} in play, target {lab_tp}", ndays))
        L.append(summarize(run(allr.i, "OR", 0, tp), f"ALL stocks, target {lab_tp}", ndays))
    # ---- B) end-of-day reversal
    rows = []
    for r in recs:
        M = r["M"]; i0 = np.searchsorted(M, 15 * 60)
        if 0 < i0 < len(M): rows.append((r["date"], r["sym"], r["C"][i0 - 1] / r["pc"] - 1, r))
    E = pd.DataFrame(rows, columns=["date", "sym", "ret", "r"])
    L += ["", "B) End-of-day reversal: at 15:00 fade the top/bottom 10% movers vs previous close, exit 15:25"]
    for name, sgn_of in (("short top decile + long bottom decile", None), ("short top decile only", -1), ("long bottom decile only", 1)):
        for tp in (None, 1.0):
            out = []
            for d, g in E.groupby("date"):
                n = max(3, len(g) // 10); g = g.sort_values("ret")
                legs = []
                if sgn_of in (None, 1): legs += [(x, +1) for x in g.r.iloc[:n]]
                if sgn_of in (None, -1): legs += [(x, -1) for x in g.r.iloc[-n:]]
                for r, sg in legs:
                    p = eod(r, sg, tp)
                    if p is not None: out.append(dict(date=d, sym=r["sym"], pnl=p))
            tr = pd.DataFrame(out, columns=["date", "sym", "pnl"])
            L.append(summarize(tr, f"{name}, target {'none' if tp is None else '1%'}", ndays))
            tr["variant"] = f"EOD {name} tp={tp}"; trades.append(tr)
    L += ["", "How to read: need net > 0 in BOTH halves and |dayT| > 2 before trusting a line. 16 ORB variants were tried on one ~20-session sample,",
          "so the best-looking line is partly luck. Entry at the range break (stop-order fill), stop checked first inside a candle, no extra slippage beyond the cost."]
    text = "\n".join(L); print(text)
    send(text, pd.concat(trades).to_csv(index=False).encode())

if __name__ == "__main__":
    main()
