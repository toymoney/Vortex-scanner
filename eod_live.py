"""Signal C live pipeline (automatic, Telegram only).  MODE = evening | morning | track | close
 evening ~16:20 IST : scan all liquid NSE stocks -> stocks that rose >= 4.8% and CLOSED AT THE HIGH today -> tomorrow's watchlist.
 morning ~09:16 IST : read the opening price of each watchlist stock -> open gap <= 2% = candidate (gap below 0% = strongest in the backtest);
                      then (until 12:30) alert the moment a candidate reaches open +1.5%.
 track   ~12:35 IST : same target-hit alerts until 15:10, then a square-off reminder.
 close   ~15:25 IST : paper-trade result of each candidate (limit sell +1.5% if reached, else sell at close, minus 0.10% cost) + running stats.
Backtest (Jan 2025 - Dec 2026): signal C with open gap <= 2% -> next-day open->close about +0.46% net, limit variant +0.37% (t=3.2).
State files (watchlist.json, picks.json, paper_log.csv) are kept in ./state and committed by the workflow."""
import os, sys, json, time, requests, numpy as np, pandas as pd
from datetime import timedelta, datetime
from concurrent.futures import ThreadPoolExecutor
import scanner as sc
from orb_test import _get
from eod_edge_test import universe

MODE = os.getenv("MODE", "")
COST, TP = 0.10, 1.5
SL_PCT = float(os.getenv("SL_PCT", "5.0"))      # SL-M distance below the buy limit, % (from the signal CSV: tighter stops get hit by normal dips)
CHASE_PCT = float(os.getenv("CHASE_PCT", "0.3"))  # buy limit = open + this % (untested guideline)
TRACK = os.getenv("TRACK", "0") == "1"           # optional target-hit alerts + 15:10 reminder (uses many Actions minutes)

def tick(x):                                      # NSE tick size 0.05
    return round(round(x / 0.05) * 0.05, 2)
MIN_RET, MIN_LOC, MIN_TURN, MIN_PRICE, GAP_MAX = 0.048, 0.99, 5e7, 20, 2.0
STATE = "state"; os.makedirs(STATE, exist_ok=True)
WL, PK, LOG = f"{STATE}/watchlist.json", f"{STATE}/picks.json", f"{STATE}/paper_log.csv"
API = "https://api.upstox.com/v2/historical-candle"

def intraday(key):
    r = _get(f"{API}/intraday/{key}/1minute")
    m = r.get("data", {}).get("candles", [])
    if not m: return None
    df = pd.DataFrame(m, columns=["t", "o", "h", "l", "c", "v", "oi"])
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(sc.IST).dt.tz_localize(None)
    return df.sort_values("t").reset_index(drop=True)

def recent_daily(key, today):
    r = _get(f"{API}/{key}/day/{today}/{today - timedelta(days=45)}")
    c = r.get("data", {}).get("candles", [])
    if not c: return None
    df = pd.DataFrame([x[1:6] for x in c], columns=["o", "h", "l", "c", "v"], index=pd.to_datetime([x[0][:10] for x in c])).sort_index()
    if df.index[-1].date() < today:                       # today's daily candle not published yet -> build it from 1-minute data
        m = intraday(key)
        if m is not None and m.t.iloc[-1].date() == today:
            df.loc[pd.Timestamp(today)] = [m.o.iloc[0], m.h.max(), m.l.min(), m.c.iloc[-1], m.v.sum()]
    return df

def is_signal(d):
    if len(d) < 22: return None
    c, h, l, v = d.c, d.h, d.l, d.v
    ret = c.iloc[-1] / c.iloc[-2] - 1; rng = h.iloc[-1] - l.iloc[-1]
    loc = (c.iloc[-1] - l.iloc[-1]) / rng if rng > 0 else 0.5
    turn = (c * v).iloc[-21:-1].mean()
    if MIN_RET <= ret < 0.22 and loc >= MIN_LOC and turn >= MIN_TURN and c.iloc[-1] >= MIN_PRICE:
        return dict(ret=float(ret * 100), close=float(c.iloc[-1]), turn_cr=float(turn / 1e7))

def evening():
    today = sc.now().date(); uni = universe()
    with ThreadPoolExecutor(6) as ex:
        data = dict(zip(uni, ex.map(lambda k: recent_daily(k, today), uni.values())))
    fresh = {s: d for s, d in data.items() if d is not None and d.index[-1].date() == today}
    if len(fresh) < 100:
        sc.tg("EOD watchlist skipped: no fresh daily data for today (holiday or data not ready)."); return
    items = []
    for s, d in fresh.items():
        sig = is_signal(d)
        if sig: items.append(dict(sym=s, key=uni[s], **sig))
    items.sort(key=lambda x: -x["ret"])
    json.dump(dict(date=str(today), items=items), open(WL, "w"))
    if not items:
        sc.tg(f"EOD WATCHLIST {today}: no stock met signal C today ({len(fresh)} stocks scanned)."); return
    lines = [f"WATCHLIST for next session ({today}) - {len(items)} stocks (rose >= 4.8% and closed at the high). Add to your broker list:", ""]
    lines += [f"{i['sym']}: +{i['ret']:.1f}% | close {i['close']:.2f} | consider only if it opens <= {tick(i['close']*1.02):.2f} (gap <= 2%)" for i in items[:30]]
    lines += ["", "Copy-paste: " + ", ".join(i["sym"] for i in items[:30]),
              "At 09:16 I will send only the ones that pass the gap rule, with buy limit and SL-M price."]
    sc.tg("\n".join(lines))

def wait_until(h, m, sec=0):
    while True:
        t = sc.now()
        if (t.hour, t.minute, t.second) >= (h, m, sec): return
        time.sleep(10)

def build_picks(today):
    """watchlist (from last evening) + today's opening price -> (all, candidates with gap <= 2%)."""
    if not os.path.exists(WL): return [], []
    wl = json.load(open(WL))
    if datetime.fromisoformat(wl["date"]).date() >= today or not wl["items"]: return [], []
    picks = []
    for it in wl["items"]:
        m = None
        for _ in range(6):                                   # first candle may need a few seconds to appear
            m = intraday(it["key"])
            if m is not None and m.t.iloc[0].date() == today: break
            m = None; time.sleep(10)
        if m is None: continue
        op = float(m.o.iloc[0]); gap = (op / it["close"] - 1) * 100
        picks.append(dict(sym=it["sym"], key=it["key"], open=op, gap=float(gap), prev_close=it["close"], ret=it["ret"]))
    return picks, sorted([p for p in picks if p["gap"] <= GAP_MAX], key=lambda p: p["gap"])

def track(good, until, since=None, reminder=False):
    """poll every minute; one alert per stock the first time its high reaches open +TP%. until/since are (hour, minute)."""
    hit = set(); tgt = {p["sym"]: p["open"] * (1 + TP / 100) for p in good}
    while True:
        t = sc.now()
        if (t.hour, t.minute) >= until: break
        for p in good:
            if p["sym"] in hit: continue
            m = intraday(p["key"])
            if m is None: continue
            h = m[m.h >= tgt[p["sym"]]]
            if h.empty: continue
            hit.add(p["sym"]); ht = h.t.iloc[0]
            if since and (ht.hour, ht.minute) < since: continue        # the morning job already alerted this one
            sc.tg(f"TARGET HIT: {p['sym']} touched {tgt[p['sym']]:.2f} (+{TP}% over the open {p['open']:.2f}) at {ht:%H:%M}.\n"
                  f"If you are long, sell at your +{TP}% limit / now. Backtest plan: take the +{TP}% and be flat by 15:15.")
        time.sleep(60)
    if reminder:
        lines = ["SQUARE-OFF REMINDER (15:10): be flat by 15:15 with market orders on anything still open:", ""]
        for p in good:
            m = intraday(p["key"])
            if m is None: continue
            last = float(m.c.iloc[-1]); chg = (last / p["open"] - 1) * 100
            lines.append(f"{p['sym']}: last {last:.2f} ({chg:+.1f}% vs open) | " + ("target was already hit" if p["sym"] in hit else f"target {tgt[p['sym']]:.2f} not reached"))
        sc.tg("\n".join(lines))

def morning():
    today = sc.now().date()
    if not os.path.exists(WL): return
    wait_until(9, 16, 10)                                    # first 1-minute candle (09:15) is complete at 09:16:00
    picks, good = build_picks(today)
    if not picks: return                                     # holiday / no data / no watchlist
    json.dump(dict(date=str(today), items=good), open(PK, "w"))
    if not good:
        sc.tg(f"BUY LIST {today} 09:16: none - all {len(picks)} watchlist stocks opened with a gap above {GAP_MAX:g}%."); return
    lines = [f"BUY LIST {today} 09:16 - {len(good)} of {len(picks)} watchlist stocks passed (gap <= {GAP_MAX:g}%):", ""]
    for p in good:
        lim = tick(p["open"] * (1 + CHASE_PCT / 100))
        tag = "  [strongest: opened below prev close]" if p["gap"] < 0 else ""
        lines.append(f"{p['sym']}: BUY LIMIT {lim:.2f} (open {p['open']:.2f}, gap {p['gap']:+.1f}%) | SL-M trigger {tick(lim*(1-SL_PCT/100)):.2f} (-{SL_PCT:g}%) | target {tick(lim*(1+TP/100)):.2f} (+{TP}%){tag}")
    lines += ["", f"Intraday (MIS). Place the SL-M only after the buy fills and re-base it on your fill. Sell at the target or by 15:15. Size so a full stop-out costs <= 0.5-1% of your capital."]
    sc.tg("\n".join(lines))
    if good and TRACK: track(good, (12, 30))

def afternoon():
    if not TRACK: return
    today = sc.now().date()
    picks, good = build_picks(today)
    if good: track(good, (15, 10), since=(12, 30), reminder=True)

def close():
    if not os.path.exists(PK): return
    pk = json.load(open(PK)); today = sc.now().date()
    if datetime.fromisoformat(pk["date"]).date() != today or not pk["items"]: return
    rows = []
    for p in pk["items"]:
        m = intraday(p["key"])
        if m is None or m.t.iloc[0].date() != today: continue
        hi, last = float(m.h.max()), float(m.c.iloc[-1]); hit = hi >= p["open"] * (1 + TP / 100)
        ret = TP if hit else (last - p["open"]) / p["open"] * 100
        rows.append(dict(date=str(today), sym=p["sym"], gap=round(p["gap"], 2), open=p["open"], high=hi, close=last, target_hit=bool(hit), net=round(ret - COST, 3)))
    if not rows: return
    new = pd.DataFrame(rows)
    log = pd.concat([pd.read_csv(LOG), new]) if os.path.exists(LOG) else new
    log.to_csv(LOG, index=False)
    lines = [f"PAPER RESULT {today} (limit +{TP}% else close, net of {COST}%):"]
    lines += [f"{r['sym']}: gap {r['gap']:+.1f}% | {'target hit' if r['target_hit'] else f'closed {(r['close']/r['open']-1)*100:+.1f}% vs open'} | net {r['net']:+.2f}%" for r in rows]
    neg = log[log.gap < 0]
    lines += ["", f"RUNNING (all {log.date.nunique()} days): trades {len(log)} | avg net {log.net.mean():+.2f}% | winners {100*(log.net>0).mean():.0f}%"
              + (f" | gap<0 only: n={len(neg)}, avg {neg.net.mean():+.2f}%" if len(neg) else ""),
              "Backtest expectation: roughly +0.4% per trade. Judge after 30+ trades."]
    sc.tg("\n".join(lines))

if __name__ == "__main__":
    {"evening": evening, "morning": morning, "track": afternoon, "close": close}.get(MODE, lambda: print("set MODE=evening|morning|close"))()
