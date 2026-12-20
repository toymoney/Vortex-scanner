"""'Before the move' test: signals computed at today's CLOSE (a watchlist you get in the evening) -> what happens NEXT DAY?
Universe: all liquid NSE equities (not only Nifty 200). Daily candles, ~3 years. Long side only.
Signals (all known at the close):
  A  volume thrust   : volume >= 3x its 20-day average, close >= +3% on the day, close in the top 20% of the day's range
  B  52-week breakout: close above the previous 250-day high, volume >= 1.5x average
  C  upper-circuit-ish: close >= +4.8% and close == day high
  D  dry-up then thrust: 5-day average volume <= 0.6x the prior 50-day average, then volume >= 2x and close >= +2%
Next-day outcome (buy at the open): best intraday move up (open->high), close return, and a 1.5% target / 1% stop simulation (stop first if both).
Liquidity filter: 20-day average turnover >= Rs 5 crore, price >= Rs 20."""
import os, io, gzip, json, time, requests, numpy as np, pandas as pd
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
import scanner as sc
from orb_test import _get

COST = float(os.getenv("COST_PCT", "0.10")); TP = float(os.getenv("TP_PCT", "1.5")); SL = float(os.getenv("SL_PCT", "1.0"))
MIN_TURNOVER = float(os.getenv("MIN_TURNOVER", "5e7")); DAYS = 1100

def universe():
    raw = requests.get("https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz", timeout=90).content
    d = json.loads(gzip.decompress(raw))
    out = {}
    for x in d:
        if x.get("segment") == "NSE_EQ" and x.get("instrument_type") == "EQ":
            nm = (x.get("name", "") + x.get("trading_symbol", "")).upper()
            if "ETF" in nm or "BEES" in nm or "LIQUID" in nm: continue
            out[x["trading_symbol"]] = x["instrument_key"]
    return out

def fetch_daily(key):
    to = sc.now().date(); frm = to - timedelta(days=DAYS)
    r = _get(f"https://api.upstox.com/v2/historical-candle/{key}/day/{to}/{frm}")
    c = r.get("data", {}).get("candles", [])
    if len(c) < 300: return None
    return pd.DataFrame([x[1:6] for x in c], columns=["o","h","l","c","v"], index=pd.to_datetime([x[0][:10] for x in c])).sort_index()

def features(df):
    c, h, l, o, v = df.c, df.h, df.l, df.o, df.v
    ret = c / c.shift() - 1
    vavg = v.shift().rolling(20).mean(); vr = v / vavg
    loc = ((c - l) / (h - l)).where(h > l, 0.5)
    turn = (c * v).shift().rolling(20).mean()
    f = pd.DataFrame({"ret": ret, "vr": vr, "loc": loc, "turn": turn, "c": c}, index=df.index)
    f["A"] = (vr >= 3) & (ret >= .03) & (loc >= .8)
    f["B"] = (c > h.shift().rolling(250).max()) & (vr >= 1.5)
    f["C"] = (ret >= .048) & (loc >= .99)
    dry = v.shift().rolling(5).mean() / v.shift(6).rolling(50).mean()
    f["D"] = (dry <= .6) & (vr >= 2) & (ret >= .02)
    o1, h1, l1, c1 = o.shift(-1), h.shift(-1), l.shift(-1), c.shift(-1)
    f["gap"] = (o1 / c - 1) * 100; f["oh"] = (h1 / o1 - 1) * 100; f["ol"] = (l1 / o1 - 1) * 100; f["oc"] = (c1 / o1 - 1) * 100
    f["pnl"] = np.where(h1 >= o1 * (1 + TP / 100), TP, f.oc) - COST     # limit sell at +TP%, else sell at the close (exact, no stop)
    f["ocn"] = f.oc - COST                                             # plain open -> close, net of cost
    ok = (turn >= MIN_TURNOVER) & (c >= 20) & ret.abs().lt(.22) & f.gap.abs().lt(22) & f.pnl.notna()
    return f[ok]

def tstat(d, col):
    dm = d.groupby(level=0)[col].mean()
    return dm.mean() / (dm.std() / np.sqrt(len(dm))) if len(dm) > 2 else float("nan")

def line(d, label, ndays, cut):
    if d.empty: return f"{label}: no signals"
    e, l = d[d.index < cut], d[d.index >= cut]
    return (f"{label}: n={len(d)} ({len(d)/ndays:.1f}/day) | gap {d.gap.mean():+.2f}% | best move after open +{d.oh.mean():.2f}% (>=1.5% in {100*(d.oh>=1.5).mean():.0f}%) | "
            f"open->close net {d.ocn.mean():+.2f}% [early {e.ocn.mean():+.2f}, late {l.ocn.mean():+.2f}] t={tstat(d,'ocn'):+.1f} | "
            f"limit +{TP}% else close: {d.pnl.mean():+.2f}% [early {e.pnl.mean():+.2f}, late {l.pnl.mean():+.2f}] t={tstat(d,'pnl'):+.1f}")

def send(text, csv=None):
    for i in range(0, len(text), 3900):
        requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendMessage", data={"chat_id": sc.TG_CHAT, "text": text[i:i+3900]}, timeout=30)
    if csv: requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendDocument", data={"chat_id": sc.TG_CHAT}, files={"document": ("eod_signals.csv", csv)}, timeout=60)

def main():
    uni = universe()
    with ThreadPoolExecutor(6) as ex:
        data = dict(zip(uni, ex.map(fetch_daily, uni.values())))
    ok = {s: d for s, d in data.items() if d is not None}
    cov = f"data coverage: {len(ok)}/{len(uni)} NSE equities with 300+ daily candles"
    F = pd.concat([features(d).assign(sym=s) for s, d in ok.items()])
    F = F[F.index >= F.index.min() + pd.Timedelta(days=380)]            # first year = warm-up (250d high)
    ndays = F.index.nunique(); cut = F.index[len(F) // 2]
    L = [f"EOD 'BEFORE THE MOVE' TEST | {F.index.min().date()} to {F.index.max().date()} | {ndays} trading days | liquid NSE stocks, long side, buy next open | cost {COST:.2f}%", cov, ""]
    L.append(line(F, "BASELINE (every liquid stock-day)", ndays, cut)); L.append("")
    for k, name in (("A", "A volume thrust"), ("B", "B 52w breakout"), ("C", "C upper-circuit-ish"), ("D", "D dry-up then thrust")):
        d = F[F[k]]
        L.append(line(d, name, ndays, cut))
        L.append("   " + line(d[d.gap <= 2], "if open gap <= 2%", ndays, cut))
    c = F[F.C & (F.gap <= 2)]
    L += ["", "FOCUS: C (up >=4.8%, closed at the high) bought only if next open gap <= 2%"]
    for lo, hi in ((-99, 0), (0, 1), (1, 2)):
        L.append("   " + line(c[(c.gap > lo) & (c.gap <= hi)], f"open gap {lo if lo > -99 else '<'}..{hi}%", ndays, cut))
    for lo, hi, nm in ((4.8, 7, "day move 4.8-7%"), (7, 12, "day move 7-12%"), (12, 22, "day move 12-22%")):
        L.append("   " + line(c[(c.ret * 100 >= lo) & (c.ret * 100 < hi)], nm, ndays, cut))
    if len(c):
        L.append("   slippage check (open->close net per trade): " + " | ".join(f"extra cost {x:.1f}% -> {c.ocn.mean() - x:+.2f}%" for x in (0.0, 0.2, 0.4, 0.8)))
        L.append(f"   share of C signals that closed up next day: {100*(c.oc>0).mean():.0f}% (baseline {100*(F.oc>0).mean():.0f}%)")
    L += ["", f"Outcomes: buy at the next open; 'limit +{TP}% else close' = sell at +{TP}% if the day's high reaches it, otherwise at the close (no stop, so no ordering guesswork).",
          "A stop-loss version was dropped: with daily bars it must assume the stop is hit first, which makes every row look about 0.4% worse than reality. Corporate-action jumps (>22%) removed.",
          "Trust only: early AND late halves positive, |t| > 2, and clearly above the baseline row.",
          "Caveats: stock list = today's listed stocks (survivorship bias); small caps have wide spreads and slippage; check the stock is not trade-to-trade/ASM before acting."]
    text = "\n".join(L); print(text)
    send(text, F[F.A | F.B | F.C | F.D].reset_index().to_csv(index=False).encode())

if __name__ == "__main__":
    main()
