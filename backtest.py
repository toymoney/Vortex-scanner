"""Backtest S1 + S2 on the last ~30 days of Upstox 1-min data (resampled to 10m), then report to Telegram.
Signals are generated with permissive settings and every filter feature is recorded, so any filter
combination can be evaluated afterwards without re-running the simulation."""
import os, re, io, sys, requests, numpy as np, pandas as pd
os.environ["TEST_MODE"] = "1"                       # bypass staleness / market-hours checks inside check()
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
import scanner as sc

BT_DAYS = int(os.getenv("BT_DAYS", "30"))           # Upstox 1-minute history is limited to about one month
WINDOW = 185                                        # candles passed to check(), similar to the live scan

# permissive settings: record everything, filter afterwards
sc.VORTEX_ZONE, sc.VOL_MULT, sc.MIN_RR = 99, 0, 0
sc.MOM_TOP, sc.DONCH_T, sc.S2_DONCH, sc.S2_VMAX, sc.S2_ON = 1, 0, 0, 99, True

def fetch_1m(key):
    to = sc.now().date(); frm = to - timedelta(days=BT_DAYS)
    r = requests.get(f"https://api.upstox.com/v2/historical-candle/{key}/1minute/{to}/{frm}", headers=sc.HDR, timeout=60).json()
    rows = r.get("data", {}).get("candles", [])
    df = pd.DataFrame(rows, columns=["t","o","h","l","c","v","oi"])
    if df.empty: return df
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(sc.IST).dt.tz_localize(None)
    df = df.drop_duplicates("t").set_index("t").sort_index()
    return df.resample("10min", origin="start_day", offset="9h15min").agg(
        {"o":"first","h":"max","l":"min","c":"last","v":"sum"}).dropna()

def fetch_daily(key):
    to = sc.now().date(); frm = to - timedelta(days=520)
    r = requests.get(f"https://api.upstox.com/v2/historical-candle/{key}/day/{to}/{frm}", headers=sc.HDR, timeout=60).json()
    c = r.get("data", {}).get("candles", [])
    return pd.Series([x[4] for x in c], index=pd.to_datetime([x[0][:10] for x in c])).sort_index()

def mom_by_date(daily, dates):
    """percentile rank of the 12m-skip-1m return, as of each backtest date (0 = best)."""
    out = {}
    for d in dates:
        vals = {}
        for sym, s in daily.items():
            i = s.index.searchsorted(pd.Timestamp(d))
            if i >= 253: vals[sym] = s.iloc[i-22] / s.iloc[i-253] - 1
        ranked = sorted(vals, key=vals.get, reverse=True)
        out[d] = {s: k / max(1, len(ranked) - 1) for k, s in enumerate(ranked)}
    return out

def fwd(h, l, c, k, e, px, n=6):
    """forward move after candle k (e = last candle index of that session): 1h (n candles) and to session end, in % of px"""
    out = {}
    for tag, stop_ in (("1h", min(k + n, e)), ("eod", e)):
        if stop_ <= k: return None
        hi, lo, last = h[k+1:stop_+1].max(), l[k+1:stop_+1].min(), c[stop_]
        out[tag] = ((hi - px) / px * 100, (px - lo) / px * 100, (last - px) / px * 100)   # up, down, close-to-close
    return out

def simulate(sym, df, eval_dates, mom):
    rows, base = [], []
    h, l, c, dts = df.h.values, df.l.values, df.c.values, df.index.date
    day_end = np.zeros(len(df), dtype=int)
    for k in range(len(df) - 1, -1, -1):
        day_end[k] = k if (k == len(df) - 1 or dts[k + 1] != dts[k]) else day_end[k + 1]
    ends = (df.index + timedelta(minutes=10))
    for k in range(60, len(df)):
        d = dts[k]
        if d not in eval_dates: continue
        f = fwd(h, l, c, k, day_end[k], c[k])
        if f:   # baseline: every candle, both directions
            base.append((sym, d, ends[k].hour, f["1h"][0], f["1h"][1], f["1h"][2], f["eod"][0], f["eod"][1], f["eod"][2]))
        w = df.iloc[max(0, k - WINDOW + 1):k + 1]
        sc.MOM = mom.get(d, {})
        res = sc.check(w, sym)
        if not res: continue
        vp, vm = sc.vortex(w)
        avg = w.v.iloc[-22:-2].mean()
        for side, last, px, info, tag in res:
            m = re.search(r"SL ([\d.]+) \| TGT ([\d.]+)", info); stop, tgt = float(m[1]), float(m[2])
            risk = abs(px - stop); rr = abs(tgt - px) / risk
            # walk forward inside the same session
            out, pnl = "E", None
            for j in range(k + 1, len(df)):
                if dts[j] != d: break
                if side == "BUY":
                    hit_s, hit_t = l[j] <= stop, h[j] >= tgt
                else:
                    hit_s, hit_t = h[j] >= stop, l[j] <= tgt
                if hit_s: out, pnl = "S", -1.0; break      # stop first if both touch in one candle (conservative)
                if hit_t: out, pnl = "T", rr; break
            if out == "E":
                j_end = [j for j in range(k + 1, len(df)) if dts[j] == d]
                pnl = 0.0 if not j_end else ((c[j_end[-1]] - px) if side == "BUY" else (px - c[j_end[-1]])) / risk
            p10, p20 = w.iloc[-12:-2], w.iloc[-22:-2]
            up = side == "BUY"
            f = fwd(h, l, c, k, day_end[k], px) or {"1h": (np.nan,)*3, "eod": (np.nan,)*3}
            sg = 1 if up else -1
            rows.append(dict(date=d, time=(last + timedelta(minutes=10)).strftime("%H:%M"), sym=sym, tag=tag[:2], side=side,
                px=round(px, 2), stop=stop, target=tgt, rr=round(rr, 2), vol=round(w.v.iloc[-1] / avg, 2) if avg else np.nan,
                mom=mom.get(d, {}).get(sym, np.nan), vz=abs(vp.iloc[-2] - 1),
                lvl=(vp.iloc[-1] if up else vm.iloc[-1]),
                dn10=bool(px > p10.h.max() if up else px < p10.l.min()), dn20=bool(px > p20.h.max() if up else px < p20.l.min()),
                outcome=out, R=round(pnl, 2),
                mfe1h=round(f["1h"][0 if up else 1], 3), ret1h=round(sg * f["1h"][2], 3),
                mfe_eod=round(f["eod"][0 if up else 1], 3), ret_eod=round(sg * f["eod"][2], 3)))
    return rows, base

def apply(df, vz=.25, vol=1.2, rr=.8, mom=.4, dn=10, s2v=1.0):
    m = (df.rr >= rr) & (df.vol >= vol)
    if mom < 1:
        m &= ((df.side == "BUY") & (df.mom <= mom)) | ((df.side == "SELL") & (df.mom >= 1 - mom))
    s1 = (df.tag == "S1") & (df.vz <= vz)
    if dn == 10: s1 &= df.dn10
    if dn == 20: s1 &= df.dn20
    s2 = (df.tag == "S2") & (df.lvl <= s2v)
    return df[m & (s1 | s2)]

def stats(d, ndays):
    if d.empty: return "0 alerts"
    return f"{len(d)} alerts ({len(d)/ndays:.1f}/day) | target {100*(d.outcome=='T').mean():.0f}% stop {100*(d.outcome=='S').mean():.0f}% | avg {d.R.mean():+.2f}R"

def report(sig, ndays):
    L = [f"BACKTEST {sig.date.min()} to {sig.date.max()} | {ndays} sessions | {sig.sym.nunique()} stocks hit raw signals",
         f"raw signals (trend+pivot only): {len(sig)}", ""]
    presets = {"CURRENT": {}, "STRICT (old)": dict(vz=.15, vol=1.5, rr=1.0, mom=.3, dn=20),
               "LOOSE": dict(vz=.35, vol=1.0, rr=.5, mom=.5, dn=0), "NO FILTERS": dict(vz=9, vol=0, rr=0, mom=1, dn=0)}
    for name, kw in presets.items():
        d = apply(sig, **kw)
        L.append(f"{name}: {stats(d, ndays)}")
        for t in ("S1", "S2"):
            L.append(f"   {t}: {stats(d[d.tag == t], ndays)}")
    L += ["", "Remove ONE filter from CURRENT (shows which filters help):"]
    for label, kw in (("volume", dict(vol=0)), ("reward:risk", dict(rr=0)), ("momentum", dict(mom=1)), ("donchian", dict(dn=0)), ("vortex zone", dict(vz=9))):
        L.append(f"  without {label}: {stats(apply(sig, **kw), ndays)}")
    cur_d = apply(sig)
    if not cur_d.empty:
        per = cur_d.groupby("date").size().reindex(sorted(sig.date.unique()), fill_value=0)
        L += ["", f"CURRENT alerts per day: min {per.min()}, median {int(per.median())}, max {per.max()}, days with zero {int((per==0).sum())}/{len(per)}"]
    L += ["", "Notes: entry at signal-candle close, exit at target / stop / session end; stop+target in one candle counts as stop; no brokerage or slippage. Small samples are noisy."]
    return "\n".join(L)

def move_report(sig, base):
    """Do signals find bigger movers than random candles of the same stocks, same side, same hour of day?"""
    sig = sig.copy(); sig["hh"] = sig.time.str[:2].astype(int)
    bm = {}
    for side in ("BUY", "SELL"):
        g = base.groupby("hh").mean(numeric_only=True)
        sgn = 1 if side == "BUY" else -1
        bm[side] = pd.DataFrame({"mfe1h": g.up1h if side == "BUY" else g.dn1h, "ret1h": sgn * g.ret1h,
                                 "mfe_eod": g.up_eod if side == "BUY" else g.dn_eod, "ret_eod": sgn * g.ret_eod})
    def row(name, d):
        if d.empty: return f"{name}: 0 alerts"
        ref = pd.concat([bm[s].loc[d[d.side == s].hh] for s in ("BUY", "SELL") if (d.side == s).any()])
        ex = d.ret1h.mean() - ref.ret1h.mean(); se = d.ret1h.std() / np.sqrt(len(d)) if len(d) > 1 else np.nan
        big = (d.mfe_eod >= 2).mean() * 100; big0 = (ref.mfe_eod >= 2).mean() * 100
        return (f"{name}: n={len(d)} | 1h best-move {d.mfe1h.mean():.2f}% vs random {ref.mfe1h.mean():.2f}% | "
                f"1h net {d.ret1h.mean():+.3f}% vs random {ref.ret1h.mean():+.3f}% (edge {ex:+.3f}%, t={ex/se if se else float('nan'):.1f}) | "
                f"avg best-move to close {d.mfe_eod.mean():.2f}% vs {ref.mfe_eod.mean():.2f}%")
    L = ["MOVE-SIZE TEST (aligned with trade direction, vs random candles, same side + hour of day)",
         f"random baseline candles: {len(base)}"]
    cur = apply(sig).copy(); cur["hh"] = cur.time.str[:2].astype(int)
    for name, d in (("ALL raw S1", sig[sig.tag == "S1"]), ("ALL raw S2", sig[sig.tag == "S2"]),
                    ("CURRENT S1", cur[cur.tag == "S1"]), ("CURRENT S2", cur[cur.tag == "S2"]), ("CURRENT all", cur),
                    ("vol>=2x raw", sig[sig.vol >= 2]), ("vol>=4x raw", sig[sig.vol >= 4])):
        L.append(row(name, d))
    L.append("Reading it: edge is signal minus random in % per 1h; |t| below 2 means not distinguishable from chance.")
    return "\n".join(L)

def send(text, csv_bytes=None):
    for i in range(0, len(text), 3900):
        requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendMessage", data={"chat_id": sc.TG_CHAT, "text": text[i:i+3900]}, timeout=30)
    if csv_bytes:
        requests.post(f"https://api.telegram.org/bot{sc.TG_TOK}/sendDocument", data={"chat_id": sc.TG_CHAT},
                      files={"document": ("backtest_signals.csv", csv_bytes)}, timeout=60)

def main():
    symbols = [s.strip().upper() for s in open("symbols.txt") if s.strip() and not s.startswith("#")]
    keys, missing = sc.load_keys(symbols)
    with ThreadPoolExecutor(8) as ex:
        m10 = dict(zip(keys, ex.map(fetch_1m, keys.values())))
        dl = dict(zip(keys, ex.map(fetch_daily, keys.values())))
    m10 = {k: v for k, v in m10.items() if len(v) > 100}
    all_dates = sorted({d for v in m10.values() for d in v.index.date})
    eval_dates = set(all_dates[2:])                              # first 2 sessions are warm-up (DEMA, previous-day pivot)
    mom = mom_by_date(dl, eval_dates)
    rows, base = [], []
    for sym, df in m10.items():
        try:
            r, b = simulate(sym, df, eval_dates, mom); rows += r; base += b
        except Exception as e: print("sim ERR", sym, e)
    base = pd.DataFrame(base, columns=["sym","date","hh","up1h","dn1h","ret1h","up_eod","dn_eod","ret_eod"])
    if not rows:
        send("BACKTEST: no raw signals in the window."); return
    sig = pd.DataFrame(rows)
    text = report(sig, len(eval_dates)) + "\n\n" + move_report(sig, base)
    print(text)
    send(text, sig.to_csv(index=False).encode())

if __name__ == "__main__":
    main()
