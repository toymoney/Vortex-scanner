import os, time, gzip, json, io, sys, requests, pandas as pd
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor

IST = ZoneInfo("Asia/Kolkata")
TOKEN = os.environ["UPSTOX_TOKEN"]
TG_TOK, TG_CHAT = os.environ["TG_TOKEN"], os.environ["TG_CHAT"]
HDR = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}
VORTEX_N = 5
VORTEX_ZONE = float(os.getenv("VORTEX_ZONE", "0.25"))  # S1 cross must happen at 1.0 +/- zone (was 0.15)
TEST = os.getenv("TEST_MODE") == "1"                   # ignore market hours / freshness

def now(): return datetime.now(IST).replace(tzinfo=None)

def load_keys(symbols):
    raw = requests.get("https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz", timeout=60).content
    data = json.loads(gzip.decompress(raw))
    m = {d["trading_symbol"]: d["instrument_key"] for d in data if d.get("segment") == "NSE_EQ" and d.get("instrument_type") == "EQ"}
    return {s: m[s] for s in symbols if s in m}, [s for s in symbols if s not in m]

def candles_10m(key):
    to, frm = now().date(), now().date() - timedelta(days=6)
    rows = []
    for url in (f"https://api.upstox.com/v2/historical-candle/{key}/1minute/{to}/{frm}",
                f"https://api.upstox.com/v2/historical-candle/intraday/{key}/1minute"):
        r = requests.get(url, headers=HDR, timeout=30).json()
        rows += r.get("data", {}).get("candles", [])
    df = pd.DataFrame(rows, columns=["t","o","h","l","c","v","oi"])
    if df.empty: return df
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    df = df.drop_duplicates("t").set_index("t").sort_index()
    df = df.resample("10min", origin="start_day", offset="9h15min").agg(
        {"o":"first","h":"max","l":"min","c":"last","v":"sum"}).dropna()
    # keep only closed candles
    return df[df.index + timedelta(minutes=10) <= now()] if not TEST else df

def vortex(df, n=VORTEX_N):
    vmp = (df.h - df.l.shift()).abs(); vmm = (df.l - df.h.shift()).abs()
    tr = pd.concat([df.h-df.l, (df.h-df.c.shift()).abs(), (df.l-df.c.shift()).abs()], axis=1).max(axis=1)
    return vmp.rolling(n).sum()/tr.rolling(n).sum(), vmm.rolling(n).sum()/tr.rolling(n).sum()

def dema(s, n):
    e = s.ewm(span=n, adjust=False).mean()
    return 2*e - e.ewm(span=n, adjust=False).mean()

VOL_MULT = float(os.getenv("VOL_MULT", "1.2"))   # confirmation-candle volume vs 20-candle avg   (was 1.5)
MIN_RR   = float(os.getenv("MIN_RR", "0.8"))     # min reward:risk                                  (was 1.0)
SIDES    = os.getenv("SIDES", "BUY,SELL").split(",")
MOM_TOP  = float(os.getenv("MOM_TOP", "0.4"))    # sec 3.1: BUY only top x% / SELL only bottom x%   (was 0.3; 1 = off)
DONCH_T  = int(os.getenv("DONCHIAN_T", "10"))    # sec 3.15 channel length, 10m candles             (was 20; 0 = off)
S2_ON    = os.getenv("S2_ENABLED", "1") == "1"   # strategy 2: DEMA cross first, Vortex cross on next candle below 1
S2_VMAX  = float(os.getenv("S2_VMAX", "1.0"))    # rising vortex line must be <= this at the cross
S2_DONCH = int(os.getenv("S2_DONCHIAN", "0"))    # S2 catches breakouts from consolidation, so channel off by default
MOM = {}                                         # symbol -> percentile rank, 0 = best performer

def _daily_mom(item):
    sym, key = item
    try:
        to, frm = now().date(), now().date() - timedelta(days=430)
        r = requests.get(f"https://api.upstox.com/v2/historical-candle/{key}/day/{to}/{frm}", headers=HDR, timeout=30).json()
        c = pd.Series({x[0]: x[4] for x in r["data"]["candles"]}).sort_index()
        if len(c) < 253: return sym, None
        return sym, c.iloc[-22] / c.iloc[-253] - 1      # P(S)/P(S+T) - 1, T=12m, skip S=1m (paper eq. 267)
    except Exception as e:
        print("mom ERR", sym, e); return sym, None

def momentum_ranks(keys):
    with ThreadPoolExecutor(8) as ex:
        vals = {k: v for k, v in ex.map(_daily_mom, keys.items()) if v is not None}
    ranked = sorted(vals, key=vals.get, reverse=True)
    return {s: i / max(1, len(ranked) - 1) for i, s in enumerate(ranked)}

def pivots(df):
    d = df.index.normalize()
    prev = df[d < d[-1]]
    if prev.empty: return None
    p = prev[prev.index.normalize() == prev.index.normalize()[-1]]
    H, L, C = p.h.max(), p.l.min(), p.c.iloc[-1]
    c = (H + L + C) / 3
    return c, 2*c - L, 2*c - H          # pivot, resistance R, support S  (paper eq. 325-327)


def quality(df, side, px, sym, d35, donch):
    """Shared quality filters. Returns info string or None."""
    n, n1 = -2, -1
    pr = MOM.get(sym)
    if MOM_TOP < 1 and MOM:
        if pr is None or (side == "BUY" and pr > MOM_TOP) or (side == "SELL" and pr < 1 - MOM_TOP): return None
    if donch:
        prior = df.iloc[-(donch + 2):-2]
        if side == "BUY" and not px > prior.h.max(): return None
        if side == "SELL" and not px < prior.l.min(): return None
    pv = pivots(df)
    if not pv: return None
    C, R, S = pv
    avg = df.v.iloc[-22:-2].mean()
    if df.v.iloc[n1] < VOL_MULT * avg: return None
    if side == "BUY":
        stop = min(df.l.iloc[n], df.l.iloc[n1]); target = R
        if not (px > d35.iloc[n1] and px > C and target > px > stop): return None
        rr = (target - px) / (px - stop)
    else:
        stop = max(df.h.iloc[n], df.h.iloc[n1]); target = S
        if not (px < d35.iloc[n1] and px < C and target < px < stop): return None
        rr = (px - target) / (stop - px)
    if rr < MIN_RR: return None
    return f"SL {stop:.2f} | TGT {target:.2f} | RR {rr:.1f} | vol x{df.v.iloc[n1]/avg:.1f}" + \
           (f" | mom top {min(pr, 1-pr)*100:.0f}% {'winners' if pr<=.5 else 'losers'}" if pr is not None else "")

def check(df, sym=None):
    """Returns a list of (side, candle, price, info, strategy_tag)."""
    if len(df) < 60: return []
    vp, vm = vortex(df); d10, d35 = dema(df.c, 10), dema(df.c, 35)
    last = df.index[-1]
    if not TEST and (now() - (last + timedelta(minutes=10))) > timedelta(minutes=9): return []  # stale
    n, n1 = -2, -1
    px = df.c.iloc[n1]
    out = []
    v_up   = lambda i: vp.iloc[i-1] <= vm.iloc[i-1] and vp.iloc[i] > vm.iloc[i]
    v_down = lambda i: vp.iloc[i-1] >= vm.iloc[i-1] and vp.iloc[i] < vm.iloc[i]
    m_up   = lambda i: d10.iloc[i-1] <= d35.iloc[i-1] and d10.iloc[i] > d35.iloc[i]
    m_down = lambda i: d10.iloc[i-1] >= d35.iloc[i-1] and d10.iloc[i] < d35.iloc[i]
    # S1: Vortex cross near 1.0 on candle N, DEMA cross on candle N+1
    near = abs(vp.iloc[n] - 1) <= VORTEX_ZONE
    s1 = "BUY" if (v_up(n) and near and m_up(n1)) else "SELL" if (v_down(n) and near and m_down(n1)) else None
    # S2: DEMA cross on candle N, Vortex cross on candle N+1 with the rising vortex line below 1
    s2 = None
    if S2_ON:
        if m_up(n) and v_up(n1) and vp.iloc[n1] <= S2_VMAX: s2 = "BUY"
        elif m_down(n) and v_down(n1) and vm.iloc[n1] <= S2_VMAX: s2 = "SELL"
    for side, tag, donch in ((s1, "S1 Vortex>DEMA", DONCH_T), (s2, "S2 DEMA>Vortex<1", S2_DONCH)):
        if side and side in SIDES:
            info = quality(df, side, px, sym, d35, donch)
            if info: out.append((side, last, px, info, tag))
    return out

def tg(msg):
    requests.post(f"https://api.telegram.org/bot{TG_TOK}/sendMessage", data={"chat_id": TG_CHAT, "text": msg}, timeout=30)

def scan(item):
    sym, key = item
    try:
        res = check(candles_10m(key), sym)
        return [(sym, *r) for r in res]
    except Exception as e:
        print("ERR", sym, e); return None

def next_close(t):
    open_ = t.replace(hour=9, minute=15, second=0, microsecond=0)
    if t < open_: return open_ + timedelta(minutes=10)
    return open_ + timedelta(minutes=10 * (int((t - open_).total_seconds() // 600) + 1))

def scan_once(keys, seen):
    with ThreadPoolExecutor(8) as ex:
        hits = [h for r in ex.map(scan, keys.items()) if r for h in r]
    sent = 0
    for sym, side, last, px, info, tag in hits:
        if (sym, side, last, tag) in seen: continue
        seen.add((sym, side, last, tag)); sent += 1
        tg(f"{'🟢' if side=='BUY' else '🔴'} {side} {sym} @ {px:.2f}\n{tag} | 10m | candle {last:%H:%M}\n{info}")
    return sent

if __name__ == "__main__":
    symbols = [s.strip().upper() for s in open("symbols.txt") if s.strip() and not s.startswith("#")]
    keys, missing = load_keys(symbols)
    if missing: print("not found:", missing)
    if MOM_TOP < 1:
        MOM.update(momentum_ranks(keys)); print("momentum ranked:", len(MOM))
        if not MOM: print("WARNING: momentum data unavailable, filter skipped")
    until = os.getenv("LOOP_UNTIL")          # e.g. "12:30" IST -> run continuously until then
    seen, total, scans = set(), 0, 0
    if not until:                            # single scan (manual / test)
        t = now()
        if not TEST and (t.weekday() > 4 or not (datetime(t.year,t.month,t.day,9,25) <= t <= datetime(t.year,t.month,t.day,15,40))):
            print("market closed"); sys.exit()
        print("signals sent:", scan_once(keys, seen)); sys.exit()
    h, m = map(int, until.split(":"))
    if os.getenv("NOTIFY_START") == "1": tg(f"✅ Vortex scanner started ({len(keys)} stocks)")
    while True:
        t = now()
        stop = t.replace(hour=h, minute=m, second=0, microsecond=0)
        nxt = next_close(t)
        if nxt >= stop or t.weekday() > 4: break
        time.sleep(max(0, (nxt + timedelta(seconds=25) - now()).total_seconds()))
        try:
            total += scan_once(keys, seen); scans += 1
            print(f"{now():%H:%M} scan {scans} done, total signals {total}", flush=True)
        except Exception as e:
            print("scan error", e, flush=True)
    if os.getenv("NOTIFY_END") == "1": tg(f"📊 Session done: {scans} scans, {total} signals")
