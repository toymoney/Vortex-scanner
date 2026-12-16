import os, gzip, json, io, sys, requests, pandas as pd
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor

IST = ZoneInfo("Asia/Kolkata")
TOKEN = os.environ["UPSTOX_TOKEN"]
TG_TOK, TG_CHAT = os.environ["TG_TOKEN"], os.environ["TG_CHAT"]
HDR = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}
VORTEX_N = 5
VORTEX_ZONE = float(os.getenv("VORTEX_ZONE", "0.15"))  # cross must happen at 1.0 +/- zone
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
        {"o":"first","h":"max","l":"min","c":"last"}).dropna()
    # keep only closed candles
    return df[df.index + timedelta(minutes=10) <= now()] if not TEST else df

def vortex(df, n=VORTEX_N):
    vmp = (df.h - df.l.shift()).abs(); vmm = (df.l - df.h.shift()).abs()
    tr = pd.concat([df.h-df.l, (df.h-df.c.shift()).abs(), (df.l-df.c.shift()).abs()], axis=1).max(axis=1)
    return vmp.rolling(n).sum()/tr.rolling(n).sum(), vmm.rolling(n).sum()/tr.rolling(n).sum()

def dema(s, n):
    e = s.ewm(span=n, adjust=False).mean()
    return 2*e - e.ewm(span=n, adjust=False).mean()

def check(df):
    if len(df) < 60: return None
    vp, vm = vortex(df); d10, d35 = dema(df.c, 10), dema(df.c, 35)
    last = df.index[-1]
    if not TEST and (now() - (last + timedelta(minutes=10))) > timedelta(minutes=9): return None  # stale
    n, n1 = -2, -1   # n = vortex cross candle, n1 = latest closed candle = DEMA cross
    near = abs(vp.iloc[n] - 1) <= VORTEX_ZONE
    if vp.iloc[n-1] <= vm.iloc[n-1] and vp.iloc[n] > vm.iloc[n] and near \
       and d10.iloc[n] <= d35.iloc[n] and d10.iloc[n1] > d35.iloc[n1]:
        return "BUY", last, df.c.iloc[n1]
    if vp.iloc[n-1] >= vm.iloc[n-1] and vp.iloc[n] < vm.iloc[n] and near \
       and d10.iloc[n] >= d35.iloc[n] and d10.iloc[n1] < d35.iloc[n1]:
        return "SELL", last, df.c.iloc[n1]

def tg(msg):
    requests.post(f"https://api.telegram.org/bot{TG_TOK}/sendMessage", data={"chat_id": TG_CHAT, "text": msg}, timeout=30)

def scan(item):
    sym, key = item
    try:
        res = check(candles_10m(key))
        return (sym, *res) if res else None
    except Exception as e:
        print("ERR", sym, e); return None

if __name__ == "__main__":
    t = now()
    if not TEST and (t.weekday() > 4 or not (datetime(t.year,t.month,t.day,9,25) <= t <= datetime(t.year,t.month,t.day,15,40))):
        print("market closed"); sys.exit()
    symbols = [s.strip().upper() for s in open("symbols.txt") if s.strip() and not s.startswith("#")]
    keys, missing = load_keys(symbols)
    if missing: print("not found:", missing)
    with ThreadPoolExecutor(8) as ex:
        hits = [h for h in ex.map(scan, keys.items()) if h]
    for sym, side, last, px in hits:
        tg(f"{'🟢' if side=='BUY' else '🔴'} {side} {sym} @ {px:.2f}\nVortex(5) cross + DEMA10/35 cross | 10m | candle {last:%H:%M}")
    print(f"scanned {len(keys)}, signals {len(hits)}")
