"""
RESEARCH ONLY - read-only check of "BB RSI Reversal" on specific moments of the LIVE 1-minute cache.

Usage:  python research/bbr_check_examples.py --date 2026-12-03 --times 05:00 06:38 [--span 20]
  --times are ET (e.g. 12:00 Israel = 05:00 ET in winter). For each time every 1-minute bar within +-span minutes
  is evaluated and printed with each condition's margin, so a missed signal shows WHICH condition failed and BY
  HOW MUCH. Reads only a narrow window of data_cache/MNQ_1m_ext.parquet (the 4 days before --date for the
  indicator warm-up through the end of --date) via a parquet filter - nothing else is loaded, nothing is written.

The indicators and rules come from dashboard/bbr.py (the same module the chart indicator and the research use).
Reported per candidate: reversal bar time, lower 3-sigma band, ATR, RSI, body sizes, Entry A / Entry B prices,
Stop 1 / Stop 2, R for each combination.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import bbr  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

ap = argparse.ArgumentParser()
ap.add_argument("--date", required=True, help="ET date, e.g. 2026-12-03")
ap.add_argument("--times", nargs="+", required=True, help="ET times HH:MM")
ap.add_argument("--span", type=int, default=20, help="minutes before/after each time to evaluate")
ap.add_argument("--near", type=float, default=bbr.DEFAULT_NEAR_ATR)
ap.add_argument("--body", type=float, default=bbr.DEFAULT_BODY_FRAC)
ap.add_argument("--rsi", type=float, default=bbr.DEFAULT_RSI_LEVEL)
args = ap.parse_args()

day = pd.Timestamp(args.date)
lo, hi = day - pd.Timedelta(days=4), day + pd.Timedelta(days=1)
CACHE = ROOT / "data_cache" / "MNQ_1m_ext.parquet"
df = pd.read_parquet(CACHE, engine="pyarrow", filters=[("Date", ">=", lo), ("Date", "<", hi)]).sort_index()
if df.empty:
    sys.exit(f"No 1-minute data in the cache for {lo.date()} .. {day.date()} - the cache stops before this date "
             f"(the live feed must persist it first).")
print(f"cache window: {len(df):,} bars  {df.index.min()} -> {df.index.max()}  (ET)")
if df.index.max() < day + pd.Timedelta(hours=6):
    print(f"NOTE: the newest bar in the cache is {df.index.max()} - times after it cannot be checked yet.")

ind, m = bbr.compute_all(df, args.near, args.body, args.rsi, bbr.DEFAULT_RSI_WINDOW)
o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
lower, sma, atr, rsi = (ind[k].to_numpy() for k in ("lower", "sma", "atr", "rsi"))
n = len(df)
body = np.abs(c - o)
red = (c < o)


def shift(a, k):
    out = np.full(len(a), np.nan)
    out[k:] = a[:-k] if k else a
    return out


avg3 = (shift(body, 1) + shift(body, 2) + shift(body, 3)) / 3
red3 = sum(np.nan_to_num(shift(red.astype(float), k)) for k in (1, 2, 3))
dist_i = (l - lower) / atr                       # in ATR; <= NEAR_ATR means near (negative = below the band)
dist_prev = shift(dist_i, 1)
near_dist = np.fmin(dist_i, dist_prev)
rsi_min4 = np.fmin.reduce([rsi, shift(rsi, 1), shift(rsi, 2), shift(rsi, 3)])
low10 = pd.Series(l).rolling(10).min().to_numpy()
idx = df.index
TICK = bbr.TICK

for tm in args.times:
    center = pd.Timestamp(f"{args.date} {tm}")
    sel = np.flatnonzero((idx >= center - pd.Timedelta(minutes=args.span)) & (idx <= center + pd.Timedelta(minutes=args.span)))
    print("\n" + "=" * 140 + f"\nTarget {args.date} {tm} ET  (+-{args.span} min)   settings: NEAR_ATR={args.near} BODY_FRAC={args.body} "
          f"RSI<{args.rsi} (bar or 3 bars before)\n" + "=" * 140)
    if len(sel) == 0:
        print("  no 1-minute bars in the cache for this window yet.")
        continue
    rows = []
    for i in sel:
        rows.append({
            "time": idx[i].strftime("%H:%M"), "O": o[i], "H": h[i], "L": l[i], "C": c[i],
            "lower3s": lower[i], "ATR": atr[i], "dist_to_band_ATR(min bar,prev)": near_dist[i],
            "NEAR_ok": bool(m["near"][i]), "RSI": rsi[i], "RSI_min(bar..-3)": rsi_min4[i], "OS_ok": bool(m["oversold"][i]),
            "green": bool(c[i] > o[i]), "body": body[i], "avg3_body": avg3[i], "body/avg3": body[i] / avg3[i] if avg3[i] else np.nan,
            "red_of_prev3": int(red3[i]), "CANDLE_ok": bool(m["candle"][i]), "SIGNAL": bool(m["signal"][i])})
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False))
    sig = tbl[tbl["SIGNAL"]]
    if len(sig):
        print(f"\n  SIGNAL(S) DETECTED in the window: {', '.join(sig['time'])}")
        for ts in sig["time"]:
            i = [j for j in sel if idx[j].strftime("%H:%M") == ts][0]
            trig = h[i] + TICK
            s1, s2 = l[i] - TICK, low10[i] - TICK
            print(f"   reversal bar {ts}: band={lower[i]:.2f} RSI={rsi[i]:.1f} body={body[i]:.2f} avg3={avg3[i]:.2f}  "
                  f"ENTRY A (close)={c[i]:.2f}  ENTRY B (buy-stop)={trig:.2f}  STOP1={s1:.2f}  STOP2={s2:.2f}  "
                  f"R(A,S1)={c[i]-s1:.2f} R(A,S2)={c[i]-s2:.2f} R(B,S1)={trig-s1:.2f} R(B,S2)={trig-s2:.2f}")
    else:
        # best candidate = fewest failed conditions, then closest to the center time
        fails = (~tbl["NEAR_ok"]).astype(int) + (~tbl["OS_ok"]).astype(int) + (~tbl["CANDLE_ok"]).astype(int)
        tbl2 = tbl.assign(fails=fails, dist=[abs((idx[j] - center).total_seconds()) for j in sel])
        best = tbl2.sort_values(["fails", "dist"]).iloc[0]
        print(f"\n  NO signal in the window. Closest candidate: {best['time']} ({int(best['fails'])} condition(s) failing):")
        if not best["NEAR_ok"]:
            print(f"   - NEAR: low is {best['dist_to_band_ATR(min bar,prev)']:.2f} ATR from the lower 3-sigma band "
                  f"(needs <= {args.near}); i.e. {best['dist_to_band_ATR(min bar,prev)'] - args.near:.2f} ATR too far")
        if not best["OS_ok"]:
            print(f"   - OVERSOLD: lowest RSI over the bar and the 3 bars before = {best['RSI_min(bar..-3)']:.1f} "
                  f"(needs < {args.rsi}); {best['RSI_min(bar..-3)'] - args.rsi:.1f} points too high")
        if not best["CANDLE_ok"]:
            why = []
            if not best["green"]:
                why.append("bar is not green")
            if best["red_of_prev3"] < 2:
                why.append(f"only {int(best['red_of_prev3'])} of the previous 3 bars are red (needs >= 2)")
            if best["body/avg3"] > args.body:
                why.append(f"body is {best['body/avg3']:.2f} x avg of previous 3 (needs <= {args.body})")
            print("   - CANDLE: " + "; ".join(why))
