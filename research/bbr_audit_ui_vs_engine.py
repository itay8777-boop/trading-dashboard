"""
READ-ONLY AUDIT: why does the UI show no trade at 2026-12-06 20:06 ET with NEAR_LOOKBACK = 5?
Runs dashboard.strategy.run_bb_rsi_reversal_backtest exactly as dashboard/app.py calls it for "BB RSI Reversal (built-in)"
(load_full_history(MNQ, 1m, extended_hours=True), the UI cost fields, every strategy input at its default except NEAR_LOOKBACK),
then reconstructs, bar by bar for 20:00-20:15 ET, the signal / pending buy stop / open trade / fill / stop / target / exit.
Usage: python3 research/bbr_audit_ui_vs_engine.py [near_lookback]   Writes nothing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
from dashboard import bbr  # noqa: E402
from dashboard.data import load_full_history  # noqa: E402
from dashboard.strategy import run_bb_rsi_reversal_backtest, _bbr_resolve_entries, _load_mnq_roll_dates  # noqa: E402

pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)
LB = int(sys.argv[1]) if len(sys.argv) > 1 else 5
IL = lambda ts: (pd.Timestamp(ts) + pd.Timedelta(hours=7)).strftime("%H:%M")

df = load_full_history("MNQ", "1m", extended_hours=True)
print(f"frame passed to the engine: {len(df):,} bars  {df.index.min()} -> {df.index.max()} (ET)")
KW = dict(cash=100000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True)
PARAMS = dict(near_atr=0.5, near_lookback=LB, body_frac=0.75, rsi_level=30.0, rsi_on_bar_only=False, use_prior_drop=False,
              drop_bars=20, drop_atr=4.0, entry_mode=2, entry_valid_bars=3, stop_mode=1, exit_mode=4, tp_points=30.0,
              max_hold_min=0, time_exit_min=30)
print("\nENGINE CALL:", {**KW, **PARAMS})
st = run_bb_rsi_reversal_backtest(df, **KW, **PARAMS)
tr = st["_trades"]
print(f"\nengine trades total: {len(tr)}")

t = df.index
o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
n = len(df)
tmin = t.to_numpy().astype("datetime64[m]").astype("int64")
ind = bbr.compute_indicators(df)
m = bbr.signal_masks(df, ind, 0.5, 0.75, 30.0, 3, near_lookback=LB)
roll_dates = _load_mnq_roll_dates()
roll_ts = pd.to_datetime(sorted(roll_dates))
sess = (t - pd.Timedelta(hours=18)).normalize()
roll_day = np.asarray(sess.isin(roll_ts) | t.normalize().isin(roll_ts))
lookback_ok = np.zeros(n, bool); lookback_ok[20:] = (tmin[20:] - tmin[:-20]) <= 30
fin = np.isfinite(ind["sma"].to_numpy()) & np.isfinite(ind["lower"].to_numpy()) & np.isfinite(ind["atr"].to_numpy()) & np.isfinite(ind["rsi"].to_numpy())
base_valid = lookback_ok & (np.arange(n) >= bbr.WARMUP_BARS) & ~roll_day & fin

A, B = pd.Timestamp("2026-12-06 20:00"), pd.Timestamp("2026-12-06 20:15")
win = np.flatnonzero((t >= A) & (t <= B))
sig_all = np.flatnonzero(m["signal"] & base_valid)
s2, e2, en2 = _bbr_resolve_entries(sig_all, 2, 3, o, h, c, tmin, n, bbr.TICK)
fill = {int(s): (int(e), float(p)) for s, e, p in zip(s2, e2, en2)}
trw = tr.copy()
trw["EntryTime"] = pd.to_datetime(trw["EntryTime"]); trw["ExitTime"] = pd.to_datetime(trw["ExitTime"])
rows = []
for i in win:
    is_sig_mask = bool(m["signal"][i])
    is_sig = bool(m["signal"][i] and base_valid[i])
    open_now = trw[(trw["EntryTime"] <= t[i]) & (trw["ExitTime"] >= t[i])]
    r = {"ET": f"{t[i]:%H:%M}", "IL": IL(t[i]), "signal_mask": "YES" if is_sig_mask else "no", "valid(base)": "ok" if base_valid[i] else "NOT VALID",
         "near": "Y" if m["near"][i] else "-", "oversold": "Y" if m["oversold"][i] else "-", "candle": "Y" if m["candle"][i] else "-",
         "engine_trade_open": "YES" if len(open_now) else "no"}
    if is_sig:
        trig = h[i] + bbr.TICK
        r["pending_buy_stop"] = trig
        r["valid_until"] = f"{t[min(i + 3, n - 1)]:%H:%M} ET ({IL(t[min(i + 3, n - 1)])} IL)"
        r["stop"] = l[i] - bbr.TICK
        r["target(trig+30)"] = None
        if i in fill:
            e, px = fill[i]
            r["entry_fill_bar"] = f"{t[e]:%H:%M}"; r["entry_px(raw)"] = px; r["target(trig+30)"] = px + 30.0
        else:
            r["entry_fill_bar"] = "NOT TRIGGERED in 3 bars"
    rows.append(r)
print(f"\nBAR BY BAR {A:%H:%M}-{B:%H:%M} ET, NEAR_LOOKBACK={LB}")
print(pd.DataFrame(rows).fillna("").to_string(index=False))

print("\nENGINE TRADE LIST around the time (entries 2026-12-06 18:00 .. 2026-12-07 end), times ET / Israel:")
w = trw[trw["EntryTime"] >= pd.Timestamp("2026-12-06 12:00")]
if len(w):
    show = w[["RevBarTime", "EntryTime", "EntryPrice", "ExitTime", "ExitPrice", "ExitReason", "PnL", "StopDistPts", "HoldMin"]].copy()
    for cname in ("RevBarTime", "EntryTime", "ExitTime"):
        show[cname] = [f"{pd.Timestamp(v):%m-%d %H:%M} / {IL(v)}" for v in show[cname]]
    print(show.to_string(index=False))
else:
    print("  (no engine trades)")

# what the 20:06 signal would do bar by bar, if it is a signal
i6 = int(np.flatnonzero(t == pd.Timestamp("2026-12-06 20:06"))[0])
if i6 in fill:
    e, px = fill[i6]
    stop = l[i6] - bbr.TICK
    tgt = px + 30
    print(f"\n20:06 signal: buy stop {h[i6] + bbr.TICK}, fill bar {t[e]:%H:%M} at {px}, stop {stop}, target {tgt}")
    for j in range(e, min(e + 400, n)):
        if l[j] <= stop and h[j] >= tgt and j > e:
            print("  same bar stop+target ->", t[j]); break
        if l[j] <= stop:
            print(f"  first bar with low <= stop: {t[j]:%m-%d %H:%M} ET ({IL(t[j])} IL) low {l[j]}  (gap: open {o[j]})"); break
        if j > e and h[j] >= tgt:
            print(f"  first bar with high >= target: {t[j]:%m-%d %H:%M} ET high {h[j]}"); break
    else:
        print("  neither stop nor target within the next 400 bars (trade would still be open / unresolved)")
