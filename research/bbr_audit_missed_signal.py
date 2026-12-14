"""
READ-ONLY AUDIT of one missed BB RSI Reversal signal (2026-12-06 20:00-20:12 ET = 2026-12-07 03:00-03:12 Israel).
Reads a 6-day window of data_cache/MNQ_1m_ext.parquet (indicator warm-up + the day), uses dashboard/bbr.py with the
CURRENT DEFAULTS (NEAR_ATR .5, BODY_FRAC .75, RSI_LEVEL 30, RSI window 3 bars, PRIOR_DROP off) and prints, per bar, every
number and PASS/FAIL of every condition. Also prints the engine's trades for the window ("trade open?").
Writes nothing. Usage: python3 research/bbr_audit_missed_signal.py [--json out.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import bbr  # noqa: E402
from dashboard.strategy import run_bb_rsi_reversal_backtest  # noqa: E402

pd.set_option("display.width", 320)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

T0, T1 = pd.Timestamp("2026-12-06 20:00"), pd.Timestamp("2026-12-06 20:12")
df = pd.read_parquet(ROOT / "data_cache" / "MNQ_1m_ext.parquet", engine="pyarrow",
                     filters=[("Date", ">=", pd.Timestamp("2026-12-01")), ("Date", "<", pd.Timestamp("2026-12-08"))]).sort_index()
print(f"window: {len(df)} bars  {df.index.min()} -> {df.index.max()} (ET)")
NEAR, BODY, RSIL, RW = bbr.DEFAULT_NEAR_ATR, bbr.DEFAULT_BODY_FRAC, bbr.DEFAULT_RSI_LEVEL, bbr.DEFAULT_RSI_WINDOW
ind, m = bbr.compute_all(df, NEAR, BODY, RSIL, RW)
o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
n = len(df)
t = df.index
lower, atr, rsi = (ind[k].to_numpy() for k in ("lower", "atr", "rsi"))
body = np.abs(c - o)
red = c < o


def sh(a, k, fill=np.nan):
    out = np.full(n, fill, dtype=float)
    out[k:] = a[:n - k]
    return out


avg3 = (sh(body, 1) + sh(body, 2) + sh(body, 3)) / 3
red3 = sum(np.where(np.isnan(sh(red.astype(float), k)), 0, sh(red.astype(float), k)) for k in (1, 2, 3)).astype(int)
near_bar_margin = (lower + NEAR * atr) - l          # >= 0 -> the bar's low is within NEAR_ATR*ATR of (or below) its band
st = run_bb_rsi_reversal_backtest(df, cash=100000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0,
                                  commission_per_contract=1.0, market_order=True)
tr = st["_trades"]
print("\nengine trades with entry on/after 2026-12-06 12:00 ET:")
x = tr[pd.to_datetime(tr["EntryTime"]) >= pd.Timestamp("2026-12-06 12:00")]
print(x[["RevBarTime", "EntryTime", "ExitTime", "ExitReason", "PnL"]].to_string(index=False) if len(x) else "  (none)")
open_flag = np.zeros(n, bool)
for _, r in tr.iterrows():
    open_flag |= (t >= r["EntryTime"]) & (t <= r["ExitTime"])

PF = lambda b: "PASS" if b else "FAIL"
rows = []
for i in np.flatnonzero((t >= T0) & (t <= T1)):
    dist_atr = (l[i] - lower[i]) / atr[i]
    near_i = near_bar_margin[i] >= 0
    near_prev = near_bar_margin[i - 1] >= 0
    rsi_hist = [rsi[i - k] for k in range(0, RW + 1)]
    rows.append({
        "ET": f"{t[i]:%H:%M}", "IL": f"{t[i] + pd.Timedelta(hours=7):%H:%M}",
        "open": o[i], "high": h[i], "low": l[i], "close": c[i],
        "color": "green" if c[i] > o[i] else ("red" if c[i] < o[i] else "doji"),
        "body": body[i], "avg3body": avg3[i], "limit(0.75x)": BODY * avg3[i], "red_of_prev3": int(red3[i]),
        "lower_band": lower[i], "low-band": l[i] - lower[i], "dist_ATR": dist_atr, "ATR": atr[i], "RSI": rsi[i],
        "min_RSI_bar+3prev": min(rsi_hist),
        "NEAR(bar)": PF(near_i), "NEAR(bar|prev)": PF(near_i or near_prev),
        "RSI<30(bar+3prev)": PF(min(rsi_hist) < RSIL),
        "green": PF(c[i] > o[i]), "small_body": PF(body[i] <= BODY * avg3[i]), "2of3red": PF(red3[i] >= 2),
        "CANDLE": PF(bool(m["candle"][i])), "SIGNAL": PF(bool(m["signal"][i])), "trade_open": "YES" if open_flag[i] else "no",
    })
R = pd.DataFrame(rows)
fmt = lambda v: f"{v:,.3f}" if isinstance(v, float) else v
print("\n--- PRICES / CANDLE ---")
print(R[["ET", "IL", "open", "high", "low", "close", "color", "body", "avg3body", "limit(0.75x)", "red_of_prev3"]].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
print("\n--- BAND / ATR / RSI ---")
print(R[["ET", "IL", "lower_band", "low-band", "dist_ATR", "ATR", "RSI", "min_RSI_bar+3prev"]].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
print("\n--- CONDITIONS ---")
print(R[["ET", "IL", "NEAR(bar)", "NEAR(bar|prev)", "RSI<30(bar+3prev)", "green", "small_body", "2of3red", "CANDLE", "SIGNAL", "trade_open"]].to_string(index=False))
# context bars before the window (RSI/band history), compact
i0 = int(np.flatnonzero(t >= T0)[0])
print("\n--- context: the 6 bars before 20:00 (ET) ---")
for i in range(i0 - 6, i0):
    print(f"{t[i]:%m-%d %H:%M} O{o[i]:.2f} H{h[i]:.2f} L{l[i]:.2f} C{c[i]:.2f} RSI {rsi[i]:.2f} lower {lower[i]:.2f} ATR {atr[i]:.2f}")
print("\nbar spacing check (minutes between consecutive bars in window):",
      sorted(set(np.diff(t[i0 - 3:i0 + 15].to_numpy()).astype('timedelta64[m]').astype(int).tolist())))
if "--json" in sys.argv:
    R.to_json(sys.argv[sys.argv.index("--json") + 1], orient="records")
    # chart-side values for comparison (same module the /api/bbr endpoint uses)
    ch = {f"{t[i]:%H:%M}": {"rsi": float(rsi[i]), "lower": float(lower[i]), "atr": float(atr[i])} for i in range(i0, i0 + 13)}
    Path(sys.argv[sys.argv.index("--json") + 1]).with_suffix(".strategy_vals.json").write_text(json.dumps(ch))
