"""
READ-ONLY check (live cache, 2026 only - never the 2024-2025 vault range beyond what the UI already shows):
all BB RSI Reversal signals of 2026-12-03 (ET day, 18:00-ET session start excluded) with their fate under the new default
rules, plus the strategy's trades of the window. Window = 4 days before .. end of 2026-12-03 (indicator warm-up).
Times printed in ET and Israel (ET + 7h in this period).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import bbr  # noqa: E402
from dashboard.strategy import _bbr_resolve_entries, run_bb_rsi_reversal_backtest  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
DAY = pd.Timestamp("2026-12-03")
df = pd.read_parquet(ROOT / "data_cache" / "MNQ_1m_ext.parquet", engine="pyarrow",
                     filters=[("Date", ">=", DAY - pd.Timedelta(days=5)), ("Date", "<", DAY + pd.Timedelta(days=1))]).sort_index()
print("window:", len(df), "bars", df.index.min(), "->", df.index.max(), "(ET)")
IL = lambda ts: (pd.Timestamp(ts) + pd.Timedelta(hours=7)).strftime("%H:%M")  # Dec: ET+7 = Israel
ET = lambda ts: pd.Timestamp(ts).strftime("%H:%M")

st = run_bb_rsi_reversal_backtest(df, cash=100000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0,
                                  commission_per_contract=1.0, market_order=True)
tr = st["_trades"]
tr = tr[pd.to_datetime(tr["EntryTime"]) >= DAY - pd.Timedelta(hours=6)]
print("\nENGINE TRADES in window with entry on/after 2026-12-02 18:00 ET (new defaults):")
cols = ["RevBarTime", "EntryTime", "EntryPrice", "ExitTime", "ExitPrice", "ExitReason", "PnL", "RSI", "BandValue", "DistBandATR", "StopDistPts", "HoldMin"]
x = tr[cols].copy()
for c in ("RevBarTime", "EntryTime", "ExitTime"):
    x[c + "_ET/IL"] = [f"{pd.Timestamp(v):%m-%d} {ET(v)}/{IL(v)}" for v in x[c]]
print(x.drop(columns=["RevBarTime", "EntryTime", "ExitTime"]).to_string(index=False))

ind, m = bbr.compute_all(df, 0.5, 0.75, 30.0, bbr.DEFAULT_RSI_WINDOW)
o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
t = df.index
tmin = t.to_numpy().astype("datetime64[m]").astype("int64")
sig = np.flatnonzero(m["signal"] & (t >= DAY - pd.Timedelta(hours=6)))
s_i, e_i, en_px = _bbr_resolve_entries(sig, 2, 3, o, h, c, tmin, len(df), bbr.TICK)
fills = dict(zip(s_i.tolist(), zip(e_i.tolist(), en_px.tolist())))
taken = {pd.Timestamp(v) for v in tr["RevBarTime"]}
print("\nALL SIGNALS (reversal bars) since 2026-12-02 18:00 ET:")
rows = []
for s in sig:
    f = fills.get(int(s))
    status = "TRADED" if t[s] in taken else ("ignored (another trade open / earlier fill)" if f else "cancelled (no break of high within 3 bars)")
    rows.append({"rev_ET/IL": f"{t[s]:%m-%d} {ET(t[s])}/{IL(t[s])}", "RSI": round(float(ind['rsi'].iloc[s]), 1),
                 "low_band": round(float(ind['lower'].iloc[s]), 2), "rev_high": h[s], "rev_low": l[s], "trigger": h[s] + bbr.TICK,
                 "stop_1": l[s] - bbr.TICK, "fill_bar_ET/IL": (f"{ET(t[f[0]])}/{IL(t[f[0]])}" if f else "-"),
                 "fill_px": (f[1] if f else None), "status": status})
print(pd.DataFrame(rows).to_string(index=False))
