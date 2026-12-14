"""
READ-ONLY check 2 for NEAR_LOOKBACK in {2, 5, 10}: which bars become reversal signals around
  (a) 2026-12-06 20:06 / 20:07 ET (03:06 / 03:07 Israel)  - the missed signal,
  (b) 2026-12-03 05:00 ET and 06:38 ET (the user's two examples), +-20 minutes.
Live cache (2026 only), default settings otherwise. Israel = ET + 7h in December. Writes nothing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import bbr  # noqa: E402

pd.set_option("display.width", 250)
df = pd.read_parquet(ROOT / "data_cache" / "MNQ_1m_ext.parquet", engine="pyarrow",
                     filters=[("Date", ">=", pd.Timestamp("2026-11-28")), ("Date", "<", pd.Timestamp("2026-12-08"))]).sort_index()
t = df.index
l = df["Low"].to_numpy(float)
res = {}
for L in (2, 5, 10):
    ind, m = bbr.compute_all(df, near_lookback=L)
    res[L] = (ind, m)
ind0 = res[2][0]
near_bar = l <= ind0["lower"].to_numpy() + 0.5 * ind0["atr"].to_numpy()


def window(a, b, title):
    print(f"\n=== {title} ({a} - {b} ET) ===")
    idx = np.flatnonzero((t >= pd.Timestamp(a)) & (t <= pd.Timestamp(b)))
    rows = []
    for i in idx:
        r = {"ET": f"{t[i]:%m-%d %H:%M}", "IL": f"{t[i] + pd.Timedelta(hours=7):%H:%M}",
             "near_bar_itself": "Y" if near_bar[i] else "-",
             "RSI": round(float(ind0['rsi'].iloc[i]), 1)}
        for L in (2, 5, 10):
            m = res[L][1]
            r[f"NEAR L={L}"] = "Y" if m["near"][i] else "-"
        for L in (2, 5, 10):
            r[f"SIGNAL L={L}"] = "SIGNAL" if res[L][1]["signal"][i] else ""
        r["candle"] = "Y" if res[2][1]["candle"][i] else "-"
        r["oversold"] = "Y" if res[2][1]["oversold"][i] else "-"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


window("2026-12-06 19:56", "2026-12-06 20:14", "A. missed signal 20:06 / 20:07 ET")
window("2026-12-03 04:40", "2026-12-03 05:20", "B1. example 05:00 ET (12:00 Israel)")
window("2026-12-03 06:18", "2026-12-03 06:58", "B2. example 06:38 ET (13:38 Israel)")

print("\nsignal counts, whole live window 2026-11-29..12-07 (after 2000-bar warm-up is not applied: cache window only):")
for L in (2, 5, 10):
    print(f"  L={L}: {int(res[L][1]['signal'].sum())} signal bars")
