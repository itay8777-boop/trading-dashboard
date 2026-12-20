"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.

SENSITIVITY TABLE for the V3 FIX (dashboard/cup_handle.py): CUP_MIN_ATR = 2.0, 3.0, 4.0 on
1m/5m/15m - pattern counts and average patterns per trading day, full history, no gap/roll
filter (matches what the live route would detect before any such filtering). This is the
table the user asked to see BEFORE continuing to the rest of the v3-fix task (re-tracing the
two examples, the uptrend check, the parity re-run, and the server restart).

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet. MNQ, ET.
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)

from dashboard.data import resample_ohlcv  # noqa: E402
from dashboard.cup_handle import detect_cup_handle  # noqa: E402

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
df1m = pd.read_parquet(SNAPSHOT)
print(f"Snapshot bars: {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

TIMEFRAMES = ["1m", "5m", "15m"]
CUP_MIN_ATR_VALUES = [2.0, 3.0, 4.0]

rows = []
for tf in TIMEFRAMES:
    bars = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    n_days = bars.index.normalize().nunique()
    print(f"\n{tf}: {len(bars):,} bars, {n_days} distinct trading days")
    for cup_min_atr in CUP_MIN_ATR_VALUES:
        t0 = time.time()
        patterns = detect_cup_handle(bars, detection_version="v3", cup_min_atr=cup_min_atr)
        elapsed = time.time() - t0
        count = len(patterns)
        avg_per_day = count / n_days if n_days else float("nan")
        rows.append(dict(timeframe=tf, cup_min_atr=cup_min_atr, patterns=count,
                          trading_days=n_days, avg_per_day=round(avg_per_day, 3)))
        print(f"  CUP_MIN_ATR={cup_min_atr}: {count:,} patterns, {avg_per_day:.3f}/day  ({elapsed:.1f}s)")

table = pd.DataFrame(rows)
print("\n" + "=" * 80)
print("SENSITIVITY TABLE (full history, no gap/roll filter)")
print("=" * 80)
print(table.to_string(index=False))
table.to_csv(ROOT / "research" / "cup_handle_v3_fix_sensitivity.csv", index=False)
print("\nSaved research/cup_handle_v3_fix_sensitivity.csv")
