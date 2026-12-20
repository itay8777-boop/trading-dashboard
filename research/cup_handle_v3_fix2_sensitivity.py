"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.

SENSITIVITY TABLE for V3 FIX 2 (dashboard/cup_handle.py): CUP_MAX_BARS = 20, 30, 40 x
CUP_MAX_ATR = 6, 8, 10, None (disabled) on 1m, with the other V3 FIX 2 rules at their new
defaults (HANDLE_MIN_FRAC=0.20, HANDLE_MIN_RED_BARS=2, HANDLE_MAX_SINGLE_DROP=None/off - the
user explicitly chose to hold this one off, see the chat: a plain "biggest single bar's drop"
cap rejected a GOOD marked example too). For each combination: patterns/day on 1m, and
YES/NO for each of the user's 5 marked examples (2 GOOD, 3 BAD from 2026-10-27).

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet. MNQ, ET.
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)

from dashboard.cup_handle import detect_cup_handle, V3_SEARCH_MAX_BARS  # noqa: E402

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
df1m = pd.read_parquet(SNAPSHOT)
print(f"Snapshot bars: {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

n_days_1m = df1m.index.normalize().nunique()
print(f"1m: {len(df1m):,} bars, {n_days_1m} distinct trading days")

BUFFER_BEFORE = 1500
BUFFER_AFTER = V3_SEARCH_MAX_BARS + 50
idx1m = df1m.index

EXAMPLES = [
    ("GOOD 2026-10-26", pd.Timestamp("2026-10-26 06:55:00"), pd.Timestamp("2026-10-26 07:25:00")),
    ("GOOD 2026-10-20", pd.Timestamp("2026-10-20 15:20:00"), pd.Timestamp("2026-10-20 16:10:00")),
    ("BAD 08:55-09:40", pd.Timestamp("2026-10-27 08:55:00"), pd.Timestamp("2026-10-27 09:40:00")),
    ("BAD 07:15-08:20", pd.Timestamp("2026-10-27 07:15:00"), pd.Timestamp("2026-10-27 08:20:00")),
    ("BAD 06:00-06:45", pd.Timestamp("2026-10-27 06:00:00"), pd.Timestamp("2026-10-27 06:45:00")),
]


def example_hit(from_ts, to_ts, **kw):
    start_pos = max(0, int(idx1m.searchsorted(from_ts)) - BUFFER_BEFORE)
    end_pos = min(len(df1m), int(idx1m.searchsorted(to_ts, side="right")) + BUFFER_AFTER)
    chunk = df1m.iloc[start_pos:end_pos]
    pats = detect_cup_handle(chunk, detection_version="v3", **kw)
    in_view = [p for p in pats if p["a_time"] <= to_ts and p["e_time"] >= from_ts]
    return "YES" if in_view else "NO"


CUP_MAX_BARS_VALUES = [20, 30, 40]
CUP_MAX_ATR_VALUES = [6, 8, 10, None]

rows = []
for cup_max_bars in CUP_MAX_BARS_VALUES:
    for cup_max_atr in CUP_MAX_ATR_VALUES:
        t0 = time.time()
        patterns = detect_cup_handle(df1m, detection_version="v3",
                                      cup_max_bars=cup_max_bars, cup_max_atr=cup_max_atr)
        elapsed = time.time() - t0
        count = len(patterns)
        per_day = count / n_days_1m

        row = dict(cup_max_bars=cup_max_bars, cup_max_atr=("none" if cup_max_atr is None else cup_max_atr),
                    patterns=count, per_day=round(per_day, 3))
        for label, ws, we in EXAMPLES:
            row[label] = example_hit(ws, we, cup_max_bars=cup_max_bars, cup_max_atr=cup_max_atr)
        rows.append(row)
        print(f"CUP_MAX_BARS={cup_max_bars} CUP_MAX_ATR={cup_max_atr}: {count:,} patterns, "
              f"{per_day:.3f}/day  ({elapsed:.1f}s)  " +
              "  ".join(f"{l}={row[l]}" for l, _, _ in EXAMPLES))

table = pd.DataFrame(rows)
print("\n" + "=" * 140)
print("SENSITIVITY TABLE (1m, full history, no gap/roll filter)")
print("=" * 140)
print(table.to_string(index=False))
table.to_csv(ROOT / "research" / "cup_handle_v3_fix2_sensitivity.csv", index=False)
print("\nSaved research/cup_handle_v3_fix2_sensitivity.csv")
