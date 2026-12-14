"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.

SENSITIVITY TABLE for V3 FIX 3 (dashboard/cup_handle.py): CUP_MAX_BARS = 20, 30, 40 x
CUP_MAX_ATR = 6, 8, 10, None (disabled) on 1m, now WITH FIX 1 (A must be the true peak between
A and B - corrected before every other check) and FIX 2 (HANDLE_MAX_FRAC=0.6, patterns too big
overall) applied. For each combination: patterns/day on 1m, and YES/NO for all 7 of the user's
marked examples (2 GOOD, 5 BAD - the 3 original BAD from 2026-10-27 plus the 2 new ones from
2026-11-12/13: "too big" and "wrong A").

DATA: the two 2026-10-xx examples use the FROZEN SNAPSHOT (covers through 2026-11-06); the two
2026-11-12/13 examples are AFTER that snapshot's range, so this script loads the LIVE data feed
(dashboard.data.load_full_history) instead, same mechanism app.py's /api/cup_handle route uses.
MNQ, ET.
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)

from dashboard.data import load_full_history  # noqa: E402
from dashboard.cup_handle import detect_cup_handle, V3_SEARCH_MAX_BARS  # noqa: E402

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
df_snapshot = pd.read_parquet(SNAPSHOT)
print(f"Frozen snapshot: {len(df_snapshot):,} bars, range {df_snapshot.index.min()} -> {df_snapshot.index.max()}")

print("Loading live feed (covers through today) for the 2026-11-12/13 examples...")
df_live = load_full_history("MNQ", "1m", extended_hours=True)
print(f"Live feed: {len(df_live):,} bars, range {df_live.index.min()} -> {df_live.index.max()}")

# patterns/day uses the live feed (superset of the snapshot) so the count reflects the most
# complete data available, consistent across all combos in this sweep.
n_days_1m = df_live.index.normalize().nunique()
print(f"1m: {len(df_live):,} bars, {n_days_1m} distinct trading days (live feed)")

BUFFER_BEFORE = 1500
BUFFER_AFTER = V3_SEARCH_MAX_BARS + 50

EXAMPLES = [
    ("GOOD 2026-10-26", df_snapshot, pd.Timestamp("2026-10-26 06:55:00"), pd.Timestamp("2026-10-26 07:25:00")),
    ("GOOD 2026-10-20", df_snapshot, pd.Timestamp("2026-10-20 15:20:00"), pd.Timestamp("2026-10-20 16:10:00")),
    ("BAD 08:55-09:40", df_snapshot, pd.Timestamp("2026-10-27 08:55:00"), pd.Timestamp("2026-10-27 09:40:00")),
    ("BAD 07:15-08:20", df_snapshot, pd.Timestamp("2026-10-27 07:15:00"), pd.Timestamp("2026-10-27 08:20:00")),
    ("BAD 06:00-06:45", df_snapshot, pd.Timestamp("2026-10-27 06:00:00"), pd.Timestamp("2026-10-27 06:45:00")),
    ("BAD too-big", df_live, pd.Timestamp("2026-11-12 19:15:00"), pd.Timestamp("2026-11-12 20:55:00")),
    ("BAD wrong-A", df_live, pd.Timestamp("2026-11-12 18:35:00"), pd.Timestamp("2026-11-12 19:05:00")),
]


def example_hit(df, from_ts, to_ts, **kw):
    idx = df.index
    start_pos = max(0, int(idx.searchsorted(from_ts)) - BUFFER_BEFORE)
    end_pos = min(len(df), int(idx.searchsorted(to_ts, side="right")) + BUFFER_AFTER)
    chunk = df.iloc[start_pos:end_pos]
    pats = detect_cup_handle(chunk, detection_version="v3", **kw)
    in_view = [p for p in pats if p["a_time"] <= to_ts and p["e_time"] >= from_ts]
    return "YES" if in_view else "NO"


CUP_MAX_BARS_VALUES = [20, 30, 40]
CUP_MAX_ATR_VALUES = [6, 8, 10, None]

rows = []
for cup_max_bars in CUP_MAX_BARS_VALUES:
    for cup_max_atr in CUP_MAX_ATR_VALUES:
        t0 = time.time()
        patterns = detect_cup_handle(df_live, detection_version="v3",
                                      cup_max_bars=cup_max_bars, cup_max_atr=cup_max_atr)
        elapsed = time.time() - t0
        count = len(patterns)
        per_day = count / n_days_1m

        row = dict(cup_max_bars=cup_max_bars, cup_max_atr=("none" if cup_max_atr is None else cup_max_atr),
                    patterns=count, per_day=round(per_day, 3))
        for label, df_ex, ws, we in EXAMPLES:
            row[label] = example_hit(df_ex, ws, we, cup_max_bars=cup_max_bars, cup_max_atr=cup_max_atr)
        rows.append(row)
        print(f"CUP_MAX_BARS={cup_max_bars} CUP_MAX_ATR={cup_max_atr}: {count:,} patterns, "
              f"{per_day:.3f}/day  ({elapsed:.1f}s)  " +
              "  ".join(f"{l}={row[l]}" for l, _, _, _ in EXAMPLES))

table = pd.DataFrame(rows)
print("\n" + "=" * 160)
print("SENSITIVITY TABLE (1m, full history via live feed, no gap/roll filter, FIX 1 + FIX 2 applied)")
print("=" * 160)
print(table.to_string(index=False))
table.to_csv(ROOT / "research" / "cup_handle_v3_fix3_sensitivity.csv", index=False)
print("\nSaved research/cup_handle_v3_fix3_sensitivity.csv")
