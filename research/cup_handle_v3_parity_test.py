"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.

PARITY TEST for the windowed live /api/cup_handle route (dashboard/app.py): proves that
running V3 on a bounded chunk around the requested [from, to] range (buffer_before=
_CUP_HANDLE_V3_BUFFER_BEFORE_BARS=1500 bars, buffer_after=_CUP_HANDLE_V3_BUFFER_AFTER_BARS=
cup_handle.V3_SEARCH_MAX_BARS+50=350 bars - see app.py's comment above those constants for
why) returns EXACTLY the same patterns, inside the requested range, as running V3 on the
FULL unfiltered 1m history. No gap/roll exclusion here (unlike cup_handle_detect.py) - the
live route doesn't apply one either, so this is an apples-to-apples comparison with what
the dashboard actually serves.

Also checks the boundary case: splitting one window into two adjacent sub-windows (each
computed independently through the SAME windowing logic as the live route) and merging by
e_time (the dashboard's own dedup key, assets/indicators.js: mergeCupHandlePatterns) must
reproduce the single-window result exactly - no pattern lost or duplicated at the seam.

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

BUFFER_BEFORE = 1500
BUFFER_AFTER = V3_SEARCH_MAX_BARS + 50

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
df1m = pd.read_parquet(SNAPSHOT)
print(f"Snapshot bars: {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")


def key_of(p):
    return (p["a_time"], p["b_time"], p["c_time"], p["d_time"], p["e_time"])


def in_view(patterns, from_ts, to_ts):
    return [p for p in patterns if p["a_time"] <= to_ts and p["e_time"] >= from_ts]


def windowed_patterns(bars, from_ts, to_ts, buffer_before=BUFFER_BEFORE, buffer_after=BUFFER_AFTER):
    """Exactly mirrors dashboard/app.py's api_cup_handle windowing for detection_version='v3'."""
    idx = bars.index
    start_pos = max(0, int(idx.searchsorted(from_ts)) - buffer_before)
    end_pos = min(len(bars), int(idx.searchsorted(to_ts, side="right")) + buffer_after)
    chunk = bars.iloc[start_pos:end_pos]
    if chunk.empty:
        return [], chunk
    t0 = time.time()
    patterns = detect_cup_handle(chunk, detection_version="v3")
    elapsed = time.time() - t0
    return in_view(patterns, from_ts, to_ts), chunk, elapsed


print("\n" + "=" * 110)
print("STEP 1: full-history V3 (RAW, no gap/roll filter) - ground truth. This is the one slow call.")
print("=" * 110)
t0 = time.time()
full_patterns = detect_cup_handle(df1m, detection_version="v3")
print(f"Full-history 1m v3: {len(full_patterns):,} patterns, took {time.time()-t0:.1f}s")

WINDOWS = [
    ("2020-03-16 window (COVID volatility, 2020)", pd.Timestamp("2020-03-16 09:00:00"), pd.Timestamp("2020-03-16 16:00:00")),
    ("2022-06-10 window (2022)", pd.Timestamp("2022-06-10 09:00:00"), pd.Timestamp("2022-06-10 16:00:00")),
    ("2025-09-05 window (2025)", pd.Timestamp("2025-09-05 09:00:00"), pd.Timestamp("2025-09-05 16:00:00")),
]

print("\n" + "=" * 110)
print(f"STEP 2: PARITY TEST per window (buffer_before={BUFFER_BEFORE}, buffer_after={BUFFER_AFTER})")
print("=" * 110)
all_ok = True
chunk_times = []
for label, wstart, wend in WINDOWS:
    ref = in_view(full_patterns, wstart, wend)
    win, chunk, elapsed = windowed_patterns(df1m, wstart, wend)
    chunk_times.append(elapsed)
    ref_keys = set(key_of(p) for p in ref)
    win_keys = set(key_of(p) for p in win)
    missing = ref_keys - win_keys
    extra = win_keys - ref_keys
    status = "MATCH" if not missing and not extra else "MISMATCH"
    if status == "MISMATCH":
        all_ok = False
    print(f"\n--- {label} ---")
    print(f"  chunk: {len(chunk):,} bars ({chunk.index[0]} -> {chunk.index[-1]})  computed in {elapsed:.2f}s")
    print(f"  full-history patterns in range: {len(ref)}   windowed patterns in range: {len(win)}   [{status}]")
    if missing:
        print(f"  MISSING from windowed ({len(missing)}):")
        for k in sorted(missing):
            print("   ", k)
    if extra:
        print(f"  EXTRA in windowed, not in full-history ({len(extra)}):")
        for k in sorted(extra):
            print("   ", k)

print("\n" + "=" * 110)
print("STEP 3: BOUNDARY-MERGE TEST (split one window into two adjacent halves, merge by e_time)")
print("=" * 110)
label, wstart, wend = WINDOWS[1]
wmid = wstart + (wend - wstart) / 2
print(f"Window: {label}  split at {wmid}")

single, _, _ = windowed_patterns(df1m, wstart, wend)
left, _, _ = windowed_patterns(df1m, wstart, wmid)
right, _, _ = windowed_patterns(df1m, wmid, wend)

merged_map = {}
for p in left:
    merged_map[p["e_time"]] = p
for p in right:
    merged_map[p["e_time"]] = p
merged = list(merged_map.values())

single_keys = set(key_of(p) for p in single)
merged_keys = set(key_of(p) for p in merged)
missing = single_keys - merged_keys
extra = merged_keys - single_keys
dup_check = len(merged) == len(merged_map)  # merged_map already dedups by e_time; sanity only
print(f"single-window: {len(single)} patterns   two-halves-merged: {len(merged)} patterns")
print(f"missing at boundary: {len(missing)}   extra/duplicated at boundary: {len(extra)}")
if missing:
    for k in sorted(missing):
        print("  MISSING:", k)
if extra:
    for k in sorted(extra):
        print("  EXTRA:", k)
boundary_ok = not missing and not extra

print("\n" + "=" * 110)
print("SUMMARY")
print("=" * 110)
print(f"Per-window parity: {'ALL MATCH' if all_ok else 'MISMATCH FOUND - increase buffer'}")
print(f"Boundary merge: {'OK' if boundary_ok else 'MISMATCH FOUND'}")
print(f"Chunk compute times (buffer_before={BUFFER_BEFORE}, buffer_after={BUFFER_AFTER}): "
      f"{[f'{t:.2f}s' for t in chunk_times]}  (avg {sum(chunk_times)/len(chunk_times):.2f}s)")
print(f"Buffer used: before={BUFFER_BEFORE} bars, after={BUFFER_AFTER} bars "
      f"(V3_SEARCH_MAX_BARS={V3_SEARCH_MAX_BARS})")
