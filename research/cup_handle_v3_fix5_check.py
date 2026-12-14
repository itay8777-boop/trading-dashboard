"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.

SHORT CHECK for V3 FIX 5 (dashboard/cup_handle.py's new live defaults: QUIET_BEFORE_BREAKOUT and
HANDLE_CONVERGE now OFF, HANDLE_LOW_EARLY stays OFF, HANDLE_MAX_BARS=12, CUP_MAX_BARS=40,
CUP_MAX_ATR=None). Reports:
1. YES/NO for all 15 GOOD and 5 BAD examples with these exact new defaults (plus which rule
   blocks any failing GOOD).
2. Patterns/day on 1m, 5m, 15m with these defaults.
3. The same with CUP_MAX_BARS=30 for comparison.
4. How many of the 15 GOOD would pass with MA20_SUPPORT ON (report only - not turned on).

DATA: live feed (dashboard.data.load_full_history). MNQ, ET.
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 200)

from dashboard.data import load_full_history, resample_ohlcv  # noqa: E402
from dashboard.cup_handle import detect_cup_handle, V3_SEARCH_MAX_BARS  # noqa: E402

print("Loading live feed...")
df1m = load_full_history("MNQ", "1m", extended_hours=True)
print(f"Live feed: {len(df1m):,} bars, range {df1m.index.min()} -> {df1m.index.max()}")

idx = df1m.index
BUFFER_BEFORE = 1500
BUFFER_AFTER = V3_SEARCH_MAX_BARS + 50

GOOD = [
    ("G1", pd.Timestamp("2026-10-26 06:55:00"), pd.Timestamp("2026-10-26 07:25:00")),
    ("G2", pd.Timestamp("2026-10-20 15:20:00"), pd.Timestamp("2026-10-20 16:10:00")),
    ("G3", pd.Timestamp("2026-11-10 14:55:00"), pd.Timestamp("2026-11-10 15:22:00")),
    ("G4", pd.Timestamp("2026-11-11 02:30:00"), pd.Timestamp("2026-11-11 02:56:00")),
    ("G5", pd.Timestamp("2026-11-10 05:58:00"), pd.Timestamp("2026-11-10 06:22:00")),
    ("G6", pd.Timestamp("2026-11-09 23:06:00"), pd.Timestamp("2026-11-09 23:28:00")),
    ("G7", pd.Timestamp("2026-11-09 13:22:00"), pd.Timestamp("2026-11-09 13:48:00")),
    ("G8", pd.Timestamp("2026-11-09 09:58:00"), pd.Timestamp("2026-11-09 10:31:00")),
    ("G9", pd.Timestamp("2026-11-06 05:05:00"), pd.Timestamp("2026-11-06 05:37:00")),
    ("G10", pd.Timestamp("2026-11-06 05:54:00"), pd.Timestamp("2026-11-06 06:23:00")),
    ("G11", pd.Timestamp("2026-11-06 03:05:00"), pd.Timestamp("2026-11-06 03:21:00")),
    ("G12", pd.Timestamp("2026-11-06 03:25:00"), pd.Timestamp("2026-11-06 04:01:00")),
    ("G13", pd.Timestamp("2026-11-04 03:21:00"), pd.Timestamp("2026-11-04 03:40:00")),
    ("G14", pd.Timestamp("2026-11-04 02:12:00"), pd.Timestamp("2026-11-04 02:40:00")),
    ("G15", pd.Timestamp("2026-11-03 04:22:00"), pd.Timestamp("2026-11-03 04:46:00")),
]
BAD = [
    ("B1", pd.Timestamp("2026-10-27 08:55:00"), pd.Timestamp("2026-10-27 09:40:00")),
    ("B2", pd.Timestamp("2026-10-27 07:15:00"), pd.Timestamp("2026-10-27 08:20:00")),
    ("B3", pd.Timestamp("2026-10-27 06:00:00"), pd.Timestamp("2026-10-27 06:45:00")),
    ("B4", pd.Timestamp("2026-11-12 19:15:00"), pd.Timestamp("2026-11-12 20:55:00")),
    ("B5", pd.Timestamp("2026-11-10 23:05:00"), pd.Timestamp("2026-11-11 00:35:00")),
]

ABLATION_RULES = [
    "cup_max_bars", "cup_max_atr", "handle_max_bars", "quiet_before_breakout",
    "handle_converge", "handle_low_early", "handle_min_frac", "handle_max_frac",
    "handle_min_red_bars", "cup_min_atr",
]
ABLATION_OFF_VALUE = {
    "cup_max_bars": None, "cup_max_atr": None, "handle_max_bars": None,
    "quiet_before_breakout": False, "handle_converge": False, "handle_low_early": False,
    "handle_min_frac": 0.0, "handle_max_frac": 1.0, "handle_min_red_bars": 0, "cup_min_atr": 0.0,
}


def window_hit(from_ts, to_ts, **kw):
    start_pos = max(0, int(idx.searchsorted(from_ts)) - BUFFER_BEFORE)
    end_pos = min(len(df1m), int(idx.searchsorted(to_ts, side="right")) + BUFFER_AFTER)
    chunk = df1m.iloc[start_pos:end_pos]
    pats = detect_cup_handle(chunk, detection_version="v3", **kw)
    in_view = [p for p in pats if p["a_time"] <= to_ts and p["e_time"] >= from_ts]
    return len(in_view) > 0


def blocking_rules(from_ts, to_ts, base_kwargs):
    culprits = []
    for rule in ABLATION_RULES:
        kw = dict(base_kwargs)
        kw[rule] = ABLATION_OFF_VALUE[rule]
        if window_hit(from_ts, to_ts, **kw):
            culprits.append(rule)
    return culprits if culprits else ["needs >1 rule disabled together"]


def run_examples(label, base_kwargs):
    print(f"\n--- {label}: {base_kwargs} ---")
    good_yes = 0
    for ex_label, ws, we in GOOD:
        hit = window_hit(ws, we, **base_kwargs)
        tag = "YES" if hit else "NO"
        if hit:
            good_yes += 1
        line = f"  {ex_label}: {tag}"
        if not hit:
            line += f"   blocked by: {','.join(blocking_rules(ws, we, base_kwargs))}"
        print(line)
    bad_no = 0
    for ex_label, ws, we in BAD:
        hit = window_hit(ws, we, **base_kwargs)
        tag = "YES" if hit else "NO"
        if not hit:
            bad_no += 1
        print(f"  {ex_label}: {tag}")
    print(f"  SUMMARY: GOOD={good_yes}/15  BAD_NO={bad_no}/5")
    return good_yes, bad_no


# ===================================================== 1. new defaults check
NEW_DEFAULTS = dict(cup_max_bars=40, cup_max_atr=None, handle_max_bars=12,
                     quiet_before_breakout=False, handle_converge=False, handle_low_early=False)
run_examples("NEW DEFAULTS (CUP_MAX_BARS=40, CUP_MAX_ATR=none, QUIET=off, CONVERGE=off, LOW_EARLY=off)",
             NEW_DEFAULTS)

# ===================================================== 2. patterns/day on 1m/5m/15m
print("\n" + "=" * 100)
print("PATTERNS/DAY WITH NEW DEFAULTS - 1m, 5m, 15m")
print("=" * 100)
for tf in ["1m", "5m", "15m"]:
    bars = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    n_days = bars.index.normalize().nunique()
    t0 = time.time()
    patterns = detect_cup_handle(bars, detection_version="v3", **NEW_DEFAULTS)
    elapsed = time.time() - t0
    count = len(patterns)
    print(f"{tf}: {count:,} patterns, {n_days} days, {count/n_days:.3f}/day  ({elapsed:.1f}s)")

# ===================================================== 3. CUP_MAX_BARS=30 comparison
COMPARE_30 = dict(NEW_DEFAULTS, cup_max_bars=30)
run_examples("COMPARISON: CUP_MAX_BARS=30 (else same as new defaults)", COMPARE_30)
print("\n" + "=" * 100)
print("PATTERNS/DAY WITH CUP_MAX_BARS=30 - 1m, 5m, 15m")
print("=" * 100)
for tf in ["1m", "5m", "15m"]:
    bars = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    n_days = bars.index.normalize().nunique()
    t0 = time.time()
    patterns = detect_cup_handle(bars, detection_version="v3", **COMPARE_30)
    elapsed = time.time() - t0
    count = len(patterns)
    print(f"{tf}: {count:,} patterns, {n_days} days, {count/n_days:.3f}/day  ({elapsed:.1f}s)")

# ===================================================== 4. MA20_SUPPORT=ON report only
print("\n" + "=" * 100)
print("REPORT ONLY: how many of the 15 GOOD pass with MA20_SUPPORT=ON (new defaults otherwise)")
print("=" * 100)
MA20_ON = dict(NEW_DEFAULTS, ma20_support=True)
good_yes_ma20 = 0
for ex_label, ws, we in GOOD:
    hit = window_hit(ws, we, **MA20_ON)
    if hit:
        good_yes_ma20 += 1
    print(f"  {ex_label}: {'YES' if hit else 'NO'}")
print(f"  SUMMARY: {good_yes_ma20}/15 GOOD would pass with MA20_SUPPORT=ON")

print("\nDone.")
