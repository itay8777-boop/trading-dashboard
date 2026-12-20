"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.

SENSITIVITY TABLE for V3 FIX 4 (dashboard/cup_handle.py): CUP_MAX_BARS = 20, 30, 40, none x
CUP_MAX_ATR = 8, none x HANDLE_LOW_EARLY = off, on - 16 combinations on 1m. QUIET_BEFORE_
BREAKOUT and HANDLE_CONVERGE stay ON at their stated defaults throughout (they are not part of
this sweep's dimensions, per the user's request). For each combination: patterns/day, how many
of the 15 GOOD examples are YES, how many of the 5 BAD examples are NO, and - for every GOOD
example that fails - which rule(s) are responsible, found by ablation (re-running that one
window with each candidate rule individually disabled, holding the others at the combo's
settings, and checking which single disable flips it back to YES).

DATA: live feed (dashboard.data.load_full_history) - several examples are from 2026-11-09
through 2026-11-13, after the frozen snapshot's 2026-11-06 cutoff. MNQ, ET.
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 240)

from dashboard.data import load_full_history  # noqa: E402
from dashboard.cup_handle import detect_cup_handle, V3_SEARCH_MAX_BARS  # noqa: E402

print("Loading live feed...")
df1m = load_full_history("MNQ", "1m", extended_hours=True)
print(f"Live feed: {len(df1m):,} bars, range {df1m.index.min()} -> {df1m.index.max()}")
n_days_1m = df1m.index.normalize().nunique()
print(f"1m: {n_days_1m} distinct trading days")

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
    return culprits if culprits else ["unknown (needs >1 rule disabled, or an earlier-round rule)"]


CUP_MAX_BARS_VALUES = [20, 30, 40, None]
CUP_MAX_ATR_VALUES = [8, None]
HANDLE_LOW_EARLY_VALUES = [False, True]

rows = []
for cup_max_bars in CUP_MAX_BARS_VALUES:
    for cup_max_atr in CUP_MAX_ATR_VALUES:
        for handle_low_early in HANDLE_LOW_EARLY_VALUES:
            base_kwargs = dict(cup_max_bars=cup_max_bars, cup_max_atr=cup_max_atr,
                                handle_low_early=handle_low_early)
            t0 = time.time()
            patterns = detect_cup_handle(df1m, detection_version="v3", **base_kwargs)
            elapsed = time.time() - t0
            count = len(patterns)
            per_day = count / n_days_1m

            good_results = {}
            for label, ws, we in GOOD:
                hit = window_hit(ws, we, **base_kwargs)
                good_results[label] = "YES" if hit else "NO"
                if not hit:
                    good_results[label + "_blocked_by"] = ",".join(blocking_rules(ws, we, base_kwargs))
            bad_results = {}
            for label, ws, we in BAD:
                hit = window_hit(ws, we, **base_kwargs)
                bad_results[label] = "YES" if hit else "NO"

            good_yes = sum(1 for l, _, _ in GOOD if good_results[l] == "YES")
            bad_no = sum(1 for l, _, _ in BAD if bad_results[l] == "NO")

            row = dict(cup_max_bars=("none" if cup_max_bars is None else cup_max_bars),
                       cup_max_atr=("none" if cup_max_atr is None else cup_max_atr),
                       handle_low_early=handle_low_early,
                       patterns=count, per_day=round(per_day, 3),
                       good_yes=f"{good_yes}/15", bad_no=f"{bad_no}/5")
            row.update(good_results)
            row.update(bad_results)
            rows.append(row)
            print(f"CUP_MAX_BARS={cup_max_bars} CUP_MAX_ATR={cup_max_atr} HANDLE_LOW_EARLY={handle_low_early}: "
                  f"{count:,} patterns, {per_day:.3f}/day  ({elapsed:.1f}s)  "
                  f"GOOD={good_yes}/15  BAD_NO={bad_no}/5")
            for label, _, _ in GOOD:
                if good_results[label] == "NO":
                    print(f"    {label} blocked by: {good_results[label + '_blocked_by']}")

table = pd.DataFrame(rows)
print("\n" + "=" * 200)
print("SENSITIVITY TABLE (1m, full history via live feed, no gap/roll filter, FIX 1-4 applied)")
print("=" * 200)
print(table.to_string(index=False))
table.to_csv(ROOT / "research" / "cup_handle_v3_fix4_sensitivity.csv", index=False)
print("\nSaved research/cup_handle_v3_fix4_sensitivity.csv")
