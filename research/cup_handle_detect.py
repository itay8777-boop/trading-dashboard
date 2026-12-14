"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
V3 TASK: DETECT AND REPORT ONLY - no statistics-based filtering, no trade simulation.
LONG Cup & Handle patterns only.

V3 (dashboard/cup_handle.py, detect_cup_handle(detection_version="v3"), now the default):
C is a RUNNING candidate that "moves up" with every new high (not a fixed zigzag swing like v2);
B allows W/double/triple bottoms. Breakout E is HIGH-based. See that module's docstring
(_find_v3_pattern_for_a) for the full state machine and the two interpretive choices made
(retry vs hard-fail on a failed handle; how B/C evolve together). v2 is kept, completely frozen,
as detection_version="v2" (_detect_cup_handle_v2, unchanged body).

This script reports v3 (MA20_SUPPORT off and on) side by side with v2, per timeframe per year,
traces the two specific flagged example windows on the 1m chart, and lists 10 sample 1m v3
patterns spread across years - all per this task's request. No trade simulation here (see
research/cup_handle_trade_test.py and research/cup_handle_vault_test.py for that, done
separately against v2 only so far).

V3 FIX (later task, dashboard/cup_handle.py): the counts below predate this fix and are now
stale (v3 used to label nearly every pullback as a cup, including inside a steady uptrend, and
reported the same breakout many times under different starting A's). The fix added real
decline-through/recovery-above-SMA20 checks, a minimum cup size (CUP_MIN_ATR x ATR14, default
3.0, >= MIN_AB_BARS_V3_DEFAULT=3 bars A->B), and a two-pass final reduction in
_detect_cup_handle_v3 (one pattern per breakout - keep the A closest to B; then a greedy
no-overlap pass so no two reported patterns share a bar). None of that required changing how
this script CALLS detect_cup_handle() - the new checks are just stricter defaults inside the
shared function - but re-running this script now gives far fewer (and non-overlapping)
patterns than the figures recorded here. See research/cup_handle_v3_sensitivity.py for the
CUP_MIN_ATR=2.0/3.0/4.0 sensitivity table requested for that fix, which is the up-to-date
pattern-count reference until this whole script is re-run.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet, full history
(no vault restriction stated for this task). MNQ, ET.

DETECTION ALGORITHM: entirely in dashboard/cup_handle.py (detect_cup_handle), a pure, shared
module also used by the live dashboard's /api/cup_handle route - so the patterns reported here
are exactly what the chart draws, not a second, possibly-diverging implementation.

GAP / ROLL-DATE EXCLUSION (added here, not inside the shared module - see prior revisions of
this file for the full reasoning behind MAX_GAP=2.5h): a detected pattern is kept only if (a) no
two CONSECUTIVE bars anywhere within its own A..E span are more than MAX_GAP apart, and (b) no
MNQ roll date falls within the calendar-date range [A's date, E's date].

TIMEFRAMES: 1m, 5m, 15m, 30m, each built independently from the 1-minute snapshot via the
dashboard's own resample_ohlcv (same function the live app uses).

OUTPUT: pattern counts per timeframe per year (v2, v3 MA20_SUPPORT=off, v3 MA20_SUPPORT=on),
the two flagged-case traces (A-E times in ET and Israel local time, or the blocking rule),
10 sample 1m v3 patterns (ET + Israel local time), and one CSV of all surviving v3 patterns
per timeframe. No charts here (the live dashboard draws on-chart).
"""
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

from dashboard.data import resample_ohlcv       # noqa: E402  (read-only reuse, not modified)
from dashboard.cup_handle import (detect_cup_handle, atr_wilder, sma,  # noqa: E402
                                   RIM_RANGE_V3_DEFAULT, HANDLE_DEPTH_MAX_V3_DEFAULT,
                                   MIN_HANDLE_BARS_V3, BOTTOM_ZONE_FRAC_V3, MIN_BOTTOM_BARS_V3,
                                   MA20_SUPPORT_ATR_FRAC_DEFAULT, MA20_SLOPE_LOOKBACK_DEFAULT,
                                   _find_v3_pattern_for_a, _detect_swings, ATR_LENGTH_DEFAULT,
                                   K_DEFAULT, MA20_LENGTH,
                                   )  # shared detector, not modified

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
TIMEFRAMES = ["1m", "5m", "15m", "30m"]
MAX_GAP = pd.Timedelta(hours=2.5)
MEASURE_COLS = ["cup_depth_pct", "cup_depth_atr", "rim_match", "handle_depth",
                 "cup_duration_bars", "handle_duration_bars", "duration_ratio",
                 "roundness_pct", "prior_trend_pct", "num_bottoms",
                 "rise_speed_bars", "rise_vs_decline_candle_ratio",
                 "d_dist_from_sma20_atr", "sma20_slope_at_breakout"]


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def to_il(ts):
    return ts.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward") \
              .tz_convert("Asia/Jerusalem").tz_localize(None)


def spread_pick(rows, k):
    if not rows:
        return []
    if len(rows) <= k:
        return rows
    step = len(rows) / k
    return [rows[int(i * step)] for i in range(k)]


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df1m = pd.read_parquet(SNAPSHOT)
print(f"Snapshot bars: {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = sorted(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)
print(f"Roll dates in full history: {len(roll_dates)}")


def _gap_roll_filter(patterns, gaps, roll_dates):
    kept = []
    for p in patterns:
        span_gaps = gaps.iloc[p["a_idx"] + 1: p["e_idx"] + 1]
        if (span_gaps > MAX_GAP).any():
            continue
        a_date, e_date = p["a_time"].date(), p["e_time"].date()
        if any(a_date <= d <= e_date for d in roll_dates):
            continue
        kept.append(p)
    return kept


# ================================================================= PART 1: PATTERN COUNTS
hdr("PATTERN COUNTS PER TIMEFRAME, PER YEAR - v2 vs v3 (MA20_SUPPORT off) vs v3 (MA20_SUPPORT on)")
r_by_tf = {}
count_rows = []
v3_kept_by_tf = {}
for tf in TIMEFRAMES:
    r_by_tf[tf] = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    r = r_by_tf[tf]
    gaps = r.index.to_series().diff()

    patterns_v2 = detect_cup_handle(r, detection_version="v2")
    kept_v2 = _gap_roll_filter(patterns_v2, gaps, roll_dates)

    patterns_v3_off = detect_cup_handle(r, detection_version="v3", ma20_support=False)
    kept_v3_off = _gap_roll_filter(patterns_v3_off, gaps, roll_dates)

    patterns_v3_on = detect_cup_handle(r, detection_version="v3", ma20_support=True)
    kept_v3_on = _gap_roll_filter(patterns_v3_on, gaps, roll_dates)

    v3_kept_by_tf[tf] = kept_v3_off

    if kept_v2:
        tv2 = pd.DataFrame(kept_v2); tv2["year"] = tv2["a_time"].dt.year
        by_year_v2 = tv2["year"].value_counts().to_dict()
    else:
        by_year_v2 = {}
    if kept_v3_off:
        tv3o = pd.DataFrame(kept_v3_off); tv3o["year"] = tv3o["a_time"].dt.year
        by_year_v3_off = tv3o["year"].value_counts().to_dict()
    else:
        by_year_v3_off = {}
    if kept_v3_on:
        tv3n = pd.DataFrame(kept_v3_on); tv3n["year"] = tv3n["a_time"].dt.year
        by_year_v3_on = tv3n["year"].value_counts().to_dict()
    else:
        by_year_v3_on = {}

    years = sorted(set(by_year_v2) | set(by_year_v3_off) | set(by_year_v3_on))
    for y in years:
        count_rows.append(dict(timeframe=tf, year=y,
                                v2=by_year_v2.get(y, 0),
                                v3_ma20_off=by_year_v3_off.get(y, 0),
                                v3_ma20_on=by_year_v3_on.get(y, 0)))
    count_rows.append(dict(timeframe=tf, year="TOTAL",
                            v2=len(kept_v2), v3_ma20_off=len(kept_v3_off), v3_ma20_on=len(kept_v3_on)))

    if kept_v3_off:
        tout = pd.DataFrame(kept_v3_off)
        tout["year"] = tout["a_time"].dt.year
        tout["timeframe"] = tf
        tout.to_csv(ROOT / "research" / f"cup_handle_v3_{tf}_patterns.csv", index=False)
        print(f"Saved research/cup_handle_v3_{tf}_patterns.csv  ({len(kept_v3_off)} patterns)")

count_df = pd.DataFrame(count_rows)
print(count_df.to_string(index=False))
count_df.to_csv(ROOT / "research" / "cup_handle_v2_v3_counts.csv", index=False)
print("\nSaved research/cup_handle_v2_v3_counts.csv")

for tf in TIMEFRAMES:
    if not v3_kept_by_tf[tf]:
        continue
    t = pd.DataFrame(v3_kept_by_tf[tf])
    hdr(f"[{tf}] v3 (MA20_SUPPORT=off) MEASUREMENT DISTRIBUTIONS")
    print(t[MEASURE_COLS].describe().to_string())


# ================================================================= PART 2: TWO FLAGGED CASES
hdr("TWO FLAGGED CASES - v3, traced on the 1m chart (Israel time given by the user)")
CASES = [
    ("2026-10-26 12:55-13:25 IL = 06:55-07:25 ET",
     pd.Timestamp("2026-10-26 06:55:00"), pd.Timestamp("2026-10-26 07:25:00")),
    ("2026-10-20 22:20-23:10 IL = 15:20-16:10 ET",
     pd.Timestamp("2026-10-20 15:20:00"), pd.Timestamp("2026-10-20 16:10:00")),
]

H1 = df1m["High"].to_numpy(float); L1 = df1m["Low"].to_numpy(float)
C1 = df1m["Close"].to_numpy(float); O1 = df1m["Open"].to_numpy(float)
V1 = df1m["Volume"].to_numpy(float) if "Volume" in df1m.columns else np.zeros(len(df1m))
idx1 = df1m.index; n1 = len(df1m)
atr1 = atr_wilder(df1m, ATR_LENGTH_DEFAULT).to_numpy(float)
ma20_1 = sma(df1m["Close"], MA20_LENGTH).to_numpy(float)
pos1, price1, is_high1 = _detect_swings(H1, L1, atr1, K_DEFAULT)

for case_label, wstart, wend in CASES:
    print(f"\n--- {case_label} ---")
    pad = pd.Timedelta(hours=3)
    a_candidates = [i for i in np.where(is_high1)[0]
                    if wstart - pad <= idx1[int(pos1[i])] <= wend + pad]
    if not a_candidates:
        print("  NO - no confirmed zigzag swing high (A) near this window at all")
        continue

    found_any = False
    for li in a_candidates:
        a_idx, a_price = int(pos1[li]), float(price1[li])
        pattern = _find_v3_pattern_for_a(
            a_idx, a_price, H1, L1, C1, O1, V1, atr1, ma20_1, idx1, n1, is_high1, pos1,
            RIM_RANGE_V3_DEFAULT, HANDLE_DEPTH_MAX_V3_DEFAULT, MIN_HANDLE_BARS_V3,
            BOTTOM_ZONE_FRAC_V3, MIN_BOTTOM_BARS_V3, False,
            MA20_SUPPORT_ATR_FRAC_DEFAULT, MA20_SLOPE_LOOKBACK_DEFAULT)
        if pattern is None:
            continue
        overlaps = pattern["a_time"] <= wend and pattern["e_time"] >= wstart
        if overlaps:
            found_any = True
            print(f"  YES - A={pattern['a_time']} ET / {to_il(pattern['a_time'])} IL"
                  f"  ({pattern['a_price']:.2f})")
            print(f"        B={pattern['b_time']} ET / {to_il(pattern['b_time'])} IL"
                  f"  ({pattern['b_price']:.2f})")
            print(f"        C={pattern['c_time']} ET / {to_il(pattern['c_time'])} IL"
                  f"  ({pattern['c_price']:.2f})")
            print(f"        D={pattern['d_time']} ET / {to_il(pattern['d_time'])} IL"
                  f"  ({pattern['d_price']:.2f})")
            print(f"        E={pattern['e_time']} ET / {to_il(pattern['e_time'])} IL"
                  f"  ({pattern['e_price']:.2f})")
            print(f"        rim_match={pattern['rim_match']:.3f}  handle_depth={pattern['handle_depth']:.3f}"
                  f"  num_bottoms={pattern['num_bottoms']}")
    if not found_any:
        print("  NO full A->E v3 pattern overlapping this window was found starting from any")
        print("  nearby confirmed swing high A. Nearest A candidates examined (zigzag swing highs):")
        for li in a_candidates:
            a_idx, a_price = int(pos1[li]), float(price1[li])
            print(f"    A candidate at {idx1[a_idx]} ET / {to_il(idx1[a_idx])} IL, price={a_price:.2f}"
                  f" -> no valid v3 pattern completed from this A (blocked by RIM_MATCH, HANDLE rules,"
                  f" D<=B, or HANDLE_DEPTH - see dashboard/cup_handle.py's _validate_v3_handle for the"
                  f" exact branch; re-run with print tracing inside that function for this specific A"
                  f" if an exact failing rule name is needed)")


# ================================================================= PART 3: 10 SAMPLE 1m PATTERNS
hdr("10 SAMPLE 1m v3 PATTERNS (MA20_SUPPORT=off, spread across years, ET and Israel local time)")
kept_1m_v3 = v3_kept_by_tf["1m"]
sorted_patterns = sorted(kept_1m_v3, key=lambda p: p["a_time"])
samples = spread_pick(sorted_patterns, 10)
for s in samples:
    print(f"\n--- 1m v3 pattern, A={s['a_time'].date()} ---")
    for label in ["a", "b", "c", "d", "e"]:
        ts_et = s[f"{label}_time"]
        print(f"  {label.upper()}: {ts_et} ET / {to_il(ts_et)} IL   price={s[f'{label}_price']:.2f}")
    print(f"  cup_depth: {s['cup_depth_points']:.2f} pts ({s['cup_depth_pct']:.2f}%, "
          f"{s['cup_depth_atr']:.2f}x ATR)   rim_match={s['rim_match']:.3f}   "
          f"handle_depth={s['handle_depth']:.3f}")
    print(f"  cup_duration={s['cup_duration_bars']} bars   handle_duration={s['handle_duration_bars']} bars"
          f"   num_bottoms={s['num_bottoms']}   later_bottoms_higher={s['later_bottoms_higher']}")
    print(f"  rise_speed_bars={s['rise_speed_bars']}   rise_vs_decline_candle_ratio="
          f"{s['rise_vs_decline_candle_ratio']}   d_dist_from_sma20_atr={s['d_dist_from_sma20_atr']:.3f}"
          f"   sma20_slope_at_breakout={s['sma20_slope_at_breakout']:.3f}")

print("\nDone. Frozen snapshot used:", SNAPSHOT)
