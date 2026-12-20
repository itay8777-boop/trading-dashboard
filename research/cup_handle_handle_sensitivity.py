"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
HANDLE sensitivity table + funnel, Phase 1 Revision 2b. Cup parameters are FIXED at the values
the user chose from the cup sensitivity table (BOTTOM_ZONE=0.25, MIN_BOTTOM_BARS=2, MIN_LEFT=2,
MIN_RIGHT=3 - already applied as dashboard/cup_handle.py's defaults). This script only measures
combinations of the HANDLE rules (plus K and RIM_MATCH, added per the follow-up request) - it
does not choose or write any defaults anywhere. "STOP and show me. Do not pick values yourself."

PERFORMANCE DESIGN (not a second implementation - reuses dashboard/cup_handle.py's actual
internal helpers, _find_cup_candidates/_evaluate_handle, added in the Revision 2b refactor
specifically to make this tractable): cup-candidate finding (A/B/C) only depends on K and
RIM_MATCH (2x2=4 variants per timeframe) and is comparatively expensive (zigzag over the full
1m history); handle evaluation (D/E + all handle rules) is cheap per candidate and is what
varies across the other 36 combinations. So cup candidates are computed ONCE per (timeframe, K,
RIM_MATCH) and reused across every handle-parameter combination - 144 total combos x 3
timeframes without 432 full from-scratch detections. Every count still comes from the exact
same shared logic the dashboard uses (same functions, not reimplemented), so results are
guaranteed consistent with what detect_cup_handle() itself would produce for that combination.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet, full history.
TIMEFRAMES: 1m, 5m, 15m. GAP/ROLL EXCLUSION: same convention as research/cup_handle_detect.py.
"""
import sys
import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 300)

from dashboard.data import resample_ohlcv  # noqa: E402
from dashboard.cup_handle import (atr_wilder, _detect_swings, _find_cup_candidates,  # noqa: E402
                                   _evaluate_handle, ATR_LENGTH_DEFAULT, MIN_CUP_DEPTH_ATR,
                                   HANDLE_DEPTH_RANGE)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
TIMEFRAMES = ["1m", "5m", "15m"]
MAX_GAP = pd.Timedelta(hours=2.5)

# Cup values the user chose (already dashboard/cup_handle.py's defaults - restated explicitly
# here so this script is self-contained and doesn't silently drift if the defaults ever change).
BOTTOM_ZONE_FRAC = 0.25
MIN_BOTTOM_BARS = 2
MIN_LEFT_BARS = 2
MIN_RIGHT_BARS = 3

# Handle (+K, +RIM_MATCH) grid for this round.
K_VALUES = [1.0, 1.5]
RIM_MATCH_VALUES = [(-0.30, 0.30), (-0.40, 0.40)]
HANDLE_MAX_DURATION_FRAC_VALUES = [0.5, 0.75, 1.0]
CONTRACTION_MAX_VALUES = [0.8, 1.0]
SINGLE_BAR_MODE_VALUES = ["range", "drop", "off"]
LOWS_HOLD_MAX_VALUES = [1, 2]

# "Current" settings for the funnel (Revision 1 behavior, unchanged until the user picks new ones).
FUNNEL_K = 1.5
FUNNEL_RIM_MATCH = (-0.30, 0.30)
FUNNEL_HANDLE_MAX_DURATION_FRAC = 0.5
FUNNEL_CONTRACTION_MAX = 0.8
FUNNEL_SINGLE_BAR_MODE = "range"
FUNNEL_LOWS_HOLD_MAX = 1

CASES = [
    ("2026-11-04 04:00-04:20 ET", pd.Timestamp("2026-11-04 04:00:00"), pd.Timestamp("2026-11-04 04:20:00")),
    ("2026-11-05 00:45-01:15 ET", pd.Timestamp("2026-11-05 00:45:00"), pd.Timestamp("2026-11-05 01:15:00")),
]


def hdr(t):
    print("\n" + "=" * 140 + f"\n{t}\n" + "=" * 140)


def dedup_by_e(patterns):
    by_e = {}
    for p in patterns:
        e = p["e_idx"]
        if e not in by_e or p["a_idx"] < by_e[e]["a_idx"]:
            by_e[e] = p
    return sorted(by_e.values(), key=lambda p: p["a_idx"])


def gap_roll_filter(patterns, gaps, roll_dates):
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


hdr("LOADING DATA")
df1m = pd.read_parquet(SNAPSHOT)
rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = sorted(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

tf_arrays = {}
for tf in TIMEFRAMES:
    r = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    O = r["Open"].to_numpy(float); H = r["High"].to_numpy(float)
    L = r["Low"].to_numpy(float); C = r["Close"].to_numpy(float)
    V = r["Volume"].to_numpy(float)
    idx = r.index; n = len(r)
    gaps = idx.to_series().diff()
    # ATR doesn't depend on K (zigzag threshold) - computed once per timeframe, not per K.
    atr = atr_wilder(r, ATR_LENGTH_DEFAULT).to_numpy(float)
    tf_arrays[tf] = dict(O=O, H=H, L=L, C=C, V=V, idx=idx, n=n, gaps=gaps, atr=atr)
    print(f"{tf}: {n:,} bars")

hdr("BUILDING ZIGZAG + CUP CANDIDATES PER (timeframe, K, RIM_MATCH) - cached, reused below")
cup_cache = {}
for tf in TIMEFRAMES:
    d = tf_arrays[tf]
    for k_val in K_VALUES:
        atr = d["atr"]
        pos, price, is_high = _detect_swings(d["H"], d["L"], atr, k_val)
        for rim_range in RIM_MATCH_VALUES:
            cands = _find_cup_candidates(
                d["H"], d["L"], d["C"], atr, pos, price, is_high, d["idx"],
                min_cup_depth_atr=MIN_CUP_DEPTH_ATR, rim_match_range=rim_range,
                bottom_zone_frac=BOTTOM_ZONE_FRAC, min_bottom_bars=MIN_BOTTOM_BARS,
                min_left_bars=MIN_LEFT_BARS, min_right_bars=MIN_RIGHT_BARS)
            cup_cache[(tf, k_val, rim_range)] = cands
            print(f"  {tf} K={k_val} RIM_MATCH={rim_range}: {len(cands):,} cup candidates (A/B/C only)")

# ======================================================================================= FUNNEL
hdr(f"FUNNEL - current handle settings (K={FUNNEL_K}, RIM_MATCH={FUNNEL_RIM_MATCH}, "
    f"DURATION_FRAC={FUNNEL_HANDLE_MAX_DURATION_FRAC}, CONTRACTION_MAX={FUNNEL_CONTRACTION_MAX}, "
    f"SINGLE_BAR_MODE={FUNNEL_SINGLE_BAR_MODE}, LOWS_HOLD_MAX={FUNNEL_LOWS_HOLD_MAX})")
funnel_rows = []
REASON_ORDER = ["NO_HANDLE", "HANDLE_DEPTH", "SINGLE_BAR", "PRECUP", "CONTRACTION", "LOWS_HOLD", "PASSED"]
for tf in TIMEFRAMES:
    d = tf_arrays[tf]
    cands = cup_cache[(tf, FUNNEL_K, FUNNEL_RIM_MATCH)]
    counts = {r: 0 for r in REASON_ORDER}
    for cand in cands:
        _p, reason = _evaluate_handle(
            cand, d["H"], d["L"], d["C"], d["O"], d["V"], d["n"], d["idx"],
            handle_depth_range=HANDLE_DEPTH_RANGE,
            handle_max_duration_frac=FUNNEL_HANDLE_MAX_DURATION_FRAC,
            single_bar_mode=FUNNEL_SINGLE_BAR_MODE, contraction_max=FUNNEL_CONTRACTION_MAX,
            lows_hold_max=FUNNEL_LOWS_HOLD_MAX)
        counts[reason] += 1
    row = dict(timeframe=tf, cup_candidates=len(cands), **counts)
    funnel_rows.append(row)

funnel_t = pd.DataFrame(funnel_rows)
print(funnel_t.to_string(index=False))
reject_cols = [r for r in REASON_ORDER if r != "PASSED"]
totals = funnel_t[reject_cols].sum().sort_values(ascending=False)
hdr("FUNNEL - total rejections by rule, summed across 1m+5m+15m (which rule rejects the most)")
print(totals.to_string())
funnel_t.to_csv(ROOT / "research" / "cup_handle_handle_funnel.csv", index=False)
print("\nSaved research/cup_handle_handle_funnel.csv")

# =================================================================================== BIG TABLE
def trace_case_handle(cands, d, wstart, wend, handle_max_duration_frac, single_bar_mode,
                       contraction_max, lows_hold_max):
    rank_of = {r: i for i, r in enumerate(REASON_ORDER)}
    best = None
    for cand in cands:
        a_time, c_time = cand["a_time"], cand["c_time"]
        if not (a_time <= wend + pd.Timedelta(hours=1) and c_time >= wstart - pd.Timedelta(hours=1)):
            continue
        pattern, reason = _evaluate_handle(
            cand, d["H"], d["L"], d["C"], d["O"], d["V"], d["n"], d["idx"],
            handle_depth_range=HANDLE_DEPTH_RANGE,
            handle_max_duration_frac=handle_max_duration_frac,
            single_bar_mode=single_bar_mode, contraction_max=contraction_max,
            lows_hold_max=lows_hold_max)
        if reason == "PASSED" and pattern["a_time"] <= wend and pattern["e_time"] >= wstart:
            return "YES"
        rank = rank_of.get(reason, -1)
        if best is None or rank > best[0]:
            best = (rank, reason)
    if best is None:
        return "NO (no cup candidate near this window for this K/RIM_MATCH)"
    return f"NO ({best[1]})"


combos = list(itertools.product(K_VALUES, RIM_MATCH_VALUES, HANDLE_MAX_DURATION_FRAC_VALUES,
                                 CONTRACTION_MAX_VALUES, SINGLE_BAR_MODE_VALUES, LOWS_HOLD_MAX_VALUES))
hdr(f"RUNNING {len(combos)} COMBINATIONS x {len(TIMEFRAMES)} TIMEFRAMES (handle evaluation only - "
    f"cup candidates reused from cache)")

rows = []
for k_val, rim_range, dur_frac, contr_max, sb_mode, lh_max in combos:
    row = dict(K=k_val, RIM_MATCH=f"+-{rim_range[1]}", HANDLE_MAX_DURATION_FRAC=dur_frac,
               CONTRACTION_MAX=contr_max, SINGLE_BAR_MODE=sb_mode, LOWS_HOLD_MAX=lh_max)
    for tf in TIMEFRAMES:
        d = tf_arrays[tf]
        cands = cup_cache[(tf, k_val, rim_range)]
        patterns = []
        for cand in cands:
            p, _reason = _evaluate_handle(
                cand, d["H"], d["L"], d["C"], d["O"], d["V"], d["n"], d["idx"],
                handle_depth_range=HANDLE_DEPTH_RANGE, handle_max_duration_frac=dur_frac,
                single_bar_mode=sb_mode, contraction_max=contr_max, lows_hold_max=lh_max)
            if p is not None:
                patterns.append(p)
        patterns = dedup_by_e(patterns)
        kept = gap_roll_filter(patterns, d["gaps"], roll_dates)
        row[f"{tf}_patterns"] = len(kept)
    for case_label, wstart, wend in CASES:
        d = tf_arrays["1m"]
        cands = cup_cache[("1m", k_val, rim_range)]
        row[case_label] = trace_case_handle(cands, d, wstart, wend, dur_frac, sb_mode, contr_max, lh_max)
    rows.append(row)

hdr("HANDLE SENSITIVITY TABLE - all combinations")
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(ROOT / "research" / "cup_handle_handle_sensitivity_table.csv", index=False)
print("\nSaved research/cup_handle_handle_sensitivity_table.csv")
print("\nDone. Frozen snapshot used:", SNAPSHOT)
