"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
SENSITIVITY TABLE for the Revision 2 cup rules (BOTTOM_ZONE, MIN_BOTTOM_BARS, MIN_LEFT,
MIN_RIGHT) - NOT a final report, NOT a decision. Per the task: "STOP and show me the table.
Do not pick values yourself." This script only measures; it does not choose or write defaults
anywhere.

Pattern counts per combo/timeframe come from calling the REAL, shared
dashboard.cup_handle.detect_cup_handle() 72 times (24 combos x 3 timeframes) - not a
reimplementation - so these numbers are guaranteed to match what the dashboard would actually
show for that combo. The "which rule blocked it" diagnostic for the 2 flagged cases is a
separate, local trace (mirrors the exact filter order in dashboard/cup_handle.py as of
Revision 2) since detect_cup_handle() itself doesn't return per-candidate rejection reasons -
used only for that diagnostic text, never for the count columns.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet, full history.
TIMEFRAMES: 1m, 5m, 15m (not 1h - not requested for this table).
GAP/ROLL EXCLUSION: same convention as research/cup_handle_detect.py (MAX_GAP=2.5h, roll dates
from data_cache/MNQ_rolls.json) - applied to every combo's pattern count.
"""
import sys
import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)

from dashboard.data import resample_ohlcv  # noqa: E402
from dashboard.cup_handle import (detect_cup_handle, atr_wilder, _detect_swings, _find_handle,  # noqa: E402
                                   K_DEFAULT, ATR_LENGTH_DEFAULT, MIN_CUP_DEPTH_ATR,
                                   RIM_MATCH_RANGE, HANDLE_DEPTH_RANGE)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
TIMEFRAMES = ["1m", "5m", "15m"]
MAX_GAP = pd.Timedelta(hours=2.5)

BOTTOM_ZONE_VALUES = [0.15, 0.25]
MIN_BOTTOM_BARS_VALUES = [2, 3]
MIN_LEFT_VALUES = [2, 3]
MIN_RIGHT_VALUES = [3, 4, 5]

CASES = [
    ("2026-11-04 04:00-04:20 ET", pd.Timestamp("2026-11-04 04:00:00"), pd.Timestamp("2026-11-04 04:20:00")),
    ("2026-11-05 00:45-01:15 ET", pd.Timestamp("2026-11-05 00:45:00"), pd.Timestamp("2026-11-05 01:15:00")),
]


def hdr(t):
    print("\n" + "=" * 130 + f"\n{t}\n" + "=" * 130)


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


def trace_case(O, H, L, C, idx, n, atr, pos, price, is_high, wstart, wend,
                bottom_zone_frac, min_bottom_bars, min_left_bars, min_right_bars):
    """Local diagnostic trace mirroring dashboard/cup_handle.py's Revision-2 filter order
    exactly, for candidates near [wstart,wend] - used ONLY to report which rule blocks the
    2 flagged cases, never for counting. Returns 'YES' or 'NO (<reason>)' for the nearest
    relevant candidate(s); if none found in range at all, returns 'NO (no A/C candidate)'."""
    high_list_positions = np.where(is_high)[0]
    best = None  # (reason_rank, reason_text) - keep the furthest-progressed candidate
    found_pass = False
    for li in high_list_positions:
        if li + 2 >= len(pos):
            continue
        a_idx, a_price = pos[li], price[li]
        a_time = idx[a_idx]
        if not (wstart - pd.Timedelta(hours=2) <= a_time <= wend):
            continue
        c_li = li + 2
        if not is_high[c_li]:
            continue
        c_idx, c_price = pos[c_li], price[c_li]
        c_time = idx[c_idx]
        if not (a_time <= wend and c_time >= wstart - pd.Timedelta(hours=1)):
            continue

        def record(rank, text):
            nonlocal best
            if best is None or rank > best[0]:
                best = (rank, text)

        if c_idx <= a_idx + 1:
            record(0, "c_idx<=a_idx+1"); continue
        b_window = L[a_idx + 1:c_idx]
        if len(b_window) == 0:
            record(0, "no b_window"); continue
        b_rel = int(np.argmin(b_window)); b_idx = a_idx + 1 + b_rel; b_price = float(b_window[b_rel])
        ab, bc = b_idx - a_idx, c_idx - b_idx
        if ab < min_left_bars or bc < min_right_bars:
            record(1, f"SPACING (A-B={ab}<{min_left_bars} or B-C={bc}<{min_right_bars})"); continue
        cup_depth = a_price - b_price
        if cup_depth <= 0:
            record(1, "cup_depth<=0"); continue
        atr_at_a = atr[a_idx]
        if np.isnan(atr_at_a) or atr_at_a <= 0:
            record(1, "atr invalid"); continue
        cup_depth_atr = cup_depth / atr_at_a
        if cup_depth_atr < MIN_CUP_DEPTH_ATR:
            record(2, f"CUP_DEPTH_ATR ({cup_depth_atr:.2f} < {MIN_CUP_DEPTH_ATR})"); continue
        bottom_zone_thresh = b_price + bottom_zone_frac * cup_depth
        bottom_bar_count = int((L[a_idx:c_idx + 1] <= bottom_zone_thresh).sum())
        if bottom_bar_count < min_bottom_bars:
            record(3, f"BOTTOM_CONFIRMATION ({bottom_bar_count}<{min_bottom_bars} bars in bottom zone)"); continue
        rim_match = (c_price - a_price) / cup_depth
        if not (RIM_MATCH_RANGE[0] <= rim_match <= RIM_MATCH_RANGE[1]):
            record(4, f"RIM_MATCH ({rim_match:.3f})"); continue
        cup_duration = c_idx - a_idx
        handle = _find_handle(c_idx, c_price, H, L, C, n, cup_duration)
        if handle is None:
            record(5, "NO_HANDLE (no valid breakout found)"); continue
        e_idx, d_idx, d_price = handle["e_idx"], handle["d_idx"], handle["d_price"]
        handle_depth_points = c_price - d_price
        handle_depth = handle_depth_points / cup_depth if handle_depth_points > 0 else None
        if handle_depth_points <= 0 or not (HANDLE_DEPTH_RANGE[0] <= handle_depth <= HANDLE_DEPTH_RANGE[1]):
            record(6, f"HANDLE_DEPTH ({handle_depth})"); continue
        found_pass = True
        record(99, f"PASSED (A={a_time} C={c_time} E={idx[e_idx]})")
    if found_pass:
        return "YES"
    if best is None:
        return "NO (no A/C candidate near this window)"
    return f"NO ({best[1]})"


all_summaries = []
rows = []

hdr("LOADING DATA + BUILDING ATR/ZIGZAG PER TIMEFRAME (shared across all 24 combos)")
df1m = pd.read_parquet(SNAPSHOT)
rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = sorted(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

tf_data = {}
for tf in TIMEFRAMES:
    r = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    O = r["Open"].to_numpy(float); H = r["High"].to_numpy(float)
    L = r["Low"].to_numpy(float); C = r["Close"].to_numpy(float)
    idx = r.index; n = len(r)
    atr = atr_wilder(r, ATR_LENGTH_DEFAULT).to_numpy(float)
    pos, price, is_high = _detect_swings(H, L, atr, K_DEFAULT)
    gaps = idx.to_series().diff()
    tf_data[tf] = dict(r=r, O=O, H=H, L=L, C=C, idx=idx, n=n, atr=atr, pos=pos, price=price,
                        is_high=is_high, gaps=gaps)
    print(f"{tf}: {n:,} bars, {int(is_high.sum())} confirmed swing highs")

combos = list(itertools.product(BOTTOM_ZONE_VALUES, MIN_BOTTOM_BARS_VALUES, MIN_LEFT_VALUES, MIN_RIGHT_VALUES))
hdr(f"RUNNING {len(combos)} COMBINATIONS x {len(TIMEFRAMES)} TIMEFRAMES = {len(combos) * len(TIMEFRAMES)} detect_cup_handle() CALLS")

for bz, mbb, ml, mr in combos:
    row = dict(BOTTOM_ZONE=bz, MIN_BOTTOM_BARS=mbb, MIN_LEFT=ml, MIN_RIGHT=mr)
    for tf in TIMEFRAMES:
        d = tf_data[tf]
        patterns = detect_cup_handle(d["r"], bottom_zone_frac=bz, min_bottom_bars=mbb,
                                      min_left_bars=ml, min_right_bars=mr)
        kept = gap_roll_filter(patterns, d["gaps"], roll_dates)
        row[f"{tf}_patterns"] = len(kept)
    for case_label, wstart, wend in CASES:
        d = tf_data["1m"]
        result = trace_case(d["O"], d["H"], d["L"], d["C"], d["idx"], d["n"], d["atr"],
                             d["pos"], d["price"], d["is_high"], wstart, wend,
                             bz, mbb, ml, mr)
        row[case_label] = result
    rows.append(row)
    print(f"  BOTTOM_ZONE={bz} MIN_BOTTOM_BARS={mbb} MIN_LEFT={ml} MIN_RIGHT={mr}  "
          f"-> 1m={row['1m_patterns']} 5m={row['5m_patterns']} 15m={row['15m_patterns']}  "
          f"case1={row[CASES[0][0]]}  case2={row[CASES[1][0]]}")

hdr("SENSITIVITY TABLE - all 24 combinations")
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(ROOT / "research" / "cup_handle_sensitivity_table.csv", index=False)
print("\nSaved research/cup_handle_sensitivity_table.csv")
print("\nDone. Frozen snapshot used:", SNAPSHOT)
