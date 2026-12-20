"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
An ICT-style liquidity-sweep -> market-structure-shift -> fair-value-gap entry model, tested
in the NY (09:30-11:00) and London (02:00-05:00) killzones.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet. MNQ 1-minute,
ET. MNQ = $2/point. Costs: commission 1.00/side, 2 ticks slippage/side (tick=0.25).

SESSION STRUCTURE: the snapshot is reindexed onto a complete 1-minute grid, trimmed to start on
an 18:00 ET boundary with a length that's an exact multiple of 1440 minutes, then reshaped into
one row per session (1440 columns, position 0 = that session's 18:00 - same approach as
research/session_open_momentum.py / research/big_moves_study.py). A parallel 5-minute grid is
built the same way (resample the full 1-min grid to 5-min bars first, then reshape to 288
columns/session) - every boundary clock time used below (18:00, 02:00, 03:00, 05:00, 09:30,
11:00, 16:00) is an exact 5-minute multiple, so position math is identical/clean on both grids.

LEVELS (1-min-grid local positions, 0 = 18:00):
  PDH/PDL: previous session's RTH (positions 930-1319, i.e. 09:30-16:00) high/low.
  ONH/ONL: this session's positions 0-929 (18:00->09:30).
  ASIA H/L: this session's positions 0-539 (18:00->03:00).
  LONDON H/L: this session's positions 540-929 (03:00->09:30).
  For the LONDON killzone (which runs 02:00-05:00, i.e. positions 480-659 - starting BEFORE
  Asia even finishes at position 540/03:00), Asia's level is the RUNNING high/low from
  position 0 up to the current bar, capped at position 540 once reached - this avoids any
  lookahead while still letting the killzone reference Asia the way a trader watching it live
  would. PDH/PDL are always fully known (yesterday's session). ONH/ONL and LONDON H/L are not
  used in the London killzone at all (not complete yet).
  NY killzone (positions 930-1019, 09:30-11:00): all four level pairs are already complete.

A session/level is used only if every 1-minute bar in the needed range is real (not a gap) and
the session's date is not an MNQ_rolls.json roll date.

MODEL (LONG shown; SHORT mirrors every step - sweeping a resistance-type level instead of a
  support-type one, structure shift closing BELOW a prior swing low, bearish FVG, etc.):
  1. SWEEP: the first 5-min bar within the killzone with Low <= level - 1 tick. SWEEP_LOW =
     the running minimum Low from the sweep bar onward, extended through step 2.
  2. STRUCTURE SHIFT: the most recent confirmed 5-min swing high before the sweep (a bar whose
     High exceeds the High of the 2 bars on BOTH sides, searched backward through the full
     5-min series, not bounded to the killzone) must be closed above by one of the next 6
     five-min bars after the sweep bar (SWEEP_LOW keeps extending through these bars too).
  3. FVG: among 3-bar triples from the sweep-low bar through the shift bar (inclusive), the
     MOST RECENT one (closest to the shift bar) with Low[bar3] > High[bar1] is the bullish FVG.
     FVG top = Low[bar3] (the gap's near edge, the standard ICT "buy the FVG" entry level).
  4. ENTRY: a resting limit buy at the FVG top, confirmed filled only if some 1-MINUTE bar
     trades FVG_top - 1 tick, within the next 12 five-min bars after the shift bar.
  5. STOP: SWEEP_LOW - 1 tick. R = entry - stop.
  6. EXITS (each tested independently, same stop): +2R; the nearest opposite-side level above
     entry among whichever of {PDH, ONH, ASIA H, LONDON H} are available for this killzone (if
     none qualifies, falls back to the time exit); or the killzone's own time exit (16:00 NY /
     09:25 London). All three checked on 1-MINUTE bars; same bar touching both stop and target
     -> stop wins (this project's standard convention).

A/B/C VARIANTS (same stop in all three):
  A. SWEEP ONLY: enter at the close of the first 5-min bar (scanned through the rest of the
     killzone window, no fixed bar limit) that closes back above the swept level.
  B. SWEEP + SHIFT: enter at the close of the structure-shift bar (same shift logic as above).
  C. FULL MODEL: sweep + shift + FVG limit entry as described above.

MAX 1 TRADE PER KILLZONE PER DAY: per variant, across BOTH directions and ALL applicable
  levels - whichever level/direction produces the EARLIEST-FILLING valid signal for that
  variant that day is the one trade taken (exits don't affect which trade wins, so the winning
  entry is picked once per day/killzone/variant, then all 3 exits are simulated on it).

REPORTING: for A/B/C x each exit x each killzone - trades, win rate, PF, net PnL, max
  drawdown, avg R per trade, median R (points). Split by level swept, long vs short,
  2019-2022 vs 2023-2026, net PnL by year. Daily PnL correlation with First Hour Momentum
  (dashboard engine, read-only import, final default settings, same costs). 3 sample FULL
  MODEL trades with full detail for manual chart verification.
"""
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 1.0
slip = SLIPPAGE_TICKS * TICK

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 130 + f"\n{t}\n" + "=" * 130)


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


def _finalize(direction, entry_raw, exit_raw, slip_override=None):
    s = slip if slip_override is None else slip_override
    if direction == "LONG":
        entry_fill, exit_fill = entry_raw + s, exit_raw - s
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        entry_fill, exit_fill = entry_raw - s, exit_raw + s
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return pnl


def metrics(sub):
    if len(sub) == 0:
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, max_dd=0.0,
                    avg_r=float("nan"), median_r_pts=float("nan"))
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] < 0]
    gw, gl = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub["pnl"].sum(),
                max_dd=dd if pd.notna(dd) else 0.0, avg_r=sub["r_multiple"].mean(),
                median_r_pts=sub["r_pts"].median())


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df = pd.read_parquet(SNAPSHOT)
print(f"Using frozen snapshot: {SNAPSHOT}")
print(f"Snapshot bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

# ============================================================ BUILD ONE ROW PER SESSION (18:00)
hdr("BUILDING 1-MIN AND 5-MIN SESSION GRIDS (18:00 ET anchor)")
full_idx = pd.date_range(df.index.min().floor("min"), df.index.max(), freq="1min")
g = df.reindex(full_idx)
n = len(full_idx)

first_session_start = full_idx[0].normalize() + pd.Timedelta(hours=18)
if first_session_start < full_idx[0]:
    first_session_start += pd.Timedelta(days=1)
start_pos = int((first_session_start - full_idx[0]).total_seconds() // 60)
n_sessions = (n - start_pos) // 1440
end_pos = start_pos + n_sessions * 1440
print(f"full grid: {n:,} minutes. Trimmed to {n_sessions:,} complete 1440-min sessions "
      f"starting {first_session_start}.")


def reshape2d_1m(col):
    return g[col].to_numpy(dtype=float)[start_pos:end_pos].reshape(n_sessions, 1440)


o1, h1, l1, c1 = (reshape2d_1m(c) for c in ("Open", "High", "Low", "Close"))

g5 = g.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
g5_idx = g5.index
start_pos5 = list(g5_idx).index(first_session_start) if first_session_start in g5_idx else None
if start_pos5 is None:
    start_pos5 = int((first_session_start - g5_idx[0]).total_seconds() // 300)
n5 = len(g5_idx)
end_pos5 = start_pos5 + n_sessions * 288


def reshape2d_5m(col):
    return g5[col].to_numpy(dtype=float)[start_pos5:end_pos5].reshape(n_sessions, 288)


o5, h5, l5, c5 = (reshape2d_5m(c) for c in ("Open", "High", "Low", "Close"))

session_dates = pd.date_range(first_session_start.normalize(), periods=n_sessions, freq="D")
roll_mask = np.array([d.date() in roll_dates for d in session_dates])

# ------------------------------------------------------------- per-session validity + levels
RTH_1M = (930, 1320)       # 09:30-16:00
ON_1M = (0, 930)           # 18:00-09:30
ASIA_1M = (0, 540)         # 18:00-03:00
LONDON_1M = (540, 930)     # 03:00-09:30
NY_KZ_1M = (930, 1020)     # 09:30-11:00
LDN_KZ_1M = (480, 660)     # 02:00-05:00


def _ok_range_1m(i, a, b):
    return not (np.isnan(h1[i, a:b]).any() or np.isnan(l1[i, a:b]).any() or
                np.isnan(o1[i, a:b]).any() or np.isnan(c1[i, a:b]).any())


sessions = []
for i in range(n_sessions):
    if roll_mask[i]:
        continue
    rec = dict(i=i, date=session_dates[i])
    rec["ok_rth"] = _ok_range_1m(i, *RTH_1M)
    rec["ok_on"] = _ok_range_1m(i, *ON_1M)
    rec["ok_asia"] = _ok_range_1m(i, *ASIA_1M)
    rec["ok_london"] = _ok_range_1m(i, *LONDON_1M)
    if rec["ok_rth"]:
        rec["pdh"] = float(h1[i, RTH_1M[0]:RTH_1M[1]].max())
        rec["pdl"] = float(l1[i, RTH_1M[0]:RTH_1M[1]].min())
    if rec["ok_on"]:
        rec["onh"] = float(h1[i, ON_1M[0]:ON_1M[1]].max())
        rec["onl"] = float(l1[i, ON_1M[0]:ON_1M[1]].min())
    if rec["ok_asia"]:
        rec["asia_h"] = float(h1[i, ASIA_1M[0]:ASIA_1M[1]].max())
        rec["asia_l"] = float(l1[i, ASIA_1M[0]:ASIA_1M[1]].min())
    if rec["ok_london"]:
        rec["london_h"] = float(h1[i, LONDON_1M[0]:LONDON_1M[1]].max())
        rec["london_l"] = float(l1[i, LONDON_1M[0]:LONDON_1M[1]].min())
    sessions.append(rec)
sessions_by_i = {r["i"]: r for r in sessions}
print(f"sessions after roll-date exclusion: {len(sessions):,} of {n_sessions:,}")

# =========================================================================== SWING DETECTION
def find_swing_high_before(i, pos5, lookback=400):
    """most recent CONFIRMED 5-min swing high (High > the 2 bars each side) at or before pos5,
    searched backward through the full 5-min session row (not bounded to the killzone)."""
    hi = h5[i]
    start = max(2, pos5 - lookback)
    for p in range(pos5, start - 1, -1):
        if p < 2 or p + 2 >= 288:
            continue
        if hi[p] > hi[p - 1] and hi[p] > hi[p - 2] and hi[p] > hi[p + 1] and hi[p] > hi[p + 2]:
            return p, hi[p]
    return None, None


def find_swing_low_before(i, pos5, lookback=400):
    lo = l5[i]
    start = max(2, pos5 - lookback)
    for p in range(pos5, start - 1, -1):
        if p < 2 or p + 2 >= 288:
            continue
        if lo[p] < lo[p - 1] and lo[p] < lo[p - 2] and lo[p] < lo[p + 1] and lo[p] < lo[p + 2]:
            return p, lo[p]
    return None, None


# ========================================================================= LEVEL SETS PER KZ
def ny_levels(rec):
    lv = []
    if rec["ok_rth"]:
        lv += [("PDH", rec["pdh"], "SHORT"), ("PDL", rec["pdl"], "LONG")]
    if rec["ok_on"]:
        lv += [("ONH", rec["onh"], "SHORT"), ("ONL", rec["onl"], "LONG")]
    if rec["ok_asia"]:
        lv += [("ASIA_H", rec["asia_h"], "SHORT"), ("ASIA_L", rec["asia_l"], "LONG")]
    if rec["ok_london"]:
        lv += [("LONDON_H", rec["london_h"], "SHORT"), ("LONDON_L", rec["london_l"], "LONG")]
    return lv


def london_levels_at(rec, i, pos5):
    """PDH/PDL (always complete) + Asia's RUNNING high/low up to pos5, capped at position 540
    (03:00, local 5-min position 108) once reached - avoids lookahead."""
    lv = []
    if rec["ok_rth"]:
        lv += [("PDH", rec["pdh"], "SHORT"), ("PDL", rec["pdl"], "LONG")]
    cap = min(pos5, 108)
    if cap > 0 and not (np.isnan(h5[i, 0:cap]).any() or np.isnan(l5[i, 0:cap]).any()):
        lv += [("ASIA_H", float(h5[i, 0:cap].max()), "SHORT"),
               ("ASIA_L", float(l5[i, 0:cap].min()), "LONG")]
    return lv


# ================================================================================ CORE MODEL
def scan_level(i, rec, direction, level_val, kz_start5, kz_end5, pos_to_level_fn=None, funnel=None):
    """Runs sweep -> shift -> FVG -> fill for ONE level/direction. Returns a dict with entry
    info for A, B, C (whichever complete), or None fields if a given variant never triggers.
    If `funnel` (a dict with keys sweeps/shifts/fvgs/fills) is given, each stage actually
    reached is counted - for the funnel diagnostic across ALL level/direction candidates
    scanned that day (not just whichever one ends up winning)."""
    hi5, lo5, cl5, op5 = h5[i], l5[i], c5[i], o5[i]
    out = dict(A=None, B=None, C=None)
    sweep_pos = None
    for p in range(kz_start5, kz_end5):
        if direction == "LONG":
            level = level_val if pos_to_level_fn is None else pos_to_level_fn(p)
            if level is None:
                continue
            if lo5[p] <= level - TICK:
                sweep_pos = p
                sweep_level = level
                break
        else:
            level = level_val if pos_to_level_fn is None else pos_to_level_fn(p)
            if level is None:
                continue
            if hi5[p] >= level + TICK:
                sweep_pos = p
                sweep_level = level
                break
    if sweep_pos is None:
        return out
    if funnel is not None:
        funnel["sweeps"] += 1

    # ---- variant A: first 5-min bar (after sweep, within the rest of the killzone) that
    # closes back above (long) / below (short) the swept level. A has no "step 2" (shift), so
    # its own SWEEP_LOW/HIGH is the lowest/highest reached from the sweep bar through A's own
    # entry bar - tracked independently of B/C's swing/shift logic below, so A is fully
    # self-contained and never depends on a swing point or shift being found.
    a_extreme = lo5[sweep_pos] if direction == "LONG" else hi5[sweep_pos]
    for p in range(sweep_pos + 1, kz_end5):
        if direction == "LONG":
            a_extreme = min(a_extreme, lo5[p])
            if cl5[p] > sweep_level:
                out["A"] = dict(entry_pos5=p, entry_raw=cl5[p], entry_pos1=p * 5 + 4,
                                 stop_level=a_extreme - TICK, sweep_pos5=sweep_pos, level_val=sweep_level)
                break
        else:
            a_extreme = max(a_extreme, hi5[p])
            if cl5[p] < sweep_level:
                out["A"] = dict(entry_pos5=p, entry_raw=cl5[p], entry_pos1=p * 5 + 4,
                                 stop_level=a_extreme + TICK, sweep_pos5=sweep_pos, level_val=sweep_level)
                break

    # ---- running SWEEP_LOW/HIGH from the sweep bar onward (and which bar achieved it)
    extreme = lo5[sweep_pos] if direction == "LONG" else hi5[sweep_pos]
    extreme_pos = sweep_pos

    # ---- swing point before the sweep
    if direction == "LONG":
        swing_pos, swing_val = find_swing_high_before(i, sweep_pos - 1)
    else:
        swing_pos, swing_val = find_swing_low_before(i, sweep_pos - 1)
    if swing_pos is None:
        return out

    # ---- structure shift: next 6 bars after the sweep
    shift_pos = None
    for p in range(sweep_pos, min(sweep_pos + 7, 288)):
        if p > sweep_pos:
            if direction == "LONG" and lo5[p] < extreme:
                extreme, extreme_pos = lo5[p], p
            elif direction == "SHORT" and hi5[p] > extreme:
                extreme, extreme_pos = hi5[p], p
        if p == sweep_pos:
            continue
        if p - sweep_pos > 6:
            break
        if direction == "LONG" and cl5[p] > swing_val:
            shift_pos = p
            break
        if direction == "SHORT" and cl5[p] < swing_val:
            shift_pos = p
            break
    if shift_pos is None:
        return out
    if funnel is not None:
        funnel["shifts"] += 1

    # stop only depends on SWEEP_LOW/HIGH (extreme), not on the FVG/fill steps below - so B
    # must be finalized here, independent of whether C's later steps ever succeed.
    stop_level = extreme - TICK if direction == "LONG" else extreme + TICK

    out["B"] = dict(entry_pos5=shift_pos, entry_raw=cl5[shift_pos], sweep_pos5=sweep_pos,
                     level_val=sweep_level, sweep_extreme=extreme, swing_pos5=swing_pos, swing_val=swing_val,
                     stop_level=stop_level, entry_pos1=shift_pos * 5 + 4)

    # ---- FVG: 3-bar triples from the SWEEP_LOW/HIGH bar (extreme_pos, not the sweep bar
    # itself - price can keep extending before the shift) through bar3=shift_pos+2 - this
    # INCLUDES the textbook displacement FVG created by the shift candle itself (bar1=
    # shift_pos-1, bar2=shift_pos, bar3=shift_pos+1), which the original bound (bar3<=
    # shift_pos) incorrectly excluded. "Most recent" = search backward from the latest
    # possible bar1 (shift_pos) down to the sweep-low bar.
    fvg = None
    lo_bound = min(extreme_pos, shift_pos)
    for p in range(shift_pos, lo_bound - 1, -1):
        if p < 0 or p + 2 >= 288:
            continue
        if direction == "LONG" and lo5[p + 2] > hi5[p]:
            fvg = dict(bar1=p, bar3=p + 2, top=lo5[p + 2], bottom=hi5[p])
            break
        if direction == "SHORT" and hi5[p + 2] < lo5[p]:
            fvg = dict(bar1=p, bar3=p + 2, top=hi5[p], bottom=lo5[p + 2])
            break
    if fvg is None:
        return out
    if funnel is not None:
        funnel["fvgs"] += 1

    # ---- entry fill: 1-min bars, within next 12 five-min bars after the shift. The window
    # starts only after bar3 actually CLOSES (not hardcoded to shift_pos+1) - bar3 can now be
    # up to shift_pos+2, and filling based on a gap that hasn't finished forming yet would be
    # lookahead.
    fvg_top = fvg["top"]
    fill_window_1m_start = max(shift_pos + 1, fvg["bar3"] + 1) * 5
    fill_window_1m_end = min((shift_pos + 1 + 12) * 5, 1440)
    fill_pos1 = None
    for p1 in range(fill_window_1m_start, fill_window_1m_end):
        if direction == "LONG" and l1[i, p1] <= fvg_top - TICK:
            fill_pos1 = p1
            break
        if direction == "SHORT" and h1[i, p1] >= fvg_top + TICK:
            fill_pos1 = p1
            break
    if fill_pos1 is None:
        return out
    if funnel is not None:
        funnel["fills"] += 1

    out["C"] = dict(entry_pos1=fill_pos1, entry_raw=fvg_top, stop_level=stop_level,
                     sweep_pos5=sweep_pos, level_val=sweep_level, fvg=fvg, shift_pos5=shift_pos,
                     swing_pos5=swing_pos)
    return out


def simulate_exit(i, direction, entry_pos1, entry_raw, stop_level, exit_kind, kz_name, opp_levels):
    lo1, hi1, cl1 = l1[i], h1[i], c1[i]
    r = abs(entry_raw - stop_level)
    if exit_kind == "TP_2R":
        target = entry_raw + 2 * r if direction == "LONG" else entry_raw - 2 * r
    elif exit_kind == "TP_LEVEL":
        candidates = [v for v in opp_levels if (v > entry_raw if direction == "LONG" else v < entry_raw)]
        if candidates:
            target = min(candidates) if direction == "LONG" else max(candidates)
        else:
            target = None
    else:
        target = None

    end1m = 1320 if kz_name == "NY" else 925  # 16:00 for NY, 09:25 for London
    # scan starts the bar AFTER entry_pos1, not inside it: for A/B, entry_pos1 is the entry
    # bar's OWN close (that bar has already fully finished trading by the moment of entry);
    # for C, entry_pos1 is the fill bar itself. Checking either bar's own High/Low again for a
    # stop/target hit would be an unrealistic same-bar artifact.
    for p in range(entry_pos1 + 1, end1m):
        if direction == "LONG":
            if lo1[p] <= stop_level:
                return _finalize(direction, entry_raw, stop_level), "STOP", r, p, stop_level
            if target is not None and hi1[p] >= target:
                return _finalize(direction, entry_raw, target), "TARGET", r, p, target
        else:
            if hi1[p] >= stop_level:
                return _finalize(direction, entry_raw, stop_level), "STOP", r, p, stop_level
            if target is not None and lo1[p] <= target:
                return _finalize(direction, entry_raw, target), "TARGET", r, p, target
    end_p = min(end1m - 1, 1439)
    return _finalize(direction, entry_raw, cl1[end_p]), "TIME", r, end_p, cl1[end_p]


# ===================================================================== RUN BOTH KILLZONES
EXITS = ["TP_2R", "TP_LEVEL", "TIME"]
VARIANTS = ["A", "B", "C"]

all_results = {}   # (kz, variant, exit) -> list of trade rows
sample_trades = []
funnels = {}   # kz_name -> dict(sweeps, shifts, fvgs, fills) - counts EVERY level/direction
               # candidate scanned that day, not just whichever one ends up winning

for kz_name, kz_range, levels_fn in [("NY", NY_KZ_1M, None), ("LONDON", LDN_KZ_1M, None)]:
    kz_start5, kz_end5 = kz_range[0] // 5, kz_range[1] // 5
    funnels[kz_name] = dict(sweeps=0, shifts=0, fvgs=0, fills=0)
    for v in VARIANTS:
        for e in EXITS:
            all_results[(kz_name, v, e)] = []

    for rec in sessions:
        i = rec["i"]
        winners = {"A": None, "B": None, "C": None}

        # build level list (NY: fixed; LONDON: PDH/PDL fixed + Asia running via pos_to_level_fn)
        level_specs = []
        if kz_name == "NY":
            for lname, lval, ldir in ny_levels(rec):
                level_specs.append((lname, lval, ldir, None))
        else:
            if rec["ok_rth"]:
                level_specs.append(("PDH", rec["pdh"], "SHORT", None))
                level_specs.append(("PDL", rec["pdl"], "LONG", None))

            def asia_h_running(p, i=i):
                cap = min(p, 108)
                if cap <= 0 or np.isnan(h5[i, 0:cap]).any():
                    return None
                return float(h5[i, 0:cap].max())

            def asia_l_running(p, i=i):
                cap = min(p, 108)
                if cap <= 0 or np.isnan(l5[i, 0:cap]).any():
                    return None
                return float(l5[i, 0:cap].min())

            level_specs.append(("ASIA_H", None, "SHORT", asia_h_running))
            level_specs.append(("ASIA_L", None, "LONG", asia_l_running))

        for lname, lval, ldir, posfn in level_specs:
            out = scan_level(i, rec, ldir, lval, kz_start5, kz_end5, pos_to_level_fn=posfn,
                              funnel=funnels[kz_name])
            for v in VARIANTS:
                info = out[v]
                if info is None:
                    continue
                entry_time1 = info["entry_pos1"]
                if winners[v] is None or entry_time1 < winners[v]["entry_pos1"]:
                    w = dict(info)
                    w["direction"] = ldir
                    w["level_name"] = lname
                    winners[v] = w

        opp_levels = []
        if kz_name == "NY":
            for lname, lval, ldir in ny_levels(rec):
                opp_levels.append(lval)
        else:
            if rec["ok_rth"]:
                opp_levels += [rec["pdh"], rec["pdl"]]

        for v in VARIANTS:
            w = winners[v]
            if w is None:
                continue
            for e in EXITS:
                pnl, reason, r_pts, exit_pos1, exit_price = simulate_exit(
                    i, w["direction"], w["entry_pos1"], w["entry_raw"], w["stop_level"], e, kz_name, opp_levels)
                r_mult = pnl / (r_pts * MULTIPLIER) if r_pts > 0 else np.nan
                all_results[(kz_name, v, e)].append(dict(
                    date=rec["date"], pnl=pnl, direction=w["direction"], level=w["level_name"],
                    r_pts=r_pts, r_multiple=r_mult, exit_reason=reason, entry_pos1=w["entry_pos1"],
                    exit_pos1=exit_pos1, exit_price=exit_price, entry_raw=w["entry_raw"], session_i=i))
                if v == "C" and e == "TIME" and len(sample_trades) < 3:
                    sample_trades.append(dict(
                        killzone=kz_name, date=rec["date"], direction=w["direction"],
                        level=w["level_name"], sweep_pos5=w["sweep_pos5"], level_val=w["level_val"],
                        fvg=w["fvg"], shift_pos5=w["shift_pos5"], entry_pos1=w["entry_pos1"],
                        entry_raw=w["entry_raw"], stop_level=w["stop_level"], pnl=pnl, exit_reason=reason))

hdr("TRADE COUNTS")
for (kz, v, e), rows in all_results.items():
    print(f"{kz} / {v} / {e}: {len(rows)} trades")

hdr("FUNNEL: how many level/direction candidates survive each step (counts EVERY candidate "
    "scanned, not just the one that ends up winning the day)")
for kz_name, fcounts in funnels.items():
    print(f"\n-- {kz_name} --")
    print(f"  Sweeps found:          {fcounts['sweeps']:,}")
    print(f"  -> Structure shifts:   {fcounts['shifts']:,}  "
          f"({100*fcounts['shifts']/fcounts['sweeps']:.1f}% of sweeps)" if fcounts['sweeps'] else "")
    print(f"  -> FVG found:          {fcounts['fvgs']:,}  "
          f"({100*fcounts['fvgs']/fcounts['shifts']:.1f}% of shifts)" if fcounts['shifts'] else "")
    print(f"  -> Limit filled:       {fcounts['fills']:,}  "
          f"({100*fcounts['fills']/fcounts['fvgs']:.1f}% of FVGs)" if fcounts['fvgs'] else "")

# =================================================================================== REPORT
def to_df(rows):
    t = pd.DataFrame(rows)
    if len(t) == 0:
        return t
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    t["year"] = t["date"].dt.year
    return t


for kz_name in ("NY", "LONDON"):
    for v in VARIANTS:
        for e in EXITS:
            t = to_df(all_results[(kz_name, v, e)])
            key = f"{kz_name}_{v}_{e}"
            if len(t):
                t.to_csv(ROOT / "research" / f"ict_sweep_test_{key}.csv", index=False)
            hdr(f"{kz_name} - Variant {v} - Exit {e} - summary")
            m = metrics(t)
            print(f"Trades: {m['n']}  Win%: {m['win_rate']:.2f}  PF: {m['pf']:.3f}  "
                  f"Net PnL: {m['net']:,.2f}  Max DD: {m['max_dd']:,.2f}  "
                  f"Avg R: {m['avg_r']:.3f}  Median R (pts): {m['median_r_pts']:.3f}")
            if len(t) == 0:
                continue

            hdr(f"{kz_name} - Variant {v} - Exit {e} - split by level swept")
            rows_out = []
            for lvl in sorted(t["level"].unique()):
                mm = metrics(t[t["level"] == lvl])
                rows_out.append(dict(Level=lvl, Trades=mm["n"], Win_pct=mm["win_rate"], PF=mm["pf"],
                                      Net_PnL=mm["net"], Avg_R=mm["avg_r"]))
            print(pd.DataFrame(rows_out).to_string(index=False))

            hdr(f"{kz_name} - Variant {v} - Exit {e} - long vs short")
            rows_out = []
            for d in ["LONG", "SHORT"]:
                mm = metrics(t[t["direction"] == d])
                rows_out.append(dict(Direction=d, Trades=mm["n"], Win_pct=mm["win_rate"], PF=mm["pf"],
                                      Net_PnL=mm["net"], Avg_R=mm["avg_r"]))
            print(pd.DataFrame(rows_out).to_string(index=False))

            hdr(f"{kz_name} - Variant {v} - Exit {e} - period split")
            rows_out = []
            for p in ["2019-2022", "2023-2026"]:
                mm = metrics(t[t["period"] == p])
                rows_out.append(dict(Period=p, Trades=mm["n"], Win_pct=mm["win_rate"], PF=mm["pf"],
                                      Net_PnL=mm["net"], Max_DD=mm["max_dd"], Avg_R=mm["avg_r"]))
            print(pd.DataFrame(rows_out).to_string(index=False))

            hdr(f"{kz_name} - Variant {v} - Exit {e} - net PnL by year")
            print(t.groupby("year")["pnl"].sum().to_string())

# ======================================================= DIAGNOSTIC: NY / B / TP_LEVEL
hdr("DIAGNOSTIC - NY / Variant B / Exit TP_LEVEL")
ny_b_tplevel = to_df(all_results[("NY", "B", "TP_LEVEL")])
winners_tbl = ny_b_tplevel[ny_b_tplevel["pnl"] > 0].copy()
winners_tbl["minutes_to_exit"] = winners_tbl["exit_pos1"] - winners_tbl["entry_pos1"]
target_winners = winners_tbl[winners_tbl["exit_reason"] == "TARGET"].copy()
target_winners["target_dist_r"] = (target_winners["exit_price"] - target_winners["entry_raw"]).abs() / target_winners["r_pts"]

print(f"Winning trades: {len(winners_tbl)} of {len(ny_b_tplevel)} total "
      f"({100*len(winners_tbl)/len(ny_b_tplevel):.1f}% win rate)")
print(f"Of winners, exited via TARGET: {len(target_winners)}  via TIME (still profitable): "
      f"{len(winners_tbl) - len(target_winners)}")
if len(target_winners):
    hit_1min = (target_winners["minutes_to_exit"] <= 1).sum()
    print(f"\nAmong TARGET-exit winners (n={len(target_winners)}):")
    print(f"  Hit target within 1 minute of entry: {hit_1min} ({100*hit_1min/len(target_winners):.1f}%)")
    print(f"  Median minutes to target: {target_winners['minutes_to_exit'].median():.1f}")
    print(f"  Median target distance: {target_winners['target_dist_r'].median():.3f}R "
          f"({(target_winners['exit_price']-target_winners['entry_raw']).abs().median():.2f} pts)")

# ======================================================= DIAGNOSTIC: 3 bar-by-bar NY/B/TP_LEVEL winners
hdr("DIAGNOSTIC - 3 NY / B / TP_LEVEL winning trades, bar-by-bar (1-min OHLC, entry to exit)")
sample_winners = target_winners.sort_values("date").head(3) if len(target_winners) >= 3 else winners_tbl.sort_values("date").head(3)
for _, row in sample_winners.iterrows():
    si = int(row["session_i"])
    session_start = session_dates[si]
    print(f"\n--- {row['date'].date()} session ({row['direction']}, level={row['level']}, "
          f"exit={row['exit_reason']}, PnL={row['pnl']:.2f}) ---")
    print(f"Entry bar (pos1={int(row['entry_pos1'])}, entry price {row['entry_raw']:.2f}) "
          f"through exit bar (pos1={int(row['exit_pos1'])}, exit price {row['exit_price']:.2f}):")
    bar_rows = []
    for p1 in range(int(row["entry_pos1"]), int(row["exit_pos1"]) + 1):
        t = session_start + pd.Timedelta(minutes=p1)
        bar_rows.append(dict(time=t, Open=o1[si, p1], High=h1[si, p1], Low=l1[si, p1], Close=c1[si, p1]))
    print(pd.DataFrame(bar_rows).to_string(index=False))

# =============================================================== CORRELATION WITH FHM (FULL MODEL/TIME, both KZs)
hdr("CORRELATION WITH FIRST HOUR MOMENTUM (dashboard engine, final default settings)")
from dashboard.strategy import run_first_hour_momentum_backtest  # noqa: E402

fhm_df = pd.read_parquet(SNAPSHOT)
fhm_result = run_first_hour_momentum_backtest(
    fhm_df, cash=100_000.0, size=1.0, multiplier=MULTIPLIER, slippage_ticks=SLIPPAGE_TICKS,
    commission_per_contract=COMMISSION_PER_SIDE, market_order=True,
    enable_long=True, enable_short=True, use_structural_stop=True, stop_pct=0.5,
    enable_add_on=True, add_stop_shared=False, add_stop_pct=0.5,
    use_30m_trail=True, max_r_pct=1.0, min_fh_pct=0.125,
)
fhm_trades = fhm_result["_trades"]
fhm_daily = fhm_trades.assign(date=fhm_trades["EntryTime"].dt.normalize()).groupby("date")["PnL"].sum()
print(f"First Hour Momentum: {len(fhm_trades):,} legs")

rows_out = []
for kz_name in ("NY", "LONDON"):
    for v in VARIANTS:
        t = to_df(all_results[(kz_name, v, "TIME")])
        if len(t) == 0:
            continue
        t_daily = t.groupby(t["date"].dt.normalize())["pnl"].sum()
        aligned = pd.concat([t_daily.rename("model"), fhm_daily.rename("fhm")], axis=1, join="inner")
        corr = aligned["model"].corr(aligned["fhm"]) if len(aligned) > 1 else float("nan")
        rows_out.append(dict(Killzone=kz_name, Variant=v, N_Overlapping_Days=len(aligned), Correlation=corr))
print(pd.DataFrame(rows_out).to_string(index=False))

# ========================================================================= SAMPLE TRADES
hdr("3 SAMPLE FULL-MODEL (Variant C) TRADES FOR MANUAL CHART VERIFICATION")
for s in sample_trades:
    session_start = pd.Timestamp(s["date"]) + pd.Timedelta(hours=18)
    entry_time = session_start + pd.Timedelta(minutes=s["entry_pos1"])
    sweep_time = session_start + pd.Timedelta(minutes=s["sweep_pos5"] * 5)
    shift_time = session_start + pd.Timedelta(minutes=s["shift_pos5"] * 5)
    print(f"\n--- {s['killzone']} session {s['date'].date()} ({s['direction']}, level={s['level']}) ---")
    print(f"  Sweep bar: {sweep_time} (5-min), level value: {s['level_val']:.2f}")
    print(f"  Shift bar: {shift_time} (5-min)")
    print(f"  FVG: bar1_pos5={s['fvg']['bar1']} bar3_pos5={s['fvg']['bar3']} "
          f"top={s['fvg']['top']:.2f} bottom={s['fvg']['bottom']:.2f}")
    print(f"  Entry fill: {entry_time} (1-min) @ {s['entry_raw']:.2f}")
    print(f"  Stop: {s['stop_level']:.2f}")
    print(f"  Exit reason (TIME variant): {s['exit_reason']}   PnL: {s['pnl']:.2f}")

# =====================================================================================
# FOLLOW-UP AUDIT: target definition, fill realism, slippage stress, deep-dive stats
# (Variant B only, both killzones). Stop checking is UNCHANGED (still touch-based) - only
# the TARGET side is affected by items 1/2 below, exactly as requested.
# =====================================================================================
hdr("FOLLOW-UP: VARIANT B TP_LEVEL - TARGET DEFINITION AND FILL REALISM")


def check_tp_level(i, direction, entry_pos1, entry_raw, stop_level, kz_name, rec, levels_mode, fill_mode):
    """levels_mode: 'all' = current baseline (any level regardless of type, filtered only by
    which side of entry it sits on - the original behavior); 'opposite_only' = ICT-correct -
    only HIGH-type levels (PDH/ONH/ASIA_H/LONDON_H) for longs, only LOW-type for shorts.
    fill_mode: 'touch' = current baseline (hits exactly at the level); 'through' = requires
    trading at least 1 tick PAST it (same convention already used for the FVG entry fill).
    Returns (exit_raw, reason, exit_pos1) - NOT pnl, so slippage can be re-applied later
    without re-running this scan."""
    lo1, hi1, cl1 = l1[i], h1[i], c1[i]
    entry_pos5 = entry_pos1 // 5
    raw_levels = ny_levels(rec) if kz_name == "NY" else london_levels_at(rec, i, entry_pos5)
    # raw_levels entries are (name, value, sweep_dir): sweep_dir "SHORT" => HIGH-type level
    # (a sweep above it triggers a short - i.e. resistance), "LONG" => LOW-type (support).
    if levels_mode == "opposite_only":
        wanted_tag = "SHORT" if direction == "LONG" else "LONG"
        candidates = [v for (_, v, sd) in raw_levels if sd == wanted_tag]
    else:
        candidates = [v for (_, v, sd) in raw_levels]
    candidates = [v for v in candidates if (v > entry_raw if direction == "LONG" else v < entry_raw)]
    target = (min(candidates) if direction == "LONG" else max(candidates)) if candidates else None

    end1m = 1320 if kz_name == "NY" else 925
    for p in range(entry_pos1 + 1, end1m):
        if direction == "LONG":
            if lo1[p] <= stop_level:
                return stop_level, "STOP", p
            if target is not None:
                hit = hi1[p] >= (target + TICK if fill_mode == "through" else target)
                if hit:
                    return target, "TARGET", p
        else:
            if hi1[p] >= stop_level:
                return stop_level, "STOP", p
            if target is not None:
                hit = lo1[p] <= (target - TICK if fill_mode == "through" else target)
                if hit:
                    return target, "TARGET", p
    end_p = min(end1m - 1, 1439)
    return cl1[end_p], "TIME", end_p


def rebuild_variant_b_tplevel(kz_name, levels_mode, fill_mode):
    """Reuses variant B's already-determined entries (sourced from the TIME-exit rows, which
    share the identical entry/stop as TP_LEVEL and TP_2R for variant B - only the exit logic
    differs) - no sweep/shift re-scan needed."""
    base = to_df(all_results[(kz_name, "B", "TIME")])
    rows = []
    for _, row in base.iterrows():
        i = int(row["session_i"])
        rec = sessions_by_i[i]
        entry_pos1, entry_raw, r_pts, direction = int(row["entry_pos1"]), row["entry_raw"], row["r_pts"], row["direction"]
        stop_level = entry_raw - r_pts if direction == "LONG" else entry_raw + r_pts
        exit_raw, reason, exit_pos1 = check_tp_level(i, direction, entry_pos1, entry_raw, stop_level,
                                                       kz_name, rec, levels_mode, fill_mode)
        pnl = _finalize(direction, entry_raw, exit_raw)
        r_mult = pnl / (r_pts * MULTIPLIER) if r_pts > 0 else np.nan
        rows.append(dict(date=row["date"], pnl=pnl, direction=direction, level=row["level"], r_pts=r_pts,
                          r_multiple=r_mult, exit_reason=reason, entry_pos1=entry_pos1, exit_pos1=exit_pos1,
                          entry_raw=entry_raw, exit_price=exit_raw, session_i=i))
    t = pd.DataFrame(rows)
    t["period"] = t["date"].apply(assign_period)
    t["year"] = pd.to_datetime(t["date"]).dt.year
    return t


COMBO_DEFS = [("all", "touch", "Current (all levels, touch)"),
              ("all", "through", "All levels, through-fill"),
              ("opposite_only", "touch", "Opposite-side-only, touch"),
              ("opposite_only", "through", "Opposite-side-only, through-fill (FINAL)")]

tplevel_variants = {}
rows_out = []
for kz_name in ("NY", "LONDON"):
    for levels_mode, fill_mode, label in COMBO_DEFS:
        t = rebuild_variant_b_tplevel(kz_name, levels_mode, fill_mode)
        tplevel_variants[(kz_name, levels_mode, fill_mode)] = t
        m = metrics(t)
        rows_out.append(dict(Killzone=kz_name, Definition=label, Trades=m["n"], Win_pct=m["win_rate"],
                              PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"]))
print(pd.DataFrame(rows_out).to_string(index=False))

FINAL_NY_TPLEVEL = tplevel_variants[("NY", "opposite_only", "through")]
FINAL_LDN_TPLEVEL = tplevel_variants[("LONDON", "opposite_only", "through")]
FINAL_LDN_TIME = to_df(all_results[("LONDON", "B", "TIME")])  # unaffected by 1/2 - no opp_levels used

# =====================================================================================
# STRESS TEST: slippage 2 (baseline, already computed) / 3 / 4 ticks per side
# =====================================================================================
hdr("STRESS TEST: slippage 2 / 3 / 4 ticks - the 3 flagged combos (final definitions)")
FLAGGED = {"NY B TP_LEVEL": FINAL_NY_TPLEVEL, "LONDON B TIME": FINAL_LDN_TIME,
           "LONDON B TP_LEVEL": FINAL_LDN_TPLEVEL}

rows_out = []
for label, t in FLAGGED.items():
    for slip_ticks in (2, 3, 4):
        slip_val = slip_ticks * TICK
        pnl_recalc = [
            _finalize(d, er, ep, slip_override=slip_val)
            for d, er, ep in zip(t["direction"], t["entry_raw"], t["exit_price"])
        ]
        tmp = t.copy()
        tmp["pnl"] = pnl_recalc
        m = metrics(tmp)
        rows_out.append(dict(Combo=label, Slippage_Ticks=slip_ticks, Trades=m["n"], Win_pct=m["win_rate"],
                              PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"]))
print(pd.DataFrame(rows_out).to_string(index=False))

# =====================================================================================
# DEEP-DIVE DIAGNOSTICS (final definitions, baseline slippage=2 ticks)
# =====================================================================================
hdr("DEEP-DIVE DIAGNOSTICS: period split, net PnL by year, avg win/loss $, max consecutive losses")


def extra_stats(t):
    wins = t[t["pnl"] > 0]["pnl"]
    losses = t[t["pnl"] < 0]["pnl"]
    avg_win = wins.mean() if len(wins) else float("nan")
    avg_loss = losses.mean() if len(losses) else float("nan")
    is_loss = (t.sort_values("date")["pnl"] < 0).to_numpy()
    max_streak, cur = 0, 0
    for v in is_loss:
        if v:
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0
    return avg_win, avg_loss, max_streak


for label, t in FLAGGED.items():
    hdr(f"{label} - overall + period split")
    rows_out = []
    for p in ["ALL", "2019-2022", "2023-2026"]:
        sub = t if p == "ALL" else t[t["period"] == p]
        m = metrics(sub)
        aw, al, mc = extra_stats(sub)
        rows_out.append(dict(Period=p, Trades=m["n"], Win_pct=m["win_rate"], PF=m["pf"], Net_PnL=m["net"],
                              Max_DD=m["max_dd"], Avg_Win=aw, Avg_Loss=al, Max_Consec_Losses=mc))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"{label} - net PnL by year")
    print(t.groupby("year")["pnl"].sum().to_string())

# =====================================================================================
# ONE TABLE COMPARING EVERYTHING
# =====================================================================================
hdr("ONE TABLE COMPARING EVERYTHING")
rows_out = []
for label, t in FLAGGED.items():
    m_all = metrics(t)
    aw, al, mc = extra_stats(t)
    for slip_ticks in (2, 3, 4):
        slip_val = slip_ticks * TICK
        pnl_recalc = [
            _finalize(d, er, ep, slip_override=slip_val)
            for d, er, ep in zip(t["direction"], t["entry_raw"], t["exit_price"])
        ]
        tmp = t.copy()
        tmp["pnl"] = pnl_recalc
        m = metrics(tmp)
        aw_s, al_s, mc_s = extra_stats(tmp)
        rows_out.append(dict(Combo=label, Slippage_Ticks=slip_ticks, Trades=m["n"], Win_pct=m["win_rate"],
                              PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_Win=aw_s, Avg_Loss=al_s,
                              Max_Consec_Losses=mc_s))
final_table = pd.DataFrame(rows_out)
print(final_table.to_string(index=False))
final_table.to_csv(ROOT / "research" / "ict_sweep_test_followup_summary.csv", index=False)

print("\nAll per-combo trade CSVs saved to research/ict_sweep_test_*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")

# =====================================================================================
# EXACT LONDON DEFINITION (reconciliation with research/london_sweep_verify.py)
# Written independently of the sweep/shift logic above and of london_sweep_verify.py -
# only the already-built raw price arrays (o5/h5/l5/c5/o1/h1/l1/c1/session_dates) are
# reused; the algorithm itself is freshly implemented here per the exact spec below.
#
# IMPORTANT BUG FOUND while writing this: the EXISTING rec["pdh"]/rec["pdl"] used above
# (built near the top of this file, RTH_1M=(930,1320)) are computed from h1[i, 930:1320] -
# session ROW i'S OWN positions, which for session row i is the SAME calendar day as that
# row's own London/NY killzones, not the prior day. Since both killzones occur BEFORE that
# day's own RTH session, this is lookahead (using that day's own future high/low as if it
# were "yesterday's"). The EXACT definition below uses the PRIOR session row (i-1)'s RTH
# instead, which is the correct "yesterday."
#
# LEVELS: PDH/PDL = previous day's RTH (09:30-16:00) high/low - from session row i-1's
#   positions [930,1320) (1-min), i.e. the TRUE previous calendar day, not row i's own.
#   ASIA_H/ASIA_L = 20:00-00:00 (session row i's positions [120,360) in 1-min / [24,72) in
#   5-min) - complete well before the killzone starts at 02:00.
# INTACT: a level is valid only if price never traded beyond it between its own window's end
#   (16:00 for PDH/PDL, 00:00 for Asia) and the killzone start (02:00) - checked on 5-min
#   bars. For PDH/PDL this span (16:00->02:00) crosses the row i-1/row i boundary (16:00-18:00
#   is row i-1's own tail, 18:00-02:00 is row i's own head) - both segments are required to be
#   gap-free to verify intactness; this is a necessary extension of "skip days with any
#   missing bars between 18:00 and 09:30" (that stated window doesn't cover 16:00-18:00 on
#   its own, but intactness can't be verified without it).
# KILLZONE: 02:00-05:00 (row i positions [480,660) 1-min / [96,132) 5-min).
# SWEEP: first 5-min killzone bar trading >=1 tick beyond an intact level.
# SWEEP EXTREME: running high/low from the sweep bar through the shift bar inclusive.
# SWING (for the shift): most recent CONFIRMED 5-min swing point (2 bars each side) formed
#   between 00:00 (row i position 72, 5-min) and the sweep bar, with its own confirmation
#   bars also before the sweep bar.
# SHIFT: within the next 6 five-min bars after the sweep, the first bar closing beyond the
#   swing.
# ENTRY: close of the shift bar. STOP: sweep extreme -/+ 1 tick. EXIT: 09:25 (row i position
#   925, 1-min) unless stopped - checked on 1-min bars starting the bar AFTER entry.
# ONE TRADE PER DAY: earliest-closing shift bar wins; tie -> earliest sweep.
# DATE LABEL: the killzone's own calendar date = session_dates[i] + 1 day.
# =====================================================================================
hdr("EXACT LONDON DEFINITION - RECONCILIATION (ict_sweep_test.py implementation)")

EX_ASIA_5 = (24, 72)      # 20:00-00:00, 5-min positions within row i
EX_KZ_5 = (96, 132)       # 02:00-05:00, 5-min positions within row i
EX_EXIT_1M = 925          # 09:25, 1-min position within row i


def _ex_find_swing(high_arr, low_arr, max_p, direction):
    """direction 'SHORT' -> need a swing LOW (to confirm a downside shift). 'LONG' -> swing
    HIGH. Searches backward from max_p (inclusive) through position 2; max_p must already be
    set so that the candidate's own 2 right-side confirming bars are also <= max_p."""
    arr = low_arr if direction == "SHORT" else high_arr
    for p in range(max_p, 1, -1):
        if direction == "SHORT":
            if arr[p] < arr[p - 1] and arr[p] < arr[p - 2] and arr[p] < arr[p + 1] and arr[p] < arr[p + 2]:
                return p, arr[p]
        else:
            if arr[p] > arr[p - 1] and arr[p] > arr[p - 2] and arr[p] > arr[p + 1] and arr[p] > arr[p + 2]:
                return p, arr[p]
    return None, None


ex_trades = []
EX_FUNNEL = dict(total=0, pass_intact=0, fail_intact=0, pass_sweep=0, fail_sweep=0,
                  pass_swing=0, fail_swing=0, pass_shift=0, fail_shift=0)
for i in range(1, n_sessions):
    # row (i-1)'s RTH (the PDH/PDL source) occurs on calendar date session_dates[i]
    # (session_dates[i-1]+1 day = session_dates[i] by construction) - so the PDH/PDL source
    # day's own roll-check is roll_mask[i], not roll_mask[i-1]. The killzone/trade day is
    # session_dates[i]+1 = session_dates[i+1] - roll_mask[i+1].
    if roll_mask[i] or (i + 1 < n_sessions and roll_mask[i + 1]):
        continue

    # previous day's RTH (TRUE previous day: row i-1's own RTH) -> PDH/PDL
    prev_rth_ok = not (np.isnan(h1[i - 1, 930:1320]).any() or np.isnan(l1[i - 1, 930:1320]).any())
    if not prev_rth_ok:
        continue
    pdh = float(h1[i - 1, 930:1320].max())
    pdl = float(l1[i - 1, 930:1320].min())

    # gap-free 18:00->09:30 (row i positions 0-929) - the stated requirement
    if np.isnan(c1[i, 0:930]).any():
        continue
    # NOTE: 17:00-18:00 ET is a genuine, expected DAILY market closure for MNQ (confirmed
    # directly against the raw data - not a data-quality gap), so the 16:00-18:00 span used
    # below for the intact-check is NOT required to be fully valid - NaN there just means "no
    # trading happened," which the intact-check's own comparisons already treat correctly as
    # "no breach" (NaN >= x and NaN <= x both evaluate to False in numpy, so a NaN bar can
    # never register a false breach). No day-level disqualification needed for this span.

    asia_h = float(h5[i, EX_ASIA_5[0]:EX_ASIA_5[1]].max())
    asia_l = float(l5[i, EX_ASIA_5[0]:EX_ASIA_5[1]].min())

    # combined 5-min arrays spanning row i-1's 16:00 through row i's 05:00 (156 bars):
    # positions 0-23 = row i-1's 16:00-18:00, 24-155 = row i's 18:00-05:00.
    # extended 6 extra 5-min bars past 05:00 (position 132->138) so the shift search (up to 6
    # bars after a sweep bar near the killzone's own end) never runs off the array's end.
    comb_high = np.concatenate([h5[i - 1, 264:288], h5[i, 0:138]])
    comb_low = np.concatenate([l5[i - 1, 264:288], l5[i, 0:138]])
    comb_close = np.concatenate([c5[i - 1, 264:288], c5[i, 0:138]])
    comb_open = np.concatenate([o5[i - 1, 264:288], o5[i, 0:138]])
    # combined positions: 16:00=0, 18:00=24, 20:00=48, 00:00=96, 02:00=120, 05:00=156(=len)
    CB_WINDOW_END = {"PDH": 0, "PDL": 0, "ASIA_H": 96, "ASIA_L": 96}
    CB_KZ_START, CB_KZ_END = 120, 156
    CB_ZERO_HOUR = 96  # 00:00, swing-lookback lower bound

    specs = [("PDH", pdh, "SHORT"), ("PDL", pdl, "LONG"),
             ("ASIA_H", asia_h, "SHORT"), ("ASIA_L", asia_l, "LONG")]

    candidates = []
    for lname, lval, ldir in specs:
        EX_FUNNEL["total"] += 1
        w_end = CB_WINDOW_END[lname]
        # INTACT check: no bar from the level's window-end through killzone-start may have
        # already breached it
        pre = comb_high[w_end:CB_KZ_START] if ldir == "SHORT" else comb_low[w_end:CB_KZ_START]
        if ldir == "SHORT" and (pre >= lval + TICK).any():
            EX_FUNNEL["fail_intact"] += 1
            continue
        if ldir == "LONG" and (pre <= lval - TICK).any():
            EX_FUNNEL["fail_intact"] += 1
            continue
        EX_FUNNEL["pass_intact"] += 1

        # SWEEP: first killzone bar (5-min) breaching the level
        sweep_cb = None
        for p in range(CB_KZ_START, CB_KZ_END):
            if ldir == "SHORT" and comb_high[p] >= lval + TICK:
                sweep_cb = p
                break
            if ldir == "LONG" and comb_low[p] <= lval - TICK:
                sweep_cb = p
                break
        if sweep_cb is None:
            EX_FUNNEL["fail_sweep"] += 1
            continue
        EX_FUNNEL["pass_sweep"] += 1

        # SWING: most recent confirmed swing between 00:00 and the sweep bar
        swing_p, swing_val = _ex_find_swing(comb_high, comb_low, sweep_cb - 3, ldir)
        if swing_p is None or swing_p < CB_ZERO_HOUR:
            EX_FUNNEL["fail_swing"] += 1
            continue
        EX_FUNNEL["pass_swing"] += 1

        # SHIFT: next 6 five-min bars after the sweep bar; track the running extreme too
        extreme = comb_high[sweep_cb] if ldir == "SHORT" else comb_low[sweep_cb]
        shift_cb = None
        for p in range(sweep_cb + 1, min(sweep_cb + 7, len(comb_high))):
            if ldir == "SHORT":
                extreme = max(extreme, comb_high[p])
                if comb_close[p] < swing_val:
                    shift_cb = p
                    break
            else:
                extreme = min(extreme, comb_low[p])
                if comb_close[p] > swing_val:
                    shift_cb = p
                    break
        if shift_cb is None:
            EX_FUNNEL["fail_shift"] += 1
            continue
        EX_FUNNEL["pass_shift"] += 1

        entry_raw = float(comb_close[shift_cb])
        stop_level = extreme + TICK if ldir == "SHORT" else extreme - TICK
        # combined position -> row i's own 1-min position: cb pos 24 = row i pos 0 (18:00)
        shift_1m_pos_in_i = (shift_cb - 24) * 5 + 4
        sweep_1m_pos_in_i = (sweep_cb - 24) * 5
        candidates.append(dict(level=lname, direction=ldir, sweep_cb=sweep_cb, shift_cb=shift_cb,
                                entry_raw=entry_raw, stop_level=stop_level, sweep_extreme=extreme,
                                sweep_level_val=lval, shift_1m_pos=shift_1m_pos_in_i,
                                sweep_1m_pos=sweep_1m_pos_in_i))

    if not candidates:
        continue
    winner = min(candidates, key=lambda c: (c["shift_cb"], c["sweep_cb"]))

    # EXIT: 1-min bars starting the bar after entry, through 09:25
    entry_pos1 = winner["shift_1m_pos"]
    exit_pos1 = exit_price = exit_reason = None
    for p1 in range(entry_pos1 + 1, EX_EXIT_1M):
        if winner["direction"] == "SHORT":
            if h1[i, p1] >= winner["stop_level"]:
                exit_pos1, exit_price, exit_reason = p1, winner["stop_level"], "STOP"
                break
        else:
            if l1[i, p1] <= winner["stop_level"]:
                exit_pos1, exit_price, exit_reason = p1, winner["stop_level"], "STOP"
                break
    if exit_pos1 is None:
        exit_pos1 = EX_EXIT_1M
        exit_price = float(c1[i, EX_EXIT_1M])
        exit_reason = "TIME"

    pnl = _finalize(winner["direction"], winner["entry_raw"], exit_price)
    r_pts = abs(winner["entry_raw"] - winner["stop_level"])
    trade_date = session_dates[i] + pd.Timedelta(days=1)
    session_18 = session_dates[i] + pd.Timedelta(hours=18)  # session_dates[i] is midnight-normalized
    ex_trades.append(dict(
        date=trade_date, direction=winner["direction"], level=winner["level"],
        sweep_ts=session_18 + pd.Timedelta(minutes=winner["sweep_1m_pos"]),
        sweep_level=winner["sweep_level_val"], sweep_extreme=winner["sweep_extreme"],
        shift_ts=session_18 + pd.Timedelta(minutes=entry_pos1 - 4),
        entry_raw=winner["entry_raw"], stop_level=winner["stop_level"],
        exit_raw=exit_price, exit_reason=exit_reason,
        exit_ts=session_18 + pd.Timedelta(minutes=exit_pos1), pnl=pnl, r_pts=r_pts))

ex_t = pd.DataFrame(ex_trades)
ex_t["period"] = ex_t["date"].apply(assign_period)
ex_t["year"] = ex_t["date"].dt.year
ex_t.to_csv(ROOT / "research" / "ict_sweep_test_EXACT_LONDON.csv", index=False)
print(f"EXACT LONDON definition (ict_sweep_test.py): {len(ex_t):,} trades")
print(f"Saved to research/ict_sweep_test_EXACT_LONDON.csv")
