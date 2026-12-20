"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Trade simulation for the Cup & Handle pattern (dashboard/cup_handle.py, current FINAL settings:
K=1.0, RIM_MATCH=+-0.40, BOTTOM_ZONE=0.25, MIN_BOTTOM_BARS=2, MIN_LEFT=2, MIN_RIGHT=3,
HANDLE_MAX_DURATION_FRAC=1.0, HANDLE_DEPTH_RANGE=[0.05,0.60], SINGLE_BAR_MODE='drop',
CONTRACTION_MAX=1.0, LOWS_HOLD_MAX=2) vs a naive zigzag-swing-breakout baseline. LONG only.

DATA / VAULT RULE: the FROZEN SNAPSHOT, truncated to index < 2024-01-01 immediately after
loading (same convention as the detection scripts) - nothing from 2024 onward ever enters any
computation. Costs: commission 1.0/side, slippage 2 ticks, MNQ=$2/point. Timeframes: 1m, 5m,
15m (1h skipped - too few patterns to backtest meaningfully, per the task).

ENTRY MECHANISM - deliberately NOT the same as dashboard/cup_handle.py's own E. That module's
breakout (E) is CLOSE-based and only evaluates handle rules once the full handle (up to E) is
already known - fine for cataloging patterns, but not a realistic fill. Here: cup candidates
(A/B/C) are found via dashboard.cup_handle._find_cup_candidates (the real, shared cup logic,
not reimplemented) - then, independently, a NEW scan (specific to this script) looks for the
first bar, on the pattern's OWN timeframe, whose HIGH exceeds C's high. At that moment (not
before), ALL handle rules (length, depth, single-bar drop, contraction, lows-hold) are checked
using ONLY the bars from C+1 up to the bar BEFORE this trigger - D = the lowest low of exactly
that span. If any rule fails, no trade for this candidate (the scan does not keep looking for a
later trigger - a cup candidate yields at most one entry attempt). Fill: C-high + 1 tick, or
that bar's OPEN if it gaps above (worse for the trader) - standard buy-stop fill, matching this
whole project's convention elsewhere. For 5m/15m patterns, the triggering COARSE bar is then
refined to 1-minute precision (first 1-min bar inside it whose High clears the trigger, same
fill rule) purely to pin down the exact 1-minute bar the exit simulation starts AFTER - D/the
handle-rule checks themselves stay on the pattern's own timeframe, exactly as specified.

EXITS (12 total, each tested independently on the SAME entries) - all checked on 1-MINUTE bars
starting the bar after the (1-minute-resolved) entry fill, same-bar stop-wins, forced close at
the first 16:59 ET bar still open:
  1-4. Fixed R-multiple targets: 1R, 1.5R, 2R, 3R (R = entry - stop, points).
  5. Measured move: target = C_price + cup_depth (A_price - B_price).
  6-8. Fixed points (timeframe-specific): 1m {10,20,30} / 5m {20,40,60} / 15m {40,80,120}.
  9. 30-MIN TRAIL: hard stop (D-1tick) until price touches entry+1R intrabar (High, not close),
     then exit at the close of the first 30-min bar (standard wall-clock :00/:30 grid - checked
     directly against the live First Hour Momentum code, whose own 10:30-anchored day-local grid
     coincides with this standard grid; a general-purpose, non-RTH-anchored version of the same
     thing) that closes below the PREVIOUS 30-min bar's low. Same per-bar check order as the
     live code: stop -> arm -> trail, so arming and a trail-exit can land on the same bar.
  10-12. HAMMER SWING TRAIL, TRAIL_ACTIVATE=10/15/20: hard stop until price is TRAIL_ACTIVATE
     points above entry (intrabar High), then exit at the close of the first 1-min bar that
     CLOSES below the PREVIOUS 1-min bar's LOW. NOTE: the live Hammer Swing Exit strategy
     actually compares the bar's own LOW to the previous LOW (not close-vs-low) and has no
     points-based activation gate - this task's own spec explicitly describes a different,
     close-vs-prev-low mechanic with an activation gate, so that's what's implemented here; not
     a byte-identical port of the live strategy.

ONE OPEN TRADE AT A TIME, per timeframe, determined SEPARATELY for each exit variant (not a
single shared "canonical" trade list) - because what counts as "still open" depends on which
exit rule is being tested; a fast exit frees up the next slot sooner than a slow one, which is
itself meaningful signal, not noise.

BASELINE: every confirmed zigzag swing high (same K=1.0), no cup/handle filtering at all - same
buy-stop entry mechanic (first bar whose High exceeds the swing's price, fill at swing+1tick or
that bar's open if gapping above), stop = lowest low strictly between the swing and the
breakout bar, minus 1 tick (skipped - no baseline trade - if the breakout fires on the very next
bar, leaving no bars to measure a stop from). Same 12 exits, same one-trade-at-a-time rule,
independent trade stream from the pattern trades. Isolates whether the cup/handle filtering adds
anything over a naive breakout.

REPORT: per (timeframe x exit x pattern/baseline): trades, win rate, PF, net PnL, max drawdown,
avg win $, avg loss $, median R (points) - split 2019-2021 vs 2022-2023, plus net PnL by year.
Then, for the BEST exit per timeframe (highest pattern PF among variants with >=20 trades - a
threshold chosen to avoid a high-PF/tiny-sample variant winning by chance), quintile breakdowns
(PF + net PnL per group) across 9 saved measurements, plus a 4-bucket time-of-day split (entry
time: 18:00-03:00 / 03:00-09:30 / 09:30-10:30 / 10:30-16:00 ET).
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 300)

from dashboard.data import resample_ohlcv  # noqa: E402
from dashboard.cup_handle import (atr_wilder, _detect_swings, _find_cup_candidates,  # noqa: E402
                                   K_DEFAULT, ATR_LENGTH_DEFAULT, MIN_CUP_DEPTH_ATR,
                                   RIM_MATCH_RANGE, HANDLE_DEPTH_RANGE,
                                   CUP_BOTTOM_ZONE_FRAC_DEFAULT, CUP_MIN_BOTTOM_BARS_DEFAULT,
                                   CUP_MIN_LEFT_BARS_DEFAULT, CUP_MIN_RIGHT_BARS_DEFAULT,
                                   HANDLE_MAX_DURATION_FRAC_DEFAULT, HANDLE_MIN_BARS,
                                   HANDLE_MAX_SINGLE_BAR_FRAC, HANDLE_CONTRACTION_MAX_DEFAULT,
                                   HANDLE_LOWS_HOLD_MAX_DEFAULT)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VAULT_END = pd.Timestamp("2024-01-01")
TIMEFRAMES = ["1m", "5m", "15m"]
TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 1.0
SLIP = SLIPPAGE_TICKS * TICK

P1_START, P1_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
P2_START, P2_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")

FIXED_POINTS = {"1m": [10, 20, 30], "5m": [20, 40, 60], "15m": [40, 80, 120]}
TRAIL_ACTIVATE_VALUES = [10, 15, 20]
MIN_TRADES_FOR_BEST = 20
QUINTILE_MEASURES = ["handle_depth", "seller_contraction", "seller_lows_hold_new_lows",
                      "seller_red_shrink", "roundness_pct", "rim_match", "prior_trend_pct",
                      "seller_handle_vol_ratio", "cup_depth_atr"]


def hdr(t):
    print("\n" + "=" * 140 + f"\n{t}\n" + "=" * 140)


def assign_period(d):
    d = pd.Timestamp(d)
    if P1_START <= d <= P1_END:
        return "2019-2021"
    if P2_START <= d <= P2_END:
        return "2022-2023"
    return None


def session_of(ts):
    hm = ts.hour * 60 + ts.minute
    if hm >= 18 * 60 or hm < 3 * 60:
        return "18:00-03:00"
    if hm < 9 * 60 + 30:
        return "03:00-09:30"
    if hm < 10 * 60 + 30:
        return "09:30-10:30"
    return "10:30-16:00"


def _finalize_long(entry_raw, exit_raw):
    entry_fill = entry_raw + SLIP
    exit_fill = exit_raw - SLIP
    return (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT (VAULT RULE: truncated to < 2024-01-01 before any computation)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist.")
df1m = pd.read_parquet(SNAPSHOT)
print(f"Snapshot bars (raw): {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")
df1m = df1m[df1m.index < VAULT_END]
print(f"Snapshot bars (vault-truncated): {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

O1 = df1m["Open"].to_numpy(float); H1 = df1m["High"].to_numpy(float)
L1 = df1m["Low"].to_numpy(float); C1 = df1m["Close"].to_numpy(float)
idx1 = df1m.index
n1 = len(df1m)
# fast timestamp -> 1-minute-array-position lookup (uniform 1-min grid within this snapshot)
pos1_of_ts = {ts: i for i, ts in enumerate(idx1)}
rth1659 = (idx1.hour == 16) & (idx1.minute == 59)

df30 = resample_ohlcv(df1m, "30m")
idx30 = df30.index
H30 = df30["High"].to_numpy(float); L30 = df30["Low"].to_numpy(float); C30 = df30["Close"].to_numpy(float)
pos30_of_ts = {ts: i for i, ts in enumerate(idx30)}


def find_1m_pos(ts):
    return pos1_of_ts.get(ts)


def find_30m_block(ts):
    """Position of ts's own 30-min block start in idx30 (standard :00/:30 wall-clock grid)."""
    return pos30_of_ts.get(ts.floor("30min"))


COARSE_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "10m": 10, "30m": 30}


def resample_10m_or_30m(df, rule_minutes):
    """resample_ohlcv (dashboard/data.py) doesn't support '10m' - mirrors its exact aggregation
    (Open first, High max, Low min, Close last, Volume sum, label='left', closed='left') for the
    one rule it's missing, so this isn't a new/different resampling convention, just the same one
    inlined for 10-minute (and, for consistency, 30-minute, where resample_ohlcv's own '30m' is
    used instead - this helper is only actually called with 10)."""
    rule = f"{rule_minutes}min"
    agg = df.resample(rule, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return agg.dropna(subset=["Open"])


def refine_entry_to_1min(trigger_time, coarse_minutes, trigger_level_base):
    """The pattern's own timeframe found a coarse bar whose High > trigger_level_base. Refines
    to the exact 1-minute bar within that coarse bar where this first becomes true (trivial,
    same bar, for 1m itself) - needed only to pin the precise 1-min bar the exit scan starts
    AFTER; D/handle-rule checks stay on the pattern's own timeframe, unaffected by this."""
    start_pos = pos1_of_ts.get(trigger_time)
    if start_pos is None:
        return None
    end_pos = min(start_pos + coarse_minutes, n1)
    entry_stop_level = trigger_level_base + TICK
    for t in range(start_pos, end_pos):
        if H1[t] > trigger_level_base:
            fill = O1[t] if O1[t] > entry_stop_level else entry_stop_level
            return t, fill
    return None


# =============================================================== CUP ENTRY (pattern's own tf)
def find_cup_entry(cand, H, L, C, O, V, idx, handle_depth_range, handle_max_duration_frac,
                    contraction_max, lows_hold_max):
    """Entry mechanism for THIS script - see module docstring for why it differs from
    dashboard.cup_handle._evaluate_handle (different entry-trigger timing: HIGH-based buy-stop,
    not CLOSE-based). Handle-rule checks use ONLY bars from C+1 up to the bar BEFORE the first
    High-breakout - if any rule fails there, no trade (the scan does not keep looking further)."""
    a_idx, c_idx, c_price = cand["a_idx"], cand["c_idx"], cand["c_price"]
    cup_depth = cand["cup_depth_points"]
    cup_duration = cand["cup_duration_bars"]
    n = len(H)
    max_handle_bars = int(cup_duration * handle_max_duration_frac)
    if max_handle_bars < HANDLE_MIN_BARS:
        return None
    t_limit = min(c_idx + 1 + max_handle_bars + 1, n)
    trigger_t = None
    for t in range(c_idx + 1, t_limit):
        if H[t] > c_price:
            trigger_t = t
            break
    if trigger_t is None:
        return None
    handle_bar_count = trigger_t - c_idx - 1
    if handle_bar_count < HANDLE_MIN_BARS:
        return None

    handle_positions = np.arange(c_idx + 1, trigger_t)
    handle_h = H[handle_positions]; handle_l = L[handle_positions]
    handle_o = O[handle_positions]; handle_c = C[handle_positions]
    handle_v = V[handle_positions]
    d_rel = int(np.argmin(handle_l))
    d_price = float(handle_l[d_rel])
    d_idx = int(handle_positions[d_rel])

    handle_depth_points = c_price - d_price
    if handle_depth_points <= 0:
        return None
    handle_depth = handle_depth_points / cup_depth
    if not (handle_depth_range[0] <= handle_depth <= handle_depth_range[1]):
        return None

    is_red = handle_c < handle_o
    drops = np.where(is_red, handle_o - handle_c, 0.0)
    if float(drops.max()) > HANDLE_MAX_SINGLE_BAR_FRAC * handle_depth_points:
        return None

    precup_start = c_idx - 5
    if precup_start < a_idx:
        return None
    precup_ranges = H[precup_start:c_idx] - L[precup_start:c_idx]
    avg_precup_range = float(precup_ranges.mean())
    handle_ranges = handle_h - handle_l
    avg_handle_range = float(handle_ranges.mean())
    contraction = avg_handle_range / avg_precup_range if avg_precup_range > 0 else np.nan
    if not (np.isfinite(contraction) and contraction <= contraction_max):
        return None

    half = handle_bar_count // 2
    running_min = np.inf
    new_low_count = 0
    for j in range(handle_bar_count):
        lo = handle_l[j]
        if j >= half and lo < running_min:
            new_low_count += 1
        if lo < running_min:
            running_min = lo
    if new_low_count > lows_hold_max:
        return None

    red_body = np.where(is_red, handle_o - handle_c, np.nan)
    fh_red, sh_red = red_body[:half], red_body[half:]
    fh_mean = np.nanmean(fh_red) if np.any(~np.isnan(fh_red)) else np.nan
    sh_mean = np.nanmean(sh_red) if np.any(~np.isnan(sh_red)) else np.nan
    red_shrink = (sh_mean / fh_mean) if (fh_mean and np.isfinite(fh_mean) and fh_mean > 0
                                          and np.isfinite(sh_mean)) else np.nan

    cup_volume = float(V[a_idx:c_idx + 1].sum())
    handle_volume = float(handle_v.sum())
    handle_vol_ratio = (handle_volume / cup_volume) if cup_volume > 0 else np.nan

    stop_price = d_price - TICK
    return dict(
        a_idx=int(a_idx), a_time=idx[a_idx], c_idx=int(c_idx), c_time=idx[c_idx], c_price=c_price,
        trigger_idx=int(trigger_t), trigger_time=idx[trigger_t],
        d_idx=d_idx, d_time=idx[d_idx], d_price=d_price, stop_price=stop_price,
        cup_depth_points=cup_depth, cup_depth_atr=cand["cup_depth_atr"],
        rim_match=cand["rim_match"], roundness_pct=cand["roundness_pct"],
        prior_trend_pct=cand["prior_trend_pct"], handle_depth=handle_depth,
        seller_contraction=float(contraction), seller_lows_hold_new_lows=int(new_low_count),
        seller_red_shrink=float(red_shrink) if np.isfinite(red_shrink) else np.nan,
        seller_handle_vol_ratio=float(handle_vol_ratio) if np.isfinite(handle_vol_ratio) else np.nan,
        measured_move_target=c_price + cup_depth,
    )


# ====================================================================== BASELINE ENTRY (naive)
def find_baseline_entry(s_idx, s_price, H, L, C, idx, max_scan=5000):
    n = len(H)
    t_limit = min(s_idx + 1 + max_scan, n)
    trigger_t = None
    for t in range(s_idx + 1, t_limit):
        if H[t] > s_price:
            trigger_t = t
            break
    if trigger_t is None or trigger_t <= s_idx + 1:
        return None  # no breakout found, or no bars between swing and breakout to set a stop
    between = L[s_idx + 1:trigger_t]
    d_price = float(between.min())
    stop_price = d_price - TICK
    # "measured move" has no literal cup-depth analogue for a naive swing breakout - the closest
    # parallel is the swing's own pre-breakout range (s_price - d_price), mirroring how cup depth
    # (A-B) measures the range leading into C.
    baseline_depth = s_price - d_price
    return dict(s_idx=int(s_idx), s_time=idx[s_idx], s_price=s_price,
                trigger_idx=int(trigger_t), trigger_time=idx[trigger_t],
                stop_price=stop_price, measured_move_target=s_price + baseline_depth)


# ========================================================================== EXIT SIMULATORS
def exit_fixed_bracket(entry_1m_pos, entry_price, stop_price, target_price):
    for p in range(entry_1m_pos + 1, n1):
        if L1[p] <= stop_price:
            return p, stop_price, "STOP"
        if H1[p] >= target_price:
            return p, target_price, "TARGET"
        if rth1659[p]:
            return p, C1[p], "TIME"
    p = n1 - 1
    return p, C1[p], "TIME"


def exit_30min_trail(entry_1m_pos, entry_price, stop_price, R):
    r_trigger = entry_price + R
    armed = False
    for p in range(entry_1m_pos + 1, n1):
        if L1[p] <= stop_price:
            return p, stop_price, "STOP"
        if not armed and H1[p] >= r_trigger:
            armed = True
        ts = idx1[p]
        if armed and ts.minute % 30 == 29:
            block_idx = find_30m_block(ts)
            if block_idx is not None and block_idx >= 1:
                prev_low = L30[block_idx - 1]
                close_p = C1[p]
                if close_p < prev_low:
                    return p, close_p, "TRAIL30"
        if rth1659[p]:
            return p, C1[p], "TIME"
    p = n1 - 1
    return p, C1[p], "TIME"


def exit_hammer_trail(entry_1m_pos, entry_price, stop_price, trail_activate):
    activate_level = entry_price + trail_activate
    armed = False
    for p in range(entry_1m_pos + 1, n1):
        if L1[p] <= stop_price:
            return p, stop_price, "STOP"
        if not armed and H1[p] >= activate_level:
            armed = True
        if armed and C1[p] < L1[p - 1]:
            return p, C1[p], "TRAIL_HAMMER"
        if rth1659[p]:
            return p, C1[p], "TIME"
    p = n1 - 1
    return p, C1[p], "TIME"


def make_exit_variants(tf):
    variants = []
    for mult in [1.0, 1.5, 2.0, 3.0]:
        variants.append((f"R x{mult}", lambda e, m=mult: exit_fixed_bracket(
            e["entry_1m_pos"], e["entry_price"], e["stop_price"], e["entry_price"] + m * e["R"])))
    variants.append(("Measured move", lambda e: exit_fixed_bracket(
        e["entry_1m_pos"], e["entry_price"], e["stop_price"], e["measured_move_target"])))
    for pts in FIXED_POINTS[tf]:
        variants.append((f"Fixed {pts}pts", lambda e, pts=pts: exit_fixed_bracket(
            e["entry_1m_pos"], e["entry_price"], e["stop_price"], e["entry_price"] + pts)))
    variants.append(("30min trail", lambda e: exit_30min_trail(
        e["entry_1m_pos"], e["entry_price"], e["stop_price"], e["R"])))
    for ta in TRAIL_ACTIVATE_VALUES:
        variants.append((f"Hammer trail {ta}pts", lambda e, ta=ta: exit_hammer_trail(
            e["entry_1m_pos"], e["entry_price"], e["stop_price"], ta)))
    return variants


NEIGHBOR_EXIT_NAMES = ["R x2.0", "R x3.0", "30min trail"]


def make_neighbor_exit_variants():
    """The 3 exits requested for the 10m/15m/30m neighbor-timeframe comparison - reuses the
    exact same underlying exit_fixed_bracket/exit_30min_trail functions as make_exit_variants
    above (no duplicate exit logic), just a smaller, fixed variant list that doesn't need a
    FIXED_POINTS entry for timeframes outside the main 1m/5m/15m set."""
    variants = [
        ("R x2.0", lambda e: exit_fixed_bracket(
            e["entry_1m_pos"], e["entry_price"], e["stop_price"], e["entry_price"] + 2.0 * e["R"])),
        ("R x3.0", lambda e: exit_fixed_bracket(
            e["entry_1m_pos"], e["entry_price"], e["stop_price"], e["entry_price"] + 3.0 * e["R"])),
        ("30min trail", lambda e: exit_30min_trail(
            e["entry_1m_pos"], e["entry_price"], e["stop_price"], e["R"])),
    ]
    assert [v[0] for v in variants] == NEIGHBOR_EXIT_NAMES
    return variants


def simulate_with_exit(entries, exit_fn):
    trades = []
    last_exit_pos = -1
    for e in entries:
        if e["entry_1m_pos"] <= last_exit_pos:
            continue
        exit_pos, exit_price, reason = exit_fn(e)
        pnl = _finalize_long(e["entry_price"], exit_price)
        trade = dict(e)
        trade.update(exit_pos=exit_pos, exit_time=idx1[exit_pos], exit_price=exit_price,
                      exit_reason=reason, pnl=pnl)
        trades.append(trade)
        last_exit_pos = exit_pos
    return trades


def metrics(trades):
    if not trades:
        return dict(n=0, win_rate=np.nan, pf=np.nan, net=0.0, max_dd=0.0,
                     avg_win=np.nan, avg_loss=np.nan, median_r=np.nan)
    pnls = np.array([t["pnl"] for t in trades])
    wins = pnls[pnls > 0]; losses = pnls[pnls < 0]
    gross_win = wins.sum() if len(wins) else 0.0
    gross_loss = -losses.sum() if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    eq = np.cumsum(pnls)
    running_max = np.maximum.accumulate(eq)
    max_dd = float((running_max - eq).max())
    r_points = np.array([t["entry_price"] - t["stop_price"] for t in trades])
    return dict(n=len(trades), win_rate=float((pnls > 0).mean() * 100),
                pf=float(pf), net=float(pnls.sum()), max_dd=max_dd,
                avg_win=float(wins.mean()) if len(wins) else np.nan,
                avg_loss=float(losses.mean()) if len(losses) else np.nan,
                median_r=float(np.median(r_points)))


def metrics_for_period(trades, period):
    if period == "ALL":
        sub = trades
    else:
        sub = [t for t in trades if assign_period(t["entry_time"]) == period]
    return metrics(sub)


def build_candidates_and_entries(tf, r):
    """Shared by the main 1m/5m/15m loop and the 10m/30m neighbor-timeframe section below - one
    implementation, not duplicated. Returns (cup_cands, pattern_entries, baseline_entries)."""
    O = r["Open"].to_numpy(float); H = r["High"].to_numpy(float)
    L = r["Low"].to_numpy(float); C = r["Close"].to_numpy(float)
    V = r["Volume"].to_numpy(float)
    idx = r.index
    print(f"{tf}: {len(r):,} bars")

    atr = atr_wilder(r, ATR_LENGTH_DEFAULT).to_numpy(float)
    pos, price, is_high = _detect_swings(H, L, atr, K_DEFAULT)
    cup_cands = _find_cup_candidates(
        H, L, C, atr, pos, price, is_high, idx,
        min_cup_depth_atr=MIN_CUP_DEPTH_ATR, rim_match_range=RIM_MATCH_RANGE,
        bottom_zone_frac=CUP_BOTTOM_ZONE_FRAC_DEFAULT, min_bottom_bars=CUP_MIN_BOTTOM_BARS_DEFAULT,
        min_left_bars=CUP_MIN_LEFT_BARS_DEFAULT, min_right_bars=CUP_MIN_RIGHT_BARS_DEFAULT)
    print(f"{tf}: {len(cup_cands):,} cup candidates (A/B/C)")

    coarse_minutes = COARSE_MINUTES[tf]
    pattern_entries = []
    for cand in cup_cands:
        e = find_cup_entry(cand, H, L, C, O, V, idx, HANDLE_DEPTH_RANGE,
                            HANDLE_MAX_DURATION_FRAC_DEFAULT, HANDLE_CONTRACTION_MAX_DEFAULT,
                            HANDLE_LOWS_HOLD_MAX_DEFAULT)
        if e is None:
            continue
        refined = refine_entry_to_1min(e["trigger_time"], coarse_minutes, e["c_price"])
        if refined is None:
            continue
        pos_1m, fill = refined
        e["entry_1m_pos"] = pos_1m
        e["entry_price"] = fill
        e["entry_time"] = idx1[pos_1m]
        e["R"] = e["entry_price"] - e["stop_price"]
        if e["R"] <= 0:
            continue
        e["session"] = session_of(e["entry_time"])
        pattern_entries.append(e)
    pattern_entries.sort(key=lambda e: e["entry_1m_pos"])
    print(f"{tf}: {len(pattern_entries):,} pattern entries (passed all handle rules at trigger time)")

    baseline_entries = []
    high_positions = np.where(is_high)[0]
    for li in high_positions:
        s_idx, s_price = int(pos[li]), float(price[li])
        e = find_baseline_entry(s_idx, s_price, H, L, C, idx)
        if e is None:
            continue
        refined = refine_entry_to_1min(e["trigger_time"], coarse_minutes, e["s_price"])
        if refined is None:
            continue
        pos_1m, fill = refined
        e["entry_1m_pos"] = pos_1m
        e["entry_price"] = fill
        e["entry_time"] = idx1[pos_1m]
        e["R"] = e["entry_price"] - e["stop_price"]
        if e["R"] <= 0:
            continue
        baseline_entries.append(e)
    baseline_entries.sort(key=lambda e: e["entry_1m_pos"])
    print(f"{tf}: {len(baseline_entries):,} baseline entries")
    return cup_cands, pattern_entries, baseline_entries


all_results = []       # one row per (timeframe, exit, kind, period)
pattern_trades_by_tf = {}
baseline_trades_by_tf = {}

for tf in TIMEFRAMES:
    hdr(f"TIMEFRAME {tf} - BUILDING CANDIDATES AND ENTRIES")
    r = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    cup_cands, pattern_entries, baseline_entries = build_candidates_and_entries(tf, r)

    pattern_trades_by_tf[tf] = {}
    baseline_trades_by_tf[tf] = {}
    for exit_name, exit_fn in make_exit_variants(tf):
        pattern_trades = simulate_with_exit(pattern_entries, exit_fn)
        baseline_trades = simulate_with_exit(baseline_entries, exit_fn)
        pattern_trades_by_tf[tf][exit_name] = pattern_trades
        baseline_trades_by_tf[tf][exit_name] = baseline_trades

        for kind, trades in [("PATTERN", pattern_trades), ("BASELINE", baseline_trades)]:
            for period in ["ALL", "2019-2021", "2022-2023"]:
                m = metrics_for_period(trades, period)
                all_results.append(dict(timeframe=tf, exit=exit_name, kind=kind, period=period, **m))

hdr("MAIN REPORT - pattern vs baseline, per timeframe x exit x period")
results_df = pd.DataFrame(all_results)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
for tf in TIMEFRAMES:
    hdr(f"[{tf}] RESULTS")
    print(results_df[results_df["timeframe"] == tf].drop(columns=["timeframe"]).to_string(index=False))
results_df.to_csv(ROOT / "research" / "cup_handle_trade_test_results.csv", index=False)
print("\nSaved research/cup_handle_trade_test_results.csv")

hdr("NET PNL BY YEAR - pattern vs baseline, per timeframe x exit")
year_rows = []
for tf in TIMEFRAMES:
    for exit_name, _ in make_exit_variants(tf):
        pattern_trades = pattern_trades_by_tf[tf][exit_name]
        for kind, trades in [("PATTERN", pattern_trades)]:
            by_year = {}
            for t in trades:
                y = t["entry_time"].year
                by_year.setdefault(y, []).append(t["pnl"])
            for y, pnls in sorted(by_year.items()):
                year_rows.append(dict(timeframe=tf, exit=exit_name, kind=kind, year=y,
                                       trades=len(pnls), net=float(np.sum(pnls))))
year_df = pd.DataFrame(year_rows)
print(year_df.to_string(index=False))
year_df.to_csv(ROOT / "research" / "cup_handle_trade_test_by_year.csv", index=False)
print("\nSaved research/cup_handle_trade_test_by_year.csv")

hdr("BEST EXIT PER TIMEFRAME (highest PATTERN PF among exits with >= "
    f"{MIN_TRADES_FOR_BEST} trades) - quintile breakdowns")
for tf in TIMEFRAMES:
    sub = results_df[(results_df["timeframe"] == tf) & (results_df["kind"] == "PATTERN") &
                      (results_df["period"] == "ALL") & (results_df["n"] >= MIN_TRADES_FOR_BEST)]
    if sub.empty:
        print(f"\n[{tf}] no exit has >= {MIN_TRADES_FOR_BEST} pattern trades - skipping quintile breakdown")
        continue
    best_row = sub.loc[sub["pf"].idxmax()]
    best_exit = best_row["exit"]
    print(f"\n[{tf}] BEST EXIT: {best_exit}  (n={int(best_row['n'])}, PF={best_row['pf']:.3f}, "
          f"net=${best_row['net']:,.2f})")
    trades = pattern_trades_by_tf[tf][best_exit]
    tdf = pd.DataFrame(trades)

    for measure in QUINTILE_MEASURES:
        valid = tdf[measure].dropna()
        if len(valid) < 10:
            print(f"  [{measure}] not enough non-NaN values ({len(valid)}) for quintiles - skipped")
            continue
        try:
            groups = pd.qcut(valid, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
        except ValueError:
            print(f"  [{measure}] could not form quintiles (too many duplicate values) - skipped")
            continue
        tdf_g = tdf.loc[valid.index].copy()
        tdf_g["_group"] = groups.astype(str)
        rows = []
        for g, gsub in tdf_g.groupby("_group"):
            m = metrics(gsub.to_dict("records"))
            rows.append(dict(group=g, n=m["n"], pf=m["pf"], net=m["net"]))
        print(f"  [{measure}]")
        print(pd.DataFrame(rows).sort_values("group").to_string(index=False))

    tod_rows = []
    for g, gsub in tdf.groupby("session"):
        m = metrics(gsub.to_dict("records"))
        tod_rows.append(dict(group=g, n=m["n"], pf=m["pf"], net=m["net"]))
    print("  [time of day]")
    order = ["18:00-03:00", "03:00-09:30", "09:30-10:30", "10:30-16:00"]
    tod_df = pd.DataFrame(tod_rows)
    tod_df["_ord"] = tod_df["group"].apply(lambda g: order.index(g) if g in order else 99)
    print(tod_df.sort_values("_ord").drop(columns="_ord").to_string(index=False))

# ============================================================ NEIGHBOR TIMEFRAMES (10m/30m)
hdr("NEIGHBOR TIMEFRAMES (10m, 15m, 30m) - R x2.0 / R x3.0 / 30min trail, pattern vs baseline")
NEIGHBOR_TIMEFRAMES = ["10m", "15m", "30m"]
neighbor_pattern_trades = {}
neighbor_baseline_trades = {}

for tf in NEIGHBOR_TIMEFRAMES:
    if tf in pattern_trades_by_tf:
        # 15m was already fully processed (all 12 exits) in the main loop above - reuse those
        # trade lists directly for the 3 exits needed here, no recomputation.
        neighbor_pattern_trades[tf] = {name: pattern_trades_by_tf[tf][name] for name in NEIGHBOR_EXIT_NAMES}
        neighbor_baseline_trades[tf] = {name: baseline_trades_by_tf[tf][name] for name in NEIGHBOR_EXIT_NAMES}
        continue
    hdr(f"TIMEFRAME {tf} - BUILDING CANDIDATES AND ENTRIES (neighbor-timeframe section)")
    r = resample_10m_or_30m(df1m, 10) if tf == "10m" else resample_ohlcv(df1m, tf)
    _cup_cands, pattern_entries, baseline_entries = build_candidates_and_entries(tf, r)
    neighbor_pattern_trades[tf] = {}
    neighbor_baseline_trades[tf] = {}
    for exit_name, exit_fn in make_neighbor_exit_variants():
        neighbor_pattern_trades[tf][exit_name] = simulate_with_exit(pattern_entries, exit_fn)
        neighbor_baseline_trades[tf][exit_name] = simulate_with_exit(baseline_entries, exit_fn)

neighbor_results = []
for tf in NEIGHBOR_TIMEFRAMES:
    for exit_name in NEIGHBOR_EXIT_NAMES:
        for kind, trades_dict in [("PATTERN", neighbor_pattern_trades), ("BASELINE", neighbor_baseline_trades)]:
            trades = trades_dict[tf][exit_name]
            for period in ["ALL", "2019-2021", "2022-2023"]:
                m = metrics_for_period(trades, period)
                neighbor_results.append(dict(timeframe=tf, exit=exit_name, kind=kind, period=period, **m))

neighbor_df = pd.DataFrame(neighbor_results)
for tf in NEIGHBOR_TIMEFRAMES:
    hdr(f"[{tf}] NEIGHBOR-TIMEFRAME RESULTS")
    print(neighbor_df[neighbor_df["timeframe"] == tf].drop(columns=["timeframe"]).to_string(index=False))
neighbor_df.to_csv(ROOT / "research" / "cup_handle_neighbor_timeframes.csv", index=False)
print("\nSaved research/cup_handle_neighbor_timeframes.csv")

hdr("NEIGHBOR TIMEFRAMES - NET PNL BY YEAR (pattern only)")
neighbor_year_rows = []
for tf in NEIGHBOR_TIMEFRAMES:
    for exit_name in NEIGHBOR_EXIT_NAMES:
        trades = neighbor_pattern_trades[tf][exit_name]
        by_year = {}
        for t in trades:
            y = t["entry_time"].year
            by_year.setdefault(y, []).append(t["pnl"])
        for y, pnls in sorted(by_year.items()):
            neighbor_year_rows.append(dict(timeframe=tf, exit=exit_name, kind="PATTERN", year=y,
                                            trades=len(pnls), net=float(np.sum(pnls))))
neighbor_year_df = pd.DataFrame(neighbor_year_rows)
print(neighbor_year_df.to_string(index=False))
neighbor_year_df.to_csv(ROOT / "research" / "cup_handle_neighbor_timeframes_by_year.csv", index=False)
print("\nSaved research/cup_handle_neighbor_timeframes_by_year.csv")

# ================================================================= TWO PRE-SET FILTERS
hdr("TWO PRE-SET FILTERS (median-split, FIXED IN ADVANCE from each timeframe's own R x3.0 "
    "pattern population - not optimized/tuned) - no time-of-day filtering")
filter_rows = []
filter_year_rows = []
for tf in NEIGHBOR_TIMEFRAMES:
    trades = neighbor_pattern_trades[tf]["R x3.0"]
    if not trades:
        print(f"[{tf}] no R x3.0 pattern trades - skipping filter analysis")
        continue
    tdf = pd.DataFrame(trades)
    median_depth = float(tdf["handle_depth"].median())
    median_vol = float(tdf["seller_handle_vol_ratio"].median())
    print(f"\n[{tf}] median handle_depth={median_depth:.4f}  "
          f"median seller_handle_vol_ratio={median_vol:.4f}  (n={len(tdf)})")

    masks = {
        "UNFILTERED": pd.Series(True, index=tdf.index),
        "SHALLOW HANDLE (depth < median)": tdf["handle_depth"] < median_depth,
        "QUIET HANDLE (vol ratio < median)": tdf["seller_handle_vol_ratio"] < median_vol,
        "BOTH (shallow AND quiet)": (tdf["handle_depth"] < median_depth) &
                                    (tdf["seller_handle_vol_ratio"] < median_vol),
    }
    for label, mask in masks.items():
        sub_trades = tdf[mask].to_dict("records")
        for period in ["ALL", "2019-2021", "2022-2023"]:
            m = metrics_for_period(sub_trades, period)
            filter_rows.append(dict(timeframe=tf, filter=label, period=period, **m))
        by_year = {}
        for t in sub_trades:
            y = t["entry_time"].year
            by_year.setdefault(y, []).append(t["pnl"])
        for y, pnls in sorted(by_year.items()):
            filter_year_rows.append(dict(timeframe=tf, filter=label, year=y,
                                          trades=len(pnls), net=float(np.sum(pnls))))

filter_df = pd.DataFrame(filter_rows)
for tf in NEIGHBOR_TIMEFRAMES:
    hdr(f"[{tf}] PRE-SET FILTER RESULTS (R x3.0)")
    sub = filter_df[filter_df["timeframe"] == tf].drop(columns=["timeframe"])
    print(sub[["filter", "period", "n", "win_rate", "pf", "net", "max_dd"]].to_string(index=False))
filter_df.to_csv(ROOT / "research" / "cup_handle_preset_filters.csv", index=False)
print("\nSaved research/cup_handle_preset_filters.csv")

hdr("PRE-SET FILTERS - NET PNL BY YEAR")
filter_year_df = pd.DataFrame(filter_year_rows)
print(filter_year_df.to_string(index=False))
filter_year_df.to_csv(ROOT / "research" / "cup_handle_preset_filters_by_year.csv", index=False)
print("\nSaved research/cup_handle_preset_filters_by_year.csv")

print("\nDone. Frozen snapshot used:", SNAPSHOT, "(vault-truncated to < 2024-01-01)")
