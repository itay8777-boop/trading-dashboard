"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
VAULT TEST - RUN ONCE. True out-of-sample validation: 2024-01-01 through the end of the frozen
snapshot, the region every prior research/cup_handle_*.py script explicitly reserved and never
touched. This script loads ONLY that region - index < 2024-01-01 is never read here at all, so
there is no possibility of re-touching 2019-2023 even by accident (the opposite truncation
direction from every other script in this family).

LOGIC: uses dashboard/cup_handle.py's detect logic directly (shared, unmodified, same final
settings as always: K=1.0, RIM_MATCH=+-0.40, BOTTOM_ZONE=0.25, MIN_BOTTOM_BARS=2, MIN_LEFT=2,
MIN_RIGHT=3, HANDLE_MAX_DURATION_FRAC=1.0, HANDLE_DEPTH_RANGE=[0.05,0.60],
SINGLE_BAR_MODE='drop', CONTRACTION_MAX=1.0, LOWS_HOLD_MAX=2). The entry/stop/cost mechanics
(find_cup_entry, find_baseline_entry, refine_entry_to_1min, exit_fixed_bracket, cost model) are
copied VERBATIM from research/cup_handle_trade_test.py - not re-derived, not touched, not
tuned - specifically so this is a true frozen-rule test, not a second implementation that could
quietly drift. research/cup_handle_trade_test.py itself is NOT imported (importing it as a
module would immediately re-run its entire 2019-2023 backtest, which "do not rerun anything on
2019-2023" rules out) and NOT edited.

MEDIAN HANDLE-DEPTH THRESHOLD (for the SECONDARY filter): extracted from the 2019-2023 15m R x3.0
pattern-trade population using this exact same copied logic, in a one-off read-only computation
against index < 2024-01-01 data only (never touching the vault) - NOT recomputed on vault data,
per the task's explicit instruction. The value: 0.41509327303561333 (198 trades) - printed again
below for the record.

TESTS (exit R x3.0 only, in all three cases):
  1. PRIMARY:   15m, no filter.
  2. SECONDARY: 15m, SHALLOW HANDLE filter (handle_depth < 0.41509327303561333, the fixed
     2019-2023 median above - not recomputed here).
  3. SUPPORT:   30m, no filter.
  Also: 15m BASELINE (naive zigzag swing-high breakouts) for reference.

PRE-SET PASS/FAIL CRITERIA (decided in advance, applied mechanically to whatever comes out):
  PRIMARY:   PF >= 1.15 AND net PnL > 0.
  SECONDARY: same test (PF >= 1.15 AND net > 0) AND its PF > PRIMARY's PF.
  SUPPORT:   PF >= 1.10.
No rule, threshold, or filter is changed after seeing the results.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

from dashboard.data import resample_ohlcv  # noqa: E402  (read-only reuse, not modified)
from dashboard.cup_handle import (atr_wilder, _detect_swings, _find_cup_candidates,  # noqa: E402
                                   K_DEFAULT, ATR_LENGTH_DEFAULT, MIN_CUP_DEPTH_ATR,
                                   RIM_MATCH_RANGE, HANDLE_DEPTH_RANGE,
                                   CUP_BOTTOM_ZONE_FRAC_DEFAULT, CUP_MIN_BOTTOM_BARS_DEFAULT,
                                   CUP_MIN_LEFT_BARS_DEFAULT, CUP_MIN_RIGHT_BARS_DEFAULT,
                                   HANDLE_MAX_DURATION_FRAC_DEFAULT, HANDLE_MIN_BARS,
                                   HANDLE_MAX_SINGLE_BAR_FRAC, HANDLE_CONTRACTION_MAX_DEFAULT,
                                   HANDLE_LOWS_HOLD_MAX_DEFAULT)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VAULT_START = pd.Timestamp("2024-01-01")  # inclusive lower bound - the ONLY region loaded here
TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 1.0
SLIP = SLIPPAGE_TICKS * TICK
MEDIAN_HANDLE_DEPTH_2019_2023 = 0.41509327303561333  # fixed, pre-set - see module docstring


def hdr(t):
    print("\n" + "=" * 130 + f"\n{t}\n" + "=" * 130)


def _finalize_long(entry_raw, exit_raw):
    entry_fill = entry_raw + SLIP
    exit_fill = exit_raw - SLIP
    return (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE


# ===================================================== LOAD THE FROZEN SNAPSHOT - VAULT ONLY
hdr("DATA SNAPSHOT (VAULT TEST: ONLY index >= 2024-01-01 is ever loaded here)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist.")
df_full = pd.read_parquet(SNAPSHOT)
print(f"Full snapshot bars: {len(df_full):,}  range: {df_full.index.min()} -> {df_full.index.max()}")
df1m = df_full[df_full.index >= VAULT_START]
print(f"VAULT bars (2024-01-01 onward, the ONLY data this script uses): {len(df1m):,}  "
      f"range: {df1m.index.min()} -> {df1m.index.max()}")
del df_full

O1 = df1m["Open"].to_numpy(float); H1 = df1m["High"].to_numpy(float)
L1 = df1m["Low"].to_numpy(float); C1 = df1m["Close"].to_numpy(float)
idx1 = df1m.index
n1 = len(df1m)
pos1_of_ts = {ts: i for i, ts in enumerate(idx1)}
rth1659 = (idx1.hour == 16) & (idx1.minute == 59)


# ============================================== COPIED VERBATIM FROM cup_handle_trade_test.py
# (not re-derived, not touched - see module docstring for why this isn't an import instead)
def refine_entry_to_1min(trigger_time, coarse_minutes, trigger_level_base):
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


def find_cup_entry(cand, H, L, C, O, V, idx, handle_depth_range, handle_max_duration_frac,
                    contraction_max, lows_hold_max):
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


def find_baseline_entry(s_idx, s_price, H, L, C, idx, max_scan=5000):
    n = len(H)
    t_limit = min(s_idx + 1 + max_scan, n)
    trigger_t = None
    for t in range(s_idx + 1, t_limit):
        if H[t] > s_price:
            trigger_t = t
            break
    if trigger_t is None or trigger_t <= s_idx + 1:
        return None
    between = L[s_idx + 1:trigger_t]
    d_price = float(between.min())
    stop_price = d_price - TICK
    baseline_depth = s_price - d_price
    return dict(s_idx=int(s_idx), s_time=idx[s_idx], s_price=s_price,
                trigger_idx=int(trigger_t), trigger_time=idx[trigger_t],
                stop_price=stop_price, measured_move_target=s_price + baseline_depth)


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
        return dict(n=0, win_rate=np.nan, pf=np.nan, net=0.0, max_dd=0.0)
    pnls = np.array([t["pnl"] for t in trades])
    wins = pnls[pnls > 0]; losses = pnls[pnls < 0]
    gross_win = wins.sum() if len(wins) else 0.0
    gross_loss = -losses.sum() if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    eq = np.cumsum(pnls)
    running_max = np.maximum.accumulate(eq)
    max_dd = float((running_max - eq).max())
    return dict(n=len(trades), win_rate=float((pnls > 0).mean() * 100),
                pf=float(pf), net=float(pnls.sum()), max_dd=max_dd)
# =========================================================================== END COPIED CODE


def build_entries(tf, r):
    O = r["Open"].to_numpy(float); H = r["High"].to_numpy(float)
    L = r["Low"].to_numpy(float); C = r["Close"].to_numpy(float)
    V = r["Volume"].to_numpy(float)
    idx = r.index
    coarse_minutes = {"15m": 15, "30m": 30}[tf]

    atr = atr_wilder(r, ATR_LENGTH_DEFAULT).to_numpy(float)
    pos, price, is_high = _detect_swings(H, L, atr, K_DEFAULT)
    cup_cands = _find_cup_candidates(
        H, L, C, atr, pos, price, is_high, idx,
        min_cup_depth_atr=MIN_CUP_DEPTH_ATR, rim_match_range=RIM_MATCH_RANGE,
        bottom_zone_frac=CUP_BOTTOM_ZONE_FRAC_DEFAULT, min_bottom_bars=CUP_MIN_BOTTOM_BARS_DEFAULT,
        min_left_bars=CUP_MIN_LEFT_BARS_DEFAULT, min_right_bars=CUP_MIN_RIGHT_BARS_DEFAULT)
    print(f"{tf}: {len(r):,} bars, {len(cup_cands):,} cup candidates")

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
        pattern_entries.append(e)
    pattern_entries.sort(key=lambda e: e["entry_1m_pos"])
    print(f"{tf}: {len(pattern_entries):,} pattern entries")

    baseline_entries = []
    for li in np.where(is_high)[0]:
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
    return pattern_entries, baseline_entries


def r3_exit(e):
    return exit_fixed_bracket(e["entry_1m_pos"], e["entry_price"], e["stop_price"],
                               e["entry_price"] + 3.0 * e["R"])


def by_year(trades):
    rows = []
    by_y = {}
    for t in trades:
        y = t["entry_time"].year
        by_y.setdefault(y, []).append(t["pnl"])
    for y, pnls in sorted(by_y.items()):
        rows.append(dict(year=y, trades=len(pnls), net=float(np.sum(pnls))))
    return pd.DataFrame(rows)


hdr("TIMEFRAME 15m")
pattern_entries_15, baseline_entries_15 = build_entries("15m", resample_ohlcv(df1m, "15m"))
hdr("TIMEFRAME 30m")
pattern_entries_30, baseline_entries_30 = build_entries("30m", resample_ohlcv(df1m, "30m"))

primary_trades = simulate_with_exit(pattern_entries_15, r3_exit)
secondary_trades = [t for t in primary_trades if t["handle_depth"] < MEDIAN_HANDLE_DEPTH_2019_2023]
support_trades = simulate_with_exit(pattern_entries_30, r3_exit)
baseline15_trades = simulate_with_exit(baseline_entries_15, r3_exit)

hdr(f"MEDIAN HANDLE-DEPTH THRESHOLD USED FOR SECONDARY (fixed from 2019-2023, NOT recomputed "
    f"on vault data): {MEDIAN_HANDLE_DEPTH_2019_2023}")

hdr("RESULTS - R x3.0 exit, vault data only (2024-01-01 onward)")
rows = []
for label, trades in [("PRIMARY (15m, no filter)", primary_trades),
                       ("SECONDARY (15m, shallow handle filter)", secondary_trades),
                       ("SUPPORT (30m, no filter)", support_trades),
                       ("15m BASELINE (swing-high breakout)", baseline15_trades)]:
    m = metrics(trades)
    rows.append(dict(version=label, **m))
results_df = pd.DataFrame(rows)
print(results_df.to_string(index=False))
results_df.to_csv(ROOT / "research" / "cup_handle_vault_test_results.csv", index=False)
print("\nSaved research/cup_handle_vault_test_results.csv")

hdr("NET PNL BY YEAR")
for label, trades in [("PRIMARY", primary_trades), ("SECONDARY", secondary_trades),
                       ("SUPPORT", support_trades), ("15m BASELINE", baseline15_trades)]:
    print(f"\n{label}:")
    print(by_year(trades).to_string(index=False))

hdr("PRE-SET PASS/FAIL (decided before this run, applied mechanically)")
m_primary = metrics(primary_trades)
m_secondary = metrics(secondary_trades)
m_support = metrics(support_trades)

primary_pass = (m_primary["pf"] >= 1.15) and (m_primary["net"] > 0)
secondary_base_pass = (m_secondary["pf"] >= 1.15) and (m_secondary["net"] > 0)
secondary_pass = secondary_base_pass and (m_secondary["pf"] > m_primary["pf"])
support_pass = m_support["pf"] >= 1.10

print(f"PRIMARY   : PF={m_primary['pf']:.3f} net=${m_primary['net']:,.2f}  "
      f"-> {'PASS' if primary_pass else 'FAIL'} (criterion: PF>=1.15 AND net>0)")
print(f"SECONDARY : PF={m_secondary['pf']:.3f} net=${m_secondary['net']:,.2f}  "
      f"-> {'PASS' if secondary_pass else 'FAIL'} "
      f"(criterion: PF>=1.15 AND net>0 AND PF>PRIMARY's PF={m_primary['pf']:.3f})")
print(f"SUPPORT   : PF={m_support['pf']:.3f} net=${m_support['net']:,.2f}  "
      f"-> {'PASS' if support_pass else 'FAIL'} (criterion: PF>=1.10)")

print("\nDone. Frozen snapshot used:", SNAPSHOT, "(VAULT TEST - only 2024-01-01 onward loaded)")
