"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
VAULT RULE: FROZEN SNAPSHOT truncated to [2019-01-01, 2023-12-31] immediately after loading -
nothing from 2024 onward ever enters any computation. D CANCEL RULE: OFF (find_pattern_entry_
cancel_off - the shared v3 detector's own non-causal D/E, same as the live chart and the
"Cup & Handle (built-in)" strategy). Costs: commission $1/side, slippage 2 ticks, MNQ=$2/point
(research/_cup_handle_v3_sim.py's module-level defaults - unchanged, used as-is).
PATTERN stream only (no baseline) - entry = C's high + 1 tick (breakout bar), stop = D's low -
1 tick, same as the "Cup & Handle (built-in)" strategy. R = entry_raw - stop_price (raw points,
pattern-geometry based - NOT fill/slippage-adjusted; used purely to size R-multiple thresholds
below, independent of cost modeling).

ONE OPEN TRADE AT A TIME per (timeframe x exit) - each exit variant determines its own entry
eligibility independently (a faster exit frees the next slot sooner), same convention as
cup_handle_v3_trade_test.py. Entries themselves (breakout bar, stop) are identical for every
exit variant - only the exit mechanics differ.

PART 1 - MFE / GIVEBACK (current exit: MA20 break armed after +10 points, i.e. EXIT2 from
cup_handle_v3_trade_test.py): for each trade, MFE_points = max(High) over [entry_1m_pos,
exit_pos] minus entry_raw (intrabar best favorable excursion, points, BEFORE/AT the actual
exit bar - a later, un-taken favorable move after exit is not counted). giveback_points =
MFE_points - realized_points (realized_points = exit_raw - entry_raw). Both also reported in
R (R = entry_raw - stop_price for that trade). reached_1R/2R/3R = MFE_points >= k*R at any
bar up to and including the exit bar (intrabar high touch, not necessarily the exit itself).

PART 2 - SEVEN EXITS (each independently simulated over the SAME entries/stops per timeframe):
  1. CURRENT       - MA20 break, armed after +10 points (EXIT2, unchanged from existing script).
  2. TARGET_1R/1.5R/2R/3R - fixed price target = entry_raw + mult*R; stop (D-based, fixed)
     checked every bar; same-bar stop-vs-target tie -> stop wins (stop checked first, matching
     every other exit in this codebase's own convention).
  3. MEASURED_MOVE - fixed price target = C + (A - B) (cup depth projected up from the
     breakout level); same stop-first tie-break as above.
  4. HAMMER_TRAIL_10/15/20 - after price has traded TRAIL_ACTIVATE points above entry (10, 15
     or 20 - three separate variants), exit at the close of the first 1-MINUTE bar whose close
     is below the PREVIOUS 1-minute bar's low (exactly as worded in the request - this is a
     close-vs-prior-low condition, not the identical-sounding but different low-vs-prior-low
     "swing_low_break" array used by the live "Hammer Swing Exit (built-in)" strategy; the two
     are related but not the same condition, so this is a fresh, explicit implementation, not
     an import from dashboard/strategy.py). D-stop stays active throughout.
  5. BAR30_TRAIL - after price has traded +1R above entry, from the entry bar's own 30-bar grid
     (blocks of 30 one-minute bars starting at the entry bar - adapted from First Hour
     Momentum's _bar30_trail_exit, which uses a fixed 10:30 ET grid; cup & handle entries occur
     at arbitrary times of day, so the grid is anchored to each trade's own entry instead),
     exit at the close of the first block whose close is below the PREVIOUS block's low.
     D-stop stays active throughout.
  6. PARTIAL_1R_MA20 - close 50% at a fixed target of entry_raw + 1R; the remaining 50% rides
     the plain MA20-break exit (no +10 arm gate - the always-on EXIT1 mechanic, since this exit
     has its own activation condition: the first leg's +1R fill) with its stop moved to
     breakeven (entry_raw) from that point on. If the D-stop is hit before +1R is ever reached,
     both halves exit together at the stop (no partial fill happened).
  7. BREAKEVEN_MA20 - full size; the D-stop (only) is active until price trades +1R above
     entry, then the stop moves to breakeven (entry_raw) and the plain MA20-break exit (EXIT1,
     no arm gate) becomes active for the remainder of the trade.
  All seven: forced close at that day's 16:59 ET bar if still open (same session-boundary
  convention as every other exit in this engagement).

REPORT per (timeframe x exit x period x GROSS/NET): trades, win rate, PF, net PnL, max
drawdown, avg win $, avg loss $. Split 2019-2021 vs 2022-2023 (plus ALL for a sanity-check
cross-reference against cup_handle_v3_trade_test.py's own EXIT2 numbers - exit #1 here must
reproduce those exactly). "Best exit" per timeframe is judged by NET PnL (same convention
cup_handle_v3_trade_test.py already uses for its own "better exit" pick) and is only named
best if it is the top NET-PnL exit in BOTH periods independently, not just overall.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 400)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

from dashboard.data import resample_ohlcv  # noqa: E402
from dashboard.cup_handle import detect_cup_handle  # noqa: E402
from research._cup_handle_v3_sim import (find_pattern_entry_cancel_off,  # noqa: E402
                                           build_tf_sma20_on_1m, simulate_exit, finalize_long,
                                           metrics, metrics_gross, TICK, SLIP,
                                           COMMISSION_PER_SIDE, MULTIPLIER)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VAULT_START = pd.Timestamp("2019-01-01")
VAULT_END = pd.Timestamp("2024-01-01")
TIMEFRAMES = ["1m", "5m", "15m"]
COARSE_MINUTES = {"1m": 1, "5m": 5, "15m": 15}

P1_START, P1_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
P2_START, P2_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")


def hdr(t):
    print("\n" + "=" * 140 + f"\n{t}\n" + "=" * 140)


def assign_period(d):
    d = pd.Timestamp(d)
    if P1_START <= d <= P1_END:
        return "2019-2021"
    if P2_START <= d <= P2_END:
        return "2022-2023"
    return None


# ================================================================= LOAD + VAULT-TRUNCATE
hdr("DATA SNAPSHOT (VAULT RULE: truncated to [2019-01-01, 2023-12-31] before any computation)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist.")
df1m_raw = pd.read_parquet(SNAPSHOT)
df1m = df1m_raw[(df1m_raw.index >= VAULT_START) & (df1m_raw.index < VAULT_END)].copy()
del df1m_raw
print(f"Vault-truncated 1m bars: {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

idx1 = df1m.index
H1 = df1m["High"].to_numpy(float)
L1 = df1m["Low"].to_numpy(float)
C1 = df1m["Close"].to_numpy(float)
n1 = len(df1m)
rth1659 = (idx1.hour == 16) & (idx1.minute == 59)
pos1_of_ts = {ts: i for i, ts in enumerate(idx1)}

# close[i] < low[i-1] on the 1-MINUTE array - shared by every timeframe's HAMMER_TRAIL exits
# (the request's own wording: "closes below the previous 1-min bar's low", independent of the
# pattern's own timeframe).
close_below_prev_low_1m = np.zeros(n1, dtype=bool)
close_below_prev_low_1m[1:] = C1[1:] < L1[:-1]


# ================================================================= BUILD PATTERN ENTRIES
def build_pattern_entries(tf, bars):
    H = bars["High"].to_numpy(float)
    idx = bars.index
    coarse_minutes = COARSE_MINUTES[tf]

    patterns = detect_cup_handle(bars, detection_version="v3")
    entries = []
    n_canceled = n_no_breakout = 0
    for p in patterns:
        e, reason = find_pattern_entry_cancel_off(p)
        if reason == "canceled":
            n_canceled += 1
            continue
        if e is None:
            n_no_breakout += 1
            continue
        breakout_tf_time = idx[e["entry_idx"]]
        entry_1m_pos = pos1_of_ts.get(breakout_tf_time)
        if entry_1m_pos is None:
            continue
        entry_1m_pos += coarse_minutes
        if entry_1m_pos >= n1:
            continue
        entries.append(dict(
            entry_1m_pos=entry_1m_pos, entry_time=idx1[entry_1m_pos], entry_raw=e["entry_raw"],
            stop_price=e["stop_price"], a_price=p["a_price"], b_price=p["b_price"],
            c_price=e["c_price"], d_price=e["d_price"],
            cup_duration_bars=p["cup_duration_bars"],
            handle_duration_bars=(e["entry_idx"] - e["c_idx"] - 1),
        ))
    entries.sort(key=lambda e: e["entry_1m_pos"])
    print(f"{tf}: {len(patterns):,} patterns -> {n_canceled:,} canceled, {n_no_breakout:,} "
          f"no-breakout, {len(entries):,} pattern entries")
    return entries


# ================================================================= PART 1: MFE / GIVEBACK
def exit_current(entry, sma_on_1m):
    """EXIT2 from cup_handle_v3_trade_test.py - MA20 break, armed after +10 points."""
    exit_pos, exit_raw, reason = simulate_exit(
        entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"], idx1, H1, L1, C1,
        sma_on_1m, rth1659, n1, require_arm_points=10.0)
    return exit_pos, exit_raw, reason


def mfe_giveback_row(entry, exit_pos):
    r = entry["entry_raw"] - entry["stop_price"]
    seg_hi = H1[entry["entry_1m_pos"]: exit_pos + 1]
    mfe_points = float(seg_hi.max()) - entry["entry_raw"] if len(seg_hi) else 0.0
    return r, mfe_points


# ================================================================= PART 2: SEVEN EXITS
def exit_target(entry, mult):
    start, entry_raw, stop = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    r = entry_raw - stop
    target = entry_raw + mult * r
    for t in range(start, n1):
        if L1[t] <= stop:
            return t, stop, "STOP"
        if H1[t] >= target:
            return t, target, "TARGET"
        if rth1659[t]:
            return t, C1[t], "EOD"
    return n1 - 1, C1[n1 - 1], "EOD"


def exit_measured_move(entry):
    start, entry_raw, stop = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    target = entry["c_price"] + (entry["a_price"] - entry["b_price"])
    for t in range(start, n1):
        if L1[t] <= stop:
            return t, stop, "STOP"
        if H1[t] >= target:
            return t, target, "TARGET"
        if rth1659[t]:
            return t, C1[t], "EOD"
    return n1 - 1, C1[n1 - 1], "EOD"


def exit_hammer_trail(entry, trail_activate):
    start, entry_raw, stop = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    arm_level = entry_raw + trail_activate
    armed = False
    for t in range(start, n1):
        if L1[t] <= stop:
            return t, stop, "STOP"
        if not armed:
            if H1[t] >= arm_level:
                armed = True
            if rth1659[t]:
                return t, C1[t], "EOD"
            continue
        if close_below_prev_low_1m[t]:
            return t, C1[t], "HAMMER_TRAIL"
        if rth1659[t]:
            return t, C1[t], "EOD"
    return n1 - 1, C1[n1 - 1], "EOD"


def exit_bar30_trail(entry):
    start, entry_raw, stop = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    r = entry_raw - stop
    arm_level = entry_raw + r
    armed = False
    for t in range(start, n1):
        if L1[t] <= stop:
            return t, stop, "STOP"
        if not armed and H1[t] >= arm_level:
            armed = True
        block_len = t - start + 1
        if block_len % 30 == 0:
            block_idx = block_len // 30 - 1
            if armed and block_idx >= 1:
                prev_start = start + 30 * (block_idx - 1)
                prev_end = start + 30 * block_idx  # exclusive
                prev_low = float(L1[prev_start:prev_end].min())
                if C1[t] < prev_low:
                    return t, C1[t], "TRAIL30"
        if rth1659[t]:
            return t, C1[t], "EOD"
    return n1 - 1, C1[n1 - 1], "EOD"


def exit_breakeven_ma20(entry):
    """Plain MA20-break (EXIT1 mechanic, no arm gate) once armed by +1R; stop moves to
    breakeven (entry_raw) at the same moment. Before +1R, only the D-stop is active."""
    start, entry_raw, stop0 = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    r = entry_raw - stop0
    arm_level = entry_raw + r
    armed = False
    stop = stop0
    warning_idx = warning_low = None
    for t in range(start, n1):
        if L1[t] <= stop:
            return t, stop, "STOP"
        if not armed:
            if H1[t] >= arm_level:
                armed = True
                stop = entry_raw
            if rth1659[t]:
                return t, C1[t], "EOD"
            continue
        if warning_idx is not None and L1[t] < warning_low:
            return t, warning_low - TICK, "MA20"
        sma_t = SMA_CTX[t]
        if np.isfinite(sma_t):
            if C1[t] < sma_t:
                warning_idx, warning_low = t, L1[t]
            elif C1[t] > sma_t and warning_idx is not None:
                warning_idx, warning_low = None, None
        if rth1659[t]:
            return t, C1[t], "EOD"
    return n1 - 1, C1[n1 - 1], "EOD"


def simulate_partial_1r_ma20(entry):
    """Returns (exit_pos_final, pnl, reason, bars_in_trade, leg1_taken, leg1_raw, leg2_raw).
    Leg1 (50%) at entry_raw+1R; if hit, leg2 (50%) then rides plain MA20-break with stop at
    breakeven. leg1_raw is None when leg1 was never taken (both halves exit together at
    leg2_raw). pnl is the true NET (cost-included) pnl; leg1_raw/leg2_raw are RAW (cost-free)
    prices for the caller to derive a true GROSS pnl from, same convention as every other
    exit's exit_raw field."""
    start, entry_raw, stop0 = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    r = entry_raw - stop0
    leg1_target = entry_raw + r
    leg1_taken = False
    leg1_exit_raw = None
    stop = stop0
    warning_idx = warning_low = None

    def net_pnl(leg1_raw, leg2_raw):
        entry_fill = entry_raw + SLIP
        if leg1_raw is None:
            exit_fill = leg2_raw - SLIP
            return (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        leg1_fill = leg1_raw - SLIP
        leg2_fill = leg2_raw - SLIP
        return ((leg1_fill - entry_fill) * 0.5 + (leg2_fill - entry_fill) * 0.5) * MULTIPLIER \
            - 2 * COMMISSION_PER_SIDE

    for t in range(start, n1):
        if L1[t] <= stop:
            if not leg1_taken:
                return t, net_pnl(None, stop), "STOP", t - start, False, None, stop
            return t, net_pnl(leg1_exit_raw, stop), "STOP_AFTER_PARTIAL", t - start, True, \
                leg1_exit_raw, stop
        if not leg1_taken:
            if H1[t] >= leg1_target:
                leg1_taken = True
                leg1_exit_raw = leg1_target
                stop = entry_raw  # breakeven on the remainder
            if rth1659[t]:
                return t, net_pnl(None, C1[t]), "EOD", t - start, False, None, C1[t]
            continue
        if warning_idx is not None and L1[t] < warning_low:
            exit2_raw = warning_low - TICK
            return t, net_pnl(leg1_exit_raw, exit2_raw), "MA20_AFTER_PARTIAL", t - start, True, \
                leg1_exit_raw, exit2_raw
        sma_t = SMA_CTX[t]
        if np.isfinite(sma_t):
            if C1[t] < sma_t:
                warning_idx, warning_low = t, L1[t]
            elif C1[t] > sma_t and warning_idx is not None:
                warning_idx, warning_low = None, None
        if rth1659[t]:
            exit2_raw = C1[t]
            return t, net_pnl(leg1_exit_raw, exit2_raw), "EOD_AFTER_PARTIAL", t - start, True, \
                leg1_exit_raw, exit2_raw
    t = n1 - 1
    exit2_raw = C1[t]
    leg1_r = leg1_exit_raw if leg1_taken else None
    return t, net_pnl(leg1_r, exit2_raw), "EOD", t - start, leg1_taken, leg1_r, exit2_raw


# ================================================================= STREAM SIMULATION
def simulate_stream(entries, exit_fn):
    trades = []
    last_exit_pos = -1
    for e in entries:
        if e["entry_1m_pos"] <= last_exit_pos:
            continue
        exit_pos, exit_raw, reason = exit_fn(e)
        pnl = finalize_long(e["entry_raw"], exit_raw)
        trade = dict(e)
        trade.update(exit_pos=exit_pos, exit_time=idx1[exit_pos], exit_raw=exit_raw,
                      exit_reason=reason, pnl=pnl, bars_in_trade=exit_pos - e["entry_1m_pos"])
        trades.append(trade)
        last_exit_pos = exit_pos
    return trades


def simulate_stream_partial(entries):
    trades = []
    last_exit_pos = -1
    for e in entries:
        if e["entry_1m_pos"] <= last_exit_pos:
            continue
        exit_pos, pnl, reason, bars_in_trade, leg1_taken, leg1_raw, leg2_raw = \
            simulate_partial_1r_ma20(e)
        trade = dict(e)
        # exit_raw: RAW (cost-free) blended price such that (exit_raw-entry_raw)*MULTIPLIER
        # equals the TRUE gross pnl (metrics_gross() recomputes pnl from this field directly,
        # with no cost subtraction - same convention as every other exit) - the two legs have
        # equal 0.5 weights, so the blend is a plain average of leg1_raw/leg2_raw.
        exit_raw_gross_equiv = (leg1_raw + leg2_raw) / 2.0 if leg1_raw is not None else leg2_raw
        trade.update(exit_pos=exit_pos, exit_time=idx1[exit_pos], exit_raw=exit_raw_gross_equiv,
                      exit_reason=reason, pnl=pnl, bars_in_trade=bars_in_trade,
                      leg1_taken=leg1_taken)
        trades.append(trade)
        last_exit_pos = exit_pos
    return trades


EXIT_SPECS = [
    ("CURRENT_MA20_ARM10", None),  # handled specially (needs sma_on_1m, built per tf)
    ("TARGET_1R", lambda e: exit_target(e, 1.0)),
    ("TARGET_1.5R", lambda e: exit_target(e, 1.5)),
    ("TARGET_2R", lambda e: exit_target(e, 2.0)),
    ("TARGET_3R", lambda e: exit_target(e, 3.0)),
    ("MEASURED_MOVE", exit_measured_move),
    ("HAMMER_TRAIL_10", lambda e: exit_hammer_trail(e, 10.0)),
    ("HAMMER_TRAIL_15", lambda e: exit_hammer_trail(e, 15.0)),
    ("HAMMER_TRAIL_20", lambda e: exit_hammer_trail(e, 20.0)),
    ("BAR30_TRAIL", exit_bar30_trail),
    ("BREAKEVEN_MA20", None),  # handled specially (needs SMA_CTX global)
    ("PARTIAL_1R_MA20", None),  # handled specially (simulate_stream_partial)
]

all_trades_by_tf_exit = {}
mfe_rows = []

for tf in TIMEFRAMES:
    hdr(f"TIMEFRAME {tf} - BUILDING ENTRIES")
    bars = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    entries = build_pattern_entries(tf, bars)
    sma_on_1m = build_tf_sma20_on_1m(bars, idx1, tf_minutes=COARSE_MINUTES[tf]).to_numpy(float)
    SMA_CTX = sma_on_1m  # module-global used by exit_breakeven_ma20 / simulate_partial_1r_ma20

    all_trades_by_tf_exit[tf] = {}
    for name, fn in EXIT_SPECS:
        if name == "CURRENT_MA20_ARM10":
            trades = simulate_stream(entries, lambda e: exit_current(e, sma_on_1m))
        elif name == "BREAKEVEN_MA20":
            trades = simulate_stream(entries, exit_breakeven_ma20)
        elif name == "PARTIAL_1R_MA20":
            trades = simulate_stream_partial(entries)
        else:
            trades = simulate_stream(entries, fn)
        all_trades_by_tf_exit[tf][name] = trades
        print(f"  {name}: {len(trades):,} trades")

    # ---- PART 1: MFE / giveback, using CURRENT exit's own trades ----
    for tr in all_trades_by_tf_exit[tf]["CURRENT_MA20_ARM10"]:
        r, mfe_points = mfe_giveback_row(tr, tr["exit_pos"])
        realized_points = tr["exit_raw"] - tr["entry_raw"]
        giveback_points = mfe_points - realized_points
        mfe_rows.append(dict(
            timeframe=tf, r=r, mfe_points=mfe_points, realized_points=realized_points,
            giveback_points=giveback_points,
            mfe_R=(mfe_points / r if r > 0 else np.nan),
            giveback_R=(giveback_points / r if r > 0 else np.nan),
            reached_1R=(mfe_points >= 1.0 * r) if r > 0 else False,
            reached_2R=(mfe_points >= 2.0 * r) if r > 0 else False,
            reached_3R=(mfe_points >= 3.0 * r) if r > 0 else False,
        ))

# ================================================================= PART 1 REPORT
hdr("PART 1 - MFE / GIVEBACK (current exit: MA20 break, armed after +10 points)")
mfe_df = pd.DataFrame(mfe_rows)
for tf in TIMEFRAMES:
    sub = mfe_df[mfe_df["timeframe"] == tf]
    if sub.empty:
        print(f"\n[{tf}] no trades")
        continue
    print(f"\n[{tf}] n={len(sub):,}")
    print(f"  MFE (points):      median={sub['mfe_points'].median():.2f}  "
          f"p75={sub['mfe_points'].quantile(0.75):.2f}")
    print(f"  MFE (R):           median={sub['mfe_R'].median():.3f}  "
          f"p75={sub['mfe_R'].quantile(0.75):.3f}")
    print(f"  Giveback (points): median={sub['giveback_points'].median():.2f}  "
          f"p75={sub['giveback_points'].quantile(0.75):.2f}")
    print(f"  Giveback (R):      median={sub['giveback_R'].median():.3f}  "
          f"p75={sub['giveback_R'].quantile(0.75):.3f}")
    print(f"  Reached +1R: {sub['reached_1R'].mean() * 100:.1f}%   "
          f"+2R: {sub['reached_2R'].mean() * 100:.1f}%   "
          f"+3R: {sub['reached_3R'].mean() * 100:.1f}%")
mfe_df.to_csv(ROOT / "research" / "cup_handle_v3_exit_lab_mfe.csv", index=False)
print("\nSaved research/cup_handle_v3_exit_lab_mfe.csv")

# ================================================================= PART 2 REPORT
hdr("PART 2 - SEVEN EXITS, per timeframe x exit x period x GROSS/NET")
exit_names = [name for name, _ in EXIT_SPECS]
rows = []
for tf in TIMEFRAMES:
    for name in exit_names:
        trades = all_trades_by_tf_exit[tf][name]
        for period in ["ALL", "2019-2021", "2022-2023"]:
            sub = trades if period == "ALL" else \
                [t for t in trades if assign_period(t["entry_time"]) == period]
            m_net = metrics(sub)
            m_gross = metrics_gross(sub)
            rows.append(dict(timeframe=tf, exit=name, period=period, cost="NET", **m_net))
            rows.append(dict(timeframe=tf, exit=name, period=period, cost="GROSS", **m_gross))

results_df = pd.DataFrame(rows)
cols = ["timeframe", "exit", "period", "cost", "n", "win_rate", "pf", "net", "max_dd",
        "avg_win", "avg_loss"]
for tf in TIMEFRAMES:
    hdr(f"[{tf}] PART 2 RESULTS")
    print(results_df[(results_df["timeframe"] == tf)][cols].drop(columns=["timeframe"])
          .to_string(index=False))
results_df.to_csv(ROOT / "research" / "cup_handle_v3_exit_lab_results.csv", index=False)
print("\nSaved research/cup_handle_v3_exit_lab_results.csv")

hdr("BEST EXIT PER TIMEFRAME (highest NET PnL) - must win in BOTH periods independently")
for tf in TIMEFRAMES:
    best_p1 = results_df[(results_df["timeframe"] == tf) & (results_df["period"] == "2019-2021") &
                          (results_df["cost"] == "NET")]
    best_p2 = results_df[(results_df["timeframe"] == tf) & (results_df["period"] == "2022-2023") &
                          (results_df["cost"] == "NET")]
    if best_p1.empty or best_p2.empty or best_p1["n"].sum() == 0 or best_p2["n"].sum() == 0:
        print(f"\n[{tf}] not enough trades in one of the two periods - can't judge")
        continue
    top1 = best_p1.loc[best_p1["net"].idxmax()]
    top2 = best_p2.loc[best_p2["net"].idxmax()]
    if top1["exit"] == top2["exit"]:
        print(f"\n[{tf}] BEST EXIT: {top1['exit']}  "
              f"(2019-2021: n={int(top1['n'])} net=${top1['net']:,.2f} pf={top1['pf']:.3f}; "
              f"2022-2023: n={int(top2['n'])} net=${top2['net']:,.2f} pf={top2['pf']:.3f})")
    else:
        print(f"\n[{tf}] NO SINGLE BEST EXIT - top by NET PnL differs per period "
              f"(2019-2021: {top1['exit']} ${top1['net']:,.2f}; "
              f"2022-2023: {top2['exit']} ${top2['net']:,.2f})")

print("\nDone. Frozen snapshot used:", SNAPSHOT, "(vault-truncated to [2019-01-01, 2023-12-31])")
