"""
TEST ONLY - standalone research script. Does NOT modify any existing file, strategy, or the
dashboard; reads the MNQ 1m cache read-only via dashboard.data.load_full_history and the roll
table at data_cache/MNQ_rolls.json. Gap/roll-date detection and the cost-application function
are copied (not imported) from research/engulfing_swing_exit_test.py's conventions.

RANGE FORMATION: at bar t, the 30-bar window [t-29, t] forms a range if
(max(High) - min(Low)) / close[t] <= 0.10%, AND that window crosses no bar-to-bar time gap
(maintenance break / weekend / holiday - detected the same way as the earlier engulfing
scripts: the cache has no bars at all between 16:59 and 18:00 ET) and no contract-roll date.
RH/RL are fixed at the max high / min low of that window once formed.

RANGE LIFECYCLE (checked bar by bar after formation, "active" state):
  - low < RL           -> cancel (low-break), no trade.
  - high > RH:
      - close > RH      -> BREAKOUT bar B.
      - close <= RH     -> cancel (failure), no trade.
      (if a single bar satisfies both low<RL and close>RH, low-break is checked FIRST and
      wins - the range is cancelled before a breakout could be recorded; an explicit,
      documented tie-break for a rare/degenerate case.)
  - otherwise the range just stays active (can run longer than 30 minutes).

ENTRY: only on bar B+1. If high[B+1] > high[B], fill = open[B+1] if it gapped above high[B],
else fill = high[B] (a standard stop-entry). If high[B+1] does NOT exceed high[B], the setup is
cancelled - no trade, no retry on later bars.

IMPORTANT STRUCTURAL NOTE: "a new range can only be built from bars after a CANCEL OR TRADE
EXIT" - since exit timing depends on which (STOP, TRAIL_ACTIVATE) combination is active, the
entire range -> breakout -> entry -> exit sequence is simulated as a fully independent,
sequential pass over the data for EACH of the 6 grid combinations. The funnel counts therefore
differ slightly per combination (not one shared funnel), and are reported per combination.

EXIT (Hammer Swing trailing), scanned bar-by-bar from the entry bar (B+1) itself:
  - Entry bar (B+1) is special: NO low-based stop-out here (only a close-based one: exit if
    close[B+1] < stop). We separately count trades where B+1's low also touched the stop
    (an "ambiguous fill" diagnostic), whether or not that triggered an exit.
  - Subsequent bars, pre-activation: exit at the stop if a bar's low <= stop. Trailing
    activates the first time a bar's high >= entry_price + TRAIL_ACTIVATE. Same-bar tie
    (stop touched and activation threshold both met) -> stop wins.
  - Post-activation: starting from the bar AFTER the activation bar, exit at the close of the
    first bar where close < low of the previous bar (rolling swing-low trail).

Costs: $0.25/side commission + 2 ticks/side slippage (0.25pt tick) -> $2.50 round-trip total,
same convention as the other backtests in this project. MNQ multiplier $2/point. Long only.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 300)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

FORM_WINDOW = 30
RANGE_PCT_MAX = 0.001  # 0.10%
STOP_VARIANTS = ["RL", "low_B"]
TRAIL_ACTIVATE_LEVELS = [10, 15, 20]

MULT = 2.0
TICK = 0.25
COMMISSION_PER_SIDE = 0.25
SLIPPAGE_TICKS_PER_SIDE = 2

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 120 + f"\n{t}\n" + "=" * 120)


# ============================================================== load + confirm data
hdr("SETUP - DATA CONFIRMATION")
df = load_full_history("MNQ", "1m", extended_hours=True)
n = len(df)
print(f"path: data_cache/MNQ_1m_ext.parquet   bars: {n:,}   {df.index[0]} -> {df.index[-1]}")

idx = df.index
open_ = df["Open"].to_numpy(dtype=float)
high = df["High"].to_numpy(dtype=float)
low = df["Low"].to_numpy(dtype=float)
close = df["Close"].to_numpy(dtype=float)

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)
print(f"contract-roll dates loaded: {len(roll_dates)}   (table 'adjusted': {rolls.get('adjusted')})")

# gap flag: True at position j if bar j is NOT exactly 1 minute after bar j-1
time_diff_min = np.empty(n)
time_diff_min[0] = 1.0
time_diff_min[1:] = (idx[1:].values - idx[:-1].values) / np.timedelta64(1, "m")
has_gap_before = ~np.isclose(time_diff_min, 1.0, atol=1e-6)
has_gap_before[0] = True
print(f"bar-to-bar gaps (>1 minute apart) detected in the series: {int(has_gap_before.sum()):,}")

bar_date = idx.date
is_roll_day = np.array([d in roll_dates for d in bar_date])
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()

# ============================================================== precompute range-formation arrays (shared across all 6 combos)
hdr("PRECOMPUTING 30-BAR RANGE-FORMATION CONDITION (vectorized, shared across all grid combinations)")
close_s = pd.Series(close)
RH30 = pd.Series(high).rolling(FORM_WINDOW).max().to_numpy()
RL30 = pd.Series(low).rolling(FORM_WINDOW).min().to_numpy()
range_pct = (RH30 - RL30) / close
# internal gaps strictly inside [t-29, t] = the 29 adjacent-pair flags has_gap_before[t-28..t]
gap_in_window = pd.Series(has_gap_before.astype(int)).rolling(FORM_WINDOW - 1).sum().to_numpy()
roll_in_window = pd.Series(is_roll_day.astype(int)).rolling(FORM_WINDOW).sum().to_numpy()

range_formable = (
    (np.arange(n) >= FORM_WINDOW - 1)
    & (range_pct <= RANGE_PCT_MAX)
    & (gap_in_window == 0)
    & (roll_in_window == 0)
)
print(f"bars where a 30-bar range is formable: {int(np.nansum(range_formable)):,} of {n:,}")


# ============================================================== full sequential simulation, one independent pass per combo
def simulate(stop_variant: str, trail_activate: float):
    trades = []
    funnel = dict(ranges_formed=0, breakouts=0, failures=0, low_breaks=0, no_follow_through=0,
                  trades_taken=0, unresolved_at_data_end=0, ambiguous_entry_bar_fills=0)
    pos = FORM_WINDOW - 1
    while pos < n:
        # ---- SCANNING: find next formable range from pos forward
        while pos < n and not range_formable[pos]:
            pos += 1
        if pos >= n:
            break
        RH, RL = RH30[pos], RL30[pos]
        t_form = pos
        funnel["ranges_formed"] += 1

        # ---- ACTIVE: scan forward bar by bar for low-break / failure / breakout
        j = pos + 1
        outcome = None
        while j < n:
            if low[j] < RL:
                outcome = "low_break"
                break
            if high[j] > RH:
                if close[j] > RH:
                    outcome = "breakout"
                else:
                    outcome = "failure"
                break
            j += 1
        if outcome is None:
            funnel["unresolved_at_data_end"] += 1
            break

        if outcome == "low_break":
            funnel["low_breaks"] += 1
            pos = j + 1
            continue
        if outcome == "failure":
            funnel["failures"] += 1
            pos = j + 1
            continue

        # outcome == "breakout"
        B = j
        funnel["breakouts"] += 1
        Bp1 = B + 1
        if Bp1 >= n:
            funnel["unresolved_at_data_end"] += 1
            break
        if not (high[Bp1] > high[B]):
            funnel["no_follow_through"] += 1
            pos = Bp1 + 1
            continue

        # ---- ENTRY confirmed on B+1
        entry_pos = Bp1
        entry_price = open_[entry_pos] if open_[entry_pos] > high[B] else high[B]
        stop_level = RL if stop_variant == "RL" else low[B]
        activate_level = entry_price + trail_activate

        ambiguous = low[entry_pos] <= stop_level
        if ambiguous:
            funnel["ambiguous_entry_bar_fills"] += 1

        activated = False
        exit_pos, exit_reason = None, None
        k = entry_pos
        while k < n:
            if k == entry_pos:
                if close[k] < stop_level:
                    exit_pos, exit_reason = k, "STOP"
                    break
                if high[k] >= activate_level:
                    activated = True
                k += 1
                continue
            if not activated:
                if low[k] <= stop_level:
                    exit_pos, exit_reason = k, "STOP"
                    break
                if high[k] >= activate_level:
                    activated = True
                    k += 1
                    continue
                k += 1
            else:
                if close[k] < low[k - 1]:
                    exit_pos, exit_reason = k, "TRAIL"
                    break
                k += 1

        if exit_pos is None:
            funnel["unresolved_at_data_end"] += 1
            break

        funnel["trades_taken"] += 1
        exit_price = stop_level if exit_reason == "STOP" else close[exit_pos]
        raw_pnl_pts = exit_price - entry_price
        trades.append({
            "t_form": t_form, "B": B, "entry_pos": entry_pos, "date": idx[entry_pos].date(),
            "entry_ts": idx[entry_pos], "RH": RH, "RL": RL, "entry_price": entry_price,
            "stop_level": stop_level, "stop_dist_pts": entry_price - stop_level,
            "range_height_pts": RH - RL, "range_duration_bars": B - t_form,
            "exit_pos": exit_pos, "exit_reason": exit_reason, "bars_in_trade": exit_pos - entry_pos,
            "raw_pnl_pts": raw_pnl_pts, "ambiguous_entry_fill": ambiguous,
        })
        pos = exit_pos + 1

    return pd.DataFrame(trades), funnel


def apply_costs(raw_pnl_pts):
    rt_slip_pts = 2 * SLIPPAGE_TICKS_PER_SIDE * TICK
    pnl_pts = raw_pnl_pts - rt_slip_pts
    pnl_dollars = pnl_pts * MULT - 2 * COMMISSION_PER_SIDE
    return pnl_pts, pnl_dollars


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


def assign_session(entry_pos):
    m = minute_of_day[entry_pos]
    if m >= 18 * 60 or m < 3 * 60:
        return "18:00-03:00 ET"
    if 3 * 60 <= m < 9 * 60 + 30:
        return "03:00-09:30 ET"
    if 9 * 60 + 30 <= m < 10 * 60 + 30:
        return "09:30-10:30 ET"
    return "10:30-17:00 ET"


def assign_duration_bucket(dur_bars):
    if dur_bars <= 45:
        return "30-45 min"
    if dur_bars <= 90:
        return "45-90 min"
    return "90+ min"


def metrics(s):
    n_t = len(s)
    if n_t == 0:
        return dict(n_trades=0, win_rate_pct=np.nan, profit_factor=np.nan, net_pnl_dollars=0.0,
                    max_dd_dollars=0.0, avg_win_dollars=np.nan, avg_loss_dollars=np.nan,
                    avg_stop_dist_pts=np.nan, avg_range_height_pts=np.nan, avg_bars_in_trade=np.nan)
    wins = s[s["pnl_$"] > 0]
    losses = s[s["pnl_$"] < 0]
    gross_win = wins["pnl_$"].sum()
    gross_loss = -losses["pnl_$"].sum()
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    equity = s.sort_values("entry_pos")["pnl_$"].cumsum()
    running_max = equity.cummax()
    max_dd = float((running_max - equity).max()) if len(equity) else 0.0
    return dict(
        n_trades=n_t, win_rate_pct=100.0 * len(wins) / n_t, profit_factor=pf,
        net_pnl_dollars=s["pnl_$"].sum(), max_dd_dollars=max_dd,
        avg_win_dollars=wins["pnl_$"].mean() if len(wins) else np.nan,
        avg_loss_dollars=losses["pnl_$"].mean() if len(losses) else np.nan,
        avg_stop_dist_pts=s["stop_dist_pts"].mean(), avg_range_height_pts=s["range_height_pts"].mean(),
        avg_bars_in_trade=s["bars_in_trade"].mean(),
    )


# ============================================================== run all 6 combos
hdr("RUNNING 6 GRID COMBINATIONS (independent sequential passes)")
results = {}
for stop_variant in STOP_VARIANTS:
    for trail in TRAIL_ACTIVATE_LEVELS:
        trades, funnel = simulate(stop_variant, trail)
        if len(trades):
            trades["pnl_pts"], trades["pnl_$"] = apply_costs(trades["raw_pnl_pts"])
            trades["period"] = trades["date"].apply(assign_period)
            trades["session"] = trades["entry_pos"].apply(assign_session)
            trades["duration_bucket"] = trades["range_duration_bars"].apply(assign_duration_bucket)
        results[(stop_variant, trail)] = (trades, funnel)
        print(f"  STOP={stop_variant:6s} TRAIL_ACTIVATE={trail:3d}  trades={len(trades):,}  funnel={funnel}")

# ============================================================== sanity checks
hdr("SANITY CHECKS (STOP=RL, TRAIL_ACTIVATE=15)")
sample_trades, _ = results[("RL", 15)]
ok_order = (sample_trades["entry_pos"] > sample_trades["t_form"]).all() and \
           (sample_trades["B"] > sample_trades["t_form"]).all() and \
           (sample_trades["entry_pos"] == sample_trades["B"] + 1).all()
print(f"entry_pos == B+1 and B > t_form for every trade: {'OK' if ok_order else 'FAIL'}")
ok_stop_below_entry = (sample_trades["stop_level"] < sample_trades["entry_price"]).all()
print(f"stop_level < entry_price for every trade: {'OK' if ok_stop_below_entry else 'FAIL'}")
prev_exit = -1
ok_oneatatime = True
for _, row in sample_trades.sort_values("entry_pos").iterrows():
    if row["entry_pos"] <= prev_exit:
        ok_oneatatime = False
        break
    prev_exit = row["exit_pos"]
print(f"one-position-at-a-time / no-overlap enforced: {'OK' if ok_oneatatime else 'FAIL'}")
print(f"exit reason breakdown: {sample_trades['exit_reason'].value_counts().to_dict()}")
print(f"ambiguous entry-bar fills: {int(sample_trades['ambiguous_entry_fill'].sum())} of {len(sample_trades)}")

# ============================================================== spot-check: 2 random trades, hand-recomputed
hdr("SPOT-CHECK: 2 random trades, range/entry/exit recomputed by hand (STOP=RL, TRAIL_ACTIVATE=15)")
rng = np.random.default_rng(314)
for ri in rng.choice(len(sample_trades), size=2, replace=False):
    row = sample_trades.iloc[ri]
    t_form, B, entry_pos = int(row["t_form"]), int(row["B"]), int(row["entry_pos"])
    manual_RH = high[t_form - 29:t_form + 1].max()
    manual_RL = low[t_form - 29:t_form + 1].min()
    manual_entry = open_[entry_pos] if open_[entry_pos] > high[B] else high[B]
    stop_level = manual_RL
    activate_level = manual_entry + 15
    activated = False
    k = entry_pos
    manual_exit_pos, manual_reason = None, None
    while k < n:
        if k == entry_pos:
            if close[k] < stop_level:
                manual_exit_pos, manual_reason = k, "STOP"
                break
            if high[k] >= activate_level:
                activated = True
            k += 1
            continue
        if not activated:
            if low[k] <= stop_level:
                manual_exit_pos, manual_reason = k, "STOP"
                break
            if high[k] >= activate_level:
                activated = True
                k += 1
                continue
            k += 1
        else:
            if close[k] < low[k - 1]:
                manual_exit_pos, manual_reason = k, "TRAIL"
                break
            k += 1
    ok = (np.isclose(manual_RH, row["RH"]) and np.isclose(manual_RL, row["RL"])
          and np.isclose(manual_entry, row["entry_price"]) and manual_exit_pos == row["exit_pos"]
          and manual_reason == row["exit_reason"])
    print(f"  date={row['date']} t_form={t_form} B={B} entry_pos={entry_pos}  "
          f"manual: RH={manual_RH:.2f} RL={manual_RL:.2f} entry={manual_entry:.2f} "
          f"exit_pos={manual_exit_pos} reason={manual_reason}   "
          f"stored: RH={row['RH']:.2f} RL={row['RL']:.2f} entry={row['entry_price']:.2f} "
          f"exit_pos={row['exit_pos']} reason={row['exit_reason']}   {'OK' if ok else 'MISMATCH'}")

# ============================================================== funnel table
hdr("1. FUNNEL - PER COMBINATION (resumption point after a cancel/exit differs per combo, so these can differ slightly)")
funnel_rows = []
for (stop_variant, trail), (trades, funnel) in results.items():
    funnel_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, **funnel})
funnel_table = pd.DataFrame(funnel_rows)
print(funnel_table.to_string(index=False))

# ============================================================== main summary table
hdr("2+3. MAIN SUMMARY (overall stats) SORTED BY 2023-2026 PROFIT FACTOR, with IS/OOS")
main_rows = []
is_oos_rows = []
session_rows = []
duration_rows = []
for (stop_variant, trail), (trades, funnel) in results.items():
    overall = metrics(trades)
    oos_m = metrics(trades[trades["period"] == "2023-2026"]) if len(trades) else metrics(trades)
    is_m = metrics(trades[trades["period"] == "2019-2022"]) if len(trades) else metrics(trades)
    main_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, **overall, "oos_profit_factor": oos_m["profit_factor"]})
    is_oos_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, "period": "2019-2022", **is_m})
    is_oos_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, "period": "2023-2026", **oos_m})
    if len(trades):
        for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
            session_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, "session": sess,
                                  **metrics(trades[trades["session"] == sess])})
        for bucket in ["30-45 min", "45-90 min", "90+ min"]:
            duration_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, "duration_bucket": bucket,
                                   **metrics(trades[trades["duration_bucket"] == bucket])})
    else:
        for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
            session_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, "session": sess, **metrics(trades)})
        for bucket in ["30-45 min", "45-90 min", "90+ min"]:
            duration_rows.append({"STOP": stop_variant, "TRAIL_ACTIVATE": trail, "duration_bucket": bucket, **metrics(trades)})

main_table = pd.DataFrame(main_rows).sort_values("oos_profit_factor", ascending=False)
is_oos_table = pd.DataFrame(is_oos_rows)
session_table = pd.DataFrame(session_rows)
duration_table = pd.DataFrame(duration_rows)

print(main_table.to_string(index=False))

hdr("3. IN-SAMPLE (2019-2022) vs OUT-OF-SAMPLE (2023-2026)")
print(is_oos_table.to_string(index=False))

hdr("4. SESSION BREAKDOWN (by entry time, ET)")
print(session_table.to_string(index=False))

hdr("5. RANGE-DURATION BREAKDOWN (formation -> breakout bar B)")
print(duration_table.to_string(index=False))

# ============================================================== 3 sample trades for chart verification
hdr("3 SAMPLE TRADES (STOP=RL, TRAIL_ACTIVATE=15) FOR CHART VERIFICATION")
sample_for_display = sample_trades.sample(n=3, random_state=2026)[
    ["date", "entry_ts", "RH", "RL", "entry_price", "stop_level", "exit_pos", "exit_reason"]
].copy()
sample_for_display["exit_ts"] = sample_for_display["exit_pos"].apply(lambda p: idx[int(p)])
sample_for_display["exit_price"] = sample_for_display.apply(
    lambda r: r["stop_level"] if r["exit_reason"] == "STOP" else close[int(r["exit_pos"])], axis=1)
print(sample_for_display[["date", "entry_ts", "RH", "RL", "entry_price", "stop_level", "exit_ts", "exit_reason", "exit_price"]]
      .to_string(index=False))

# ============================================================== save
funnel_table.to_csv(OUT_DIR / "consolidation_breakout_funnel.csv", index=False)
main_table.to_csv(OUT_DIR / "consolidation_breakout_summary.csv", index=False)
is_oos_table.to_csv(OUT_DIR / "consolidation_breakout_is_oos.csv", index=False)
session_table.to_csv(OUT_DIR / "consolidation_breakout_session.csv", index=False)
duration_table.to_csv(OUT_DIR / "consolidation_breakout_duration.csv", index=False)
print(f"\n(tables saved to {OUT_DIR}/consolidation_breakout_*.csv)")
