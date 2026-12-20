"""
INDEPENDENT VERIFICATION - standalone, read-only script. Does NOT modify the dashboard, any
strategy, or dashboard/vwap.py. Re-implements the "Streak Small Body (built-in)" backtest from
scratch, directly from the spec, WITHOUT importing or calling
dashboard.strategy.run_streak_small_body_backtest - the only thing shared with the dashboard
engine is load_full_history() itself (the data source) and MNQ's tick size (0.25, stated
directly, not imported). Everything else - trigger detection, the waiting/replacement/
cancellation entry logic, the trailing-exit state machine, the gap/roll-skip logic, the cost
application - is written independently here, so a trade-count/PnL match against the dashboard is
a genuine cross-check, not the same code running twice. The dashboard engine is imported exactly
once, at the very end, purely as the comparison target.

Reads the MNQ 1m cache read-only via dashboard.data.load_full_history. DATA: full history,
extended hours (cache actually starts 2019-05-05, not Jan 2019, and keeps growing with the live
feed - re-running this script later will show more/different trades than a prior run; that is
data drift, not a logic difference).

SPEC (restated independently, not copy-pasted from strategy.py):
  SMA20 = close.rolling(20).mean() - plain, not session-reset.
  body[i] = abs(close[i] - open[i]).
  Trigger bar t - all must hold:
    1. Down streak: low[i] < low[i-1] for every i in [t-MIN_STREAK, t-1] (at least MIN_STREAK in
       a row). Bar t itself may also make a lower low - allowed, not required.
    2. Small body: body[t] <= BODY_RATIO * body[t-1], and body[t-1] > 0.
    3. close[t] < SMA20[t].
    Every bar from t-MIN_STREAK-1 to t must be in the same session, no >1-minute gap, no
    contract-roll date. No triggers within SKIP_FIRST_MINUTES of the 18:00 ET session reset.
  Waiting for entry (checked bar by bar, after bar t closes):
    high[bar] > high[t] -> enter long at high[t] (or that bar's open if it opened above high[t]).
    low[bar] < low[t] before that -> cancel, no trade.
    Both on the same bar -> cancel (conservative).
    A newer bar that is itself a valid trigger REPLACES the pending one at any point while
      waiting - even if the old one hadn't been broken yet.
    Cancelled unconditionally at session end (16:59 ET).
    One position at a time - triggers while in a trade are ignored.
  Exit (Hammer Swing trailing):
    Stop = low[t_trigger] - STOP_BUFFER_TICKS * 0.25 (t_trigger = the trigger bar that was
      finally confirmed into the trade, which may differ from the first candidate if replaced).
    Before activation: exit at the stop if a bar's low <= stop.
    Trailing activates the first time a bar's high >= entry + TRAIL_ACTIVATE.
    After activation: exit at the close of the first bar where that bar's low < the previous
      bar's low (the same swing-low-break convention used throughout this project, including the
      original, pre-existing run_hammer_swing_exit_backtest) - no stop floor from there on.
    A bar touching both stop and activation -> stop wins.
    Entry bar itself: exits only on close < stop (not a low touch).
    Any open position force-closed at the 16:59 ET bar, at that bar's close.
  Costs: slippage (SLIPPAGE_TICKS * TICK) worsens both fills (entry higher, exit lower);
    commission COMMISSION_PER_SIDE charged twice per trade. MULTIPLIER $ per point.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history
from dashboard.vwap import session_date_series

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

MIN_STREAK = 5
BODY_RATIO = 0.5
STOP_BUFFER_TICKS = 1.0
TRAIL_ACTIVATE = 10.0
SKIP_FIRST_MINUTES = 30.0

CASH = 100_000.0
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
TICK = 0.25
COMMISSION_PER_SIDE = 0.25

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 112 + f"\n{t}\n" + "=" * 112)


def assign_session(minute_of_day_val):
    m = minute_of_day_val
    if m >= 18 * 60 or m < 3 * 60:
        return "18:00-03:00 ET"
    if 3 * 60 <= m < 9 * 60 + 30:
        return "03:00-09:30 ET"
    if 9 * 60 + 30 <= m < 10 * 60 + 30:
        return "09:30-10:30 ET"
    return "10:30-17:00 ET"


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


hdr("LOAD DATA + SMA20")
df = load_full_history("MNQ", "1m", extended_hours=True)
n = len(df)
print(f"bars: {n:,}   {df.index[0]} -> {df.index[-1]}")

idx = df.index
times = idx.to_numpy()
open_ = df["Open"].to_numpy(dtype=float)
high = df["High"].to_numpy(dtype=float)
low = df["Low"].to_numpy(dtype=float)
close = df["Close"].to_numpy(dtype=float)
sma = pd.Series(close).rolling(20).mean().to_numpy()
body = np.abs(close - open_)
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()

# gap/roll-skip - own implementation, same convention as the other research scripts here.
time_diff_min = np.empty(n)
time_diff_min[0] = 1.0
time_diff_min[1:] = (times[1:] - times[:-1]) / np.timedelta64(1, "m")
has_gap = ~np.isclose(time_diff_min, 1.0, atol=1e-6)
has_gap[0] = True

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)
is_roll = np.array([d in roll_dates for d in idx.date])

sess_date = session_date_series(idx).to_numpy()
is_1659 = (idx.hour.to_numpy() == 16) & (idx.minute.to_numpy() == 59)
mins_since_start = (times - (sess_date - np.timedelta64(6, "h"))) / np.timedelta64(1, "m")

contiguous_pair = np.zeros(n, dtype=bool)
contiguous_pair[1:] = (
    (sess_date[1:] == sess_date[:-1]) & (~has_gap[1:]) & (~is_roll[1:]) & (~is_roll[:-1])
)
reset = ~contiguous_pair
group_start = np.zeros(n, dtype=np.int64)
nz = np.where(reset)[0]
group_start[nz] = nz
group_start = np.maximum.accumulate(group_start)
valid_run = np.arange(n) - group_start

hdr("TRIGGER DETECTION (own run-length implementation)")
lower_low_step = np.zeros(n, dtype=bool)
lower_low_step[1:] = low[1:] < low[:-1]
lower_low_step_prev = np.zeros(n, dtype=bool)
lower_low_step_prev[1:] = lower_low_step[:-1]
start_of_run = lower_low_step & (~contiguous_pair | ~lower_low_step_prev)
group_id2 = np.cumsum(start_of_run)
group_start2 = np.zeros(n, dtype=np.int64)
nz2 = np.where(start_of_run)[0]
group_start2[nz2] = nz2
group_start2 = np.maximum.accumulate(group_start2)
run_pos2 = np.arange(n) - group_start2 + 1
streak = np.where(lower_low_step, run_pos2, 0)

down_streak_ok = np.zeros(n, dtype=bool)
down_streak_ok[1:] = streak[:-1] >= MIN_STREAK

body_prev = np.zeros(n)
body_prev[1:] = body[:-1]
small_body_ok = (body <= BODY_RATIO * body_prev) & (body_prev > 0)

below_sma_ok = close < sma
full_valid = valid_run >= (MIN_STREAK + 1)
time_ok = mins_since_start >= SKIP_FIRST_MINUTES

candidate = down_streak_ok & small_body_ok & below_sma_ok & full_valid & time_ok
print(f"raw candidate triggers: {candidate.sum():,}")

swing_low_break = np.zeros(n, dtype=bool)
swing_low_break[1:] = low[1:] < low[:-1]


def find_stage1(start, stop_level, arm_level):
    chunk = 4096
    pos = start
    while pos < n:
        end = min(n, pos + chunk)
        hit = (low[pos:end] <= stop_level) | is_1659[pos:end] | (high[pos:end] >= arm_level)
        if hit.any():
            return pos + int(np.argmax(hit))
        pos = end
        chunk *= 4
    return None


def find_stage2(start):
    chunk = 4096
    pos = start
    while pos < n:
        end = min(n, pos + chunk)
        hit = swing_low_break[pos:end] | is_1659[pos:end]
        if hit.any():
            return pos + int(np.argmax(hit))
        pos = end
        chunk *= 4
    return None


hdr("SIMULATE (waiting / replacement / cancellation state machine)")
trades = []
ambiguous_count = 0
pending = None
pos = 1
while pos < n:
    if pending is None:
        if candidate[pos]:
            pending = pos
        pos += 1
        continue

    t_trig = pending

    if is_1659[pos]:
        pending = pos if candidate[pos] else None
        pos += 1
        continue

    broke_high = high[pos] > high[t_trig]
    broke_low = low[pos] < low[t_trig]

    if broke_high and broke_low:
        pending = pos if candidate[pos] else None
        pos += 1
        continue

    if broke_high:
        entry_pos = pos
        entry_price = float(open_[entry_pos]) if open_[entry_pos] > high[t_trig] else float(high[t_trig])
        stop_level = float(low[t_trig]) - STOP_BUFFER_TICKS * TICK
        arm_level = entry_price + TRAIL_ACTIVATE

        if low[entry_pos] <= stop_level:
            ambiguous_count += 1

        exit_pos = exit_reason = exit_price = None
        if close[entry_pos] < stop_level:
            exit_pos, exit_price, exit_reason = entry_pos, float(close[entry_pos]), "STOP"
        elif is_1659[entry_pos]:
            exit_pos, exit_price, exit_reason = entry_pos, float(close[entry_pos]), "SESSION_END"
        elif high[entry_pos] >= arm_level:
            s2 = find_stage2(entry_pos + 1)
            if s2 is None:
                exit_pos, exit_price, exit_reason = n - 1, float(close[n - 1]), "DATA_END"
            elif is_1659[s2]:
                exit_pos, exit_price, exit_reason = s2, float(close[s2]), "SESSION_END"
            else:
                exit_pos, exit_price, exit_reason = s2, float(close[s2]), "TRAIL"
        else:
            s1 = find_stage1(entry_pos + 1, stop_level, arm_level)
            if s1 is None:
                exit_pos, exit_price, exit_reason = n - 1, float(close[n - 1]), "DATA_END"
            elif low[s1] <= stop_level:
                exit_pos, exit_price, exit_reason = s1, stop_level, "STOP"
            elif is_1659[s1]:
                exit_pos, exit_price, exit_reason = s1, float(close[s1]), "SESSION_END"
            else:
                s2 = find_stage2(s1 + 1)
                if s2 is None:
                    exit_pos, exit_price, exit_reason = n - 1, float(close[n - 1]), "DATA_END"
                elif is_1659[s2]:
                    exit_pos, exit_price, exit_reason = s2, float(close[s2]), "SESSION_END"
                else:
                    exit_pos, exit_price, exit_reason = s2, float(close[s2]), "TRAIL"

        trades.append((t_trig, entry_pos, exit_pos, entry_price, float(exit_price), exit_reason,
                        stop_level))
        pending = None
        pos = exit_pos + 1
        continue

    if broke_low:
        pending = pos if candidate[pos] else None
        pos += 1
        continue

    if candidate[pos]:
        pending = pos
    pos += 1

print(f"trades found: {len(trades):,}   ambiguous entry-bar fills: {ambiguous_count:,}")

rows = []
slip = SLIPPAGE_TICKS * TICK
for t_trig, ep, xp, raw_entry, raw_exit, reason, stop_level in trades:
    fill_entry = raw_entry + slip
    fill_exit = raw_exit - slip
    pnl = (fill_exit - fill_entry) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    rows.append(dict(
        TriggerTime=idx[t_trig], EntryTime=idx[ep], ExitTime=idx[xp], EntryPos=ep,
        StreakLen=int(streak[t_trig - 1]), BodyTrigger=float(body[t_trig]),
        BodyPrev=float(body[t_trig - 1]), HighTrig=float(high[t_trig]), LowTrig=float(low[t_trig]),
        EntryPrice=fill_entry, StopLevel=stop_level, StopDistance=raw_entry - stop_level,
        ExitPrice=fill_exit, ExitReason=reason, PnL=pnl,
        BarsInTrade=xp - ep + 1,
    ))
tdf = pd.DataFrame(rows)
tdf["session"] = tdf["EntryPos"].map(lambda p: assign_session(minute_of_day[p]))
tdf["period"] = tdf["EntryTime"].apply(assign_period)


def metrics(s):
    if not len(s):
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0,
                    avg_win=float("nan"), avg_loss=float("nan"),
                    avg_stop=float("nan"), p90_stop=float("nan"))
    wins = s[s["PnL"] > 0]
    losses = s[s["PnL"] < 0]
    gw, gl = wins["PnL"].sum(), -losses["PnL"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    return dict(n=len(s), win_rate=100 * len(wins) / len(s), pf=pf, net=s["PnL"].sum(),
                avg_win=wins["PnL"].mean() if len(wins) else float("nan"),
                avg_loss=losses["PnL"].mean() if len(losses) else float("nan"),
                avg_stop=s["StopDistance"].mean(), p90_stop=s["StopDistance"].quantile(0.9))


def print_metrics(label, m):
    print(f"[{label}] n={m['n']:,}  win_rate={m['win_rate']:.4f}%  PF={m['pf']:.4f}  "
          f"net={m['net']:,.4f}  avg_win={m['avg_win']:,.4f}  avg_loss={m['avg_loss']:,.4f}  "
          f"avg_stop={m['avg_stop']:,.2f}  p90_stop={m['p90_stop']:,.2f}")


hdr("RESULTS")
print_metrics("ALL", metrics(tdf))
for label, sub in [("2019-2022", tdf[(tdf.EntryTime >= IS_START) & (tdf.EntryTime <= IS_END)]),
                    ("2023-2026", tdf[tdf.EntryTime >= OOS_START])]:
    print_metrics(label, metrics(sub))
for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
    print_metrics(sess, metrics(tdf[tdf.session == sess]))

hdr("3 SAMPLE TRADES")
sample_cols = ["TriggerTime", "StreakLen", "BodyPrev", "BodyTrigger", "HighTrig", "LowTrig",
               "EntryTime", "EntryPrice", "StopLevel", "ExitTime", "ExitPrice", "ExitReason", "PnL"]
if len(tdf):
    picks = tdf.sort_values("EntryTime").iloc[sorted(set([0, len(tdf) // 2, len(tdf) - 1]))]
    print(picks[sample_cols].to_string(index=False))

hdr("CROSS-CHECK AGAINST THE DASHBOARD ENGINE (imported this one time, only for comparison)")
from dashboard.strategy import run_streak_small_body_backtest  # noqa: E402
dash_result = run_streak_small_body_backtest(
    df, cash=CASH, size=1.0, multiplier=MULTIPLIER, slippage_ticks=SLIPPAGE_TICKS,
    commission_per_contract=COMMISSION_PER_SIDE, market_order=True,
    min_streak=MIN_STREAK, body_ratio=BODY_RATIO, stop_buffer_ticks=STOP_BUFFER_TICKS,
    trail_activate=TRAIL_ACTIVATE, skip_first_minutes=SKIP_FIRST_MINUTES,
)
dash_trades = dash_result["_trades"]
dash_net = float(dash_trades["PnL"].sum())
m = metrics(tdf)
match_n = len(dash_trades) == len(tdf)
match_pnl = abs(dash_net - m["net"]) < 1e-6
print(f"dashboard engine: trades={len(dash_trades):,}  net_pnl={dash_net:,.4f}")
print(f"independent:      trades={m['n']:,}  net_pnl={m['net']:,.4f}")
print(f"TRADE COUNT MATCH: {match_n}")
print(f"NET PNL MATCH (to 1e-6):  {match_pnl}")
if not (match_n and match_pnl):
    raise SystemExit("MISMATCH - see above")
print("\nPASS: independent reimplementation matches the dashboard engine exactly.")
