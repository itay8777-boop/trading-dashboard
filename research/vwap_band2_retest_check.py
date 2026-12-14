"""
INDEPENDENT VERIFICATION - standalone, read-only script. Does NOT modify the dashboard, any
strategy, or dashboard/vwap.py. Re-implements the "VWAP Band 2 Retest (built-in)" backtest from
scratch, directly from the spec, WITHOUT importing or calling
dashboard.strategy.run_vwap_band2_retest_backtest - the only things shared with the dashboard
engine are compute_vwap()/session_date_series() themselves (dashboard/vwap.py, the formula the
user explicitly required both sides to use) and load_full_history() (the data source).
Everything else - signal/setup detection, the confirmation entry, the trailing-exit state
machine, the gap/roll-skip logic, the cost application - is written independently here, so a
trade-count/PnL match against the dashboard is a genuine cross-check, not the same code running
twice. The dashboard engine is imported exactly once, at the very end, purely as the comparison
target (the same role /api endpoints play for the dashboard UI itself).

Reads the MNQ 1m cache read-only via dashboard.data.load_full_history. DATA: full history,
extended hours (cache actually starts 2019-05-05, not Jan 2019, through today - which keeps
growing as the live feed runs, so re-running this script later will show more/different trades
than a prior run; that is data drift, not a logic difference).

SPEC (restated independently, not copy-pasted from strategy.py):
  VWAP: compute_vwap(df, anchor="Session", source="hlc3", band_mode="Standard Deviation",
        multipliers=(BAND_MULT,)) - Session anchor = 18:00 ET reset. Lower band = vwap - BAND_MULT*stdev.
        band[t] = band value at bar t's own close (compute_vwap already returns a per-bar
        cumulative value, no shift needed).
  Signal bar t - either setup (mutually exclusive by construction):
        Setup A (retest from above): close[t-1] > band[t-1] AND low[t] <= band[t] AND close[t] > band[t].
        Setup B (reclaim from below): close[t-1] < band[t-1] AND close[t] > band[t].
        Bars t-1, t, t+1 must share a session, no >1-minute gap between consecutive bars, none of
        the three on a contract-roll date (data_cache/MNQ_rolls.json). No signal bar t within
        SKIP_FIRST_MINUTES of that session's 18:00 ET start.
  Entry (confirmation, bar t+1 only): if high[t+1] > high[t], enter long at high[t] (or open[t+1]
        if it gapped above high[t]). Otherwise the signal is cancelled, no retry.
  Exit (Hammer Swing trailing):
        Stop (structural): stop = low[t] - STOP_BUFFER_TICKS*0.25, where t is the SAME signal bar
        used for the setup itself (the bar that closed above the band - for Setup B that is the
        reclaim bar, not an earlier below-band bar). If MAX_STOP_PTS > 0 and (entry - stop) >
        MAX_STOP_PTS, the trade is skipped entirely (no entry, no retry) - MAX_STOP_PTS = 0 means
        no limit. Exit at the stop if a bar's low <= stop.
        Trailing activates the first time a bar's high >= entry + TRAIL_ACTIVATE.
        After activation: exit at the close of the first bar where close < low of the previous
        bar - no stop floor from there on.
        A bar touching both stop and activation -> stop wins.
        Entry bar itself: exits only on close < stop (not a low touch) - entry bars whose low
        also touched the stop are counted as an "ambiguous fill" diagnostic.
        Any open position force-closed at the 16:59 ET bar, at that bar's close.
        One position at a time - no new signal evaluated while in a trade.
  Costs: slippage (SLIPPAGE_TICKS * TICK) worsens both fills (entry higher, exit lower);
        commission COMMISSION_PER_SIDE charged twice per trade. MULTIPLIER $ per point.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history
from dashboard.vwap import compute_vwap, session_date_series

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

STOP_BUFFER_TICKS = 1.0
MAX_STOP_PTS = 0.0
TRAIL_ACTIVATE = 10.0
BAND_MULT = 2.0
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


hdr("LOAD DATA + VWAP")
df = load_full_history("MNQ", "1m", extended_hours=True)
n = len(df)
print(f"bars: {n:,}   {df.index[0]} -> {df.index[-1]}")

result = compute_vwap(df, anchor="Session", source="hlc3", band_mode="Standard Deviation",
                       multipliers=(BAND_MULT,))
band = result[f"lower_{BAND_MULT}"].to_numpy(dtype=float)

idx = df.index
times = idx.to_numpy()
open_ = df["Open"].to_numpy(dtype=float)
high = df["High"].to_numpy(dtype=float)
low = df["Low"].to_numpy(dtype=float)
close = df["Close"].to_numpy(dtype=float)
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()

# gap/roll-skip - own implementation, same convention as the other research scripts here.
time_diff_min = np.empty(n)
time_diff_min[0] = 1.0
time_diff_min[1:] = (times[1:] - times[:-1]) / np.timedelta64(1, "m")
has_gap = ~np.isclose(time_diff_min, 1.0, atol=1e-6)
has_gap[0] = True

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)
bar_date = idx.date
is_roll = np.array([d in roll_dates for d in bar_date])

sess_date = session_date_series(idx).to_numpy()
is_1659 = (idx.hour.to_numpy() == 16) & (idx.minute.to_numpy() == 59)
mins_since_start = (times - (sess_date - np.timedelta64(6, "h"))) / np.timedelta64(1, "m")

pair_ok = np.zeros(n, dtype=bool)
pair_ok[1:] = (
    (sess_date[1:] == sess_date[:-1]) & (~has_gap[1:])
    & (~is_roll[1:]) & (~is_roll[:-1])
    & ~np.isnan(band[:-1]) & ~np.isnan(band[1:])
)
valid_triplet = np.zeros(n, dtype=bool)
valid_triplet[1:n - 1] = pair_ok[1:n - 1] & pair_ok[2:n]

above = close > band
below = close < band
setup_a = np.zeros(n, dtype=bool)
setup_b = np.zeros(n, dtype=bool)
setup_a[1:] = (valid_triplet[1:] & above[:-1] & (low[1:] <= band[1:]) & above[1:]
               & (mins_since_start[1:] >= SKIP_FIRST_MINUTES))
setup_b[1:] = (valid_triplet[1:] & below[:-1] & above[1:]
               & (mins_since_start[1:] >= SKIP_FIRST_MINUTES))
signal_mask = setup_a | setup_b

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


hdr("SIMULATE")
trades = []
ambiguous_count = 0
in_pos = False
pos = 1
while pos < n - 1:
    if in_pos:
        pos += 1
        continue
    if not signal_mask[pos]:
        pos += 1
        continue
    t = pos
    confirm_pos = t + 1
    if not (high[confirm_pos] > high[t]):
        pos += 1
        continue

    entry_pos = confirm_pos
    entry_price = float(open_[entry_pos]) if open_[entry_pos] > high[t] else float(high[t])
    setup_type = "A" if setup_a[t] else "B"
    stop_level = float(low[t]) - STOP_BUFFER_TICKS * TICK
    if MAX_STOP_PTS > 0 and (entry_price - stop_level) > MAX_STOP_PTS:
        pos += 1  # stop too wide - signal cancelled, no retry
        continue
    arm_level = entry_price + TRAIL_ACTIVATE
    in_pos = True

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

    trades.append((t, entry_pos, exit_pos, entry_price, float(exit_price), exit_reason, setup_type,
                    stop_level))
    in_pos = False
    pos = exit_pos + 1

print(f"trades found: {len(trades):,}   ambiguous entry-bar fills: {ambiguous_count:,}")

rows = []
slip = SLIPPAGE_TICKS * TICK
for sig_pos, ep, xp, raw_entry, raw_exit, reason, setup, stop_level in trades:
    fill_entry = raw_entry + slip
    fill_exit = raw_exit - slip
    pnl = (fill_exit - fill_entry) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    rows.append(dict(EntryTime=idx[ep], ExitTime=idx[xp], EntryPos=ep, SignalPos=sig_pos,
                      SignalTime=idx[sig_pos], VWAP=float(result["vwap"].iloc[sig_pos]),
                      Band=float(band[sig_pos]), SignalLow=float(low[sig_pos]),
                      SignalHigh=float(high[sig_pos]), SignalClose=float(close[sig_pos]),
                      EntryPrice=fill_entry, StopLevel=stop_level,
                      StopDistance=raw_entry - stop_level, ExitPrice=fill_exit,
                      ExitReason=reason, SetupType=setup, PnL=pnl, BarsInTrade=xp - ep + 1))
tdf = pd.DataFrame(rows)
tdf["session"] = tdf["EntryPos"].map(lambda p: assign_session(minute_of_day[p]))
tdf["period"] = tdf["EntryTime"].apply(assign_period)


def metrics(s):
    if not len(s):
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, max_dd=0.0,
                    avg_win=float("nan"), avg_loss=float("nan"), avg_bars=float("nan"),
                    avg_stop=float("nan"), p90_stop=float("nan"))
    wins = s[s["PnL"] > 0]
    losses = s[s["PnL"] < 0]
    gw, gl = wins["PnL"].sum(), -losses["PnL"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    eq = s["PnL"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n=len(s), win_rate=100 * len(wins) / len(s), pf=pf, net=s["PnL"].sum(), max_dd=dd,
                avg_win=wins["PnL"].mean() if len(wins) else float("nan"),
                avg_loss=losses["PnL"].mean() if len(losses) else float("nan"),
                avg_bars=s["BarsInTrade"].mean(),
                avg_stop=s["StopDistance"].mean(), p90_stop=s["StopDistance"].quantile(0.9))


def print_metrics(label, m):
    print(f"[{label}] n={m['n']:,}  win_rate={m['win_rate']:.4f}%  PF={m['pf']:.4f}  "
          f"net={m['net']:,.4f}  max_dd={m['max_dd']:,.4f}  avg_win={m['avg_win']:,.4f}  "
          f"avg_loss={m['avg_loss']:,.4f}  avg_bars={m['avg_bars']:,.2f}  "
          f"avg_stop={m['avg_stop']:,.2f}  p90_stop={m['p90_stop']:,.2f}")


hdr("RESULTS")
print_metrics("ALL", metrics(tdf))
for label, sub in [("Setup A", tdf[tdf.SetupType == "A"]), ("Setup B", tdf[tdf.SetupType == "B"]),
                    ("2019-2022", tdf[(tdf.EntryTime >= IS_START) & (tdf.EntryTime <= IS_END)]),
                    ("2023-2026", tdf[tdf.EntryTime >= OOS_START])]:
    print_metrics(label, metrics(sub))
for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
    print_metrics(sess, metrics(tdf[tdf.session == sess]))

hdr("2 SAMPLE TRADES PER SETUP")
sample_cols = ["SignalTime", "VWAP", "Band", "SignalLow", "SignalHigh", "SignalClose",
               "EntryTime", "EntryPrice", "StopLevel", "ExitTime", "ExitPrice", "ExitReason", "PnL"]
for setup in ["A", "B"]:
    sub = tdf[tdf.SetupType == setup].sort_values("EntryTime").reset_index(drop=True)
    if len(sub):
        picks = sorted(set([0, len(sub) // 2]))
        print(f"\n-- Setup {setup} --")
        print(sub.loc[picks, sample_cols].to_string(index=False))

hdr("CROSS-CHECK AGAINST THE DASHBOARD ENGINE (imported this one time, only for comparison)")
from dashboard.strategy import run_vwap_band2_retest_backtest  # noqa: E402
dash_result = run_vwap_band2_retest_backtest(
    df, cash=CASH, size=1.0, multiplier=MULTIPLIER, slippage_ticks=SLIPPAGE_TICKS,
    commission_per_contract=COMMISSION_PER_SIDE, market_order=True,
    stop_buffer_ticks=STOP_BUFFER_TICKS, max_stop_pts=MAX_STOP_PTS, trail_activate=TRAIL_ACTIVATE,
    band_mult=BAND_MULT, skip_first_minutes=SKIP_FIRST_MINUTES,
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
