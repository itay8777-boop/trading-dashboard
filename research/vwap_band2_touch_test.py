"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard, any strategy, or
dashboard/vwap.py. Imports vwap.compute_vwap()/session_date_series() directly (not reimplemented)
so the anchor/session-reset/band math is byte-for-byte what the chart uses. Reads the MNQ 1m
cache read-only via dashboard.data.load_full_history.

Gap/roll-skip logic, cost convention, session buckets and the 2019-2022/2023-2026 split are all
COPIED (not reimplemented differently) from research/consolidation_breakout_test.py in this same
folder, for consistency with the other research scripts here.

DATA: MNQ 1-minute, full history, extended hours. Cache actually starts 2019-05-05 (not Jan
2019) through today.

VWAP: Session anchor (18:00 ET reset), source hlc3, Standard Deviation bands, multiplier 2.0 only
(Band #2 is all this strategy needs). Lower Band #2 = vwap - 2*stdev.

STRATEGY (long only):
  ENTRY (no lookahead): limit buy at bar t's PRICE = Lower Band #2 at the CLOSE of bar t-1 (bar
  t's own band value isn't known until t closes). Filled only if low[t] <= limit - 1 tick.
  Fill price = limit, or open[t] if bar t opens below the limit (gap fill, worse price). Requires
  bar t-1 and bar t to be in the SAME session (vwap.session_date_series), with no gap
  (has_gap_before[t] False) and neither bar a contract-roll day - all three checked explicitly,
  even though in practice a real gap already implies a session boundary. One position at a time;
  after any exit, no new entry is attempted until a bar CLOSES back above Lower Band #2 (then
  normal entry-checking resumes from the next bar, same t-1/t band lookup as always - no special
  casing beyond gating whether entry-checking happens at all while "unarmed").

  EXIT: stop = entry - STOP_PTS, tp = entry + TP_PTS.
    Entry bar:  low<=stop -> stop (checked first). Else close>=tp -> tp (closed-confirmed, not
                just wicked). Else, if this bar is the 16:59 ET bar, force-close at its close
                (so a position opened right at 16:59 isn't left with no defined exit).
    Later bars: low<=stop -> stop (checked first, "stop wins" on a same-bar double-touch).
                Else high>=tp -> tp. Else, if 16:59 ET bar, force-close at its close.

  GRID: STOP_PTS in (5,10,15) x TP_PTS in (5,10,15) = 9 combinations, each run as an independent
  sequential pass over the full series (not shared/vectorized across combos) - different
  STOP/TP change exit timing, which changes re-arm timing, which changes the actual entry set
  per combo, same reasoning consolidation_breakout_test.py documents for its own grid.

  "Breakeven win rate needed" is the THEORETICAL value for a clean stop/clean-TP pair after
  costs (STOP_net $ / (STOP_net $ + TP_net $)) - independent of what the 16:59 forced closes
  actually realize (those show up in the separately-reported avg win/loss $ and win rate).

No CSV this run (not requested). No charts.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history
from dashboard.vwap import compute_vwap, session_date_series

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 300)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

MULT = 2.0
TICK = 0.25
COMMISSION_PER_SIDE = 0.25
SLIPPAGE_TICKS_PER_SIDE = 2
RT_SLIP_PTS = 2 * SLIPPAGE_TICKS_PER_SIDE * TICK

STOP_LEVELS = [5, 10, 15]
TP_LEVELS = [5, 10, 15]

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 120 + f"\n{t}\n" + "=" * 120)


def apply_costs(raw_pnl_pts):
    pnl_pts = raw_pnl_pts - RT_SLIP_PTS
    pnl_dollars = pnl_pts * MULT - 2 * COMMISSION_PER_SIDE
    return pnl_pts, pnl_dollars


def assign_session(m):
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


# ============================================================== load + compute VWAP
hdr("SETUP - DATA CONFIRMATION")
df = load_full_history("MNQ", "1m", extended_hours=True)
n = len(df)
print(f"bars: {n:,}   {df.index[0]} -> {df.index[-1]}")

result = compute_vwap(df, anchor="Session", source="hlc3", band_mode="Standard Deviation",
                       multipliers=(2.0,))
lower2 = result["lower_2.0"].to_numpy(dtype=float)

idx = df.index
open_ = df["Open"].to_numpy(dtype=float)
high = df["High"].to_numpy(dtype=float)
low = df["Low"].to_numpy(dtype=float)
close = df["Close"].to_numpy(dtype=float)

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)
print(f"contract-roll dates loaded: {len(roll_dates)}")

time_diff_min = np.empty(n)
time_diff_min[0] = 1.0
time_diff_min[1:] = (idx[1:].values - idx[:-1].values) / np.timedelta64(1, "m")
has_gap_before = ~np.isclose(time_diff_min, 1.0, atol=1e-6)
has_gap_before[0] = True
print(f"bar-to-bar gaps (>1 minute apart): {int(has_gap_before.sum()):,}")

bar_date = idx.date
is_roll_day = np.array([d in roll_dates for d in bar_date])
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
is_1659 = (idx.hour.to_numpy() == 16) & (idx.minute.to_numpy() == 59)

sess_date = session_date_series(idx)
sess_date_vals = sess_date.to_numpy()

# valid_pair[t]: t-1 and t same session, no gap between them, neither a roll day.
valid_pair = np.zeros(n, dtype=bool)
valid_pair[1:] = (
    (sess_date_vals[1:] == sess_date_vals[:-1])
    & (~has_gap_before[1:])
    & (~is_roll_day[1:]) & (~is_roll_day[:-1])
    & ~np.isnan(lower2[:-1])
)
print(f"bars eligible for an entry check (valid t-1/t pair, band known): {int(valid_pair.sum()):,}")


# ============================================================== one independent pass per combo
def simulate(stop_pts: float, tp_pts: float):
    trades = []
    armed = True
    in_position = False
    entry_pos = stop = tp = entry_price = None
    pos = 1
    while pos < n:
        if not in_position:
            if not armed:
                if close[pos] > lower2[pos]:
                    armed = True
                pos += 1
                continue
            if valid_pair[pos]:
                limit_price = lower2[pos - 1]
                if low[pos] <= limit_price - TICK:
                    entry_price = open_[pos] if open_[pos] < limit_price else limit_price
                    entry_pos = pos
                    stop = entry_price - stop_pts
                    tp = entry_price + tp_pts
                    in_position = True
                    # entry bar's own exit check, same bar
                    exit_price = exit_reason = None
                    if low[pos] <= stop:
                        exit_price, exit_reason = stop, "stop"
                    elif close[pos] >= tp:
                        exit_price, exit_reason = tp, "tp"
                    elif is_1659[pos]:
                        exit_price, exit_reason = close[pos], "session_close"
                    if exit_price is not None:
                        raw_pnl = exit_price - entry_price
                        pnl_pts, pnl_dollars = apply_costs(raw_pnl)
                        trades.append(dict(
                            entry_pos=entry_pos, exit_pos=pos, entry_time=idx[entry_pos],
                            exit_time=idx[pos], entry_price=entry_price, stop=stop, tp=tp,
                            limit_price=limit_price, exit_price=exit_price, exit_reason=exit_reason,
                            bars_in_trade=1, raw_pnl_pts=raw_pnl, pnl_pts=pnl_pts, pnl_dollars=pnl_dollars,
                        ))
                        in_position = False
                        armed = False
                    pos += 1
                    continue
            pos += 1
            continue
        else:
            exit_price = exit_reason = None
            if low[pos] <= stop:
                exit_price, exit_reason = stop, "stop"
            elif high[pos] >= tp:
                exit_price, exit_reason = tp, "tp"
            elif is_1659[pos]:
                exit_price, exit_reason = close[pos], "session_close"
            if exit_price is not None:
                raw_pnl = exit_price - entry_price
                pnl_pts, pnl_dollars = apply_costs(raw_pnl)
                trades.append(dict(
                    entry_pos=entry_pos, exit_pos=pos, entry_time=idx[entry_pos],
                    exit_time=idx[pos], entry_price=entry_price, stop=stop, tp=tp,
                    limit_price=limit_price, exit_price=exit_price, exit_reason=exit_reason,
                    bars_in_trade=pos - entry_pos + 1, raw_pnl_pts=raw_pnl, pnl_pts=pnl_pts,
                    pnl_dollars=pnl_dollars,
                ))
                in_position = False
                armed = False
            pos += 1

    # unresolved at data end (very last bar) - force-close diagnostic, matches existing-script convention
    if in_position:
        exit_price = close[n - 1]
        raw_pnl = exit_price - entry_price
        pnl_pts, pnl_dollars = apply_costs(raw_pnl)
        trades.append(dict(
            entry_pos=entry_pos, exit_pos=n - 1, entry_time=idx[entry_pos], exit_time=idx[n - 1],
            entry_price=entry_price, stop=stop, tp=tp, limit_price=limit_price, exit_price=exit_price,
            exit_reason="data_end", bars_in_trade=(n - 1) - entry_pos + 1, raw_pnl_pts=raw_pnl,
            pnl_pts=pnl_pts, pnl_dollars=pnl_dollars,
        ))

    tdf = pd.DataFrame(trades)
    if len(tdf):
        tdf["session"] = tdf["entry_pos"].map(lambda p: assign_session(minute_of_day[p]))
        tdf["minutes_since_session_start"] = (
            tdf["entry_time"] - (pd.to_datetime(sess_date_vals[tdf["entry_pos"].to_numpy()]) - pd.Timedelta(hours=6))
        ).dt.total_seconds() / 60.0
        tdf["period"] = tdf["entry_time"].apply(assign_period)
        tdf["year"] = tdf["entry_time"].dt.year
    return tdf


def breakeven_wr_pct(stop_pts, tp_pts):
    _, tp_net = apply_costs(tp_pts)
    _, stop_net = apply_costs(-stop_pts)  # negative $
    loss_abs = -stop_net
    return 100.0 * loss_abs / (tp_net + loss_abs)


hdr("RUNNING 9 GRID COMBINATIONS (independent sequential passes)")
all_trades = {}
for stop_pts in STOP_LEVELS:
    for tp_pts in TP_LEVELS:
        tdf = simulate(stop_pts, tp_pts)
        all_trades[(stop_pts, tp_pts)] = tdf
        print(f"STOP={stop_pts:>2} TP={tp_pts:>2}: {len(tdf):,} trades")


# ============================================================== reporting
def metrics(s):
    n_t = len(s)
    if n_t == 0:
        return dict(n_trades=0, win_rate_pct=np.nan, profit_factor=np.nan, net_pnl_dollars=0.0,
                    max_dd_dollars=0.0, avg_win_dollars=np.nan, avg_loss_dollars=np.nan)
    wins = s[s["pnl_dollars"] > 0]
    losses = s[s["pnl_dollars"] < 0]
    gross_win = wins["pnl_dollars"].sum()
    gross_loss = -losses["pnl_dollars"].sum()
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    equity = s.sort_values("entry_pos")["pnl_dollars"].cumsum()
    running_max = equity.cummax()
    max_dd = float((running_max - equity).max()) if len(equity) else 0.0
    return dict(
        n_trades=n_t, win_rate_pct=100.0 * len(wins) / n_t, profit_factor=pf,
        net_pnl_dollars=s["pnl_dollars"].sum(), max_dd_dollars=max_dd,
        avg_win_dollars=wins["pnl_dollars"].mean() if len(wins) else np.nan,
        avg_loss_dollars=losses["pnl_dollars"].mean() if len(losses) else np.nan,
    )


def report(trades_by_combo, title):
    hdr(title)

    rows = []
    for (stop_pts, tp_pts), tdf in trades_by_combo.items():
        m = metrics(tdf)
        m["STOP"] = stop_pts
        m["TP"] = tp_pts
        m["breakeven_wr_pct"] = breakeven_wr_pct(stop_pts, tp_pts)
        rows.append(m)
    summary = pd.DataFrame(rows)[["STOP", "TP", "n_trades", "win_rate_pct", "breakeven_wr_pct",
                                   "profit_factor", "net_pnl_dollars", "max_dd_dollars",
                                   "avg_win_dollars", "avg_loss_dollars"]]

    print("\n-- per-combination summary --")
    print(summary.to_string(index=False))

    print("\n-- 2019-2022 vs 2023-2026 --")
    is_oos_rows = []
    for (stop_pts, tp_pts), tdf in trades_by_combo.items():
        for p in ["2019-2022", "2023-2026"]:
            sub = tdf[tdf["period"] == p] if len(tdf) else tdf
            is_oos_rows.append({"STOP": stop_pts, "TP": tp_pts, "period": p, **metrics(sub)})
    is_oos_table = pd.DataFrame(is_oos_rows)
    print(is_oos_table[["STOP", "TP", "period", "n_trades", "win_rate_pct", "profit_factor",
                         "net_pnl_dollars", "max_dd_dollars"]].to_string(index=False))

    print("\n-- session breakdown (by entry time) --")
    session_rows = []
    for (stop_pts, tp_pts), tdf in trades_by_combo.items():
        for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
            sub = tdf[tdf["session"] == sess] if len(tdf) else tdf
            session_rows.append({"STOP": stop_pts, "TP": tp_pts, "session": sess, **metrics(sub)})
    session_table = pd.DataFrame(session_rows)
    print(session_table[["STOP", "TP", "session", "n_trades", "win_rate_pct", "profit_factor",
                          "net_pnl_dollars"]].to_string(index=False))

    print("\n-- summary sorted by 2023-2026 profit factor --")
    oos_pf = is_oos_table[is_oos_table["period"] == "2023-2026"][["STOP", "TP", "profit_factor"]]
    oos_pf = oos_pf.rename(columns={"profit_factor": "pf_2023_2026"})
    ranked = summary.merge(oos_pf, on=["STOP", "TP"]).sort_values("pf_2023_2026", ascending=False)
    print(ranked.to_string(index=False))

    print("\n-- 3 sample trades (top combo by 2023-2026 PF) --")
    if len(ranked):
        top_stop, top_tp = int(ranked.iloc[0]["STOP"]), int(ranked.iloc[0]["TP"])
        top_tdf = trades_by_combo[(top_stop, top_tp)].sort_values("entry_time").reset_index(drop=True)
        print(f"combo: STOP={top_stop} TP={top_tp}")
        if len(top_tdf):
            picks = sorted(set([0, len(top_tdf) // 2, len(top_tdf) - 1]))
            cols = ["entry_time", "limit_price", "entry_price", "stop", "tp", "exit_time",
                    "exit_price", "exit_reason", "pnl_dollars"]
            print(top_tdf.loc[picks, cols].to_string(index=False))
        else:
            print("(no trades for top combo)")


report(all_trades, "REPORT A - ALL TRADES")
filtered_trades = {k: v[v["minutes_since_session_start"] >= 30].reset_index(drop=True) if len(v) else v
                    for k, v in all_trades.items()}
report(filtered_trades, "REPORT B - EXCLUDING ENTRIES WITHIN FIRST 30 MIN OF SESSION (18:00-18:30 ET)")
