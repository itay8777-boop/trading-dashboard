"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Replicates TrendSpider's Weinstein Stage indicator logic on MNQ 1-minute bars and backtests a
simple "enter on the Stage-1-to-Stage-2 flip" strategy against it.

DATA: MNQ 1-minute, full 24h, via dashboard.data.load_full_history (cache actually starts
2019-05-05, not Jan 2019, and keeps growing with the live feed - re-running this script later
will pick up more/different events; that is data drift, not a logic difference).

STAGE LOGIC (per bar t):
  MA = close.rolling(MA_LEN).mean() - PLAIN, continuous, NOT session-reset (same convention as
    every other plain SMA used in this project's research scripts - a regime indicator like this
    has no reason to reset every 18:00 ET).
  BAND = MA * BAND_PCT / 100.
  body_low = min(open, close), body_high = max(open, close).
  STAGE 2: body_low > MA+BAND AND MA[t] > MA[t-1]  -> trend = up.
  STAGE 4: body_high < MA-BAND AND MA[t] < MA[t-1] -> trend = down.
  Otherwise: trend carries forward from the last Stage-2/Stage-4 trigger (trend up -> Stage 3,
    trend down -> Stage 1). This is inherently stateful but vectorizes cleanly as a forward-fill:
    +1 at Stage-2 bars, -1 at Stage-4 bars, NaN elsewhere, then ffill() - no Python loop needed
    for stage classification (only for the entry/exit simulation below). Before the first-ever
    trigger, trend is undefined (NaN) and no signal can fire.

SIGNAL: a Stage-2 bar t where the trend going INTO it (trend[t-1]) was down - i.e. the exact
  Stage-1-to-Stage-2 flip, not every later Stage-2 bar of an already-established uptrend.

ENTRY: long at open[t+1]. No waiting/confirmation (unlike the dashboard's Streak Small Body) - if
  t,t+1 aren't session-valid (same session, no gap, no roll date) the signal is simply skipped,
  no trade, no retry. For the hours-filtered grid variant, also skipped if t+1's ET time falls
  outside [10:30, 17:00) - the filter gates the ENTRY bar's time, same convention as the
  dashboard's START_HOUR_ET/END_HOUR_ET.

EXIT: stop = entry - STOP_LOSS_PTS, take profit = entry + TAKE_PROFIT_PTS. Unbounded forward
  race (growing-chunk search, same technique used throughout this project): first of
  low<=stop / high>=tp / 16:59 ET session-close wins; a bar touching stop AND tp -> stop wins;
  stop also wins a tie against session-close. No entry-bar special-casing (unlike the trailing-
  exit engines elsewhere in this project) - this is a plain stop/TP race, so the entry bar is
  checked the same way as any other bar. One position at a time - signals while in a trade are
  ignored (handled by the scan simply resuming from exit_pos+1).

GRID: MA_LEN in {20,50} x BAND_PCT in {0.02,0.05,0.10} (STOP_LOSS_PTS/TAKE_PROFIT_PTS fixed at
  20/40 - only one pair was given, not a grid dimension) = 6 combos, each run twice (all-hours,
  and 10:30-17:00 ET only) = 12 total.

Costs: commission COMMISSION_PER_SIDE per side; slippage SLIPPAGE_TICKS ticks per side.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history
from dashboard.vwap import session_date_series

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "research" / "weinstein_stage_test_events.csv"

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

MA_LENS = (20, 50)
BAND_PCTS = (0.02, 0.05, 0.10)
STOP_LOSS_PTS = 20.0
TAKE_PROFIT_PTS = 40.0
TICK = 0.25

CASH = 100_000.0
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 0.25

HOURS_START, HOURS_END = 10.5, 17.0

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 116 + f"\n{t}\n" + "=" * 116)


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


hdr("LOAD DATA")
df = load_full_history("MNQ", "1m", extended_hours=True)
n = len(df)
print(f"bars: {n:,}   {df.index[0]} -> {df.index[-1]}")

idx = df.index
times = idx.to_numpy()
open_ = df["Open"].to_numpy(dtype=float)
high = df["High"].to_numpy(dtype=float)
low = df["Low"].to_numpy(dtype=float)
close = df["Close"].to_numpy(dtype=float)
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
frac_hour = idx.hour.to_numpy().astype(float) + idx.minute.to_numpy().astype(float) / 60.0

# gap/roll-skip - same convention as the other research scripts in this folder.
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

contiguous_pair = np.zeros(n, dtype=bool)
contiguous_pair[1:] = (
    (sess_date[1:] == sess_date[:-1]) & (~has_gap[1:]) & (~is_roll[1:]) & (~is_roll[:-1])
)
# valid_entry[t]: the t -> t+1 step is valid (same session, no gap, no roll) - needed because
# entry is at open[t+1].
valid_entry_step = np.zeros(n, dtype=bool)
valid_entry_step[:n - 1] = contiguous_pair[1:]

body_low = np.minimum(open_, close)
body_high = np.maximum(open_, close)


def find_exit(start, stop_level, tp_level):
    chunk = 4096
    pos = start
    while pos < n:
        end = min(n, pos + chunk)
        hit = (low[pos:end] <= stop_level) | (high[pos:end] >= tp_level) | is_1659[pos:end]
        if hit.any():
            j = pos + int(np.argmax(hit))
            if low[j] <= stop_level:
                return j, stop_level, "STOP"
            if is_1659[j]:
                return j, float(close[j]), "SESSION_END"
            return j, tp_level, "TP"
        pos = end
        chunk *= 4
    return n - 1, float(close[n - 1]), "DATA_END"


def simulate(ma_len, band_pct, hours_filter):
    ma = pd.Series(close).rolling(ma_len).mean().to_numpy()
    band = ma * band_pct / 100.0
    ma_prev = np.full(n, np.nan)
    ma_prev[1:] = ma[:-1]

    stage2_cond = (body_low > ma + band) & (ma > ma_prev)
    stage4_cond = (body_high < ma - band) & (ma < ma_prev)

    trend_raw = np.full(n, np.nan)
    trend_raw[stage2_cond] = 1.0
    trend_raw[stage4_cond] = -1.0
    trend = pd.Series(trend_raw).ffill().to_numpy()
    trend_prev = np.full(n, np.nan)
    trend_prev[1:] = trend[:-1]

    signal = stage2_cond & (trend_prev == -1.0) & valid_entry_step
    if hours_filter:
        entry_hour_ok = np.zeros(n, dtype=bool)
        entry_hour_ok[:n - 1] = (frac_hour[1:] >= HOURS_START) & (frac_hour[1:] < HOURS_END)
        signal = signal & entry_hour_ok

    sig_idx = np.where(signal)[0]

    trades = []
    pos = 0
    sig_ptr = 0
    while sig_ptr < len(sig_idx):
        t = int(sig_idx[sig_ptr])
        if t < pos:
            sig_ptr += 1
            continue
        entry_pos = t + 1
        entry_price = float(open_[entry_pos])
        stop_level = entry_price - STOP_LOSS_PTS
        tp_level = entry_price + TAKE_PROFIT_PTS
        exit_pos, raw_exit, reason = find_exit(entry_pos, stop_level, tp_level)
        trades.append((t, entry_pos, exit_pos, entry_price, raw_exit, reason,
                        float(ma[t]), float(band[t]), float(body_low[t])))
        pos = exit_pos + 1
        sig_ptr += 1

    rows = []
    slip = SLIPPAGE_TICKS * TICK
    for t, ep, xp, raw_entry, raw_exit, reason, ma_t, band_t, bl_t in trades:
        fill_entry = raw_entry + slip
        fill_exit = raw_exit - slip
        pnl = (fill_exit - fill_entry) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        rows.append(dict(
            SignalTime=idx[t], EntryTime=idx[ep], ExitTime=idx[xp],
            MA=ma_t, Band=band_t, BodyLow=bl_t,
            EntryPrice=fill_entry, ExitPrice=fill_exit, ExitReason=reason, PnL=pnl,
        ))
    tdf = pd.DataFrame(rows)
    if len(tdf):
        tdf["session"] = tdf["EntryTime"].apply(lambda t: assign_session(t.hour * 60 + t.minute))
        tdf["period"] = tdf["EntryTime"].apply(assign_period)
    return tdf


def metrics(sub):
    if len(sub) == 0:
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, max_dd=0.0)
    wins = sub[sub.PnL > 0]
    losses = sub[sub.PnL < 0]
    gw, gl = wins.PnL.sum(), -losses.PnL.sum()
    pf = gw / gl if gl > 0 else float("inf")
    eq = sub.sort_values("EntryTime").PnL.cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub.PnL.sum(),
                max_dd=dd if pd.notna(dd) else 0.0)


def print_metrics(label, m):
    print(f"  [{label}] n={m['n']:,}  win_rate={m['win_rate']:.2f}%  PF={m['pf']:.3f}  "
          f"net={m['net']:,.2f}  max_dd={m['max_dd']:,.2f}")


all_results = []
sample_tdf = None
for ma_len in MA_LENS:
    for band_pct in BAND_PCTS:
        for hours_filter in (False, True):
            tdf = simulate(ma_len, band_pct, hours_filter)
            label = f"MA_LEN={ma_len} BAND_PCT={band_pct}" + (" [10:30-17:00 ET]" if hours_filter else " [all hours]")
            hdr(label)
            print_metrics("ALL", metrics(tdf))
            for p in ["2019-2022", "2023-2026"]:
                print_metrics(p, metrics(tdf[tdf.period == p]) if len(tdf) else metrics(tdf))
            for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
                print_metrics(sess, metrics(tdf[tdf.session == sess]) if len(tdf) else metrics(tdf))
            if len(tdf):
                tdf2 = tdf.copy()
                tdf2["MA_LEN"] = ma_len
                tdf2["BAND_PCT"] = band_pct
                tdf2["HoursFilter"] = hours_filter
                all_results.append(tdf2)
            if ma_len == MA_LENS[0] and band_pct == 0.05 and not hours_filter:
                sample_tdf = tdf

if all_results:
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(OUT_CSV, index=False)
    print(f"\nsaved {len(combined):,} total trade rows (across all 12 combos) -> {OUT_CSV}")
else:
    print("\nno trades found in any combo - nothing to save")

hdr("3 SAMPLE SIGNALS (MA_LEN=20, BAND_PCT=0.05, all hours)")
if sample_tdf is not None and len(sample_tdf):
    picks = sample_tdf.sort_values("SignalTime").iloc[
        sorted(set([0, len(sample_tdf) // 2, len(sample_tdf) - 1]))
    ]
    print(picks[["SignalTime", "MA", "Band", "BodyLow", "EntryTime", "EntryPrice",
                  "ExitTime", "ExitReason", "PnL"]].to_string(index=False))
else:
    print("no signals found for this combo")
