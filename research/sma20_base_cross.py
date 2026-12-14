"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Studies a "base after decline, then cross SMA20 from below" signal as a real trade setup (entry,
stop, R-multiple outcomes) - compared against a plain-cross baseline and a decline-only control,
using the same bar-size-aware R framework as the other scripts in this folder.

DATA: MNQ 1-minute, full 24h, via dashboard.data.load_full_history (cache actually starts
2019-05-05, not Jan 2019, and keeps growing with the live feed - re-running this script later
will pick up more/different events; that is data drift, not a logic change).

SMA20 = close.rolling(20).mean() - a PLAIN rolling mean over the raw bar sequence, NOT
session-reset (same convention as research/sma20_turn_cross.py - nothing here asks for a VWAP-
style session anchor).

SIGNAL at bar t (all conditions 1-5 true):
  1. STRONG PRIOR DECLINE: SMA20[t-BASE_BARS] - SMA20[t-BASE_BARS-60] <= -DECLINE_PCT% * close[t]
  2. STABILIZATION: BOTTOM = lowest low of bars [t-BASE_BARS-60, t]. That low occurred at or
     before bar t-BASE_BARS (no NEW low in the most recent BASE_BARS bars). Implemented via
     sliding_window_view over the full (BASE_BARS+61)-bar window per BASE_BARS value, taking
     both the min and its argmin position in one vectorized pass - condition 2 reduces to "the
     argmin falls in the earlier 61-bar sub-window", i.e. at or before t-BASE_BARS.
  3. SMA20 CURVING UP: SMA20[t] >= SMA20[t-3]  (fixed 3-bar lookback, not part of the grid).
  4. CROSS FROM BELOW: close[t-1] < SMA20[t-1] AND close[t] > SMA20[t]
  5. FIRST SIGNAL PER BASE: no other bar satisfying conditions 1-4 (the raw "candidate", BEFORE
     this cooldown filter) in the preceding 30 bars. AMBIGUITY RESOLVED EXPLICITLY: "no other
     signal in the previous 30 bars" could mean another raw candidate or another already-ACCEPTED
     signal (which would need a sequential/stateful scan, since acceptance depends on earlier
     acceptances). This script uses the non-recursive reading - checked against the raw
     candidate mask (conditions 1-4), vectorizable as a trailing rolling-any.
  Validity: every bar from t-BASE_BARS-60 to t+1 (inclusive - the entry bar too) must be in the
    same session, no gap, no roll date. Signals in the first 30 minutes after the 18:00 ET
    session reset are excluded.

ENTRY: open[t+1].  STOP: BOTTOM - 1 tick (0.25).  R = entry - stop.

GRID: DECLINE_PCT in {0.3, 0.5} x BASE_BARS in {10, 20} = 4 full-signal combinations.

SAME AMBIGUITY AS research/sma20_turn_cross.py, RESOLVED THE SAME WAY: "DECLINE + CROSS" needs a
BASE_BARS value for its own decline/stop formula even though the spec says "for each DECLINE_PCT"
- reported per (DECLINE_PCT, BASE_BARS) PAIR, 4 rows, not 2.

GROUPS (9 total):
  - CrossOnly: condition 4 alone. Its OWN stop = lowest low of the previous 30 bars (strictly
    before t, i.e. low[t-30:t]) - 1 tick. Own (shorter) validity window: t-30 to t+1 contiguous.
  - DeclineCross x4: conditions 1 and 4 only (no stabilization, no curve, no cooldown) - per
    spec "(same entry, stop and outcomes)" this uses the SAME BOTTOM-based stop as the full
    signal for that BASE_BARS (DECLINE_PCT doesn't affect the stop at all, only gates condition
    1), so for a given BASE_BARS, DeclineCross and Signal share one outcome computation.
  - Signal x4: all conditions 1-5.

OUTCOMES, all measured from the ENTRY bar (t+1) forward - NOT from close[t] (a deliberately
different convention from the two earlier research scripts, since this one reports real trade
outcomes from a real entry price):
  - Reached1R/2R/3R: unbounded forward race from t+1 (inclusive), target entry+k*R vs the stop
    (first touch wins, same-bar ties go to the stop side - same convention used throughout this
    folder).
  - MaxRise/MaxDrop at 30/60/120 minutes: next 30/60/120 bars starting at the entry bar, relative
    to the entry price, not session-capped.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history
from dashboard.vwap import session_date_series

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "research" / "sma20_base_cross_events.csv"

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

SMA_LEN = 20
DECLINE_LOOKBACK = 60
COOLDOWN_BARS = 30
CROSS_ONLY_STOP_LOOKBACK = 30
CURVE_LOOKBACK = 3
TICK = 0.25
SKIP_FIRST_MINUTES = 30.0
DECLINE_PCTS = (0.3, 0.5)
BASE_BARS_GRID = (10, 20)
HORIZONS = (30, 60, 120)

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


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
sma = pd.Series(close).rolling(SMA_LEN).mean().to_numpy()
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()

time_diff_min = np.empty(n)
time_diff_min[0] = 1.0
time_diff_min[1:] = (times[1:] - times[:-1]) / np.timedelta64(1, "m")
has_gap = ~np.isclose(time_diff_min, 1.0, atol=1e-6)
has_gap[0] = True

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)
is_roll = np.array([d in roll_dates for d in idx.date])

sess_date = session_date_series(idx).to_numpy()
mins_since_start = (times - (sess_date - np.timedelta64(6, "h"))) / np.timedelta64(1, "m")

contiguous_pair = np.zeros(n, dtype=bool)
contiguous_pair[1:] = (
    (sess_date[1:] == sess_date[:-1]) & (~has_gap[1:]) & (~is_roll[1:]) & (~is_roll[:-1])
)

reset = ~contiguous_pair
group_id = np.cumsum(reset)
group_start = np.zeros(n, dtype=np.int64)
nz = np.where(reset)[0]
group_start[nz] = nz
group_start = np.maximum.accumulate(group_start)
valid_run = np.arange(n) - group_start

time_ok = mins_since_start >= SKIP_FIRST_MINUTES


def shifted(arr, k):
    out = np.full(n, np.nan)
    if k > 0:
        out[k:] = arr[:-k]
    else:
        out[:] = arr
    return out


hdr("CROSS FROM BELOW")
cross = np.zeros(n, dtype=bool)
cross[1:] = (close[:-1] < sma[:-1]) & (close[1:] > sma[1:])

curve_up = sma >= shifted(sma, CURVE_LOOKBACK)


def race_up_first(start_pos, down_target, up_target):
    """Unbounded forward race (growing-chunk search): first touch wins, same-bar ties go to the
    down (stop) side. Returns True (up first), False (down/stop first or tie), None (unresolved,
    data ended)."""
    chunk = 256
    pos = start_pos
    while pos < n:
        end = min(n, pos + chunk)
        hit_dn = low[pos:end] <= down_target
        hit_up = high[pos:end] >= up_target
        hit = hit_dn | hit_up
        if hit.any():
            j = pos + int(np.argmax(hit))
            return not bool(hit_dn[j - pos])
        pos = end
        chunk *= 4
    return None


def max_rise_drop_from_entry(entry_pos, entry_price, w):
    end = min(n, entry_pos + w)
    if end <= entry_pos:
        return np.nan, np.nan
    rise = float(high[entry_pos:end].max() - entry_price)
    drop = float(entry_price - low[entry_pos:end].min())
    return rise, drop


def build_outcome_rows(positions, bottoms, bottom_pos_arr):
    """Shared per-event outcome computation (entry=open[t+1], stop=bottom-1tick) - used for the
    BASE_BARS supersets AND (with bottoms = 30-bar low) for CrossOnly."""
    out_rows = []
    for i, t in enumerate(positions):
        entry_pos = t + 1
        if entry_pos >= n:
            continue
        entry = float(open_[entry_pos])
        bottom = float(bottoms[i])
        stop = bottom - TICK
        r_val = entry - stop
        reached_1r = race_up_first(entry_pos, stop, entry + 1.0 * r_val)
        reached_2r = race_up_first(entry_pos, stop, entry + 2.0 * r_val)
        reached_3r = race_up_first(entry_pos, stop, entry + 3.0 * r_val)
        rise30, drop30 = max_rise_drop_from_entry(entry_pos, entry, 30)
        rise60, drop60 = max_rise_drop_from_entry(entry_pos, entry, 60)
        rise120, drop120 = max_rise_drop_from_entry(entry_pos, entry, 120)
        out_rows.append(dict(
            EventPos=t, EventTime=idx[t], EntryTime=idx[entry_pos],
            SMA20_t=float(sma[t]), SMA20_tm3=float(sma[t - CURVE_LOOKBACK]) if t - CURVE_LOOKBACK >= 0 else np.nan,
            Close=float(close[t]), Bottom=bottom, BottomPos=int(bottom_pos_arr[i]),
            BottomTime=idx[int(bottom_pos_arr[i])], Entry=entry, Stop=stop, R=r_val,
            SessionBucket=assign_session(minute_of_day[t]), Period=assign_period(idx[t]),
            Reached1R=reached_1r, Reached2R=reached_2r, Reached3R=reached_3r,
            MaxRise30=rise30, MaxDrop30=drop30, MaxRise60=rise60, MaxDrop60=drop60,
            MaxRise120=rise120, MaxDrop120=drop120,
        ))
    return out_rows


hdr("CROSS-ONLY GROUP (own stop = previous 30-bar low - 1 tick)")
cross_only_valid = np.zeros(n, dtype=bool)
cross_only_valid[:n - 1] = valid_run[1:] >= (CROSS_ONLY_STOP_LOOKBACK + 1)
cross_only_mask = cross & cross_only_valid & time_ok
cross_only_idx = np.where(cross_only_mask)[0]
print(f"CrossOnly candidates: {len(cross_only_idx):,}")

roll30_low = pd.Series(low).rolling(CROSS_ONLY_STOP_LOOKBACK).min().shift(1).to_numpy()
co_rows = build_outcome_rows(cross_only_idx, roll30_low[cross_only_idx], cross_only_idx)
# CrossOnly has no "base" concept - BottomPos/BottomTime there just mirror the 30-bar-low
# bucket's min position for display consistency; recompute the true argmin position per event
# (cheap: only for this group) so BottomTime is meaningful rather than a placeholder.
co_rows_fixed = []
for row, t in zip(co_rows, cross_only_idx):
    window = low[t - CROSS_ONLY_STOP_LOOKBACK:t]
    bpos = t - CROSS_ONLY_STOP_LOOKBACK + int(np.argmin(window))
    row["BottomPos"] = bpos
    row["BottomTime"] = idx[bpos]
    co_rows_fixed.append(row)
cross_only_events = pd.DataFrame(co_rows_fixed)
cross_only_events["Group"] = "CrossOnly"
cross_only_events["BaseBars"] = np.nan
print(f"CrossOnly events with outcomes: {len(cross_only_events):,}")

hdr("BASE_BARS SUPERSETS (DeclineCross + Signal share one outcome pass per BASE_BARS)")
base_tables = {}
for BASE_BARS in BASE_BARS_GRID:
    window_w = BASE_BARS + DECLINE_LOOKBACK + 1
    full_valid = np.zeros(n, dtype=bool)
    full_valid[:n - 1] = valid_run[1:] >= (BASE_BARS + DECLINE_LOOKBACK + 1)
    superset_mask = cross & full_valid & time_ok
    superset_idx = np.where(superset_mask)[0]
    print(f"BASE_BARS={BASE_BARS}: superset (cross & full validity & time_ok) = {len(superset_idx):,}")

    windows = np.lib.stride_tricks.sliding_window_view(low, window_w)
    # window w covers low[w : w+window_w], corresponding to t = w + window_w - 1
    w_for_t = superset_idx - (window_w - 1)
    valid_w = (w_for_t >= 0) & (w_for_t < windows.shape[0])
    superset_idx = superset_idx[valid_w]
    w_for_t = w_for_t[valid_w]
    sub_windows = windows[w_for_t]
    bottom_vals = sub_windows.min(axis=1)
    bottom_offsets = sub_windows.argmin(axis=1)
    bottom_pos = w_for_t + bottom_offsets
    stabilization_ok = bottom_offsets <= DECLINE_LOOKBACK  # argmin at or before t-BASE_BARS

    sma_at_base = shifted(sma, BASE_BARS)
    sma_before_base = shifted(sma, BASE_BARS + DECLINE_LOOKBACK)
    decline_amt = sma_at_base - sma_before_base

    print(f"  computing outcomes for {len(superset_idx):,} events...")
    rows = build_outcome_rows(superset_idx, bottom_vals, bottom_pos)
    base_df = pd.DataFrame(rows)
    base_df["BaseBars"] = BASE_BARS
    base_df["StabilizationOK"] = stabilization_ok
    base_df["CurveUpOK"] = curve_up[superset_idx]
    base_df["DeclineAmt"] = decline_amt[superset_idx]

    for pct in DECLINE_PCTS:
        decline_ok = base_df["DeclineAmt"].to_numpy() <= -(pct / 100.0) * base_df["Close"].to_numpy()
        decline_ok = decline_ok & ~np.isnan(base_df["DeclineAmt"].to_numpy())
        base_df[f"DeclineCross_pct{pct}"] = decline_ok
        candidate = decline_ok & base_df["StabilizationOK"].to_numpy() & base_df["CurveUpOK"].to_numpy()
        # cooldown: no other candidate (this same pct/BASE_BARS candidate set) within the
        # preceding COOLDOWN_BARS bars, checked against event POSITIONS (EventPos), not row index
        cand_series = pd.Series(False, index=np.arange(n))
        cand_series.iloc[base_df["EventPos"].to_numpy()[candidate]] = True
        cand_roll = cand_series.rolling(COOLDOWN_BARS, min_periods=1).sum().shift(1).fillna(0)
        cooldown_ok = cand_roll.to_numpy()[base_df["EventPos"].to_numpy()] == 0
        base_df[f"Signal_pct{pct}"] = candidate & cooldown_ok

    base_tables[BASE_BARS] = base_df

hdr("SAVE CSV")
all_cols = sorted(set().union(*[set(t.columns) for t in base_tables.values()], set(cross_only_events.columns)))
combined = pd.concat(
    [cross_only_events.reindex(columns=all_cols)] +
    [t.reindex(columns=all_cols) for t in base_tables.values()],
    ignore_index=True,
)
combined.to_csv(OUT_CSV, index=False)
print(f"saved {len(combined):,} rows (3 underlying tables) -> {OUT_CSV}")

GROUP_SPECS = [("CrossOnly", None, None)]
for BASE_BARS in BASE_BARS_GRID:
    for pct in DECLINE_PCTS:
        GROUP_SPECS.append((f"DeclineCross_pct{pct}_base{BASE_BARS}", BASE_BARS, f"DeclineCross_pct{pct}"))
    for pct in DECLINE_PCTS:
        GROUP_SPECS.append((f"Signal_pct{pct}_base{BASE_BARS}", BASE_BARS, f"Signal_pct{pct}"))


def get_group_df(label, base_bars, col):
    if base_bars is None:
        return cross_only_events
    t = base_tables[base_bars]
    return t[t[col]]


def summarize(filter_period=None, filter_session=None, label="ALL"):
    rows_out = []
    for name, base_bars, col in GROUP_SPECS:
        sub = get_group_df(name, base_bars, col)
        if filter_period is not None:
            sub = sub[sub.Period == filter_period]
        if filter_session is not None:
            sub = sub[sub.SessionBucket == filter_session]

        def pct_true(c):
            resolved = sub[c].notna()
            nres = resolved.sum()
            return 100 * (sub.loc[resolved, c] == True).sum() / nres if nres else float("nan")  # noqa: E712

        rows_out.append(dict(
            Group=name, n=len(sub),
            MedianR=sub.R.median() if len(sub) else float("nan"),
            P75R=sub.R.quantile(0.75) if len(sub) else float("nan"),
            P90R=sub.R.quantile(0.9) if len(sub) else float("nan"),
            Pct1RFirst=pct_true("Reached1R"), Pct2RFirst=pct_true("Reached2R"),
            Pct3RFirst=pct_true("Reached3R"),
            MedRise30=sub.MaxRise30.median(), MedDrop30=sub.MaxDrop30.median(),
            MedRise60=sub.MaxRise60.median(), MedDrop60=sub.MaxDrop60.median(),
            MedRise120=sub.MaxRise120.median(), MedDrop120=sub.MaxDrop120.median(),
        ))
    out = pd.DataFrame(rows_out)
    hdr(label)
    print(out.to_string(index=False))
    return out


hdr("SUMMARY - ALL GROUPS SIDE BY SIDE (all periods, all sessions)")
summarize(label="All groups (overall)")

hdr("SPLIT BY PERIOD")
for p in ["2019-2022", "2023-2026"]:
    summarize(filter_period=p, label=f"All groups - {p}")

hdr("SPLIT BY SESSION BUCKET")
for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
    summarize(filter_session=sess, label=f"All groups - {sess}")

hdr("5 SAMPLE SIGNALS (from the 4 full-Signal groups)")
sig_cols = [c for c in GROUP_SPECS if c[0].startswith("Signal_")]
sample_rows = []
for name, base_bars, col in sig_cols:
    sub = base_tables[base_bars][base_tables[base_bars][col]].copy()
    sub["WhichGroup"] = name
    sample_rows.append(sub)
all_sig = pd.concat(sample_rows, ignore_index=True) if sample_rows else pd.DataFrame()
if len(all_sig):
    all_sig = all_sig.sort_values("EventTime")
    picks_idx = sorted(set(np.linspace(0, len(all_sig) - 1, 5).astype(int)))
    picks = all_sig.iloc[picks_idx]
    for _, row in picks.iterrows():
        print(f"\nEventTime={row.EventTime}  Group={row.WhichGroup}")
        print(f"  Bottom={row.Bottom:.2f} at {row.BottomTime}")
        print(f"  SMA20[t]={row.SMA20_t:.4f}  SMA20[t-3]={row.SMA20_tm3:.4f}")
        print(f"  Close={row.Close:.2f}  Entry={row.Entry:.2f}  Stop={row.Stop:.2f}  R={row.R:.2f}")
else:
    print("no full-signal events found in this grid")
