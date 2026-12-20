"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Studies whether an SMA20 "turn up after a decline" condition, layered on top of a plain
close-crosses-above-SMA20 event, says anything useful about what happens next - compared against
a plain-cross baseline and a decline-only (no turn requirement) control.

DATA: MNQ 1-minute, full 24h, via dashboard.data.load_full_history (cache actually starts
2019-05-05, not Jan 2019, and keeps growing with the live feed - re-running this script later
will pick up more/different events; that is data drift, not a logic change).

SMA20 = close.rolling(20).mean() - a PLAIN rolling mean over the raw bar sequence, NOT
session-reset (unlike VWAP's deliberate 18:00 ET anchor - nothing in the spec asks for that here,
so the indicator itself is computed continuously across session boundaries, same as a chart's
SMA would show; only the SIGNAL validity is session/gap/roll-gated, exactly as specified).

DEFINITIONS (restated from the spec):
  UP(t)            = SMA20[t] > SMA20[t - SLOPE_BARS]
  PRIOR DECLINE     = SMA20[t-SLOPE_BARS] - SMA20[t-SLOPE_BARS-30] <= -DECLINE_PCT% * close[t]
  CROSS FROM BELOW = close[t-1] < SMA20[t-1] AND close[t] > SMA20[t]
  SIGNAL(t)        = PRIOR DECLINE AND CROSS FROM BELOW AND:
                        TURN_MODE "first":  UP(t) AND NOT UP(t-1)
                        TURN_MODE "active": UP(t)
                     AND every step from t-SLOPE_BARS-30 to t is contiguous (same session, no
                       gap, no roll date) AND minutes_since_session_start[t] >= 30.

GRID: DECLINE_PCT in {0.10, 0.20} x SLOPE_BARS in {1, 3} x TURN_MODE in {first, active} = 8 combos.

AMBIGUITY RESOLVED EXPLICITLY: "DECLINE ONLY" is specified "for each DECLINE_PCT", but the decline
formula itself references SLOPE_BARS and can't be evaluated without one. This script reports
DECLINE ONLY per (DECLINE_PCT, SLOPE_BARS) PAIR - 4 rows, not 2 - each directly comparable to its
two "first"/"active" full-signal siblings that share the same (DECLINE_PCT, SLOPE_BARS).

GROUPS (13 total): Baseline (CROSS only - two-bar session/gap/roll validity + the same 30-minute
post-session-start exclusion as every other group, no decline/turn requirement at all) ->
DeclineOnly x4 -> Signal x8. Every narrower group is a strict subset of Baseline's bar set, so the
per-bar outcome fields below are computed ONCE for every bar in Baseline, then each group is just
a filter over that one table (not 13 separate per-event passes).

OUTCOMES per event, R = close[t] - low[t]:
  - Reached1R / Reached2R: unbounded forward race from close[t], target close[t]+k*R vs low[t]
    (first touch wins, same-bar ties go to the down side - same convention as the other R-based
    research script in this folder).
  - Reached1R_FromEntry: only when bar t+1 breaks high[t] (entry = high[t]); target
    high[t]+1*R vs low[t], scan starting at t+1.
  - Plus10Before10 / Plus20Before10: FIXED-POINT races, BOTH targets measured from close[t] (NOT
    low[t] - a deliberately different convention from the R-based races and from the other
    research script's low[t]-anchored race): up = close[t]+10 (or +20), down = close[t]-10.
  - MaxRise/MaxDrop at 15/30/60 minutes: same as the other research scripts, next 15/30/60 bars,
    not session-capped.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history
from dashboard.vwap import session_date_series

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "research" / "sma20_turn_cross_events.csv"

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

SMA_LEN = 20
LOOKBACK_BARS = 30
SKIP_FIRST_MINUTES = 30.0
DECLINE_PCTS = (0.10, 0.20)
SLOPE_BARS_GRID = (1, 3)
TURN_MODES = ("first", "active")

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

# gap/roll-skip + session bucket - same convention as the other research scripts in this folder.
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

hdr("SESSION-CONTIGUITY RUN LENGTH (vectorized)")
reset = ~contiguous_pair
group_id = np.cumsum(reset)
group_start = np.zeros(n, dtype=np.int64)
nz = np.where(reset)[0]
group_start[nz] = nz
group_start = np.maximum.accumulate(group_start)
valid_run = np.arange(n) - group_start  # valid_run[t] = how many contiguous steps end at t

time_ok = mins_since_start >= SKIP_FIRST_MINUTES

hdr("CROSS FROM BELOW + BASELINE")


def shifted(arr, k):
    out = np.full(n, np.nan)
    if k > 0:
        out[k:] = arr[:-k]
    else:
        out[:] = arr
    return out


cross = np.zeros(n, dtype=bool)
cross[1:] = (close[:-1] < sma[:-1]) & (close[1:] > sma[1:])

baseline_mask = cross & contiguous_pair & time_ok
print(f"Baseline (CROSS, 2-bar valid, time-ok): {baseline_mask.sum():,}")

hdr("DECLINE / TURN CONDITIONS PER (DECLINE_PCT, SLOPE_BARS)")
group_masks = {"Baseline": baseline_mask}

for slope in SLOPE_BARS_GRID:
    sma_at_turn = shifted(sma, slope)
    sma_30_before_turn = shifted(sma, slope + LOOKBACK_BARS)
    up_t = sma > sma_at_turn
    up_tm1 = shifted(up_t.astype(float), 1).astype(bool)
    valid_ok = valid_run >= (slope + LOOKBACK_BARS)
    for pct in DECLINE_PCTS:
        decline_amt = sma_at_turn - sma_30_before_turn
        decline_ok = decline_amt <= -(pct / 100.0) * close
        decline_ok = decline_ok & ~np.isnan(decline_amt)
        decline_only_mask = cross & decline_ok & valid_ok & time_ok
        key = f"DeclineOnly_pct{pct}_slope{slope}"
        group_masks[key] = decline_only_mask
        print(f"{key}: {decline_only_mask.sum():,}")
        for mode in TURN_MODES:
            turn_ok = (up_t & ~up_tm1) if mode == "first" else up_t
            signal_mask = decline_only_mask & turn_ok
            skey = f"Signal_pct{pct}_slope{slope}_{mode}"
            group_masks[skey] = signal_mask
            print(f"  {skey}: {signal_mask.sum():,}")

hdr("FORWARD OUTCOMES (computed once per bar in the Baseline superset)")


def max_rise_drop(t, w):
    end = min(n, t + 1 + w)
    if end <= t + 1:
        return np.nan, np.nan
    rise = float(high[t + 1:end].max() - close[t])
    drop = float(close[t] - low[t + 1:end].min())
    return rise, drop


def race_up_first(start_pos, down_target, up_target):
    """Unbounded forward race (growing-chunk search): first touch wins, same-bar ties go to the
    down side. Returns True (up first), False (down first/tie), or None (unresolved - data
    ended)."""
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


baseline_idx = np.where(baseline_mask)[0]
print(f"computing outcomes for {len(baseline_idx):,} baseline bars...")

rows = []
for t in baseline_idx:
    if t + 1 >= n:
        continue  # no room for even a single forward bar - skip (negligible, only the final bar)
    r_val = float(close[t] - low[t])
    range_val = float(high[t] - low[t])
    reached_1r = race_up_first(t + 1, low[t], close[t] + 1.0 * r_val)
    reached_2r = race_up_first(t + 1, low[t], close[t] + 2.0 * r_val)
    entry_confirmed = bool(t + 1 < n and high[t + 1] > high[t])
    reached_1r_entry = (
        race_up_first(t + 1, low[t], high[t] + 1.0 * r_val) if entry_confirmed else None
    )
    plus10_before_10 = race_up_first(t + 1, close[t] - 10.0, close[t] + 10.0)
    plus20_before_10 = race_up_first(t + 1, close[t] - 10.0, close[t] + 20.0)
    rise15, drop15 = max_rise_drop(t, 15)
    rise30, drop30 = max_rise_drop(t, 30)
    rise60, drop60 = max_rise_drop(t, 60)

    rows.append(dict(
        EventPos=t, EventTime=idx[t], Close=float(close[t]), Low=float(low[t]),
        SMA20=float(sma[t]), R=r_val, Range=range_val,
        SessionBucket=assign_session(minute_of_day[t]), Period=assign_period(idx[t]),
        Reached1R=reached_1r, Reached2R=reached_2r, EntryConfirmed=entry_confirmed,
        Reached1R_FromEntry=reached_1r_entry,
        Plus10Before10=plus10_before_10, Plus20Before10=plus20_before_10,
        MaxRise15=rise15, MaxDrop15=drop15, MaxRise30=rise30, MaxDrop30=drop30,
        MaxRise60=rise60, MaxDrop60=drop60,
    ))

events = pd.DataFrame(rows).set_index("EventPos")
events_pos = events.index.to_numpy()

for key, mask in group_masks.items():
    events[key] = mask[events_pos]

events = events.reset_index()
events.to_csv(OUT_CSV, index=False)
print(f"saved {len(events):,} baseline-superset events (13 group-membership columns) -> {OUT_CSV}")

GROUP_ORDER = ["Baseline"]
for slope in SLOPE_BARS_GRID:
    for pct in DECLINE_PCTS:
        GROUP_ORDER.append(f"DeclineOnly_pct{pct}_slope{slope}")
        for mode in TURN_MODES:
            GROUP_ORDER.append(f"Signal_pct{pct}_slope{slope}_{mode}")


def summarize(df_in, label):
    rows_out = []
    for g in GROUP_ORDER:
        sub = df_in[df_in[g]]

        def pct_true(col, restrict=None):
            base = sub if restrict is None else sub[restrict]
            resolved = base[col].notna()
            nres = resolved.sum()
            return 100 * (base.loc[resolved, col] == True).sum() / nres if nres else float("nan")  # noqa: E712

        confirmed = sub["EntryConfirmed"] == True  # noqa: E712
        rows_out.append(dict(
            Group=g, n=len(sub), MedianR=sub.R.median() if len(sub) else float("nan"),
            Pct1RFirst=pct_true("Reached1R"), Pct2RFirst=pct_true("Reached2R"),
            Pct1RFirstFromEntry=pct_true("Reached1R_FromEntry", restrict=confirmed),
            Pct10Before10=pct_true("Plus10Before10"), Pct20Before10=pct_true("Plus20Before10"),
            MedRise15=sub.MaxRise15.median(), MedDrop15=sub.MaxDrop15.median(),
            MedRise30=sub.MaxRise30.median(), MedDrop30=sub.MaxDrop30.median(),
            MedRise60=sub.MaxRise60.median(), MedDrop60=sub.MaxDrop60.median(),
        ))
    out = pd.DataFrame(rows_out)
    hdr(label)
    print(out.to_string(index=False))
    return out


hdr("SUMMARY - ALL GROUPS SIDE BY SIDE (all periods, all sessions)")
summarize(events, "All groups (overall)")

hdr("SPLIT BY PERIOD")
for label in ["2019-2022", "2023-2026"]:
    summarize(events[events.Period == label], f"All groups - {label}")

hdr("SPLIT BY SESSION BUCKET")
for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
    summarize(events[events.SessionBucket == sess], f"All groups - {sess}")

hdr("3 SAMPLE SIGNALS (from the 8 full-signal groups)")
signal_cols_all = [c for c in GROUP_ORDER if c.startswith("Signal_")]
any_signal = events[signal_cols_all].any(axis=1)
sig_events = events[any_signal].copy()
sig_events["WhichGroups"] = sig_events[signal_cols_all].apply(
    lambda r: ",".join([c for c in signal_cols_all if r[c]]), axis=1
)
if len(sig_events):
    picks = sig_events.sort_values("EventTime").iloc[
        sorted(set([0, len(sig_events) // 2, len(sig_events) - 1]))
    ]
    for _, row in picks.iterrows():
        slope_used = [int(c.split("_slope")[1].split("_")[0]) for c in signal_cols_all
                      if row[c]][0]
        t = int(row["EventPos"])
        print(f"\nEventTime={row.EventTime}  Groups={row.WhichGroups}")
        print(f"  SMA20[t]={sma[t]:.4f}  SMA20[t-{slope_used}]={sma[t - slope_used]:.4f}  "
              f"Close={row.Close:.2f}  Low={row.Low:.2f}")
else:
    print("no full-signal events found in this grid")
