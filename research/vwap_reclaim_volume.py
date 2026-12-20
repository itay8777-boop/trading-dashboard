"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard, any strategy, or
dashboard/vwap.py. Studies volume behavior around VWAP Lower Band #2 "reclaim" events (price
closing back above the band after closing below it) and whether high relative volume on the
reclaim bar says anything about what happens next.

DATA: MNQ 1-minute, full 24h, via dashboard.data.load_full_history (cache actually starts
2019-05-05, not Jan 2019, and keeps growing with the live feed - re-running this script later
will pick up more/different events; that is data drift, not a logic change).

VWAP: compute_vwap() (dashboard/vwap.py) - the same calculation the chart's VWAP indicator uses.
Session anchor (18:00 ET reset), source hlc3, Standard Deviation bands. Lower Band #2 =
VWAP - 2*stdev.

EVENT (reclaim) at bar t: close[t-1] < band[t-1] AND close[t] > band[t]. Bars t-1 and t must be
in the same session, with no >1-minute gap between them and neither on a contract-roll date
(data_cache/MNQ_rolls.json). Events in the first 30 minutes after the 18:00 ET session reset are
excluded (the band's stdev estimate is still unstable with almost no samples that early).

CONVENTIONS (stated explicitly since the spec leaves them open):
  - RVOL_20 uses the preceding 20 bars with no session restriction (plain calendar bars).
  - "Bars below band before reclaim" is a run-length ending at t-1 that does NOT cross a
    session/gap/roll boundary (consistent with how every other script/engine in this project
    treats session continuity).
  - Max rise/drop over 15/30/60 minutes are measured over the next 15/30/60 bars, NOT capped at
    session end (the spec doesn't ask for a cap here, unlike the VWAP-touch check below).
  - "Broke low[t] before rising 10pts above close[t]" is an unbounded forward race (first touch
    wins) - events where neither happens before the data ends are reported separately as
    UNRESOLVED, not forced into either bucket.
  - "Touched VWAP within the session" IS capped at the session boundary (the spec says so
    explicitly for this one).

BAR-SIZE CONTROL (added in this update): the earlier report's "% broke low[t] first" used a FIXED
10pt target, so bigger reclaim bars (low[t] far below close[t]) mechanically look more likely to
"hold" simply because their low is further away - a bar-size confound, not necessarily a volume
effect. To separate the two: R = close[t] - low[t] (the reclaim bar's own range below its close),
and the race target scales with R (close[t]+1R, close[t]+2R) instead of a fixed point count.
Events are also split into R tertiles (small/medium/large, global boundaries) and the RVOL_TOD
quintile breakdown of "% reached +1R first" is shown WITHIN each tertile - if volume still
predicts the outcome after conditioning on bar size, the effect survives the control.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history
from dashboard.vwap import compute_vwap, session_date_series

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "research" / "vwap_reclaim_volume_events.csv"

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

BAND_MULT = 2.0
SKIP_FIRST_MINUTES = 30.0
RVOL20_WINDOW = 20
RVOL_TOD_SESSIONS = 20
RISE_TARGET_PTS = 10.0
HORIZONS = (15, 30, 60)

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
vwap = result["vwap"].to_numpy(dtype=float)

idx = df.index
times = idx.to_numpy()
open_ = df["Open"].to_numpy(dtype=float)
high = df["High"].to_numpy(dtype=float)
low = df["Low"].to_numpy(dtype=float)
close = df["Close"].to_numpy(dtype=float)
volume = df["Volume"].to_numpy(dtype=float)
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()

# gap/roll-skip - same convention as the other research scripts in this folder.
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
mins_since_start = (times - (sess_date - np.timedelta64(6, "h"))) / np.timedelta64(1, "m")

# contiguous_pair[i]: bar i-1 -> i is a valid, uninterrupted step (same session, no gap, no roll).
contiguous_pair = np.zeros(n, dtype=bool)
contiguous_pair[1:] = (
    (sess_date[1:] == sess_date[:-1]) & (~has_gap[1:])
    & (~is_roll[1:]) & (~is_roll[:-1])
)

hdr("EVENT DETECTION")
pair_ok = np.zeros(n, dtype=bool)
pair_ok[1:] = contiguous_pair[1:] & ~np.isnan(band[:-1]) & ~np.isnan(band[1:])

below = close < band
above = close > band
event_mask = np.zeros(n, dtype=bool)
event_mask[1:] = (
    pair_ok[1:] & below[:-1] & above[1:] & (mins_since_start[1:] >= SKIP_FIRST_MINUTES)
)
event_idx = np.where(event_mask)[0]
print(f"raw reclaim events: {len(event_idx):,}")

hdr("BARS-BELOW-BAND RUN LENGTH (vectorized, ends at t-1)")
below_ok = below & ~np.isnan(band)
below_ok_prev = np.zeros(n, dtype=bool)
below_ok_prev[1:] = below_ok[:-1]
# a run STARTS at i (below_ok[i] True) when either the pair isn't contiguous (session/gap/roll
# break) or the previous bar wasn't itself below the band - NOT just "not contiguous" alone,
# which would wrongly keep extending a streak across an intervening non-below bar.
start_of_run = below_ok & (~contiguous_pair | ~below_ok_prev)
group_id = np.cumsum(start_of_run)
group_start = np.zeros(n, dtype=np.int64)
nz = np.where(start_of_run)[0]
group_start[nz] = nz
group_start = np.maximum.accumulate(group_start)
run_pos = np.arange(n) - group_start + 1
streak = np.where(below_ok, run_pos, 0)

hdr("RVOL_20 (previous 20 bars, no session restriction)")
vol_series = pd.Series(volume, index=np.arange(n))
rvol20_mean = vol_series.rolling(RVOL20_WINDOW).mean().shift(1).to_numpy()
rvol_20 = volume / rvol20_mean

hdr("RVOL_TOD (same minute-of-day, previous 20 sessions)")
tod_df = pd.DataFrame({"pos": np.arange(n), "minute_of_day": minute_of_day,
                        "sess_date": sess_date, "volume": volume})
tod_df = tod_df.sort_values(["minute_of_day", "sess_date", "pos"])
tod_df["tod_mean"] = (
    tod_df.groupby("minute_of_day")["volume"]
    .transform(lambda s: s.shift(1).rolling(RVOL_TOD_SESSIONS, min_periods=RVOL_TOD_SESSIONS).mean())
)
tod_df = tod_df.sort_values("pos")
rvol_tod_mean = tod_df["tod_mean"].to_numpy()
rvol_tod = volume / rvol_tod_mean

hdr("FORWARD OUTCOMES (per event)")


def max_rise_drop(t, w):
    end = min(n, t + 1 + w)
    if end <= t + 1:
        return np.nan, np.nan
    seg_high = high[t + 1:end]
    seg_low = low[t + 1:end]
    rise = float(seg_high.max() - close[t])
    drop = float(close[t] - seg_low.min())
    return rise, drop


def broke_low_first(t):
    """Unbounded forward race: low[j]<=low[t] vs high[j]>=close[t]+RISE_TARGET_PTS, first wins.
    Growing-chunk search (same technique used throughout this project's engines/scripts) -
    cheap here since it only runs once per event, not once per bar."""
    target_up = close[t] + RISE_TARGET_PTS
    target_dn = low[t]
    chunk = 256
    pos = t + 1
    while pos < n:
        end = min(n, pos + chunk)
        hit_dn = low[pos:end] <= target_dn
        hit_up = high[pos:end] >= target_up
        hit = hit_dn | hit_up
        if hit.any():
            j = pos + int(np.argmax(hit))
            return bool(hit_dn[j - pos])
        pos = end
        chunk *= 4
    return None  # unresolved - data ended first


def race_reach_up_first(start_pos, down_target, up_target):
    """Generic version of broke_low_first's race: unbounded forward scan from start_pos
    (inclusive) for the first touch of low<=down_target vs high>=up_target. Returns True if the
    up target was reached first, False if the down target won (including same-bar ties - down
    wins ties, same convention as broke_low_first), None if neither happened before data ended."""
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


def touched_vwap_in_session(t):
    this_sess = sess_date[t]
    chunk = 256
    pos = t + 1
    while pos < n and sess_date[pos] == this_sess:
        end = min(n, pos + chunk)
        seg_end = end
        while seg_end > pos and sess_date[seg_end - 1] != this_sess:
            seg_end -= 1
        if seg_end > pos:
            hit = high[pos:seg_end] >= vwap[pos:seg_end]
            if hit.any():
                return True
        pos = end
        chunk *= 4
    return False


rows = []
for t in event_idx:
    rise15, drop15 = max_rise_drop(t, 15)
    rise30, drop30 = max_rise_drop(t, 30)
    rise60, drop60 = max_rise_drop(t, 60)
    run_len = int(streak[t - 1]) if t - 1 >= 0 else 0
    below_start = t - run_len
    avg_vol_below = float(volume[below_start:t].mean()) if run_len > 0 else float("nan")

    r_val = float(close[t] - low[t])
    range_val = float(high[t] - low[t])
    reached_1r = race_reach_up_first(t + 1, low[t], close[t] + 1.0 * r_val)
    reached_2r = race_reach_up_first(t + 1, low[t], close[t] + 2.0 * r_val)
    entry_confirmed = bool(t + 1 < n and high[t + 1] > high[t])
    reached_1r_entry = (
        race_reach_up_first(t + 1, low[t], high[t] + 1.0 * r_val) if entry_confirmed else None
    )

    rows.append(dict(
        EventPos=t, EventTime=idx[t], SessionDate=pd.Timestamp(sess_date[t]),
        Band=float(band[t]), VWAP=float(vwap[t]), Close=float(close[t]),
        PrevClose=float(close[t - 1]), PrevBand=float(band[t - 1]),
        Volume=float(volume[t]), RVOL_20=float(rvol_20[t]), RVOL_TOD=float(rvol_tod[t]),
        BarsBelowBand=run_len, AvgVolumeBelow=avg_vol_below,
        SessionBucket=assign_session(minute_of_day[t]), Period=assign_period(idx[t]),
        MaxRise15=rise15, MaxDrop15=drop15, MaxRise30=rise30, MaxDrop30=drop30,
        MaxRise60=rise60, MaxDrop60=drop60,
        BrokeLowFirst=broke_low_first(t), TouchedVWAP=touched_vwap_in_session(t),
        R=r_val, Range=range_val, Reached1R=reached_1r, Reached2R=reached_2r,
        EntryConfirmed=entry_confirmed, Reached1R_FromEntry=reached_1r_entry,
    ))

events = pd.DataFrame(rows)
events.to_csv(OUT_CSV, index=False)
print(f"saved {len(events):,} events -> {OUT_CSV}")

hdr("1. EVENT COUNT + RVOL DISTRIBUTIONS")
print(f"Total events: {len(events):,}")
for col in ["RVOL_20", "RVOL_TOD"]:
    s = events[col].dropna()
    print(f"\n{col} (n={len(s):,}, {events[col].isna().sum():,} NaN - insufficient history):")
    print(s.quantile([0.25, 0.5, 0.75, 0.9]).rename({0.25: "p25", 0.5: "median", 0.75: "p75",
                                                       0.9: "p90"}))


def quintile_table(df_in, qcol, label):
    sub = df_in.dropna(subset=[qcol]).copy()
    sub["Q"] = pd.qcut(sub[qcol], 5, labels=[f"Q{i}" for i in range(1, 6)], duplicates="drop")
    rows_out = []
    for q, g in sub.groupby("Q", observed=True):
        resolved = g["BrokeLowFirst"].notna()
        n_resolved = resolved.sum()
        pct_broke_low = 100 * (g.loc[resolved, "BrokeLowFirst"] == True).sum() / n_resolved if n_resolved else float("nan")  # noqa: E712
        rows_out.append(dict(
            Group=q, n=len(g),
            MedRise15=g.MaxRise15.median(), MedDrop15=g.MaxDrop15.median(),
            MedRise30=g.MaxRise30.median(), MedDrop30=g.MaxDrop30.median(),
            MedRise60=g.MaxRise60.median(), MedDrop60=g.MaxDrop60.median(),
            PctBrokeLowFirst=pct_broke_low, Unresolved=len(g) - n_resolved,
            PctTouchedVWAP=100 * g.TouchedVWAP.mean(),
        ))
    out = pd.DataFrame(rows_out)
    hdr(label)
    print(out.to_string(index=False))
    return out


hdr("2. QUINTILES BY RVOL_TOD")
quintile_table(events, "RVOL_TOD", "By RVOL_TOD quintile (all periods, all sessions)")

hdr("3. QUINTILES BY RVOL_20")
quintile_table(events, "RVOL_20", "By RVOL_20 quintile (all periods, all sessions)")

hdr("4. RVOL_TOD QUINTILE TABLE BY PERIOD")
for label, sub in [("2019-2022", events[events.Period == "2019-2022"]),
                    ("2023-2026", events[events.Period == "2023-2026"])]:
    quintile_table(sub, "RVOL_TOD", f"RVOL_TOD quintiles - {label} (n={len(sub):,})")

hdr("5. RVOL_TOD QUINTILE TABLE BY SESSION BUCKET")
for sess in ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]:
    sub = events[events.SessionBucket == sess]
    quintile_table(sub, "RVOL_TOD", f"RVOL_TOD quintiles - {sess} (n={len(sub):,})")

hdr("6. BAR-SIZE CONTROL - R-SCALED RACES PER RVOL_TOD QUINTILE (items 1+2)")
n_zero_r = int((events["R"] <= 0).sum())
print(f"events with R<=0 (close==low, degenerate): {n_zero_r:,} of {len(events):,}")


def r_scaled_quintile_table(df_in, label):
    sub = df_in.dropna(subset=["RVOL_TOD"]).copy()
    sub["Q"] = pd.qcut(sub["RVOL_TOD"], 5, labels=[f"Q{i}" for i in range(1, 6)], duplicates="drop")
    rows_out = []
    for q, g in sub.groupby("Q", observed=True):
        def pct_true(col):
            resolved = g[col].notna()
            nres = resolved.sum()
            return (100 * (g.loc[resolved, col] == True).sum() / nres if nres else float("nan"),  # noqa: E712
                    len(g) - nres)

        pct_1r, unres_1r = pct_true("Reached1R")
        pct_2r, unres_2r = pct_true("Reached2R")
        confirmed = g[g["EntryConfirmed"] == True]  # noqa: E712
        if len(confirmed):
            resolved_e = confirmed["Reached1R_FromEntry"].notna()
            nres_e = resolved_e.sum()
            pct_1r_entry = 100 * (confirmed.loc[resolved_e, "Reached1R_FromEntry"] == True).sum() / nres_e if nres_e else float("nan")  # noqa: E712
        else:
            pct_1r_entry = float("nan")
        rows_out.append(dict(
            Group=q, n=len(g), MedianR=g.R.median(), MedianRange=g.Range.median(),
            Pct1RFirst=pct_1r, Pct2RFirst=pct_2r,
            PctConfirmedEntry=100 * g["EntryConfirmed"].mean(),
            Pct1RFirstFromEntry=pct_1r_entry, nConfirmed=len(confirmed),
        ))
    out = pd.DataFrame(rows_out)
    hdr(label)
    print(out.to_string(index=False))
    return out


r_scaled_quintile_table(events, "R-scaled races by RVOL_TOD quintile (all periods, all sessions)")

hdr("7. R-SIZE CONTROL: RVOL_TOD QUINTILE TABLE OF % REACHED +1R FIRST, WITHIN EACH R TERTILE")
r_tertile_labels = ["Small R", "Medium R", "Large R"]
events["RGroup"] = pd.qcut(events["R"], 3, labels=r_tertile_labels, duplicates="drop")
r_tertile_edges = pd.qcut(events["R"], 3, duplicates="drop").cat.categories
print("R tertile boundaries (points):")
for lab, interval in zip(r_tertile_labels, r_tertile_edges):
    print(f"  {lab}: {interval}")


def reached1r_quintile_table(df_in, label):
    sub = df_in.dropna(subset=["RVOL_TOD"]).copy()
    if len(sub) < 10:
        hdr(label)
        print(f"too few events (n={len(sub)}) - skipped")
        return
    sub["Q"] = pd.qcut(sub["RVOL_TOD"], 5, labels=[f"Q{i}" for i in range(1, 6)], duplicates="drop")
    rows_out = []
    for q, g in sub.groupby("Q", observed=True):
        resolved = g["Reached1R"].notna()
        nres = resolved.sum()
        pct = 100 * (g.loc[resolved, "Reached1R"] == True).sum() / nres if nres else float("nan")  # noqa: E712
        rows_out.append(dict(Group=q, n=len(g), MedianR=g.R.median(), Pct1RFirst=pct,
                              Unresolved=len(g) - nres))
    out = pd.DataFrame(rows_out)
    hdr(label)
    print(out.to_string(index=False))


for rg in r_tertile_labels:
    sub = events[events.RGroup == rg]
    reached1r_quintile_table(sub, f"RVOL_TOD quintiles within {rg} (n={len(sub):,})")

hdr("8. ITEM 7 SPLIT BY PERIOD (2019-2022)")
for rg in r_tertile_labels:
    sub = events[(events.RGroup == rg) & (events.Period == "2019-2022")]
    reached1r_quintile_table(sub, f"RVOL_TOD quintiles within {rg}, 2019-2022 (n={len(sub):,})")

hdr("9. ITEM 7 SPLIT BY PERIOD (2023-2026)")
for rg in r_tertile_labels:
    sub = events[(events.RGroup == rg) & (events.Period == "2023-2026")]
    reached1r_quintile_table(sub, f"RVOL_TOD quintiles within {rg}, 2023-2026 (n={len(sub):,})")

hdr("3 SAMPLE EVENTS")
sample_cols = ["EventTime", "Band", "Close", "Volume", "RVOL_TOD"]
valid = events.dropna(subset=["RVOL_TOD"]).reset_index(drop=True)
picks = valid.iloc[[0, len(valid) // 2, len(valid) - 1]]
print(picks[sample_cols].to_string(index=False))
