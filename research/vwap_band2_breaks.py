"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard, any strategy, or
dashboard/vwap.py. Imports vwap.compute_vwap()/session_date_series() directly (not reimplemented)
so the anchor/session-reset/band math is byte-for-byte what the chart uses. Reads the MNQ 1m
cache read-only via dashboard.data.load_full_history, same convention as
research/consolidation_breakout_test.py (session buckets, 2019-2022/2023-2026 split all copied
from there for consistency, not reimplemented differently).

DATA: MNQ 1-minute, full history, extended hours. The cache actually starts 2019-05-05 (not
Jan 2019) through today - reported, not silently assumed.

VWAP: Session anchor (18:00 ET reset - see vwap.session_date_series), source hlc3, Standard
Deviation bands, multipliers (1.0, 2.0) -> Band #1 / Band #2. Lower Band #2 = vwap - 2*stdev,
stdev recovered per-bar as (vwap - lower_2) / 2 (vwap.py doesn't expose stdev directly).

EVENT DEFINITION:
  start: a bar's CLOSE crosses from >= lower_2 to < lower_2 (close < lower_2, rising edge of
         "below").
  end:   the EARLIER of (a) the first later bar whose close > lower_2 ("recovered"), or
         (b) that session's 17:00 ET cutoff ("session_end"). The cutoff is derived directly
         from vwap.session_date_series (session_date - 6h = that session's 18:00 start,
         + 17h = the 17:00 end) - not a separately-invented session boundary.
  One event = one continuous breach, regardless of how many bars it spans.

Found via vectorized boundary search (np.searchsorted over precomputed "recovered"/"cutoff"
position arrays), not a bar-by-bar Python loop - the series is ~2.6M bars.

INTERPRETIVE CHOICES (flagged, not hidden):
1. "Touched" Band #1 / VWAP means price RECOVERING UP to reach them (high >= level), not falling
   further down to them. Band #2 < Band #1 < VWAP always, and the event already starts below
   Band #2, so "low <= lower_1" would be true at essentially the very first bar by construction
   (Band #1 sits above Band #2) - a tautology, not a signal. The genuinely informative reading,
   consistent with "how many points did it fall further below entry close BEFORE either", is
   "how far down does it go before eventually bouncing back up to touch Band #1/VWAP".
2. "within the same session" for that same touch-question is reported in BOTH scopes side by
   side, since a first pass at only the literal "event-start..session's 17:00 cutoff" scope
   returned ~100%/~85-95% (price reverts to VWAP at some point in almost every full session
   regardless of this specific break, so taken alone it was close to a trivial result): columns/
   report lines suffixed "_in_event" are scoped to the break's own start..end (close-based);
   "_in_session" extends through that session's 17:00 cutoff, which can run past this break's own
   end. Both are in the CSV and both report versions.

Costs/strategy: none - this is a pure descriptive/statistical study, no trade simulation.
"""
from pathlib import Path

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

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 120 + f"\n{t}\n" + "=" * 120)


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


# ============================================================== load + compute VWAP
hdr("SETUP - DATA CONFIRMATION")
df = load_full_history("MNQ", "1m", extended_hours=True)
n = len(df)
print(f"bars: {n:,}   {df.index[0]} -> {df.index[-1]}")

result = compute_vwap(df, anchor="Session", source="hlc3", band_mode="Standard Deviation",
                       multipliers=(1.0, 2.0))
print(f"compute_vwap rows: {len(result):,}   columns: {list(result.columns)}")

idx = df.index
close = df["Close"].to_numpy(dtype=float)
low = df["Low"].to_numpy(dtype=float)
high = df["High"].to_numpy(dtype=float)
vwap_arr = result["vwap"].to_numpy(dtype=float)
lower1 = result["lower_1.0"].to_numpy(dtype=float)
lower2 = result["lower_2.0"].to_numpy(dtype=float)
stdev = (vwap_arr - lower2) / 2.0

sess_date = session_date_series(idx)
sess_date_vals = sess_date.to_numpy()  # datetime64[ns], midnight of the session's ENDING calendar day
idx_vals = idx.to_numpy()  # datetime64[ns], sorted ascending (bar index)
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()

n_sessions = sess_date.nunique()
print(f"distinct sessions in data: {n_sessions:,}")

# ============================================================== event detection (vectorized)
valid = ~np.isnan(lower2)
below = valid & (close < lower2)
recovered = valid & (close > lower2)

event_start_mask = below & ~np.concatenate(([False], below[:-1]))
start_positions = np.flatnonzero(event_start_mask)
print(f"candidate event starts: {len(start_positions):,}")

recovered_positions = np.flatnonzero(recovered)
# "touched Band #1 / VWAP" means price RECOVERING UP to reach them (high >= level) - the event
# already starts below Band #2, which is farther from vwap than Band #1 (lower2 < lower1 < vwap),
# so "low <= lower1" would be true at the very first bar almost by construction (not a real
# signal) - the genuinely informative question is how far it falls before bouncing back up to
# these levels, matching "how many points did it fall further below entry close BEFORE either".
band1_touch_positions = np.flatnonzero(~np.isnan(lower1) & (high >= lower1))
vwap_touch_positions = np.flatnonzero(~np.isnan(vwap_arr) & (high >= vwap_arr))

# session cutoff timestamp (17:00 ET on the session's ending calendar day) for every bar,
# then -> bar POSITION of the last bar at/before that cutoff (searchsorted on the sorted index).
cutoff_ts_per_bar = sess_date_vals + np.timedelta64(17, "h")
cutoff_pos_all = np.searchsorted(idx_vals, cutoff_ts_per_bar, side="right") - 1
cutoff_pos_all = np.clip(cutoff_pos_all, 0, n - 1)


def first_at_or_after(positions_sorted, s):
    """First element of positions_sorted that is >= s, or None."""
    j = np.searchsorted(positions_sorted, s, side="left")
    return int(positions_sorted[j]) if j < len(positions_sorted) else None


events = []
for s in start_positions:
    cutoff_pos = int(cutoff_pos_all[s])
    if cutoff_pos < s:  # defensive; shouldn't happen given session_date construction
        cutoff_pos = s

    rec_pos = first_at_or_after(recovered_positions, s)
    if rec_pos is not None and rec_pos <= cutoff_pos:
        end_pos, end_reason = rec_pos, "recovered"
    else:
        end_pos, end_reason = cutoff_pos, "session_end"

    # max distance below the band DURING THE EVENT (start..end inclusive), bar-wise
    # (band value at that SAME bar, not a fixed start-of-event value).
    seg = slice(s, end_pos + 1)
    dist_seg = lower2[seg] - low[seg]
    dist_seg = np.where(np.isnan(dist_seg), -np.inf, dist_seg)
    rel_max = int(np.argmax(dist_seg))
    max_pos = s + rel_max
    max_dist_pts = float(lower2[max_pos] - low[max_pos])
    max_dist_pct = float(max_dist_pts / close[max_pos] * 100.0)
    max_dist_stdevs = float((vwap_arr[max_pos] - low[max_pos]) / stdev[max_pos]) if stdev[max_pos] else np.nan
    # stdev = (vwap-lower2)/2 is a cumulative/expanding estimator (vwap.py) - at the first bar(s)
    # of a session it has almost no samples and can be numerically near-zero even though vwap/
    # lower2 differ by floating-point noise, making max_dist_stdevs explode (not a real market
    # event). Flagged, not silently dropped - see report caveat.
    stdev_degenerate = bool(stdev[max_pos] < 0.01)

    lowest_price_during_event = float(np.min(low[seg]))

    # Two different scopes for "did it touch Band #1 / VWAP", since the literal "within the
    # same session" reading (start..session-cutoff) turned out to be ~100% trivially true in a
    # first pass (price reverts to VWAP at some point in almost every full session regardless of
    # this specific break) - both are kept so the real signal isn't hidden behind a vague choice.
    def first_touch_in(positions_sorted, hi_pos):
        p = first_at_or_after(positions_sorted, s)
        return p if (p is not None and p <= hi_pos) else None

    b1_pos_event = first_touch_in(band1_touch_positions, end_pos)
    vw_pos_event = first_touch_in(vwap_touch_positions, end_pos)
    b1_pos_sess = first_touch_in(band1_touch_positions, cutoff_pos)
    vw_pos_sess = first_touch_in(vwap_touch_positions, cutoff_pos)

    entry_close = float(close[s])

    def max_fall_before(touch_positions, hi_pos):
        cands = [p for p in touch_positions if p is not None]
        stop_pos = min(cands) if cands else hi_pos
        return float(entry_close - np.min(low[s:stop_pos + 1]))

    max_fall_event_pts = max_fall_before([b1_pos_event, vw_pos_event], end_pos)
    max_fall_session_pts = max_fall_before([b1_pos_sess, vw_pos_sess], cutoff_pos)

    start_time = idx[s]
    end_time = idx[end_pos]
    events.append({
        "start_time": start_time,
        "end_time": end_time,
        "duration_min": (end_time - start_time).total_seconds() / 60.0,
        "session": assign_session(minute_of_day[s]),
        "minutes_since_session_start": (start_time - (pd.Timestamp(sess_date_vals[s]) - pd.Timedelta(hours=6))).total_seconds() / 60.0,
        "year": start_time.year,
        "period": assign_period(start_time),
        "entry_close": entry_close,
        "vwap_at_start": float(vwap_arr[s]),
        "lower2_at_start": float(lower2[s]),
        "end_reason": end_reason,
        "lowest_price_during_event": lowest_price_during_event,
        "max_dist_pts": max_dist_pts,
        "max_dist_pct": max_dist_pct,
        "max_dist_stdevs": max_dist_stdevs,
        "max_dist_time": idx[max_pos],
        "stdev_degenerate": stdev_degenerate,
        # _event = scoped to the break's own start..end (close-based). _session = scoped to
        # start..that session's 17:00 cutoff (can extend past this break's own end).
        "touched_band1_in_event": b1_pos_event is not None,
        "touched_vwap_in_event": vw_pos_event is not None,
        "touched_band1_in_session": b1_pos_sess is not None,
        "touched_vwap_in_session": vw_pos_sess is not None,
        "max_fall_before_touch_event_pts": max_fall_event_pts,
        "max_fall_before_touch_session_pts": max_fall_session_pts,
    })

events_df = pd.DataFrame(events)
print(f"events detected: {len(events_df):,}")

events_df.to_csv(OUT_DIR / "vwap_band2_breaks_events.csv", index=False)
print(f"saved: {OUT_DIR / 'vwap_band2_breaks_events.csv'}")


# ============================================================== report
def pct(s, q):
    return float(np.percentile(s, q)) if len(s) else np.nan


def report(ev, title):
    hdr(title)
    n_ev = len(ev)
    years_span = max(1, ev["start_time"].dt.year.nunique()) if n_ev else 1

    print("\n-- 1. Totals --")
    print(f"total events: {n_ev:,}")
    print(f"events per year (years with >=1 event): {n_ev / years_span:,.1f}")
    print(f"average events per session (all {n_sessions:,} sessions in data): {n_ev / n_sessions:,.4f}")

    print("\n-- 2. Breakdown by session --")
    print(ev.groupby("session").size().reindex(
        ["18:00-03:00 ET", "03:00-09:30 ET", "09:30-10:30 ET", "10:30-17:00 ET"]
    ).rename("events").to_string())

    print("\n-- 2. Breakdown by year --")
    print(ev.groupby("year").size().rename("events").to_string())

    n_degenerate = int(ev["stdev_degenerate"].sum())
    print("\n-- 3. Distance below the band --")
    if n_degenerate:
        print(f"NOTE: {n_degenerate} event(s) ({n_degenerate/max(1,n_ev)*100:.2f}%) have a near-zero "
              f"cumulative-stdev estimate at the bar of max distance (almost always the very first "
              f"bar(s) of a session, before enough samples have accumulated) - their 'stdevs below "
              f"VWAP' value is numerically unstable/inflated, not a real market event. Prefer the "
              f"percentiles below over the raw max for that column; max shown excludes them.")
    for col, label in [("max_dist_pts", "points"), ("max_dist_pct", "% of price"),
                        ("max_dist_stdevs", "stdevs below VWAP")]:
        s = ev[col].dropna()
        s_clean = ev.loc[~ev["stdev_degenerate"], col].dropna() if col == "max_dist_stdevs" else s
        print(f"{label:>18}: median={pct(s,50):,.4f}  p75={pct(s,75):,.4f}  "
              f"p90={pct(s,90):,.4f}  p99={pct(s,99):,.4f}  max={s_clean.max():,.4f}")
    print("\ntop 5 events by max_dist_pts:")
    top5 = ev.nlargest(5, "max_dist_pts")[
        ["max_dist_time", "max_dist_pts", "max_dist_pct", "max_dist_stdevs", "start_time"]]
    print(top5.to_string(index=False))

    print("\n-- 4. Duration (minutes) --")
    s = ev["duration_min"]
    print(f"median={pct(s,50):,.2f}  p90={pct(s,90):,.2f}  max={s.max():,.2f}")

    print("\n-- 5. Outcomes --")
    print("  (two scopes: 'in event' = during this break's own start..end; "
          "'in session' = start..that session's 17:00 ET cutoff, can extend past this break's own end)")
    print(f"touched Lower Band #1 - in event:   {ev['touched_band1_in_event'].mean()*100:,.1f}%   "
          f"in session: {ev['touched_band1_in_session'].mean()*100:,.1f}%")
    print(f"touched VWAP           - in event:   {ev['touched_vwap_in_event'].mean()*100:,.1f}%   "
          f"in session: {ev['touched_vwap_in_session'].mean()*100:,.1f}%")
    print(f"stayed below band until session end: {(ev['end_reason']=='session_end').mean()*100:,.1f}%")
    print(f"median points fallen below entry-close before touching Band#1/VWAP "
          f"- in event: {ev['max_fall_before_touch_event_pts'].median():,.4f}   "
          f"in session: {ev['max_fall_before_touch_session_pts'].median():,.4f}")

    print("\n-- 6. 2019-2022 vs 2023-2026 --")
    period_bounds = {
        "2019-2022": (IS_START, IS_END),
        "2023-2026": (OOS_START, idx[-1]),
    }
    for p in ["2019-2022", "2023-2026"]:
        sub = ev[ev["period"] == p]
        lo, hi = period_bounds[p]
        sessions_in_period = int(sess_date[(sess_date >= lo) & (sess_date <= hi)].nunique())
        print(f"\n[{p}]  n={len(sub):,}  sessions_in_period={sessions_in_period:,}")
        if len(sub):
            print(f"  events/session: {len(sub) / max(1, sessions_in_period):,.4f}")
            print(f"  max_dist_pts: median={pct(sub['max_dist_pts'],50):,.4f}  p90={pct(sub['max_dist_pts'],90):,.4f}")
            print(f"  touched Band#1 (in event/session): {sub['touched_band1_in_event'].mean()*100:,.1f}% / "
                  f"{sub['touched_band1_in_session'].mean()*100:,.1f}%   "
                  f"touched VWAP: {sub['touched_vwap_in_event'].mean()*100:,.1f}% / "
                  f"{sub['touched_vwap_in_session'].mean()*100:,.1f}%")
            print(f"  stayed below until session end: {(sub['end_reason']=='session_end').mean()*100:,.1f}%")


report(events_df, "REPORT A - ALL EVENTS")
report(events_df[events_df["minutes_since_session_start"] >= 30].reset_index(drop=True),
       "REPORT B - EXCLUDING EVENTS STARTING WITHIN FIRST 30 MIN OF SESSION (18:00-18:30 ET)")

# ============================================================== 3 sample events for manual chart check
hdr("3 SAMPLE EVENTS (for manual chart cross-check)")
if len(events_df):
    by_time = events_df.sort_values("start_time").reset_index(drop=True)
    sample_idx = [0, len(by_time) // 2, int(events_df["max_dist_pts"].idxmax())]
    sample_rows = pd.concat([by_time.iloc[[sample_idx[0], sample_idx[1]]], events_df.loc[[sample_idx[2]]]])
    print(sample_rows[["start_time", "vwap_at_start", "lower2_at_start", "lowest_price_during_event",
                        "max_dist_pts", "end_reason"]].to_string(index=False))
