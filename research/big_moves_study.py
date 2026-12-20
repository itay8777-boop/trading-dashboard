"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Studies abnormally large 60-minute price moves ("big moves") on MNQ: when they happen, what
precedes them, and whether an early partial move tends to continue or reverse.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet (reused as-is,
never re-copied from the live cache - see the investigation earlier this session on why the
live cache can't be trusted to stay fixed). MNQ 1-minute, ET (the cache's own timestamps are
already ET).

"TRADING DAY" / SESSION label (used for the 20-day lookback, previous-day RTH stats, overnight
gap, and roll-date exclusion): a session is labeled by the calendar date of its 18:00 ET start -
session_date(ts) = (ts - 18h).normalize().date() - the same 18:00-ET-reset convention already
used elsewhere in this project (e.g. streak_small_body's session boundary).

GAPS / ROLL DATES: the whole snapshot is reindexed onto a COMPLETE 1-minute calendar grid (every
minute, real or not) so "does this 60-minute window have all 60 real bars" becomes a simple
rolling-count check on a validity mask - weekend/holiday closures are excluded for free this way
(no bars = no valid window, no special-casing needed), and so are any unexpected intraday data
gaps. A window is additionally excluded if its start falls on an MNQ_rolls.json roll date.

BIG MOVE DEFINITION (normalized so 2019 and 2026 are comparable):
  Windows start every 15 minutes, aligned to clock quarter-hours (:00/:15/:30/:45), and span 60
  minutes: move% = (Close[start+59] - Open[start]) / Open[start] * 100.
  "Normal size" at a given time-of-day SLOT (hour:minute of the window's start) = the median of
  |move%| over that SAME slot on the TRAILING 20 session-days (shifted by 1 day, so "today" is
  never included in its own baseline; min_periods=10 so the metric isn't defined from too little
  history at the start of each slot's life).
  BIG MOVE (window-level) = |move%| >= 3 * normal_size (requires normal_size to be defined).
  EVENT = overlapping flagged windows (any two whose [start, start+60min) spans overlap) merged
  via a standard interval-merge; an event's "size"/direction is taken from its most extreme
  (largest |move%|) constituent window.

PART 2 CONDITIONS - each computed per CANDIDATE WINDOW using only data strictly before that
  window's own start (leading-indicator style):
  - prior-60-min range small / prior-30-min volume high / previous-day RTH range large: each
    judged by a PERCENTILE RANK within the same trailing-20-day, same-time-of-day-slot history
    used for the big-move normal_size (methodological consistency) - "bottom/top 20%" means
    percentile <=20 / >=80 among that trailing history.
  - near yesterday's RTH high/low (within 0.2%), overnight gap at 09:30 >0.5%, another big move
    already happened earlier the same session: direct boolean checks.
  FORWARD comparison ("% before big moves" vs "% in all windows"): built from each EVENT's FIRST
  constituent window only (avoids double-counting overlapping windows inside one event) vs the
  full candidate-window population.
  REVERSE comparison ("when true, % of next windows are big"): computed directly per window - is
  THIS window itself big-move-flagged, given its own leading condition - vs the unconditional
  big-move rate across all windows.

PART 3 CONTINUATION: for every window, check if the first N minutes alone (N=10, N=15 reported
  separately) already moved >= 1x that slot's normal_size. Among those, continuation = does the
  REST of the window (minute N through 59) move further in the SAME direction - reported as a
  rate (%) and as the average of rest_move (in points, and in % of the window's open price)
  signed by the initial direction (positive = extends, negative = reverses). BASELINE = the
  identical computation with no size filter at all (every window, whatever its own first-N-
  minute move's sign happened to be) - this isolates whether "already moved a lot early" changes
  the continuation tendency vs the fully unconditional rate.

OUTPUT: printed tables for all 3 parts; one CSV of every merged big-move event
  (research/big_moves_study_events.csv). No charts.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")

WINDOW_LEN = 60
STRIDE = 15
NORMAL_LOOKBACK_DAYS = 20
NORMAL_MIN_PERIODS = 10
BIG_MOVE_MULT = 3.0
NEWS_TIMES = ["08:30", "10:00", "14:00"]


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df = pd.read_parquet(SNAPSHOT)
print(f"Using frozen snapshot: {SNAPSHOT}")
print(f"Snapshot bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

# =================================================================== REINDEX TO FULL 1m GRID
hdr("REINDEXING TO A COMPLETE 1-MINUTE GRID (gap detection)")
full_idx = pd.date_range(df.index.min().floor("min"), df.index.max(), freq="1min")
g = df.reindex(full_idx)
n = len(g)
print(f"full grid: {n:,} minutes ({df.index.min()} -> {df.index.max()})")

open_arr = g["Open"].to_numpy(dtype=float)
high_arr = g["High"].to_numpy(dtype=float)
low_arr = g["Low"].to_numpy(dtype=float)
close_arr = g["Close"].to_numpy(dtype=float)
vol_arr = g["Volume"].to_numpy(dtype=float)
valid = ~np.isnan(close_arr)
print(f"valid (real) minutes: {valid.sum():,} of {n:,} ({100*valid.sum()/n:.1f}%)")

# rolling count of valid bars ending at each position (for the "all 60 bars real" check)
cumvalid = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])


def valid_run_count(end_pos_arr, length):
    """number of valid bars in (end_pos-length, end_pos] inclusive, vectorized."""
    start = end_pos_arr - length
    return cumvalid[end_pos_arr + 1] - cumvalid[np.clip(start + 1, 0, None)]


session_date = (full_idx - pd.Timedelta(hours=18)).normalize()
minute_of_day = full_idx.hour.to_numpy() * 60 + full_idx.minute.to_numpy()
weekday = full_idx.dayofweek.to_numpy()

# ====================================================================== BUILD CANDIDATE WINDOWS
hdr("BUILDING CANDIDATE 60-MINUTE WINDOWS (stride 15 min)")
start_positions = np.where(full_idx.minute.to_numpy() % STRIDE == 0)[0]
start_positions = start_positions[start_positions + WINDOW_LEN - 1 < n]
print(f"candidate start positions (quarter-hour aligned): {len(start_positions):,}")

end_positions = start_positions + WINDOW_LEN - 1
win_open = open_arr[start_positions]
win_close = close_arr[end_positions]
with np.errstate(invalid="ignore", divide="ignore"):
    move_pct = (win_close - win_open) / win_open * 100.0

full_bars = valid_run_count(end_positions, WINDOW_LEN) == WINDOW_LEN
roll_mask = np.array([session_date[p].date() in roll_dates for p in start_positions])
window_ok = full_bars & ~roll_mask & ~np.isnan(move_pct)

win = pd.DataFrame({
    "pos": start_positions,
    "start_time": full_idx[start_positions],
    "session_date": session_date[start_positions],
    "slot_min": minute_of_day[start_positions],
    "move_pct": move_pct,
    "ok": window_ok,
})
win.loc[~win["ok"], "move_pct"] = np.nan
print(f"valid candidate windows: {int(win['ok'].sum()):,} of {len(win):,} "
      f"({100*win['ok'].sum()/len(win):.1f}%)")

# ============================================================== NORMAL SIZE (trailing 20 days)
hdr("COMPUTING NORMAL SIZE (trailing 20 session-days, same time-of-day slot, shifted 1 day)")
win["abs_move"] = win["move_pct"].abs()
pivot = win.pivot_table(index="session_date", columns="slot_min", values="abs_move", aggfunc="first")
pivot = pivot.sort_index()
normal = pivot.shift(1).rolling(NORMAL_LOOKBACK_DAYS, min_periods=NORMAL_MIN_PERIODS).median()
normal_long = normal.stack(future_stack=True).rename("normal_size").reset_index()
normal_long.columns = ["session_date", "slot_min", "normal_size"]
win = win.merge(normal_long, on=["session_date", "slot_min"], how="left")

win["big_flag"] = win["ok"] & win["normal_size"].notna() & (win["normal_size"] > 0) & \
    (win["abs_move"] >= BIG_MOVE_MULT * win["normal_size"])
print(f"windows with a defined normal_size: {int(win['normal_size'].notna().sum()):,} of {len(win):,}")
print(f"big-move windows (pre-merge): {int(win['big_flag'].sum()):,}")
baseline_big_rate = win.loc[win["normal_size"].notna(), "big_flag"].mean()
print(f"baseline big-move rate (all windows with a defined normal_size): {100*baseline_big_rate:.3f}%")

# ====================================================================== MERGE INTO EVENTS
hdr("MERGING OVERLAPPING FLAGGED WINDOWS INTO EVENTS")
flagged = win[win["big_flag"]].sort_values("start_time").reset_index(drop=True)
events = []
cur = None
for _, row in flagged.iterrows():
    w_start = row["start_time"]
    w_end = w_start + pd.Timedelta(minutes=WINDOW_LEN)
    if cur is None:
        cur = dict(start=w_start, end=w_end, first_pos=row["pos"], rows=[row])
    elif w_start < cur["end"]:
        cur["end"] = max(cur["end"], w_end)
        cur["rows"].append(row)
    else:
        events.append(cur)
        cur = dict(start=w_start, end=w_end, first_pos=row["pos"], rows=[row])
if cur is not None:
    events.append(cur)

event_rows = []
for ev in events:
    rows = pd.DataFrame(ev["rows"])
    peak = rows.loc[rows["abs_move"].idxmax()]
    event_rows.append(dict(
        event_start=ev["start"], event_end=ev["end"],
        duration_min=(ev["end"] - ev["start"]).total_seconds() / 60.0,
        n_windows=len(rows), first_window_start=rows["start_time"].min(),
        peak_move_pct=peak["move_pct"], peak_window_start=peak["start_time"],
        direction="UP" if peak["move_pct"] > 0 else "DOWN",
    ))
events_df = pd.DataFrame(event_rows)
events_df["session_date"] = (events_df["event_start"] - pd.Timedelta(hours=18)).dt.normalize()
events_df["year"] = events_df["event_start"].dt.year
events_df["weekday"] = events_df["event_start"].dt.day_name()
events_df["period"] = events_df["event_start"].apply(assign_period)
events_df.to_csv(ROOT / "research" / "big_moves_study_events.csv", index=False)
print(f"total merged big-move events: {len(events_df):,}")

# ============================================================================= PART 1 - WHEN
hdr("PART 1 - WHEN: big-move events per year")
print(events_df.groupby("year").size().to_string())

hdr("PART 1 - distribution by start time (30-min buckets, 18:00-17:00 ET)")


def bucket_30min(ts):
    shifted = (ts.hour * 60 + ts.minute - 18 * 60) % (24 * 60)
    b = shifted // 30
    start_total = (18 * 60 + b * 30) % (24 * 60)
    end_total = (start_total + 30) % (24 * 60)
    return f"{start_total // 60:02d}:{start_total % 60:02d}-{end_total // 60:02d}:{end_total % 60:02d}"


events_df["bucket30"] = events_df["event_start"].apply(bucket_30min)
bucket_order = [bucket_30min(pd.Timestamp("2026-01-01") + pd.Timedelta(hours=18, minutes=30 * i))
                for i in range(48)]
dist = events_df["bucket30"].value_counts().reindex(bucket_order).fillna(0).astype(int)
print(pd.DataFrame({"Count": dist, "Pct": (100 * dist / len(events_df)).round(2)}).to_string())

hdr("PART 1 - distribution by day of week")
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_dist = events_df["weekday"].value_counts().reindex(dow_order).fillna(0).astype(int)
print(pd.DataFrame({"Count": dow_dist, "Pct": (100 * dow_dist / len(events_df)).round(2)}).to_string())

hdr("PART 1 - % of big moves starting within 15 min after common news times")
rows_out = []
for t in NEWS_TIMES:
    h, m = map(int, t.split(":"))
    lo = h * 60 + m
    hi = lo + 15
    cnt = events_df["event_start"].apply(lambda ts, lo=lo, hi=hi: lo <= ts.hour * 60 + ts.minute < hi).sum()
    rows_out.append(dict(News_Time=t, Count=cnt, Pct=100 * cnt / len(events_df)))
print(pd.DataFrame(rows_out).to_string(index=False))

# ==================================================================== PART 2 - WHAT CAME BEFORE
hdr("PART 2 - BUILDING LEADING-INDICATOR CONDITIONS PER WINDOW")

# previous 60-min range / 30-min volume (ending right before window start), vectorized via
# pandas rolling on the full grid - rolling() with default min_periods=window requires every
# bar in the window to be non-NaN, which is exactly the "all bars real" gate we need, for free.
roll_high60 = pd.Series(high_arr).rolling(60).max().to_numpy()
roll_low60 = pd.Series(low_arr).rolling(60).min().to_numpy()
roll_vol30 = pd.Series(vol_arr).rolling(30).sum().to_numpy()
end_of_prev60 = start_positions - 1  # last bar of the 60-min window ending just before start
end_of_prev30 = start_positions - 1
valid_prev = end_of_prev60 >= 0
prev60_hi = np.where(valid_prev, roll_high60[np.clip(end_of_prev60, 0, None)], np.nan)
prev60_lo = np.where(valid_prev, roll_low60[np.clip(end_of_prev60, 0, None)], np.nan)
prev30_vol = np.where(valid_prev, roll_vol30[np.clip(end_of_prev30, 0, None)], np.nan)

win["prev60_range"] = prev60_hi - prev60_lo
win["prev30_vol"] = prev30_vol


def slot_percentile(value_col):
    piv = win.pivot_table(index="session_date", columns="slot_min", values=value_col, aggfunc="first").sort_index()

    def pct_rank_trailing(s):
        out = np.full(len(s), np.nan)
        vals = s.to_numpy(dtype=float)
        for i in range(len(vals)):
            window_vals = vals[max(0, i - NORMAL_LOOKBACK_DAYS):i]
            window_vals = window_vals[~np.isnan(window_vals)]
            if len(window_vals) < NORMAL_MIN_PERIODS or np.isnan(vals[i]):
                continue
            out[i] = 100.0 * (window_vals < vals[i]).sum() / len(window_vals)
        return pd.Series(out, index=s.index)

    ranked = piv.apply(pct_rank_trailing, axis=0)
    long = ranked.stack(future_stack=True).rename(f"{value_col}_pct").reset_index()
    long.columns = ["session_date", "slot_min", f"{value_col}_pct"]
    return long


win = win.merge(slot_percentile("prev60_range"), on=["session_date", "slot_min"], how="left")
win = win.merge(slot_percentile("prev30_vol"), on=["session_date", "slot_min"], how="left")

# daily-level stats: previous session's RTH range/high/low/close, today's RTH open (for gap)
rth_mask_full = (minute_of_day >= 9 * 60 + 30) & (minute_of_day < 16 * 60)
rth_df = pd.DataFrame({"session_date": session_date[rth_mask_full], "High": high_arr[rth_mask_full],
                        "Low": low_arr[rth_mask_full], "Close": close_arr[rth_mask_full],
                        "Open": open_arr[rth_mask_full], "minute": minute_of_day[rth_mask_full]})
daily = rth_df.groupby("session_date").agg(
    rth_high=("High", "max"), rth_low=("Low", "min"), rth_close=("Close", "last"))
daily = daily.sort_index()
daily["rth_open"] = rth_df.sort_values("minute").groupby("session_date")["Open"].first()
daily["prev_rth_high"] = daily["rth_high"].shift(1)
daily["prev_rth_low"] = daily["rth_low"].shift(1)
daily["prev_rth_close"] = daily["rth_close"].shift(1)
daily["prev_rth_range"] = daily["prev_rth_high"] - daily["prev_rth_low"]
daily["gap_pct"] = (daily["rth_open"] - daily["prev_rth_close"]) / daily["prev_rth_close"] * 100.0

prange_series = daily["prev_rth_range"]
prange_rank = pd.Series(np.full(len(prange_series), np.nan), index=prange_series.index)
vals = prange_series.to_numpy(dtype=float)
for i in range(len(vals)):
    window_vals = vals[max(0, i - NORMAL_LOOKBACK_DAYS):i]
    window_vals = window_vals[~np.isnan(window_vals)]
    if len(window_vals) >= NORMAL_MIN_PERIODS and not np.isnan(vals[i]):
        prange_rank.iloc[i] = 100.0 * (window_vals < vals[i]).sum() / len(window_vals)
daily["prev_rth_range_pct"] = prange_rank

win = win.merge(daily[["prev_rth_high", "prev_rth_low", "gap_pct", "prev_rth_range_pct"]],
                left_on="session_date", right_index=True, how="left")

win["win_open"] = win_open
win["near_yday_high"] = (win["prev_rth_high"].notna() &
                          (np.abs(win["win_open"] - win["prev_rth_high"]) / win["prev_rth_high"] <= 0.002))
win["near_yday_low"] = (win["prev_rth_low"].notna() &
                         (np.abs(win["win_open"] - win["prev_rth_low"]) / win["prev_rth_low"] <= 0.002))

win["cond_small_prev60_range"] = win["prev60_range_pct"] <= 20
win["cond_high_prev30_vol"] = win["prev30_vol_pct"] >= 80
win["cond_large_prev_day_range"] = win["prev_rth_range_pct"] >= 80
win["cond_near_yday_extreme"] = win["near_yday_high"] | win["near_yday_low"]
win["cond_large_gap"] = win["gap_pct"].abs() > 0.5
win["cond_earlier_big_today"] = False
win = win.sort_values("start_time").reset_index(drop=True)
seen_big_today = {}
earlier_flags = np.zeros(len(win), dtype=bool)
for i, row in win.iterrows():
    d = row["session_date"]
    earlier_flags[i] = seen_big_today.get(d, False)
    if row["big_flag"]:
        seen_big_today[d] = True
win["cond_earlier_big_today"] = earlier_flags

CONDITIONS = ["cond_small_prev60_range", "cond_high_prev30_vol", "cond_large_prev_day_range",
              "cond_near_yday_extreme", "cond_large_gap", "cond_earlier_big_today"]
COND_LABELS = {
    "cond_small_prev60_range": "Prior 60-min range small (bottom 20%)",
    "cond_high_prev30_vol": "Prior 30-min volume high (top 20%)",
    "cond_large_prev_day_range": "Previous day's RTH range large (top 20%)",
    "cond_near_yday_extreme": "Near yesterday's RTH high/low (0.2%)",
    "cond_large_gap": "Overnight gap at 09:30 > 0.5%",
    "cond_earlier_big_today": "Another big move earlier the same day",
}

hdr("PART 2 - FORWARD: condition prevalence before big moves vs all windows")
first_window_per_event = []
for ev in events:
    rows = pd.DataFrame(ev["rows"]).sort_values("start_time")
    first_window_per_event.append(rows.iloc[0]["pos"])
before_df = win[win["pos"].isin(first_window_per_event)]
valid_pop = win[win["normal_size"].notna()]

rows_out = []
for c in CONDITIONS:
    before_pct = 100 * before_df[c].mean()
    all_pct = 100 * valid_pop[c].mean()
    ratio = before_pct / all_pct if all_pct > 0 else float("nan")
    rows_out.append(dict(Condition=COND_LABELS[c], Before_Big_Move_Pct=before_pct,
                          All_Windows_Pct=all_pct, Ratio=ratio))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("PART 2 - REVERSE: given condition true, % of next 60-min windows that are big")
rows_out = []
for c in CONDITIONS:
    sub = valid_pop[valid_pop[c] == True]
    rate = 100 * sub["big_flag"].mean() if len(sub) else float("nan")
    rows_out.append(dict(Condition=COND_LABELS[c], N=len(sub), Big_Move_Rate_Pct=rate,
                          Baseline_Pct=100 * baseline_big_rate,
                          Ratio=rate / (100 * baseline_big_rate) if baseline_big_rate > 0 else float("nan")))
print(pd.DataFrame(rows_out).to_string(index=False))

# ============================================================== PART 3 - DOES DIRECTION CONTINUE
hdr("PART 3 - DOES THE DIRECTION CONTINUE")


def time_bucket(ts):
    m = ts.hour * 60 + ts.minute
    if 9 * 60 + 30 <= m < 10 * 60 + 30:
        return "09:30-10:30"
    if 10 * 60 + 30 <= m < 14 * 60:
        return "10:30-14:00"
    if 14 * 60 <= m < 16 * 60:
        return "14:00-16:00"
    return "overnight"


win["time_bucket"] = win["start_time"].apply(time_bucket)
win["period"] = win["start_time"].apply(assign_period)

for N in (10, 15):
    first_close = close_arr[start_positions + N - 1]
    first_move_pct = (first_close - win_open) / win_open * 100.0
    rest_move = close_arr[end_positions] - first_close
    win[f"first{N}_move_pct"] = first_move_pct
    win[f"rest{N}_move_pts"] = rest_move
    sign0 = np.sign(first_move_pct)
    win[f"continuation{N}_pts"] = rest_move * sign0
    win[f"continuation{N}_pct"] = (rest_move * sign0) / win_open * 100.0
    win[f"continues{N}"] = (rest_move * sign0) > 0
    win[f"trigger{N}"] = win["ok"] & win["normal_size"].notna() & \
        (np.abs(first_move_pct) >= 1.0 * win["normal_size"])

for N in (10, 15):
    hdr(f"PART 3 - first {N} minutes already >= 1x normal size - does the rest continue?")
    trig_col, cont_col, pts_col, pct_col = f"trigger{N}", f"continues{N}", f"continuation{N}_pts", f"continuation{N}_pct"
    valid_rows = win[win["normal_size"].notna()]

    def summarize(sub, label):
        n = len(sub)
        if n == 0:
            return dict(Group=label, N=0, Continuation_Rate_Pct=float("nan"),
                        Avg_Continuation_Pts=float("nan"), Avg_Continuation_Pct=float("nan"))
        return dict(Group=label, N=n, Continuation_Rate_Pct=100 * sub[cont_col].mean(),
                    Avg_Continuation_Pts=sub[pts_col].mean(), Avg_Continuation_Pct=sub[pct_col].mean())

    trig_sub = valid_rows[valid_rows[trig_col]]
    rows_out = [summarize(trig_sub, "TRIGGERED (first-N move >= 1x normal)"),
                summarize(valid_rows, "BASELINE (all windows, unconditional)")]
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"PART 3 - N={N} - split by time-of-day bucket")
    rows_out = []
    for b in ["overnight", "09:30-10:30", "10:30-14:00", "14:00-16:00"]:
        bsub = valid_rows[valid_rows["time_bucket"] == b]
        btrig = bsub[bsub[trig_col]]
        r1 = summarize(btrig, f"{b} - triggered")
        r2 = summarize(bsub, f"{b} - baseline")
        rows_out.extend([r1, r2])
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"PART 3 - N={N} - split by period (2019-2022 vs 2023-2026)")
    rows_out = []
    for p in ["2019-2022", "2023-2026"]:
        psub = valid_rows[valid_rows["period"] == p]
        ptrig = psub[psub[trig_col]]
        r1 = summarize(ptrig, f"{p} - triggered")
        r2 = summarize(psub, f"{p} - baseline")
        rows_out.extend([r1, r2])
    print(pd.DataFrame(rows_out).to_string(index=False))

print(f"\nAll {len(events_df):,} big-move events saved to research/big_moves_study_events.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
