"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Three studies on how the overnight (Asia/London) sessions hand off to the NY session.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet (reused as-is,
never re-copied from the live cache). MNQ 1-minute, ET. No trade simulation, no commission/
slippage anywhere in this script - purely statistical (counts, rates, averages).

VAULT RULE: only 2019-01-01 through 2023-12-31 is used. The raw snapshot is truncated to
  index < 2024-01-01 immediately after loading, BEFORE any reshaping - so no 2024+ bar ever
  enters any computation. The last session(s) near the boundary will simply fail the
  missing-bar validity check below (not enough trailing data) and get dropped automatically;
  no separate date filter is needed on top of the truncation. 2024-2026 stays completely
  untouched, reserved for a later out-of-sample test.

SESSION / DAY STRUCTURE: one row per session, labeled by the calendar date of its own 18:00 ET
  start (session_date(ts) = (ts-18h).normalize(), same convention as research/big_moves_study.py
  and research/session_open_momentum.py). The full snapshot is reindexed onto a complete
  1-minute grid, trimmed to start exactly on an 18:00 boundary with a length that is an exact
  multiple of 1440 minutes, then reshaped into one row per session (1440 columns, position 0 =
  that session's 18:00 bar).

  A "day" (for all 3 studies) uses positions 0-1379 of a session row (18:00 -> 17:00 the next
  calendar day):
    ASIA   = positions 0-539    (18:00 -> 03:00)
    LONDON = positions 540-929  (03:00 -> 09:30)
    NY     = positions 930-1379 (09:30 -> 17:00); NY RTH close = position 1319 (16:00)
  "18:00 open" = Open[0]. "03:00 open" = Open[540]. "09:30 open" = Open[930]. "10:30 open" =
  Open[990]. "16:00 close" = Close[1319]. "17:00 close" = Close[1379].

VALIDITY (one single definition, reused by all 3 studies so "all days" means the same universe
  everywhere): a day counts only if Open/High/Low/Close are all non-NaN across positions
  0-1319 inclusive (18:00 through the 16:00 RTH close - this is where every study does
  bar-by-bar work: touch-order scans, session H/L, anchor opens), AND Close[1379] (the 17:00
  close used by Study 3's up/down-day label) is non-NaN, AND neither the session's own
  18:00-start date nor the next calendar date is a roll date. The 1320-1379 tail (16:00-17:00)
  is NOT required to be fully gap-free: direct inspection of the data shows a consistent,
  structural gap starting at exactly 16:15 ET on ~530 of ~1,160 otherwise-complete RTH days
  (first missing offset = 15 in 531 of 532 cases) - a real, expected post-close settlement
  halt for CME equity-index futures, the same kind of genuine daily closure already confirmed
  for 17:00-18:00 in the ICT sweep research. Requiring full continuity there would have thrown
  away roughly half of all otherwise-valid days for no reason; day_high/day_low (which span
  0-1379) use nan-aware max/min so any scattered NaN bars in that tail are correctly treated as
  "no new high/low," never as a false breach.

PERIODS (per this task's explicit split, NOT the family's usual 2019-2022/2023-2026):
  2019-2021 = 2019-01-01..2021-12-31.  2022-2023 = 2022-01-01..2023-12-31.
  Every table shows ALL / 2019-2021 / 2022-2023, each alongside a BASELINE (all days,
  unconditional) row for comparison.

STUDY 1 - LONDON -> NY: CONTINUE OR REVERSE?
  london_move_pct = (Open[930]-Open[540])/Open[540]*100.  ny_day_move_pct =
  (Close[1319]-Open[930])/Open[930]*100.  ny_fh_move_pct = (Open[990]-Open[930])/Open[930]*100.
  "Opposite" = sign(ny_x) != sign(london_move_pct) (zero London move excluded from that stat,
  same tie-handling convention as research/first_hour_test.py). 5 quintiles cut once over the
  full 2019-2023 validated universe (Q1 = most-negative London move .. Q5 = most-positive),
  plus two fixed threshold groups (London > +0.5%, London < -0.5%).

STUDY 2 - WHERE NY OPENS VS THE NIGHT:
  london_range = High/Low over positions 540-929.  overnight_range = High/Low over positions
  0-929.  NY open = Open[930], classified against each range's [low, mid, high] into 4 buckets:
  above high, upper half, lower half, below low. For each bucket: count, %NY-day-up (Close[1319]
  > Open[930]), avg ny_day_move_pct, %days range-high-touched-before-range-low after 09:30 (and
  vice versa, scanned through position 1319), %first-hour-up (Open[990] > Open[930]). Done once
  per range definition (London range, overnight range).

STUDY 3 - WHICH SESSION SETS THE DAY'S HIGH AND LOW:
  day_high/day_low = max(High)/min(Low) over positions 0-1379; the session owning
  argmax/argmin is ASIA (<540) / LONDON (540-929) / NY (>=930). up_day = Close[1379] >
  Open[0], down_day = Close[1379] < Open[0] (ties excluded from the up/down split only).
  CONDITIONAL: among days where the running low over 0-929 (the pre-NY low) was set in the
  LONDON window (not Asia) AND Open[930] is above the London range midpoint, % of days the
  day_low still occurred before position 930 (i.e. NY never broke it) by the time of the
  17:00 close. Mirrored for highs (running high over 0-929 set in London, Open[930] below the
  London midpoint, % where day_high still occurred before 930).

OUTPUT: printed tables per study, plus CSVs - one master per-day table
  (research/session_handoff_daily.csv) and one summary CSV per study.
"""
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"

VAULT_END = pd.Timestamp("2024-01-01")  # exclusive - nothing from here on is ever loaded
P1_START, P1_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
P2_START, P2_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")

ASIA_START, LONDON_START, NY_START, DAY_END = 0, 540, 930, 1380
NY_RTH_CLOSE = 1319  # position of the 16:00 close (the 15:59 bar)
FH_END_1030 = 990    # position of the 10:30 open


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def assign_period(d):
    d = pd.Timestamp(d)
    if P1_START <= d <= P1_END:
        return "2019-2021"
    if P2_START <= d <= P2_END:
        return "2022-2023"
    return None


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT (VAULT RULE: truncated to < 2024-01-01 before any computation)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df = pd.read_parquet(SNAPSHOT)
print(f"Using frozen snapshot: {SNAPSHOT}")
print(f"Snapshot bars (raw): {len(df):,}  range: {df.index.min()} -> {df.index.max()}")
df = df[df.index < VAULT_END]
print(f"Snapshot bars (after vault truncation): {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

# ============================================================ BUILD ONE ROW PER SESSION (18:00)
hdr("BUILDING ONE ROW PER SESSION (18:00 ET anchor, reshaped from a complete 1-minute grid)")
full_idx = pd.date_range(df.index.min().floor("min"), df.index.max(), freq="1min")
g = df.reindex(full_idx)
n = len(full_idx)

first_session_start = full_idx[0].normalize() + pd.Timedelta(hours=18)
if first_session_start < full_idx[0]:
    first_session_start += pd.Timedelta(days=1)
start_pos = int((first_session_start - full_idx[0]).total_seconds() // 60)
n_sessions = (n - start_pos) // 1440
end_pos = start_pos + n_sessions * 1440
print(f"full grid: {n:,} minutes. Trimmed to {n_sessions:,} complete 1440-min sessions "
      f"starting {first_session_start}.")


def reshape2d(col):
    return g[col].to_numpy(dtype=float)[start_pos:end_pos].reshape(n_sessions, 1440)


o2d, h2d, l2d, c2d = (reshape2d(c) for c in ("Open", "High", "Low", "Close"))
session_dates = pd.date_range(first_session_start.normalize(), periods=n_sessions, freq="D")

# VALIDITY: 18:00->16:00 (0-1319) fully gap-free (where all bar-by-bar work happens), the
# 17:00 close (position 1379) present, and neither spanned calendar date a roll date. The
# 16:00-17:00 tail (1320-1379) is allowed to have gaps - see module docstring: a consistent,
# structural post-close settlement halt at 16:15 ET, not a data-quality issue.
day_ok = (~np.isnan(o2d[:, 0:NY_RTH_CLOSE + 1]).any(axis=1) &
          ~np.isnan(h2d[:, 0:NY_RTH_CLOSE + 1]).any(axis=1) &
          ~np.isnan(l2d[:, 0:NY_RTH_CLOSE + 1]).any(axis=1) &
          ~np.isnan(c2d[:, 0:NY_RTH_CLOSE + 1]).any(axis=1) &
          ~np.isnan(c2d[:, DAY_END - 1]))
next_dates = session_dates + pd.Timedelta(days=1)
roll_today = np.array([d.date() in roll_dates for d in session_dates])
roll_next = np.array([d.date() in roll_dates for d in next_dates])
valid = day_ok & ~roll_today & ~roll_next
print(f"Valid days (18:00->16:00 gap-free + 17:00 close present, not a roll date): {valid.sum():,} of {n_sessions:,}")

idx = np.where(valid)[0]
day_date = next_dates[idx]  # the day's own trading date (the NY calendar date)
o, hi, lo, c = o2d[idx], h2d[idx], l2d[idx], c2d[idx]

# ================================================================= PER-DAY MASTER COMPUTATIONS
hdr("COMPUTING PER-DAY FIELDS (Studies 1-3)")

open_1800 = o[:, 0]
open_0300 = o[:, LONDON_START]
open_0930 = o[:, NY_START]
open_1030 = o[:, FH_END_1030]
close_1600 = c[:, NY_RTH_CLOSE]
close_1700 = c[:, DAY_END - 1]

london_high = hi[:, LONDON_START:NY_START].max(axis=1)
london_low = lo[:, LONDON_START:NY_START].min(axis=1)
overnight_high = hi[:, ASIA_START:NY_START].max(axis=1)
overnight_low = lo[:, ASIA_START:NY_START].min(axis=1)

london_move_pct = (open_0930 - open_0300) / open_0300 * 100.0
ny_day_move_pct = (close_1600 - open_0930) / open_0930 * 100.0
ny_fh_move_pct = (open_1030 - open_0930) / open_0930 * 100.0

day_high = np.nanmax(hi[:, 0:DAY_END], axis=1)
day_low = np.nanmin(lo[:, 0:DAY_END], axis=1)
day_high_pos = np.nanargmax(hi[:, 0:DAY_END], axis=1)
day_low_pos = np.nanargmin(lo[:, 0:DAY_END], axis=1)

overnight_low_pos = lo[:, ASIA_START:NY_START].argmin(axis=1)  # position within the 0:930 slice
overnight_high_pos = hi[:, ASIA_START:NY_START].argmax(axis=1)

daily = pd.DataFrame({
    "date": day_date,
    "period": [assign_period(d) for d in day_date],
    "open_1800": open_1800, "open_0300": open_0300, "open_0930": open_0930,
    "open_1030": open_1030, "close_1600": close_1600, "close_1700": close_1700,
    "london_high": london_high, "london_low": london_low,
    "overnight_high": overnight_high, "overnight_low": overnight_low,
    "london_move_pct": london_move_pct, "ny_day_move_pct": ny_day_move_pct,
    "ny_fh_move_pct": ny_fh_move_pct,
    "day_high": day_high, "day_low": day_low,
    "day_high_pos": day_high_pos, "day_low_pos": day_low_pos,
    "overnight_low_pos": overnight_low_pos, "overnight_high_pos": overnight_high_pos,
})
print(f"Daily rows (validated universe, 2019-2023 only): {len(daily):,}")
print(daily["period"].value_counts(dropna=False))


def sess_of(pos):
    """pos is a position within the FULL day (0-1379)."""
    return np.where(pos < LONDON_START, "ASIA", np.where(pos < NY_START, "LONDON", "NY"))


daily["day_high_session"] = sess_of(daily["day_high_pos"].to_numpy())
daily["day_low_session"] = sess_of(daily["day_low_pos"].to_numpy())
# overnight_*_pos is relative to the 0:930 slice already (ASIA_START offset 0), so same cutoffs apply
daily["overnight_low_session"] = np.where(daily["overnight_low_pos"] < LONDON_START, "ASIA", "LONDON")
daily["overnight_high_session"] = np.where(daily["overnight_high_pos"] < LONDON_START, "ASIA", "LONDON")

daily.to_csv(ROOT / "research" / "session_handoff_daily.csv", index=False)
print("Saved research/session_handoff_daily.csv")

PERIODS = ["ALL", "2019-2021", "2022-2023"]


def period_slice(df_, p):
    if p == "ALL":
        return df_
    return df_[df_["period"] == p]


# ================================================================================== STUDY 1
hdr("STUDY 1 - LONDON -> NY: CONTINUE OR REVERSE?")


def study1_stats(sub):
    n_ = len(sub)
    if n_ == 0:
        return dict(n=0, pct_opposite_day=np.nan, avg_ny_day_move=np.nan, pct_opposite_fh=np.nan)
    nz = sub[sub["london_move_pct"] != 0]
    opp_day = (np.sign(nz["ny_day_move_pct"]) != np.sign(nz["london_move_pct"])).mean() * 100 if len(nz) else np.nan
    opp_fh = (np.sign(nz["ny_fh_move_pct"]) != np.sign(nz["london_move_pct"])).mean() * 100 if len(nz) else np.nan
    return dict(n=n_, pct_opposite_day=opp_day, avg_ny_day_move=sub["ny_day_move_pct"].mean(),
                pct_opposite_fh=opp_fh)


# quintile cutpoints computed ONCE over the full validated universe
daily["london_q"] = pd.qcut(daily["london_move_pct"], 5,
                             labels=["Q1 (most down)", "Q2", "Q3 (mid)", "Q4", "Q5 (most up)"])
qbounds = daily.groupby("london_q")["london_move_pct"].agg(["min", "max"])
print("\nQuintile cutpoints (London move %, computed over full 2019-2023 universe):")
print(qbounds)

rows = []
for p in PERIODS:
    sub_p = period_slice(daily, p)
    rows.append(dict(group="BASELINE (all days)", period=p, **study1_stats(sub_p)))
    for q in ["Q1 (most down)", "Q2", "Q3 (mid)", "Q4", "Q5 (most up)"]:
        rows.append(dict(group=q, period=p, **study1_stats(sub_p[sub_p["london_q"] == q])))
    rows.append(dict(group="London > +0.5%", period=p, **study1_stats(sub_p[sub_p["london_move_pct"] > 0.5])))
    rows.append(dict(group="London < -0.5%", period=p, **study1_stats(sub_p[sub_p["london_move_pct"] < -0.5])))

study1_t = pd.DataFrame(rows)
hdr("STUDY 1 RESULTS - quintiles and threshold groups vs BASELINE, by period")
print(study1_t.to_string(index=False))
study1_t.to_csv(ROOT / "research" / "session_handoff_study1_summary.csv", index=False)

# ================================================================================== STUDY 2
hdr("STUDY 2 - WHERE NY OPENS VS THE NIGHT")


def classify_open(open_val, lo_, hi_):
    mid = (lo_ + hi_) / 2.0
    return np.where(open_val > hi_, "above high",
           np.where(open_val > mid, "upper half",
           np.where(open_val >= lo_, "lower half", "below low")))


daily["ny_open_vs_london"] = classify_open(daily["open_0930"].to_numpy(),
                                            daily["london_low"].to_numpy(), daily["london_high"].to_numpy())
daily["ny_open_vs_overnight"] = classify_open(daily["open_0930"].to_numpy(),
                                               daily["overnight_low"].to_numpy(), daily["overnight_high"].to_numpy())


def first_touch_order(hi_arr, lo_arr, range_hi, range_lo, start_pos, end_pos_incl):
    """Returns 'high_first' / 'low_first' / 'neither' per row, scanning start_pos..end_pos_incl."""
    out = []
    for r in range(hi_arr.shape[0]):
        hi_touch = lo_touch = None
        for p in range(start_pos, end_pos_incl + 1):
            if hi_touch is None and hi_arr[r, p] >= range_hi[r]:
                hi_touch = p
            if lo_touch is None and lo_arr[r, p] <= range_lo[r]:
                lo_touch = p
            if hi_touch is not None and lo_touch is not None:
                break
        if hi_touch is None and lo_touch is None:
            out.append("neither")
        elif lo_touch is None or (hi_touch is not None and hi_touch < lo_touch):
            out.append("high_first")
        else:
            out.append("low_first")
    return np.array(out)


touch_vs_london = first_touch_order(hi, lo, daily["london_high"].to_numpy(), daily["london_low"].to_numpy(),
                                     NY_START, NY_RTH_CLOSE)
touch_vs_overnight = first_touch_order(hi, lo, daily["overnight_high"].to_numpy(), daily["overnight_low"].to_numpy(),
                                        NY_START, NY_RTH_CLOSE)
daily["touch_order_vs_london"] = touch_vs_london
daily["touch_order_vs_overnight"] = touch_vs_overnight


def study2_stats(sub, touch_col):
    n_ = len(sub)
    if n_ == 0:
        return dict(n=0, pct_ny_up=np.nan, avg_ny_day_move=np.nan,
                    pct_high_first=np.nan, pct_low_first=np.nan, pct_fh_up=np.nan)
    touched = sub[sub[touch_col] != "neither"]
    pct_high_first = (touched[touch_col] == "high_first").mean() * 100 if len(touched) else np.nan
    pct_low_first = (touched[touch_col] == "low_first").mean() * 100 if len(touched) else np.nan
    return dict(n=n_, pct_ny_up=(sub["close_1600"] > sub["open_0930"]).mean() * 100,
                avg_ny_day_move=sub["ny_day_move_pct"].mean(),
                pct_high_first=pct_high_first, pct_low_first=pct_low_first,
                pct_fh_up=(sub["open_1030"] > sub["open_0930"]).mean() * 100)


for range_name, open_col, touch_col in [("LONDON RANGE", "ny_open_vs_london", "touch_order_vs_london"),
                                         ("OVERNIGHT RANGE", "ny_open_vs_overnight", "touch_order_vs_overnight")]:
    hdr(f"STUDY 2 RESULTS - NY open classified vs {range_name}, by period")
    rows = []
    for p in PERIODS:
        sub_p = period_slice(daily, p)
        rows.append(dict(bucket="BASELINE (all days)", period=p, **study2_stats(sub_p, touch_col)))
        for bucket in ["above high", "upper half", "lower half", "below low"]:
            rows.append(dict(bucket=bucket, period=p, **study2_stats(sub_p[sub_p[open_col] == bucket], touch_col)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "research" / f"session_handoff_study2_{range_name.split()[0].lower()}_summary.csv", index=False)

# ================================================================================== STUDY 3
hdr("STUDY 3 - WHICH SESSION SETS THE DAY'S HIGH AND LOW")

daily["day_dir"] = np.where(daily["close_1700"] > daily["open_1800"], "UP",
                    np.where(daily["close_1700"] < daily["open_1800"], "DOWN", "FLAT"))


def session_dist(sub, col):
    n_ = len(sub)
    if n_ == 0:
        return dict(n=0, pct_ASIA=np.nan, pct_LONDON=np.nan, pct_NY=np.nan)
    vc = sub[col].value_counts(normalize=True) * 100
    return dict(n=n_, pct_ASIA=vc.get("ASIA", 0.0), pct_LONDON=vc.get("LONDON", 0.0), pct_NY=vc.get("NY", 0.0))


for label, col in [("DAY HIGH", "day_high_session"), ("DAY LOW", "day_low_session")]:
    hdr(f"STUDY 3a - which session sets the {label} (overall, by period, by baseline)")
    rows = []
    for p in PERIODS:
        sub_p = period_slice(daily, p)
        rows.append(dict(split="ALL DAYS (baseline)", period=p, **session_dist(sub_p, col)))
        for d in ["UP", "DOWN"]:
            rows.append(dict(split=f"{d} days", period=p, **session_dist(sub_p[sub_p["day_dir"] == d], col)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "research" / f"session_handoff_study3_{label.replace(' ', '_').lower()}_summary.csv", index=False)

hdr("STUDY 3b - CONDITIONAL: does the overnight low/high hold through 17:00?")

# LOW side: overnight (0:930) low set in LONDON (not Asia), and NY opens above the London midpoint
london_mid = (daily["london_low"] + daily["london_high"]) / 2.0
cond_low = (daily["overnight_low_session"] == "LONDON") & (daily["open_0930"] > london_mid)
low_holds = daily["day_low_pos"] < NY_START  # day's low occurred before NY started, i.e. never broken by NY

# HIGH side: overnight (0:930) high set in LONDON, and NY opens below the London midpoint
cond_high = (daily["overnight_high_session"] == "LONDON") & (daily["open_0930"] < london_mid)
high_holds = daily["day_high_pos"] < NY_START

rows = []
for p in PERIODS:
    sub_p = period_slice(daily, p)
    cl_p, lh_p = cond_low[sub_p.index], low_holds[sub_p.index]
    ch_p, hh_p = cond_high[sub_p.index], high_holds[sub_p.index]
    rows.append(dict(side="LOW", condition="London set it + NY opens above midpoint", period=p,
                      n=int(cl_p.sum()), pct_holds=lh_p[cl_p].mean() * 100 if cl_p.sum() else np.nan))
    rows.append(dict(side="LOW", condition="BASELINE (all days, low ever holds through 17:00)", period=p,
                      n=len(sub_p), pct_holds=lh_p.mean() * 100 if len(sub_p) else np.nan))
    rows.append(dict(side="HIGH", condition="London set it + NY opens below midpoint", period=p,
                      n=int(ch_p.sum()), pct_holds=hh_p[ch_p].mean() * 100 if ch_p.sum() else np.nan))
    rows.append(dict(side="HIGH", condition="BASELINE (all days, high ever holds through 17:00)", period=p,
                      n=len(sub_p), pct_holds=hh_p.mean() * 100 if len(sub_p) else np.nan))

study3b_t = pd.DataFrame(rows)
print(study3b_t.to_string(index=False))
study3b_t.to_csv(ROOT / "research" / "session_handoff_study3_conditional_summary.csv", index=False)

print("\nDone. Frozen snapshot used:", SNAPSHOT, "(vault-truncated to < 2024-01-01)")
