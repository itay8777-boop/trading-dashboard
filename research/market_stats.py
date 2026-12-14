"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Four market-structure studies on MNQ 1-minute RTH data (overnight vs. day, turn-of-month,
first-hour follow-through, and breaking yesterday's high/low).

DATA: MNQ 1-minute, 2019-2026, via dashboard.data.load_full_history (cache actually starts
2019-05-05, not Jan 2019, and keeps growing with the live feed - re-running this script later
will pick up more/different days; that is data drift, not a logic difference). All times ET
(the cache's own timestamps are already ET, same as every other script/engine in this project).

RTH = 09:30 <= time < 16:00 ET.

"FULL TRADING DAY" HEURISTIC (stated explicitly - no explicit holiday/half-day calendar exists
anywhere in this project): a day qualifies only if it has EXACTLY 390 consecutive 1-minute RTH
bars (09:30 through 15:59, no gaps) AND is not a contract-roll date (data_cache/MNQ_rolls.json).
This conservatively excludes holidays, half days (an early close leaves the back half of bars
missing) and any raw data gaps on an otherwise-ordinary day - the same conservative standard
applied uniformly, not a special-cased holiday list.

BAR-TIMESTAMP CONVENTION (bars are labeled by their START time, same as every engine in this
project - e.g. the "16:59" bar used elsewhere for session-close is the bar covering 16:59-17:00,
whose close is the 17:00 price): "9:30 open" = Open of the bar timestamped 09:30:00 (local
position 0 of the day's 390-bar RTH slice). "16:00 close" = Close of the bar timestamped
15:59:00 (local position 389). "10:30 price" = Open of the bar timestamped 10:30:00 (local
position 60).

Points are measured directly (the cache is back-adjusted). Percentages divide by the price at
the START of that specific move (stated explicitly per-study below).

"Previous day" = the previous row in the FILTERED (full-days-only) daily frame, so weekends and
excluded days are skipped automatically - but studies needing yesterday's close/high/low also
require that previous day to itself have passed the full-day filter.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dashboard.data import load_full_history

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


# ============================================================================= BUILD DAILY FRAME
hdr("LOAD DATA + BUILD DAILY RTH FRAME")
df = load_full_history("MNQ", "1m", extended_hours=True)
idx = df.index
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
rth_mask = (minute_of_day >= 9 * 60 + 30) & (minute_of_day < 16 * 60)

rth = df.loc[rth_mask, ["Open", "High", "Low", "Close"]].copy()
rth["date"] = rth.index.date
print(f"RTH bars: {len(rth):,}   calendar days with any RTH bar: {rth['date'].nunique():,}")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

grp = rth.groupby("date")
n_bars = grp.size()
full_day_dates = n_bars[n_bars == 390].index
full_day_dates = [d for d in full_day_dates if d not in roll_dates]
print(f"full trading days (390 RTH bars, not a roll date): {len(full_day_dates):,} "
      f"of {n_bars.index.size:,} calendar days with any RTH bar")

rows = []
for d in sorted(full_day_dates):
    day_df = rth[rth["date"] == d]
    o = day_df["Open"].to_numpy()
    h = day_df["High"].to_numpy()
    lo = day_df["Low"].to_numpy()
    c = day_df["Close"].to_numpy()
    rows.append(dict(
        date=d, rth_open=float(o[0]), rth_close=float(c[-1]),
        price_1030=float(o[60]), rth_high=float(h.max()), rth_low=float(lo.min()),
    ))
daily = pd.DataFrame(rows).set_index("date").sort_index()
daily.index = pd.to_datetime(daily.index)
daily["period"] = daily.index.map(assign_period)
daily["year"] = daily.index.year

# "previous day" - previous ROW in this filtered frame (skips weekends/excluded days
# automatically) - but also require that previous day to itself be a full day, which it always
# is here since every row in `daily` already passed the filter; the only thing to guard against
# is a previous row that is NOT actually the immediately-preceding calendar trading day for some
# unrelated reason - not a concern here since `daily` already only contains valid full days in
# chronological order, so .shift(1) is exactly "the last valid full day before this one".
daily["prev_rth_close"] = daily["rth_close"].shift(1)
daily["prev_rth_high"] = daily["rth_high"].shift(1)
daily["prev_rth_low"] = daily["rth_low"].shift(1)
daily["has_prev"] = daily["prev_rth_close"].notna()

print(f"daily frame: {len(daily):,} full trading days, {daily['has_prev'].sum():,} with a valid previous day")
daily.to_csv(ROOT / "research" / "market_stats_daily.csv")


def period_rows(df_in, label_col=None):
    """Yields (label, subset) for 2019-2022, 2023-2026, and ALL (baseline)."""
    for p in ["2019-2022", "2023-2026"]:
        yield p, df_in[df_in["period"] == p]
    yield "ALL (baseline)", df_in


# =================================================================================== STUDY 1
hdr("STUDY 1 - OVERNIGHT VS DAY")
s1 = daily[daily["has_prev"]].copy()
s1["overnight_pts"] = s1["rth_open"] - s1["prev_rth_close"]
s1["overnight_pct"] = s1["overnight_pts"] / s1["prev_rth_close"] * 100
s1["day_pts"] = s1["rth_close"] - s1["rth_open"]
s1["day_pct"] = s1["day_pts"] / s1["rth_open"] * 100
s1.to_csv(ROOT / "research" / "market_stats_study1_overnight_vs_day.csv")


def s1_metrics(sub, pts_col, pct_col):
    if len(sub) == 0:
        return dict(n=0, total_pts=0.0, avg_pts=float("nan"), avg_pct=float("nan"), pct_pos=float("nan"))
    return dict(n=len(sub), total_pts=sub[pts_col].sum(), avg_pts=sub[pts_col].mean(),
                avg_pct=sub[pct_col].mean(), pct_pos=100 * (sub[pts_col] > 0).mean())


print("\n-- Overnight (prev 16:00 close -> today 9:30 open) vs Day (9:30 open -> 16:00 close) --")
for label, sub in period_rows(s1):
    mo = s1_metrics(sub, "overnight_pts", "overnight_pct")
    md = s1_metrics(sub, "day_pts", "day_pct")
    total = mo["total_pts"] + md["total_pts"]
    share_on = 100 * mo["total_pts"] / total if total else float("nan")
    share_day = 100 * md["total_pts"] / total if total else float("nan")
    print(f"[{label}] n={mo['n']:,}")
    print(f"  Overnight: total_pts={mo['total_pts']:,.2f}  avg_pts/day={mo['avg_pts']:.4f}  "
          f"avg_%={mo['avg_pct']:.5f}%  %positive_days={mo['pct_pos']:.2f}%")
    print(f"  Day:       total_pts={md['total_pts']:,.2f}  avg_pts/day={md['avg_pts']:.4f}  "
          f"avg_%={md['avg_pct']:.5f}%  %positive_days={md['pct_pos']:.2f}%")
    print(f"  Share of NET total move: overnight={share_on:.1f}%  day={share_day:.1f}% "
          f"(signed net-points share, not absolute-magnitude)")

print("\n-- Total points by year --")
by_year = s1.groupby("year")[["overnight_pts", "day_pts"]].sum()
by_year.columns = ["Overnight_total_pts", "Day_total_pts"]
print(by_year.to_string())

# =================================================================================== STUDY 2
hdr("STUDY 2 - TURN OF MONTH")
s2 = daily[daily["has_prev"]].copy()
s2["move_pts"] = s2["rth_close"] - s2["prev_rth_close"]
s2["move_pct"] = s2["move_pts"] / s2["prev_rth_close"] * 100
s2["ym"] = s2.index.to_period("M")
s2["pos_from_start"] = s2.groupby("ym").cumcount() + 1
s2["n_in_month"] = s2.groupby("ym")["ym"].transform("size")
s2["pos_from_end"] = s2["pos_from_start"] - s2["n_in_month"] - 1  # last day -> -1, etc.


def label_position(row):
    if row["pos_from_end"] >= -5:
        return int(row["pos_from_end"])
    if row["pos_from_start"] <= 5:
        return int(row["pos_from_start"])
    return None


s2["position"] = s2.apply(label_position, axis=1)
s2.to_csv(ROOT / "research" / "market_stats_study2_turn_of_month.csv")

positions = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
for label, sub in period_rows(s2):
    hdr(f"Turn of month - {label}")
    rows_out = []
    for pos in positions:
        g = sub[sub["position"] == pos]
        rows_out.append(dict(Position=pos, n=len(g),
                              avg_pct=g["move_pct"].mean() if len(g) else float("nan"),
                              pct_positive=100 * (g["move_pct"] > 0).mean() if len(g) else float("nan")))
    g_all = sub
    rows_out.append(dict(Position="ALL (baseline)", n=len(g_all),
                          avg_pct=g_all["move_pct"].mean() if len(g_all) else float("nan"),
                          pct_positive=100 * (g_all["move_pct"] > 0).mean() if len(g_all) else float("nan")))
    print(pd.DataFrame(rows_out).to_string(index=False))

hdr("Turn-of-month window: days {-1,+1,+2,+3} vs all other days")
for label, sub in period_rows(s2):
    in_window = sub["position"].isin([-1, 1, 2, 3])
    g_win = sub[in_window]
    g_other = sub[~in_window]
    print(f"[{label}] window(-1,+1,+2,+3): n={len(g_win):,}  avg_%={g_win['move_pct'].mean():.5f}%   "
          f"| other days: n={len(g_other):,}  avg_%={g_other['move_pct'].mean():.5f}%")

# =================================================================================== STUDY 3
hdr("STUDY 3 - FIRST HOUR")
s3 = daily.copy()
s3["first_hour_pts"] = s3["price_1030"] - s3["rth_open"]
s3["rest_of_day_pts"] = s3["rth_close"] - s3["price_1030"]
s3["closed_above_open"] = s3["rth_close"] > s3["rth_open"]
s3["rest_up"] = s3["rest_of_day_pts"] > 0
s3.to_csv(ROOT / "research" / "market_stats_study3_first_hour.csv")

for label, sub in period_rows(s3):
    hdr(f"First hour - {label}")
    baseline_rest_up = 100 * sub["rest_up"].mean()
    print(f"BASELINE: %all days with rest-of-day UP = {baseline_rest_up:.2f}%  (n={len(sub):,})")
    for fh_label, fh_mask in [("First hour UP", sub["first_hour_pts"] > 0),
                               ("First hour DOWN", sub["first_hour_pts"] < 0)]:
        g = sub[fh_mask]
        pct_closed_above = 100 * g["closed_above_open"].mean() if len(g) else float("nan")
        pct_rest_up = 100 * g["rest_up"].mean() if len(g) else float("nan")
        print(f"  {fh_label}: n={len(g):,}  %closed_above_open={pct_closed_above:.2f}%  "
              f"%rest_of_day_up={pct_rest_up:.2f}%")

    hdr(f"First hour - quintiles by size - {label}")
    sub_q = sub.dropna(subset=["first_hour_pts"]).copy()
    if len(sub_q) >= 5:
        sub_q["Q"] = pd.qcut(sub_q["first_hour_pts"], 5,
                              labels=["Q1 (biggest down)", "Q2", "Q3", "Q4", "Q5 (biggest up)"])
        rows_out = []
        for q, g in sub_q.groupby("Q", observed=True):
            rows_out.append(dict(Group=q, n=len(g), pct_rest_up=100 * g["rest_up"].mean(),
                                  avg_rest_of_day_pts=g["rest_of_day_pts"].mean()))
        print(pd.DataFrame(rows_out).to_string(index=False))

# =================================================================================== STUDY 4
hdr("STUDY 4 - BREAKING YESTERDAY'S HIGH / LOW")


def break_time_bucket(local_pos):
    if local_pos < 60:
        return "09:30-10:30 ET"
    if local_pos < 210:
        return "10:30-13:00 ET"
    return "13:00-16:00 ET"


def study4(direction):
    """direction: 'high' (breaking above yesterday's high) or 'low' (breaking below yesterday's low)."""
    events = []
    dates = sorted(full_day_dates)
    for i, d in enumerate(dates):
        if i == 0:
            continue
        prev_d = dates[i - 1]
        day_df = rth[rth["date"] == d]
        prev_df = rth[rth["date"] == prev_d]
        if len(day_df) != 390 or len(prev_df) != 390:
            continue
        o = day_df["Open"].to_numpy()
        h = day_df["High"].to_numpy()
        lo = day_df["Low"].to_numpy()
        c = day_df["Close"].to_numpy()
        level = float(prev_df["High"].max()) if direction == "high" else float(prev_df["Low"].min())
        rth_close_today = float(c[-1])

        if direction == "high":
            is_gap = o[0] > level
            cross = h > level
        else:
            is_gap = o[0] < level
            cross = lo < level

        if is_gap:
            break_pos = 0
            kind = "GAP"
        else:
            hits = np.where(cross)[0]
            if len(hits) == 0:
                continue  # no break at all today
            break_pos = int(hits[0])
            kind = "LATER"

        def window_stats(w):
            end = min(390, break_pos + 1 + w)
            if end <= break_pos + 1:
                return dict(max_rise=np.nan, max_drop=np.nan, fell_back=np.nan)
            seg_h = h[break_pos + 1:end]
            seg_l = lo[break_pos + 1:end]
            if direction == "high":
                max_rise = float(seg_h.max() - level)
                max_drop = float(level - seg_l.min())
                fell_back = bool(seg_l.min() < level)
            else:
                max_rise = float(level - seg_l.min())  # "rise" = further fall below the broken low
                max_drop = float(seg_h.max() - level)  # "drop" here = bounce back above the low
                fell_back = bool(seg_h.max() > level)   # "fell back" = rose back above the low
            return dict(max_rise=max_rise, max_drop=max_drop, fell_back=fell_back)

        w30 = window_stats(30)
        w60 = window_stats(60)
        closed_through = (rth_close_today > level) if direction == "high" else (rth_close_today < level)

        events.append(dict(
            date=d, level=level, kind=kind,
            break_time_bucket=None if kind == "GAP" else break_time_bucket(break_pos),
            closed_through=closed_through,
            max_rise_30=w30["max_rise"], max_drop_30=w30["max_drop"], fell_back_30=w30["fell_back"],
            max_rise_60=w60["max_rise"], max_drop_60=w60["max_drop"], fell_back_60=w60["fell_back"],
        ))
    ev = pd.DataFrame(events)
    if len(ev):
        ev["date"] = pd.to_datetime(ev["date"])
        ev["period"] = ev["date"].apply(assign_period)
    return ev


for direction, verb, ext_label, rev_label in [
    ("high", "ABOVE yesterday's HIGH", "further rise above the high", "drop back below the high"),
    ("low", "BELOW yesterday's LOW", "further drop below the low", "bounce back above the low"),
]:
    hdr(f"Breaking {verb}")
    ev = study4(direction)
    ev.to_csv(ROOT / "research" / f"market_stats_study4_break_{direction}.csv", index=False)

    # baseline: % of ALL full days (break or not) that closed through yesterday's level
    base = daily[daily["has_prev"]].copy()
    if direction == "high":
        base_closed = base["rth_close"] > base["prev_rth_high"]
    else:
        base_closed = base["rth_close"] < base["prev_rth_low"]
    base["closed_through"] = base_closed
    base["period"] = base.index.map(assign_period)

    for label, sub in period_rows(ev):
        base_label_sub = base[base["period"] == label] if label != "ALL (baseline)" else base
        print(f"\n[{label}] events n={len(sub):,}  |  BASELINE %all days closed-through={100*base_label_sub['closed_through'].mean():.2f}% (n={len(base_label_sub):,})")
        for kind_label, kmask in [("GAP (opened beyond level)", sub["kind"] == "GAP"),
                                    ("LATER break (all)", sub["kind"] == "LATER")]:
            g = sub[kmask]
            if len(g) == 0:
                print(f"  {kind_label}: n=0")
                continue
            print(f"  {kind_label}: n={len(g):,}  %closed_through={100*g['closed_through'].mean():.2f}%")
            for w in [30, 60]:
                rc, dc, fb = f"max_rise_{w}", f"max_drop_{w}", f"fell_back_{w}"
                rise_q = g[rc].quantile([0.5, 0.75, 0.9])
                drop_q = g[dc].quantile([0.5, 0.75, 0.9])
                print(f"    {w}min: {ext_label} median/p75/p90 = {rise_q.iloc[0]:.2f}/{rise_q.iloc[1]:.2f}/{rise_q.iloc[2]:.2f}  "
                      f"{rev_label} median/p75/p90 = {drop_q.iloc[0]:.2f}/{drop_q.iloc[1]:.2f}/{drop_q.iloc[2]:.2f}  "
                      f"%fell_back={100*g[fb].mean():.2f}%")
        later = sub[sub["kind"] == "LATER"]
        if len(later):
            print("  LATER break, by time bucket:")
            for bucket in ["09:30-10:30 ET", "10:30-13:00 ET", "13:00-16:00 ET"]:
                gb = later[later["break_time_bucket"] == bucket]
                if len(gb) == 0:
                    print(f"    {bucket}: n=0")
                    continue
                print(f"    {bucket}: n={len(gb):,}  %closed_through={100*gb['closed_through'].mean():.2f}%  "
                      f"median_max_rise_30={gb['max_rise_30'].median():.2f}  median_max_drop_30={gb['max_drop_30'].median():.2f}")

print("\nAll CSVs saved to research/market_stats_*.csv")
