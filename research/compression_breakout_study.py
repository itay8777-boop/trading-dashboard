"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Does compression (a narrow N-bar box, or a daily NR7) lead to expansion, what predicts the
breakout direction, and what makes a good breakout - on 15-minute and 60-minute bars built
from the frozen 1-minute snapshot.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet. MNQ, ET. No
trade PnL, no commission/slippage anywhere - purely statistical. Reuses the dashboard's own
dashboard.data.resample_ohlcv (same function the live app uses to build 15m/60m bars from the
1m cache) and dashboard.vwap.compute_vwap (Session anchor, hlc3 source) - both called
read-only, neither is modified.

VAULT RULE: only 2019-01-01 through 2023-12-31 is used. The raw 1-minute snapshot is truncated
  to index < 2024-01-01 immediately after loading, BEFORE any resampling - so no 2024+ bar ever
  enters any computation (2024-2026 stays untouched for a later out-of-sample test).

TIMEFRAMES: 15m (N=8 bars = 2h) and 60m (N=6 bars = 6h). Each resampled series is reindexed
  onto a COMPLETE calendar grid at its own frequency (every 15 or 60 minutes, no skips) so a
  missing bar becomes an explicit NaN row rather than vanishing from the index - this matters
  because pandas .rolling(W) with its DEFAULT min_periods=W already propagates NaN through any
  window containing a gap (verified directly: rolling(3).max() on a series with one NaN in the
  window returns NaN for every window touching it), which is exactly the "skip gaps" behavior
  needed, with no extra masking code required for the box/width/next-window computations.

BOX (one box defined at every bar t, rolling, NOT de-duplicated into episodes - see note below):
  CEILING = High.rolling(N).max(), FLOOR = Low.rolling(N).min(), WIDTH = CEILING-FLOOR (all at
  bar t, using bars t-N+1..t). RELATIVE WIDTH = WIDTH / median(WIDTH over the PRIOR 100 bars of
  this same rolling width series - width.shift(1).rolling(100, min_periods=50).median() - so the
  current box's own width is never in its own baseline, and pandas' median already ignores any
  NaN widths inside that 100-bar lookback once >=50 real values are present). NARROW = relative
  width <= the 20th percentile of relative_width computed ONCE over the full valid 2019-2023
  universe (per timeframe) - a single fixed threshold, not a second rolling percentile (the
  "previous 100 bars" step IS the local normalization).
  ROLL-DATE EXCLUSION: a box is invalid if ANY bar of its own N bars falls on an MNQ roll date
  (checked via a rolling OR of a per-bar roll-date flag over the same N-window).

  METHODOLOGY NOTE (read before trusting Q1-Q3 as N independent events): because a box is
  defined at EVERY bar (not as discrete episodes), a single quiet multi-hour stretch produces
  many heavily-overlapping "narrow boxes" in a row, sharing most of the same N bars and the
  same eventual breakout. This is the literal, un-de-duplicated definition in the task's own
  spec, not an added assumption of mine - but it means the box-level counts below are NOT N
  independent trials; a handful of extended quiet periods can dominate the aggregate stats.
  Flagged again next to the results.

  DAILY NR7 (independent of the 15m/60m box machinery above): built from 1-minute RTH bars
  (09:30-15:59 ET) grouped by calendar date. A day needs exactly 390 RTH bars and must not be
  a roll date to count. NR7 = today's RTH range (High-Low) is the minimum of itself and the
  trailing 6 valid days (7-day window including today, no lookahead - by the time today's own
  range is known, the comparison only uses already-complete days).

QUESTION 1 - narrow boxes / NR7 days vs baseline (all boxes / all days):
  median[(next N-bar range) / box width], and median[abs(Close[t+N]-Close[t])/Close[t]*100].
  NR7: next valid day's RTH range / the period's average RTH range, vs the same ratio for all
  days (baseline, by construction centers near 1.0).

QUESTION 2 (narrow boxes only) - cues at the box's own end (bar t), each cue's own grouping:
  (a) prior trend = close-to-close %% move over the 2N bars immediately before the box started
      (5 quantile groups, vectorized via shift/shift).
  (b) close location = mean[(Close-floor)/width] over the box's last 3 bars (5 quantile groups;
      simplifies to (Close.rolling(3).mean()-floor)/width since floor/width are fixed per box).
  (c) touches: zones = top/bottom 15%% of box height; a touch = a maximal run of consecutive
      bars with High/Low inside a zone, counted once (small per-box loop, N<=8, only over
      narrow boxes). Groups = fixed buckets {<=-2,-1,0,+1,>=+2} of (ceiling touches - floor
      touches), exactly as specified (not quantiles).
  (d) volume: mean volume of the box's last third / first third (N//3 bars each end, vectorized
      via shift/rolling - middle bars unused when N is not divisible by 3). 5 quantile groups.
  (e) VWAP: box midpoint vs session VWAP (dashboard.vwap.compute_vwap) at bar t - binary
      Above/Below (the spec itself is binary here, not quantiles).
  (f) time of day of the box's own end bar, bucketed ASIA (18:00-03:00 ET) / LONDON
      (03:00-09:30) / NY (09:30-17:00) - the session vocabulary already used across this
      research family.
  BREAKOUT = within the next N bars, the first bar whose CLOSE clears the ceiling (UP) or floor
  (DOWN); no breakout within N bars -> excluded from the direction stats (its own rate reported
  separately for context). Each cue table shows %%breakout-UP per group next to the overall
  narrow-box baseline rate.

QUESTION 3 (narrow boxes WITH a breakout) - "good breakout" = after the breakout bar's close,
  scanning forward bar-by-bar (small loop, starting the bar AFTER the breakout bar), price
  reaches breakout-level +-1R BEFORE returning to touch the box's opposite side. R = box width.
  Capped at 20*N forward bars (ample runway: ~40h for 15m, ~5 days for 60m); if neither
  triggers within the cap it is its own "neither" outcome, not folded into the %%. Splits:
  breakout-bar body / mean body of the PRIOR 20 bars (5 groups), breakout-bar volume / mean
  volume of the prior 20 bars (5 groups), how far the close clears the level in %%R (5 groups),
  and the Q2 cues re-expressed IN THE BREAKOUT DIRECTION (prior trend and touch-diff sign-
  flipped for DOWN breakouts so "aligned" is always positive; close-location flipped to
  1-close_loc for DOWN so "near the side that broke" is always high; volume ratio/VWAP/time-of-
  day are direction-agnostic already, not flipped).

OUTPUT: one per-box CSV per timeframe, one summary CSV per question/cue, printed tables (ALL /
  2019-2021 / 2022-2023, baseline next to every conditional group), and 5 sample narrow boxes
  (timeframe, start/end in ET + Israel time, ceiling, floor, individual touch times, breakout
  time+direction) for chart verification. No charts.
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

from dashboard.data import resample_ohlcv  # noqa: E402  (read-only reuse, not modified)
from dashboard.vwap import compute_vwap    # noqa: E402  (read-only reuse, not modified)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VAULT_END = pd.Timestamp("2024-01-01")  # exclusive - nothing from here on is ever loaded
P1_START, P1_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
P2_START, P2_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")
PERIODS = ["ALL", "2019-2021", "2022-2023"]

TIMEFRAMES = {"15m": dict(rule="15min", N=8), "1h": dict(rule="1h", N=6)}
NORMAL_LOOKBACK, NORMAL_MIN_PERIODS = 100, 50
NARROW_PCTL = 20.0
ZONE_PCT = 0.15
Q3_CAP_MULT = 20


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def assign_period(d):
    d = pd.Timestamp(d)
    if P1_START <= d <= P1_END:
        return "2019-2021"
    if P2_START <= d <= P2_END:
        return "2022-2023"
    return None


def period_slice(df_, p):
    return df_ if p == "ALL" else df_[df_["period"] == p]


def session_of(ts):
    hm = ts.hour * 60 + ts.minute
    if hm >= 18 * 60 or hm < 3 * 60:
        return "ASIA"
    if hm < 9 * 60 + 30:
        return "LONDON"
    return "NY"


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT (VAULT RULE: truncated to < 2024-01-01 before any computation)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df1m = pd.read_parquet(SNAPSHOT)
print(f"Snapshot bars (raw): {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")
df1m = df1m[df1m.index < VAULT_END]
print(f"Snapshot bars (vault-truncated): {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)
print(f"Roll dates in vault range: {sum(1 for d in roll_dates if d < VAULT_END.date())}")

# ===================================================================== NR7 (daily RTH, 1-min)
hdr("DAILY NR7 (built from 1-minute RTH bars, independent of the 15m/60m box machinery)")
rth = df1m.between_time("09:30", "15:59")
daily_hi = rth.groupby(rth.index.date)["High"].max()
daily_lo = rth.groupby(rth.index.date)["Low"].min()
daily_n = rth.groupby(rth.index.date)["Close"].count()
nr7 = pd.DataFrame({"high": daily_hi, "low": daily_lo, "n_bars": daily_n})
nr7.index = pd.to_datetime(nr7.index)
nr7["range"] = nr7["high"] - nr7["low"]
nr7["valid"] = (nr7["n_bars"] == 390) & (~nr7.index.to_series().apply(lambda d: d.date() in roll_dates))
nr7 = nr7[nr7["valid"]].copy()
nr7["period"] = nr7.index.to_series().apply(assign_period)
nr7["is_nr7"] = False
rng = nr7["range"].to_numpy()
for i in range(6, len(nr7)):
    if rng[i] <= rng[i - 6:i + 1].min() + 1e-9:
        nr7.iloc[i, nr7.columns.get_loc("is_nr7")] = True
nr7["next_range"] = nr7["range"].shift(-1)
print(f"Valid RTH days: {len(nr7):,}   NR7 days: {int(nr7['is_nr7'].sum()):,}")
nr7.to_csv(ROOT / "research" / "compression_breakout_nr7_daily.csv")


def nr7_stats(sub, avg_range):
    sub = sub.dropna(subset=["next_range"])
    if len(sub) == 0 or avg_range in (0, None) or pd.isna(avg_range):
        return dict(n=0, median_next_over_avg=np.nan)
    return dict(n=len(sub), median_next_over_avg=(sub["next_range"] / avg_range).median())


rows = []
for p in PERIODS:
    sub_p = period_slice(nr7, p)
    avg_range_p = sub_p["range"].mean()
    rows.append(dict(group="BASELINE (all days)", period=p, avg_range=avg_range_p,
                      **nr7_stats(sub_p, avg_range_p)))
    rows.append(dict(group="NR7 days", period=p, avg_range=avg_range_p,
                      **nr7_stats(sub_p[sub_p["is_nr7"]], avg_range_p)))
nr7_t = pd.DataFrame(rows)
hdr("NR7 RESULTS - next day's RTH range / period average RTH range, NR7 vs BASELINE")
print(nr7_t.to_string(index=False))
nr7_t.to_csv(ROOT / "research" / "compression_breakout_nr7_summary.csv", index=False)

# =============================================================== PER-TIMEFRAME BOX MACHINERY
by_tf_samples = {}

for tf_key, cfg in TIMEFRAMES.items():
    N, rule = cfg["N"], cfg["rule"]
    hdr(f"TIMEFRAME {tf_key} (N={N}) - BUILDING BARS + BOX METRICS")

    raw = resample_ohlcv(df1m, tf_key)
    full_idx = pd.date_range(raw.index.min(), raw.index.max(), freq=rule)
    r = raw.reindex(full_idx)
    print(f"{tf_key}: {len(raw):,} resampled bars -> {len(r):,} on a complete grid "
          f"({len(r) - len(raw):,} gap bars made explicit)")

    O, H, L, C, V = (r[c] for c in ("Open", "High", "Low", "Close", "Volume"))
    idx = r.index

    roll_flag = pd.Series([d.date() in roll_dates for d in idx], index=idx, dtype=float)
    roll_in_box = (roll_flag.rolling(N, min_periods=1).max().fillna(0) > 0.5)

    ceiling = H.rolling(N).max()
    floor = L.rolling(N).min()
    width = ceiling - floor
    width = width.where(~roll_in_box)

    rel_width = width / width.shift(1).rolling(NORMAL_LOOKBACK, min_periods=NORMAL_MIN_PERIODS).median()

    vwap_df = compute_vwap(r, anchor="Session", source="hlc3")
    vwap = vwap_df["vwap"].reindex(idx)

    box = pd.DataFrame({
        "ceiling": ceiling, "floor": floor, "width": width, "rel_width": rel_width,
        "Open": O, "High": H, "Low": L, "Close": C, "Volume": V, "vwap": vwap,
    }, index=idx)
    box["period"] = box.index.to_series().apply(assign_period)
    box["in_vault"] = box["period"].notna()

    valid_box = box["width"].notna()
    narrow_thresh = np.nanpercentile(rel_width[valid_box & box["in_vault"]].dropna(), NARROW_PCTL)
    box["narrow"] = valid_box & (box["rel_width"] <= narrow_thresh)
    n_valid = int(valid_box.sum())
    n_narrow = int(box["narrow"].sum())
    print(f"{tf_key}: valid boxes={n_valid:,}  narrow threshold (rel_width <= {narrow_thresh:.4f})"
          f"  narrow boxes={n_narrow:,}")

    # ------------------------------------------------------------------------- QUESTION 1
    next_ceiling = ceiling.shift(-N)
    next_floor = floor.shift(-N)
    next_valid = valid_box.shift(-N).fillna(False)
    next_range = (next_ceiling - next_floor).where(next_valid)
    next_close = C.shift(-N).where(next_valid)
    box["q1_next_range_over_width"] = next_range / box["width"]
    box["q1_abs_move_pct"] = (next_close - box["Close"]).abs() / box["Close"] * 100.0

    rows = []
    for p in PERIODS:
        sub_p = box[(box["period"] == p) if p != "ALL" else box["in_vault"]]
        sub_p = sub_p[valid_box.reindex(sub_p.index)]
        base = sub_p.dropna(subset=["q1_next_range_over_width"])
        narrow_sub = sub_p[sub_p["narrow"]].dropna(subset=["q1_next_range_over_width"])
        rows.append(dict(group="BASELINE (all boxes)", period=p, n=len(base),
                          median_next_range_over_width=base["q1_next_range_over_width"].median(),
                          median_abs_move_pct=base["q1_abs_move_pct"].median()))
        rows.append(dict(group="NARROW boxes", period=p, n=len(narrow_sub),
                          median_next_range_over_width=narrow_sub["q1_next_range_over_width"].median(),
                          median_abs_move_pct=narrow_sub["q1_abs_move_pct"].median()))
    q1_t = pd.DataFrame(rows)
    hdr(f"[{tf_key}] QUESTION 1 - narrow boxes vs BASELINE: does compression lead to expansion?")
    print(q1_t.to_string(index=False))
    q1_t.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q1_summary.csv", index=False)

    # ------------------------------------------------------------------- Q2 CUES (vectorized)
    prior_trend_raw = (C - C.shift(2 * N)) / C.shift(2 * N) * 100.0
    present = C.notna().astype(float)
    prior_window_ok = (present.rolling(2 * N, min_periods=2 * N).min() == 1.0)
    box["cue_prior_trend"] = prior_trend_raw.shift(N).where(prior_window_ok.shift(N).fillna(False))

    box["cue_close_loc"] = (C.rolling(3).mean() - box["floor"]) / box["width"]

    k = max(N // 3, 1)
    last_third_mean = V.rolling(k).mean()
    first_third_mean = V.rolling(k).mean().shift(N - k)
    box["cue_vol_ratio"] = last_third_mean / first_third_mean

    box["cue_vwap_above"] = np.where(box["vwap"].notna(),
                                      np.where((box["ceiling"] + box["floor"]) / 2.0 > box["vwap"],
                                               "Above VWAP", "Below VWAP"), None)
    box["cue_tod"] = [session_of(ts) for ts in box.index]

    # ------------------------------------------------------- PER-NARROW-BOX LOOP (touches + breakout)
    Hn, Ln, Cn, On, Vn = H.to_numpy(), L.to_numpy(), C.to_numpy(), O.to_numpy(), V.to_numpy()
    ceil_n, floor_n, width_n = ceiling.to_numpy(), floor.to_numpy(), width.to_numpy()
    n_bars = len(idx)
    narrow_idx = np.where(box["narrow"].to_numpy())[0]

    touch_diff = np.full(n_bars, np.nan)
    breakout_dir = np.full(n_bars, None, dtype=object)
    breakout_pos = np.full(n_bars, -1, dtype=int)
    sample_rows = []

    for t in narrow_idx:
        lo_i, hi_i = t - N + 1, t
        if lo_i < 0:
            continue
        cl, fl, wd = ceil_n[t], floor_n[t], width_n[t]
        if not np.isfinite(wd) or wd <= 0:
            continue
        ceil_zone = cl - ZONE_PCT * wd
        floor_zone = fl + ZONE_PCT * wd
        in_ceil = Hn[lo_i:hi_i + 1] >= ceil_zone
        in_floor = Ln[lo_i:hi_i + 1] <= floor_zone

        def count_touches(flags):
            cnt, prev = 0, False
            for f in flags:
                if f and not prev:
                    cnt += 1
                prev = f
            return cnt

        c_touch, f_touch = count_touches(in_ceil), count_touches(in_floor)
        touch_diff[t] = c_touch - f_touch

        bdir, bpos = None, -1
        for p in range(t + 1, min(t + N + 1, n_bars)):
            if np.isnan(Cn[p]):
                break
            if Cn[p] > cl:
                bdir, bpos = "UP", p
                break
            if Cn[p] < fl:
                bdir, bpos = "DOWN", p
                break
        breakout_dir[t] = bdir
        breakout_pos[t] = bpos

        if bdir is not None:
            ceil_touch_times = [idx[lo_i + j] for j, f in enumerate(in_ceil) if f]
            floor_touch_times = [idx[lo_i + j] for j, f in enumerate(in_floor) if f]
            sample_rows.append(dict(
                timeframe=tf_key, box_start=idx[lo_i], box_end=idx[hi_i],
                ceiling=cl, floor=fl, width=wd,
                ceiling_touch_times=ceil_touch_times, floor_touch_times=floor_touch_times,
                breakout_time=idx[bpos], breakout_dir=bdir,
            ))

    box["cue_touch_diff"] = touch_diff
    box["breakout_dir"] = breakout_dir
    box["breakout_pos"] = breakout_pos

    narrow_box = box[box["narrow"]].copy()
    n_breakout = narrow_box["breakout_dir"].notna().sum()
    print(f"{tf_key}: narrow boxes with a breakout within {N} bars: {n_breakout:,} of {len(narrow_box):,} "
          f"({n_breakout / max(len(narrow_box), 1) * 100:.1f}%)")

    def q2_group_table(cue_col, group_fn, label, group_order=None):
        rows = []
        for p in PERIODS:
            sub_p = period_slice(narrow_box, p)
            with_bo = sub_p.dropna(subset=["breakout_dir"])
            base_rate = (with_bo["breakout_dir"] == "UP").mean() * 100 if len(with_bo) else np.nan
            rows.append(dict(group="BASELINE (all narrow boxes)", period=p, n=len(with_bo),
                              pct_breakout_up=base_rate))
            groups = group_fn(sub_p)
            order = group_order if group_order is not None else sorted(groups.dropna().unique().tolist())
            for g in order:
                gsub = sub_p[groups == g].dropna(subset=["breakout_dir"])
                rate = (gsub["breakout_dir"] == "UP").mean() * 100 if len(gsub) else np.nan
                rows.append(dict(group=str(g), period=p, n=len(gsub), pct_breakout_up=rate))
        t = pd.DataFrame(rows)
        hdr(f"[{tf_key}] QUESTION 2{label}")
        cov = narrow_box[cue_col].notna().mean() if cue_col in narrow_box.columns else np.nan
        if pd.notna(cov) and cov < 0.5:
            print(f"*** LOW COVERAGE WARNING: only {cov * 100:.1f}% of narrow boxes have a non-null "
                  f"'{cue_col}' value for this timeframe - the group counts below are too small to "
                  f"be reliable (see n). Treat this cue's results for {tf_key} as inconclusive. ***")
        print(t.to_string(index=False))
        return t

    def quintile_groups(sub, col):
        valid = sub[col].dropna()
        if len(valid) < 10:
            return pd.Series(index=sub.index, dtype=object)
        qs = pd.qcut(valid, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
        return qs.reindex(sub.index)

    t_a = q2_group_table("cue_prior_trend", lambda s: quintile_groups(s, "cue_prior_trend"),
                          " (a) PRIOR TREND quintiles (2N bars before box start) vs breakout UP%")
    t_a.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q2a_prior_trend.csv", index=False)

    t_b = q2_group_table("cue_close_loc", lambda s: quintile_groups(s, "cue_close_loc"),
                          " (b) CLOSE LOCATION quintiles (last 3 bars) vs breakout UP%")
    t_b.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q2b_close_location.csv", index=False)

    def touch_bucket(sub):
        d = sub["cue_touch_diff"]
        return pd.Series(np.select(
            [d <= -2, d == -1, d == 0, d == 1, d >= 2],
            ["<=-2", "-1", "0", "+1", ">=+2"], default=None), index=sub.index)

    t_c = q2_group_table("cue_touch_diff", touch_bucket,
                          " (c) TOUCHES (ceiling-floor) vs breakout UP%", ["<=-2", "-1", "0", "+1", ">=+2"])
    t_c.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q2c_touches.csv", index=False)

    t_d = q2_group_table("cue_vol_ratio", lambda s: quintile_groups(s, "cue_vol_ratio"),
                          " (d) VOLUME (last third / first third) quintiles vs breakout UP%")
    t_d.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q2d_volume.csv", index=False)

    t_e = q2_group_table("cue_vwap_above", lambda s: s["cue_vwap_above"],
                          " (e) VWAP (box midpoint vs session VWAP) vs breakout UP%",
                          ["Above VWAP", "Below VWAP"])
    t_e.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q2e_vwap.csv", index=False)

    t_f = q2_group_table("cue_tod", lambda s: s["cue_tod"],
                          " (f) TIME OF DAY of box end vs breakout UP%", ["ASIA", "LONDON", "NY"])
    t_f.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q2f_time_of_day.csv", index=False)

    # ------------------------------------------------------------------------- QUESTION 3
    hdr(f"[{tf_key}] QUESTION 3 - what makes a good breakout? (narrow boxes WITH a breakout)")
    bo = narrow_box.dropna(subset=["breakout_dir"]).copy()
    bo_t = bo.index.map(lambda ts: idx.get_loc(ts)).to_numpy()
    bo_dir = bo["breakout_dir"].to_numpy()
    bo_bpos = bo["breakout_pos"].to_numpy().astype(int)
    cap = Q3_CAP_MULT * N

    body = (C - O).abs()
    avg_body_20 = body.shift(1).rolling(20, min_periods=20).mean().to_numpy()
    avg_vol_20 = V.shift(1).rolling(20, min_periods=20).mean().to_numpy()

    good = np.full(len(bo), None, dtype=object)
    body_ratio = np.full(len(bo), np.nan)
    vol_ratio3 = np.full(len(bo), np.nan)
    pct_r_beyond = np.full(len(bo), np.nan)

    for j in range(len(bo)):
        t, bdir, bpos = bo_t[j], bo_dir[j], bo_bpos[j]
        if bpos < 0:
            continue
        cl, fl, wd = ceil_n[t], floor_n[t], width_n[t]
        if not np.isfinite(wd) or wd <= 0:
            continue
        level = cl if bdir == "UP" else fl
        target = level + wd if bdir == "UP" else level - wd
        opposite = fl if bdir == "UP" else cl

        bb = avg_body_20[bpos]
        if np.isfinite(bb) and bb > 0:
            body_ratio[j] = abs(Cn[bpos] - On[bpos]) / bb
        vv = avg_vol_20[bpos]
        if np.isfinite(vv) and vv > 0:
            vol_ratio3[j] = Vn[bpos] / vv
        pct_r_beyond[j] = abs(Cn[bpos] - level) / wd * 100.0

        outcome = None
        for p in range(bpos + 1, min(bpos + 1 + cap, n_bars)):
            if np.isnan(Cn[p]):
                break
            if bdir == "UP":
                if Hn[p] >= target:
                    outcome = "good"
                    break
                if Ln[p] <= opposite:
                    outcome = "bad"
                    break
            else:
                if Ln[p] <= target:
                    outcome = "good"
                    break
                if Hn[p] >= opposite:
                    outcome = "bad"
                    break
        good[j] = outcome if outcome is not None else "neither"

    bo["q3_outcome"] = good
    bo["q3_body_ratio"] = body_ratio
    bo["q3_vol_ratio"] = vol_ratio3
    bo["q3_pct_r_beyond"] = pct_r_beyond
    is_up = bo["breakout_dir"] == "UP"
    bo["cue_prior_trend_aligned"] = np.where(is_up, bo["cue_prior_trend"], -bo["cue_prior_trend"])
    bo["cue_close_loc_aligned"] = np.where(is_up, bo["cue_close_loc"], 1 - bo["cue_close_loc"])
    bo["cue_touch_diff_aligned"] = np.where(is_up, bo["cue_touch_diff"], -bo["cue_touch_diff"])

    outcome_rate = bo["q3_outcome"].value_counts(normalize=True) * 100
    print(f"Outcome distribution (all narrow-box breakouts, {tf_key}): "
          f"{dict(outcome_rate.round(1))}")

    def q3_good_rate(sub):
        resolved = sub[sub["q3_outcome"].isin(["good", "bad"])]
        return resolved["q3_outcome"].eq("good").mean() * 100 if len(resolved) else np.nan

    def q3_table(col, group_fn, label, group_order=None, is_quantile=True):
        rows = []
        for p in PERIODS:
            sub_p = period_slice(bo, p)
            rows.append(dict(group="BASELINE (all breakouts)", period=p, n=len(sub_p),
                              pct_good=q3_good_rate(sub_p)))
            groups = group_fn(sub_p)
            order = group_order if group_order is not None else sorted(pd.Series(groups).dropna().unique().tolist())
            for g in order:
                gsub = sub_p[groups == g]
                rows.append(dict(group=str(g), period=p, n=len(gsub), pct_good=q3_good_rate(gsub)))
        t = pd.DataFrame(rows)
        hdr(f"[{tf_key}] QUESTION 3{label}")
        cov = bo[col].notna().mean() if col in bo.columns else np.nan
        if pd.notna(cov) and cov < 0.5:
            print(f"*** LOW COVERAGE WARNING: only {cov * 100:.1f}% of breakouts have a non-null "
                  f"'{col}' value for this timeframe - the group counts below are too small to be "
                  f"reliable (see n). Treat this cue's results for {tf_key} as inconclusive. ***")
        print(t.to_string(index=False))
        return t

    t3_body = q3_table("q3_body_ratio", lambda s: quintile_groups(s, "q3_body_ratio"),
                        " - breakout body / avg body of prior 20 bars, quintiles vs 'good breakout' %")
    t3_body.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_body.csv", index=False)

    t3_vol = q3_table("q3_vol_ratio", lambda s: quintile_groups(s, "q3_vol_ratio"),
                       " - breakout volume / avg volume of prior 20 bars, quintiles vs 'good breakout' %")
    t3_vol.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_volume.csv", index=False)

    t3_r = q3_table("q3_pct_r_beyond", lambda s: quintile_groups(s, "q3_pct_r_beyond"),
                     " - how far close clears the level in %R, quintiles vs 'good breakout' %")
    t3_r.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_pct_r.csv", index=False)

    t3_trend = q3_table("cue_prior_trend_aligned", lambda s: quintile_groups(s, "cue_prior_trend_aligned"),
                         " - prior trend IN BREAKOUT DIRECTION, quintiles vs 'good breakout' %")
    t3_trend.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_prior_trend.csv", index=False)

    t3_loc = q3_table("cue_close_loc_aligned", lambda s: quintile_groups(s, "cue_close_loc_aligned"),
                       " - close location IN BREAKOUT DIRECTION, quintiles vs 'good breakout' %")
    t3_loc.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_close_location.csv", index=False)

    def touch_bucket_aligned(sub):
        d = sub["cue_touch_diff_aligned"]
        return pd.Series(np.select(
            [d <= -2, d == -1, d == 0, d == 1, d >= 2],
            ["<=-2", "-1", "0", "+1", ">=+2"], default=None), index=sub.index)

    t3_touch = q3_table("cue_touch_diff_aligned", touch_bucket_aligned,
                         " - touches IN BREAKOUT DIRECTION vs 'good breakout' %",
                         ["<=-2", "-1", "0", "+1", ">=+2"])
    t3_touch.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_touches.csv", index=False)

    t3_vwap = q3_table("cue_vwap_above", lambda s: s["cue_vwap_above"],
                        " - VWAP position vs 'good breakout' %", ["Above VWAP", "Below VWAP"])
    t3_vwap.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_vwap.csv", index=False)

    t3_tod = q3_table("cue_tod", lambda s: s["cue_tod"],
                       " - time of day vs 'good breakout' %", ["ASIA", "LONDON", "NY"])
    t3_tod.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_q3_time_of_day.csv", index=False)

    box.to_csv(ROOT / "research" / f"compression_breakout_{tf_key}_boxes.csv")
    print(f"Saved research/compression_breakout_{tf_key}_boxes.csv")
    sample_rows.sort(key=lambda s: s["box_end"])
    by_tf_samples[tf_key] = sample_rows

# ======================================================================= 5 SAMPLE NARROW BOXES
hdr("5 SAMPLE NARROW BOXES (for chart verification - ET and Israel local time)")


def spread_pick(rows, k):
    if not rows:
        return []
    if len(rows) <= k:
        return rows
    step = len(rows) / k
    return [rows[int(i * step)] for i in range(k)]


chosen = spread_pick(by_tf_samples.get("15m", []), 3) + spread_pick(by_tf_samples.get("1h", []), 2)
for s in chosen:
    def to_il(ts):
        return ts.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward") \
                  .tz_convert("Asia/Jerusalem").tz_localize(None)

    print(f"\n--- {s['timeframe']} box {s['box_start']} -> {s['box_end']} (ET) "
          f"/ {to_il(s['box_start'])} -> {to_il(s['box_end'])} (IL) ---")
    print(f"  ceiling={s['ceiling']:.2f}  floor={s['floor']:.2f}  width={s['width']:.2f}")
    print(f"  ceiling touches at: {[str(t) + ' ET / ' + str(to_il(t)) + ' IL' for t in s['ceiling_touch_times']]}")
    print(f"  floor touches at:   {[str(t) + ' ET / ' + str(to_il(t)) + ' IL' for t in s['floor_touch_times']]}")
    print(f"  breakout: {s['breakout_dir']} at {s['breakout_time']} ET / {to_il(s['breakout_time'])} IL")

print("\nDone. Frozen snapshot used:", SNAPSHOT, "(vault-truncated to < 2024-01-01)")
