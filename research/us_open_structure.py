"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Three studies on the structure of the US RTH day around the open: Initial Balance width (Study
1), when the day's high/low get set (Study 2), and overnight move vs. the day's own move
(Study 3).

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet (reused as-is,
never re-copied from the live cache). MNQ 1-minute, ET. MNQ = $2/point. Costs (for any
simulated trade): commission 1.00/side, 2 ticks slippage/side (tick=0.25) - the dashboard's
current defaults.

CONVENTIONS - reused verbatim from research/first_hour_test.py (restated, self-contained):
  "FULL TRADING DAY" = exactly 390 consecutive 1-minute RTH (09:30-15:59 ET) bars, not a
    contract-roll date. Bars labeled by START time: position 0 = 09:30 bar, 59 = 10:29 bar
    (end of the Initial Balance), 60 = 10:30 bar, 389 = 15:59 bar (Close = "16:00 close").

STUDY 1 - IB WIDTH: IB high/low = max High / min Low over positions 0-59. IB width% =
  (IB_high - IB_low) / Open[0] * 100. Relative width = today's IB width% / the MEDIAN IB
  width% of the trailing 20 days (shifted by 1 day so today is never in its own baseline,
  min_periods=10 - the same rolling-20-day convention used in the first_hour_addon_test.py /
  big_moves_study.py family). 5 quintiles by relative width (narrowest to widest).

STUDY 2 - WHEN HIGH/LOW ARE SET: for each day, the position of argmax(High) and argmin(Low)
  over the full RTH day, converted to clock time and bucketed into 13 30-minute buckets
  (09:30-16:00). Reported twice: once grouped by the day's OWN direction (Close[389] vs
  Open[0]), once grouped by FIRST-HOUR direction (Open[60] vs Open[0]) instead.

STUDY 3 - OVERNIGHT VS DAY: overnight% = previous FULL day's Close[389] -> today's Open[0]
  (needs a previous day - the very first day in the filtered list has no overnight% and is
  skipped for this study only, same "previous entry in the list" convention as the add-on
  scripts' YH/YL). Day% = Open[0] -> Close[389]. Trade test entry is at Open[0] (09:30), exit
  at Close[389] unless stopped - stop checked on every bar from the entry bar itself through
  389 inclusive (no entry-bar exception, same convention as simulate() in first_hour_test.py).

OUTPUT: printed tables per study (every table split 2019-2022 vs 2023-2026, plus a combined
  row), CSVs of the underlying per-day computations. No charts.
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
TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 1.0
slip = SLIPPAGE_TICKS * TICK

NORMAL_LOOKBACK_DAYS = 20
NORMAL_MIN_PERIODS = 10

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


def _finalize(direction, entry_raw, exit_raw):
    if direction == "LONG":
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return pnl


def metrics(sub):
    if len(sub) == 0:
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, max_dd=0.0)
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] < 0]
    gw, gl = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub["pnl"].sum(),
                max_dd=dd if pd.notna(dd) else 0.0)


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df = pd.read_parquet(SNAPSHOT)
print(f"Using frozen snapshot: {SNAPSHOT}")
print(f"Snapshot bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

# ============================================================================= BUILD DAILY FRAME
hdr("BUILD DAILY RTH FRAME (same filter/convention as first_hour_test.py)")
idx = df.index
minute_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
rth_mask = (minute_of_day >= 9 * 60 + 30) & (minute_of_day < 16 * 60)
rth = df.loc[rth_mask, ["Open", "High", "Low", "Close"]].copy()
rth["date"] = rth.index.date

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

grp = rth.groupby("date")
n_bars = grp.size()
full_day_dates = sorted(d for d in n_bars[n_bars == 390].index if d not in roll_dates)
print(f"full trading days: {len(full_day_dates):,} of {n_bars.index.size:,} calendar days with any RTH bar")

days = []
for d in full_day_dates:
    day_df = rth[rth["date"] == d]
    o = day_df["Open"].to_numpy(dtype=float)
    hi = day_df["High"].to_numpy(dtype=float)
    lo = day_df["Low"].to_numpy(dtype=float)
    c = day_df["Close"].to_numpy(dtype=float)
    days.append(dict(date=d, open_arr=o, high_arr=hi, low_arr=lo, close_arr=c,
                      rth_open=float(o[0]), rth_close=float(c[-1]),
                      ib_high=float(hi[0:60].max()), ib_low=float(lo[0:60].min()),
                      day_high=float(hi.max()), day_low=float(lo.min()),
                      high_pos=int(np.argmax(hi)), low_pos=int(np.argmin(lo)),
                      price_1030=float(o[60])))
print(f"built {len(days):,} day records")
dates_dt = pd.to_datetime([r["date"] for r in days])
periods_all = dates_dt.map(assign_period)

# =============================================================================== STUDY 1 - IB
hdr("STUDY 1 - WIDTH OF THE FIRST HOUR (Initial Balance)")
ib_width_pct = np.array([(r["ib_high"] - r["ib_low"]) / r["rth_open"] * 100.0 for r in days])
ib_df = pd.DataFrame({"date": dates_dt, "ib_width_pct": ib_width_pct}).set_index("date")
median20 = ib_df["ib_width_pct"].shift(1).rolling(NORMAL_LOOKBACK_DAYS, min_periods=NORMAL_MIN_PERIODS).median()
rel_width = (ib_df["ib_width_pct"] / median20).to_numpy()

broke_above = np.array([(r["high_arr"][60:390] > r["ib_high"]).any() for r in days])
broke_below = np.array([(r["low_arr"][60:390] < r["ib_low"]).any() for r in days])
broke_both = broke_above & broke_below
day_range = np.array([r["day_high"] - r["day_low"] for r in days])
range_over_ib = day_range / (np.array([r["ib_high"] - r["ib_low"] for r in days]))
close_pos_in_range = np.array([(r["rth_close"] - r["day_low"]) / (r["day_high"] - r["day_low"])
                                if r["day_high"] > r["day_low"] else np.nan for r in days])
trend_day = (range_over_ib >= 2.0) & ((close_pos_in_range >= 0.8) | (close_pos_in_range <= 0.2))
move_1030_1600_pct = np.array([abs(r["rth_close"] - r["price_1030"]) / r["price_1030"] * 100.0 for r in days])

study1_df = pd.DataFrame({
    "date": dates_dt, "period": periods_all, "rel_width": rel_width,
    "broke_above": broke_above, "broke_below": broke_below, "broke_both": broke_both,
    "range_over_ib": range_over_ib, "trend_day": trend_day, "move_1030_1600_pct": move_1030_1600_pct,
})
study1_df.to_csv(ROOT / "research" / "us_open_structure_study1_ib.csv", index=False)

valid1 = study1_df[study1_df["rel_width"].notna()].copy()
valid1["qgroup"] = pd.qcut(valid1["rel_width"], 5, labels=[1, 2, 3, 4, 5], duplicates="drop")

# First Hour Momentum, final default settings, same costs
from dashboard.strategy import run_first_hour_momentum_backtest  # noqa: E402

fhm_df = pd.read_parquet(SNAPSHOT)
fhm_result = run_first_hour_momentum_backtest(
    fhm_df, cash=100_000.0, size=1.0, multiplier=MULTIPLIER, slippage_ticks=SLIPPAGE_TICKS,
    commission_per_contract=COMMISSION_PER_SIDE, market_order=True,
    enable_long=True, enable_short=True, use_structural_stop=True, stop_pct=0.5,
    enable_add_on=True, add_stop_shared=False, add_stop_pct=0.5,
    use_30m_trail=True, max_r_pct=1.0, min_fh_pct=0.125,
)
fhm_trades = fhm_result["_trades"]
fhm_trades = fhm_trades.assign(date=fhm_trades["EntryTime"].dt.normalize())
date_to_group = valid1.set_index("date")["qgroup"]
fhm_trades["qgroup"] = fhm_trades["date"].map(date_to_group)


def report_study1(sub_label, sub):
    hdr(f"STUDY 1 - {sub_label}")
    rows_out = []
    for q in [1, 2, 3, 4, 5]:
        g = sub[sub["qgroup"] == q]
        if len(g) == 0:
            continue
        fhm_g = fhm_trades[fhm_trades["qgroup"] == q]
        m = metrics(fhm_g.rename(columns={"PnL": "pnl"}))
        rows_out.append(dict(
            Quintile=q, N_Days=len(g), Pct_Broke_Above=100 * g["broke_above"].mean(),
            Pct_Broke_Below=100 * g["broke_below"].mean(), Pct_Broke_Both=100 * g["broke_both"].mean(),
            Median_Range_over_IB=g["range_over_ib"].median(), Pct_Trend_Day=100 * g["trend_day"].mean(),
            Median_Abs_Move_1030_1600_Pct=g["move_1030_1600_pct"].median(),
            FHM_Legs=m["n"], FHM_PF=m["pf"], FHM_Net_PnL=m["net"]))
    print(pd.DataFrame(rows_out).to_string(index=False))


report_study1("ALL (combined)", valid1)
for p in ["2019-2022", "2023-2026"]:
    report_study1(p, valid1[valid1["period"] == p])

# ======================================================================== STUDY 2 - HIGH/LOW TIME
hdr("STUDY 2 - WHEN THE DAY'S HIGH AND LOW ARE SET")
BUCKET_EDGES = list(range(0, 391, 30))  # 13 buckets of 30 minutes (0..389 local positions)
BUCKET_LABELS = []
for b in BUCKET_EDGES[:-1]:
    start_min = 9 * 60 + 30 + b
    end_min = start_min + 30
    BUCKET_LABELS.append(f"{start_min // 60:02d}:{start_min % 60:02d}-{end_min // 60:02d}:{end_min % 60:02d}")


def pos_to_bucket(pos):
    idx = min(pos // 30, len(BUCKET_LABELS) - 1)
    return BUCKET_LABELS[idx]


high_pos = np.array([r["high_pos"] for r in days])
low_pos = np.array([r["low_pos"] for r in days])
day_up = np.array([r["rth_close"] > r["rth_open"] for r in days])
day_down = np.array([r["rth_close"] < r["rth_open"] for r in days])
fh_up = np.array([r["price_1030"] > r["rth_open"] for r in days])
fh_down = np.array([r["price_1030"] < r["rth_open"] for r in days])

study2_df = pd.DataFrame({
    "date": dates_dt, "period": periods_all,
    "high_bucket": [pos_to_bucket(p) for p in high_pos],
    "low_bucket": [pos_to_bucket(p) for p in low_pos],
    "high_in_first_hour": high_pos < 60, "low_in_first_hour": low_pos < 60,
    "day_up": day_up, "day_down": day_down, "fh_up": fh_up, "fh_down": fh_down,
})
study2_df.to_csv(ROOT / "research" / "us_open_structure_study2_highlow_time.csv", index=False)


def report_study2(group_name, up_mask, down_mask, label_up, label_down):
    hdr(f"STUDY 2 - grouped by {group_name} - 30-min bucket distribution of HIGH time")
    for lbl, mask in [(label_up, up_mask), (label_down, down_mask)]:
        sub = study2_df[mask]
        dist = sub["high_bucket"].value_counts().reindex(BUCKET_LABELS).fillna(0).astype(int)
        print(f"\n-- {lbl} (n={len(sub)}) --")
        print(pd.DataFrame({"Count": dist, "Pct": (100 * dist / max(len(sub), 1)).round(2)}).to_string())

    hdr(f"STUDY 2 - grouped by {group_name} - 30-min bucket distribution of LOW time")
    for lbl, mask in [(label_up, up_mask), (label_down, down_mask)]:
        sub = study2_df[mask]
        dist = sub["low_bucket"].value_counts().reindex(BUCKET_LABELS).fillna(0).astype(int)
        print(f"\n-- {lbl} (n={len(sub)}) --")
        print(pd.DataFrame({"Count": dist, "Pct": (100 * dist / max(len(sub), 1)).round(2)}).to_string())

    hdr(f"STUDY 2 - grouped by {group_name} - % day's LOW set in first hour (on {label_up}) / "
        f"% day's HIGH set in first hour (on {label_down})")
    rows_out = []
    for p in ["ALL", "2019-2022", "2023-2026"]:
        up_sub = study2_df[up_mask] if p == "ALL" else study2_df[up_mask & (study2_df["period"] == p)]
        down_sub = study2_df[down_mask] if p == "ALL" else study2_df[down_mask & (study2_df["period"] == p)]
        rows_out.append(dict(Period=p, N_Up=len(up_sub),
                              Pct_Low_In_First_Hour_On_Up=100 * up_sub["low_in_first_hour"].mean(),
                              N_Down=len(down_sub),
                              Pct_High_In_First_Hour_On_Down=100 * down_sub["high_in_first_hour"].mean()))
    print(pd.DataFrame(rows_out).to_string(index=False))


report_study2("DAY'S OWN DIRECTION (close vs open)", day_up, day_down, "UP days", "DOWN days")
report_study2("FIRST-HOUR DIRECTION (10:30 vs 09:30)", fh_up, fh_down, "first-hour UP days", "first-hour DOWN days")

# ================================================================= STUDY 3 - OVERNIGHT VS DAY
hdr("STUDY 3 - OVERNIGHT MOVE VS THE DAY")
overnight_pct = np.full(len(days), np.nan)
for i in range(1, len(days)):
    overnight_pct[i] = (days[i]["rth_open"] - days[i - 1]["rth_close"]) / days[i - 1]["rth_close"] * 100.0
day_move_pct = np.array([(r["rth_close"] - r["rth_open"]) / r["rth_open"] * 100.0 for r in days])

study3_df = pd.DataFrame({"date": dates_dt, "period": periods_all, "overnight_pct": overnight_pct,
                           "day_move_pct": day_move_pct})
study3_df.to_csv(ROOT / "research" / "us_open_structure_study3_overnight.csv", index=False)
valid3 = study3_df[study3_df["overnight_pct"].notna()].copy()
valid3["opposite"] = np.sign(valid3["day_move_pct"]) != np.sign(valid3["overnight_pct"])

hdr("STUDY 3 - 5 groups by SIGNED overnight move (biggest down -> biggest up)")
valid3["qgroup"] = pd.qcut(valid3["overnight_pct"], 5, labels=[1, 2, 3, 4, 5], duplicates="drop")
rows_out = []
for p in ["ALL", "2019-2022", "2023-2026"]:
    sub_p = valid3 if p == "ALL" else valid3[valid3["period"] == p]
    for q in sorted(sub_p["qgroup"].dropna().unique(), key=int):
        g = sub_p[sub_p["qgroup"] == q]
        rows_out.append(dict(Period=p, Quintile=int(q), N=len(g),
                              Overnight_Range=f"{g['overnight_pct'].min():.3f} to {g['overnight_pct'].max():.3f}",
                              Pct_Opposite=100 * g["opposite"].mean(), Avg_Day_Move_Pct=g["day_move_pct"].mean()))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("STUDY 3 - explicit overnight-move thresholds")
rows_out = []
for p in ["ALL", "2019-2022", "2023-2026"]:
    sub_p = valid3 if p == "ALL" else valid3[valid3["period"] == p]
    for label, mask_fn in [(">+0.5%", lambda s: s["overnight_pct"] > 0.5),
                            (">+1.0%", lambda s: s["overnight_pct"] > 1.0),
                            ("<-0.5%", lambda s: s["overnight_pct"] < -0.5),
                            ("<-1.0%", lambda s: s["overnight_pct"] < -1.0)]:
        g = sub_p[mask_fn(sub_p)]
        rows_out.append(dict(Period=p, Threshold=label, N=len(g),
                              Pct_Opposite=100 * g["opposite"].mean() if len(g) else float("nan"),
                              Avg_Day_Move_Pct=g["day_move_pct"].mean() if len(g) else float("nan")))
print(pd.DataFrame(rows_out).to_string(index=False))

# --------------------------------------------------------------------- STUDY 3 TRADE TEST
hdr("STUDY 3 - TRADE TEST: fade vs. follow the overnight move vs. always long")
STOP_PCT = 0.5
valid3_idx = {d["date"]: i for i, d in enumerate(days)}


def simulate_entry0(direction, rec):
    entry_raw = rec["rth_open"]
    stop_level = entry_raw * (1 - STOP_PCT / 100.0) if direction == "LONG" else entry_raw * (1 + STOP_PCT / 100.0)
    lo, hi = rec["low_arr"], rec["high_arr"]
    exit_raw = None
    for k in range(0, 390):
        if direction == "LONG":
            if lo[k] <= stop_level:
                exit_raw = stop_level
                break
        else:
            if hi[k] >= stop_level:
                exit_raw = stop_level
                break
    if exit_raw is None:
        exit_raw = rec["rth_close"]
    return _finalize(direction, entry_raw, exit_raw)


for X in (0.5, 1.0):
    hdr(f"X = {X}% (|overnight| > {X}%)")
    rows_out = []
    for p in ["ALL", "2019-2022", "2023-2026"]:
        sub_p = valid3 if p == "ALL" else valid3[valid3["period"] == p]
        filt = sub_p[sub_p["overnight_pct"].abs() > X]
        variant_results = {"AGAINST (fade)": [], "WITH (momentum)": [], "ALWAYS_LONG": []}
        for _, row in filt.iterrows():
            rec = days[valid3_idx[row["date"].date()]]
            overnight_up = row["overnight_pct"] > 0
            against_dir = "SHORT" if overnight_up else "LONG"
            with_dir = "LONG" if overnight_up else "SHORT"
            variant_results["AGAINST (fade)"].append(dict(date=row["date"], pnl=simulate_entry0(against_dir, rec)))
            variant_results["WITH (momentum)"].append(dict(date=row["date"], pnl=simulate_entry0(with_dir, rec)))
            variant_results["ALWAYS_LONG"].append(dict(date=row["date"], pnl=simulate_entry0("LONG", rec)))
        for vname, rows in variant_results.items():
            t = pd.DataFrame(rows)
            m = metrics(t)
            rows_out.append(dict(Period=p, Variant=vname, Trades=m["n"], Win_pct=m["win_rate"],
                                  PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

print("\nAll CSVs saved to research/us_open_structure_study*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
