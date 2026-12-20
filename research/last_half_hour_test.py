"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Does the early-day direction predict the LAST half hour (15:30 -> 16:00 ET)?

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet (reused as-is,
never re-copied from the live cache). MNQ 1-minute, ET. MNQ = $2/point. Costs: commission
1.00/side, 2 ticks slippage/side (tick=0.25) - the dashboard's current defaults (same as the
last two research scripts, NOT first_hour_test.py's original 0.25/side).

CONVENTIONS - reused verbatim from research/first_hour_test.py (restated, self-contained):
  "FULL TRADING DAY" = exactly 390 consecutive 1-minute RTH (09:30-15:59 ET) bars, not a
    contract-roll date. Bars labeled by START time: local position 0 = 09:30 bar, 30 = 10:00
    bar, 360 = 15:30 bar, 389 = 15:59 bar (its Close = "16:00 close"). LAST HALF HOUR = Open of
    the 15:30 bar (position 360) -> Close of the 15:59 bar (position 389).

PREDICTORS (tested separately; UP = move>0, DOWN = move<0, an exact tie counts in no
  conditional group but still counts in the baseline - same as first_hour_test.py):
  P1: previous FULL day's 16:00 close (Close[389]) -> today's 10:00 price (Open[30]). Needs a
      previous day, so the very first day in the filtered list has no P1 value and is skipped
      for P1 only (same "previous entry in the list" convention as the add-on scripts' YH/YL -
      not necessarily the previous CALENDAR day).
  P2: today's 09:30 open (Open[0]) -> 10:00 price (Open[30]).
  P3: today's 09:30 open (Open[0]) -> 15:30 price (Open[360]).

PART 2 TRADES: entry at Open[360] (15:30), exit at Close[389] (15:59) unless stopped - stop
  checked on every bar from the entry bar itself through 389 inclusive (no entry-bar exception,
  same convention as simulate() in first_hour_test.py). Two stop versions: none, and 0.25% from
  entry. Three direction variants: MAIN (long on predictor-UP days, short on DOWN, no trade on
  a tie), ALWAYS LONG, ALWAYS SHORT. The latter two don't depend on any predictor (same window,
  every full day) so they are computed once and shown alongside each predictor's section.

PART 3: for the best predictor (by its no-stop MAIN variant's PF/net PnL), build a per-date
  lookup of the dashboard engine's (dashboard.strategy.run_first_hour_momentum_backtest,
  imported read-only, final default settings, same costs) own open-leg direction at 15:30 that
  day - base and add-on are always the same side, so there is no ambiguity when both happen to
  be open - and split that predictor's no-stop trades into SAME direction / OPPOSITE / NO
  POSITION groups, plus a daily-PnL Pearson correlation against the dashboard engine's own
  daily PnL (inner-joined on dates valid for both).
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
STOP_PCT = 0.25
slip = SLIPPAGE_TICKS * TICK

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
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, max_dd=0.0, avg_pnl=float("nan"))
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] < 0]
    gw, gl = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub["pnl"].sum(),
                max_dd=dd if pd.notna(dd) else 0.0, avg_pnl=sub["pnl"].mean())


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
                      rth_open=float(o[0]), price_1000=float(o[30]), price_1530=float(o[360]),
                      rth_close=float(c[-1])))
print(f"built {len(days):,} day records")

lhh_open = np.array([r["price_1530"] for r in days])
lhh_close = np.array([r["rth_close"] for r in days])
lhh_move_pts = lhh_close - lhh_open
lhh_move_pct = lhh_move_pts / lhh_open * 100.0
dates_arr = pd.to_datetime([r["date"] for r in days])

p2_move_pct = (np.array([r["price_1000"] for r in days]) - np.array([r["rth_open"] for r in days])) / \
    np.array([r["rth_open"] for r in days]) * 100.0
p3_move_pct = (lhh_open - np.array([r["rth_open"] for r in days])) / np.array([r["rth_open"] for r in days]) * 100.0
p1_move_pct = np.full(len(days), np.nan)
for i in range(1, len(days)):
    prev_close = days[i - 1]["rth_close"]
    p1_move_pct[i] = (days[i]["price_1000"] - prev_close) / prev_close * 100.0

PREDICTORS = {"P1": p1_move_pct, "P2": p2_move_pct, "P3": p3_move_pct}
PREDICTOR_LABELS = {
    "P1": "P1: prev day 16:00 close -> today 10:00",
    "P2": "P2: today 09:30 open -> 10:00",
    "P3": "P3: today 09:30 open -> 15:30",
}

# ============================================================================== PART 1 - STATS
hdr("PART 1 - STATS")
lhh_up = lhh_move_pts > 0
lhh_down = lhh_move_pts < 0
baseline_up_pct = 100 * lhh_up.mean()
print(f"Baseline (all days, n={len(days)}): last-half-hour UP {baseline_up_pct:.2f}%")

for pname, pmove in PREDICTORS.items():
    hdr(f"{PREDICTOR_LABELS[pname]}")
    valid = ~np.isnan(pmove)
    up_mask = valid & (pmove > 0)
    down_mask = valid & (pmove < 0)
    pct_up_given_up = 100 * lhh_up[up_mask].mean() if up_mask.sum() else float("nan")
    pct_down_given_down = 100 * lhh_down[down_mask].mean() if down_mask.sum() else float("nan")
    print(f"Given {pname} UP (n={up_mask.sum()}): last-half-hour UP {pct_up_given_up:.2f}%")
    print(f"Given {pname} DOWN (n={down_mask.sum()}): last-half-hour DOWN {pct_down_given_down:.2f}%")
    print(f"Baseline (all days, n={valid.sum()}): last-half-hour UP {100*lhh_up[valid].mean():.2f}%")
    print(f"Avg LHH move after {pname} UP: {lhh_move_pts[up_mask].mean():,.4f} pts "
          f"({lhh_move_pct[up_mask].mean():,.4f}%)")
    print(f"Avg LHH move after {pname} DOWN: {lhh_move_pts[down_mask].mean():,.4f} pts "
          f"({lhh_move_pct[down_mask].mean():,.4f}%)")

    rows_out = []
    for dname, mask, same_arr in [("UP", up_mask, lhh_up), ("DOWN", down_mask, lhh_down)]:
        sub_idx = np.where(mask)[0]
        sub_abs = np.abs(pmove[sub_idx])
        qgroup = pd.qcut(sub_abs, 5, labels=[1, 2, 3, 4, 5], duplicates="drop")
        for q in sorted(pd.unique(qgroup)):
            sel = sub_idx[qgroup == q]
            rows_out.append(dict(
                Direction=dname, Quintile=int(q), N=len(sel),
                Move_pct_range=f"{np.abs(pmove[sel]).min():.3f}-{np.abs(pmove[sel]).max():.3f}",
                Pct_Same_Direction=100 * same_arr[sel].mean(),
                Avg_LHH_Move_Pts=lhh_move_pts[sel].mean(), Avg_LHH_Move_Pct=lhh_move_pct[sel].mean()))
    print(pd.DataFrame(rows_out).to_string(index=False))

# =========================================================================== PART 2 - TRADES
hdr("PART 2 - TRADE SIMULATION")


def simulate_direction(direction, use_stop):
    rows = []
    for rec in days:
        entry_raw = rec["price_1530"]
        if use_stop:
            stop_level = entry_raw * (1 - STOP_PCT / 100.0) if direction == "LONG" else \
                entry_raw * (1 + STOP_PCT / 100.0)
            lo, hi = rec["low_arr"], rec["high_arr"]
            exit_raw = None
            for k in range(360, 390):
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
        else:
            exit_raw = rec["rth_close"]
        pnl = _finalize(direction, entry_raw, exit_raw)
        rows.append(dict(date=rec["date"], pnl=pnl))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    t["year"] = t["date"].dt.year
    return t


def simulate_predictor(pmove, use_stop):
    rows = []
    for i, rec in enumerate(days):
        if np.isnan(pmove[i]) or pmove[i] == 0:
            continue
        direction = "LONG" if pmove[i] > 0 else "SHORT"
        entry_raw = rec["price_1530"]
        if use_stop:
            stop_level = entry_raw * (1 - STOP_PCT / 100.0) if direction == "LONG" else \
                entry_raw * (1 + STOP_PCT / 100.0)
            lo, hi = rec["low_arr"], rec["high_arr"]
            exit_raw = None
            for k in range(360, 390):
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
        else:
            exit_raw = rec["rth_close"]
        pnl = _finalize(direction, entry_raw, exit_raw)
        rows.append(dict(date=rec["date"], pnl=pnl, direction=direction))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    t["year"] = t["date"].dt.year
    return t


always_long = {s: simulate_direction("LONG", s) for s in (False, True)}
always_short = {s: simulate_direction("SHORT", s) for s in (False, True)}

predictor_results = {}
for pname, pmove in PREDICTORS.items():
    predictor_results[pname] = {s: simulate_predictor(pmove, s) for s in (False, True)}
    for s in (False, True):
        predictor_results[pname][s].to_csv(
            ROOT / "research" / f"last_half_hour_test_{pname.lower()}_{'stop' if s else 'nostop'}.csv", index=False)

for s in (False, True):
    always_long[s].to_csv(ROOT / "research" / f"last_half_hour_test_always_long_{'stop' if s else 'nostop'}.csv", index=False)
    always_short[s].to_csv(ROOT / "research" / f"last_half_hour_test_always_short_{'stop' if s else 'nostop'}.csv", index=False)


def report_variant_set(label, variants):
    hdr(f"{label} - summary (all periods combined)")
    rows_out = []
    for vname, t in variants.items():
        m = metrics(t)
        rows_out.append(dict(Variant=vname, Trades=m["n"], Win_pct=m["win_rate"], PF=m["pf"],
                              Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"{label} - period split (2019-2022 vs 2023-2026)")
    rows_out = []
    for vname, t in variants.items():
        for p in ["2019-2022", "2023-2026"]:
            m = metrics(t[t["period"] == p])
            rows_out.append(dict(Variant=vname, Period=p, Trades=m["n"], Win_pct=m["win_rate"],
                                  PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"{label} - net PnL by year")
    year_table = {vname: t.groupby("year")["pnl"].sum() for vname, t in variants.items()}
    print(pd.DataFrame(year_table).to_string())


for pname in PREDICTORS:
    variants = {
        f"{pname}_MAIN_nostop": predictor_results[pname][False],
        f"{pname}_MAIN_stop0.25pct": predictor_results[pname][True],
        "ALWAYS_LONG_nostop": always_long[False],
        "ALWAYS_LONG_stop0.25pct": always_long[True],
        "ALWAYS_SHORT_nostop": always_short[False],
        "ALWAYS_SHORT_stop0.25pct": always_short[True],
    }
    report_variant_set(f"PART 2 - {PREDICTOR_LABELS[pname]}", variants)

# ============================================= PART 3 - RELATION TO FIRST HOUR MOMENTUM
hdr("PART 3 - PICKING THE BEST PREDICTOR (by no-stop MAIN variant's PF/net PnL)")
best_name, best_pf, best_net = None, -np.inf, None
for pname in PREDICTORS:
    m = metrics(predictor_results[pname][False])
    print(f"{pname}: PF={m['pf']:.4f}  Net_PnL={m['net']:,.2f}")
    if m["pf"] > best_pf:
        best_name, best_pf, best_net = pname, m["pf"], m["net"]
print(f"\nBest predictor by PF: {best_name} (PF={best_pf:.4f})")

best_trades = predictor_results[best_name][False].copy()

hdr(f"PART 3 - {best_name}: relation to First Hour Momentum (dashboard engine, final default settings)")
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
print(f"First Hour Momentum: {len(fhm_trades):,} legs")

fhm_dir_at_1530 = {}
for _, row in fhm_trades.iterrows():
    d = row["EntryTime"].normalize()
    cutoff = d + pd.Timedelta(hours=15, minutes=30)
    if row["EntryTime"] <= cutoff < row["ExitTime"]:
        fhm_dir_at_1530[d] = "LONG" if row["Size"] > 0 else "SHORT"

best_trades["fhm_dir"] = best_trades["date"].map(fhm_dir_at_1530)
best_trades["relation"] = np.where(best_trades["fhm_dir"].isna(), "NO_POSITION",
                                    np.where(best_trades["fhm_dir"] == best_trades["direction"],
                                             "SAME_DIRECTION", "OPPOSITE_DIRECTION"))

hdr(f"PART 3 - {best_name} trades split by FHM's own 15:30 position")
rows_out = []
for rel in ["SAME_DIRECTION", "OPPOSITE_DIRECTION", "NO_POSITION"]:
    sub = best_trades[best_trades["relation"] == rel]
    m = metrics(sub)
    rows_out.append(dict(Relation=rel, Trades=m["n"], PF=m["pf"], Net_PnL=m["net"]))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr(f"PART 3 - {best_name} daily PnL correlation with First Hour Momentum")
fhm_daily = fhm_trades.assign(date=fhm_trades["EntryTime"].dt.normalize()).groupby("date")["PnL"].sum()
best_daily = best_trades.groupby(best_trades["date"].dt.normalize())["pnl"].sum()
aligned = pd.concat([best_daily.rename("predictor"), fhm_daily.rename("fhm")], axis=1, join="inner")
corr = aligned["predictor"].corr(aligned["fhm"])
print(f"N overlapping days: {len(aligned)}   Correlation: {corr:.4f}")

print("\nAll per-variant trade CSVs saved to research/last_half_hour_test_*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
