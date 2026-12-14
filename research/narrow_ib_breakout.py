"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
On days with a narrow Initial Balance (first hour), trade the BREAKOUT of the IB instead of
the first-hour direction. Reuses research/us_open_structure.py's Study 1 definitions, the
FROZEN snapshot, the full-day filter and costs.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet (reused as-is,
never re-copied from the live cache). MNQ 1-minute, ET. MNQ = $2/point. Costs: commission
1.00/side, 2 ticks slippage/side (tick=0.25).

CONVENTIONS - reused verbatim from research/first_hour_test.py / research/us_open_structure.py:
  "FULL TRADING DAY" = exactly 390 consecutive 1-minute RTH bars, not a contract-roll date.
    Position 0 = 09:30 bar, 59 = 10:29 bar (end of IB), 60 = 10:30 bar, 389 = 15:59 bar.
  IB high/low = max High / min Low over positions 0-59. IB width% = (IB_high-IB_low)/Open[0]*100.
  Relative width = today's IB width% / the median IB width% of the trailing 20 days (shifted 1
    day, min_periods=10) - identical to Study 1.

NO-LOOKAHEAD NARROW/WIDE CLASSIFICATION (Study 1 used the WHOLE dataset's percentile
  boundaries, which is a lookahead - not reused here): for each day, the 40th and 60th
  percentile of relative width are computed from an EXPANDING window of all PRIOR days'
  relative-width values only (today excluded), requiring at least 60 valid prior observations
  before a day is classified at all. NARROW = today's relative width below that day's own
  causal 40th percentile. WIDE = above that day's own causal 60th percentile.

BREAKOUT TRADE: scan positions 60-389 for the first bar where High > IB_high or Low < IB_low.
  If a single bar improbably breaks both, LONG takes priority (rare, arbitrary tie-break).
  Entry fill: IB_high + 1 tick (long), or that bar's own Open if it gaps above that level
  (worse for the trader - same gap-aware convention as the add-on scripts); mirrored for short
  (IB_low - 1 tick, or the bar's Open if it gaps below). Only this FIRST break is traded - no
  reversal trade later in the day even if price later breaks the other side too.

STOPS (2 variants): "IB_OPPOSITE" = the other side of the IB itself (IB_low for longs, IB_high
  for shorts - no extra tick buffer). "IB_MID" = the midpoint (IB_high+IB_low)/2, for both
  directions.

EXITS (2 variants): "HOLD_1600" = Close[389] unless stopped. "TRAIL30" = the 30-min-bar
  trailing exit reused verbatim from research/first_hour_combo_test.py - the SAME fixed
  10:30-anchored 30-minute grid (11 blocks, positions 60-89, 90-119, ..., 360-389), armed once
  this trade's OWN entry-to-stop distance (R) is touched intrabar (checked from the entry bar
  itself), then from the block containing the trigger onward, exits at the close of the first
  block whose Close breaks beyond the PREVIOUS block's Low (long) / High (short). The active
  stop (whichever of the 2 variants above) stays the hard floor throughout, checked every bar.

3 DAY POPULATIONS compared, each run through all 4 stop x exit combos: NARROW (the main
  study), ALL days (unconditional), WIDE (quintiles 4-5 equivalent, via the same causal
  60th-percentile cut).

REPORTING: trades, win rate, PF, net PnL, max drawdown, avg PnL per trade - split by period
  (2019-2022 vs 2023-2026) and by year. Daily PnL correlation with First Hour Momentum
  (dashboard engine, read-only, final default settings, same costs) and the day-overlap count,
  for all 4 stop x exit combos on the NARROW population.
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
CLASSIFY_MIN_PERIODS = 60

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
                      rth_open=float(o[0]), ib_high=float(hi[0:60].max()), ib_low=float(lo[0:60].min())))
dates_dt = pd.to_datetime([r["date"] for r in days])
print(f"built {len(days):,} day records")

# ================================================================== RELATIVE WIDTH + CLASSIFY
hdr("RELATIVE WIDTH + NO-LOOKAHEAD NARROW/WIDE CLASSIFICATION")
ib_width_pct = np.array([(r["ib_high"] - r["ib_low"]) / r["rth_open"] * 100.0 for r in days])
rw_series = pd.Series(ib_width_pct, index=dates_dt)
median20 = rw_series.shift(1).rolling(NORMAL_LOOKBACK_DAYS, min_periods=NORMAL_MIN_PERIODS).median()
relative_width = (rw_series / median20)

rel_vals = relative_width.to_numpy()
is_narrow = np.zeros(len(days), dtype=bool)
is_wide = np.zeros(len(days), dtype=bool)
classified = np.zeros(len(days), dtype=bool)
for i in range(len(days)):
    prior = rel_vals[:i]
    prior = prior[~np.isnan(prior)]
    if len(prior) < CLASSIFY_MIN_PERIODS or np.isnan(rel_vals[i]):
        continue
    p40 = np.percentile(prior, 40)
    p60 = np.percentile(prior, 60)
    is_narrow[i] = rel_vals[i] < p40
    is_wide[i] = rel_vals[i] > p60
    classified[i] = True

print(f"classified days: {classified.sum():,} of {len(days):,}  "
      f"(narrow: {is_narrow.sum():,}, wide: {is_wide.sum():,})")

# ====================================================================== BREAKOUT TRADE PER DAY
hdr("FINDING THE FIRST IB BREAKOUT PER DAY")


def find_breakout(rec):
    hi, lo, o = rec["high_arr"], rec["low_arr"], rec["open_arr"]
    ib_high, ib_low = rec["ib_high"], rec["ib_low"]
    for k in range(60, 390):
        broke_high = hi[k] > ib_high
        broke_low = lo[k] < ib_low
        if broke_high:
            trigger = ib_high + TICK
            entry_raw = o[k] if o[k] > trigger else trigger
            return dict(direction="LONG", entry_pos=k, entry_raw=entry_raw)
        if broke_low:
            trigger = ib_low - TICK
            entry_raw = o[k] if o[k] < trigger else trigger
            return dict(direction="SHORT", entry_pos=k, entry_raw=entry_raw)
    return None


breakouts = [find_breakout(r) for r in days]
n_with_breakout = sum(b is not None for b in breakouts)
print(f"days with a breakout after 10:30: {n_with_breakout:,} of {len(days):,}")

# ============================================================================= STOP + EXIT SIMS
def sim_hold(rec, direction, entry_pos, entry_raw, stop_level):
    lo, hi, c = rec["low_arr"], rec["high_arr"], rec["close_arr"]
    for k in range(entry_pos, 390):
        if direction == "LONG":
            if lo[k] <= stop_level:
                return _finalize(direction, entry_raw, stop_level)
        else:
            if hi[k] >= stop_level:
                return _finalize(direction, entry_raw, stop_level)
    return _finalize(direction, entry_raw, c[389])


def sim_trail30(rec, direction, entry_pos, entry_raw, stop_level):
    lo, hi, c = rec["low_arr"], rec["high_arr"], rec["close_arr"]
    R = abs(entry_raw - stop_level)
    r_trigger = entry_raw + R if direction == "LONG" else entry_raw - R
    armed = False
    for k in range(entry_pos, 390):
        if direction == "LONG":
            if lo[k] <= stop_level:
                return _finalize(direction, entry_raw, stop_level)
        else:
            if hi[k] >= stop_level:
                return _finalize(direction, entry_raw, stop_level)
        if not armed:
            if direction == "LONG" and hi[k] >= r_trigger:
                armed = True
            elif direction == "SHORT" and lo[k] <= r_trigger:
                armed = True
        if (k - 60) % 30 == 29:
            block_idx = (k - 60) // 30
            if armed and block_idx >= 1:
                prev_start, prev_end = 60 + 30 * (block_idx - 1), 60 + 30 * block_idx
                prev_low, prev_high = lo[prev_start:prev_end].min(), hi[prev_start:prev_end].max()
                if direction == "LONG" and c[k] < prev_low:
                    return _finalize(direction, entry_raw, c[k])
                if direction == "SHORT" and c[k] > prev_high:
                    return _finalize(direction, entry_raw, c[k])
    return _finalize(direction, entry_raw, c[389])


STOP_VARIANTS = ["IB_OPPOSITE", "IB_MID"]
EXIT_VARIANTS = ["HOLD_1600", "TRAIL30"]


def stop_level_for(rec, direction, variant):
    if variant == "IB_OPPOSITE":
        return rec["ib_low"] if direction == "LONG" else rec["ib_high"]
    return (rec["ib_high"] + rec["ib_low"]) / 2.0


def run_population(pop_name, day_mask):
    pop_results = {}
    for stop_v in STOP_VARIANTS:
        for exit_v in EXIT_VARIANTS:
            rows = []
            for i, rec in enumerate(days):
                if not day_mask[i] or breakouts[i] is None:
                    continue
                b = breakouts[i]
                stop_level = stop_level_for(rec, b["direction"], stop_v)
                if exit_v == "HOLD_1600":
                    pnl = sim_hold(rec, b["direction"], b["entry_pos"], b["entry_raw"], stop_level)
                else:
                    pnl = sim_trail30(rec, b["direction"], b["entry_pos"], b["entry_raw"], stop_level)
                rows.append(dict(date=rec["date"], pnl=pnl, direction=b["direction"]))
            t = pd.DataFrame(rows)
            t["date"] = pd.to_datetime(t["date"])
            t["period"] = t["date"].apply(assign_period)
            t["year"] = t["date"].dt.year
            pop_results[f"{stop_v}+{exit_v}"] = t
            t.to_csv(ROOT / "research" / f"narrow_ib_breakout_{pop_name.lower()}_{stop_v.lower()}_{exit_v.lower()}.csv",
                      index=False)
    return pop_results


all_mask = np.ones(len(days), dtype=bool)
populations = {"NARROW": is_narrow, "ALL": all_mask, "WIDE": is_wide}
results = {pname: run_population(pname, mask) for pname, mask in populations.items()}

# =================================================================================== REPORT
for pname, variants in results.items():
    hdr(f"POPULATION: {pname} - summary (all periods combined)")
    rows_out = []
    for vname, t in variants.items():
        m = metrics(t)
        rows_out.append(dict(Variant=vname, Trades=m["n"], Win_pct=m["win_rate"], PF=m["pf"],
                              Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"POPULATION: {pname} - period split (2019-2022 vs 2023-2026)")
    rows_out = []
    for vname, t in variants.items():
        for p in ["2019-2022", "2023-2026"]:
            m = metrics(t[t["period"] == p])
            rows_out.append(dict(Variant=vname, Period=p, Trades=m["n"], Win_pct=m["win_rate"],
                                  PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"POPULATION: {pname} - net PnL by year")
    year_table = {vname: t.groupby("year")["pnl"].sum() for vname, t in variants.items()}
    print(pd.DataFrame(year_table).to_string())

# =============================================================== CORRELATION WITH FHM (NARROW)
hdr("CORRELATION WITH FIRST HOUR MOMENTUM (dashboard engine, final default settings) - NARROW population")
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
fhm_daily = fhm_trades.assign(date=fhm_trades["EntryTime"].dt.normalize()).groupby("date")["PnL"].sum()
print(f"First Hour Momentum: {len(fhm_trades):,} legs, daily series over {len(fhm_daily):,} trading days")

rows_out = []
for vname, t in results["NARROW"].items():
    t_daily = t.groupby(t["date"].dt.normalize())["pnl"].sum()
    aligned = pd.concat([t_daily.rename("narrow"), fhm_daily.rename("fhm")], axis=1, join="inner")
    corr = aligned["narrow"].corr(aligned["fhm"])
    rows_out.append(dict(Variant=vname, N_Overlapping_Days=len(aligned), Correlation=corr))
print(pd.DataFrame(rows_out).to_string(index=False))

print("\nAll per-variant trade CSVs saved to research/narrow_ib_breakout_*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
