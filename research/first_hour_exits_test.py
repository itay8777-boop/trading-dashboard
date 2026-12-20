"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Studies exit management for the first-hour-momentum BASE trade (no add-on here): how much of
each trade's favorable move gets given back by holding to 16:00 (Part 1), and whether six
alternative exit rules do better (Part 2).

DATA: the SAME FROZEN SNAPSHOT as research/first_hour_addon_test.py
  (research/_mnq_1m_snapshot_first_hour_addon.parquet) - reused as-is, NOT re-copied from the
  live cache (this script never touches data_cache/ or dashboard.data.load_full_history - see
  the investigation earlier this session on why the live cache can't be trusted to stay fixed).
  MNQ 1-minute, ET. MNQ = $2/point. Costs: commission 0.25/side, 2 ticks slippage/side
  (tick=0.25) - identical to first_hour_test.py / first_hour_addon_test.py.

CONVENTIONS (restated, not imported - self-contained like every research script here):
  "FULL TRADING DAY" = exactly 390 consecutive 1-minute RTH (09:30-15:59 ET) bars, not a
    contract-roll date. Bars labeled by START time: local position 0 = 09:30 bar, 60 = 10:30
    bar, 389 = 15:59 bar (its Close = "16:00 close"). "first-hour low/high" = min Low / max
    High over local positions 0-59.
  CLASSIFICATION: first hour UP (price_1030 > rth_open) -> BASE = long. DOWN -> BASE = short.
    Flat (tie) -> no trade.
  BASE ENTRY: price_1030 (10:30 bar's open). BASE STOP: first-hour low - 1 tick (long) /
    first-hour high + 1 tick (short) - the SAME R-defining stop used throughout Part 2 as the
    ever-present hard floor, unless a rule explicitly replaces it (breakeven, % trailing).
  R = abs(entry_raw - stop_level), in raw points (no slippage/commission - R, MFE and giveback
    are price-path concepts; costs only enter Part 2's $ PnL, applied the usual uniform way:
    slippage worse-for-the-trader on entry/exit, commission 0.25/side).

BAR-UPDATE CONVENTION (generalizes "same bar touches stop and target -> stop wins" to every
  exit rule below): each bar is checked against the stop/target level that was already in
  effect AT THE START of that bar. Any update a bar's own favorable move triggers (breakeven
  activation, a partial fill, a trailing-stop advance) takes effect starting the NEXT bar, not
  retroactively within the bar that triggered it. A profit target/partial fill uses the same
  gap-aware convention as the add-on entries in first_hour_addon_test.py: filled at the trigger
  level, or at the bar's open if the bar gaps through it more favorably.

PART 1 - DIAGNOSTIC: for each BASE trade (exactly as it holds today - to 16:00 unless stopped),
  MFE = the best favorable intrabar excursion from entry within [entry bar, actual exit bar]
  (max High - entry for longs, entry - min Low for shorts), and the bar-time it happened.
  Final result = actual exit - entry (signed). Giveback = MFE - final result (>=0 always).

PART 2 - EXITS (6 families, 10 variants total; each still exits at 16:00 at the latest; the
  original R-stop is checked every single 1-minute bar as the hard floor in every variant
  except where a rule explicitly replaces it - breakeven, % trailing):
  1. Hold to 16:00 (baseline, = today's engine, no add-on).
  2. Breakeven after +1R / +1.5R: stop -> entry once touched (replaces the R-stop from then on).
  3. Partial 50% at +1R / +2R (gap-aware fill), remainder keeps the ORIGINAL R-stop, holds to
     16:00.
  4. % trailing (0.3% / 0.5% / 1.0%) off the running best price, armed only after +1R (before
     that, the ORIGINAL R-stop is the only stop; once armed, the trailing level REPLACES it).
  5. 30-min-bar trailing: 11 non-overlapping 30-minute blocks from 10:30 (330 minutes exactly).
     The ORIGINAL R-stop stays live at 1-minute granularity throughout. Once armed (+1R touched
     intrabar), from the block containing the trigger onward, exit at the close of the first
     block whose Close breaks beyond the PREVIOUS block's Low (long) / High (short).
  6. Time exit at 14:00 / 15:00: same as baseline but the holding window is capped at that
     bar's close instead of 15:59 (the ORIGINAL R-stop still checked every bar up to the cutoff).
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 0.25

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"

slip = SLIPPAGE_TICKS * TICK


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
    raise SystemExit(
        f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first to create it "
        f"(this script reuses that exact frozen snapshot, it does not create its own).")
df = pd.read_parquet(SNAPSHOT)
print(f"Using frozen snapshot: {SNAPSHOT}")
print(f"Snapshot bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

# ============================================================================= BUILD DAILY FRAME
hdr("BUILD DAILY RTH FRAME")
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
                      rth_open=float(o[0]), price_1030=float(o[60]), rth_close=float(c[-1]),
                      first_hour_low=float(lo[0:60].min()), first_hour_high=float(hi[0:60].max())))
print(f"built {len(days):,} day records")

# classify direction once per day; build the base-trade record list (skips flat days)
base_trades = []
for rec in days:
    if rec["price_1030"] > rec["rth_open"]:
        direction = "LONG"
    elif rec["price_1030"] < rec["rth_open"]:
        direction = "SHORT"
    else:
        continue
    entry_raw = rec["price_1030"]
    if direction == "LONG":
        stop_level = rec["first_hour_low"] - TICK
        R = entry_raw - stop_level
    else:
        stop_level = rec["first_hour_high"] + TICK
        R = stop_level - entry_raw
    base_trades.append(dict(rec=rec, direction=direction, entry_raw=entry_raw,
                             stop_level=stop_level, R=R))
print(f"base trades (non-flat days): {len(base_trades):,}")


# ============================================================================ PART 1: DIAGNOSTIC
def local_k_to_time_bucket(k):
    """local position k (60-389) -> ET clock time -> one of the 4 reporting buckets."""
    minute = 9 * 60 + 30 + k  # minutes since midnight
    if minute < 12 * 60:
        return "10:30-12:00"
    if minute < 14 * 60:
        return "12:00-14:00"
    if minute < 15 * 60:
        return "14:00-15:00"
    return "15:00-16:00"


LOCAL_1500 = 330  # 09:30 + 330 min = 15:00


def diagnose(bt):
    rec, direction, entry_raw, stop_level, R = (bt["rec"], bt["direction"], bt["entry_raw"],
                                                  bt["stop_level"], bt["R"])
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]

    # actual exit, exactly like today's baseline (hard R-stop, else hold to 16:00)
    exit_bar, exit_raw = None, None
    for k in range(60, 390):
        if direction == "LONG":
            if lo[k] <= stop_level:
                exit_bar, exit_raw = k, stop_level
                break
        else:
            if hi[k] >= stop_level:
                exit_bar, exit_raw = k, stop_level
                break
    if exit_bar is None:
        exit_bar, exit_raw = 389, c[389]

    seg = slice(60, exit_bar + 1)
    if direction == "LONG":
        mfe_window = hi[seg]
        mfe_pts = float(mfe_window.max() - entry_raw)
        mfe_local_k = 60 + int(np.argmax(mfe_window))
        final_result = exit_raw - entry_raw
    else:
        mfe_window = lo[seg]
        mfe_pts = float(entry_raw - mfe_window.min())
        mfe_local_k = 60 + int(np.argmin(mfe_window))
        final_result = entry_raw - exit_raw

    giveback_pts = mfe_pts - final_result

    last_hour_move = None
    if exit_bar >= LOCAL_1500:
        close_1500 = c[LOCAL_1500]
        if direction == "LONG":
            last_hour_move = exit_raw - close_1500
        else:
            last_hour_move = close_1500 - exit_raw

    return dict(date=rec["date"], direction=direction, R=R, mfe_pts=mfe_pts,
                mfe_r=(mfe_pts / R if R > 0 else np.nan), mfe_time_bucket=local_k_to_time_bucket(mfe_local_k),
                giveback_pts=giveback_pts, giveback_r=(giveback_pts / R if R > 0 else np.nan),
                final_result_pts=final_result, last_hour_move=last_hour_move)


hdr("PART 1 - DIAGNOSTIC (hold to 16:00, as now)")
diag_rows = [diagnose(bt) for bt in base_trades]
diag = pd.DataFrame(diag_rows)
diag["date"] = pd.to_datetime(diag["date"])
diag["period"] = diag["date"].apply(assign_period)
diag.to_csv(ROOT / "research" / "first_hour_exits_test_diagnostic.csv", index=False)

print(f"n = {len(diag):,} base trades (R<=0 excluded from R-ratio stats: "
      f"{(diag['R'] <= 0).sum()})")
valid_r = diag[diag["R"] > 0]

summary = pd.DataFrame([
    dict(Metric="MFE (points)", Median=diag["mfe_pts"].median(), P75=diag["mfe_pts"].quantile(0.75)),
    dict(Metric="MFE (R)", Median=valid_r["mfe_r"].median(), P75=valid_r["mfe_r"].quantile(0.75)),
    dict(Metric="Giveback (points)", Median=diag["giveback_pts"].median(), P75=diag["giveback_pts"].quantile(0.75)),
    dict(Metric="Giveback (R)", Median=valid_r["giveback_r"].median(), P75=valid_r["giveback_r"].quantile(0.75)),
])
print(summary.to_string(index=False))

hdr("PART 1 - MFE time-of-day distribution")
bucket_order = ["10:30-12:00", "12:00-14:00", "14:00-15:00", "15:00-16:00"]
dist = diag["mfe_time_bucket"].value_counts().reindex(bucket_order).fillna(0).astype(int)
dist_pct = (100 * dist / len(diag)).round(2)
print(pd.DataFrame({"Count": dist, "Pct": dist_pct}).to_string())

hdr("PART 1 - average last-hour move (15:00 close -> actual exit, in the trade's favorable direction)")
lh = diag["last_hour_move"].dropna()
print(f"n (trades still open at 15:00) = {len(lh):,} of {len(diag):,}")
print(f"average last-hour move: {lh.mean():,.4f} points   median: {lh.median():,.4f} points")


# =========================================================================== PART 2: EXIT RULES
def _finalize(direction, entry_raw, exit_raw):
    if direction == "LONG":
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return pnl


def _finalize_leg(direction, entry_raw, exit_raw, leg_size):
    """Same as _finalize but scaled to a fractional leg size (for partial exits) - commission
    scales with leg_size, slippage (a price offset) does not."""
    if direction == "LONG":
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        pnl = (exit_fill - entry_fill) * leg_size * MULTIPLIER - 2 * COMMISSION_PER_SIDE * leg_size
    else:
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        pnl = (entry_fill - exit_fill) * leg_size * MULTIPLIER - 2 * COMMISSION_PER_SIDE * leg_size
    return pnl


def sim_baseline(bt):
    rec, direction, entry_raw, stop_level = bt["rec"], bt["direction"], bt["entry_raw"], bt["stop_level"]
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    for k in range(60, 390):
        if direction == "LONG":
            if lo[k] <= stop_level:
                return _finalize(direction, entry_raw, stop_level)
        else:
            if hi[k] >= stop_level:
                return _finalize(direction, entry_raw, stop_level)
    return _finalize(direction, entry_raw, c[389])


def sim_breakeven(bt, be_r):
    rec, direction, entry_raw, stop_level, R = (bt["rec"], bt["direction"], bt["entry_raw"],
                                                  bt["stop_level"], bt["R"])
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    current_stop = stop_level
    activated = False
    be_trigger = entry_raw + be_r * R if direction == "LONG" else entry_raw - be_r * R
    for k in range(60, 390):
        if direction == "LONG":
            if lo[k] <= current_stop:
                return _finalize(direction, entry_raw, current_stop)
        else:
            if hi[k] >= current_stop:
                return _finalize(direction, entry_raw, current_stop)
        if not activated:
            if (direction == "LONG" and hi[k] >= be_trigger) or (direction == "SHORT" and lo[k] <= be_trigger):
                activated = True
                current_stop = entry_raw  # takes effect starting next bar
    return _finalize(direction, entry_raw, c[389])


def sim_partial(bt, target_r):
    rec, direction, entry_raw, stop_level, R = (bt["rec"], bt["direction"], bt["entry_raw"],
                                                  bt["stop_level"], bt["R"])
    hi, lo, c, o = rec["high_arr"], rec["low_arr"], rec["close_arr"], rec["open_arr"]
    target_level = entry_raw + target_r * R if direction == "LONG" else entry_raw - target_r * R
    partial_taken = False
    partial_pnl = 0.0
    for k in range(60, 390):
        if direction == "LONG":
            if lo[k] <= stop_level:
                rest_pnl = _finalize_leg(direction, entry_raw, stop_level, 0.5)
                return (partial_pnl if partial_taken else _finalize_leg(direction, entry_raw, stop_level, 0.5)) + rest_pnl
        else:
            if hi[k] >= stop_level:
                rest_pnl = _finalize_leg(direction, entry_raw, stop_level, 0.5)
                return (partial_pnl if partial_taken else _finalize_leg(direction, entry_raw, stop_level, 0.5)) + rest_pnl
        if not partial_taken:
            if direction == "LONG" and hi[k] >= target_level:
                fill = o[k] if o[k] > target_level else target_level
                partial_pnl = _finalize_leg(direction, entry_raw, fill, 0.5)
                partial_taken = True
            elif direction == "SHORT" and lo[k] <= target_level:
                fill = o[k] if o[k] < target_level else target_level
                partial_pnl = _finalize_leg(direction, entry_raw, fill, 0.5)
                partial_taken = True
    rest_pnl = _finalize_leg(direction, entry_raw, c[389], 0.5)
    if not partial_taken:
        partial_pnl = _finalize_leg(direction, entry_raw, c[389], 0.5)
    return partial_pnl + rest_pnl


def sim_pct_trailing(bt, pct):
    rec, direction, entry_raw, stop_level, R = (bt["rec"], bt["direction"], bt["entry_raw"],
                                                  bt["stop_level"], bt["R"])
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    current_stop = stop_level
    armed = False
    best_price = None
    r_trigger = entry_raw + R if direction == "LONG" else entry_raw - R
    for k in range(60, 390):
        if direction == "LONG":
            if lo[k] <= current_stop:
                return _finalize(direction, entry_raw, current_stop)
        else:
            if hi[k] >= current_stop:
                return _finalize(direction, entry_raw, current_stop)

        if not armed:
            if direction == "LONG" and hi[k] >= r_trigger:
                armed = True
                best_price = hi[k]
                current_stop = best_price * (1 - pct / 100.0)
            elif direction == "SHORT" and lo[k] <= r_trigger:
                armed = True
                best_price = lo[k]
                current_stop = best_price * (1 + pct / 100.0)
        else:
            if direction == "LONG":
                best_price = max(best_price, hi[k])
                current_stop = best_price * (1 - pct / 100.0)
            else:
                best_price = min(best_price, lo[k])
                current_stop = best_price * (1 + pct / 100.0)
    return _finalize(direction, entry_raw, c[389])


def sim_bar30_trailing(bt):
    rec, direction, entry_raw, stop_level, R = (bt["rec"], bt["direction"], bt["entry_raw"],
                                                  bt["stop_level"], bt["R"])
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    r_trigger = entry_raw + R if direction == "LONG" else entry_raw - R
    armed = False
    block_low, block_high = None, None
    prev_block_low, prev_block_high = None, None
    block_idx = -1
    for k in range(60, 390):
        if lo[k] <= stop_level if direction == "LONG" else hi[k] >= stop_level:
            return _finalize(direction, entry_raw, stop_level)

        if not armed:
            if direction == "LONG" and hi[k] >= r_trigger:
                armed = True
            elif direction == "SHORT" and lo[k] <= r_trigger:
                armed = True

        cur_block_idx = (k - 60) // 30
        if cur_block_idx != block_idx:
            # new block starting - roll the previous block's stats, reset running stats
            if block_idx >= 0:
                prev_block_low, prev_block_high = block_low, block_high
            block_idx = cur_block_idx
            block_low, block_high = lo[k], hi[k]
        else:
            block_low, block_high = min(block_low, lo[k]), max(block_high, hi[k])

        is_block_close = ((k - 60) % 30) == 29
        if is_block_close and armed and prev_block_low is not None:
            if direction == "LONG" and c[k] < prev_block_low:
                return _finalize(direction, entry_raw, c[k])
            if direction == "SHORT" and c[k] > prev_block_high:
                return _finalize(direction, entry_raw, c[k])
    return _finalize(direction, entry_raw, c[389])


def sim_time_exit(bt, cutoff_k):
    rec, direction, entry_raw, stop_level = bt["rec"], bt["direction"], bt["entry_raw"], bt["stop_level"]
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    for k in range(60, cutoff_k + 1):
        if direction == "LONG":
            if lo[k] <= stop_level:
                return _finalize(direction, entry_raw, stop_level)
        else:
            if hi[k] >= stop_level:
                return _finalize(direction, entry_raw, stop_level)
    return _finalize(direction, entry_raw, c[cutoff_k])


CONFIGS = [
    ("1. Hold to 16:00 (baseline)", lambda bt: sim_baseline(bt)),
    ("2a. Breakeven @ +1R", lambda bt: sim_breakeven(bt, 1.0)),
    ("2b. Breakeven @ +1.5R", lambda bt: sim_breakeven(bt, 1.5)),
    ("3a. Partial 50% @ +1R", lambda bt: sim_partial(bt, 1.0)),
    ("3b. Partial 50% @ +2R", lambda bt: sim_partial(bt, 2.0)),
    ("4a. % trailing 0.3% (after +1R)", lambda bt: sim_pct_trailing(bt, 0.3)),
    ("4b. % trailing 0.5% (after +1R)", lambda bt: sim_pct_trailing(bt, 0.5)),
    ("4c. % trailing 1.0% (after +1R)", lambda bt: sim_pct_trailing(bt, 1.0)),
    ("5. 30-min bar trailing (after +1R)", lambda bt: sim_bar30_trailing(bt)),
    ("6a. Time exit @ 14:00", lambda bt: sim_time_exit(bt, 270)),
    ("6b. Time exit @ 15:00", lambda bt: sim_time_exit(bt, 330)),
]


def metrics(sub):
    if len(sub) == 0:
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, max_dd=0.0,
                    avg_win=float("nan"), avg_loss=float("nan"))
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] < 0]
    gw, gl = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub["pnl"].sum(),
                max_dd=dd if pd.notna(dd) else 0.0,
                avg_win=wins["pnl"].mean() if len(wins) else float("nan"),
                avg_loss=losses["pnl"].mean() if len(losses) else float("nan"))


hdr("PART 2 - EXIT RULES")
all_results = {}
for label, fn in CONFIGS:
    rows = []
    for bt in base_trades:
        pnl = fn(bt)
        rows.append(dict(date=bt["rec"]["date"], direction=bt["direction"], pnl=pnl))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    all_results[label] = t
    safe_name = (label.split(".")[0] + "_" + label.split(".", 1)[1].strip()).replace(" ", "_") \
        .replace("%", "pct").replace("(", "").replace(")", "").replace("+", "").replace(":", "")
    t.to_csv(ROOT / "research" / f"first_hour_exits_test_{safe_name}.csv", index=False)

hdr("PART 2 - Summary (all periods combined)")
rows_out = []
for label, _ in CONFIGS:
    m = metrics(all_results[label])
    rows_out.append(dict(Exit=label, Trades=m["n"], Win_pct=m["win_rate"], PF=m["pf"],
                          Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_Win=m["avg_win"],
                          Avg_Loss=m["avg_loss"]))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("PART 2 - Period split (2019-2022 vs 2023-2026)")
rows_out = []
for label, _ in CONFIGS:
    t = all_results[label]
    for p in ["2019-2022", "2023-2026"]:
        m = metrics(t[t["period"] == p])
        rows_out.append(dict(Exit=label, Period=p, Trades=m["n"], Win_pct=m["win_rate"],
                              PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"],
                              Avg_Win=m["avg_win"], Avg_Loss=m["avg_loss"]))
print(pd.DataFrame(rows_out).to_string(index=False))

print("\nAll CSVs saved to research/first_hour_exits_test_*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
