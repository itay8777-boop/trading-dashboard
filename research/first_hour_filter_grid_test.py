"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Grid-searches two day-level filters on top of research/first_hour_robustness_test.py's Config 4
with 30-min trailing (base + add-on, own stop 0.5%, both legs on 30-min bar trailing armed
after their own +1R, long+short, day 0 skipped):
  MAX_R_PCT: skip the day (base AND add-on) if the base's stop distance R exceeds X% of entry.
  MIN_FH_PCT: skip the day (base AND add-on) if abs(first-hour move %) is below Y%.
A day is skipped if EITHER filter excludes it. 5x5 = 25 combinations (X in {0.9, 1.0, 1.1, 1.25,
none}, Y in {0.08, 0.10, 0.125, 0.15, none}).

DATA: the SAME FROZEN SNAPSHOT as the rest of the first_hour_* research family
  (research/_mnq_1m_snapshot_first_hour_addon.parquet) - reused as-is. MNQ 1-minute, ET.
  MNQ = $2/point. Costs: commission 0.25/side, 2 ticks slippage/side (tick=0.25).

CONVENTIONS - restated, self-contained (not imported), identical to first_hour_robustness_test.py:
  Day 0 skipped (no previous day for YH/YL). BASE: long on first-hour UP days, short on DOWN
  days, entry at 10:30 open, stop = first-hour low - 1 tick (long) / high + 1 tick (short).
  R_base = abs(entry - stop). ADD-ON (own stop 0.5%): at most one per day, same size as the
  base, eligibility/trigger-bar search as in first_hour_addon_test.py, bounded by the base's
  *fixed*-stop "still open" window. Both legs exit via the 30-min bar trailing (fixed grid from
  10:30, armed after each leg's own +1R, own hard stop as the floor throughout).

REPORTING: "legs" = total legs (base + add-on). PF per leg. Net PnL / max drawdown / largest
  single-day loss on the DAILY aggregated PnL. The two headline pivot tables (PF, Net PnL) are
  for the full period; the flat CSV carries every metric plus the 2019-2022/2023-2026 split.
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
ADD_STOP_PCT = 0.5
BAR_SIZE = 30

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


def _finalize(direction, entry_raw, exit_raw):
    if direction == "LONG":
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return pnl


hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df = pd.read_parquet(SNAPSHOT)
print(f"Using frozen snapshot: {SNAPSHOT}")
print(f"Snapshot bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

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
                      first_hour_low=float(lo[0:60].min()), first_hour_high=float(hi[0:60].max()),
                      day_high=float(hi.max()), day_low=float(lo.min())))
print(f"built {len(days):,} day records")


def sim_bar_trail_exit(rec, direction, entry_raw, hard_stop, R, entry_local, bar_size):
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    r_trigger = entry_raw + R if direction == "LONG" else entry_raw - R
    armed = False
    for k in range(entry_local, 390):
        if direction == "LONG":
            if lo[k] <= hard_stop:
                return _finalize(direction, entry_raw, hard_stop)
        else:
            if hi[k] >= hard_stop:
                return _finalize(direction, entry_raw, hard_stop)
        if not armed:
            if direction == "LONG" and hi[k] >= r_trigger:
                armed = True
            elif direction == "SHORT" and lo[k] <= r_trigger:
                armed = True
        if (k - 60 + 1) % bar_size == 0:
            block_idx = (k - 60 + 1) // bar_size - 1
            if armed and block_idx >= 1:
                prev_start = 60 + (block_idx - 1) * bar_size
                prev_end = 60 + block_idx * bar_size
                prev_low = lo[prev_start:prev_end].min()
                prev_high = hi[prev_start:prev_end].max()
                if direction == "LONG" and c[k] < prev_low:
                    return _finalize(direction, entry_raw, c[k])
                if direction == "SHORT" and c[k] > prev_high:
                    return _finalize(direction, entry_raw, c[k])
    return _finalize(direction, entry_raw, c[389])


def find_addon_trigger(rec, prev, base_direction, base_stop_level, base_stopped_bar):
    limit_local = base_stopped_bar if base_stopped_bar is not None else 390
    if limit_local <= 61:
        return None
    rth_open, abs_hi, abs_lo, abs_o = rec["rth_open"], rec["high_arr"], rec["low_arr"], rec["open_arr"]
    if base_direction == "LONG":
        yh = prev["day_high"]
        if rth_open > yh or (abs_hi[0:60] > yh).any():
            return None
        for k in range(61, limit_local):
            if abs_hi[k] > yh:
                trigger_level = yh + TICK
                bar_open = abs_o[k]
                entry_raw = bar_open if bar_open > trigger_level else trigger_level
                return dict(entry_bar=k, entry_raw=entry_raw)
        return None
    else:
        yl = prev["day_low"]
        if rth_open < yl or (abs_lo[0:60] < yl).any():
            return None
        for k in range(61, limit_local):
            if abs_lo[k] < yl:
                trigger_level = yl - TICK
                bar_open = abs_o[k]
                entry_raw = bar_open if bar_open < trigger_level else trigger_level
                return dict(entry_bar=k, entry_raw=entry_raw)
        return None


hdr("BUILDING BASE + ADD-ON TRADE METADATA (day 0 skipped)")
sorted_dates = sorted(d["date"] for d in days)
date_to_rec = {d["date"]: d for d in days}

meta = []
for i in range(1, len(sorted_dates)):
    rec = date_to_rec[sorted_dates[i]]
    prev = date_to_rec[sorted_dates[i - 1]]

    if rec["price_1030"] > rec["rth_open"]:
        direction = "LONG"
        base_stop = rec["first_hour_low"] - TICK
        R_base = rec["price_1030"] - base_stop
    elif rec["price_1030"] < rec["rth_open"]:
        direction = "SHORT"
        base_stop = rec["first_hour_high"] + TICK
        R_base = base_stop - rec["price_1030"]
    else:
        continue
    entry_raw = rec["price_1030"]
    move_pct = abs((entry_raw - rec["rth_open"]) / rec["rth_open"] * 100.0)

    base_fixed_stopped_bar = None
    for k in range(60, 390):
        if direction == "LONG" and rec["low_arr"][k] <= base_stop:
            base_fixed_stopped_bar = k
            break
        if direction == "SHORT" and rec["high_arr"][k] >= base_stop:
            base_fixed_stopped_bar = k
            break

    trig = find_addon_trigger(rec, prev, direction, base_stop, base_fixed_stopped_bar)
    base_pnl = sim_bar_trail_exit(rec, direction, entry_raw, base_stop, R_base, 60, BAR_SIZE)
    addon_pnl, legs = 0.0, 1
    if trig is not None:
        addon_entry_raw = trig["entry_raw"]
        addon_entry_local = trig["entry_bar"]
        if direction == "LONG":
            addon_stop = addon_entry_raw * (1 - ADD_STOP_PCT / 100.0)
        else:
            addon_stop = addon_entry_raw * (1 + ADD_STOP_PCT / 100.0)
        R_addon = abs(addon_entry_raw - addon_stop)
        addon_pnl = sim_bar_trail_exit(rec, direction, addon_entry_raw, addon_stop, R_addon,
                                        addon_entry_local, BAR_SIZE)
        legs = 2

    meta.append(dict(date=rec["date"], period=assign_period(rec["date"]),
                      R_base_pct=R_base / entry_raw * 100.0, move_pct=move_pct,
                      pnl=base_pnl + addon_pnl, legs=legs))

meta_df = pd.DataFrame(meta)
print(f"trade-days: {len(meta_df):,}")


def metrics(sub):
    if len(sub) == 0:
        return dict(days=0, legs=0, pf=float("nan"), net=0.0, max_dd=0.0, largest_day_loss=0.0)
    total_legs = int(sub["legs"].sum())
    wins = sub.loc[sub["pnl"] > 0, "pnl"].sum()
    losses = -sub.loc[sub["pnl"] < 0, "pnl"].sum()
    pf = wins / losses if losses > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(days=len(sub), legs=total_legs, pf=pf, net=sub["pnl"].sum(),
                max_dd=dd if pd.notna(dd) else 0.0, largest_day_loss=sub["pnl"].min())


MAX_R_PCT_VALUES = [0.9, 1.0, 1.1, 1.25, None]
MIN_FH_PCT_VALUES = [0.08, 0.10, 0.125, 0.15, None]


def label(v, suffix="%"):
    return "none" if v is None else f"{v}{suffix}"


hdr("RUNNING THE 5x5 GRID")
flat_rows = []
pf_grid = pd.DataFrame(index=[label(x) for x in MAX_R_PCT_VALUES],
                        columns=[label(y) for y in MIN_FH_PCT_VALUES], dtype=float)
net_grid = pd.DataFrame(index=[label(x) for x in MAX_R_PCT_VALUES],
                         columns=[label(y) for y in MIN_FH_PCT_VALUES], dtype=float)

for X in MAX_R_PCT_VALUES:
    for Y in MIN_FH_PCT_VALUES:
        mask = pd.Series(True, index=meta_df.index)
        if X is not None:
            mask &= meta_df["R_base_pct"] <= X
        if Y is not None:
            mask &= meta_df["move_pct"] >= Y
        sub = meta_df[mask]
        m = metrics(sub)
        pf_grid.loc[label(X), label(Y)] = m["pf"]
        net_grid.loc[label(X), label(Y)] = m["net"]

        row = dict(MAX_R_PCT=label(X), MIN_FH_PCT=label(Y), Days=m["days"], Legs=m["legs"],
                   PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"],
                   Largest_Day_Loss=m["largest_day_loss"])
        for p in ["2019-2022", "2023-2026"]:
            mp = metrics(sub[sub["period"] == p])
            row[f"Days_{p}"] = mp["days"]
            row[f"Legs_{p}"] = mp["legs"]
            row[f"PF_{p}"] = mp["pf"]
            row[f"Net_PnL_{p}"] = mp["net"]
            row[f"Max_DD_{p}"] = mp["max_dd"]
            row[f"Largest_Day_Loss_{p}"] = mp["largest_day_loss"]
        flat_rows.append(row)

flat_df = pd.DataFrame(flat_rows)
flat_df.to_csv(ROOT / "research" / "first_hour_filter_grid_test_full.csv", index=False)

hdr("PF GRID (rows = MAX_R_PCT, columns = MIN_FH_PCT) - full period")
print(pf_grid.to_string())

hdr("NET PnL GRID (rows = MAX_R_PCT, columns = MIN_FH_PCT) - full period")
print(net_grid.to_string())

hdr("DAYS TRADED GRID (for reference - how much data remains per cell)")
days_grid = pd.DataFrame(index=[label(x) for x in MAX_R_PCT_VALUES],
                          columns=[label(y) for y in MIN_FH_PCT_VALUES], dtype=int)
for X in MAX_R_PCT_VALUES:
    for Y in MIN_FH_PCT_VALUES:
        mask = pd.Series(True, index=meta_df.index)
        if X is not None:
            mask &= meta_df["R_base_pct"] <= X
        if Y is not None:
            mask &= meta_df["move_pct"] >= Y
        days_grid.loc[label(X), label(Y)] = int(mask.sum())
print(days_grid.to_string())

print("\nFull flat table (days/legs/PF/net/maxDD/largest-loss + period split) saved to "
      "research/first_hour_filter_grid_test_full.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
