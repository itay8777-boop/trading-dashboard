"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Combines the add-on (research/first_hour_addon_test.py) and the 30-min-bar-trailing exit
(research/first_hour_exits_test.py, the best performer there) into 4 configs, to see whether
the two improvements stack.

DATA: the SAME FROZEN SNAPSHOT as both prior scripts
  (research/_mnq_1m_snapshot_first_hour_addon.parquet) - reused as-is, never re-copied from the
  live cache. MNQ 1-minute, ET. MNQ = $2/point. Costs: commission 0.25/side, 2 ticks
  slippage/side (tick=0.25) - identical to the whole first_hour_* research family.

CONVENTIONS - restated, self-contained (not imported) like every research script here:
  "FULL TRADING DAY" = exactly 390 consecutive 1-minute RTH (09:30-15:59 ET) bars, not a
    contract-roll date. Local position 60 = 10:30 bar, 389 = 15:59 bar.
  BASE: long on first-hour UP days, short on DOWN days, entry at the 10:30 open, stop =
    first-hour low - 1 tick (long) / high + 1 tick (short). R_base = abs(entry - stop).
  ADD-ON (own stop 0.5% only, no shared-stop variant in this script): at most one per day,
    same size as the base. Eligibility and trigger-bar search are EXACTLY as in
    first_hour_addon_test.py - previous full day's RTH high/low (YH/YL), no open-above/below
    and no first-hour break of it, searched from local position 61 up to (not including) the
    BASE's *fixed*-stop exit bar if the base would already be stopped by then ("only if the
    first position is still open"). This eligibility reference is config-independent: it is
    always computed against the base's plain fixed stop, regardless of which exit style (hold
    vs. 30-min trailing) is actually used to price the legs below. Add-on's own stop = its own
    entry -/+ 0.5%. R_addon = abs(addon_entry - addon_stop) = addon_entry * 0.5%.
  30-MIN BAR TRAILING (from first_hour_exits_test.py): 11 fixed, non-overlapping 30-minute
    blocks built from 10:30 (local positions 60-89, 90-119, ..., 360-389) - the SAME fixed grid
    for both legs, computed once per day from the day's own bars (leg-agnostic: a leg's own
    holding period does not change the grid). A leg's own hard stop (its own R-defining stop)
    is checked every 1-minute bar from its own entry through 389 as the ever-present floor.
    Once a leg's OWN +1R is touched intrabar (its own R), it's "armed"; from the block
    containing that trigger onward, the leg exits at the close of the first block whose Close
    breaks beyond the PREVIOUS block's Low (long) / High (short) - same bar-update convention
    as first_hour_exits_test.py ("same bar touches stop and target -> stop wins": a bar is
    checked against the floor/arm-state in effect at ITS OWN start).

4 CONFIGS (all long+short, same day universe - day 0 is skipped in all 4, like
  first_hour_addon_test.py, since it has no previous day for YH/YL):
  1. Base only, hold to 16:00 (baseline).
  2. Base only, 30-min bar trailing (armed after +1R of the base).
  3. Base + add-on (own stop 0.5%), BOTH legs hold to 16:00 (unless their own fixed stop hits)
     - this is first_hour_addon_test.py's Config 3 exactly.
  4. Base + add-on (own stop 0.5%), BOTH legs use 30-min bar trailing - base armed after +1R of
     the base, add-on armed after +1R of the add-on (its own R) - each leg keeps its own stop
     as the floor throughout, both watching the same fixed 30-min grid.

REPORTING: "total legs" / PF computed per LEG (each base or add-on fill is its own round-trip).
  Net PnL / max drawdown / largest single-day loss / net PnL by year computed on the DAILY
  aggregated PnL (sum of whichever legs closed that day), since that reflects real account
  equity when two legs can be open at once.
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


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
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
                      first_hour_low=float(lo[0:60].min()), first_hour_high=float(hi[0:60].max()),
                      day_high=float(hi.max()), day_low=float(lo.min())))
print(f"built {len(days):,} day records")


# ============================================================================= FIXED 30-MIN GRID
def build_block_grid(rec):
    """11 fixed, non-overlapping 30-min blocks from local pos 60 to 389 - leg-agnostic, built
    once per day from the day's own bars."""
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    block_low = np.array([lo[60 + 30 * i: 60 + 30 * i + 30].min() for i in range(11)])
    block_high = np.array([hi[60 + 30 * i: 60 + 30 * i + 30].max() for i in range(11)])
    return block_low, block_high


def sim_hold(rec, direction, entry_raw, stop_level, entry_bar):
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    for k in range(entry_bar, 390):
        if direction == "LONG":
            if lo[k] <= stop_level:
                return _finalize(direction, entry_raw, stop_level), k
        else:
            if hi[k] >= stop_level:
                return _finalize(direction, entry_raw, stop_level), k
    return _finalize(direction, entry_raw, c[389]), 389


def sim_bar30_trailing_leg(rec, direction, entry_raw, stop_level, R, entry_bar, block_low, block_high):
    """Own hard stop checked every bar from entry_bar; once own +1R touched intrabar, armed;
    from the block containing the trigger onward, exit at the close of the first block whose
    Close breaks beyond the PREVIOUS (fixed-grid) block's Low/High."""
    hi, lo, c = rec["high_arr"], rec["low_arr"], rec["close_arr"]
    r_trigger = entry_raw + R if direction == "LONG" else entry_raw - R
    armed = False
    for k in range(entry_bar, 390):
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

        if (k - 60) % 30 == 29:  # fixed-grid block-close bar
            block_idx = (k - 60) // 30
            if armed and block_idx >= 1:
                prev_low, prev_high = block_low[block_idx - 1], block_high[block_idx - 1]
                if direction == "LONG" and c[k] < prev_low:
                    return _finalize(direction, entry_raw, c[k])
                if direction == "SHORT" and c[k] > prev_high:
                    return _finalize(direction, entry_raw, c[k])
    return _finalize(direction, entry_raw, c[389])


def find_addon_trigger(rec, prev, base_direction, base_stop_level, base_stopped_bar):
    """Identical to first_hour_addon_test.py's _find_addon_trigger (own-stop variant's
    eligibility half) - config-independent, always bounded by the base's FIXED-stop "still
    open" window, regardless of which exit style actually prices the legs."""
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
                return dict(entry_bar=k, entry_raw=entry_raw, direction="LONG")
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
                return dict(entry_bar=k, entry_raw=entry_raw, direction="SHORT")
        return None


# ========================================================================= PER-DAY SIMULATION
hdr("SIMULATING 4 CONFIGS")
sorted_dates = sorted(d["date"] for d in days)
date_to_rec = {d["date"]: d for d in days}

rows = {1: [], 2: [], 3: [], 4: []}
for i in range(1, len(sorted_dates)):  # day 0 skipped (no previous day for YH/YL) - all 4 configs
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
        continue  # flat day: no trade at all
    entry_raw = rec["price_1030"]

    # base's fixed-stop reference exit (used both for config1's PnL and for add-on eligibility)
    base_hold_pnl, _ = sim_hold(rec, direction, entry_raw, base_stop, 60)
    base_fixed_stopped_bar = None
    for k in range(60, 390):
        if direction == "LONG" and rec["low_arr"][k] <= base_stop:
            base_fixed_stopped_bar = k
            break
        if direction == "SHORT" and rec["high_arr"][k] >= base_stop:
            base_fixed_stopped_bar = k
            break

    block_low, block_high = build_block_grid(rec)
    base_30m_pnl = sim_bar30_trailing_leg(rec, direction, entry_raw, base_stop, R_base, 60,
                                           block_low, block_high)

    trig = find_addon_trigger(rec, prev, direction, base_stop, base_fixed_stopped_bar)

    rows[1].append(dict(date=rec["date"], pnl=base_hold_pnl, legs=1))
    rows[2].append(dict(date=rec["date"], pnl=base_30m_pnl, legs=1))

    if trig is None:
        rows[3].append(dict(date=rec["date"], pnl=base_hold_pnl, legs=1))
        rows[4].append(dict(date=rec["date"], pnl=base_30m_pnl, legs=1))
    else:
        addon_entry_raw = trig["entry_raw"]
        addon_entry_bar = trig["entry_bar"]
        if direction == "LONG":
            addon_stop = addon_entry_raw * (1 - ADD_STOP_PCT / 100.0)
        else:
            addon_stop = addon_entry_raw * (1 + ADD_STOP_PCT / 100.0)
        R_addon = abs(addon_entry_raw - addon_stop)

        addon_hold_pnl, _ = sim_hold(rec, direction, addon_entry_raw, addon_stop, addon_entry_bar)
        addon_30m_pnl = sim_bar30_trailing_leg(rec, direction, addon_entry_raw, addon_stop, R_addon,
                                                addon_entry_bar, block_low, block_high)

        rows[3].append(dict(date=rec["date"], pnl=base_hold_pnl + addon_hold_pnl, legs=2))
        rows[4].append(dict(date=rec["date"], pnl=base_30m_pnl + addon_30m_pnl, legs=2))

CONFIG_LABELS = {
    1: "CONFIG 1: Base only, hold to 16:00 (baseline)",
    2: "CONFIG 2: Base only, 30-min bar trailing",
    3: "CONFIG 3: Base + add-on (own stop 0.5%), both hold to 16:00",
    4: "CONFIG 4: Base + add-on (own stop 0.5%), both 30-min bar trailing",
}


def metrics(sub, total_legs):
    if len(sub) == 0:
        return dict(n_days=0, net=0.0, pf=float("nan"), max_dd=0.0, largest_day_loss=0.0)
    wins = sub[sub["pnl"] > 0]["pnl"].sum()
    losses = -sub[sub["pnl"] < 0]["pnl"].sum()
    pf = wins / losses if losses > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n_days=len(sub), net=sub["pnl"].sum(), pf=pf, max_dd=dd if pd.notna(dd) else 0.0,
                largest_day_loss=sub["pnl"].min())


results = {}
for cfg in (1, 2, 3, 4):
    t = pd.DataFrame(rows[cfg])
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    t["year"] = t["date"].dt.year
    results[cfg] = t
    t.to_csv(ROOT / "research" / f"first_hour_combo_test_config{cfg}.csv", index=False)

hdr("SUMMARY - all 4 configs (full period)")
rows_out = []
for cfg in (1, 2, 3, 4):
    t = results[cfg]
    total_legs = int(t["legs"].sum())
    m = metrics(t, total_legs)
    rows_out.append(dict(Config=CONFIG_LABELS[cfg], Total_Legs=total_legs, PF=m["pf"],
                          Net_PnL=m["net"], Max_DD=m["max_dd"], Largest_Day_Loss=m["largest_day_loss"]))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("PERIOD SPLIT (2019-2022 vs 2023-2026)")
rows_out = []
for cfg in (1, 2, 3, 4):
    t = results[cfg]
    for p in ["2019-2022", "2023-2026"]:
        tp = t[t["period"] == p]
        total_legs = int(tp["legs"].sum())
        m = metrics(tp, total_legs)
        rows_out.append(dict(Config=CONFIG_LABELS[cfg], Period=p, Total_Legs=total_legs, PF=m["pf"],
                              Net_PnL=m["net"], Max_DD=m["max_dd"], Largest_Day_Loss=m["largest_day_loss"]))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("NET PnL BY YEAR")
year_table = {}
for cfg in (1, 2, 3, 4):
    year_table[CONFIG_LABELS[cfg]] = results[cfg].groupby("year")["pnl"].sum()
print(pd.DataFrame(year_table).to_string())

print("\nAll CSVs saved to research/first_hour_combo_test_config*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
