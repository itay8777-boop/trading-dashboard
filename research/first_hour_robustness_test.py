"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Robustness checks on top of research/first_hour_combo_test.py's Config 4 (base + add-on, own
stop 0.5%, both legs on 30-min bar trailing armed after their own +1R, long+short, day 0
skipped) - varying the trailing bar size (Test 1), filtering by stop size (Test 2), and
breaking results down by the size of the first-hour move (Test 3).

DATA: the SAME FROZEN SNAPSHOT as the rest of the first_hour_* research family
  (research/_mnq_1m_snapshot_first_hour_addon.parquet) - reused as-is, never re-copied from the
  live cache. MNQ 1-minute, ET. MNQ = $2/point. Costs: commission 0.25/side, 2 ticks
  slippage/side (tick=0.25).

CONVENTIONS - restated, self-contained (not imported):
  "FULL TRADING DAY" = exactly 390 consecutive 1-minute RTH bars, not a contract-roll date.
    Local position 60 = 10:30 bar, 389 = 15:59 bar. Day 0 (no previous day for YH/YL) is
    skipped throughout, exactly like first_hour_combo_test.py, so every test here shares the
    identical day universe.
  BASE: long on first-hour UP days, short on DOWN days, entry at the 10:30 open, stop =
    first-hour low - 1 tick (long) / high + 1 tick (short). R_base = abs(entry - stop).
  ADD-ON (own stop 0.5% only): at most one per day, same size as the base, eligibility and
    trigger-bar search identical to first_hour_addon_test.py (previous full day's RTH high/low,
    bounded by the base's *fixed*-stop "still open" window - config-independent, unaffected by
    the trailing bar size used to actually price the legs). R_addon = addon_entry * 0.5%.
  BAR TRAILING (generalizes first_hour_combo_test.py's 30-min version to any bar size): fixed,
    non-overlapping blocks of `bar_size` minutes from local position 60 (10:30) - the last
    block runs to 389 regardless of length, so a bar size that doesn't evenly divide 330
    minutes (e.g. 60) leaves a short trailing remainder that never completes a same-length bar
    and therefore never gets its own block-close comparison (it simply falls through to the
    16:00 close if the leg hasn't already been stopped or trailed out earlier - noted in Test
    1's results). A leg's own hard stop is checked every 1-minute bar as the floor throughout.
    Once that leg's OWN +1R is touched intrabar, it's armed; from the block containing the
    trigger onward, it exits at the close of the first block whose Close breaks beyond the
    PREVIOUS block's Low (long) / High (short).

REPORTING: "trades" = total legs (base + add-on), PF computed per leg. Net PnL / max drawdown /
  largest single-day loss computed on the DAILY aggregated PnL (sum of whichever legs closed
  that day).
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
STANDARD_BAR_SIZE = 30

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


# ============================================================================ GENERIC BAR-TRAIL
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


# ========================================================================= BUILD TRADE METADATA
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
    move_pct = (entry_raw - rec["rth_open"]) / rec["rth_open"] * 100.0

    base_fixed_stopped_bar = None
    for k in range(60, 390):
        if direction == "LONG" and rec["low_arr"][k] <= base_stop:
            base_fixed_stopped_bar = k
            break
        if direction == "SHORT" and rec["high_arr"][k] >= base_stop:
            base_fixed_stopped_bar = k
            break

    trig = find_addon_trigger(rec, prev, direction, base_stop, base_fixed_stopped_bar)
    addon_entry_raw = addon_stop = R_addon = addon_entry_local = None
    if trig is not None:
        addon_entry_raw = trig["entry_raw"]
        addon_entry_local = trig["entry_bar"]
        if direction == "LONG":
            addon_stop = addon_entry_raw * (1 - ADD_STOP_PCT / 100.0)
        else:
            addon_stop = addon_entry_raw * (1 + ADD_STOP_PCT / 100.0)
        R_addon = abs(addon_entry_raw - addon_stop)

    meta.append(dict(date=rec["date"], rec=rec, direction=direction, entry_raw=entry_raw,
                      base_stop=base_stop, R_base=R_base, R_base_pct=R_base / entry_raw * 100.0,
                      move_pct=move_pct, has_addon=trig is not None,
                      addon_entry_raw=addon_entry_raw, addon_stop=addon_stop, R_addon=R_addon,
                      addon_entry_local=addon_entry_local))

print(f"trade-days: {len(meta):,}  (of which with add-on: {sum(m['has_addon'] for m in meta):,})")


def pnl_at_bar_size(m, bar_size):
    base_pnl = sim_bar_trail_exit(m["rec"], m["direction"], m["entry_raw"], m["base_stop"],
                                   m["R_base"], 60, bar_size)
    addon_pnl = 0.0
    legs = 1
    if m["has_addon"]:
        addon_pnl = sim_bar_trail_exit(m["rec"], m["direction"], m["addon_entry_raw"],
                                        m["addon_stop"], m["R_addon"], m["addon_entry_local"], bar_size)
        legs = 2
    return base_pnl + addon_pnl, legs


# precompute the standard (30-min) PnL/legs for every day once - reused by Tests 2 and 3
for m in meta:
    m["pnl_30"], m["legs_30"] = pnl_at_bar_size(m, STANDARD_BAR_SIZE)
    m["period"] = assign_period(m["date"])


def daily_df_from(rows):
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    return t


def metrics(sub, legs_col="legs"):
    if len(sub) == 0:
        return dict(n_legs=0, pf=float("nan"), net=0.0, max_dd=0.0, largest_day_loss=0.0,
                    win_rate=float("nan"), avg_pnl_per_day=float("nan"))
    total_legs = int(sub[legs_col].sum()) if legs_col in sub.columns else len(sub)
    wins = sub[sub["pnl"] > 0]["pnl"].sum()
    losses = -sub[sub["pnl"] < 0]["pnl"].sum()
    pf = wins / losses if losses > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n_legs=total_legs, pf=pf, net=sub["pnl"].sum(), max_dd=dd if pd.notna(dd) else 0.0,
                largest_day_loss=sub["pnl"].min(), win_rate=100 * (sub["pnl"] > 0).mean(),
                avg_pnl_per_day=sub["pnl"].mean())


def report_standard(label, t):
    hdr(label)
    m = metrics(t)
    print(f"Legs: {m['n_legs']}   PF: {m['pf']:.3f}   Net PnL: {m['net']:,.2f}   "
          f"Max DD: {m['max_dd']:,.2f}   Largest day loss: {m['largest_day_loss']:,.2f}")
    rows_out = []
    for p in ["2019-2022", "2023-2026"]:
        mp = metrics(t[t["period"] == p])
        rows_out.append(dict(Period=p, Legs=mp["n_legs"], PF=mp["pf"], Net_PnL=mp["net"],
                              Max_DD=mp["max_dd"], Largest_Day_Loss=mp["largest_day_loss"]))
    print(pd.DataFrame(rows_out).to_string(index=False))


# ========================================================================== TEST 1: BAR SIZE
hdr("TEST 1 - TRAILING BAR SIZE (15 / 30 / 60 minutes)")
for bar_size in (15, 30, 60):
    rows = []
    for m in meta:
        if bar_size == STANDARD_BAR_SIZE:
            pnl, legs = m["pnl_30"], m["legs_30"]
        else:
            pnl, legs = pnl_at_bar_size(m, bar_size)
        rows.append(dict(date=m["date"], pnl=pnl, legs=legs))
    t = daily_df_from(rows)
    t.to_csv(ROOT / "research" / f"first_hour_robustness_test1_bar{bar_size}.csv", index=False)
    report_standard(f"Bar size = {bar_size} minutes", t)

# ========================================================================= TEST 2: STOP SIZE
hdr("TEST 2 - STOP SIZE: distribution of R_base (points and % of entry price), by period")
meta_df = pd.DataFrame([dict(date=m["date"], period=m["period"], R_base=m["R_base"],
                              R_base_pct=m["R_base_pct"]) for m in meta])
rows_out = []
for p in ["2019-2022", "2023-2026", "ALL"]:
    sub = meta_df if p == "ALL" else meta_df[meta_df["period"] == p]
    for col, label in [("R_base", "R (points)"), ("R_base_pct", "R (% of entry)")]:
        rows_out.append(dict(Period=p, Metric=label, Median=sub[col].median(),
                              P75=sub[col].quantile(0.75), P90=sub[col].quantile(0.90),
                              P99=sub[col].quantile(0.99), Max=sub[col].max()))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("TEST 2 - SKIP DAYS WHERE R_base EXCEEDS X% OF ENTRY PRICE")
total_days = len(meta)
for X in (0.5, 0.75, 1.0, None):
    rows = []
    skipped = 0
    for m in meta:
        if X is not None and m["R_base_pct"] > X:
            skipped += 1
            continue
        rows.append(dict(date=m["date"], pnl=m["pnl_30"], legs=m["legs_30"]))
    t = daily_df_from(rows)
    label = f"X = {X}% of entry price" if X is not None else "No limit"
    t.to_csv(ROOT / "research" / f"first_hour_robustness_test2_X{X}.csv", index=False)
    hdr(f"{label}  -  days skipped: {skipped} of {total_days} ({100*skipped/total_days:.2f}%)")
    report_standard(label, t)

# ===================================================================== TEST 3: FIRST-HOUR SIZE
hdr("TEST 3 - SIZE OF THE FIRST HOUR: 5 quintile groups by |first-hour move %|, long/short separate")
meta_df_full = pd.DataFrame([dict(date=m["date"], period=m["period"], direction=m["direction"],
                                   move_pct=m["move_pct"], abs_move_pct=abs(m["move_pct"]),
                                   R_base=m["R_base"], pnl=m["pnl_30"], legs=m["legs_30"])
                              for m in meta])

main_rows = []
period_rows = []
for direction in ("LONG", "SHORT"):
    sub = meta_df_full[meta_df_full["direction"] == direction].copy()
    sub["group"] = pd.qcut(sub["abs_move_pct"], 5, labels=[1, 2, 3, 4, 5], duplicates="drop")
    for g in sorted(sub["group"].unique()):
        gsub = sub[sub["group"] == g]
        if len(gsub) == 0:
            continue
        n_days = len(gsub)
        total_legs = int(gsub["legs"].sum())
        wins = (gsub["pnl"] > 0)
        gw, gl = gsub.loc[gsub["pnl"] > 0, "pnl"].sum(), -gsub.loc[gsub["pnl"] < 0, "pnl"].sum()
        pf = gw / gl if gl > 0 else float("inf")
        main_rows.append(dict(
            Direction=direction, Group=int(g), Move_pct_range=f"{gsub['abs_move_pct'].min():.3f}-{gsub['abs_move_pct'].max():.3f}",
            Days=n_days, Legs=total_legs, Win_pct=100 * wins.mean(), PF=pf,
            Net_PnL=gsub["pnl"].sum(), Avg_PnL_per_Day=gsub["pnl"].sum() / n_days,
            Median_R=gsub["R_base"].median()))

print(pd.DataFrame(main_rows).to_string(index=False))

# period-split secondary table (standard metrics) per direction/group
meta_period_map = {m["date"]: m["period"] for m in meta}
period_rows = []
for direction in ("LONG", "SHORT"):
    sub = meta_df_full[meta_df_full["direction"] == direction].copy()
    sub["group"] = pd.qcut(sub["abs_move_pct"], 5, labels=[1, 2, 3, 4, 5], duplicates="drop")
    sub["period"] = sub["date"].map(meta_period_map)
    for g in sorted(sub["group"].unique()):
        for p in ["2019-2022", "2023-2026"]:
            gsub = sub[(sub["group"] == g) & (sub["period"] == p)]
            m = metrics(gsub)
            period_rows.append(dict(Direction=direction, Group=int(g), Period=p, Legs=m["n_legs"],
                                     PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"],
                                     Largest_Day_Loss=m["largest_day_loss"]))

hdr("TEST 3 - period split (2019-2022 vs 2023-2026) per direction/group")
print(pd.DataFrame(period_rows).to_string(index=False))

pd.DataFrame(main_rows).to_csv(ROOT / "research" / "first_hour_robustness_test3_groups.csv", index=False)
pd.DataFrame(period_rows).to_csv(ROOT / "research" / "first_hour_robustness_test3_groups_period.csv", index=False)

print("\nAll CSVs saved to research/first_hour_robustness_test*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
