"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Extends research/first_hour_test.py / research/first_hour_short_test.py's "base" first-hour
momentum day-trade with an optional second ("add-on") entry on a prior-day high/low break.

DATA: a FROZEN SNAPSHOT of the MNQ 1-minute cache, copied once to
  research/_mnq_1m_snapshot_first_hour_addon.parquet (created on first run, re-used on every
  later run - see "freeze the data" below). This script never reads the live
  data_cache/MNQ_1m_ext.parquet or dashboard.data.load_full_history directly, and never writes
  to data_cache/ at all - see the investigation earlier this session: the live cache is
  continuously rewritten by the IB/live-data path and can silently revise historical bars, which
  would make a fixed research result un-reproducible run to run. ET (the cache's own timestamps
  are already ET). MNQ = $2/point. Costs: commission 0.25/side, 2 ticks slippage/side (tick=0.25)
  - identical to first_hour_test.py / first_hour_short_test.py.

CONVENTIONS (restated from first_hour_test.py/first_hour_short_test.py, not imported - each
research script in this project is self-contained):
  "FULL TRADING DAY": exactly 390 consecutive 1-minute RTH (09:30-15:59 ET) bars AND not a
    contract-roll date (data_cache/MNQ_rolls.json).
  Bars labeled by START time: "9:30 open" = Open of the 09:30:00 bar (local position 0 of the
    day's 390-bar RTH slice). "10:30 price" = Open of the 10:30:00 bar (local position 60).
    "16:00 close" = Close of the 15:59:00 bar (local position 389). "first-hour low/high" = min
    Low / max High over local positions 0-59 (09:30 through 10:29 inclusive).
  CLASSIFICATION: first hour UP = price_1030 > rth_open -> BASE = long. DOWN = price_1030 <
    rth_open -> BASE = short. An exact tie is flat: no trade at all that day (base or add-on).

BASE TRADE (as already tested, unchanged): entry at price_1030 (the 10:30 bar's open). Stop =
  first-hour low - 1 tick (long) / first-hour high + 1 tick (short). Stop-scan runs local
  positions 60->389 INCLUSIVE (entry bar checked too, no special-casing - same convention as
  every fixed-stop engine built this project); exit AT the stop level on the first hit, else
  exit at rth_close (close of the 15:59 bar).

ADD-ON (at most one per day, same size as the base entry - 1 contract):
  YH = previous FULL TRADING DAY's RTH high (max High over all 390 of its bars) - the previous
    entry in this script's own day-filtered list, not necessarily the previous calendar day.
    YL = previous full trading day's RTH low (mirror).
  Eligible only on a day where the BASE trade is taken (not flat), and:
    LONG day (base=long): rth_open <= YH AND no bar in positions 0-59 (the first hour itself)
      had High > YH.
    SHORT day (base=short): rth_open >= YL AND no bar in positions 0-59 had Low < YL.
  If eligible, scan positions 61->389 (strictly after the 10:30 entry bar) for the first bar
    with High > YH (long) / Low < YL (short) - but the scan window stops at (excludes) the
    BASE trade's own stop-hit bar if the base got stopped, implementing "only if the first
    position is still open at that moment": the trigger search never looks past the bar where
    the base position would already be closed. This eligibility/trigger-bar search uses the
    BASE stop (first-hour low/high +/- 1 tick) in all 3 configs - it is config-independent, so
    the SET of days that get an add-on is identical across configs 2 and 3.
  Fill: YH + 1 tick, or that bar's Open if it opens above YH + 1 tick (mirror for short:
    YL - 1 tick, or Open if it opens below YL - 1 tick) - a resting stop-entry order, filled at
    the trigger level unless the bar gaps through it.
  Exit at rth_close unless stopped:
    CONFIG 2 (shared stop): the add-on uses the exact same stop LEVEL as the base trade. Since
      that level/condition is config-independent (see above), if the base trade is stopped out
      at all, it happens at the same bar for both legs - base and add-on always exit together.
      If the base trade is never stopped, neither is the add-on (both run to rth_close).
    CONFIG 3 (own stop): the add-on gets its own independent stop = its own entry price -/+
      0.5% (long/short), scanned from its own entry bar through 389 inclusive (same
      "entry bar checked too" convention as the base), fully independent of what happens to the
      base leg's own (unrelated, already-fixed) stop.
  CONFIG 1 = base only, no add-on at all (= first_hour_test.py's "Stop = first-hour low - 1
    tick" / first_hour_short_test.py's "Stop = first-hour high + 1 tick" long+short COMBINED
    series, unchanged).

REPORTING: "total trades" / win rate / PF are computed per LEG (each base or add-on fill is its
  own round-trip trade, exactly like the existing scripts' metrics()). "Net PnL" / "max
  drawdown" / "largest single-day loss" / "avg PnL per day traded" are computed on the DAILY
  aggregated PnL (sum of whichever legs closed that day), since that reflects real account
  equity when two legs can be open at once. Both are printed for configs 2/3; config 1 has one
  leg per day so they coincide.
"""
from pathlib import Path
import json
import shutil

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
ADDON_OWN_STOP_PCT = 0.5

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")

LIVE_CACHE = ROOT / "data_cache" / "MNQ_1m_ext.parquet"
SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


# ================================================================= FREEZE THE DATA (one-time copy)
hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    shutil.copy2(LIVE_CACHE, SNAPSHOT)
    print(f"Snapshot did not exist - copied {LIVE_CACHE} -> {SNAPSHOT} just now.")
else:
    print(f"Snapshot already exists - reusing it unchanged: {SNAPSHOT}")
df = pd.read_parquet(SNAPSHOT)
print(f"Snapshot bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")
print(f"LAST BAR DATE USED: {df.index.max()}")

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
                      rth_open=float(o[0]), price_1030=float(o[60]), rth_close=float(c[-1]),
                      first_hour_low=float(lo[0:60].min()), first_hour_high=float(hi[0:60].max()),
                      day_high=float(hi.max()), day_low=float(lo.min())))
print(f"built {len(days):,} day records")

slip = SLIPPAGE_TICKS * TICK


# ========================================================================== PER-DAY LEG BUILDING
def _long_base(rec):
    entry_raw = rec["price_1030"]
    stop_level = rec["first_hour_low"] - TICK
    lo = rec["low_arr"]
    seg_low = lo[60:390]
    hit = seg_low <= stop_level
    if hit.any():
        stop_bar = 60 + int(np.argmax(hit))
        stopped, exit_raw = True, stop_level
    else:
        stop_bar, stopped, exit_raw = None, False, rec["rth_close"]
    entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
    pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return dict(side="LONG", entry_bar=60, entry_raw=entry_raw, entry_fill=entry_fill,
                exit_bar=(stop_bar if stopped else 389), exit_raw=exit_raw, exit_fill=exit_fill,
                stopped=stopped, stop_level=stop_level, pnl=pnl, leg="BASE")


def _short_base(rec):
    entry_raw = rec["price_1030"]
    stop_level = rec["first_hour_high"] + TICK
    hi = rec["high_arr"]
    seg_high = hi[60:390]
    hit = seg_high >= stop_level
    if hit.any():
        stop_bar = 60 + int(np.argmax(hit))
        stopped, exit_raw = True, stop_level
    else:
        stop_bar, stopped, exit_raw = None, False, rec["rth_close"]
    entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
    pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return dict(side="SHORT", entry_bar=60, entry_raw=entry_raw, entry_fill=entry_fill,
                exit_bar=(stop_bar if stopped else 389), exit_raw=exit_raw, exit_fill=exit_fill,
                stopped=stopped, stop_level=stop_level, pnl=pnl, leg="BASE")


def _find_addon_trigger(rec, prev, base):
    """Config-independent: eligibility + trigger-bar search, using the BASE trade's own stop
    to bound the window ("only if the first position is still open at that moment"). Returns
    None, or dict(entry_bar, entry_raw) for the add-on fill."""
    limit_bar = base["exit_bar"] if base["stopped"] else 390  # exclusive upper bound
    if limit_bar <= 61:
        return None
    if base["side"] == "LONG":
        yh = prev["day_high"]
        if rec["rth_open"] > yh or (rec["high_arr"][0:60] > yh).any():
            return None
        seg_hi = rec["high_arr"][61:limit_bar]
        above = np.where(seg_hi > yh)[0]
        if len(above) == 0:
            return None
        bar = 61 + int(above[0])
        trigger_level = yh + TICK
        bar_open = rec["open_arr"][bar]
        entry_raw = bar_open if bar_open > trigger_level else trigger_level
        return dict(side="LONG", entry_bar=bar, entry_raw=entry_raw)
    else:
        yl = prev["day_low"]
        if rec["rth_open"] < yl or (rec["low_arr"][0:60] < yl).any():
            return None
        seg_lo = rec["low_arr"][61:limit_bar]
        below = np.where(seg_lo < yl)[0]
        if len(below) == 0:
            return None
        bar = 61 + int(below[0])
        trigger_level = yl - TICK
        bar_open = rec["open_arr"][bar]
        entry_raw = bar_open if bar_open < trigger_level else trigger_level
        return dict(side="SHORT", entry_bar=bar, entry_raw=entry_raw)


def _addon_leg_shared_stop(rec, base, trig):
    """Config 2: add-on shares the base's stop level - exits together with it."""
    entry_raw = trig["entry_raw"]
    if base["stopped"]:
        exit_bar, exit_raw, stopped = base["exit_bar"], base["stop_level"], True
    else:
        exit_bar, exit_raw, stopped = 389, rec["rth_close"], False
    if trig["side"] == "LONG":
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return dict(side=trig["side"], entry_bar=trig["entry_bar"], entry_raw=entry_raw,
                entry_fill=entry_fill, exit_bar=exit_bar, exit_raw=exit_raw, exit_fill=exit_fill,
                stopped=stopped, stop_level=base["stop_level"], pnl=pnl, leg="ADDON")


def _addon_leg_own_stop(rec, trig):
    """Config 3: add-on gets its own stop = its own entry -/+ 0.5%, scanned independently from
    its own entry bar through 389 inclusive."""
    entry_raw = trig["entry_raw"]
    bar = trig["entry_bar"]
    if trig["side"] == "LONG":
        stop_level = entry_raw * (1 - ADDON_OWN_STOP_PCT / 100.0)
        seg_low = rec["low_arr"][bar:390]
        hit = seg_low <= stop_level
        if hit.any():
            exit_bar, stopped, exit_raw = bar + int(np.argmax(hit)), True, stop_level
        else:
            exit_bar, stopped, exit_raw = 389, False, rec["rth_close"]
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        stop_level = entry_raw * (1 + ADDON_OWN_STOP_PCT / 100.0)
        seg_high = rec["high_arr"][bar:390]
        hit = seg_high >= stop_level
        if hit.any():
            exit_bar, stopped, exit_raw = bar + int(np.argmax(hit)), True, stop_level
        else:
            exit_bar, stopped, exit_raw = 389, False, rec["rth_close"]
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return dict(side=trig["side"], entry_bar=bar, entry_raw=entry_raw, entry_fill=entry_fill,
                exit_bar=exit_bar, exit_raw=exit_raw, exit_fill=exit_fill, stopped=stopped,
                stop_level=stop_level, pnl=pnl, leg="ADDON")


# ============================================================================= RUN THE 3 CONFIGS
def simulate(config: int):
    """config: 1=base only, 2=base+addon shared stop, 3=base+addon own stop.
    Returns (trades_df: one row per leg, daily_df: one row per day traded)."""
    trade_rows = []
    daily_rows = []
    for i, rec in enumerate(days):
        if i == 0:
            continue  # no previous day for YH/YL
        prev = days[i - 1]
        if rec["price_1030"] > rec["rth_open"]:
            base = _long_base(rec)
        elif rec["price_1030"] < rec["rth_open"]:
            base = _short_base(rec)
        else:
            continue  # flat day: no trade at all

        legs = [base]
        has_addon = False
        if config in (2, 3):
            trig = _find_addon_trigger(rec, prev, base)
            if trig is not None:
                has_addon = True
                addon = (_addon_leg_shared_stop(rec, base, trig) if config == 2
                         else _addon_leg_own_stop(rec, trig))
                legs.append(addon)

        day_pnl = sum(leg["pnl"] for leg in legs)
        for leg in legs:
            row = dict(date=rec["date"], **leg)
            trade_rows.append(row)
        daily_rows.append(dict(date=rec["date"], pnl=day_pnl, side=base["side"],
                                has_addon=has_addon, base_pnl=base["pnl"]))

    trades_df = pd.DataFrame(trade_rows)
    trades_df["date"] = pd.to_datetime(trades_df["date"])
    trades_df["period"] = trades_df["date"].apply(assign_period)
    trades_df["year"] = trades_df["date"].dt.year

    daily_df = pd.DataFrame(daily_rows)
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df["period"] = daily_df["date"].apply(assign_period)
    daily_df["year"] = daily_df["date"].dt.year
    return trades_df, daily_df


def trade_metrics(sub):
    if len(sub) == 0:
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, avg_pnl=float("nan"))
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] < 0]
    gw, gl = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub["pnl"].sum(),
                avg_pnl=sub["pnl"].mean())


def daily_metrics(sub):
    if len(sub) == 0:
        return dict(n_days=0, net=0.0, max_dd=0.0, largest_day_loss=0.0, avg_pnl_per_day=float("nan"))
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n_days=len(sub), net=sub["pnl"].sum(), max_dd=dd if pd.notna(dd) else 0.0,
                largest_day_loss=sub["pnl"].min(), avg_pnl_per_day=sub["pnl"].mean())


CONFIG_LABELS = {1: "CONFIG 1: base only (no add-on)",
                  2: "CONFIG 2: base + add-on, SHARED stop",
                  3: "CONFIG 3: base + add-on, OWN stop (entry -/+0.5%)"}

results = {}
for cfg in (1, 2, 3):
    hdr(CONFIG_LABELS[cfg])
    trades_df, daily_df = simulate(cfg)
    results[cfg] = (trades_df, daily_df)
    trades_df.to_csv(ROOT / "research" / f"first_hour_addon_test_config{cfg}_trades.csv", index=False)
    daily_df.to_csv(ROOT / "research" / f"first_hour_addon_test_config{cfg}_daily.csv", index=False)

    tm = trade_metrics(trades_df)
    dm = daily_metrics(daily_df)
    print(f"Total trades (legs): {tm['n']}   Win rate: {tm['win_rate']:.2f}%   PF: {tm['pf']:.3f}")
    print(f"Net PnL: {tm['net']:,.2f}   (daily-aggregated net: {dm['net']:,.2f})")
    print(f"Max drawdown (daily equity): {dm['max_dd']:,.2f}")
    print(f"Largest single-day loss: {dm['largest_day_loss']:,.2f}")
    print(f"Days traded: {dm['n_days']}   Avg PnL per day traded: {dm['avg_pnl_per_day']:,.2f}")

    hdr(f"{CONFIG_LABELS[cfg]} - period split (trade-level n/win/PF, daily-level $ metrics)")
    rows_out = []
    for p in ["2019-2022", "2023-2026"]:
        tp = trades_df[trades_df["period"] == p]
        dp = daily_df[daily_df["period"] == p]
        tm_p, dm_p = trade_metrics(tp), daily_metrics(dp)
        rows_out.append(dict(Period=p, Trades=tm_p["n"], Win_pct=tm_p["win_rate"], PF=tm_p["pf"],
                              Net_PnL=dm_p["net"], Max_DD=dm_p["max_dd"],
                              Largest_Day_Loss=dm_p["largest_day_loss"],
                              Days=dm_p["n_days"], Avg_PnL_per_Day=dm_p["avg_pnl_per_day"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"{CONFIG_LABELS[cfg]} - net PnL by year (daily-aggregated)")
    print(daily_df.groupby("year")["pnl"].sum().to_string())

# ============================================================================ ADD-ON ALONE (2,3)
for cfg in (2, 3):
    hdr(f"ADD-ON TRADES ALONE - config {cfg}")
    trades_df, daily_df = results[cfg]
    addon = trades_df[trades_df["leg"] == "ADDON"]
    tm = trade_metrics(addon)
    total_days = len(daily_df)
    pct_days_with_addon = 100 * daily_df["has_addon"].sum() / total_days if total_days else float("nan")
    print(f"Add-on trades: {tm['n']}   Win rate: {tm['win_rate']:.2f}%   PF: {tm['pf']:.3f}")
    print(f"Net PnL: {tm['net']:,.2f}   Avg PnL per add-on trade: {tm['avg_pnl']:,.2f}")
    print(f"Days with a base trade: {total_days}   Days with an add-on: {int(daily_df['has_addon'].sum())}"
          f"  ({pct_days_with_addon:.2f}% of days traded)")

    hdr(f"ADD-ON ALONE - config {cfg} - period split")
    rows_out = []
    for p in ["2019-2022", "2023-2026"]:
        ap = addon[addon["period"] == p]
        dp = daily_df[daily_df["period"] == p]
        tm_p = trade_metrics(ap)
        pct_p = 100 * dp["has_addon"].sum() / len(dp) if len(dp) else float("nan")
        rows_out.append(dict(Period=p, Addon_Trades=tm_p["n"], Win_pct=tm_p["win_rate"],
                              PF=tm_p["pf"], Net_PnL=tm_p["net"], Avg_PnL=tm_p["avg_pnl"],
                              Pct_Days_With_Addon=pct_p))
    print(pd.DataFrame(rows_out).to_string(index=False))

    # ------------------------------------------------- first entry alone vs first entry + addon
    hdr(f"ON DAYS WITH AN ADD-ON - config {cfg} - first entry alone vs first entry + add-on")
    addon_days = daily_df[daily_df["has_addon"]]
    first_alone_total = addon_days["base_pnl"].sum()
    combined_total = addon_days["pnl"].sum()
    n_addon_days = len(addon_days)
    comp = pd.DataFrame([
        dict(Metric="Total PnL on add-on days", First_Entry_Alone=first_alone_total,
             First_Entry_plus_Addon=combined_total),
        dict(Metric="Avg PnL per day", First_Entry_Alone=addon_days["base_pnl"].mean() if n_addon_days else float("nan"),
             First_Entry_plus_Addon=addon_days["pnl"].mean() if n_addon_days else float("nan")),
    ])
    print(comp.to_string(index=False))
    print(f"(n = {n_addon_days} add-on days)")

print("\nAll CSVs saved to research/first_hour_addon_test_config*_{trades,daily}.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
