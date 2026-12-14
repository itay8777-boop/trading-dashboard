"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Tests a "buy at 10:30 if the first hour was up" day-trade against a plain baseline (every day)
and the mirror (first hour down), across five stop variants.

DATA: MNQ 1-minute, 2019-2026, ET (the cache's own timestamps are already ET). MNQ = $2/point.
Costs: commission 0.25 per side, 2 ticks slippage per side (tick = 0.25).

Reuses research/market_stats.py's full-day filter and timestamp convention, restated here (not
imported, to keep this script standalone per this project's "no shared helper between research
scripts" convention):
  "FULL TRADING DAY": exactly 390 consecutive 1-minute RTH bars (09:30-15:59 ET) AND not a
    contract-roll date (data_cache/MNQ_rolls.json). Conservatively excludes holidays, half days
    and raw data gaps.
  Bars are labeled by their START time. "9:30 open" = Open of the bar at 09:30:00 (local
    position 0 of the day's 390-bar RTH slice). "10:30 price" = Open of the bar at 10:30:00
    (local position 60). "16:00 close" = Close of the bar at 15:59:00 (local position 389).
    "First-hour low" = lowest Low over local positions 0-59 (09:30 through 10:29 inclusive).

CLASSIFICATION: first hour UP = price_1030 > rth_open. DOWN = price_1030 < rth_open. An exact
  tie (price_1030 == rth_open, rare) falls into neither conditional group but still counts in
  BASELINE (every day, unconditional).

STRATEGY: long at price_1030 (the 10:30 bar's open), local position 60. Exit scan runs local
  positions 60->389 INCLUSIVE (the entry bar itself is checked for a stop hit too - no special-
  casing, consistent with every simple fixed-stop engine built this project) for the first bar
  where Low <= stop_level; if found, exit AT the stop level (not the bar's own low). Otherwise
  exit at rth_close (close of the 15:59 bar). "No stop" trivially always exits at rth_close.

STOPS: No stop; entry*(1-STOP_PCT/100) for STOP_PCT in {0.25, 0.5, 1.0}; and
  first_hour_low - 1 tick (0.25).

The simulation runs ONCE per stop variant over every valid day (not separately per group) - the
three reporting groups (UP / BASELINE / DOWN) are just three slices of that one per-day table.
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

TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 0.25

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
hdr("LOAD DATA + BUILD DAILY RTH FRAME (same filter/convention as market_stats.py)")
df = load_full_history("MNQ", "1m", extended_hours=True)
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
    lo = day_df["Low"].to_numpy(dtype=float)
    c = day_df["Close"].to_numpy(dtype=float)
    days.append(dict(date=d, open_arr=o, low_arr=lo, close_arr=c,
                      rth_open=float(o[0]), price_1030=float(o[60]), rth_close=float(c[-1]),
                      first_hour_low=float(lo[0:60].min())))

print(f"built {len(days):,} day records")

# ============================================================================ SIMULATE PER STOP
STOP_VARIANTS = [
    ("No stop", None, None),
    ("Stop 0.25%", "pct", 0.25),
    ("Stop 0.5%", "pct", 0.5),
    ("Stop 1.0%", "pct", 1.0),
    ("Stop = first-hour low - 1 tick", "fhlow", None),
]


def simulate(stop_kind, stop_pct):
    slip = SLIPPAGE_TICKS * TICK
    rows = []
    for rec in days:
        entry_raw = rec["price_1030"]
        if stop_kind is None:
            stop_level = None
        elif stop_kind == "pct":
            stop_level = entry_raw * (1 - stop_pct / 100.0)
        else:  # fhlow
            stop_level = rec["first_hour_low"] - TICK

        o, lo, c = rec["open_arr"], rec["low_arr"], rec["close_arr"]
        stopped = False
        if stop_level is not None:
            seg_low = lo[60:390]
            hit = seg_low <= stop_level
            if hit.any():
                stopped = True
                exit_raw = stop_level
            else:
                exit_raw = rec["rth_close"]
        else:
            exit_raw = rec["rth_close"]

        entry_fill = entry_raw + slip
        exit_fill = exit_raw - slip
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE

        rows.append(dict(date=rec["date"], entry=entry_fill, exit=exit_fill, pnl=pnl,
                          stopped=stopped, rth_open=rec["rth_open"], price_1030=rec["price_1030"]))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    t["year"] = t["date"].dt.year
    t["first_hour_up"] = t["price_1030"] > t["rth_open"]
    t["first_hour_down"] = t["price_1030"] < t["rth_open"]
    return t


def metrics(sub):
    if len(sub) == 0:
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0, max_dd=0.0,
                    avg_pnl=float("nan"), avg_win=float("nan"), avg_loss=float("nan"),
                    pct_stopped=float("nan"))
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] < 0]
    gw, gl = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    eq = sub.sort_values("date")["pnl"].cumsum()
    dd = (eq.cummax() - eq).max()
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub["pnl"].sum(),
                max_dd=dd if pd.notna(dd) else 0.0, avg_pnl=sub["pnl"].mean(),
                avg_win=wins["pnl"].mean() if len(wins) else float("nan"),
                avg_loss=losses["pnl"].mean() if len(losses) else float("nan"),
                pct_stopped=100 * sub["stopped"].mean())


GROUPS = [
    ("First hour UP", lambda t: t[t["first_hour_up"]]),
    ("BASELINE (all days)", lambda t: t),
    ("First hour DOWN", lambda t: t[t["first_hour_down"]]),
]

for stop_label, stop_kind, stop_pct in STOP_VARIANTS:
    hdr(f"STOP VARIANT: {stop_label}")
    t = simulate(stop_kind, stop_pct)
    safe_name = stop_label.replace(" ", "_").replace("%", "pct").replace("=", "").replace("-", "")
    t.to_csv(ROOT / "research" / f"first_hour_test_{safe_name}.csv", index=False)

    hdr(f"Summary - {stop_label} (all periods combined)")
    rows_out = []
    for glabel, gfilter in GROUPS:
        g = gfilter(t)
        m = metrics(g)
        rows_out.append(dict(Group=glabel, n=m["n"], Win_pct=m["win_rate"], PF=m["pf"],
                              Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"],
                              Avg_Win=m["avg_win"], Avg_Loss=m["avg_loss"],
                              Pct_Stopped=m["pct_stopped"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"Period split - {stop_label}")
    rows_out = []
    for glabel, gfilter in GROUPS:
        g = gfilter(t)
        for p in ["2019-2022", "2023-2026"]:
            m = metrics(g[g["period"] == p])
            rows_out.append(dict(Group=glabel, Period=p, n=m["n"], Win_pct=m["win_rate"],
                                  PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"],
                                  Avg_PnL=m["avg_pnl"], Pct_Stopped=m["pct_stopped"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"Net PnL by year - {stop_label}")
    year_table = {}
    for glabel, gfilter in GROUPS:
        g = gfilter(t)
        year_table[glabel] = g.groupby("year")["pnl"].sum()
    print(pd.DataFrame(year_table).to_string())

print("\nAll CSVs saved to research/first_hour_test_*.csv")
