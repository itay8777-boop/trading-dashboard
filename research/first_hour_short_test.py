"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Mirror of research/first_hour_test.py: tests a "short at 10:30 if the first hour was down"
day-trade against a plain short-every-day baseline and the mirror (short on first-hour-UP days,
for contrast), across the same five stop-style variants (now on the short side). Also builds a
COMBINED long+short series (one trade per day, long on UP days / short on DOWN days, both using
their respective structural stop) and compares it against the long-only reference from
first_hour_test.py.

DATA/CONVENTIONS: identical to first_hour_test.py (restated here, not imported - each research
script in this project is self-contained). MNQ 1-minute, 2019-2026, ET. MNQ = $2/point. Costs:
commission 0.25/side, 2 ticks slippage/side (tick=0.25). "FULL TRADING DAY" = exactly 390
consecutive RTH (09:30-15:59 ET) 1-minute bars, not a contract-roll date. Bars labeled by start
time: "9:30 open" = Open of the 09:30:00 bar (local pos 0 of the day's 390-bar RTH slice);
"10:30 price" = Open of the 10:30:00 bar (local pos 60); "16:00 close" = Close of the 15:59:00
bar (local pos 389); "first-hour low/high" = min Low / max High over local pos 0-59.

CLASSIFICATION: first hour UP = price_1030 > rth_open. DOWN = price_1030 < rth_open. A tie
counts in BASELINE only (same as first_hour_test.py).

SHORT MECHANICS (mirrors the long side exactly, inverted): entry = price_1030, short (sell to
open). Stop (short) triggers on High >= stop_level (not Low <= stop_level) - scanned local pos
60->389 inclusive (entry bar included, no special-casing), exit AT the stop level on a hit,
otherwise exit at rth_close. Costs: slippage makes the sell-to-open fill LOWER and the
buy-to-cover fill HIGHER (both worse for the short seller) - entry_fill = entry_raw - slip,
exit_fill = exit_raw + slip, pnl = (entry_fill - exit_fill)*multiplier - commission (short
profit = sell price - buy price, the reverse of the long side's exit-minus-entry).

STOPS (short): No stop; entry*(1+STOP_PCT/100) for STOP_PCT in {0.25, 0.5, 1.0}; and
first_hour_high + 1 tick.

COMBINED: per day, long leg (FH-low-1tick stop) if first-hour UP, short leg (FH-high+1tick
stop) if first-hour DOWN, no trade on a flat day - one trade per day, merged by date.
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
hdr("LOAD DATA + BUILD DAILY RTH FRAME (same filter/convention as first_hour_test.py)")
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
    hi = day_df["High"].to_numpy(dtype=float)
    lo = day_df["Low"].to_numpy(dtype=float)
    c = day_df["Close"].to_numpy(dtype=float)
    days.append(dict(date=d, open_arr=o, high_arr=hi, low_arr=lo, close_arr=c,
                      rth_open=float(o[0]), price_1030=float(o[60]), rth_close=float(c[-1]),
                      first_hour_low=float(lo[0:60].min()), first_hour_high=float(hi[0:60].max())))
print(f"built {len(days):,} day records")

slip = SLIPPAGE_TICKS * TICK


def simulate_short(stop_kind, stop_pct):
    rows = []
    for rec in days:
        entry_raw = rec["price_1030"]
        if stop_kind is None:
            stop_level = None
        elif stop_kind == "pct":
            stop_level = entry_raw * (1 + stop_pct / 100.0)
        else:  # fhhigh
            stop_level = rec["first_hour_high"] + TICK

        hi = rec["high_arr"]
        stopped = False
        if stop_level is not None:
            seg_high = hi[60:390]
            hit = seg_high >= stop_level
            if hit.any():
                stopped = True
                exit_raw = stop_level
            else:
                exit_raw = rec["rth_close"]
        else:
            exit_raw = rec["rth_close"]

        entry_fill = entry_raw - slip
        exit_fill = exit_raw + slip
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE

        rows.append(dict(date=rec["date"], entry=entry_fill, exit=exit_fill, pnl=pnl,
                          stopped=stopped, rth_open=rec["rth_open"], price_1030=rec["price_1030"]))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    t["period"] = t["date"].apply(assign_period)
    t["year"] = t["date"].dt.year
    t["first_hour_up"] = t["price_1030"] > t["rth_open"]
    t["first_hour_down"] = t["price_1030"] < t["rth_open"]
    return t


def simulate_long(stop_kind, stop_pct):
    """Same as first_hour_test.py's simulate() - duplicated here (self-contained script) for
    the COMBINED section's long leg."""
    rows = []
    for rec in days:
        entry_raw = rec["price_1030"]
        if stop_kind is None:
            stop_level = None
        elif stop_kind == "pct":
            stop_level = entry_raw * (1 - stop_pct / 100.0)
        else:  # fhlow
            stop_level = rec["first_hour_low"] - TICK

        lo = rec["low_arr"]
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


# ================================================================================ SHORT STUDIES
STOP_VARIANTS = [
    ("No stop", None, None),
    ("Stop 0.25%", "pct", 0.25),
    ("Stop 0.5%", "pct", 0.5),
    ("Stop 1.0%", "pct", 1.0),
    ("Stop = first-hour high + 1 tick", "fhhigh", None),
]

GROUPS = [
    ("First hour DOWN (short entry)", lambda t: t[t["first_hour_down"]]),
    ("BASELINE (short every day)", lambda t: t),
    ("First hour UP (short, for contrast)", lambda t: t[t["first_hour_up"]]),
]

for stop_label, stop_kind, stop_pct in STOP_VARIANTS:
    hdr(f"SHORT - STOP VARIANT: {stop_label}")
    t = simulate_short(stop_kind, stop_pct)
    safe_name = stop_label.replace(" ", "_").replace("%", "pct").replace("=", "").replace("-", "").replace("+", "")
    t.to_csv(ROOT / "research" / f"first_hour_short_test_{safe_name}.csv", index=False)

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

# ================================================================================== COMBINED
hdr("COMBINED: long (UP days, FH-low-1tick stop) + short (DOWN days, FH-high+1tick stop)")
long_t = simulate_long("fhlow", None)
short_t = simulate_short("fhhigh", None)

long_leg = long_t[long_t["first_hour_up"]][["date", "pnl", "stopped", "period", "year"]].copy()
long_leg["side"] = "LONG"
short_leg = short_t[short_t["first_hour_down"]][["date", "pnl", "stopped", "period", "year"]].copy()
short_leg["side"] = "SHORT"
combined = pd.concat([long_leg, short_leg], ignore_index=True).sort_values("date")
combined.to_csv(ROOT / "research" / "first_hour_short_test_COMBINED.csv", index=False)

long_only = long_leg  # the long-only reference = the long leg alone (first_hour_test.py's best variant)

hdr("Summary - COMBINED vs LONG-ONLY (all periods combined)")
rows_out = []
for label, sub in [("COMBINED (long UP + short DOWN)", combined), ("LONG-ONLY (UP days only)", long_only)]:
    m = metrics(sub)
    rows_out.append(dict(Group=label, n=m["n"], Win_pct=m["win_rate"], PF=m["pf"],
                          Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"],
                          Avg_Win=m["avg_win"], Avg_Loss=m["avg_loss"], Pct_Stopped=m["pct_stopped"]))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("Period split - COMBINED vs LONG-ONLY")
rows_out = []
for label, sub in [("COMBINED", combined), ("LONG-ONLY", long_only)]:
    for p in ["2019-2022", "2023-2026"]:
        m = metrics(sub[sub["period"] == p])
        rows_out.append(dict(Group=label, Period=p, n=m["n"], Win_pct=m["win_rate"], PF=m["pf"],
                              Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"],
                              Pct_Stopped=m["pct_stopped"]))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("Net PnL by year - COMBINED vs LONG-ONLY")
year_table = {
    "COMBINED": combined.groupby("year")["pnl"].sum(),
    "LONG-ONLY": long_only.groupby("year")["pnl"].sum(),
}
print(pd.DataFrame(year_table).to_string())

print("\nAll CSVs saved to research/first_hour_short_test_*.csv")
