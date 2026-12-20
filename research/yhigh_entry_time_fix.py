"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Fixes a lookahead bug in research/yhigh_retest_test.py's first-hour UP/DOWN split for Trade B
and Trade C, and compares Trade B (breakout entry) against a plain "First Hour Momentum" entry
on the exact same days.

THE BUG: Trade B enters at the break bar itself (entry_pos = break_pos). The original first-hour
split conditioned every break on price_1030 regardless of whether the break happened before or
after 10:30 ET - for an early break (e.g. 09:45), that's conditioning the entry on information
(the 10:30 price) that doesn't exist yet at entry time. Same issue for Trade C (entry_pos =
failure_pos+1). FIX: restrict to entry_pos >= 60 (10:30 ET) before applying any first-hour
filter - the first-hour direction is then already known at the moment of entry.

Reuses (restated, not imported - self-contained, same as every research script this session)
the full-day filter, timestamp convention, event-detection logic and costs from
research/yhigh_retest_test.py and research/first_hour_test.py.

FOUR VERSIONS (Trade B, high=long / low=short, stop 0.5%, exit 16:00):
  V1: ALL breaks, any time, no filter (= the original yhigh_retest_test.py result).
  V2: breaks at/after 10:30 ET only, no directional filter.
  V3: breaks at/after 10:30 ET AND first-hour UP (long side) / DOWN (short side) - the
      lookahead-fixed conditional split.
  V4: First Hour Momentum (entry = 10:30 open, stop = first-hour low-1tick (long) / high+1tick
      (short), exit 16:00) computed on the EXACT SAME day-set as V3, for a direct comparison.

Also: Trade C (tp1R) UP vs DOWN, lookahead-fixed (entry_pos >= 60).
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
SLIP = SLIPPAGE_TICKS * TICK

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")

BEFORE_1500_POS = 330
RETEST_WINDOW = 60
ENTRY_1030_POS = 60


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
hdr("LOAD DATA + BUILD DAILY RTH FRAME")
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

days = {}
for d in full_day_dates:
    day_df = rth[rth["date"] == d]
    o = day_df["Open"].to_numpy(dtype=float)
    h = day_df["High"].to_numpy(dtype=float)
    lo = day_df["Low"].to_numpy(dtype=float)
    c = day_df["Close"].to_numpy(dtype=float)
    days[d] = dict(
        open=o, high=h, low=lo, close=c,
        rth_open=float(o[0]), rth_close=float(c[-1]), rth_high=float(h.max()), rth_low=float(lo.min()),
        price_1030=float(o[60]), first_hour_low=float(lo[0:60].min()), first_hour_high=float(h[0:60].max()),
    )
date_list = full_day_dates
print(f"full trading days: {len(date_list):,}")


# ================================================================== BREAK DETECTION (Trade B)
def detect_breaks(direction):
    events = []
    for i in range(1, len(date_list)):
        d = date_list[i]
        prev_d = date_list[i - 1]
        rec = days[d]
        prev = days[prev_d]
        level = prev["rth_high"] if direction == "high" else prev["rth_low"]
        o, h, lo = rec["open"], rec["high"], rec["low"]
        is_gap = (o[0] > level) if direction == "high" else (o[0] < level)
        if is_gap:
            continue
        cross = (h > level) if direction == "high" else (lo < level)
        hits = np.where(cross[:BEFORE_1500_POS])[0]
        if len(hits) == 0:
            continue
        break_pos = int(hits[0])
        events.append(dict(date=d, level=level, break_pos=break_pos, period=assign_period(d),
                            first_hour_up=rec["price_1030"] > rec["rth_open"],
                            first_hour_down=rec["price_1030"] < rec["rth_open"]))
    ev = pd.DataFrame(events)
    ev["date"] = pd.to_datetime(ev["date"])
    return ev


ev_high = detect_breaks("high")
ev_low = detect_breaks("low")
print(f"HIGH-side breaks: {len(ev_high):,}   LOW-side breaks: {len(ev_low):,}")


# ============================================================================ TRADE B (0.5% stop)
def find_exit_long(d, entry_pos, stop_level, tp_level=None):
    rec = days[d]
    h, lo, c = rec["high"], rec["low"], rec["close"]
    if c[entry_pos] < stop_level:
        return float(c[entry_pos]), "STOP"
    if tp_level is not None and c[entry_pos] >= tp_level:
        return float(c[entry_pos]), "TP"
    for j in range(entry_pos + 1, 390):
        if lo[j] <= stop_level:
            return stop_level, "STOP"
        if tp_level is not None and h[j] >= tp_level:
            return tp_level, "TP"
    return float(c[389]), "TIME"


def find_exit_short(d, entry_pos, stop_level, tp_level=None):
    rec = days[d]
    h, lo, c = rec["high"], rec["low"], rec["close"]
    if c[entry_pos] > stop_level:
        return float(c[entry_pos]), "STOP"
    if tp_level is not None and c[entry_pos] <= tp_level:
        return float(c[entry_pos]), "TP"
    for j in range(entry_pos + 1, 390):
        if h[j] >= stop_level:
            return stop_level, "STOP"
        if tp_level is not None and lo[j] <= tp_level:
            return tp_level, "TP"
    return float(c[389]), "TIME"


def simulate_trade_B(ev, direction, stop_pct=0.5):
    rows = []
    for _, row in ev.iterrows():
        d = row["date"].date()
        level = row["level"]
        break_pos = int(row["break_pos"])
        entry_raw = (level + TICK) if direction == "high" else (level - TICK)
        if direction == "high":
            stop_level = entry_raw * (1 - stop_pct / 100.0)
            exit_raw, reason = find_exit_long(d, break_pos, stop_level)
            entry_fill = entry_raw + SLIP
            exit_fill = exit_raw - SLIP
            pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        else:
            stop_level = entry_raw * (1 + stop_pct / 100.0)
            exit_raw, reason = find_exit_short(d, break_pos, stop_level)
            entry_fill = entry_raw - SLIP
            exit_fill = exit_raw + SLIP
            pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        rows.append(dict(date=d, entry_pos=break_pos, pnl=pnl, period=row["period"],
                          first_hour_up=row["first_hour_up"], first_hour_down=row["first_hour_down"]))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    return t


tb_high = simulate_trade_B(ev_high, "high", 0.5)
tb_low = simulate_trade_B(ev_low, "low", 0.5)


# ================================================================================ TRADE C (tp1R)
def detect_trade_c():
    rows = []
    for i in range(1, len(date_list)):
        d = date_list[i]
        prev_d = date_list[i - 1]
        rec = days[d]
        prev = days[prev_d]
        level = prev["rth_high"]
        o, h, lo, c = rec["open"], rec["high"], rec["low"], rec["close"]
        if o[0] > level:
            continue
        hits = np.where((h > level)[:BEFORE_1500_POS])[0]
        if len(hits) == 0:
            continue
        break_pos = int(hits[0])
        fail_end = min(390, break_pos + 1 + RETEST_WINDOW)
        fail_hits = np.where(c[break_pos + 1:fail_end] < level)[0]
        if len(fail_hits) == 0:
            continue
        failure_pos = break_pos + 1 + int(fail_hits[0])
        if failure_pos + 1 >= 390:
            continue
        break_high_c = float(h[break_pos:failure_pos + 1].max())
        entry_pos = failure_pos + 1
        entry_raw = float(o[entry_pos])
        stop_c = break_high_c + TICK
        risk = stop_c - entry_raw
        tp_level = entry_raw - 1.0 * risk
        exit_raw, reason = find_exit_short(d, entry_pos, stop_c, tp_level)
        entry_fill = entry_raw - SLIP
        exit_fill = exit_raw + SLIP
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        rows.append(dict(date=d, entry_pos=entry_pos, pnl=pnl, period=assign_period(d),
                          first_hour_up=rec["price_1030"] > rec["rth_open"],
                          first_hour_down=rec["price_1030"] < rec["rth_open"]))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    return t


tc = detect_trade_c()


# ==================================================================================== METRICS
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


def report(label, sub):
    m = metrics(sub)
    rows_out = [dict(Period="ALL", **{k: m[k] for k in ["n", "win_rate", "pf", "net", "max_dd", "avg_pnl"]})]
    for p in ["2019-2022", "2023-2026"]:
        mm = metrics(sub[sub["period"] == p])
        rows_out.append(dict(Period=p, **{k: mm[k] for k in ["n", "win_rate", "pf", "net", "max_dd", "avg_pnl"]}))
    print(f"\n-- {label} --")
    print(pd.DataFrame(rows_out).to_string(index=False))


# =========================================================================== LOOKAHEAD FIX: TRADE C
hdr("LOOKAHEAD FIX - TRADE C (tp1R), entry_pos >= 60 (10:30 ET) only")
tc_fixed = tc[tc["entry_pos"] >= ENTRY_1030_POS]
print(f"Trade C events: {len(tc)} total, {len(tc_fixed)} with entry at/after 10:30 "
      f"({len(tc)-len(tc_fixed)} dropped for lookahead)")
report("Trade C (tp1R) - first hour UP", tc_fixed[tc_fixed["first_hour_up"]])
report("Trade C (tp1R) - first hour DOWN", tc_fixed[tc_fixed["first_hour_down"]])

# ======================================================================= MOMENTUM (for V4)
def momentum_trades(direction, date_subset):
    rows = []
    for d in date_subset:
        rec = days[d]
        entry_raw = rec["price_1030"]
        if direction == "high":
            stop_level = rec["first_hour_low"] - TICK
            exit_raw, reason = find_exit_long(d, ENTRY_1030_POS, stop_level)
            entry_fill = entry_raw + SLIP
            exit_fill = exit_raw - SLIP
            pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        else:
            stop_level = rec["first_hour_high"] + TICK
            exit_raw, reason = find_exit_short(d, ENTRY_1030_POS, stop_level)
            entry_fill = entry_raw - SLIP
            exit_fill = exit_raw + SLIP
            pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        rows.append(dict(date=d, pnl=pnl, period=assign_period(d)))
    t = pd.DataFrame(rows)
    if len(t):
        t["date"] = pd.to_datetime(t["date"])
    return t


# ==================================================================================== 4 VERSIONS
all_csv_rows = []
for direction, tb, dir_label in [("high", tb_high, "LONG"), ("low", tb_low, "SHORT")]:
    hdr(f"TRADE B {dir_label} ({direction} side) - 4 VERSIONS")

    v1 = tb.copy()
    v1["version"] = "V1_all"
    report(f"V1: ALL breaks, any time, no filter ({dir_label})", v1)

    v2 = tb[tb["entry_pos"] >= ENTRY_1030_POS].copy()
    v2["version"] = "V2_after1030_nofilter"
    report(f"V2: breaks >=10:30 ET, no directional filter ({dir_label})", v2)

    dir_mask = v2["first_hour_up"] if direction == "high" else v2["first_hour_down"]
    v3 = v2[dir_mask].copy()
    v3["version"] = "V3_after1030_directional"
    fh_label = "first-hour UP" if direction == "high" else "first-hour DOWN"
    report(f"V3: breaks >=10:30 ET AND {fh_label} ({dir_label})", v3)

    v3_dates = set(v3["date"].dt.date)
    v4 = momentum_trades(direction, v3_dates)
    v4["version"] = "V4_momentum_same_days"
    report(f"V4: First Hour Momentum, SAME days as V3 ({dir_label})", v4)

    for v, label in [(v1, "V1_all"), (v2, "V2_after1030_nofilter"),
                      (v3, "V3_after1030_directional"), (v4, "V4_momentum_same_days")]:
        vv = v.copy()
        vv["trade_type"] = f"TradeB_{direction}"
        vv["version"] = label
        all_csv_rows.append(vv[["date", "pnl", "period", "trade_type", "version"]])

combined = pd.concat(all_csv_rows, ignore_index=True)
combined.to_csv(ROOT / "research" / "yhigh_entry_time_fix_versions.csv", index=False)
tc_fixed.to_csv(ROOT / "research" / "yhigh_entry_time_fix_tradeC.csv", index=False)
print("\nAll CSVs saved to research/yhigh_entry_time_fix_*.csv")
