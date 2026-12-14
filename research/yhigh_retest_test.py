"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Studies breakouts of yesterday's RTH high/low, retest entries back at that level, a plain
breakout-entry comparison, and (high side only) a failed-breakout short.

DATA/CONVENTIONS: same as research/first_hour_test.py (restated, not imported - each research
script in this project is self-contained). MNQ 1-minute, 2019-2026, ET, RTH only (09:30-16:00).
MNQ = $2/point. Costs: commission 0.25/side, 2 ticks slippage/side (tick=0.25). "FULL TRADING
DAY" = exactly 390 consecutive RTH bars, not a contract-roll date. Bars labeled by start time:
"9:30 open"=Open of the 09:30:00 bar (local pos 0); "10:30 price"=Open of the 10:30:00 bar
(local pos 60); "16:00 close"=Close of the 15:59:00 bar (local pos 389).

YH = previous full day's RTH high. YL = previous full day's RTH low.

HIGH-SIDE EVENT:
  BREAK: first local pos (0..329, i.e. before 15:00) where High > YH. Days that OPEN above YH
    (gap) are excluded entirely from this study.
  RETEST: first local pos in (break_pos, break_pos+60] where Low <= YH. None if not found in
    that window - no retest trade that day (Trade A doesn't fire, Trade B still can).
  BREAK_HIGH (for Trades A/B) = max(High) from the break bar through the retest bar inclusive.
  FAILURE bar (for Trade C only, independent search): first local pos in (break_pos, break_pos
    +60] where Close < YH. BREAK_HIGH_C (Trade C's own stop basis) = max(High) from the break
    bar through the FAILURE bar inclusive - recomputed independently, NOT reused from the
    break-to-retest window, since the failure bar can occur later than the retest bar with a
    higher high made in between (the spec's "(highest high since the break)" for Trade C's stop
    is what establishes this).

TRADE A (RETEST ENTRY, long): limit buy at YH on the retest bar - filled ONLY if that bar's
  Low <= YH - 1 tick (the event-detection threshold is low<=YH, but the FILL condition is one
  tick stricter - a real limit order at YH is only guaranteed filled if price actually traded
  at-or-through YH-1tick). If the retest bar doesn't meet the fill condition, Trade A simply
  doesn't execute that day - no retry on a later bar (the retest is one specific event bar).
TRADE B (BREAKOUT ENTRY, long, comparison): stop buy at YH+1tick on the break bar itself -
  since the break bar's open is <= YH (gap days excluded) and its high > YH, this fills on
  essentially every break bar at exactly YH+1tick.

STOPS tested for A: entry*(1-STOP_PCT/100) for STOP_PCT in {0.25,0.5}; and (A only) the retest
  bar's own low - 1 tick. STOPS for B: the same two STOP_PCT variants only.
EXITS tested for A: 16:00 close; or take-profit at BREAK_HIGH (A only) - else 16:00 for B.
  Same-bar stop+target touch -> stop wins. Entry bar: TP counts only if close>=target (not a
  high touch) - same convention as every fixed-TP engine built this project.

ALSO MEASURED (no trade), for every day with a valid retest:
  DEPTH: once price is at the retest bar, how far below YH does price go (min Low from the
    retest bar through the bar that finally makes a new high above BREAK_HIGH, or through
    16:00 if that never happens) - median/p75/p90, points and % (of YH), by period only.
  RACE: starting the bar AFTER the retest, did price reach a new high above BREAK_HIGH before
    falling 0.25% below YH? Ties go to the down side (same convention as every race in this
    project).
  % of retest days (any day with a valid retest) that closed above YH.

TRADE C (FAILED BREAKOUT, short): only on days with a valid failure bar. Short at the NEXT
  bar's open (market). Stop = BREAK_HIGH_C + 1 tick. Exits: 16:00 close; TP = entry-(stop-entry)
  (1:1 R); TP = entry-2*(stop-entry) (1:2 R). Stop wins same-bar ties vs. TP. No mirror of this
  trade was requested (a failed-breakdown-short->long on the low side) - not built here.

LOW-SIDE EVENT mirrors the high side exactly (break<YL, gap-down days excluded, retest=first
  High>=YL within 60min, BREAK_LOW=min(Low) break-to-retest, Trade A=limit SELL at YL filled
  only if High>=YL+1tick, Trade B=stop SELL at YL-1tick on the break bar) - no Trade C mirror.

SPLITS for every trade-combo's report: 2019-2022 vs 2023-2026; break-time bucket (09:30-10:30,
  10:30-13:00, 13:00-15:00 - capped at 15:00 since breaks can't happen later); first-hour
  UP vs DOWN (same classification as first_hour_test.py: price_1030 vs rth_open).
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

BEFORE_1500_POS = 330  # local pos 330 = 15:00 ET
RETEST_WINDOW = 60


def hdr(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


def break_time_bucket(local_pos):
    if local_pos < 60:
        return "09:30-10:30 ET"
    if local_pos < 210:
        return "10:30-13:00 ET"
    return "13:00-15:00 ET"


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
print(f"full trading days: {len(full_day_dates):,} of {n_bars.index.size:,} calendar days with any RTH bar")

days = {}
for d in full_day_dates:
    day_df = rth[rth["date"] == d]
    days[d] = dict(
        open=day_df["Open"].to_numpy(dtype=float), high=day_df["High"].to_numpy(dtype=float),
        low=day_df["Low"].to_numpy(dtype=float), close=day_df["Close"].to_numpy(dtype=float),
    )
    r = days[d]
    r["rth_open"] = float(r["open"][0])
    r["rth_close"] = float(r["close"][-1])
    r["rth_high"] = float(r["high"].max())
    r["rth_low"] = float(r["low"].min())
    r["price_1030"] = float(r["open"][60])

date_list = full_day_dates
print(f"built {len(date_list):,} day records")


# ========================================================================= EVENT DETECTION
def detect_events(direction):
    """direction: 'high' (break above YH, retest, long) or 'low' (break below YL, retest, short)."""
    events = []
    for i in range(1, len(date_list)):
        d = date_list[i]
        prev_d = date_list[i - 1]
        rec = days[d]
        prev = days[prev_d]
        level = prev["rth_high"] if direction == "high" else prev["rth_low"]

        o, h, lo, c = rec["open"], rec["high"], rec["low"], rec["close"]

        is_gap = (o[0] > level) if direction == "high" else (o[0] < level)
        if is_gap:
            continue  # gap days excluded entirely from this study

        cross = (h > level) if direction == "high" else (lo < level)
        hits = np.where(cross[:BEFORE_1500_POS])[0]
        if len(hits) == 0:
            continue
        break_pos = int(hits[0])

        retest_end = min(390, break_pos + 1 + RETEST_WINDOW)
        if direction == "high":
            retest_hits = np.where(lo[break_pos + 1:retest_end] <= level)[0]
        else:
            retest_hits = np.where(h[break_pos + 1:retest_end] >= level)[0]
        retest_pos = break_pos + 1 + int(retest_hits[0]) if len(retest_hits) else None

        break_level_ab = None
        if retest_pos is not None:
            if direction == "high":
                break_level_ab = float(h[break_pos:retest_pos + 1].max())
            else:
                break_level_ab = float(lo[break_pos:retest_pos + 1].min())

        # Trade A fill condition (one tick stricter than the retest event itself)
        trade_a_fill_ok = False
        if retest_pos is not None:
            if direction == "high":
                trade_a_fill_ok = bool(lo[retest_pos] <= level - TICK)
            else:
                trade_a_fill_ok = bool(h[retest_pos] >= level + TICK)

        events.append(dict(
            date=d, level=level, break_pos=break_pos, retest_pos=retest_pos,
            break_level_ab=break_level_ab, trade_a_fill_ok=trade_a_fill_ok,
            break_time_bucket=break_time_bucket(break_pos),
            period=assign_period(d), first_hour_up=rec["price_1030"] > rec["rth_open"],
            first_hour_down=rec["price_1030"] < rec["rth_open"],
            rth_close=rec["rth_close"],
        ))
    ev = pd.DataFrame(events)
    ev["date"] = pd.to_datetime(ev["date"])
    return ev


hdr("DETECTING EVENTS")
ev_high = detect_events("high")
ev_low = detect_events("low")
print(f"HIGH-side: {len(ev_high):,} non-gap breaks before 15:00; "
      f"{ev_high['retest_pos'].notna().sum():,} with a valid retest within 60min")
print(f"LOW-side:  {len(ev_low):,} non-gap breaks before 15:00; "
      f"{ev_low['retest_pos'].notna().sum():,} with a valid retest within 60min")


# ============================================================================ EXIT SIMULATION
def find_exit_long(d, entry_pos, entry_price, stop_level, tp_level):
    rec = days[d]
    h, lo, c = rec["high"], rec["low"], rec["close"]
    n = 390
    if c[entry_pos] < stop_level:
        return entry_pos, float(c[entry_pos]), "STOP"
    if tp_level is not None and c[entry_pos] >= tp_level:
        return entry_pos, float(c[entry_pos]), "TP"
    for j in range(entry_pos + 1, n):
        hit_stop = lo[j] <= stop_level
        hit_tp = (tp_level is not None) and (h[j] >= tp_level)
        if hit_stop:
            return j, stop_level, "STOP"
        if hit_tp:
            return j, tp_level, "TP"
    return n - 1, float(c[n - 1]), "TIME"


def find_exit_short(d, entry_pos, entry_price, stop_level, tp_level):
    rec = days[d]
    h, lo, c = rec["high"], rec["low"], rec["close"]
    n = 390
    if c[entry_pos] > stop_level:
        return entry_pos, float(c[entry_pos]), "STOP"
    if tp_level is not None and c[entry_pos] <= tp_level:
        return entry_pos, float(c[entry_pos]), "TP"
    for j in range(entry_pos + 1, n):
        hit_stop = h[j] >= stop_level
        hit_tp = (tp_level is not None) and (lo[j] <= tp_level)
        if hit_stop:
            return j, stop_level, "STOP"
        if hit_tp:
            return j, tp_level, "TP"
    return n - 1, float(c[n - 1]), "TIME"


def simulate_trade_A(ev, direction, stop_kind, stop_pct):
    rows = []
    for _, row in ev.iterrows():
        if not row["trade_a_fill_ok"]:
            continue
        d = row["date"].date()
        rec = days[d]
        level = row["level"]
        retest_pos = int(row["retest_pos"])
        entry_raw = level
        if direction == "high":
            if stop_kind == "pct":
                stop_level = entry_raw * (1 - stop_pct / 100.0)
            else:
                stop_level = float(rec["low"][retest_pos]) - TICK
            tp_level = row["break_level_ab"]  # gated on/off by use_tp in build_trade_rows
        else:
            if stop_kind == "pct":
                stop_level = entry_raw * (1 + stop_pct / 100.0)
            else:
                stop_level = float(rec["high"][retest_pos]) + TICK
            tp_level = row["break_level_ab"]
        rows.append((d, retest_pos, entry_raw, stop_level, tp_level, row))
    return rows


def build_trade_rows(sim_rows, direction, use_tp, slip_sign):
    """slip_sign: +1 for long (slippage worsens = entry higher/exit lower), -1 for short."""
    out = []
    for d, entry_pos, entry_raw, stop_level, tp_level, row in sim_rows:
        tp = tp_level if use_tp else None
        if direction == "high":
            exit_pos, exit_raw, reason = find_exit_long(d, entry_pos, entry_raw, stop_level, tp)
            entry_fill = entry_raw + SLIP
            exit_fill = exit_raw - SLIP
            pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        else:
            exit_pos, exit_raw, reason = find_exit_short(d, entry_pos, entry_raw, stop_level, tp)
            entry_fill = entry_raw - SLIP
            exit_fill = exit_raw + SLIP
            pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        out.append(dict(date=d, pnl=pnl, reason=reason, period=row["period"],
                         break_time_bucket=row["break_time_bucket"],
                         first_hour_up=row["first_hour_up"], first_hour_down=row["first_hour_down"]))
    t = pd.DataFrame(out)
    if len(t):
        t["date"] = pd.to_datetime(t["date"])
    return t


def simulate_trade_B(ev, direction, stop_pct):
    rows = []
    for _, row in ev.iterrows():
        d = row["date"].date()
        level = row["level"]
        break_pos = int(row["break_pos"])
        entry_raw = (level + TICK) if direction == "high" else (level - TICK)
        if direction == "high":
            stop_level = entry_raw * (1 - stop_pct / 100.0)
            exit_pos, exit_raw, reason = find_exit_long(d, break_pos, entry_raw, stop_level, None)
            entry_fill = entry_raw + SLIP
            exit_fill = exit_raw - SLIP
            pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        else:
            stop_level = entry_raw * (1 + stop_pct / 100.0)
            exit_pos, exit_raw, reason = find_exit_short(d, break_pos, entry_raw, stop_level, None)
            entry_fill = entry_raw - SLIP
            exit_fill = exit_raw + SLIP
            pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        rows.append(dict(date=d, pnl=pnl, reason=reason, period=row["period"],
                          break_time_bucket=row["break_time_bucket"],
                          first_hour_up=row["first_hour_up"], first_hour_down=row["first_hour_down"]))
    t = pd.DataFrame(rows)
    if len(t):
        t["date"] = pd.to_datetime(t["date"])
    return t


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


def report_combo(label, t):
    hdr(label)
    m = metrics(t)
    print(f"OVERALL: n={m['n']}  win%={m['win_rate']:.2f}  PF={m['pf']:.3f}  net={m['net']:.2f}  "
          f"max_dd={m['max_dd']:.2f}  avg_pnl={m['avg_pnl']:.2f}")
    if len(t) == 0:
        return
    rows_out = []
    for p in ["2019-2022", "2023-2026"]:
        mm = metrics(t[t["period"] == p])
        rows_out.append(dict(Split="period", Value=p, **{k: mm[k] for k in ["n", "win_rate", "pf", "net", "max_dd", "avg_pnl"]}))
    for b in ["09:30-10:30 ET", "10:30-13:00 ET", "13:00-15:00 ET"]:
        mm = metrics(t[t["break_time_bucket"] == b])
        rows_out.append(dict(Split="break_time", Value=b, **{k: mm[k] for k in ["n", "win_rate", "pf", "net", "max_dd", "avg_pnl"]}))
    mm = metrics(t[t["first_hour_up"]])
    rows_out.append(dict(Split="first_hour", Value="UP", **{k: mm[k] for k in ["n", "win_rate", "pf", "net", "max_dd", "avg_pnl"]}))
    mm = metrics(t[t["first_hour_down"]])
    rows_out.append(dict(Split="first_hour", Value="DOWN", **{k: mm[k] for k in ["n", "win_rate", "pf", "net", "max_dd", "avg_pnl"]}))
    print(pd.DataFrame(rows_out).to_string(index=False))


# ================================================================================== TRADE A & B
all_trade_rows = []
for direction, ev in [("high", ev_high), ("low", ev_low)]:
    hdr(f"TRADE A - {direction.upper()} side (retest entry)")
    stop_specs = [("pct025", "pct", 0.25), ("pct05", "pct", 0.5), ("retestbar", "struct", None)]
    for stop_name, stop_kind, stop_pct in stop_specs:
        sim = simulate_trade_A(ev, direction, stop_kind, stop_pct)
        for use_tp, exit_name in [(False, "exit1600"), (True, "exitTP")]:
            t = build_trade_rows(sim, direction, use_tp, 1)
            combo = f"TradeA_{direction}_{stop_name}_{exit_name}"
            t["combo"] = combo
            all_trade_rows.append(t)
            report_combo(f"{combo}", t)

    hdr(f"TRADE B - {direction.upper()} side (breakout entry, comparison)")
    for stop_pct in [0.25, 0.5]:
        t = simulate_trade_B(ev, direction, stop_pct)
        combo = f"TradeB_{direction}_pct{stop_pct}"
        t["combo"] = combo
        all_trade_rows.append(t)
        report_combo(f"{combo}", t)

combined_ab = pd.concat(all_trade_rows, ignore_index=True)
combined_ab.to_csv(ROOT / "research" / "yhigh_retest_test_trades_AB.csv", index=False)

# ========================================================================== DEPTH + RACE (high)
hdr("DEPTH + RACE + CLOSED-ABOVE (HIGH side, days with a valid retest)")
depth_rows = []
race_hits = 0
race_total = 0
closed_above = 0
closed_total = 0
for _, row in ev_high[ev_high["retest_pos"].notna()].iterrows():
    d = row["date"].date()
    rec = days[d]
    h, lo = rec["high"], rec["low"]
    level = row["level"]
    break_high = row["break_level_ab"]
    retest_pos = int(row["retest_pos"])

    res_hits = np.where(h[retest_pos:] > break_high)[0]
    resolution_pos = retest_pos + int(res_hits[0]) if len(res_hits) else 389
    depth = level - float(lo[retest_pos:resolution_pos + 1].min())
    depth_rows.append(dict(date=d, period=row["period"], depth_pts=depth, depth_pct=100 * depth / level))

    race_total += 1
    target_dn = level * (1 - 0.25 / 100.0)
    race_window_h = h[retest_pos + 1:390]
    race_window_l = lo[retest_pos + 1:390]
    hit_up = race_window_h > break_high
    hit_dn = race_window_l <= target_dn
    hit = hit_up | hit_dn
    if hit.any():
        j = int(np.argmax(hit))
        if hit_up[j] and not hit_dn[j]:
            race_hits += 1
    closed_total += 1
    if row["rth_close"] > level:
        closed_above += 1

depth_df = pd.DataFrame(depth_rows)
depth_df.to_csv(ROOT / "research" / "yhigh_retest_test_depth_high.csv", index=False)
for p in ["2019-2022", "2023-2026"]:
    g = depth_df[depth_df["period"] == p]
    qp = g["depth_pts"].quantile([0.5, 0.75, 0.9])
    qpct = g["depth_pct"].quantile([0.5, 0.75, 0.9])
    print(f"[{p}] n={len(g)}  DEPTH pts median/p75/p90 = {qp.iloc[0]:.2f}/{qp.iloc[1]:.2f}/{qp.iloc[2]:.2f}  "
          f"DEPTH % median/p75/p90 = {qpct.iloc[0]:.3f}/{qpct.iloc[1]:.3f}/{qpct.iloc[2]:.3f}")
print(f"\n% retests where price made a new high above BREAK_HIGH before falling 0.25% below YH: "
      f"{100*race_hits/race_total:.2f}% (n={race_total})")
print(f"% retest days that closed above YH: {100*closed_above/closed_total:.2f}% (n={closed_total})")

# ======================================================================= TRADE C (high only)
hdr("TRADE C - FAILED BREAKOUT SHORT (high side only, no mirror requested)")
c_events = []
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
    c_events.append(dict(date=d, entry_pos=entry_pos, entry_raw=entry_raw, stop_c=stop_c,
                          break_pos=break_pos, period=assign_period(d),
                          break_time_bucket=break_time_bucket(break_pos),
                          first_hour_up=rec["price_1030"] > rec["rth_open"],
                          first_hour_down=rec["price_1030"] < rec["rth_open"]))

print(f"Trade C candidates (valid failure bar, before 15:00, room for next-bar entry): {len(c_events):,}")

c_all_rows = []
for exit_name, rr in [("exit1600", None), ("tp1R", 1.0), ("tp2R", 2.0)]:
    rows = []
    for ce in c_events:
        d = ce["date"]
        entry_raw = ce["entry_raw"]
        stop_level = ce["stop_c"]
        risk = stop_level - entry_raw
        tp_level = (entry_raw - rr * risk) if rr is not None else None
        exit_pos, exit_raw, reason = find_exit_short(d, ce["entry_pos"], entry_raw, stop_level, tp_level)
        entry_fill = entry_raw - SLIP
        exit_fill = exit_raw + SLIP
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
        rows.append(dict(date=d, pnl=pnl, reason=reason, period=ce["period"],
                          break_time_bucket=ce["break_time_bucket"],
                          first_hour_up=ce["first_hour_up"], first_hour_down=ce["first_hour_down"]))
    t = pd.DataFrame(rows)
    t["date"] = pd.to_datetime(t["date"])
    t["combo"] = f"TradeC_{exit_name}"
    c_all_rows.append(t)
    report_combo(f"TradeC_{exit_name}", t)

combined_c = pd.concat(c_all_rows, ignore_index=True)
combined_c.to_csv(ROOT / "research" / "yhigh_retest_test_trades_C.csv", index=False)

print("\nAll CSVs saved to research/yhigh_retest_test_*.csv")
