"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Trade simulation for Cup & Handle V3 (dashboard/cup_handle.py, detect_cup_handle(detection_
version="v3"), CURRENT defaults as already shipped) vs a naive zigzag-swing-breakout baseline.
LONG only. See research/_cup_handle_v3_sim.py for the shared D-confirm/cancel/entry simulator,
the two MA20 exits, and the cost/metrics helpers - this script wires them together and reports.

VAULT RULE: the FROZEN SNAPSHOT, truncated to [2019-01-01, 2023-12-31] immediately after
loading - nothing from 2024 onward ever enters any computation or gets printed. Costs:
commission $1/side, slippage 2 ticks, MNQ=$2/point (see _cup_handle_v3_sim.py). Timeframes:
1m, 5m, 15m.

D CANCEL RULE: OFF (research/cup_handle_v3_cancel_sensitivity.py found it canceled 7 of the
user's own 15 GOOD examples, with a 2-tick tolerance not fixing a single one - the rule itself,
not just its tolerance, needs rework before it's trustworthy) - uses find_pattern_entry_cancel_
off, i.e. the shared v3 detector's OWN (non-causal) D and E, same as the live chart.

EXIT: EXIT 2 only (MA20 break, active only after price has traded 10 points above entry) - the
only exit reported now.

BASELINE: every confirmed zigzag swing high (same K=1.0 as the pattern detector uses) - no
cup/handle shape filtering at all. Entry = breakout above the swing high (+1 tick, same cost
model), stop = lowest low strictly between the swing and the breakout bar, minus 1 tick (no
trade if there are zero bars between them to measure a stop from). Same two exits, same
one-trade-at-a-time rule, independent trade stream from the pattern trades - isolates whether
the cup/handle shape adds anything over a plain breakout.

ONE OPEN TRADE AT A TIME, per timeframe, determined separately for pattern vs baseline and
separately for EXIT 1 vs EXIT 2 (a faster exit frees the next slot sooner - itself meaningful,
not noise) - entries are processed in chronological order of their (own-timeframe) breakout bar,
and a candidate is skipped entirely if its 1-minute entry position would fall before the
previous trade (of that same stream) has already exited.

REPORT: per (timeframe x exit x pattern/baseline): trades, win rate, PF, net PnL, max drawdown,
avg win $, avg loss $, avg bars in trade, median R (points, i.e. the median raw point move
exit-entry, not a risk-multiple - the user asked for it "in points") - both GROSS (no costs,
raw point move x multiplier) and NET (full cost model). Split 2019-2021 vs 2022-2023, plus net
PnL by calendar year. Then, for the better exit per timeframe (by NET PnL, pattern stream),
breakdowns by MA20-support (|d_dist_from_sma20_atr| <= 0.25 = "sits on SMA20"), handle length
buckets, cup length quintiles, and time-of-day (entry time). Finally, 5 sample trades with full
entry/stop/warning/exit detail in ET and Israel time.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)

from dashboard.data import resample_ohlcv  # noqa: E402
from dashboard.cup_handle import (detect_cup_handle, atr_wilder, _detect_swings,  # noqa: E402
                                   K_DEFAULT, ATR_LENGTH_DEFAULT)
from research._cup_handle_v3_sim import (find_pattern_entry_cancel_off,  # noqa: E402
                                           build_tf_sma20_on_1m, simulate_exit, finalize_long,
                                           metrics, metrics_gross, session_of, TICK)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VAULT_START = pd.Timestamp("2019-01-01")
VAULT_END = pd.Timestamp("2024-01-01")  # exclusive upper bound - nothing from 2024 onward
TIMEFRAMES = ["1m", "5m", "15m"]
COARSE_MINUTES = {"1m": 1, "5m": 5, "15m": 15}

P1_START, P1_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
P2_START, P2_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")


def hdr(t):
    print("\n" + "=" * 140 + f"\n{t}\n" + "=" * 140)


def assign_period(d):
    d = pd.Timestamp(d)
    if P1_START <= d <= P1_END:
        return "2019-2021"
    if P2_START <= d <= P2_END:
        return "2022-2023"
    return None


def to_il(ts):
    return ts.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward") \
              .tz_convert("Asia/Jerusalem").tz_localize(None)


# ================================================================= LOAD + VAULT-TRUNCATE
hdr("DATA SNAPSHOT (VAULT RULE: truncated to [2019-01-01, 2023-12-31] before any computation)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist.")
df1m_raw = pd.read_parquet(SNAPSHOT)
df1m = df1m_raw[(df1m_raw.index >= VAULT_START) & (df1m_raw.index < VAULT_END)].copy()
del df1m_raw
print(f"Vault-truncated 1m bars: {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

idx1 = df1m.index
H1 = df1m["High"].to_numpy(float)
L1 = df1m["Low"].to_numpy(float)
C1 = df1m["Close"].to_numpy(float)
n1 = len(df1m)
rth1659 = (idx1.hour == 16) & (idx1.minute == 59)
pos1_of_ts = {ts: i for i, ts in enumerate(idx1)}


def build_entries(tf, bars):
    """Returns (pattern_entries, baseline_entries, canceled_count, no_breakout_count) for one
    timeframe - each entry dict carries everything needed for exit simulation and the later
    grouping breakdowns."""
    O = bars["Open"].to_numpy(float)
    H = bars["High"].to_numpy(float)
    L = bars["Low"].to_numpy(float)
    C = bars["Close"].to_numpy(float)
    idx = bars.index
    n = len(bars)
    coarse_minutes = COARSE_MINUTES[tf]

    patterns = detect_cup_handle(bars, detection_version="v3")
    print(f"{tf}: {len(patterns):,} v3 patterns detected (current defaults)")

    canceled_count = 0
    no_breakout_count = 0
    pattern_entries = []
    for p in patterns:
        e, reason = find_pattern_entry_cancel_off(p)
        if reason == "canceled":
            canceled_count += 1
            continue
        if e is None:
            no_breakout_count += 1
            continue
        breakout_tf_time = idx[e["entry_idx"]]
        entry_1m_pos = pos1_of_ts.get(breakout_tf_time)
        if entry_1m_pos is None:
            continue
        entry_1m_pos += coarse_minutes  # first 1m bar AFTER the breakout tf-bar fully elapses
        if entry_1m_pos >= n1:
            continue
        pattern_entries.append(dict(
            kind="PATTERN", a_idx=e["a_idx"], c_idx=e["c_idx"], c_price=e["c_price"],
            d_idx=e["d_idx"], d_price=e["d_price"], stop_price=e["stop_price"],
            breakout_time=breakout_tf_time, entry_1m_pos=entry_1m_pos,
            entry_time=idx1[entry_1m_pos], entry_raw=e["entry_raw"],
            cup_duration_bars=p["cup_duration_bars"],
            handle_duration_bars=(e["entry_idx"] - e["c_idx"] - 1),
            d_dist_from_sma20_atr=p.get("d_dist_from_sma20_atr", np.nan),
        ))
    pattern_entries.sort(key=lambda e: e["entry_1m_pos"])
    print(f"{tf}: {canceled_count:,} canceled, {no_breakout_count:,} no-breakout, "
          f"{len(pattern_entries):,} pattern entries")

    atr = atr_wilder(bars, ATR_LENGTH_DEFAULT).to_numpy(float)
    pos, price, is_high = _detect_swings(H, L, atr, K_DEFAULT)
    baseline_entries = []
    for li in np.where(is_high)[0]:
        s_idx, s_price = int(pos[li]), float(price[li])
        trigger_t = None
        t_limit = min(s_idx + 1 + 2000, n)
        for t in range(s_idx + 1, t_limit):
            if H[t] > s_price:
                trigger_t = t
                break
        if trigger_t is None or trigger_t <= s_idx + 1:
            continue
        between = L[s_idx + 1:trigger_t]
        d_price = float(between.min())
        stop_price = d_price - TICK
        breakout_tf_time = idx[trigger_t]
        entry_1m_pos = pos1_of_ts.get(breakout_tf_time)
        if entry_1m_pos is None:
            continue
        entry_1m_pos += coarse_minutes
        if entry_1m_pos >= n1:
            continue
        baseline_entries.append(dict(
            kind="BASELINE", s_idx=s_idx, s_price=s_price, stop_price=stop_price,
            breakout_time=breakout_tf_time, entry_1m_pos=entry_1m_pos,
            entry_time=idx1[entry_1m_pos], entry_raw=s_price + TICK,
        ))
    baseline_entries.sort(key=lambda e: e["entry_1m_pos"])
    print(f"{tf}: {len(baseline_entries):,} baseline entries")
    return pattern_entries, baseline_entries, canceled_count, no_breakout_count


def simulate_stream(entries, sma_on_1m, require_arm_points):
    trades = []
    last_exit_pos = -1
    for e in entries:
        if e["entry_1m_pos"] <= last_exit_pos:
            continue
        exit_pos, exit_raw, reason = simulate_exit(
            e["entry_1m_pos"], e["entry_raw"], e["stop_price"], idx1, H1, L1, C1,
            sma_on_1m, rth1659, n1, require_arm_points=require_arm_points)
        pnl = finalize_long(e["entry_raw"], exit_raw)
        trade = dict(e)
        trade.update(exit_pos=exit_pos, exit_time=idx1[exit_pos], exit_raw=exit_raw,
                      exit_reason=reason, pnl=pnl, bars_in_trade=exit_pos - e["entry_1m_pos"],
                      session=session_of(e["entry_time"]))
        trades.append(trade)
        last_exit_pos = exit_pos
    return trades


EXIT_NAMES = ["EXIT2_MA20_BREAK_AFTER_10PTS"]  # EXIT 2 only, per this task's request
ARM_POINTS = {"EXIT1_MA20_BREAK": None, "EXIT2_MA20_BREAK_AFTER_10PTS": 10.0}

all_results = []
pattern_trades_by_tf_exit = {}
baseline_trades_by_tf_exit = {}
cancel_counts = {}

for tf in TIMEFRAMES:
    hdr(f"TIMEFRAME {tf} - BUILDING ENTRIES")
    bars = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    pattern_entries, baseline_entries, n_canceled, n_no_breakout = build_entries(tf, bars)
    cancel_counts[tf] = dict(canceled=n_canceled, no_breakout=n_no_breakout,
                              total_patterns=n_canceled + n_no_breakout + len(pattern_entries))

    sma_on_1m = build_tf_sma20_on_1m(bars, idx1, tf_minutes=COARSE_MINUTES[tf]).to_numpy(float)

    pattern_trades_by_tf_exit[tf] = {}
    baseline_trades_by_tf_exit[tf] = {}
    for exit_name in EXIT_NAMES:
        arm = ARM_POINTS[exit_name]
        p_trades = simulate_stream(pattern_entries, sma_on_1m, arm)
        b_trades = simulate_stream(baseline_entries, sma_on_1m, arm)
        pattern_trades_by_tf_exit[tf][exit_name] = p_trades
        baseline_trades_by_tf_exit[tf][exit_name] = b_trades

        for kind, trades in [("PATTERN", p_trades), ("BASELINE", b_trades)]:
            for period in ["ALL", "2019-2021", "2022-2023"]:
                sub = trades if period == "ALL" else [t for t in trades if assign_period(t["entry_time"]) == period]
                m_net = metrics(sub)
                m_gross = metrics_gross(sub)
                all_results.append(dict(timeframe=tf, exit=exit_name, kind=kind, period=period,
                                         cost="NET", **m_net))
                all_results.append(dict(timeframe=tf, exit=exit_name, kind=kind, period=period,
                                         cost="GROSS", **m_gross))

hdr("CANCELED PATTERNS - per timeframe")
cancel_df = pd.DataFrame([dict(timeframe=tf, **v) for tf, v in cancel_counts.items()])
print(cancel_df.to_string(index=False))
cancel_df.to_csv(ROOT / "research" / "cup_handle_v3_trade_test_cancel_counts.csv", index=False)

hdr("MAIN REPORT - pattern vs baseline, per timeframe x exit x period x cost")
results_df = pd.DataFrame(all_results)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
for tf in TIMEFRAMES:
    hdr(f"[{tf}] RESULTS")
    print(results_df[results_df["timeframe"] == tf].drop(columns=["timeframe"]).to_string(index=False))
results_df.to_csv(ROOT / "research" / "cup_handle_v3_trade_test_results.csv", index=False)
print("\nSaved research/cup_handle_v3_trade_test_results.csv")

hdr("NET PNL BY CALENDAR YEAR - pattern vs baseline, per timeframe x exit")
year_rows = []
for tf in TIMEFRAMES:
    for exit_name in EXIT_NAMES:
        for kind, trades_dict in [("PATTERN", pattern_trades_by_tf_exit), ("BASELINE", baseline_trades_by_tf_exit)]:
            trades = trades_dict[tf][exit_name]
            by_year = {}
            for t in trades:
                y = t["entry_time"].year
                by_year.setdefault(y, []).append(t["pnl"])
            for y, pnls in sorted(by_year.items()):
                year_rows.append(dict(timeframe=tf, exit=exit_name, kind=kind, year=y,
                                       trades=len(pnls), net=float(np.sum(pnls))))
year_df = pd.DataFrame(year_rows)
print(year_df.to_string(index=False))
year_df.to_csv(ROOT / "research" / "cup_handle_v3_trade_test_by_year.csv", index=False)
print("\nSaved research/cup_handle_v3_trade_test_by_year.csv")

hdr("BETTER EXIT PER TIMEFRAME (highest NET PnL, pattern stream, ALL period) - breakdowns")
better_exit_by_tf = {}
for tf in TIMEFRAMES:
    sub = results_df[(results_df["timeframe"] == tf) & (results_df["kind"] == "PATTERN") &
                      (results_df["period"] == "ALL") & (results_df["cost"] == "NET")]
    if sub.empty or sub["n"].sum() == 0:
        print(f"\n[{tf}] no pattern trades at all - skipping breakdowns")
        continue
    best_row = sub.loc[sub["net"].idxmax()]
    best_exit = best_row["exit"]
    better_exit_by_tf[tf] = best_exit
    print(f"\n[{tf}] BETTER EXIT: {best_exit}  (n={int(best_row['n'])}, PF={best_row['pf']:.3f}, "
          f"net=${best_row['net']:,.2f})")
    trades = pattern_trades_by_tf_exit[tf][best_exit]
    if not trades:
        continue
    tdf = pd.DataFrame(trades)

    # MA20 support yes/no
    ma20_yes = tdf[tdf["d_dist_from_sma20_atr"].abs() <= 0.25]
    ma20_no = tdf[tdf["d_dist_from_sma20_atr"].abs() > 0.25]
    print("  [MA20 support]")
    for label, g in [("YES (|dist|<=0.25 ATR)", ma20_yes), ("NO", ma20_no)]:
        m = metrics(g.to_dict("records"))
        print(f"    {label}: n={m['n']} pf={m['pf']:.3f} net=${m['net']:,.2f}")

    # handle length buckets
    print("  [handle length]")
    buckets = [("2-3", (2, 3)), ("4-6", (4, 6)), ("7-12", (7, 12))]
    for label, (lo, hi) in buckets:
        g = tdf[(tdf["handle_duration_bars"] >= lo) & (tdf["handle_duration_bars"] <= hi)]
        m = metrics(g.to_dict("records"))
        print(f"    {label}: n={m['n']} pf={m['pf']:.3f} net=${m['net']:,.2f}")

    # cup length quintiles
    print("  [cup length quintiles]")
    valid = tdf["cup_duration_bars"].dropna()
    if len(valid) >= 10:
        try:
            groups = pd.qcut(valid, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
            tdf_g = tdf.loc[valid.index].copy()
            tdf_g["_q"] = groups.astype(str)
            for g_name, gsub in tdf_g.groupby("_q"):
                m = metrics(gsub.to_dict("records"))
                print(f"    {g_name}: n={m['n']} pf={m['pf']:.3f} net=${m['net']:,.2f}")
        except ValueError:
            print("    could not form quintiles (too many duplicate cup lengths)")
    else:
        print(f"    not enough trades ({len(valid)}) for quintiles")

    # time of day
    print("  [time of day]")
    order = ["18:00-03:00", "03:00-09:30", "09:30-10:30", "10:30-16:00"]
    for s in order:
        g = tdf[tdf["session"] == s]
        m = metrics(g.to_dict("records"))
        print(f"    {s}: n={m['n']} pf={m['pf']:.3f} net=${m['net']:,.2f}")

hdr("HANDLE LENGTH BREAKDOWN (2-3 / 4-6 / 7-12 bars) x PERIOD x GROSS/NET - PATTERN only, EXIT2")
handle_period_rows = []
for tf in TIMEFRAMES:
    trades = pattern_trades_by_tf_exit[tf]["EXIT2_MA20_BREAK_AFTER_10PTS"]
    if not trades:
        print(f"\n[{tf}] no pattern trades - skipping")
        continue
    tdf = pd.DataFrame(trades)
    for label, (lo, hi) in [("2-3", (2, 3)), ("4-6", (4, 6)), ("7-12", (7, 12))]:
        g_all = tdf[(tdf["handle_duration_bars"] >= lo) & (tdf["handle_duration_bars"] <= hi)]
        for period in ["2019-2021", "2022-2023"]:
            g = g_all[g_all["entry_time"].apply(lambda t: assign_period(t) == period)]
            recs = g.to_dict("records")
            m_net = metrics(recs)
            m_gross = metrics_gross(recs)
            handle_period_rows.append(dict(timeframe=tf, handle_len=label, period=period,
                                            cost="NET", **m_net))
            handle_period_rows.append(dict(timeframe=tf, handle_len=label, period=period,
                                            cost="GROSS", **m_gross))

handle_period_df = pd.DataFrame(handle_period_rows)
print(handle_period_df.to_string(index=False))
handle_period_df.to_csv(ROOT / "research" / "cup_handle_v3_trade_test_handle_length_by_period.csv",
                         index=False)
print("\nSaved research/cup_handle_v3_trade_test_handle_length_by_period.csv")

hdr("QUESTION: is the 4-6 bar handle the best group on ALL three timeframes, in BOTH periods?")
# "best" judged by NET PF per (timeframe, period) among the three handle-length buckets -
# PF (not net $) is the fair comparator across groups whose trade counts differ.
net_rows = handle_period_df[handle_period_df["cost"] == "NET"]
all_best = True
for tf in TIMEFRAMES:
    for period in ["2019-2021", "2022-2023"]:
        sub = net_rows[(net_rows["timeframe"] == tf) & (net_rows["period"] == period)]
        if sub.empty or sub["n"].sum() == 0:
            print(f"  [{tf} / {period}] no trades in any handle-length bucket - can't judge")
            all_best = False
            continue
        best_row = sub.loc[sub["pf"].idxmax()]
        is_4_6_best = best_row["handle_len"] == "4-6"
        if not is_4_6_best:
            all_best = False
        print(f"  [{tf} / {period}] best bucket by PF: {best_row['handle_len']} "
              f"(n={int(best_row['n'])}, pf={best_row['pf']:.3f}, net=${best_row['net']:,.2f})"
              f"  {'<- 4-6' if is_4_6_best else ''}")
print(f"\nANSWER: {'YES' if all_best else 'NO'} - 4-6 bars is "
      f"{'the best handle-length bucket (by NET PF) on every timeframe, in both periods' if all_best else 'NOT consistently the best handle-length bucket across all timeframes/periods'}.")

hdr("5 SAMPLE TRADES (pattern stream, better exit per timeframe, spread across timeframes)")
samples = []
for tf in TIMEFRAMES:
    if tf not in better_exit_by_tf:
        continue
    trades = pattern_trades_by_tf_exit[tf][better_exit_by_tf[tf]]
    if trades:
        step = max(1, len(trades) // 2)
        for i in range(0, len(trades), step):
            samples.append(dict(timeframe=tf, exit=better_exit_by_tf[tf], **trades[i]))
            if len([s for s in samples if s["timeframe"] == tf]) >= 2:
                break

samples = samples[:5]
for s in samples:
    print(f"\n--- {s['timeframe']} / {s['exit']} ---")
    print(f"  C: {s['c_idx'] if 'c_idx' in s else 'n/a'}  price={s.get('c_price', 'n/a')}")
    print(f"  D: {s['d_idx'] if 'd_idx' in s else 'n/a'} price={s.get('d_price', 'n/a')}  "
          f"stop={s['stop_price']:.2f}")
    print(f"  Entry: {s['entry_time']} ET / {to_il(s['entry_time'])} IL  price={s['entry_raw']:.2f}")
    print(f"  Exit: {s['exit_time']} ET / {to_il(s['exit_time'])} IL  price={s['exit_raw']:.2f}  "
          f"reason={s['exit_reason']}")
    print(f"  PnL: ${s['pnl']:,.2f}   bars_in_trade={s['bars_in_trade']}")

print("\nDone. Frozen snapshot used:", SNAPSHOT, "(vault-truncated to [2019-01-01, 2023-12-31])")
