"""
VAULT TEST - RUN ONCE. RESEARCH ONLY - does not modify the dashboard, any strategy, or
research/cup_handle_v3_exit_lab.py. Entry-building and exit logic below are copied VERBATIM
from that script (build_pattern_entries, exit_target, exit_measured_move, simulate_stream) -
same v3 detection defaults, same cancel-OFF entries (find_pattern_entry_cancel_off), same
stop (D - 1 tick), same costs (commission $1/side, slippage 2 ticks, from research/
_cup_handle_v3_sim.py's module defaults, unchanged), same SMA20-shift fix already applied
there (not actually exercised by either exit tested here, since MEASURED_MOVE and TARGET_3R
are both fixed price targets with no MA20 involved at all).

ONE-TIME UNLOCK of the vault boundary for THIS test only: truncated to [2024-01-01, end of
frozen snapshot] - the OUT-OF-SAMPLE period never used in any prior research on this engine
(all prior work was truncated to [2019-01-01, 2023-12-31]). 15-minute timeframe only.

PRE-SET PASS CRITERIA (fixed BEFORE running, not to be changed after seeing results):
  PRIMARY (MEASURED_MOVE):  PASS if PF >= 1.10 AND net PnL > 0.
  SECONDARY (TARGET_3R):    PASS if PF >= 1.10 AND net PnL > 0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

from dashboard.data import resample_ohlcv  # noqa: E402
from dashboard.cup_handle import detect_cup_handle  # noqa: E402
from research._cup_handle_v3_sim import (find_pattern_entry_cancel_off,  # noqa: E402
                                           finalize_long, metrics, metrics_gross)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
OOS_START = pd.Timestamp("2024-01-01")  # one-time unlock for this test only
TF = "15m"
COARSE_MINUTES = 15

PASS_PF = 1.10


def hdr(t):
    print("\n" + "=" * 120 + f"\n{t}\n" + "=" * 120)


# ================================================================= LOAD (OOS window only)
hdr("DATA SNAPSHOT (ONE-TIME UNLOCK: [2024-01-01, end of frozen snapshot], 15m only)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist.")
df1m_raw = pd.read_parquet(SNAPSHOT)
df1m = df1m_raw[df1m_raw.index >= OOS_START].copy()
del df1m_raw
print(f"OOS 1m bars: {len(df1m):,}  range: {df1m.index.min()} -> {df1m.index.max()}")

idx1 = df1m.index
H1 = df1m["High"].to_numpy(float)
L1 = df1m["Low"].to_numpy(float)
C1 = df1m["Close"].to_numpy(float)
n1 = len(df1m)
rth1659 = (idx1.hour == 16) & (idx1.minute == 59)
pos1_of_ts = {ts: i for i, ts in enumerate(idx1)}

bars = resample_ohlcv(df1m, TF)


# ================================================================= BUILD PATTERN ENTRIES
# verbatim from research/cup_handle_v3_exit_lab.py: build_pattern_entries
def build_pattern_entries(tf, bars):
    idx = bars.index
    coarse_minutes = COARSE_MINUTES

    patterns = detect_cup_handle(bars, detection_version="v3")
    entries = []
    n_canceled = n_no_breakout = 0
    for p in patterns:
        e, reason = find_pattern_entry_cancel_off(p)
        if reason == "canceled":
            n_canceled += 1
            continue
        if e is None:
            n_no_breakout += 1
            continue
        breakout_tf_time = idx[e["entry_idx"]]
        entry_1m_pos = pos1_of_ts.get(breakout_tf_time)
        if entry_1m_pos is None:
            continue
        entry_1m_pos += coarse_minutes
        if entry_1m_pos >= n1:
            continue
        entries.append(dict(
            entry_1m_pos=entry_1m_pos, entry_time=idx1[entry_1m_pos], entry_raw=e["entry_raw"],
            stop_price=e["stop_price"], a_price=p["a_price"], b_price=p["b_price"],
            c_price=e["c_price"], d_price=e["d_price"],
            cup_duration_bars=p["cup_duration_bars"],
            handle_duration_bars=(e["entry_idx"] - e["c_idx"] - 1),
        ))
    entries.sort(key=lambda e: e["entry_1m_pos"])
    print(f"{tf}: {len(patterns):,} patterns -> {n_canceled:,} canceled, {n_no_breakout:,} "
          f"no-breakout, {len(entries):,} pattern entries")
    return entries


# verbatim from research/cup_handle_v3_exit_lab.py: exit_target
def exit_target(entry, mult):
    start, entry_raw, stop = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    r = entry_raw - stop
    target = entry_raw + mult * r
    for t in range(start, n1):
        if L1[t] <= stop:
            return t, stop, "STOP"
        if H1[t] >= target:
            return t, target, "TARGET"
        if rth1659[t]:
            return t, C1[t], "EOD"
    return n1 - 1, C1[n1 - 1], "EOD"


# verbatim from research/cup_handle_v3_exit_lab.py: exit_measured_move
def exit_measured_move(entry):
    start, entry_raw, stop = entry["entry_1m_pos"], entry["entry_raw"], entry["stop_price"]
    target = entry["c_price"] + (entry["a_price"] - entry["b_price"])
    for t in range(start, n1):
        if L1[t] <= stop:
            return t, stop, "STOP"
        if H1[t] >= target:
            return t, target, "TARGET"
        if rth1659[t]:
            return t, C1[t], "EOD"
    return n1 - 1, C1[n1 - 1], "EOD"


# verbatim from research/cup_handle_v3_exit_lab.py: simulate_stream
def simulate_stream(entries, exit_fn):
    trades = []
    last_exit_pos = -1
    for e in entries:
        if e["entry_1m_pos"] <= last_exit_pos:
            continue
        exit_pos, exit_raw, reason = exit_fn(e)
        pnl = finalize_long(e["entry_raw"], exit_raw)
        trade = dict(e)
        trade.update(exit_pos=exit_pos, exit_time=idx1[exit_pos], exit_raw=exit_raw,
                      exit_reason=reason, pnl=pnl, bars_in_trade=exit_pos - e["entry_1m_pos"])
        trades.append(trade)
        last_exit_pos = exit_pos
    return trades


hdr(f"TIMEFRAME {TF} - BUILDING ENTRIES (OOS window)")
entries = build_pattern_entries(TF, bars)

trades_mm = simulate_stream(entries, exit_measured_move)
trades_t3r = simulate_stream(entries, lambda e: exit_target(e, 3.0))


def report(name, trades, pass_pf):
    hdr(f"{name}  (n={len(trades):,})")
    m_net = metrics(trades)
    m_gross = metrics_gross(trades)
    print(f"  NET:   n={m_net['n']:,}  win_rate={m_net['win_rate']:.2f}%  pf={m_net['pf']:.3f}  "
          f"net=${m_net['net']:,.2f}  max_dd=${m_net['max_dd']:,.2f}")
    print(f"  GROSS: n={m_gross['n']:,}  win_rate={m_gross['win_rate']:.2f}%  "
          f"pf={m_gross['pf']:.3f}  net=${m_gross['net']:,.2f}  max_dd=${m_gross['max_dd']:,.2f}")

    by_year = {}
    for t in trades:
        y = t["entry_time"].year
        by_year.setdefault(y, []).append(t["pnl"])
    print("  By year (NET):")
    for y, pnls in sorted(by_year.items()):
        pnls = np.array(pnls)
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        gl = -losses.sum() if len(losses) else 0.0
        gw = wins.sum() if len(wins) else 0.0
        pf_y = (gw / gl) if gl > 0 else np.inf
        print(f"    {y}: n={len(pnls):,}  net=${pnls.sum():,.2f}  pf={pf_y:.3f}")

    passed = (m_net["pf"] >= pass_pf) and (m_net["net"] > 0)
    print(f"  PRE-SET CRITERIA: PF >= {pass_pf:.2f} AND net PnL > 0")
    print(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    return m_net, passed


hdr("VAULT TEST RESULTS - 15m, OOS [2024-01-01, end of frozen snapshot]")
m1, pass1 = report("PRIMARY: MEASURED_MOVE", trades_mm, PASS_PF)
m2, pass2 = report("SECONDARY: TARGET_3R", trades_t3r, PASS_PF)

hdr("SUMMARY")
print(f"  PRIMARY   (MEASURED_MOVE): {'PASS' if pass1 else 'FAIL'}  "
      f"(n={m1['n']}, pf={m1['pf']:.3f}, net=${m1['net']:,.2f})")
print(f"  SECONDARY (TARGET_3R):     {'PASS' if pass2 else 'FAIL'}  "
      f"(n={m2['n']}, pf={m2['pf']:.3f}, net=${m2['net']:,.2f})")

print("\nDone. Frozen snapshot used:", SNAPSHOT, "(OOS window [2024-01-01, end], run ONCE)")
