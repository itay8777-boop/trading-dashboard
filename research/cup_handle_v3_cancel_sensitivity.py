"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Checks the D CONFIRMATION AND CANCEL rule (research/_cup_handle_v3_sim.py) before trusting it,
per the follow-up request: three versions side by side -
  - D_CANCEL_TOLERANCE = 0 ticks (the literal rule as first stated)
  - D_CANCEL_TOLERANCE = 2 ticks (price may dip up to 2 ticks below D without canceling)
  - cancel rule OFF (D simply keeps moving down, no cancel concept - the chart's own existing,
    non-causal behavior; see find_pattern_entry_cancel_off in the shared sim module)

PART 1: full trade-test metrics (vault 2019-2023, same frozen snapshot, same costs, same
EXIT1_MA20_BREAK exit - used uniformly across all three versions here so the comparison isolates
only the cancel rule's effect, not an exit choice) for each of the three versions, per
timeframe, pattern stream only (baseline has no D/handle/cancel concept - unaffected by this).

PART 2: for the user's 15 GOOD marked examples (all 2026 dates - OUTSIDE the vault window, so
this part uses the LIVE data feed, same as every prior GOOD/BAD example check in this
engagement, NOT the frozen snapshot), which ones would be CANCELED under tolerance=0 and
tolerance=2 (trivially none under "OFF", by definition) - reported per example.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

from dashboard.data import resample_ohlcv, load_full_history  # noqa: E402
from dashboard.cup_handle import detect_cup_handle, V3_SEARCH_MAX_BARS  # noqa: E402
from research._cup_handle_v3_sim import (find_pattern_entry, find_pattern_entry_cancel_off,  # noqa: E402
                                           build_tf_sma20_on_1m, simulate_exit, finalize_long,
                                           metrics, TICK)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VAULT_START = pd.Timestamp("2019-01-01")
VAULT_END = pd.Timestamp("2024-01-01")
TIMEFRAMES = ["1m", "5m", "15m"]
COARSE_MINUTES = {"1m": 1, "5m": 5, "15m": 15}
VERSIONS = [("tolerance=0", 0.0), ("tolerance=2", 2.0), ("cancel OFF", None)]


def hdr(t):
    print("\n" + "=" * 130 + f"\n{t}\n" + "=" * 130)


# ============================================================= PART 1: VAULT TRADE-TEST METRICS
hdr("DATA SNAPSHOT (VAULT RULE: truncated to [2019-01-01, 2023-12-31])")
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

rows = []
for tf in TIMEFRAMES:
    hdr(f"[{tf}]")
    bars = df1m if tf == "1m" else resample_ohlcv(df1m, tf)
    O = bars["Open"].to_numpy(float)
    H = bars["High"].to_numpy(float)
    L = bars["Low"].to_numpy(float)
    C = bars["Close"].to_numpy(float)
    idx = bars.index
    n = len(bars)
    coarse_minutes = COARSE_MINUTES[tf]

    patterns = detect_cup_handle(bars, detection_version="v3")
    print(f"{tf}: {len(patterns):,} v3 patterns detected")
    sma_on_1m = build_tf_sma20_on_1m(bars, idx1).to_numpy(float)

    for version_label, tol in VERSIONS:
        canceled_count = 0
        no_breakout_count = 0
        entries = []
        for p in patterns:
            if tol is None:
                e, reason = find_pattern_entry_cancel_off(p)
            else:
                e, reason = find_pattern_entry(p, H, L, n, d_cancel_tolerance_ticks=tol)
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
            entry_1m_pos += coarse_minutes
            if entry_1m_pos >= n1:
                continue
            entries.append(dict(entry_1m_pos=entry_1m_pos, entry_time=idx1[entry_1m_pos],
                                 entry_raw=e["entry_raw"], stop_price=e["stop_price"]))
        entries.sort(key=lambda e: e["entry_1m_pos"])

        trades = []
        last_exit_pos = -1
        for e in entries:
            if e["entry_1m_pos"] <= last_exit_pos:
                continue
            exit_pos, exit_raw, reason2 = simulate_exit(
                e["entry_1m_pos"], e["entry_raw"], e["stop_price"], idx1, H1, L1, C1,
                sma_on_1m, rth1659, n1, require_arm_points=None)
            pnl = finalize_long(e["entry_raw"], exit_raw)
            trades.append(dict(pnl=pnl, exit_raw=exit_raw, entry_raw=e["entry_raw"],
                                bars_in_trade=exit_pos - e["entry_1m_pos"]))
            last_exit_pos = exit_pos

        m = metrics(trades)
        rows.append(dict(timeframe=tf, version=version_label,
                          total_patterns=len(patterns), canceled=canceled_count,
                          no_breakout=no_breakout_count, entries=len(entries), **m))
        print(f"  {version_label}: patterns={len(patterns)} canceled={canceled_count} "
              f"no_breakout={no_breakout_count} entries={len(entries)} trades={m['n']} "
              f"pf={m['pf']:.3f} net=${m['net']:,.2f}")

results_df = pd.DataFrame(rows)
hdr("SIDE-BY-SIDE: tolerance=0 vs tolerance=2 vs cancel OFF (EXIT1_MA20_BREAK, pattern stream, NET)")
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
print(results_df.to_string(index=False))
results_df.to_csv(ROOT / "research" / "cup_handle_v3_cancel_sensitivity_results.csv", index=False)
print("\nSaved research/cup_handle_v3_cancel_sensitivity_results.csv")


# ============================================================= PART 2: 15 GOOD EXAMPLES (LIVE DATA)
hdr("PART 2: 15 GOOD EXAMPLES - cancellation status under each version (LIVE data, 2026 dates)")
print("Loading live feed...")
df1m_live = load_full_history("MNQ", "1m", extended_hours=True)
print(f"Live feed: {len(df1m_live):,} bars, range {df1m_live.index.min()} -> {df1m_live.index.max()}")
idx_live = df1m_live.index
BUFFER_BEFORE = 1500
BUFFER_AFTER = V3_SEARCH_MAX_BARS + 50

GOOD = [
    ("G1", pd.Timestamp("2026-10-26 06:55:00"), pd.Timestamp("2026-10-26 07:25:00")),
    ("G2", pd.Timestamp("2026-10-20 15:20:00"), pd.Timestamp("2026-10-20 16:10:00")),
    ("G3", pd.Timestamp("2026-11-10 14:55:00"), pd.Timestamp("2026-11-10 15:22:00")),
    ("G4", pd.Timestamp("2026-11-11 02:30:00"), pd.Timestamp("2026-11-11 02:56:00")),
    ("G5", pd.Timestamp("2026-11-10 05:58:00"), pd.Timestamp("2026-11-10 06:22:00")),
    ("G6", pd.Timestamp("2026-11-09 23:06:00"), pd.Timestamp("2026-11-09 23:28:00")),
    ("G7", pd.Timestamp("2026-11-09 13:22:00"), pd.Timestamp("2026-11-09 13:48:00")),
    ("G8", pd.Timestamp("2026-11-09 09:58:00"), pd.Timestamp("2026-11-09 10:31:00")),
    ("G9", pd.Timestamp("2026-11-06 05:05:00"), pd.Timestamp("2026-11-06 05:37:00")),
    ("G10", pd.Timestamp("2026-11-06 05:54:00"), pd.Timestamp("2026-11-06 06:23:00")),
    ("G11", pd.Timestamp("2026-11-06 03:05:00"), pd.Timestamp("2026-11-06 03:21:00")),
    ("G12", pd.Timestamp("2026-11-06 03:25:00"), pd.Timestamp("2026-11-06 04:01:00")),
    ("G13", pd.Timestamp("2026-11-04 03:21:00"), pd.Timestamp("2026-11-04 03:40:00")),
    ("G14", pd.Timestamp("2026-11-04 02:12:00"), pd.Timestamp("2026-11-04 02:40:00")),
    ("G15", pd.Timestamp("2026-11-03 04:22:00"), pd.Timestamp("2026-11-03 04:46:00")),
]


def find_window_pattern(from_ts, to_ts):
    start_pos = max(0, int(idx_live.searchsorted(from_ts)) - BUFFER_BEFORE)
    end_pos = min(len(df1m_live), int(idx_live.searchsorted(to_ts, side="right")) + BUFFER_AFTER)
    chunk = df1m_live.iloc[start_pos:end_pos]
    pats = detect_cup_handle(chunk, detection_version="v3")
    in_view = [p for p in pats if p["a_time"] <= to_ts and p["e_time"] >= from_ts]
    return in_view, chunk


good_rows = []
for label, ws, we in GOOD:
    pats, chunk = find_window_pattern(ws, we)
    if not pats:
        good_rows.append(dict(label=label, found=False))
        print(f"{label}: NO PATTERN FOUND in this window")
        continue
    p = pats[0]
    H_c = chunk["High"].to_numpy(float)
    L_c = chunk["Low"].to_numpy(float)
    n_c = len(chunk)
    row = dict(label=label, found=True, a_time=str(p["a_time"]), c_time=str(p["c_time"]))
    for version_label, tol in VERSIONS:
        if tol is None:
            _, reason = find_pattern_entry_cancel_off(p)
        else:
            _, reason = find_pattern_entry(p, H_c, L_c, n_c, d_cancel_tolerance_ticks=tol)
        row[version_label] = "CANCELED" if reason == "canceled" else (
            "no_breakout" if reason == "no_breakout" else "OK (entered)")
    good_rows.append(row)
    print(f"{label}: {row}")

good_df = pd.DataFrame(good_rows)
hdr("15 GOOD EXAMPLES - cancellation status side by side")
print(good_df.to_string(index=False))
good_df.to_csv(ROOT / "research" / "cup_handle_v3_cancel_sensitivity_good_examples.csv", index=False)
print("\nSaved research/cup_handle_v3_cancel_sensitivity_good_examples.csv")

print("\nDone.")
