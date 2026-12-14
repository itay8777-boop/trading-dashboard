"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Same idea as First Hour Momentum (research/first_hour_test.py), applied to two other session
opens: the Asia open (18:00 ET) and the Europe open (03:00 ET), instead of the US RTH open.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet (reused as-is,
never re-copied from the live cache). MNQ 1-minute, ET. MNQ = $2/point. Costs: commission
1.00/side, 2 ticks slippage/side (tick=0.25) - per this task's explicit instruction (NOT the
0.25/side used by the rest of the first_hour_* family - this script uses the dashboard's
current commission default instead).

SESSION LABEL: a session is labeled by the calendar date of its 18:00 ET start (the same
convention as research/big_moves_study.py) - session_date(ts) = (ts - 18h).normalize().date().
The whole snapshot is reindexed onto a complete 1-minute grid, trimmed to start exactly on an
18:00 boundary with a length that is an exact multiple of 1440 minutes, then reshaped into one
row per session (1440 columns, position 0 = that session's 18:00 bar) - fully vectorized; an
entirely-closed weekend "session" simply comes out all-NaN and is excluded by the validity
check below, no special-casing needed.

WINDOWS (positions are minutes since the session's own 18:00):
  A. ASIA:   first hour = positions 0-59 (18:00->19:00). Entry = position 60 (19:00 open).
             Exit = Close of position 539 (the 02:59 bar - i.e. the 03:00 price), before
             Europe opens.
  B. EUROPE: first hour = positions 540-599 (03:00->04:00). Entry = position 600 (04:00 open).
             Exit = Close of position 924 (the 09:24 bar - i.e. the 09:25 price), before the
             US RTH open at 09:30.
  Classification: first hour UP = entry open > session/first-hour open. DOWN = entry open <
    that open. A tie counts in no conditional group (same as first_hour_test.py).
  STOP (long) = first-hour low - 1 tick. STOP (short) = first-hour high + 1 tick. Checked on
    every bar from the entry bar itself through the window's last bar inclusive (no entry-bar
    exception - same convention as first_hour_test.py's simulate()). Exit AT the stop on a hit,
    else at the window's end price.
  VALIDITY: a session counts for a given window only if every bar in that window's own needed
    range (Asia: positions 0-539; Europe: positions 540-924) is a real bar (not a gap), and the
    session's date is not an MNQ_rolls.json roll date.

3 TRADE VARIANTS per window (each using the matching side's stop):
  1. MAIN (signal-following): long on first-hour-UP sessions, short on DOWN, no trade on a tie.
  2. ALWAYS LONG: the same long trade every valid session, regardless of first-hour direction.
  3. ALWAYS SHORT: the same short trade every valid session, regardless of direction.
  ("Comparison groups: same trade every day regardless of direction, and the opposite
  direction" is read here as these two fixed, unconditional baselines - not a conditional
  contrarian strategy.)

CORRELATION: the actual dashboard engine (dashboard.strategy.run_first_hour_momentum_backtest,
  imported read-only - this script does not modify it) is called on the same frozen snapshot
  with its FINAL DEFAULT settings and the same costs as this script, to get its daily PnL
  series; each window's MAIN variant's daily PnL is Pearson-correlated against it (inner-joined
  on dates valid for both).
"""
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 1.0
slip = SLIPPAGE_TICKS * TICK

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


# ================================================================= LOAD THE FROZEN SNAPSHOT
hdr("DATA SNAPSHOT")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df = pd.read_parquet(SNAPSHOT)
print(f"Using frozen snapshot: {SNAPSHOT}")
print(f"Snapshot bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

# ============================================================ BUILD ONE ROW PER SESSION (18:00)
hdr("BUILDING ONE ROW PER SESSION (18:00 ET anchor, reshaped from a complete 1-minute grid)")
full_idx = pd.date_range(df.index.min().floor("min"), df.index.max(), freq="1min")
g = df.reindex(full_idx)
n = len(full_idx)

first_session_start = full_idx[0].normalize() + pd.Timedelta(hours=18)
if first_session_start < full_idx[0]:
    first_session_start += pd.Timedelta(days=1)
start_pos = int((first_session_start - full_idx[0]).total_seconds() // 60)
n_sessions = (n - start_pos) // 1440
end_pos = start_pos + n_sessions * 1440
print(f"full grid: {n:,} minutes. Trimmed to {n_sessions:,} complete 1440-min sessions "
      f"starting {first_session_start}.")

def reshape2d(col):
    return g[col].to_numpy(dtype=float)[start_pos:end_pos].reshape(n_sessions, 1440)

open_2d, high_2d, low_2d, close_2d = (reshape2d(c) for c in ("Open", "High", "Low", "Close"))
session_dates = pd.date_range(first_session_start.normalize(), periods=n_sessions, freq="D")
roll_mask = np.array([d.date() in roll_dates for d in session_dates])


def build_sessions(label, fh_start, entry_pos, last_pos):
    """fh_start/entry_pos/last_pos are positions within the 1440-col session row.
    Returns a list of per-session dicts (only VALID sessions for this window)."""
    need_cols = slice(fh_start, last_pos + 1)
    ok = (~np.isnan(open_2d[:, need_cols]).any(axis=1) &
          ~np.isnan(high_2d[:, need_cols]).any(axis=1) &
          ~np.isnan(low_2d[:, need_cols]).any(axis=1) &
          ~np.isnan(close_2d[:, need_cols]).any(axis=1) &
          ~roll_mask)
    sessions = []
    for i in np.where(ok)[0]:
        o, hi, lo, c = open_2d[i], high_2d[i], low_2d[i], close_2d[i]
        fh_open = float(o[fh_start])
        entry_open = float(o[entry_pos])
        fh_low = float(lo[fh_start:entry_pos].min())
        fh_high = float(hi[fh_start:entry_pos].max())
        window_close = float(c[last_pos])
        sessions.append(dict(date=session_dates[i], open_arr=o, high_arr=hi, low_arr=lo, close_arr=c,
                              fh_open=fh_open, entry_open=entry_open, fh_low=fh_low, fh_high=fh_high,
                              window_close=window_close, entry_pos=entry_pos, last_pos=last_pos,
                              fh_move_pct=(entry_open - fh_open) / fh_open * 100.0))
    print(f"[{label}] valid sessions: {len(sessions):,} of {n_sessions:,}")
    return sessions


def _finalize(direction, entry_raw, exit_raw):
    if direction == "LONG":
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        pnl = (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        pnl = (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    return pnl


def simulate_trade(rec, direction):
    entry_raw = rec["entry_open"]
    stop_level = (rec["fh_low"] - TICK) if direction == "LONG" else (rec["fh_high"] + TICK)
    o, hi, lo, c = rec["open_arr"], rec["high_arr"], rec["low_arr"], rec["close_arr"]
    exit_raw, stopped = None, False
    for k in range(rec["entry_pos"], rec["last_pos"] + 1):
        if direction == "LONG":
            if lo[k] <= stop_level:
                exit_raw, stopped = stop_level, True
                break
        else:
            if hi[k] >= stop_level:
                exit_raw, stopped = stop_level, True
                break
    if exit_raw is None:
        exit_raw = rec["window_close"]
    pnl = _finalize(direction, entry_raw, exit_raw)
    return pnl, stopped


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


def run_study(label, fh_start, entry_pos, last_pos):
    hdr(f"{label}: first hour [{fh_start}..{entry_pos - 1}], entry {entry_pos}, exit (close of) {last_pos}")
    sessions = build_sessions(label, fh_start, entry_pos, last_pos)

    # ----------------------------------------------------------------- STATS
    hdr(f"{label} - STATS: does the rest of the window follow the first hour's direction?")
    rest_up = []
    for rec in sessions:
        rest_move = rec["window_close"] - rec["entry_open"]
        rest_up.append(dict(date=rec["date"], fh_up=rec["entry_open"] > rec["fh_open"],
                             fh_down=rec["entry_open"] < rec["fh_open"],
                             fh_move_pct=rec["fh_move_pct"], rest_up=rest_move > 0,
                             rest_down=rest_move < 0, abs_fh=abs(rec["fh_move_pct"])))
    stat_df = pd.DataFrame(rest_up)
    up_days = stat_df[stat_df["fh_up"]]
    down_days = stat_df[stat_df["fh_down"]]
    print(f"Given first hour UP (n={len(up_days)}): rest-of-window UP {100*up_days['rest_up'].mean():.2f}%")
    print(f"Given first hour DOWN (n={len(down_days)}): rest-of-window DOWN {100*down_days['rest_down'].mean():.2f}%")
    print(f"Baseline (all sessions, n={len(stat_df)}): rest-of-window UP {100*stat_df['rest_up'].mean():.2f}%")

    hdr(f"{label} - STATS by first-hour size (5 quintiles x direction)")
    rows_out = []
    for dname, dsub, same_col in [("UP", up_days, "rest_up"), ("DOWN", down_days, "rest_down")]:
        dsub = dsub.copy()
        dsub["qgroup"] = pd.qcut(dsub["abs_fh"], 5, labels=[1, 2, 3, 4, 5], duplicates="drop")
        for q in sorted(dsub["qgroup"].unique()):
            qsub = dsub[dsub["qgroup"] == q]
            rows_out.append(dict(Direction=dname, Quintile=int(q), N=len(qsub),
                                  Move_pct_range=f"{qsub['abs_fh'].min():.3f}-{qsub['abs_fh'].max():.3f}",
                                  Pct_Same_Direction=100 * qsub[same_col].mean()))
    print(pd.DataFrame(rows_out).to_string(index=False))

    # ----------------------------------------------------------- TRADE SIMULATION (3 variants)
    variant_rows = {"MAIN": [], "ALWAYS_LONG": [], "ALWAYS_SHORT": []}
    for rec in sessions:
        if rec["entry_open"] > rec["fh_open"]:
            main_dir = "LONG"
        elif rec["entry_open"] < rec["fh_open"]:
            main_dir = "SHORT"
        else:
            main_dir = None
        if main_dir is not None:
            pnl, stopped = simulate_trade(rec, main_dir)
            variant_rows["MAIN"].append(dict(date=rec["date"], pnl=pnl, stopped=stopped, direction=main_dir))
        pnl_l, stopped_l = simulate_trade(rec, "LONG")
        variant_rows["ALWAYS_LONG"].append(dict(date=rec["date"], pnl=pnl_l, stopped=stopped_l, direction="LONG"))
        pnl_s, stopped_s = simulate_trade(rec, "SHORT")
        variant_rows["ALWAYS_SHORT"].append(dict(date=rec["date"], pnl=pnl_s, stopped=stopped_s, direction="SHORT"))

    results = {}
    for vname, rows in variant_rows.items():
        t = pd.DataFrame(rows)
        t["date"] = pd.to_datetime(t["date"])
        t["period"] = t["date"].apply(assign_period)
        t["year"] = t["date"].dt.year
        results[vname] = t
        t.to_csv(ROOT / "research" / f"session_open_momentum_{label.lower()}_{vname.lower()}.csv", index=False)

    hdr(f"{label} - TRADE SIMULATION - summary (all periods combined)")
    rows_out = []
    for vname, t in results.items():
        m = metrics(t)
        rows_out.append(dict(Variant=vname, Trades=m["n"], Win_pct=m["win_rate"], PF=m["pf"],
                              Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"{label} - TRADE SIMULATION - period split (2019-2022 vs 2023-2026)")
    rows_out = []
    for vname, t in results.items():
        for p in ["2019-2022", "2023-2026"]:
            m = metrics(t[t["period"] == p])
            rows_out.append(dict(Variant=vname, Period=p, Trades=m["n"], Win_pct=m["win_rate"],
                                  PF=m["pf"], Net_PnL=m["net"], Max_DD=m["max_dd"], Avg_PnL=m["avg_pnl"]))
    print(pd.DataFrame(rows_out).to_string(index=False))

    hdr(f"{label} - TRADE SIMULATION - net PnL by year")
    year_table = {vname: t.groupby("year")["pnl"].sum() for vname, t in results.items()}
    print(pd.DataFrame(year_table).to_string())

    return results


asia_results = run_study("ASIA", fh_start=0, entry_pos=60, last_pos=539)
europe_results = run_study("EUROPE", fh_start=540, entry_pos=600, last_pos=924)

# ===================================================== CORRELATION WITH FIRST HOUR MOMENTUM
hdr("CORRELATION WITH FIRST HOUR MOMENTUM (dashboard engine, final default settings)")
from dashboard.strategy import run_first_hour_momentum_backtest  # noqa: E402 (after sys.path insert)

fhm_df = pd.read_parquet(SNAPSHOT)
fhm_result = run_first_hour_momentum_backtest(
    fhm_df, cash=100_000.0, size=1.0, multiplier=MULTIPLIER, slippage_ticks=SLIPPAGE_TICKS,
    commission_per_contract=COMMISSION_PER_SIDE, market_order=True,
    enable_long=True, enable_short=True, use_structural_stop=True, stop_pct=0.5,
    enable_add_on=True, add_stop_shared=False, add_stop_pct=0.5,
    use_30m_trail=True, max_r_pct=1.0, min_fh_pct=0.125,
)
fhm_trades = fhm_result["_trades"]
fhm_daily = fhm_trades.assign(date=fhm_trades["EntryTime"].dt.normalize()).groupby("date")["PnL"].sum()
print(f"First Hour Momentum: {len(fhm_trades):,} legs, daily series over {len(fhm_daily):,} trading days")

rows_out = []
for label, results in [("ASIA", asia_results), ("EUROPE", europe_results)]:
    main = results["MAIN"]
    main_daily = main.groupby(main["date"].dt.normalize())["pnl"].sum()
    aligned = pd.concat([main_daily.rename("session"), fhm_daily.rename("fhm")], axis=1, join="inner")
    corr = aligned["session"].corr(aligned["fhm"])
    rows_out.append(dict(Window=label, N_Overlapping_Days=len(aligned), Correlation=corr))
print(pd.DataFrame(rows_out).to_string(index=False))

print("\nAll per-variant trade CSVs saved to research/session_open_momentum_{asia,europe}_*.csv")
print(f"Frozen snapshot used: {SNAPSHOT}  (last bar: {df.index.max()})")
