"""
RESEARCH ONLY - standalone, read-only script. Does NOT modify the dashboard or any strategy.
Independent implementation of the EXACT London killzone definition (reconciled with the
separately-written implementation in research/ict_sweep_test.py's "EXACT LONDON DEFINITION"
section). This script does NOT import or copy code from ict_sweep_test.py.

DATA: the FROZEN SNAPSHOT research/_mnq_1m_snapshot_first_hour_addon.parquet. MNQ 1-minute,
ET. MNQ = $2/point. Costs: commission 1.00/side, 2 ticks slippage/side (tick=0.25).

EXACT DEFINITION:
  LEVELS (all fully known before the killzone): PDH/PDL = previous day's RTH (09:30-16:00 ET)
    high/low. ASIA_H/ASIA_L = 20:00-00:00 ET high/low (complete 2 hours before the killzone).
  INTACT: a level is valid only if price did NOT trade beyond it between its own window's end
    (16:00 for PDH/PDL, 00:00 for Asia) and the killzone start (02:00). For PDH/PDL this spans
    16:00-18:00 too - NaN bars there (17:00-18:00 ET is a genuine daily MNQ market closure,
    confirmed directly against the raw data, not a data-quality gap) are dropped rather than
    required to be valid; "no trading happened" trivially means "no breach happened" there.
  KILLZONE: 02:00-05:00 ET, 5-minute bars built from the 1-minute snapshot.
  SWEEP: the first 5-min killzone bar trading >=1 tick beyond an intact level.
  SWEEP EXTREME: running high/low from the sweep bar through the shift bar inclusive.
  SWING (for the shift): most recent CONFIRMED 5-min swing point (2 bars each side) formed
    between 00:00 and the sweep bar, with its own confirming bars also before the sweep bar.
  SHIFT: within the next 6 five-min bars after the sweep, the first bar closing beyond the
    swing.
  ENTRY: close of the shift bar. STOP: sweep extreme -/+ 1 tick. EXIT: 09:25 unless stopped -
    checked on 1-minute bars starting the bar AFTER entry.
  ONE TRADE PER DAY: earliest-closing shift bar wins; tie -> earliest sweep.
  Skip days with any missing 5-min bar between 18:00 and 09:30, and roll dates.
  DATE LABEL: the killzone's own calendar date (D+1, where D is the PDH/PDL source day).

OUTPUT: reconciliation against research/ict_sweep_test.py's own independent implementation
  (trade-by-trade, before any PnL is shown); results; a 200-run random-direction placebo test;
  a long/short/level breakdown by period; 5 sample trades in ET and Israel local time.
"""
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 200)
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
    print("\n" + "=" * 120 + f"\n{t}\n" + "=" * 120)


def assign_period(d):
    d = pd.Timestamp(d)
    if IS_START <= d <= IS_END:
        return "2019-2022"
    if d >= OOS_START:
        return "2023-2026"
    return None


def pnl_of(direction, entry_raw, exit_raw):
    if direction == "LONG":
        entry_fill, exit_fill = entry_raw + slip, exit_raw - slip
        return (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE
    else:
        entry_fill, exit_fill = entry_raw - slip, exit_raw + slip
        return (entry_fill - exit_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE


# ================================================================= LOAD DATA, BUILD 5-MIN BARS
hdr("LOADING DATA AND BUILDING 5-MINUTE BARS")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist - run research/first_hour_addon_test.py first.")
df1 = pd.read_parquet(SNAPSHOT)
print(f"1-min snapshot: {len(df1):,} bars, {df1.index.min()} -> {df1.index.max()}")

full_idx = pd.date_range(df1.index.min().floor("min"), df1.index.max(), freq="1min")
g1 = df1.reindex(full_idx)
valid1 = g1["Close"].notna()

df5 = g1.resample("5min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
valid_count5 = valid1.resample("5min").sum()
df5_ok = valid_count5 == 5  # a 5-min bar only counts if every one of its 1-min bars is real
print(f"5-min bars: {len(df5):,} total, {int(df5_ok.sum()):,} fully valid (no gap inside)")

rolls = json.loads((ROOT / "data_cache" / "MNQ_rolls.json").read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"]]).date)

h1a, l1a, c1a = g1["High"], g1["Low"], g1["Close"]
h5a, l5a, c5a, o5a = df5["High"], df5["Low"], df5["Close"], df5["Open"]


# ================================================================================= HELPERS
def slice5(start, end):
    """[start, end) slice of the 5-min bars, returned only if every bar in range is valid.
    Uses label-based .loc slicing (binary search on the sorted index), NOT a boolean mask
    over the whole series - this is called tens of thousands of times, so that distinction
    is the difference between seconds and hours."""
    cutoff = end - pd.Timedelta(minutes=5)
    sub = df5.loc[start:cutoff]
    if len(sub) == 0:
        return None
    ok_sub = df5_ok.loc[start:cutoff]
    if len(ok_sub) != len(sub) or not ok_sub.all():
        return None
    return sub


def find_swing(arr_dir, max_p, min_p, direction):
    """Most recent CONFIRMED 5-min swing point (2 bars each side) with the candidate position
    <= max_p (so its own 2 right-side confirming bars are also <= max_p, i.e. strictly before
    the sweep bar) and >= min_p (00:00 - the exact spec's lower bound). Searched backward
    (nearest-to-the-sweep first) through arr_dir (High array for LONG's swing-high, Low array
    for SHORT's swing-low)."""
    for p in range(max_p, min_p - 1, -1):
        if direction == "LONG":
            if arr_dir[p] > arr_dir[p - 1] and arr_dir[p] > arr_dir[p - 2] and \
               arr_dir[p] > arr_dir[p + 1] and arr_dir[p] > arr_dir[p + 2]:
                return p, arr_dir[p]
        else:
            if arr_dir[p] < arr_dir[p - 1] and arr_dir[p] < arr_dir[p - 2] and \
               arr_dir[p] < arr_dir[p + 1] and arr_dir[p] < arr_dir[p + 2]:
                return p, arr_dir[p]
    return None, None


def scan_one_level(zero_hour_ts, kz_index, level_val, direction):
    """EXACT spec: level_val is a fixed scalar (PDH/PDL, or ASIA_H/ASIA_L - both fully known
    before the killzone under the new 20:00-00:00 Asia window, so no running/capped value is
    needed anymore). Caller has already verified the level is INTACT as of the killzone start.
    Returns a dict with entry/stop info, or None."""
    sweep_ts = None
    for ts in kz_index:
        bar = df5.loc[ts]
        if direction == "LONG" and bar["Low"] <= level_val - TICK:
            sweep_ts = ts
            break
        if direction == "SHORT" and bar["High"] >= level_val + TICK:
            sweep_ts = ts
            break
    if sweep_ts is None:
        return None

    # wide window from 00:00 through the sweep bar, for the swing lookback (exact spec bound)
    wide = slice5(zero_hour_ts, sweep_ts + pd.Timedelta(minutes=5))
    if wide is None or len(wide) < 5:
        return None
    wide_high, wide_low = wide["High"].to_numpy(), wide["Low"].to_numpy()
    sweep_local_pos = len(wide) - 1  # sweep bar is the last row of `wide`; 00:00 is position 0

    arr_dir = wide_high if direction == "LONG" else wide_low
    swing_pos, swing_val = find_swing(arr_dir, sweep_local_pos - 3, 0, direction)
    if swing_pos is None:
        return None

    # structure shift: next 6 five-min bars after the sweep bar; track the running extreme too
    after = slice5(sweep_ts + pd.Timedelta(minutes=5), sweep_ts + pd.Timedelta(minutes=35))
    if after is None:
        return None
    extreme = wide_low[sweep_local_pos] if direction == "LONG" else wide_high[sweep_local_pos]
    shift_ts = None
    for ts2, bar2 in after.iterrows():
        if direction == "LONG":
            extreme = min(extreme, bar2["Low"])
            if bar2["Close"] > swing_val:
                shift_ts = ts2
                break
        else:
            extreme = max(extreme, bar2["High"])
            if bar2["Close"] < swing_val:
                shift_ts = ts2
                break
    if shift_ts is None:
        return None

    entry_raw = float(df5.loc[shift_ts, "Close"])
    stop_level = extreme - TICK if direction == "LONG" else extreme + TICK
    return dict(direction=direction, sweep_ts=sweep_ts, sweep_level=level_val,
                shift_ts=shift_ts, entry_raw=entry_raw, stop_level=stop_level,
                sweep_extreme=extreme)


def simulate_exit_1m(entry_time, direction, entry_raw, stop_level, exit_cutoff):
    """1-minute stop check, starting the bar AFTER entry, through exit_cutoff (09:25). Uses
    label-based .loc slicing (binary search), not a boolean mask over the full ~3.9M-row grid."""
    window = g1.loc[entry_time + pd.Timedelta(minutes=1):exit_cutoff - pd.Timedelta(minutes=1)]
    window = window.dropna(subset=["Close"])
    for ts, bar in window.iterrows():
        if direction == "LONG" and bar["Low"] <= stop_level:
            return stop_level, "STOP", ts
        if direction == "SHORT" and bar["High"] >= stop_level:
            return stop_level, "STOP", ts
    final_chunk = g1.loc[exit_cutoff - pd.Timedelta(minutes=10):exit_cutoff].dropna(subset=["Close"])
    return float(final_chunk["Close"].iloc[-1]), "TIME", final_chunk.index[-1]


# ====================================================================== MAIN DAY-BY-DAY SCAN
hdr("SCANNING EACH DAY FOR THE LONDON KILLZONE SWEEP+SHIFT SETUP")
all_days = sorted(set(full_idx.normalize()))
trades = []

for D in all_days:
    D1 = D + pd.Timedelta(days=1)
    if D.date() in roll_dates or D1.date() in roll_dates:
        continue

    # PDH/PDL: previous day's RTH (the TRUE previous calendar day D, well before the killzone
    # which falls on D1's morning)
    rth = slice5(D + pd.Timedelta(hours=9, minutes=30), D + pd.Timedelta(hours=16))
    if rth is None or len(rth) != 78:
        continue
    pdh, pdl = float(rth["High"].max()), float(rth["Low"].min())

    # exact spec: skip days with any missing 5-min bar between 18:00 and 09:30
    overnight = slice5(D + pd.Timedelta(hours=18), D1 + pd.Timedelta(hours=9, minutes=30))
    if overnight is None or len(overnight) != 186:
        continue

    # ASIA_H/ASIA_L: 20:00-00:00 - fully complete well before the 02:00 killzone, no running
    # value needed under this spec
    asia = slice5(D + pd.Timedelta(hours=20), D1)
    if asia is None or len(asia) != 48:
        continue
    asia_h, asia_l = float(asia["High"].max()), float(asia["Low"].min())

    kz_start = D1 + pd.Timedelta(hours=2)
    kz_end = D1 + pd.Timedelta(hours=5)
    kz = slice5(kz_start, kz_end)
    if kz is None or len(kz) != 36:
        continue
    kz_index = kz.index
    zero_hour_ts = D1  # 00:00, the swing-lookback's lower bound per the exact spec

    specs = [("PDH", "SHORT", pdh, D + pd.Timedelta(hours=16)),
             ("PDL", "LONG", pdl, D + pd.Timedelta(hours=16)),
             ("ASIA_H", "SHORT", asia_h, D1),
             ("ASIA_L", "LONG", asia_l, D1)]

    candidates = []
    for lname, ldir, level_val, window_end in specs:
        # INTACT: no bar from the level's own window-end through killzone-start (02:00) may
        # have already breached it (price must not have already swept it earlier overnight).
        # For PDH/PDL this spans 16:00->18:00 too (16:00-18:00 is NOT part of the required
        # 18:00-09:30 gap-free window checked above, and 17:00-18:00 ET is a genuine daily
        # MNQ market closure anyway - confirmed directly against the raw data) - a necessary
        # extension of the stated gap-check, not a spec change.
        # NaN bars here (e.g. the 17:00-18:00 daily closure) are dropped rather than required
        # to be valid - "no trading happened" trivially means "no breach happened" there.
        pre = df5.loc[window_end:kz_start - pd.Timedelta(minutes=5)].dropna()
        if len(pre):
            if ldir == "SHORT" and (pre["High"] >= level_val + TICK).any():
                continue
            if ldir == "LONG" and (pre["Low"] <= level_val - TICK).any():
                continue

        res = scan_one_level(zero_hour_ts, kz_index, level_val, ldir)
        if res is not None:
            res["level"] = lname
            candidates.append(res)

    if not candidates:
        continue
    winner = min(candidates, key=lambda c: (c["shift_ts"], c["sweep_ts"]))

    exit_cutoff = D1 + pd.Timedelta(hours=9, minutes=25)
    exit_raw, reason, exit_ts = simulate_exit_1m(winner["shift_ts"], winner["direction"],
                                                   winner["entry_raw"], winner["stop_level"], exit_cutoff)
    pnl = pnl_of(winner["direction"], winner["entry_raw"], exit_raw)
    r_pts = abs(winner["entry_raw"] - winner["stop_level"])

    trades.append(dict(date=D1, direction=winner["direction"], level=winner["level"],
                        sweep_ts=winner["sweep_ts"], sweep_level=winner["sweep_level"],
                        sweep_extreme=winner["sweep_extreme"], shift_ts=winner["shift_ts"],
                        entry_raw=winner["entry_raw"], stop_level=winner["stop_level"],
                        exit_raw=exit_raw, exit_reason=reason, exit_ts=exit_ts, pnl=pnl, r_pts=r_pts))

t = pd.DataFrame(trades)
t["period"] = t["date"].apply(assign_period)
t["year"] = t["date"].dt.year
t.to_csv(ROOT / "research" / "london_sweep_verify_trades.csv", index=False)


def metrics(sub):
    if len(sub) == 0:
        return dict(n=0, win_rate=float("nan"), pf=float("nan"), net=0.0)
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] < 0]
    gw, gl = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gw / gl if gl > 0 else float("inf")
    return dict(n=len(sub), win_rate=100 * len(wins) / len(sub), pf=pf, net=sub["pnl"].sum())


# ============================================================================= 1. TRADE COUNT
hdr("THIS SCRIPT'S TRADE COUNT (exact-definition reconciliation against ict_sweep_test.py "
    "is done separately in research/london_reconcile.py, trade-by-trade, before any PnL)")
m = metrics(t)
print(f"This script: {m['n']} trades, PF {m['pf']:.3f}, net ${m['net']:,.2f}")

# ================================================================================= 2. PLACEBO
hdr("2. PLACEBO: same entries/stop distance/exit rules, RANDOM direction, 200 runs")
# cache each trade's own 1-minute price path ONCE (entry->exit_cutoff), reused across all 200
# random trials - only the assumed direction/stop changes per trial, not the underlying prices.
cached_paths = []
for _, row in t.iterrows():
    exit_cutoff = pd.Timestamp(row["date"]) + pd.Timedelta(hours=9, minutes=25)
    window = g1.loc[row["shift_ts"] + pd.Timedelta(minutes=1):exit_cutoff - pd.Timedelta(minutes=1)]
    window = window.dropna(subset=["Close"])
    final_chunk = g1.loc[exit_cutoff - pd.Timedelta(minutes=10):exit_cutoff].dropna(subset=["Close"])
    cached_paths.append(dict(entry_raw=row["entry_raw"], r_pts=row["r_pts"],
                              lows=window["Low"].to_numpy(), highs=window["High"].to_numpy(),
                              final_close=float(final_chunk["Close"].iloc[-1])))

pf_list = []
for seed in range(200):
    rng = random.Random(seed)
    pnls = []
    for cp in cached_paths:
        direction = "LONG" if rng.random() < 0.5 else "SHORT"
        stop_level = cp["entry_raw"] - cp["r_pts"] if direction == "LONG" else cp["entry_raw"] + cp["r_pts"]
        exit_raw, lows, highs = None, cp["lows"], cp["highs"]
        for k in range(len(lows)):
            if direction == "LONG" and lows[k] <= stop_level:
                exit_raw = stop_level
                break
            if direction == "SHORT" and highs[k] >= stop_level:
                exit_raw = stop_level
                break
        if exit_raw is None:
            exit_raw = cp["final_close"]
        pnls.append(pnl_of(direction, cp["entry_raw"], exit_raw))
    pnls = pd.Series(pnls)
    gw, gl = pnls[pnls > 0].sum(), -pnls[pnls < 0].sum()
    pf_run = gw / gl if gl > 0 else float("inf")
    pf_list.append(pf_run)

pf_arr = np.array(pf_list)
print(f"Average placebo PF across 200 runs: {pf_arr.mean():.3f}  (median {np.median(pf_arr):.3f}, "
      f"min {pf_arr.min():.3f}, max {pf_arr.max():.3f})")
print(f"Runs reaching PF >= 2.6: {(pf_arr >= 2.6).sum()} of 200 ({100*(pf_arr >= 2.6).sum()/200:.1f}%)")
print(f"Real strategy's PF ({m['pf']:.3f}) percentile within the placebo distribution: "
      f"{100*(pf_arr < m['pf']).mean():.1f}% of placebo runs scored lower")

# ============================================================================= 3. BREAKDOWN
hdr("3. BREAKDOWN - long vs short, by level swept, by period")
rows_out = []
for d in ["LONG", "SHORT"]:
    for p in ["ALL", "2019-2022", "2023-2026"]:
        sub = t[t["direction"] == d] if p == "ALL" else t[(t["direction"] == d) & (t["period"] == p)]
        mm = metrics(sub)
        rows_out.append(dict(Direction=d, Period=p, Trades=mm["n"], Win_pct=mm["win_rate"],
                              PF=mm["pf"], Net_PnL=mm["net"]))
print(pd.DataFrame(rows_out).to_string(index=False))

hdr("3. BREAKDOWN - by level swept, by period")
rows_out = []
for lvl in ["PDH", "PDL", "ASIA_H", "ASIA_L"]:
    for p in ["ALL", "2019-2022", "2023-2026"]:
        sub = t[t["level"] == lvl] if p == "ALL" else t[(t["level"] == lvl) & (t["period"] == p)]
        mm = metrics(sub)
        rows_out.append(dict(Level=lvl, Period=p, Trades=mm["n"], Win_pct=mm["win_rate"],
                              PF=mm["pf"], Net_PnL=mm["net"]))
print(pd.DataFrame(rows_out).to_string(index=False))

# ======================================================================== 4. SAMPLE TRADES
hdr("4. 5 SAMPLE TRADES (ET and Israel local time)")
sample = t.sort_values("date").head(5)
for _, row in sample.iterrows():
    def both_tz(ts):
        et = pd.Timestamp(ts).tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
        il = et.tz_convert("Asia/Jerusalem")
        return f"{et.strftime('%Y-%m-%d %H:%M')} ET / {il.strftime('%Y-%m-%d %H:%M')} IL"

    print(f"\n--- Trade on {row['date'].date()} ({row['direction']}, level={row['level']}) ---")
    print(f"  Sweep bar:     {both_tz(row['sweep_ts'])}   level value: {row['sweep_level']:.2f}")
    print(f"  Sweep extreme: {row['sweep_extreme']:.2f}")
    print(f"  Shift bar:     {both_tz(row['shift_ts'])}")
    print(f"  Entry:         {row['entry_raw']:.2f} (at shift bar close)")
    print(f"  Stop:          {row['stop_level']:.2f}")
    print(f"  Exit:          {both_tz(row['exit_ts'])}  @ {row['exit_raw']:.2f}  ({row['exit_reason']})")
    print(f"  PnL:           {row['pnl']:.2f}")

print(f"\nAll {len(t):,} trades saved to research/london_sweep_verify_trades.csv")
print(f"Frozen snapshot used: {SNAPSHOT}")
