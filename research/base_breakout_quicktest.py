"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard or any strategy.
VAULT RULE: FROZEN SNAPSHOT truncated to [2019-01-01, 2023-12-31] right after loading - nothing from
2024 onward enters any computation. 1-minute bars. Costs: commission $1/side, slippage 2 ticks, MNQ
$2/point (research/_cup_handle_v3_sim.py's finalize_long / metrics helpers, unchanged).

SIMPLE BASE BREAKOUT - everything below is known at the breakout bar t (no lookahead):
  BASE      = the last N bars BEFORE bar t, i.e. bars [t-N, t-1], N in {30, 60, 90}.
  RANGE     : base high - base low <= 6 x ATR14[t-1].
  SMA20     : (SMA20[t-1] - SMA20[t-11]) / ATR14[t-1] >= -0.30  (slope over the last 10 bars of base).
  PRIOR MOVE: close[t-N-1] - close[t-2N-1] <= -4 x ATR14[t-1]  (net move over the N bars before the
              base; "net change", not extreme-to-extreme). Tested with and without this condition.
  ENTRY     : bar t trades above the base high  (high[t] >= base_high + 1 tick).
              No volume filter: buy stop at base_high + 1 tick, filled at max(open[t], trigger) (a
              gap above the trigger fills at the open - same convention as first-hour add-on).
              Volume filter: bar t volume >= 1.15 x mean volume of the base bars, checked at the CLOSE
              of bar t; entry at the OPEN of bar t+1.
  ONE TRADE AT A TIME per stream (entry bar must be after the previous trade's exit bar).
  STOP      : base low - 1 tick (fixed). R = entry - stop. Stop checked FIRST on every bar, including
              the entry bar (same-bar stop vs target -> stop wins).
  EXIT A    : fixed target entry + 2R.
  EXIT B    : 30-min bar trailing armed after +1R (high >= entry + R): 30-bar blocks anchored at the
              entry bar (adapted from First Hour Momentum's fixed-10:30 grid, as in cup_handle_v3_exit_
              lab.py); at the close of each block (from the 2nd block on), if armed and the close is
              below the PREVIOUS block's low -> exit at that close.
  Both    : forced close at the 16:59 ET bar.
BASELINE  : same entry (buy stop at the N-bar high + 1 tick) and same stop (N-bar low - 1 tick) on ANY
            N-bar-high breakout, no other condition (so no volume variant either).
US OPEN ROW: every stream is ALSO re-run with entries on 09:25-09:40 ET disallowed (the entry BAR's
            time - bar t for stop entries, bar t+1 for next-open entries). This is a re-run, not a
            filter on the same trades: the one-at-a-time sequence changes.
NOTE      : base windows are the last N BARS of the data (not N minutes) - a window can span the
            17:00-18:00 maintenance gap or a weekend. A gap-up open above the base high is a legitimate
            (gap) entry and fills at the open.
REPORT    : per stream x period (ALL / 2019-2021 / 2022-2023): trades, win rate, PF, net PnL, max
            drawdown, NET and GROSS (GROSS = raw point move x multiplier, no commission/slippage).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 500)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

from dashboard.cup_handle import atr_wilder  # noqa: E402
from research._cup_handle_v3_sim import finalize_long, metrics, metrics_gross, TICK  # noqa: E402

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VAULT_START = pd.Timestamp("2019-01-01")
VAULT_END = pd.Timestamp("2024-01-01")  # exclusive
P1_START, P1_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
P2_START, P2_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")

N_LIST = [30, 60, 90]
RANGE_ATR_MAX = 6.0
SLOPE_MIN = -0.30
PRIOR_DOWN_ATR = 4.0
VOL_MULT = 1.15
OPEN_LO, OPEN_HI = 9 * 60 + 25, 9 * 60 + 40  # 09:25-09:40 ET inclusive, minute-of-day


def hdr(t):
    print("\n" + "=" * 150 + f"\n{t}\n" + "=" * 150)


def assign_period(d):
    d = pd.Timestamp(d)
    if P1_START <= d <= P1_END:
        return "2019-2021"
    if P2_START <= d <= P2_END:
        return "2022-2023"
    return None


# ================================================================= LOAD + VAULT-TRUNCATE
hdr("DATA SNAPSHOT (VAULT RULE: truncated to [2019-01-01, 2023-12-31] before any computation)")
if not SNAPSHOT.exists():
    raise SystemExit(f"{SNAPSHOT} doesn't exist.")
raw = pd.read_parquet(SNAPSHOT)
df = raw[(raw.index >= VAULT_START) & (raw.index < VAULT_END)].copy()
del raw
print(f"Vault-truncated 1m bars: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

idx = df.index
n1 = len(df)
O = df["Open"].to_numpy(float)
Hh = df["High"].to_numpy(float)
Ll = df["Low"].to_numpy(float)
Cc = df["Close"].to_numpy(float)
Vv = df["Volume"].to_numpy(float)
mod = (idx.hour * 60 + idx.minute).to_numpy()
rth1659 = ((idx.hour == 16) & (idx.minute == 59))

atr_s = atr_wilder(df, 14)
atr_p = atr_s.shift(1).to_numpy(float)                       # ATR14 known BEFORE bar t
sma = df["Close"].rolling(20).mean()
slope = ((sma.shift(1) - sma.shift(11)).to_numpy(float)) / atr_p   # SMA20[t-1]-SMA20[t-11], in ATR
S_H, S_L, S_V = pd.Series(Hh), pd.Series(Ll), pd.Series(Vv)
S_C = pd.Series(Cc)

# lists for the fast per-trade loops
Ol, Hl, Ll_, Cl, rth = O.tolist(), Hh.tolist(), Ll.tolist(), Cc.tolist(), rth1659.tolist()


# ================================================================= SIGNAL ARRAYS (per N)
def build_signals(N):
    bh = S_H.rolling(N).max().shift(1).to_numpy(float)        # max high of bars [t-N, t-1]
    bl = S_L.rolling(N).min().shift(1).to_numpy(float)
    bv = S_V.rolling(N).mean().shift(1).to_numpy(float)
    with np.errstate(invalid="ignore"):
        trig = Hh >= bh + TICK
        base_ok = ((bh - bl) <= RANGE_ATR_MAX * atr_p) & (slope >= SLOPE_MIN)
        prior = (S_C.shift(N + 1) - S_C.shift(2 * N + 1)).to_numpy(float)
        prior_ok = prior <= -PRIOR_DOWN_ATR * atr_p
        vol_ok = Vv >= VOL_MULT * bv
        valid = np.isfinite(bh) & np.isfinite(bl) & np.isfinite(atr_p)
    return dict(bh=bh, bl=bl, trig=trig & valid, base_ok=base_ok, prior_ok=prior_ok, vol_ok=vol_ok)


# ================================================================= EXITS
def exit_target(s, entry_raw, stop, mult):
    r = entry_raw - stop
    target = entry_raw + mult * r
    for t in range(s, n1):
        if Ll_[t] <= stop:
            return t, stop
        if Hl[t] >= target:
            return t, target
        if rth[t]:
            return t, Cl[t]
    return n1 - 1, Cl[n1 - 1]


def exit_bar30_trail(s, entry_raw, stop):
    r = entry_raw - stop
    arm_level = entry_raw + r
    armed = False
    for t in range(s, n1):
        if Ll_[t] <= stop:
            return t, stop
        if not armed and Hl[t] >= arm_level:
            armed = True
        block_len = t - s + 1
        if block_len % 30 == 0:
            block_idx = block_len // 30 - 1
            if armed and block_idx >= 1:
                prev_start = s + 30 * (block_idx - 1)
                prev_end = s + 30 * block_idx  # exclusive
                if Cl[t] < min(Ll_[prev_start:prev_end]):
                    return t, Cl[t]
        if rth[t]:
            return t, Cl[t]
    return n1 - 1, Cl[n1 - 1]


# ================================================================= STREAM
def run_stream(cand, sig, entry_mode, exit_name, excl_open):
    """cand: sorted array of candidate bars t. entry_mode: 'stop' | 'nextopen'."""
    bh, bl = sig["bh"], sig["bl"]
    trades = []
    last_exit = -1
    skipped_gap = 0
    for t in cand:
        t = int(t)
        if entry_mode == "stop":
            s = t
            entry_raw = max(Ol[t], bh[t] + TICK)
        else:
            s = t + 1
            if s >= n1:
                continue
            entry_raw = Ol[s]
        if s <= last_exit:
            continue
        if excl_open and OPEN_LO <= mod[s] <= OPEN_HI:
            continue
        stop = bl[t] - TICK
        if entry_raw <= stop:
            skipped_gap += 1
            continue
        if exit_name == "TARGET_2R":
            exit_pos, exit_raw = exit_target(s, entry_raw, stop, 2.0)
        else:
            exit_pos, exit_raw = exit_bar30_trail(s, entry_raw, stop)
        trades.append(dict(entry_time=idx[s], entry_raw=entry_raw, exit_raw=exit_raw,
                            pnl=finalize_long(entry_raw, exit_raw), bars_in_trade=exit_pos - s))
        last_exit = exit_pos
    return trades, skipped_gap


# ================================================================= SANITY: no lookahead in base windows
rng = np.random.default_rng(7)
_sig_test = build_signals(30)
for t in rng.integers(200, n1 - 5, 8):
    assert _sig_test["bh"][t] == max(Hh[t - 30:t]), "base high must use bars [t-N, t-1] only"
    assert _sig_test["bl"][t] == min(Ll[t - 30:t]), "base low must use bars [t-N, t-1] only"
print("Sanity: base high/low use only bars [t-N, t-1] (8 random bars checked).")


# ================================================================= RUN ALL STREAMS
rows = []
skipped_total = 0
for N in N_LIST:
    sig = build_signals(N)
    base_cond = sig["trig"] & sig["base_ok"]
    for pm_name, pm_mask in [("PM>=4ATR_down", sig["prior_ok"]), ("no_prior_move_cond", np.ones(n1, bool))]:
        for vol_name, vol_on in [("no_vol_filter", False), ("vol>=1.15x", True)]:
            mask = base_cond & pm_mask & (sig["vol_ok"] if vol_on else True)
            cand = np.where(mask)[0]
            for exit_name in ["TARGET_2R", "TRAIL30_after1R"]:
                for excl in [False, True]:
                    trades, sk = run_stream(cand, sig, "nextopen" if vol_on else "stop", exit_name, excl)
                    skipped_total += sk
                    for period in ["ALL", "2019-2021", "2022-2023"]:
                        sub = trades if period == "ALL" else \
                            [t for t in trades if assign_period(t["entry_time"]) == period]
                        mn, mg = metrics(sub), metrics_gross(sub)
                        rows.append(dict(
                            family="BASE", N=N, prior_move=pm_name, volume=vol_name, exit=exit_name,
                            us_open="excl 09:25-09:40" if excl else "incl", period=period,
                            trades=mn["n"], win_net=mn["win_rate"], pf_net=mn["pf"], net=mn["net"],
                            dd_net=mn["max_dd"], win_gross=mg["win_rate"], pf_gross=mg["pf"],
                            gross=mg["net"], dd_gross=mg["max_dd"]))
            print(f"  done N={N} {pm_name} {vol_name}: {len(cand):,} candidate bars", flush=True)
    # BASELINE: any N-bar high breakout, no other condition
    cand = np.where(sig["trig"])[0]
    for exit_name in ["TARGET_2R", "TRAIL30_after1R"]:
        for excl in [False, True]:
            trades, sk = run_stream(cand, sig, "stop", exit_name, excl)
            skipped_total += sk
            for period in ["ALL", "2019-2021", "2022-2023"]:
                sub = trades if period == "ALL" else \
                    [t for t in trades if assign_period(t["entry_time"]) == period]
                mn, mg = metrics(sub), metrics_gross(sub)
                rows.append(dict(
                    family="BASELINE", N=N, prior_move="-", volume="-", exit=exit_name,
                    us_open="excl 09:25-09:40" if excl else "incl", period=period,
                    trades=mn["n"], win_net=mn["win_rate"], pf_net=mn["pf"], net=mn["net"],
                    dd_net=mn["max_dd"], win_gross=mg["win_rate"], pf_gross=mg["pf"],
                    gross=mg["net"], dd_gross=mg["max_dd"]))
    print(f"  done N={N} BASELINE: {len(cand):,} candidate bars", flush=True)
print(f"(entries skipped because the next-open fill was at/below the stop: {skipped_total})")

res = pd.DataFrame(rows)
res.to_csv(ROOT / "research" / "base_breakout_quicktest_results.csv", index=False)
print("\nSaved research/base_breakout_quicktest_results.csv")

# ================================================================= REPORT
hdr("FULL RESULTS (NET and GROSS) - per stream x period")
order_cols = ["family", "N", "prior_move", "volume", "exit", "us_open", "period", "trades", "win_net",
              "pf_net", "net", "dd_net", "win_gross", "pf_gross", "gross", "dd_gross"]
print(res[order_cols].to_string(index=False))

hdr("BASELINE vs BASE (NET net$ / PF), period ALL, us_open incl - same N and exit")
piv = res[(res["period"] == "ALL") & (res["us_open"] == "incl")].copy()
piv["config"] = piv.apply(lambda r: "BASELINE" if r["family"] == "BASELINE" else f"{r['prior_move']} | {r['volume']}", axis=1)
print(piv.pivot_table(index=["N", "exit", "config"], values=["trades", "pf_net", "net"], aggfunc="first").to_string())

hdr("CONSISTENCY: NET > 0 in BOTH 2019-2021 and 2022-2023 (us_open incl and excl shown separately)")
pp = res[res["period"].isin(["2019-2021", "2022-2023"])].pivot_table(
    index=["family", "N", "prior_move", "volume", "exit", "us_open"], columns="period",
    values=["net", "pf_net", "trades"], aggfunc="first")
pp.columns = [f"{a}_{b}" for a, b in pp.columns]
ok = pp[(pp["net_2019-2021"] > 0) & (pp["net_2022-2023"] > 0)]
print(ok.to_string() if len(ok) else "NONE - no stream is NET-positive in both periods")
print("\nDone. Frozen snapshot used:", SNAPSHOT, "(vault-truncated to [2019-01-01, 2023-12-31])")
