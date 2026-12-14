"""
Shared library for research/bbr_prior_drop_study.py (step 3) and research/bbr_exit_test.py (step 4).
RESEARCH ONLY - read-only; does not modify the dashboard or any strategy.

VAULT RULE: the frozen 1-minute snapshot is read with a `Date < 2024-01-01` parquet filter + hard assert.
Nothing from 2024 onward is loaded. All times ET.

Imports the signal definition from dashboard/bbr.py (the SAME module the chart indicator uses), so the signals
measured here are the ones drawn on the chart. Same data checks as research/bbr_after_entry_study.py:
roll dates skipped, 21-bar lookback must span <= 30 minutes, the forward window must have no gap > 10 minutes and
must reach to within 10 minutes of its end, first 2000 bars skipped (Wilder warm-up).

STOPS (R = entry - stop):
  S2 = lowest low of the last 10 bars (including the reversal bar) - 1 tick
  S3 = lowest low of the last 10 bars - 0.5 * ATR(14) of the reversal bar
CAUSAL SMA TARGET: the SMA(21) level used for bar j is sma[j-1] (value after the previous bar's close, known at
bar j's open) - NOT sma[j]. (The earlier study used sma[j]; numbers differ slightly.)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import bbr  # noqa: E402

RES = ROOT / "research"
SNAPSHOT = RES / "_mnq_1m_snapshot_first_hour_addon.parquet"
ROLLS_JSON = ROOT / "data_cache" / "MNQ_rolls.json"
VAULT_EXCL = pd.Timestamp("2024-01-01")
P2_START = pd.Timestamp("2022-01-01")
TICK = bbr.TICK
MULT = 2.0                      # MNQ $ per point
WARMUP = 2000
BIG = 10 ** 6
PERIODS = ["2019-2021", "2022-2023"]

m1 = pd.read_parquet(SNAPSHOT, engine="pyarrow", filters=[("Date", "<", VAULT_EXCL)]).sort_index()
assert len(m1) and m1.index.max() < VAULT_EXCL, "VAULT VIOLATION"
t = m1.index
N = len(m1)
o = m1["Open"].to_numpy(float)
h = m1["High"].to_numpy(float)
l = m1["Low"].to_numpy(float)
c = m1["Close"].to_numpy(float)
tmin = t.to_numpy().astype("datetime64[m]").astype("int64")
hour = t.hour.to_numpy()
minute = t.minute.to_numpy()
mod = hour * 60 + minute
year = t.year.to_numpy()
per = (t >= P2_START).astype(int)

ind = bbr.compute_indicators(m1)
sma, upper, lower, atr, rsi = (ind[k].to_numpy() for k in ("sma", "upper", "lower", "atr", "rsi"))
sma_prev = np.r_[np.nan, sma[:-1]]          # causal: SMA known at the open of each bar

rolls = json.loads(ROLLS_JSON.read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"] if r["date"] <= "2023-12-31"]).normalize())
sess_lbl = (t - pd.Timedelta(hours=18)).normalize()
roll_day = np.asarray(sess_lbl.isin(roll_dates) | t.normalize().isin(roll_dates))
gap10 = np.zeros(N, bool)
gap10[1:] = np.diff(tmin) > 10
cg = np.cumsum(gap10)
lookback_ok = np.zeros(N, bool)
lookback_ok[20:] = (tmin[20:] - tmin[:-20]) <= 30
fin = np.isfinite(sma) & np.isfinite(lower) & np.isfinite(atr) & np.isfinite(rsi)
base_valid = lookback_ok & (np.arange(N) >= WARMUP) & ~roll_day & fin
LOW10 = pd.Series(l).rolling(10).min().to_numpy()

dl = pd.Series(sess_lbl[base_valid]).value_counts()
dl = dl[dl >= 300]
days_per_year = pd.Series(dl.index.year).value_counts().sort_index()
days_per_period = {0: int(days_per_year.reindex([2019, 2020, 2021]).fillna(0).sum()),
                   1: int(days_per_year.reindex([2022, 2023]).fillna(0).sum())}
total_days = int(days_per_year.sum())

SESSIONS = {
    "Asia": (hour >= 18) | (hour < 3),
    "Europe": (mod >= 180) & (mod < 570),
    "US": (mod >= 570) & (mod < 960),
}


def hdr(title):
    print("\n" + "=" * 150 + f"\n{title}\n" + "=" * 150)


# ---------------------------------------------------------------------------------------------- entries / stops
def entries_for(sig_i, entry_type):
    """-> (sig_i kept, entry bar e, entry price, trigger-or-nan). A = close of the reversal bar. B = buy stop
    1 tick above the reversal bar's high, valid for the next 3 bars (fills at max(open, trigger))."""
    sig_i = np.asarray(sig_i, dtype=np.int64)
    if entry_type == "A":
        return sig_i, sig_i.copy(), c[sig_i], np.full(len(sig_i), np.nan)
    ok3 = sig_i + 3 < N
    sig_i = sig_i[ok3]
    trig = h[sig_i] + TICK
    near = (tmin[sig_i + 3] - tmin[sig_i]) <= 10
    sig_i, trig = sig_i[near], trig[near]
    hit = np.column_stack([h[sig_i + k] >= trig for k in (1, 2, 3)])
    any_ = hit.any(axis=1)
    sig_i, trig, hit = sig_i[any_], trig[any_], hit[any_]
    e = sig_i + hit.argmax(axis=1) + 1
    return sig_i, e, np.maximum(o[e], trig), trig


def stop_price(sig_i, name):
    if name == "S2":
        return LOW10[sig_i] - TICK
    if name == "S3":
        return LOW10[sig_i] - 0.5 * atr[sig_i]
    raise ValueError(name)


def window_hi(e, horizon):
    hi = np.searchsorted(tmin, tmin[e] + horizon, side="right") - 1
    hic = np.minimum(hi, N - 1)
    ok = (hi > e) & (tmin[hic] >= tmin[e] + horizon - 10) & ((cg[hic] - cg[e]) == 0)
    return hi, ok


def _first(mask):
    return np.where(mask.any(axis=1), mask.argmax(axis=1), BIG + 1)


# ---------------------------------------------------------------------------------------------- STEP 3 path study
def path_outcomes(sig_i, e, entry, stop, entry_b, horizon=60):
    """60-minute path after entry, NO exit. Returns (DataFrame per kept signal, n_excluded)."""
    hi, ok = window_hi(e, horizon)
    keep = ok & (entry - stop > 0)
    n_excl = int((~keep).sum())
    sig_i, e, entry, stop, hi = sig_i[keep], e[keep], entry[keep], stop[keep], hi[keep]
    ar = np.arange(horizon)[None, :]
    chunks = []
    for s in range(0, len(e), 15000):
        sl = slice(s, s + 15000)
        ee, en, st, hh = e[sl], entry[sl], stop[sl], hi[sl]
        R = en - st
        cols = ee[:, None] + 1 + ar
        valid = cols <= hh[:, None]
        cc = np.minimum(cols, N - 1)
        Hm = np.where(valid, h[cc], np.nan)
        Lm = np.where(valid, l[cc], np.nan)
        Sm = np.where(valid, sma_prev[cc], np.nan)
        mfe = np.maximum(np.nanmax(Hm, axis=1) - en, 0.0)
        mae = np.maximum(en - np.nanmin(Lm, axis=1), 0.0)
        sm = (Lm <= st[:, None]) & valid
        k_stop = np.where(sm.any(axis=1), sm.argmax(axis=1), BIG)
        if entry_b:
            k_stop = np.where(l[ee] <= st, -1, k_stop)
        k_sma = _first((Hm >= Sm) & valid)
        k1 = _first((Hm >= (en + R)[:, None]) & valid)
        k2 = _first((Hm >= (en + 2 * R)[:, None]) & valid)
        chunks.append(pd.DataFrame({
            "mfe": mfe, "mae": mae, "R": R, "stopped": k_stop < BIG,
            "sma_before_stop": k_sma < k_stop, "r1_before_stop": k1 < k_stop, "r2_before_stop": k2 < k_stop}))
    out = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    out.insert(0, "sig", sig_i)
    out["atr"] = atr[out["sig"].to_numpy()]
    out["mfe_atr"] = out["mfe"] / out["atr"]
    out["mae_atr"] = out["mae"] / out["atr"]
    out["mfe_R"] = out["mfe"] / out["R"]
    out["mae_R"] = out["mae"] / out["R"]
    return out, n_excl


# ---------------------------------------------------------------------------------------------- STEP 4 trade sim
def simulate_trades(sig_i, e, entry, stop, entry_b, exit_kind):
    """Independent per-signal trade (each as if taken). exit_kind: 'SMA' (target = SMA(21) of the previous bar,
    recomputed every bar, max hold 60 min), '2R' (target entry + 2R, max hold 60 min), 'T30' (time exit at the
    close of the last bar within 30 minutes). The stop is always active. Same bar stop+target -> STOP wins; a bar
    that gaps below the stop fills at its open. Targets fill at the target level. For entry B a fill bar whose
    low <= stop counts as stopped. For 'SMA' a signal whose entry is already at/above the SMA has no target and
    is skipped. Returns DataFrame: sig, e, exit_bar, entry, exit, R, kind (stop/target/time)."""
    horizon = 30 if exit_kind == "T30" else 60
    hi, ok = window_hi(e, horizon)
    keep = ok & (entry - stop > 0)
    if exit_kind == "SMA":
        keep &= sma[e] > entry
    sig_i, e, entry, stop, hi = sig_i[keep], e[keep], entry[keep], stop[keep], hi[keep]
    ar = np.arange(horizon)[None, :]
    rows = []
    for s in range(0, len(e), 15000):
        sl = slice(s, s + 15000)
        ee, en, st, hh, si = e[sl], entry[sl], stop[sl], hi[sl], sig_i[sl]
        R = en - st
        cols = ee[:, None] + 1 + ar
        valid = cols <= hh[:, None]
        cc = np.minimum(cols, N - 1)
        Hm = np.where(valid, h[cc], np.nan)
        Lm = np.where(valid, l[cc], np.nan)
        Om = np.where(valid, o[cc], np.nan)
        sm = (Lm <= st[:, None]) & valid
        k_stop = np.where(sm.any(axis=1), sm.argmax(axis=1), BIG)
        fill_bar_stop = (l[ee] <= st) if entry_b else np.zeros(len(ee), bool)
        if exit_kind == "SMA":
            Tm = np.where(valid, sma_prev[cc], np.nan)
            k_t = _first((Hm >= Tm) & valid)
            tprice = lambda kk: Tm[np.arange(len(kk)), np.minimum(kk, horizon - 1)]  # noqa: E731
        elif exit_kind == "2R":
            tgt = en + 2 * R
            k_t = _first((Hm >= tgt[:, None]) & valid)
            tprice = lambda kk: tgt                                                    # noqa: E731
        else:
            k_t = np.full(len(ee), BIG + 1)
            tprice = lambda kk: np.zeros(len(kk))                                      # noqa: E731
        stop_first = (k_stop < BIG) & (k_stop <= k_t)
        tgt_first = (k_t < k_stop) & (k_t <= BIG)
        kk_s = np.minimum(k_stop, horizon - 1)
        stop_fill = np.minimum(st, Om[np.arange(len(ee)), kk_s])
        stop_fill = np.where(np.isnan(stop_fill), st, stop_fill)
        kk_t = np.minimum(k_t, horizon - 1)
        exit_bar = np.where(fill_bar_stop, ee, np.where(stop_first, ee + 1 + kk_s,
                            np.where(tgt_first, ee + 1 + kk_t, hh)))
        exit_px = np.where(fill_bar_stop, st, np.where(stop_first, stop_fill,
                           np.where(tgt_first, tprice(kk_t), c[np.minimum(hh, N - 1)])))
        kind = np.where(fill_bar_stop | stop_first, "stop", np.where(tgt_first, "target", "time"))
        rows.append(pd.DataFrame({"sig": si, "e": ee, "exit_bar": exit_bar, "entry": en, "exit": exit_px,
                                  "R": R, "kind": kind}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["sig", "e", "exit_bar", "entry", "exit", "R", "kind"])


def one_at_a_time(trades):
    """Chronological by signal bar; skip a signal that occurs at or before the previous accepted trade's exit bar."""
    tr = trades.sort_values(["sig", "e"]).reset_index(drop=True)
    sig = tr["sig"].to_numpy()
    ex = tr["exit_bar"].to_numpy()
    keep = np.zeros(len(tr), bool)
    busy = -1
    for i in range(len(tr)):
        if sig[i] > busy:
            keep[i] = True
            busy = ex[i]
    return tr[keep].reset_index(drop=True)


COMMISSION_PER_SIDE = 1.0
SLIP_TICKS = 2.0


def pnl_columns(tr):
    gross = (tr["exit"] - tr["entry"]) * MULT
    slip_pts = SLIP_TICKS * TICK
    net = ((tr["exit"] - slip_pts) - (tr["entry"] + slip_pts)) * MULT - 2 * COMMISSION_PER_SIDE
    return gross.to_numpy(), net.to_numpy()


def perf(pnl, per_flag=None):
    """dict: trades, win_rate, PF, net, max_dd ($, peak-to-trough on closed-trade equity)."""
    n = len(pnl)
    if n == 0:
        return {"trades": 0, "win%": np.nan, "PF": np.nan, "pnl": 0.0, "maxDD": 0.0}
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    eq = np.cumsum(pnl)
    dd = (np.maximum.accumulate(np.r_[0.0, eq]) - np.r_[0.0, eq]).max()
    return {"trades": n, "win%": 100.0 * (pnl > 0).mean(), "PF": (wins / losses) if losses > 0 else np.inf,
            "pnl": float(pnl.sum()), "maxDD": float(dd)}


def random_matched(sig, rng, ratio=1):
    """Random valid 1-minute bars matched on (period, 15-minute time-of-day slot) to the signals."""
    pool = np.flatnonzero(base_valid)
    pk = per[pool] * 100000 + mod[pool] // 15
    by = {k: pool[pk == k] for k in np.unique(pk)}
    keys, cnts = np.unique(per[sig] * 100000 + mod[sig] // 15, return_counts=True)
    out = []
    for k, n_ in zip(keys, cnts):
        cand = by.get(k)
        if cand is not None and len(cand):
            out.append(rng.choice(cand, min(len(cand), ratio * n_), replace=False))
    return np.sort(np.concatenate(out))
