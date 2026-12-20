"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard or any strategy. No exits are chosen.

IDEA (LONG ONLY, 1-minute): Bollinger 3-sigma + RSI oversold + small reversal candle ("BBR").
QUESTION: what does price do in the 60 minutes AFTER the entry, with NO exit?

VAULT RULE: only data up to 2023-12-31. The frozen 1-minute snapshot is read with a `Date < 2024-01-01`
parquet filter (+ hard assert). Nothing from 2024 onward is loaded or printed. All times ET.

INDICATORS / SIGNAL: imported from dashboard/bbr.py - the SAME module the chart indicator uses, so the signals
measured here are exactly the ones drawn on the chart (TradingView-exact SMA(21)+3*population-stdev bands,
Wilder RSI(14), Wilder ATR(14); see that file for the rules). Indicators are computed over the full bar
sequence like TradingView does; the first 2000 bars are skipped (Wilder warm-up).

SETTINGS GRID (16 signal sets): NEAR_ATR in {0, 0.25, 0.5, 1.0} x BODY_FRAC in {0.5, 0.75} x RSI mode
  {"win3": RSI<30 on the reversal bar or any of the 3 bars before, "bar": RSI<30 on the reversal bar itself}.
ENTRIES: A = close of the reversal bar. B = buy stop 1 tick above the reversal bar's high, valid for the next
  3 bars (first bar whose high >= trigger fills at max(open, trigger); not triggered -> no trade).
STOPS: S1 = reversal bar low - 1 tick. S2 = lowest low of the last 10 bars (incl. the reversal bar) - 1 tick.
  R = entry - stop. (64 outcome sets = 16 x 2 entries x 2 stops.)

OUTCOME (60 minutes after entry, no exit): bars with time in (entry bar, entry bar + 60 min].
  MFE = max(0, max high - entry); MAE = max(0, entry - min low) (adverse excursion, shown as a positive
  distance), in points and in R. Time to MFE in minutes (bar granularity). "Reach X before the stop":
  the first bar whose high >= X comes strictly BEFORE the first bar whose low <= stop; if both happen in the
  same bar the STOP counts first (conservative). For entry B the trigger bar itself also counts for the stop
  (low <= stop in the fill bar = stopped). SMA(21) / upper 3-sigma targets are the band values AT each
  following bar (they move), not frozen at entry. The stop is only used to classify the path - the
  excursions (MFE/MAE) are measured over the full 60 minutes regardless.
GAPS / ROLLS: signals on roll dates (MNQ_rolls.json, calendar OR 18:00-ET session date) are skipped; the
  21-bar lookback must span <= 30 minutes; the 60-minute window must have no gap > 10 minutes and must reach
  to within 10 minutes of its end (signals that fail are excluded and counted).

COMPARISONS (to see what each condition adds):
  NOCANDLE: bars near the band + RSI<30 (same NEAR_ATR / RSI mode), WITHOUT the reversal candle, entry A.
  RANDOM:   random valid 1-minute bars matched to each reversal signal set on (period, 15-minute time-of-day
            slot), 5 per signal, entry A, same two stops (computed from the random bar).
Every qualifying signal is counted (no de-clustering); n_clusters = signals separated by > 10 minutes, to show
how much consecutive-bar overlap there is.

BREAKDOWNS: per year, 2019-2021 vs 2022-2023, session of the reversal bar (Asia 18:00-03:00, Europe 03:00-09:30,
US 09:30-16:00, post 16:00-18:00), signals per year and per trading day.
OUTPUT: printed tables + research/bbr_after_entry_results.csv (every scope of every set).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import bbr  # noqa: E402  (read-only reuse, the same module the chart uses)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 500)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

RES = ROOT / "research"
SNAPSHOT = RES / "_mnq_1m_snapshot_first_hour_addon.parquet"
ROLLS_JSON = ROOT / "data_cache" / "MNQ_rolls.json"
VAULT_EXCL = pd.Timestamp("2024-01-01")
P2_START = pd.Timestamp("2022-01-01")
TICK = bbr.TICK
H_WIN = 60
WARMUP = 2000
RNG = np.random.default_rng(11)
NEARS = [0.0, 0.25, 0.5, 1.0]
BODIES = [0.5, 0.75]
RSI_MODES = {"win3": 3, "bar": 0}
RAND_RATIO = 5
BIG = 10 ** 6


def hdr(t_):
    print("\n" + "=" * 150 + f"\n{t_}\n" + "=" * 150)


# ============================================================================================ DATA
hdr("DATA (frozen snapshot, vault: index < 2024-01-01 only)")
m1 = pd.read_parquet(SNAPSHOT, engine="pyarrow", filters=[("Date", "<", VAULT_EXCL)]).sort_index()
assert len(m1) and m1.index.max() < VAULT_EXCL, "VAULT VIOLATION"
t = m1.index
N = len(m1)
print(f"1m bars: {N:,}   {t.min()} -> {t.max()}")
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
print(f"bars passing lookback/roll/warm-up/indicator checks: {base_valid.sum():,} of {N:,}")

# trading days per year (18:00-anchored session labels with >= 300 valid bars)
dl = pd.Series(sess_lbl[base_valid]).value_counts()
dl = dl[dl >= 300]
days_per_year = pd.Series(dl.index.year).value_counts().sort_index()
days_per_period = {0: int(days_per_year.reindex([2019, 2020, 2021]).fillna(0).sum()),
                   1: int(days_per_year.reindex([2022, 2023]).fillna(0).sum())}
total_days = int(days_per_year.sum())
print("trading days per year:", days_per_year.to_dict())

# session of the reversal bar (ET)
SESSIONS = {
    "Asia(18:00-03:00)": (hour >= 18) | (hour < 3),
    "Europe(03:00-09:30)": (mod >= 180) & (mod < 570),
    "US(09:30-16:00)": (mod >= 570) & (mod < 960),
    "post(16:00-18:00)": (mod >= 960) & (mod < 1080),
}

# ============================================================================================ OUTCOMES


def window_hi(e):
    hi = np.searchsorted(tmin, tmin[e] + H_WIN, side="right") - 1
    ok = (hi > e) & (tmin[np.minimum(hi, N - 1)] >= tmin[e] + H_WIN - 10) & ((cg[np.minimum(hi, N - 1)] - cg[e]) == 0)
    return hi, ok


def outcomes(sig_i, e, entry, stop, entry_b):
    """Per-signal 60-minute outcome. sig_i: reversal bar index; e: entry bar index; entry/stop prices.
    Returns (DataFrame of metrics for the signals with a complete window, n_excluded)."""
    hi, ok = window_hi(e)
    keep = ok & (entry - stop > 0)
    n_excl = int((~keep).sum())
    sig_i, e, entry, stop, hi = sig_i[keep], e[keep], entry[keep], stop[keep], hi[keep]
    chunks = []
    K = H_WIN
    ar = np.arange(K)[None, :]
    for s in range(0, len(e), 15000):
        sl = slice(s, s + 15000)
        ee, en, st, hh = e[sl], entry[sl], stop[sl], hi[sl]
        cols = ee[:, None] + 1 + ar
        valid = cols <= hh[:, None]
        cc = np.minimum(cols, N - 1)
        Hm = np.where(valid, h[cc], np.nan)
        Lm = np.where(valid, l[cc], np.nan)
        Sm = np.where(valid, sma[cc], np.nan)
        Um = np.where(valid, upper[cc], np.nan)
        mfe = np.maximum(np.nanmax(Hm, axis=1) - en, 0.0)
        mae = np.maximum(en - np.nanmin(Lm, axis=1), 0.0)
        kmax = np.nanargmax(Hm, axis=1)
        t_mfe = np.where(mfe > 0, tmin[np.minimum(ee + 1 + kmax, N - 1)] - tmin[ee], 0)
        sm = (Lm <= st[:, None]) & valid
        k_stop = np.where(sm.any(axis=1), sm.argmax(axis=1), BIG)
        if entry_b:
            k_stop = np.where(l[ee] <= st, -1, k_stop)

        def first(mask):
            return np.where(mask.any(axis=1), mask.argmax(axis=1), BIG + 1)

        k_sma = first((Hm >= Sm) & valid)
        k_up = first((Hm >= Um) & valid)
        row = {"mfe": mfe, "mae": mae, "R": en - st, "t_mfe": t_mfe,
               "stopped": k_stop < BIG,
               "sma_before_stop": k_sma < k_stop, "upper_before_stop": k_up < k_stop}
        k10 = None
        for T in (10, 20, 30, 50):
            kx = first((Hm >= (en + T)[:, None]) & valid)
            row[f"p{T}_before_stop"] = kx < k_stop
            if T == 10:
                k10 = kx
        row["stop_before_p10"] = (k_stop < BIG) & (k_stop <= k10)
        row["stop_before_sma"] = (k_stop < BIG) & (k_stop <= k_sma)
        chunks.append(pd.DataFrame(row))
    out = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    out.insert(0, "sig", sig_i)
    out["mfe_R"] = out["mfe"] / out["R"]
    out["mae_R"] = out["mae"] / out["R"]
    # volatility-normalised excursions: signals fire when price is > 3 sigma out (high volatility), so points
    # are inflated vs random bars; dividing by the ATR(14) of the signal bar removes that effect.
    out["atr"] = atr[out["sig"].to_numpy()]
    out["mfe_atr"] = out["mfe"] / out["atr"]
    out["mae_atr"] = out["mae"] / out["atr"]
    return out, n_excl


def stops_for(i):
    s1 = l[i] - TICK
    low10 = pd.Series(l).rolling(10).min().to_numpy()
    s2 = low10[i] - TICK
    return {"S1": s1, "S2": s2}


LOW10 = pd.Series(l).rolling(10).min().to_numpy()


def entries_for(sig_i, entry_type):
    """-> (sig_i kept, entry bar index e, entry price, stop dict) after resolving entry type."""
    if entry_type == "A":
        e = sig_i.copy()
        entry = c[sig_i]
        keep = np.ones(len(sig_i), bool)
    else:
        trig = h[sig_i] + TICK
        ok3 = sig_i + 3 < N
        sig_i = sig_i[ok3]
        trig = trig[ok3]
        near = (tmin[sig_i + 3] - tmin[sig_i]) <= 10        # the 3-bar validity must not hide a gap
        sig_i, trig = sig_i[near], trig[near]
        hit = np.column_stack([h[sig_i + k] >= trig for k in (1, 2, 3)])
        any_ = hit.any(axis=1)
        sig_i, trig, hit = sig_i[any_], trig[any_], hit[any_]
        kfill = hit.argmax(axis=1) + 1
        e = sig_i + kfill
        entry = np.maximum(o[e], trig)
    stops = {"S1": l[sig_i] - TICK, "S2": LOW10[sig_i] - TICK}
    return sig_i, e, entry, stops


# ============================================================================================ AGGREGATION
SCOPES = {"all": lambda sig: np.ones(len(sig), bool),
          "2019-2021": lambda sig: per[sig] == 0, "2022-2023": lambda sig: per[sig] == 1}
for nm_, msk_ in SESSIONS.items():
    SCOPES[nm_] = (lambda m_: (lambda sig: m_[sig]))(msk_)
for y_ in range(2019, 2024):
    SCOPES[f"year {y_}"] = (lambda yy: (lambda sig: year[sig] == yy))(y_)


def days_for(scope):
    if scope == "all":
        return total_days
    if scope == "2019-2021":
        return days_per_period[0]
    if scope == "2022-2023":
        return days_per_period[1]
    if scope.startswith("year "):
        return int(days_per_year.get(int(scope.split()[1]), 0))
    return np.nan  # session scopes: per-day not defined (a session is a part of a day)


def summarize(out, scope):
    sel = SCOPES[scope](out["sig"].to_numpy())
    d = out[sel]
    n = len(d)
    r = {"scope": scope, "n": n}
    if n == 0:
        return r
    sg = np.sort(d["sig"].to_numpy())
    r["n_clusters"] = int(1 + (np.diff(tmin[sg]) > 10).sum())
    dd = days_for(scope)
    r["per_day"] = n / dd if dd and not np.isnan(dd) and dd > 0 else np.nan
    for col, nm in (("mfe", "MFE_pts"), ("mfe_R", "MFE_R"), ("mae", "MAE_pts"), ("mae_R", "MAE_R"), ("t_mfe", "tMFE_min")):
        q = d[col].quantile([0.25, 0.5, 0.75]).to_numpy()
        r[f"{nm}_p25"], r[f"{nm}_med"], r[f"{nm}_p75"] = q
    r["R_med_pts"] = d["R"].median()
    r["ATR_med_pts"] = d["atr"].median()
    r["MFE_ATR_med"] = d["mfe_atr"].median()
    r["MAE_ATR_med"] = d["mae_atr"].median()
    for col, nm in (("sma_before_stop", "pct_SMA21"), ("upper_before_stop", "pct_Upper3s"),
                    ("p10_before_stop", "pct_+10"), ("p20_before_stop", "pct_+20"),
                    ("p30_before_stop", "pct_+30"), ("p50_before_stop", "pct_+50"),
                    ("stopped", "pct_stop_hit_60m"), ("stop_before_p10", "pct_stop_before_+10"),
                    ("stop_before_sma", "pct_stop_before_SMA")):
        r[nm] = 100.0 * d[col].mean()
    return r


ALL_ROWS = []


def record(set_name, kind, near, body, rsi_mode, entry_type, stop_name, out, n_sig, n_excl):
    for scope in SCOPES:
        r = summarize(out, scope)
        if r["n"] == 0 and scope != "all":
            continue
        r.update({"kind": kind, "set": set_name, "near_atr": near, "body_frac": body, "rsi_mode": rsi_mode,
                  "entry": entry_type, "stop": stop_name,
                  "signals_before_window_filter": n_sig if scope == "all" else np.nan,
                  "excluded_window_or_gap": n_excl if scope == "all" else np.nan})
        ALL_ROWS.append(r)


# ============================================================================================ RUN
hdr("RUNNING 16 signal sets x entries A/B x stops 1/2 (+ NOCANDLE and RANDOM comparisons)")
sig_sets = {}
for near in NEARS:
    for rmode, rwin in RSI_MODES.items():
        m_base = None
        for body in BODIES:
            masks = bbr.signal_masks(m1, ind, near_atr=near, body_frac=body, rsi_level=30.0, rsi_window=rwin)
            sig = np.flatnonzero(masks["signal"] & base_valid)
            sig_sets[(near, body, rmode)] = sig
            m_base = masks["base"] & base_valid
        sig_sets[(near, None, rmode)] = np.flatnonzero(m_base)        # NOCANDLE: near + RSI, no candle rule
counts = pd.DataFrame([{"near_atr": k[0], "body_frac": k[1] if k[1] is not None else "none(NOCANDLE)",
                        "rsi_mode": k[2], "signals": len(v)} for k, v in sig_sets.items()])
print(counts.to_string(index=False))


def run_set(sig, kind, near, body, rmode, entries, stop_names, label):
    for et in entries:
        s_i, e, entry, stops = entries_for(sig, et)
        n_sig = len(s_i)
        for sn in stop_names:
            out, n_excl = outcomes(s_i, e, entry, stops[sn], entry_b=(et == "B"))
            record(label, kind, near, body, rmode, et, sn, out, n_sig, n_excl)


def random_matched(sig):
    pool = np.flatnonzero(base_valid)
    pk = per[pool] * 100000 + mod[pool] // 15
    by = {k: pool[pk == k] for k in np.unique(pk)}
    keys, cnts = np.unique(per[sig] * 100000 + mod[sig] // 15, return_counts=True)
    out = []
    for k, n_ in zip(keys, cnts):
        cand = by.get(k)
        if cand is not None and len(cand):
            out.append(RNG.choice(cand, min(len(cand), RAND_RATIO * n_), replace=False))
    return np.sort(np.concatenate(out))


for (near, body, rmode), sig in sig_sets.items():
    if body is None:
        run_set(sig, "NOCANDLE", near, None, rmode, ["A"], ["S1", "S2"], f"NOCANDLE near={near} rsi={rmode}")
    else:
        lab = f"BBR near={near} body={body} rsi={rmode}"
        run_set(sig, "BBR", near, body, rmode, ["A", "B"], ["S1", "S2"], lab)
        rnd = random_matched(sig)
        run_set(rnd, "RANDOM", near, body, rmode, ["A"], ["S1", "S2"], f"RANDOM(matched to {lab})")

res = pd.DataFrame(ALL_ROWS)
res.to_csv(RES / "bbr_after_entry_results.csv", index=False)

# ============================================================================================ PRINT
MAIN_COLS = ["near_atr", "body_frac", "rsi_mode", "n", "n_clusters", "per_day", "MFE_pts_p25", "MFE_pts_med", "MFE_pts_p75",
             "MAE_pts_med", "MFE_R_med", "MAE_R_med", "ATR_med_pts", "MFE_ATR_med", "MAE_ATR_med", "tMFE_min_med",
             "pct_SMA21", "pct_Upper3s", "pct_+10", "pct_+20",
             "pct_+30", "pct_+50", "pct_stop_hit_60m", "pct_stop_before_+10"]


def show(df, title, cols):
    hdr(title)
    print(df[cols].to_string(index=False))


a = res[(res["scope"] == "all")]
for et in ("A", "B"):
    for sn in ("S1", "S2"):
        d = a[(a["kind"] == "BBR") & (a["entry"] == et) & (a["stop"] == sn)].sort_values(["rsi_mode", "near_atr", "body_frac"])
        show(d, f"BBR signals - ENTRY {et} - STOP {sn} - all 2019-2023 (60 min after entry, no exit)", MAIN_COLS)

for sn in ("S1", "S2"):
    d = a[(a["kind"] == "NOCANDLE") & (a["stop"] == sn)].sort_values(["rsi_mode", "near_atr"])
    show(d, f"COMPARISON 1 - NO reversal candle (near band + RSI<30), entry at that bar's close - STOP {sn}", MAIN_COLS)
for sn in ("S1", "S2"):
    d = a[(a["kind"] == "RANDOM") & (a["stop"] == sn)].sort_values(["rsi_mode", "near_atr", "body_frac"])
    show(d, f"COMPARISON 2 - RANDOM 1-min bars matched on period+time of day (5 per signal), entry at close - STOP {sn}", MAIN_COLS)

# default configuration breakdowns
dflt = res[(res["kind"] == "BBR") & (res["near_atr"] == 0.5) & (res["body_frac"] == 0.75) & (res["rsi_mode"] == "win3")]
BR_COLS = ["scope", "n", "per_day", "MFE_pts_med", "MAE_pts_med", "MFE_R_med", "MAE_R_med", "tMFE_min_med", "pct_SMA21",
           "pct_Upper3s", "pct_+10", "pct_+20", "pct_+30", "pct_+50", "pct_stop_hit_60m"]
for et in ("A", "B"):
    for sn in ("S1", "S2"):
        d = dflt[(dflt["entry"] == et) & (dflt["stop"] == sn)]
        show(d, f"DEFAULT CONFIG (near 0.5, body 0.75, RSI win3) - ENTRY {et} - STOP {sn} - by period / session / year", BR_COLS)

hdr("EXCLUSIONS (signals dropped because the 60-minute window had a gap > 10 min, was incomplete, or the stop was not below entry)")
ex = a[a["kind"] == "BBR"][["set", "entry", "stop", "signals_before_window_filter", "excluded_window_or_gap"]]
print(ex.groupby("entry")[["signals_before_window_filter", "excluded_window_or_gap"]].sum().to_string())

assert t.max() < VAULT_EXCL
print("\nVAULT CHECK PASSED: no data from 2024-01-01 onward was loaded or used.")
