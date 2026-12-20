"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard or any strategy. No strategy is built.

QUESTION: what do BIG RISES on the MNQ 15-minute chart have in common
  (1) BEFORE they start (so we could buy in advance), and
  (2) at their START (so we could join early)?

VAULT RULE: only data up to 2023-12-31 is ever loaded. The frozen 1-minute snapshot is read with a
`Date < 2024-01-01` parquet filter (+ hard asserts below); the VIX / VIX3M CSVs are streamed and the
read stops at the first line after 2023-12-31; the calendar CSV is asserted <= 2023-12-31. Nothing from
2024 onward is loaded or printed. The data starts 2019-05-05, so "2019" = May-December 2019.
All times are ET (the snapshot's own timestamps).

BARS: 15-minute bars aligned to the clock, built from 1-minute bars. A bar is valid if >= 12 of its 15
one-minute bars exist (2019 overnight is thin). Roll dates (MNQ_rolls.json, calendar date OR 18:00-ET
session date) are skipped as event/control starts and as members of an event window. An event window
needs contiguous bars. A lookback that crosses a gap / the 17:00-18:00 break is left MISSING (NaN) for
that feature - never filled.

ATR15 = Wilder 14-bar ATR of the 15-min bars, SHIFTED BY ONE BAR (atr_k) so it is known before the event.

EVENTS (UP; DOWN is the exact mirror):
  A. single bar: close - open >= K * atr_k, K = 2 and 3. A candidate within 4 bars of the previous
     same-direction candidate is part of the same cluster and dropped (only the first bar counts) -
     otherwise the "before" data of the 2nd bar is just the 1st big bar.
  B. multi-bar: start bar i is a swing low: max(High[i..i+3]) - Low[i] >= M * atr_k (M = 3 and 4), Low[i]
     <= the next 3 lows (the move starts at the lowest low) and <= the previous 2 lows. One event per move:
     greedy, a later candidate must start after the previous event's peak bar.
CONTROL: for each event set, random "normal" 15-min bars (valid bars that are not part of an event of that
  set) matched EXACTLY on (period, 15-min time-of-day slot) to the UP events; ratio = min(10, thinnest slot's
  pool/events) so the match stays exact even at 09:30. DOWN gets its own matched control for the DOWN-vs-CTRL
  test. Because time-of-day is matched by design, time-of-day features cannot be REAL by construction.
  SHAPE CONTROL (B only): a swing-low start bar is a 5-bar local low, which is partly built from the past
  (more likely after a decline). So B-flagged features are also tested against swing-low-shaped bars that did
  NOT rise (< 1.5 ATR), matched the same way; "survives_shape_control" must hold for a B finding to count.

FEATURES are measured at the OPEN of the start bar from data strictly before it (bar i-1 and earlier).
One exception, flagged "concurrent": startbar_vol_ratio (the start bar's own volume) - reported, but NOT
usable to anticipate; it is only meaningful for the JOIN-EARLY analysis.

STATISTICS (no scipy here): numeric features -> Mann-Whitney U (tie-corrected, normal approx) with
AUC-0.5 as effect size; yes/no features -> two-proportion z with the proportion difference as effect.
FLAG RULE (exactly as requested): UP differs from DOWN *and* from CONTROL, in the SAME direction, in BOTH
periods (p < 0.05 in all four tests, and the direction is the same in both periods).
  GENERAL ("big moves in general"): UP and DOWN both differ from CONTROL in the same direction in both
  periods but UP is not flagged. Everything else: noise / inconsistent.
MULTIPLE TESTING: every test run is counted; nominal false positives = 0.05 x tests. In addition the
  exact flag rule is re-run on label-shuffled data (permutation null) to see how many features get flagged
  by luck alone, and Bonferroni survivors are marked.
GOAL 1 (anticipate): for every valid bar, did a big rise (resp. drop) START within the next 4 bars (one
  hour)? Lift = P(rise starts | bucket) / base rate, per period. "Interesting" = lift >= 1.5 in BOTH
  periods (>= 30 events each) AND the same bucket's drop-lift excess is < half of its rise-lift excess.
  A circular-shift null (preserves autocorrelation) estimates how many interesting buckets chance gives.
GOAL 2 (join early): every first 15-min bar that rises >= 1 x ATR15 (not itself preceded by such a bar).
  Continuation = full event (>= 3 ATR from that bar's low within 4 bars). Which first-bar features separate
  continuers from failers; same on the down side.

OUTPUT: printed tables + CSVs in research/ (big_rise_*.csv). Run with --perms N (default 40).
"""
import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard.vwap import compute_vwap  # noqa: E402  (read-only reuse, not modified)

warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

RES = ROOT / "research"
SNAPSHOT = RES / "_mnq_1m_snapshot_first_hour_addon.parquet"
CAL_CSV = RES / "big_rise_calendar.csv"
VIX_CSV = ROOT / "data_cache" / "vix_daily.csv"
VIX3M_CSV = ROOT / "data_cache" / "vix3m_daily.csv"
ROLLS_JSON = ROOT / "data_cache" / "MNQ_rolls.json"

VAULT_EXCL = pd.Timestamp("2024-01-01")     # nothing at or after this is ever loaded
LAST_DAY = pd.Timestamp("2023-12-31")
P2_START = pd.Timestamp("2022-01-01")
PER_NAMES = ["2019-2021", "2022-2023"]
MIN_1M = 12
ATR_N = 14
BAR = np.timedelta64(15, "m")
DECLUSTER = 4
CONTROL_RATIO = 10
ALPHA = 0.05
MIN_N = 30
SEED = 7
SETS = [("A_K2", "A", 2.0), ("A_K3", "A", 3.0), ("B_M3", "B", 3.0), ("B_M4", "B", 4.0)]
CONCURRENT = {"startbar_vol_ratio"}

ap = argparse.ArgumentParser()
ap.add_argument("--perms", type=int, default=40)
ARGS = ap.parse_args()
rng = np.random.default_rng(SEED)


def hdr(t_):
    print("\n" + "=" * 140 + f"\n{t_}\n" + "=" * 140)


# ======================================================================================== 1. LOAD
hdr("1. DATA (frozen snapshot, vault: index < 2024-01-01 only)")
m1 = pd.read_parquet(SNAPSHOT, engine="pyarrow", filters=[("Date", "<", VAULT_EXCL)]).sort_index()
assert len(m1) > 0 and m1.index.max() < VAULT_EXCL, "VAULT VIOLATION"
print(f"1m bars loaded: {len(m1):,}   {m1.index.min()} -> {m1.index.max()}")

grp = m1.groupby(m1.index.floor("15min"))
bars = grp.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
               Close=("Close", "last"), Volume=("Volume", "sum"), n1m=("Close", "size"))
n_all = len(bars)
bars = bars[bars["n1m"] >= MIN_1M]
print(f"15m buckets: {n_all:,}  valid (>= {MIN_1M}/15 one-minute bars): {len(bars):,}")

t = bars.index
tv = t.to_numpy().astype("datetime64[ns]")
N = len(bars)
o = bars["Open"].to_numpy(float)
h = bars["High"].to_numpy(float)
l = bars["Low"].to_numpy(float)
c = bars["Close"].to_numpy(float)
v = bars["Volume"].to_numpy(float)
hour = t.hour.to_numpy()
minute = t.minute.to_numpy()
mod = hour * 60 + minute                         # minute of day, ET
year = t.year.to_numpy()
per = (t >= P2_START).astype(int)                # 0 = 2019-2021, 1 = 2022-2023
sess = (t - pd.Timedelta(hours=18)).normalize()  # session label = calendar date of its 18:00 ET start
cal = t.normalize()

rolls = json.loads(ROLLS_JSON.read_text(encoding="utf-8"))
roll_dates = set(pd.to_datetime([r["date"] for r in rolls["rolls"] if r["date"] <= "2023-12-31"]).normalize())
roll_day = np.asarray(sess.isin(roll_dates) | cal.isin(roll_dates))
print(f"roll dates (<= 2023): {len(roll_dates)}   bars on a roll date (excluded as event/control): {roll_day.sum():,}")

contig = np.zeros(N, bool)
contig[1:] = np.diff(tv) == BAR
run = pd.Series(np.arange(N)).groupby(np.cumsum(~contig)).cumcount().to_numpy()   # contiguous predecessors of i

prev_c = np.r_[np.nan, c[:-1]]
tr = np.where(contig, np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)]), h - l)
atr = pd.Series(tr).ewm(alpha=1.0 / ATR_N, adjust=False, min_periods=ATR_N).mean().to_numpy()
atr_k = np.r_[np.nan, atr[:-1]]                  # ATR known BEFORE bar i opens


def fwd_stat(arr, k, fn, off=0):
    """fn over arr[i+off : i+off+k]; NaN where the window runs past the end."""
    out = np.full(N, np.nan)
    sw = sliding_window_view(arr, k)
    m = len(sw) - off
    if m > 0:
        out[:m] = fn(sw[off:off + m], axis=1)
    return out


fwd4_contig = np.zeros(N, bool)
fwd4_contig[:N - 3] = run[3:] >= 3                                  # bars i..i+3 contiguous
fwd_dayok = fwd_stat(roll_day.astype(float), 4, np.max) == 0        # none of i..i+3 on a roll date
base_ok = np.isfinite(atr_k) & ~roll_day
base_ok_fwd = base_ok & fwd4_contig & fwd_dayok

# ======================================================================================== 2. EVENTS


def detect_A(O, C, K):
    body = (C - O) / atr_k
    cand = np.flatnonzero((body >= K) & base_ok)
    keep, last = [], -10 ** 9
    for i in cand:
        if i - last > DECLUSTER:
            keep.append(i)
        last = i
    return np.array(keep, int), len(cand)


def b_parts(H, L):
    """UP orientation. rise from this bar's low, next-3-lows min, and 'low <= previous 2 lows' flag."""
    rise = fwd_stat(H, 4, np.max) - L
    l_next3 = fwd_stat(L, 3, np.min, off=1)
    l1 = np.r_[np.nan, L[:-1]]
    l2 = np.r_[np.nan, np.nan, L[:-2]]
    left_ok = np.where(run >= 1, L <= l1, True) & np.where(run >= 2, L <= l2, True)
    return rise, l_next3, left_ok


def detect_B(H, L, M):
    """UP orientation. For DOWN pass H=-Low, L=-High (exact mirror)."""
    rise, l_next3, left_ok = b_parts(H, L)
    cand = np.flatnonzero((rise >= M * atr_k) & (L <= l_next3) & left_ok & base_ok_fwd)
    keep, last_end = [], -1
    for i in cand:
        if i <= last_end:
            continue
        keep.append(i)
        last_end = i + int(np.argmax(H[i:i + 4]))
    return np.array(keep, int), len(cand)


hdr("2. EVENTS")
EV, RAWN = {}, {}
for sname, kind, thr in SETS:
    if kind == "A":
        EV[(sname, "up")], RAWN[(sname, "up")] = detect_A(o, c, thr)
        EV[(sname, "dn")], RAWN[(sname, "dn")] = detect_A(-o, -c, thr)
    else:
        EV[(sname, "up")], RAWN[(sname, "up")] = detect_B(h, l, thr)
        EV[(sname, "dn")], RAWN[(sname, "dn")] = detect_B(-l, -h, thr)

ev_rows = []
for (sname, d), idx in EV.items():
    for i in idx:
        ev_rows.append((sname, d, int(i), t[i], PER_NAMES[per[i]], int(year[i]), float(atr_k[i])))
ev_df = pd.DataFrame(ev_rows, columns=["set", "dir", "bar_idx", "time", "period", "year", "atr15_pts"])
ev_df.to_csv(RES / "big_rise_events.csv", index=False)
cnt = pd.DataFrame({f"{s}_{d}": [len(EV[(s, d)]), RAWN[(s, d)]] for s, _, _ in SETS for d in ("up", "dn")},
                   index=["events", "raw_candidates(A:before declustering)"]).T
print(cnt.to_string())

# ---- per-year: 50 MNQ points in ATR15 + events per year
ok_atr = np.isfinite(atr_k)
yr = pd.DataFrame({"year": year[ok_atr], "atr": atr_k[ok_atr]}).groupby("year")["atr"].agg(["median", "mean", "count"])
yr["50pts_in_ATR15(median)"] = 50.0 / yr["median"]
yr["50pts_in_ATR15(mean)"] = 50.0 / yr["mean"]
for sname, _, _ in SETS:
    for d in ("up", "dn"):
        yr[f"{sname}_{d}"] = pd.Series(year[EV[(sname, d)]]).value_counts().reindex(yr.index).fillna(0).astype(int)
yr = yr.rename(columns={"median": "ATR15_median_pts", "mean": "ATR15_mean_pts", "count": "bars"})
print("\nATR15 (points) by year, what 50 MNQ points equals in ATR15, and number of events per year:")
print(yr.to_string())
yr.to_csv(RES / "big_rise_year_summary.csv")

# ---- controls: "normal" = a valid bar that is NOT part of an event of this set (start bar for A, the 4-bar window for B)
SETKIND = {s: k_ for s, k_, _ in SETS}


def event_window_mask(sname):
    m = np.zeros(N, bool)
    for d in ("up", "dn"):
        for i in EV[(sname, d)]:
            if SETKIND[sname] == "A":
                m[i] = True
            else:
                m[i:i + 4] = True
    return m


def sample_matched(ev_idx, pool_mask):
    """Control bars with EXACTLY the same (period, 15-min slot) distribution as ev_idx, ratio r = min(CONTROL_RATIO,
    thinnest slot's pool/events) so the match is exact even at the 09:30 slot where normal bars are scarce."""
    pl = np.flatnonzero(pool_mask)
    pkey = per[pl] * 10000 + mod[pl]
    by = {k: pl[pkey == k] for k in np.unique(pkey)}
    keys, cnts = np.unique(per[ev_idx] * 10000 + mod[ev_idx], return_counts=True)
    rs = [len(by.get(k, [])) / n_ for k, n_ in zip(keys, cnts) if n_ >= 5]
    r = min(CONTROL_RATIO, min(rs)) if rs else CONTROL_RATIO
    out = []
    for k, n_ in zip(keys, cnts):
        cand = by.get(k)
        if cand is None or len(cand) == 0:
            continue
        out.append(rng.choice(cand, min(len(cand), max(1, int(round(r * n_)))), replace=False))
    return np.sort(np.concatenate(out)), r


CTRL, CTRL_DN, SHAPE_CTRL, CTRL_INFO = {}, {}, {}, {}
for s_, kind_, _ in SETS:
    pm = base_ok_fwd & ~event_window_mask(s_)
    CTRL[s_], r_up = sample_matched(EV[(s_, "up")], pm)
    CTRL_DN[s_], r_dn = sample_matched(EV[(s_, "dn")], pm)
    sh_n = np.nan
    if kind_ == "B":
        # shape-matched control: swing-low-shaped bars (low <= next 3 lows and <= previous 2 lows) that did NOT rise
        rise_s, ln3_s, lok_s = b_parts(h, l)
        shape_pool = pm & (l <= ln3_s) & lok_s & (rise_s < 1.5 * atr_k)
        SHAPE_CTRL[s_], r_sh = sample_matched(EV[(s_, "up")], shape_pool)
        sh_n = len(SHAPE_CTRL[s_])
    # slot-matching check
    up_slots = pd.Series(per[EV[(s_, "up")]] * 10000 + mod[EV[(s_, "up")]]).value_counts(normalize=True)
    ct_slots = pd.Series(per[CTRL[s_]] * 10000 + mod[CTRL[s_]]).value_counts(normalize=True)
    mism = float((up_slots - ct_slots.reindex(up_slots.index).fillna(0)).abs().max())
    CTRL_INFO[s_] = {"ratio_used_UP": r_up, "ratio_used_DOWN": r_dn, "n_UP": len(EV[(s_, 'up')]), "n_CTRL_UP": len(CTRL[s_]),
                     "n_DOWN": len(EV[(s_, 'dn')]), "n_CTRL_DOWN": len(CTRL_DN[s_]), "n_shape_ctrl": sh_n,
                     "max_slot_share_mismatch_UP_vs_CTRL": mism}
print("\ncontrols (exact (period, 15-min-slot) matching; ratio = controls per event):")
print(pd.DataFrame(CTRL_INFO).T.to_string())

# ======================================================================================== 3. FEATURES
hdr("3. FEATURES (all measured with data strictly before the start bar, except the flagged concurrent one)")
F, KIND, GROUP = {}, {}, {}


def add(name, arr, kind, group):
    F[name] = np.asarray(arr, float)
    KIND[name] = kind
    GROUP[name] = group


def slot_baseline(x, slot, window=20, minp=10):
    d_ = pd.DataFrame({"x": np.asarray(x, float), "slot": slot})
    return d_.groupby("slot")["x"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=minp).mean()).to_numpy()


def slot_pct(x, slot, window=20, minp=10):
    """percentile (0-1) of x[i] among the previous `window` same-time-of-day values."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for s in np.unique(slot):
        ii = np.flatnonzero(slot == s)
        xs = x[ii]
        res = np.full(len(ii), np.nan)
        for k in range(len(ii)):
            if np.isnan(xs[k]):
                continue
            hist = xs[max(0, k - window):k]
            hist = hist[~np.isnan(hist)]
            if len(hist) >= minp:
                res[k] = (hist < xs[k]).mean() + 0.5 * (hist == xs[k]).mean()
        out[ii] = res
    return out


adj = run >= 1
p0 = np.r_[np.nan, c[:-1]]                       # previous bar's close = price at the start-bar open

# ---- TIME
for hh in range(24):
    add(f"hr_{hh:02d}", hour == hh, "bin", "TIME")
for mm in (0, 15, 30, 45):
    add(f"min_{mm:02d}", minute == mm, "bin", "TIME")
sg = {"sess_asia(18:00-02:59)": (mod >= 1080) | (mod < 180), "sess_europe(03:00-09:29)": (mod >= 180) & (mod < 570),
      "sess_us_open(09:30-10:59)": (mod >= 570) & (mod < 660), "sess_us_mid(11:00-13:59)": (mod >= 660) & (mod < 840),
      "sess_us_pm(14:00-15:59)": (mod >= 840) & (mod < 960), "sess_post(16:00-17:59)": (mod >= 960) & (mod < 1080)}
for k_, a_ in sg.items():
    add(k_, a_, "bin", "TIME")
dow = t.dayofweek.to_numpy()
for nm, d_ in zip(["mon", "tue", "wed", "thu", "fri", "sun"], [0, 1, 2, 3, 4, 6]):
    add(f"dow_{nm}", dow == d_, "bin", "TIME")
for nm, xm in [("asia_1800", 1080), ("europe_0300", 180), ("us_0930", 570), ("rel_0830", 510), ("rel_1000", 600),
               ("fomc_1400", 840)]:
    add(f"min_since_{nm}", (mod - xm) % 1440, "num", "TIME")

# first / last trading day of month (RTH days present in the data)
rdf = pd.DataFrame({"d": cal[(mod >= 570) & (mod < 960)], "o": o[(mod >= 570) & (mod < 960)],
                    "h": h[(mod >= 570) & (mod < 960)], "l": l[(mod >= 570) & (mod < 960)],
                    "c": c[(mod >= 570) & (mod < 960)]})
rth = rdf.groupby("d").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("o", "size"))
rth = rth[rth["n"] >= 20]
rth_dates = pd.Series(rth.index, index=rth.index)
mkey = rth_dates.dt.to_period("M")
first_td = set(rth_dates.groupby(mkey).min()) - {rth_dates.min()}       # first month starts mid-month: unknown
last_td = set(rth_dates.groupby(mkey).max())
add("first_trading_day_of_month", cal.isin(first_td), "bin", "TIME")
add("last_trading_day_of_month", cal.isin(last_td), "bin", "TIME")

# ---- VOLUME
vs = pd.Series(v)
vol4 = np.where(run >= 4, vs.rolling(4).sum().shift(1).to_numpy(), np.nan)
add("vol1h_vs_20d_same_slot", vol4 / slot_baseline(vol4, mod), "num", "VOLUME")
s2 = vs.rolling(2).sum()
with np.errstate(all="ignore"):
    vt = np.log(s2.shift(1).to_numpy() / s2.shift(3).to_numpy())
add("vol_trend_last4bars(log last2/prev2)", np.where(run >= 4, vt, np.nan), "num", "VOLUME")
add("startbar_vol_ratio", v / slot_baseline(v, mod), "num", "VOLUME")   # CONCURRENT (own bar)

# ---- VOLATILITY
cs = pd.Series(c)
sma20 = cs.rolling(20).mean()
bbw = (4 * cs.rolling(20).std(ddof=0) / sma20).shift(1).to_numpy()
add("atr15_pct_vs_20d_same_slot", np.where(adj, slot_pct(atr_k, mod), np.nan), "num", "VOLATILITY")
add("bb_width_pct_vs_20d_same_slot", np.where(adj, slot_pct(bbw, mod), np.nan), "num", "VOLATILITY")
h4 = pd.Series(h).rolling(4).max().shift(1).to_numpy()
l4 = pd.Series(l).rolling(4).min().shift(1).to_numpy()
add("range_last4bars_in_ATR", np.where(run >= 4, (h4 - l4) / atr_k, np.nan), "num", "VOLATILITY")

# ---- PRICE STRUCTURE
ema20 = cs.ewm(span=20, adjust=False, min_periods=20).mean()
add("dist_EMA20_in_ATR", np.where(adj, (p0 - ema20.shift(1).to_numpy()) / atr_k, np.nan), "num", "STRUCTURE")
add("dist_SMA20_in_ATR", np.where(adj, (p0 - sma20.shift(1).to_numpy()) / atr_k, np.nan), "num", "STRUCTURE")
vw = compute_vwap(m1, anchor="Session", source="hlc3", band_mode="Standard Deviation", multipliers=(1.0,))["vwap"]
vw_pre = vw.reindex(t - pd.Timedelta(minutes=1), method="ffill", tolerance=pd.Timedelta(minutes=5)).to_numpy()
vw_end = vw.reindex(t + pd.Timedelta(minutes=14), method="ffill", tolerance=pd.Timedelta(minutes=5)).to_numpy()
add("dist_session_VWAP_in_ATR", np.where(adj, (p0 - vw_pre) / atr_k, np.nan), "num", "STRUCTURE")

sdf = pd.DataFrame({"s": sess.to_numpy(), "h": h, "l": l})
sdf["ch"] = sdf.groupby("s")["h"].cummax()
sdf["cl"] = sdf.groupby("s")["l"].cummin()
n_in_sess = sdf.groupby("s").cumcount().to_numpy()
day_hi = sdf.groupby("s")["ch"].shift(1).to_numpy()
day_lo = sdf.groupby("s")["cl"].shift(1).to_numpy()
okd = adj & (n_in_sess >= 4) & (day_hi > day_lo)
add("pos_in_day_range_so_far(0-1)", np.where(okd, (p0 - day_lo) / (day_hi - day_lo), np.nan), "num", "STRUCTURE")
add("dist_day_high_so_far_in_ATR", np.where(okd, (p0 - day_hi) / atr_k, np.nan), "num", "STRUCTURE")
add("dist_day_low_so_far_in_ATR", np.where(okd, (p0 - day_lo) / atr_k, np.nan), "num", "STRUCTURE")

rt = rth.reset_index().rename(columns={"d": "date"})
rt["end"] = (rt["date"] + pd.Timedelta(hours=16)).astype("datetime64[ns]")
mg = pd.merge_asof(pd.DataFrame({"t": t.astype("datetime64[ns]")}), rt[["end", "h", "l", "c"]],
                   left_on="t", right_on="end", direction="backward")
add("dist_prevRTH_high_in_ATR", np.where(adj, (p0 - mg["h"].to_numpy()) / atr_k, np.nan), "num", "STRUCTURE")
add("dist_prevRTH_low_in_ATR", np.where(adj, (p0 - mg["l"].to_numpy()) / atr_k, np.nan), "num", "STRUCTURE")
add("dist_prevRTH_close_in_ATR", np.where(adj, (p0 - mg["c"].to_numpy()) / atr_k, np.nan), "num", "STRUCTURE")

on_mask = (mod >= 1080) | (mod < 570)
odf = pd.DataFrame({"s": sess.to_numpy(), "h": np.where(on_mask, h, np.nan), "l": np.where(on_mask, l, np.nan)})
odf["ch"] = odf.groupby("s")["h"].cummax()
odf["cl"] = odf.groupby("s")["l"].cummin()
odf["ch"] = odf.groupby("s")["ch"].ffill()
odf["cl"] = odf.groupby("s")["cl"].ffill()
on_hi = odf.groupby("s")["ch"].shift(1).to_numpy()
on_lo = odf.groupby("s")["cl"].shift(1).to_numpy()
add("dist_overnight_high_in_ATR", np.where(adj, (p0 - on_hi) / atr_k, np.nan), "num", "STRUCTURE")
add("dist_overnight_low_in_ATR", np.where(adj, (p0 - on_lo) / atr_k, np.nan), "num", "STRUCTURE")

c5 = np.r_[[np.nan] * 5, c[:-5]]
c17 = np.r_[[np.nan] * 17, c[:-17]]
add("return_last4bars_in_ATR", np.where(run >= 5, (p0 - c5) / atr_k, np.nan), "num", "STRUCTURE")
add("return_last16bars_in_ATR", np.where(run >= 17, (p0 - c17) / atr_k, np.nan), "num", "STRUCTURE")
down_b, up_b = c < o, c > o
st_dn = pd.Series(down_b.astype(int)).groupby((~down_b).cumsum()).cumsum().to_numpy()
st_up = pd.Series(up_b.astype(int)).groupby((~up_b).cumsum()).cumsum().to_numpy()
add("consecutive_down_bars", np.where(adj, np.minimum(np.r_[0, st_dn[:-1]], run), np.nan), "num", "STRUCTURE")
add("consecutive_up_bars", np.where(adj, np.minimum(np.r_[0, st_up[:-1]], run), np.nan), "num", "STRUCTURE")
dlt = cs.diff()
rs = dlt.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / \
     (-dlt.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
rsi = (100 - 100 / (1 + rs)).to_numpy()
add("RSI14_15m", np.where(adj, np.r_[np.nan, rsi[:-1]], np.nan), "num", "STRUCTURE")
rng_b = h - l
cl_loc = np.where(rng_b > 0, (c - l) / rng_b, np.nan)
add("prev_bar_close_location(0-1)", np.where(adj, np.r_[np.nan, cl_loc[:-1]], np.nan), "num", "STRUCTURE")

# ---- SESSION CONTEXT
rp_c = rth["c"].shift(1)
gap_pct = (rth["o"] - rp_c) / rp_c * 100
gap_pct[(rth_dates - rth_dates.shift(1)).dt.days > 5] = np.nan
in_rth = (mod >= 570) & (mod <= 945)
add("gap_at_0930_pct(RTH bars only)", np.where(in_rth, gap_pct.reindex(cal).to_numpy(), np.nan), "num", "SESSION")
o_s, c_s = pd.Series(o, index=t), pd.Series(c, index=t)
fh_o = o_s.reindex(rth.index + pd.Timedelta(minutes=570)).to_numpy()
fh_c = c_s.reindex(rth.index + pd.Timedelta(minutes=615)).to_numpy()
fh = pd.Series((fh_c - fh_o) / fh_o * 100, index=rth.index)
add("first_hour_return_pct(bars>=10:30)", np.where((mod >= 630) & (mod <= 945), fh.reindex(cal).to_numpy(), np.nan),
    "num", "SESSION")

# ---- MARKET / MACRO (VIX: previous day close only)


def read_daily_close(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            d_ = pd.to_datetime(parts[0], format="%m/%d/%Y")
            if d_ > LAST_DAY:                      # vault: stop reading at the first line after 2023-12-31
                break
            rows.append((d_, float(parts[4])))
    s_ = pd.Series([r[1] for r in rows], index=pd.DatetimeIndex([r[0] for r in rows]))
    assert s_.index.is_monotonic_increasing and s_.index.max() <= LAST_DAY
    return s_


vix, vix3m = read_daily_close(VIX_CSV), read_daily_close(VIX3M_CSV)
vix = vix[vix.index >= pd.Timestamp("2018-01-01")]
vix_pct = pd.Series([(vix.iloc[max(0, k - 251):k + 1] <= vix.iloc[k]).mean() for k in range(len(vix))], index=vix.index)
vix_chg = vix / vix.shift(1) - 1
vix_ratio = vix / vix3m.reindex(vix.index, method="ffill", tolerance=pd.Timedelta(days=4))
vpos = np.searchsorted(vix.index.to_numpy(), cal.to_numpy(), side="left") - 1   # last VIX date STRICTLY before the bar's date
vok = vpos >= 1


def vsel(s_):
    arr = s_.to_numpy()
    return np.where(vok, arr[np.clip(vpos, 0, len(arr) - 1)], np.nan)


add("VIX_prev_close", vsel(vix), "num", "MACRO")
add("VIX_percentile_252d", vsel(vix_pct), "num", "MACRO")
add("VIX_change_prev_day_pct", vsel(vix_chg * 100), "num", "MACRO")
add("VIX_over_VIX3M", vsel(vix_ratio), "num", "MACRO")

cal_ev = pd.read_csv(CAL_CSV, parse_dates=["date"])
assert cal_ev["date"].max() <= LAST_DAY
dsets = {k_: set(cal_ev.loc[cal_ev["event"] == k_, "date"]) for k_ in ("FOMC", "CPI", "NFP")}
sched_fomc = set(cal_ev.loc[(cal_ev["event"] == "FOMC") & (cal_ev["type"] == "scheduled_decision"), "date"])
d_f, d_c, d_n = (cal.isin(dsets[k_]) for k_ in ("FOMC", "CPI", "NFP"))
add("day_FOMC_decision", d_f, "bin", "MACRO")
add("day_CPI_release", d_c, "bin", "MACRO")
add("day_NFP_release", d_n, "bin", "MACRO")
add("day_any_release(FOMC/CPI/NFP)", d_f | d_c | d_n, "bin", "MACRO")
p_f = cal.isin(sched_fomc) & (mod >= 840) & (mod < 870)
p_c = d_c & (mod >= 510) & (mod < 540)
p_n = d_n & (mod >= 510) & (mod < 540)
add("start_within30min_after_FOMC_1400", p_f, "bin", "MACRO")
add("start_within30min_after_CPI_0830", p_c, "bin", "MACRO")
add("start_within30min_after_NFP_0830", p_n, "bin", "MACRO")
add("start_within30min_after_any_release", p_f | p_c | p_n, "bin", "MACRO")

FEATS = list(F)
FM = np.column_stack([F[k_] for k_ in FEATS])
IS_BIN = np.array([KIND[k_] == "bin" for k_ in FEATS])
print(f"{len(FEATS)} features ({int(IS_BIN.sum())} yes/no, {int((~IS_BIN).sum())} numeric)")
print(pd.Series(GROUP).value_counts().to_string())

# ======================================================================================== 4. STATISTICS


def rank_avg(a):
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    flag = np.r_[True, sa[1:] != sa[:-1]]
    starts = np.flatnonzero(flag)
    ends = np.r_[starts[1:], len(a)]
    avg = (starts + ends + 1) / 2.0
    ranks = np.empty(len(a))
    ranks[order] = avg[np.cumsum(flag) - 1]
    return ranks, ends - starts


def test_num(x, y):
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 < MIN_N or n2 < MIN_N:
        return None
    ranks, tc = rank_avg(np.concatenate([x, y]))
    U = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    N_ = n1 + n2
    var = n1 * n2 / 12.0 * ((N_ + 1) - (tc ** 3 - tc).sum() / (N_ * (N_ - 1)))
    if var <= 0:
        return None
    z = (U - n1 * n2 / 2.0) / math.sqrt(var)
    auc = U / (n1 * n2)
    return auc - 0.5, int(np.sign(auc - 0.5)), math.erfc(abs(z) / math.sqrt(2))


def test_bin(x, y):
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 < MIN_N or n2 < MIN_N:
        return None
    k1, k2 = x.sum(), y.sum()
    kt, nt = k1 + k2, n1 + n2
    if kt < 10 or nt - kt < 10:
        return None
    pp = kt / nt
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    d_ = k1 / n1 - k2 / n2
    return d_, int(np.sign(d_)), math.erfc(abs(d_ / se) / math.sqrt(2))


def cmp(x, y, is_bin):
    return (test_bin if is_bin else test_num)(x, y)


def nmed(a, is_bin):
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return np.nan
    return float(a.mean() if is_bin else np.median(a))


# ======================================================================================== 5. ANALYSIS 1
hdr("4. ANALYSIS 1 - UP vs DOWN vs CONTROL for every feature, split by period")
n_tests = {"analysis1": 0}
cmp_rows = []
for sname, _, _ in SETS:
    G = {"UP": EV[(sname, "up")], "DOWN": EV[(sname, "dn")], "CTRL": CTRL[sname], "CTRLD": CTRL_DN[sname]}
    if sname in SHAPE_CTRL:
        G["SHAPE"] = SHAPE_CTRL[sname]
    for pc, pname in enumerate(PER_NAMES):
        Xg = {k_: FM[v_[per[v_] == pc]] for k_, v_ in G.items()}
        for j, fn in enumerate(FEATS):
            xu, xd, xc, xcd = Xg["UP"][:, j], Xg["DOWN"][:, j], Xg["CTRL"][:, j], Xg["CTRLD"][:, j]
            ib = bool(IS_BIN[j])
            r = {"set": sname, "feature": fn, "group": GROUP[fn], "kind": KIND[fn], "period": pname,
                 "n_UP": int((~np.isnan(xu)).sum()), "n_DOWN": int((~np.isnan(xd)).sum()),
                 "n_CTRL": int((~np.isnan(xc)).sum()),
                 "stat_UP": nmed(xu, ib), "stat_DOWN": nmed(xd, ib), "stat_CTRL": nmed(xc, ib),
                 "stat_CTRL_for_DOWN": nmed(xcd, ib)}
            pairs = {"UD": (xu, xd), "UC": (xu, xc), "DC": (xd, xcd)}
            if "SHAPE" in Xg:
                pairs["US"] = (xu, Xg["SHAPE"][:, j])
            for lab, (a_, b_) in pairs.items():
                res = cmp(a_, b_, ib)
                if res is None:
                    r[f"{lab}_eff"], r[f"{lab}_dir"], r[f"{lab}_p"] = np.nan, 0, np.nan
                else:
                    r[f"{lab}_eff"], r[f"{lab}_dir"], r[f"{lab}_p"] = res
                    n_tests["analysis1"] += 1
            cmp_rows.append(r)
cmp_df = pd.DataFrame(cmp_rows)
cmp_df.to_csv(RES / "big_rise_features_compare.csv", index=False)
print(f"tests run in Analysis 1 (UP-DOWN, UP-CTRL, DOWN-CTRL x feature x period x set): {n_tests['analysis1']:,}")
print(f"nominal false positives at p<{ALPHA}: {ALPHA * n_tests['analysis1']:.0f}  (in {n_tests['analysis1']:,} tests)")


def real_rule(rows):
    """rows = (a, b) period records (namedtuple-like Series). returns 'REAL' / 'GENERAL' / ''."""
    a, b = rows
    fin = lambda r: all(np.isfinite([r["UD_p"], r["UC_p"], r["DC_p"]]))      # noqa: E731
    if not (fin(a) and fin(b)):
        return ""
    real = (all(r["UD_p"] < ALPHA and r["UC_p"] < ALPHA and r["UD_dir"] == r["UC_dir"] and r["UD_dir"] != 0
                for r in (a, b)) and a["UC_dir"] == b["UC_dir"])
    if real:
        return "REAL"
    gen = (all(r["UC_p"] < ALPHA and r["DC_p"] < ALPHA and r["UC_dir"] == r["DC_dir"] and r["UC_dir"] != 0
               for r in (a, b)) and a["UC_dir"] == b["UC_dir"])
    return "GENERAL" if gen else ""


cls_rows = []
for (sname, fn), g in cmp_df.groupby(["set", "feature"], sort=False):
    g = g.set_index("period")
    a, b = g.loc[PER_NAMES[0]], g.loc[PER_NAMES[1]]
    cls = real_rule((a, b))
    if fn in CONCURRENT and cls:
        cls = cls + "(concurrent: not usable in advance)"
    pmax = max(a["UD_p"], a["UC_p"], b["UD_p"], b["UC_p"]) if cls.startswith("REAL") else np.nan
    if sname.startswith("B_") and cls.startswith("REAL"):
        surv = bool(a["US_p"] < ALPHA and b["US_p"] < ALPHA and a["US_dir"] == b["US_dir"] == a["UC_dir"])
    else:
        surv = np.nan
    cls_rows.append({"set": sname, "feature": fn, "group": a["group"], "class": cls,
                     "survives_shape_control(B only)": surv,
                     "dir_vs_CTRL": a["UC_dir"] if cls else 0, "max_p_of_4_tests": pmax,
                     "stat_UP_p1": a["stat_UP"], "stat_DOWN_p1": a["stat_DOWN"], "stat_CTRL_p1": a["stat_CTRL"],
                     "stat_UP_p2": b["stat_UP"], "stat_DOWN_p2": b["stat_DOWN"], "stat_CTRL_p2": b["stat_CTRL"],
                     "effUD_p1": a["UD_eff"], "effUC_p1": a["UC_eff"], "effUD_p2": b["UD_eff"], "effUC_p2": b["UC_eff"]})
cls_df = pd.DataFrame(cls_rows)
n_fam = {s: int(cmp_df[(cmp_df["set"] == s)][["UD_p", "UC_p"]].notna().sum().sum()) for s, _, _ in SETS}
cls_df["bonferroni_survivor"] = [(r["class"].startswith("REAL") and r["max_p_of_4_tests"] < ALPHA / max(1, n_fam[r["set"]]))
                                 for _, r in cls_df.iterrows()]
cls_df.to_csv(RES / "big_rise_features_flagged.csv", index=False)

# ---- permutation null for the REAL rule
print(f"\nrunning label-shuffle null ({ARGS.perms} permutations x {len(SETS)} sets) ...", flush=True)


def perm_counts(sname):
    G = {"UP": EV[(sname, "up")], "DOWN": EV[(sname, "dn")], "CTRL": CTRL[sname]}
    pooled = []
    for pc in (0, 1):
        rows = np.concatenate([G[k_][per[G[k_]] == pc] for k_ in ("UP", "DOWN", "CTRL")])
        lab = np.concatenate([np.full((per[G[k_]] == pc).sum(), i_) for i_, k_ in enumerate(("UP", "DOWN", "CTRL"))])
        pooled.append((FM[rows], lab))
    out = []
    for _ in range(ARGS.perms):
        res_p = []
        for X, lab in pooled:
            sl = rng.permutation(lab)
            res_p.append((X[sl == 0], X[sl == 1], X[sl == 2]))
        n_real = 0
        for j, fn in enumerate(FEATS):
            if fn in CONCURRENT:
                continue
            ib = bool(IS_BIN[j])
            ok = True
            dirs = []
            for (xu, xd, xc) in res_p:
                ud, uc = cmp(xu[:, j], xd[:, j], ib), cmp(xu[:, j], xc[:, j], ib)
                if ud is None or uc is None or not (ud[2] < ALPHA and uc[2] < ALPHA and ud[1] == uc[1] != 0):
                    ok = False
                    break
                dirs.append(uc[1])
            if ok and dirs[0] == dirs[1]:
                n_real += 1
        out.append(n_real)
    return np.array(out)


null_real = {s: perm_counts(s) for s, _, _ in SETS}
mt_rows = []
for sname, _, _ in SETS:
    sub = cls_df[(cls_df["set"] == sname) & ~cls_df["feature"].isin(CONCURRENT)]
    mt_rows.append({"set": sname, "tests_UD+UC": n_fam[sname], "REAL_flagged": int((sub["class"] == "REAL").sum()),
                    "GENERAL": int((sub["class"] == "GENERAL").sum()),
                    "REAL_bonferroni_survivors": int(sub["bonferroni_survivor"].sum()),
                    "REAL_surviving_shape_control": (int((sub["survives_shape_control(B only)"] == True).sum())  # noqa: E712
                                                     if sname.startswith("B_") else np.nan),
                    "null_REAL_mean": float(null_real[sname].mean()), "null_REAL_max": int(null_real[sname].max()),
                    "null_REAL_95pct": float(np.percentile(null_real[sname], 95))})
mt_df = pd.DataFrame(mt_rows)

print("\nFEATURE CLASSIFICATION per event set (REAL = rise-specific & consistent; GENERAL = big-moves-in-general):")
for sname, _, _ in SETS:
    sub = cls_df[cls_df["set"] == sname]
    print(f"\n--- {sname}: UP n(p1/p2)=", [int(((per[EV[(sname, 'up')]]) == k_).sum()) for k_ in (0, 1)],
          " DOWN n=", [int(((per[EV[(sname, 'dn')]]) == k_).sum()) for k_ in (0, 1)],
          " CTRL n=", [int(((per[CTRL[sname]]) == k_).sum()) for k_ in (0, 1)])
    real = sub[sub["class"].str.startswith("REAL")]
    if len(real):
        print("REAL (UP differs from BOTH DOWN and CONTROL, same direction, both periods):")
        print(real[["feature", "group", "class", "bonferroni_survivor", "survives_shape_control(B only)",
                    "dir_vs_CTRL", "stat_UP_p1", "stat_DOWN_p1",
                    "stat_CTRL_p1", "stat_UP_p2", "stat_DOWN_p2", "stat_CTRL_p2"]].to_string(index=False))
    else:
        print("REAL: none")
    gen = sub[sub["class"] == "GENERAL"]
    print(f"GENERAL ({len(gen)}): " + (", ".join(gen["feature"].tolist()) if len(gen) else "none"))

# ---- bucket distributions (quintiles of the whole valid population) for REAL features
pop_valid = base_ok_fwd
bucket_rows = []


def bucket_index(j, ref_rows):
    col = FM[:, j]
    if IS_BIN[j]:
        return np.where(np.isnan(col), -1, col).astype(int), [0.5], 2
    ref = col[ref_rows]
    ref = ref[~np.isnan(ref)]
    edges = np.unique(np.quantile(ref, [0.2, 0.4, 0.6, 0.8])) if len(ref) else np.array([])
    b = np.where(np.isnan(col), -1, np.digitize(col, edges))
    return b, edges, len(edges) + 1


pop_rows = np.flatnonzero(pop_valid)
BUCK = {j: bucket_index(j, pop_rows) for j in range(len(FEATS))}
for sname, _, _ in SETS:
    G = {"UP": EV[(sname, "up")], "DOWN": EV[(sname, "dn")], "CTRL": CTRL[sname]}
    for j, fn in enumerate(FEATS):
        b, edges, nb = BUCK[j]
        for pc, pname in enumerate(PER_NAMES):
            row = {"set": sname, "feature": fn, "period": pname}
            tot = {}
            for gk, gi in G.items():
                gi = gi[per[gi] == pc]
                bb = b[gi]
                bb = bb[bb >= 0]
                tot[gk] = np.bincount(bb, minlength=nb)
            for k_ in range(nb):
                bucket_rows.append({**row, "bucket": k_, "edges": str(np.round(edges, 3).tolist()),
                                    **{f"pct_{gk}": (100 * tot[gk][k_] / tot[gk].sum() if tot[gk].sum() else np.nan)
                                       for gk in tot}})
pd.DataFrame(bucket_rows).to_csv(RES / "big_rise_feature_buckets.csv", index=False)

hdr("5. GOAL 1 - ANTICIPATE: P(a big rise STARTS within the next hour) by feature bucket, lift vs base rate")
print("Bucket = quintile of the whole valid population (yes/no features: 0 / 1). lift = P(bucket)/base-rate, "
      "per period.\nINTERESTING needs lift_up >= 1.5 in BOTH periods (>= 30 events each) AND drop lift excess "
      "(lift_dn-1) < 0.5 x rise lift excess (lift_up-1) in both periods.")
pop = pop_rows
perp = per[pop]
BP = np.column_stack([BUCK[j][0][pop] for j in range(len(FEATS))])
NB = [BUCK[j][2] for j in range(len(FEATS))]
nonconc = np.array([fn not in CONCURRENT for fn in FEATS])


def lift_eval(y_up, y_dn, detail=False):
    base_u = np.array([y_up[perp == p_].mean() for p_ in (0, 1)])
    base_d = np.array([y_dn[perp == p_].mean() for p_ in (0, 1)])
    cnt_int, rows = 0, []
    for j in range(len(FEATS)):
        if not nonconc[j]:
            continue
        bj = BP[:, j]
        okm = bj >= 0
        key = bj[okm] * 2 + perp[okm]
        nb2 = NB[j] * 2
        n_ = np.bincount(key, minlength=nb2).reshape(NB[j], 2)
        u_ = np.bincount(key, weights=y_up[okm], minlength=nb2).reshape(NB[j], 2)
        d_ = np.bincount(key, weights=y_dn[okm], minlength=nb2).reshape(NB[j], 2)
        with np.errstate(all="ignore"):
            lu = (u_ / n_) / base_u
            ld = (d_ / n_) / base_d
        good = ((lu >= 1.5).all(axis=1) & (u_ >= 30).all(axis=1) & ((ld - 1) < 0.5 * (lu - 1)).all(axis=1))
        cnt_int += int(good.sum())
        if detail:
            for k_ in range(NB[j]):
                if n_[k_].min() > 0:
                    rows.append({"feature": FEATS[j], "bucket": k_, "interesting": bool(good[k_]),
                                 **{f"n_bars_p{p_ + 1}": int(n_[k_, p_]) for p_ in (0, 1)},
                                 **{f"rise_events_p{p_ + 1}": int(u_[k_, p_]) for p_ in (0, 1)},
                                 **{f"P_rise_p{p_ + 1}": u_[k_, p_] / n_[k_, p_] for p_ in (0, 1)},
                                 **{f"lift_rise_p{p_ + 1}": lu[k_, p_] for p_ in (0, 1)},
                                 **{f"lift_drop_p{p_ + 1}": ld[k_, p_] for p_ in (0, 1)}})
    return cnt_int, rows, base_u, base_d


g1_all, g1_null = [], {}
for sname, _, _ in SETS:
    su = np.zeros(N)
    su[EV[(sname, "up")]] = 1
    sd = np.zeros(N)
    sd[EV[(sname, "dn")]] = 1
    y_up = (fwd_stat(su, 4, np.max)[pop] > 0).astype(float)
    y_dn = (fwd_stat(sd, 4, np.max)[pop] > 0).astype(float)
    cnt_obs, rows, base_u, base_d = lift_eval(y_up, y_dn, detail=True)
    rdf_ = pd.DataFrame(rows)
    rdf_.insert(0, "set", sname)
    flag_map = cls_df[cls_df["set"] == sname].set_index("feature")["class"]
    rdf_["analysis1_class"] = rdf_["feature"].map(flag_map)
    g1_all.append(rdf_)
    nulls = []
    for _ in range(100):
        lag = int(rng.integers(2000, len(pop) - 2000))
        nulls.append(lift_eval(np.roll(y_up, lag), np.roll(y_dn, lag))[0])
    g1_null[sname] = np.array(nulls)
    n_cand = len(rdf_)
    print(f"\n--- {sname}: base rate of a RISE starting in the next hour: p1={base_u[0]:.4f} p2={base_u[1]:.4f}   "
          f"DROP: p1={base_d[0]:.4f} p2={base_d[1]:.4f}")
    print(f"    candidate buckets tested: {n_cand}   INTERESTING (observed): {cnt_obs}   "
          f"circular-shift null: mean {np.mean(nulls):.1f}  95th pct {np.percentile(nulls, 95):.0f}  max {np.max(nulls)}")
    real_feats = cls_df[(cls_df["set"] == sname) & (cls_df["class"] == "REAL")]["feature"].tolist()
    show = rdf_[rdf_["feature"].isin(real_feats)]
    if len(show):
        print("    buckets of the REAL-flagged features:")
        print(show.drop(columns=["set"]).to_string(index=False))
    else:
        print("    (no REAL-flagged features in Analysis 1, so nothing to anticipate with; "
              "top interesting buckets of ANY feature shown for completeness)")
    top = rdf_[rdf_["interesting"]].sort_values("lift_rise_p1", ascending=False).head(12)
    if len(top):
        print("    INTERESTING buckets (any feature):")
        print(top.drop(columns=["set"]).to_string(index=False))
    else:
        print("    INTERESTING buckets (any feature): none")
g1_df = pd.concat(g1_all, ignore_index=True)
g1_df.to_csv(RES / "big_rise_goal1_lift.csv", index=False)
n_g1_cand = int(len(g1_df))

# ======================================================================================== 6. GOAL 2
hdr("6. GOAL 2 - JOIN EARLY: every first 15-min bar rising >= 1 x ATR15 (and its mirror). Which first-bar features separate "
    "the ones that continue to a full 3 x ATR15 event from the ones that fail?")
SESS_COLS = [k_ for k_ in F if k_.startswith("sess_")]
g2_rows, g2_tests = [], 0
g2_tab = []
for dname, sgn in (("UP(rise)", 1), ("DOWN(drop)", -1)):
    O_, H_, L_, C_ = (o, h, l, c) if sgn == 1 else (-o, -l, -h, -c)
    body = (C_ - O_) / atr_k
    prev_big = np.r_[False, body[:-1] >= 1.0] & (run >= 1)
    starter = (body >= 1.0) & ~prev_big & base_ok_fwd
    cont = (fwd_stat(H_, 4, np.max) - L_) >= 3 * atr_k
    cont_inc = (fwd_stat(H_, 3, np.max, off=1) - C_) >= 2 * atr_k
    rngb = H_ - L_
    ema_pre = sgn * (p0 - ema20.shift(1).to_numpy()) / atr_k
    ema_post = sgn * (c - ema20.to_numpy()) / atr_k
    vw_pre_d = sgn * (p0 - vw_pre) / atr_k
    vw_post_d = sgn * (c - vw_end) / atr_k
    ret4 = sgn * F["return_last4bars_in_ATR"]
    opp = F["consecutive_down_bars"] if sgn == 1 else F["consecutive_up_bars"]
    vprev = np.where(run >= 1, v / np.r_[np.nan, v[:-1]], np.nan)
    feats2 = {
        "body_in_ATR": body, "range_in_ATR": rngb / atr_k,
        "close_location_in_direction(0-1)": np.where(rngb > 0, (C_ - L_) / rngb, np.nan),
        "wick_against_move_frac": np.where(rngb > 0, (O_ - L_) / rngb, np.nan),
        "start_bar_vol_vs_20d_same_slot": F["startbar_vol_ratio"], "start_bar_vol_vs_prev_bar": vprev,
        "dist_EMA20_before(move dir, ATR)": ema_pre, "dist_EMA20_after_bar(move dir, ATR)": ema_post,
        "dist_VWAP_before(move dir, ATR)": vw_pre_d, "dist_VWAP_after_bar(move dir, ATR)": vw_post_d,
        "prior_4bar_return(move dir, ATR)": ret4, "prior_consecutive_opposite_bars": opp,
        "atr15_pct_vs_20d": F["atr15_pct_vs_20d_same_slot"],
    }
    for k_ in SESS_COLS:
        feats2[k_] = F[k_]
    si = np.flatnonzero(starter)
    print(f"\n--- {dname}: first bars with body >= 1 x ATR15: {len(si):,}")
    for pc, pname in enumerate(PER_NAMES):
        sp = si[per[si] == pc]
        print(f"   {pname}: {len(sp):,} starters; continue to full 3xATR event: {100 * cont[sp].mean():.1f}%   "
              f"(secondary def: a further >= 2 ATR beyond the first bar's close: {100 * cont_inc[sp].mean():.1f}%)")
        g2_tab.append({"side": dname, "period": pname, "starters": len(sp),
                       "pct_continue_3ATR_total": 100 * cont[sp].mean(), "pct_continue_extra_2ATR": 100 * cont_inc[sp].mean()})
    rows_ = []
    for fn, arr in feats2.items():
        isb = fn.startswith("sess_")
        rec = {"side": dname, "feature": fn}
        sig = []
        for pc, pname in enumerate(PER_NAMES):
            sp = si[per[si] == pc]
            x = arr[sp[cont[sp]]]
            y = arr[sp[~cont[sp]]]
            res = cmp(x, y, isb)
            xi = arr[sp[cont_inc[sp]]]
            yi = arr[sp[~cont_inc[sp]]]
            res2 = cmp(xi, yi, isb)
            rec[f"cont_median_p{pc + 1}"] = nmed(x, isb)
            rec[f"fail_median_p{pc + 1}"] = nmed(y, isb)
            rec[f"effect_p{pc + 1}"] = np.nan if res is None else res[0]
            rec[f"p_p{pc + 1}"] = np.nan if res is None else res[2]
            rec[f"alt_def_p_p{pc + 1}"] = np.nan if res2 is None else res2[2]
            rec[f"alt_def_dir_p{pc + 1}"] = 0 if res2 is None else res2[1]
            if res is not None:
                g2_tests += 1
            sig.append(res)
        ok = all(s_ is not None and s_[2] < ALPHA for s_ in sig) and sig[0][1] == sig[1][1] != 0
        alt_ok = rec["alt_def_p_p1"] < ALPHA and rec["alt_def_p_p2"] < ALPHA and \
            rec["alt_def_dir_p1"] == rec["alt_def_dir_p2"] != 0
        rec["SEPARATES_both_periods"] = bool(ok)
        rec["direction"] = (("higher" if sig[0][1] > 0 else "lower") + " in continuers") if ok else ""
        rec["also_under_alt_def"] = bool(ok and alt_ok)
        rows_.append(rec)
    g2_rows.extend(rows_)
    sep = [r for r in rows_ if r["SEPARATES_both_periods"]]
    print(f"   features that separate continuers from failers in BOTH periods (p<0.05, same direction): {len(sep)} of {len(rows_)}")
    if sep:
        print(pd.DataFrame(sep)[["feature", "direction", "cont_median_p1", "fail_median_p1", "cont_median_p2",
                                 "fail_median_p2", "effect_p1", "effect_p2", "also_under_alt_def"]].to_string(index=False))
g2_df = pd.DataFrame(g2_rows)
g2_df.to_csv(RES / "big_rise_goal2_features.csv", index=False)
pd.DataFrame(g2_tab).to_csv(RES / "big_rise_goal2_starters.csv", index=False)

# ======================================================================================== 7. MULTIPLE TESTING
hdr("7. MULTIPLE TESTING - how many comparisons were run and how many 'significant' results chance alone would give")
n_g2_sig = int((g2_df["p_p1"] < ALPHA).sum() + (g2_df["p_p2"] < ALPHA).sum())
print(f"Analysis 1: {n_tests['analysis1']:,} tests; expected p<{ALPHA} by chance: {ALPHA * n_tests['analysis1']:.0f}; "
      f"observed p<{ALPHA}: {int((cmp_df[['UD_p', 'UC_p', 'DC_p']].to_numpy() < ALPHA).sum()):,}  "
      f"(most are real size-effects: big moves ARE different from normal bars)")
print("Because the REAL rule needs 4 tests significant in the SAME direction in both periods, chance rarely passes it; "
      "the label-shuffle null below measures exactly that:")
print(mt_df.to_string(index=False))
print(f"\nGoal 1: {n_g1_cand:,} candidate buckets (features x buckets x sets); observed INTERESTING per set vs circular-shift null:")
for sname, _, _ in SETS:
    n_obs = int(g1_df[(g1_df["set"] == sname) & g1_df["interesting"]].shape[0])
    print(f"   {sname}: observed {n_obs}   null mean {g1_null[sname].mean():.1f}  95th {np.percentile(g1_null[sname], 95):.0f}  "
          f"max {g1_null[sname].max()}")
print(f"\nGoal 2: {g2_tests} tests (features x period x side); expected p<{ALPHA} by chance: {ALPHA * g2_tests:.1f}; "
      f"observed p<{ALPHA}: {n_g2_sig}")
mt_df.to_csv(RES / "big_rise_multiple_testing.csv", index=False)

# ======================================================================================== 8. DATA WE DO NOT HAVE
hdr("8. DATA WE DO NOT HAVE (listed only - nothing fetched)")
print("""- ES futures intraday (1m/15m): shows whether MNQ-only moves are confirmed by the S&P (broad risk-on) or are Nasdaq-specific
  (tech-led); lead/lag between ES and MNQ at the start of a move. We only have SPY/QQQ DAILY bars.
- US Dollar Index (DXY) intraday/daily: dollar weakness often accompanies risk-on rallies and is a macro driver of index futures.
- US 10-year Treasury yield (and 2-year): rate shocks around CPI/FOMC drive growth-stock repricing; level and daily change as a regime feature.
- Big-tech earnings dates (AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA): single-name gaps move the Nasdaq-100; earnings-day and day-after flags.
- Not requested but worth listing: other Fed events (FOMC minutes, Powell speeches), PCE/jobless claims/ISM/retail-sales dates,
  Treasury auctions, quad-witching / monthly option expiry dates, intraday breadth (TICK/ADD), VIX intraday.
We DO have, and used: MNQ 1m (frozen), VIX and VIX3M daily closes, official FOMC/CPI/NFP dates (research/big_rise_calendar.csv).""")

# ---- vault self-check
assert t.max() < VAULT_EXCL and m1.index.max() < VAULT_EXCL and vix.index.max() <= LAST_DAY
print("\nVAULT CHECK PASSED: no data from 2024-01-01 onward was loaded or used.")
