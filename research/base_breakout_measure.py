"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard or any strategy, and applies
NO detection rule: it only MEASURES the user's hand-picked GOOD and FAILED "base then breakout"
examples (1-min MNQ, live data incl. bars after the frozen snapshot) so the measurements can be
compared side by side.

IDEA being measured: after a decline (sometimes with a capitulation bar), price builds a BASE that
hugs a flattening SMA20, bars contract, lows hold/rise, volume dries up, then price breaks out of
the base with rising volume (intraday Wyckoff accumulation / Minervini VCP).

ANNOTATIONS (below): for each example the user gave an APPROXIMATE window; base_start, base_end and
the breakout bar were picked BY EYE from a candle chart of that window (SMA20 + volume), and are
hard-coded in ANNOTATIONS so they are visible and correctable. Everything printed is computed
mechanically from those picks. breakout bar = the first bar that closes decisively out of the
base (up for GOOD, down for FAILED); base_end = the bar before it.

Times are ET (the data's native clock). ATR = Wilder ATR14 on 1-min bars; "atr0" = ATR at the bar
just before base_start. avg volume reference for capitulation = 20-bar mean volume of the PRIOR 20
bars (excludes the bar itself).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 60)

from dashboard.data import load_full_history  # noqa: E402
from dashboard.cup_handle import atr_wilder  # noqa: E402

# name: (user window start, user window end, base_start, base_end, breakout bar, direction)
ANNOTATIONS = {
    "G1": ("2026-06-30 08:30", "2026-06-30 09:35", "2026-06-30 08:33", "2026-06-30 09:28", "2026-06-30 09:29", "up"),
    "G2": ("2026-06-29 22:25", "2026-06-29 23:35", "2026-06-29 22:22", "2026-06-29 23:35", "2026-06-29 23:36", "up"),
    "G3": ("2026-06-29 00:30", "2026-06-29 01:35", "2026-06-29 00:30", "2026-06-29 01:32", "2026-06-29 01:33", "up"),
    "G4": ("2026-11-12 00:30", "2026-11-12 01:10", "2026-11-12 00:28", "2026-11-12 01:04", "2026-11-12 01:05", "up"),
    "G5": ("2026-11-12 02:00", "2026-11-12 04:25", "2026-11-12 01:55", "2026-11-12 04:29", "2026-11-12 04:30", "up"),
    "G6": ("2026-11-11 18:30", "2026-11-11 20:25", "2026-11-11 18:35", "2026-11-11 20:12", "2026-11-11 20:13", "up"),
    "G7": ("2026-11-09 20:15", "2026-11-09 21:10", "2026-11-09 20:12", "2026-11-09 21:11", "2026-11-09 21:12", "up"),
    "G8": ("2026-11-09 08:50", "2026-11-09 09:35", "2026-11-09 08:48", "2026-11-09 09:27", "2026-11-09 09:28", "up"),
    "F1": ("2026-11-09 00:50", "2026-11-09 02:35", "2026-11-09 00:50", "2026-11-09 02:23", "2026-11-09 02:24", "down"),
    "F2": ("2026-11-08 21:30", "2026-11-08 23:00", "2026-11-08 21:40", "2026-11-08 22:54", "2026-11-08 22:55", "down"),
}
GOOD = [k for k in ANNOTATIONS if k.startswith("G")]
FAILED = [k for k in ANNOTATIONS if k.startswith("F")]

LOOKBACK_PRIOR = 120   # bars searched for the prior decline/rally extreme
PIVOT_K = 3            # bars each side for an inside-base swing pivot
SLOPE_BARS = 10        # SMA20 slope = (sma[t]-sma[t-10]) / atr0
EQUAL_TOL_ATR = 0.10   # "equal" tolerance when comparing lows (in ATR)

df = load_full_history("MNQ", "1m", extended_hours=True)
if df is None:
    raise SystemExit("no 1m cache")
idx = df.index
O = df["Open"].to_numpy(float)
H = df["High"].to_numpy(float)
L = df["Low"].to_numpy(float)
C = df["Close"].to_numpy(float)
V = df["Volume"].to_numpy(float)
atr = atr_wilder(df, 14).to_numpy(float)
sma = df["Close"].rolling(20).mean().to_numpy(float)
vol_prior20 = pd.Series(V).shift(1).rolling(20).mean().to_numpy(float)  # excludes the bar itself
atr_prior = pd.Series(atr).shift(1).to_numpy(float)                      # ATR known BEFORE the bar


def pos(ts):
    p = idx.searchsorted(pd.Timestamp(ts))
    if p >= len(idx) or idx[p] != pd.Timestamp(ts):
        raise SystemExit(f"timestamp {ts} not in data")
    return int(p)


def pivots(arr, lo, hi, k, find_low):
    out = []
    for i in range(max(lo, k), min(hi, len(arr) - k - 1) + 1):
        w = arr[i - k:i + k + 1]
        if find_low and arr[i] == w.min() and (w == arr[i]).sum() == 1:
            out.append(i)
        if (not find_low) and arr[i] == w.max() and (w == arr[i]).sum() == 1:
            out.append(i)
    return out


def classify(delta_atr, tol=EQUAL_TOL_ATR):
    return "higher" if delta_atr > tol else ("lower" if delta_atr < -tol else "equal")


def measure(name):
    w0, w1, bs_t, be_t, bo_t, direction = ANNOTATIONS[name]
    bs, be, bo = pos(bs_t), pos(be_t), pos(bo_t)
    assert bs < be < bo, name
    atr0 = atr[bs - 1]
    m = dict(example=name, direction=direction, base_start=idx[bs].strftime("%m-%d %H:%M"),
             base_end=idx[be].strftime("%H:%M"), breakout=idx[bo].strftime("%H:%M"))

    # ---------------------------------------------------------------- PRIOR MOVE
    lb0 = max(0, bs - LOOKBACK_PRIOR)
    peak_i = lb0 + int(np.argmax(H[lb0:bs]))
    trough_i = lb0 + int(np.argmin(L[lb0:bs]))
    ref_close = C[bs - 1]
    decline_mag = H[peak_i] - ref_close
    rally_mag = ref_close - L[trough_i]
    if decline_mag >= rally_mag:
        pm_dir = "decline"
        low_after = peak_i + int(np.argmin(L[peak_i:bs + 1]))
        pm_pts = H[peak_i] - L[low_after]
        pm_from, pm_to = peak_i, low_after
        pm_start_price = H[peak_i]
    else:
        pm_dir = "rally"
        high_after = trough_i + int(np.argmax(H[trough_i:bs + 1]))
        pm_pts = H[high_after] - L[trough_i]
        pm_from, pm_to = trough_i, high_after
        pm_start_price = L[trough_i]
    m["pm_dir"] = pm_dir
    m["pm_bars"] = pm_to - pm_from
    m["pm_pts"] = pm_pts
    m["pm_atr"] = pm_pts / atr0
    m["pm_pct"] = pm_pts / pm_start_price * 100.0
    prior_seg = slice(pm_from, bs)   # bars of the prior move (extreme .. just before base)

    # ---------------------------------------------------------------- CAPITULATION
    rng_atr = (H - L) / atr_prior
    volx = V / vol_prior20
    seg = np.arange(max(pm_from, lb0), min(bs + 5, len(C)))
    cap_mask = (rng_atr[seg] >= 2.5) & (volx[seg] >= 3.0)
    if cap_mask.any():
        ci = seg[np.where(cap_mask)[0][np.argmax(volx[seg][cap_mask])]]
        m["capitulation"] = "YES"
        m["cap_time"] = idx[ci].strftime("%H:%M")
        m["cap_rng_atr"], m["cap_volx"] = rng_atr[ci], volx[ci]
        m["cap_bar_color"] = "red" if C[ci] < O[ci] else "green"
    else:
        m["capitulation"] = "no"
        m["cap_time"] = "-"
        m["cap_bar_color"] = "-"
        j = seg[int(np.nanargmax(rng_atr[seg]))]
        m["cap_rng_atr"], m["cap_volx"] = float(np.nanmax(rng_atr[seg])), float(np.nanmax(volx[seg]))
    # (when "no": cap_rng_atr / cap_volx show the BEST near-miss values found in the prior move)

    # ---------------------------------------------------------------- BASE
    n = be - bs + 1
    bh, bl = H[bs:be + 1].max(), L[bs:be + 1].min()
    m["base_len"] = n
    m["base_range_atr"] = (bh - bl) / atr0
    m["base_range_pct_of_move"] = (bh - bl) / pm_pts * 100.0 if pm_pts else np.nan
    third = max(1, n // 3)
    first3, last3 = slice(bs, bs + third), slice(be + 1 - third, be + 1)
    half = n // 2
    first_h, second_h = slice(bs, bs + half), slice(bs + half, be + 1)

    # SMA20
    s_start = (sma[bs] - sma[bs - SLOPE_BARS]) / atr0
    s_end = (sma[be] - sma[be - SLOPE_BARS]) / atr0
    m["sma_slope_start"], m["sma_slope_end"] = s_start, s_end
    m["sma_net_chg_atr"] = (sma[be] - sma[bs]) / atr0
    rel = np.sign(C[bs:be + 1] - sma[bs:be + 1])
    rel = rel[rel != 0]
    m["sma_crosses"] = int((np.diff(rel) != 0).sum())
    m["pct_close_above_sma"] = float((C[bs:be + 1] > sma[bs:be + 1]).mean() * 100)

    # contraction
    rng_bar = H - L
    m["contraction_last/first"] = rng_bar[last3].mean() / rng_bar[first3].mean()

    # lows
    low1, low2 = L[first_h].min(), L[second_h].min()
    m["low_1st_half_vs_2nd"] = f"{classify((low2 - low1) / atr0)} ({(low2 - low1) / atr0:+.2f} ATR)"
    m["low_delta_atr"] = (low2 - low1) / atr0
    pl = pivots(L, bs, be, PIVOT_K, True)
    ph = pivots(H, bs, be, PIVOT_K, False)
    pl_prices = [L[i] for i in pl]
    if len(pl_prices) >= 2:
        net = (pl_prices[-1] - pl_prices[0]) / atr0
        m["swing_lows_seq"] = f"{classify(net, 0.15)} (n={len(pl_prices)}, {net:+.2f} ATR first->last)"
        m["swing_lows_net_atr"] = net
    else:
        m["swing_lows_seq"] = f"n/a (n={len(pl_prices)})"
        m["swing_lows_net_atr"] = np.nan

    # swing contractions: alternate pivots, collapse same-type runs, depth = high -> next low
    piv = sorted([(i, "H", H[i]) for i in ph] + [(i, "L", L[i]) for i in pl])
    coll = []
    for p in piv:
        if coll and coll[-1][1] == p[1]:
            if (p[1] == "H" and p[2] > coll[-1][2]) or (p[1] == "L" and p[2] < coll[-1][2]):
                coll[-1] = p
        else:
            coll.append(p)
    depths = []
    for a, b in zip(coll[:-1], coll[1:]):
        if a[1] == "H" and b[1] == "L":
            depths.append((a[2] - b[2]) / atr0)
    m["pullback_depths_atr"] = ", ".join(f"{d:.1f}" for d in depths) if depths else "-"
    if len(depths) >= 3:
        m["pullback_trend"] = ("shrinking" if np.mean(depths[len(depths) // 2:]) < np.mean(depths[:len(depths) // 2])
                               else "not shrinking")
        m["pullback_last/first_half"] = np.mean(depths[len(depths) // 2:]) / np.mean(depths[:len(depths) // 2])
    else:
        m["pullback_trend"] = f"n/a ({len(depths)} pullbacks)"
        m["pullback_last/first_half"] = np.nan

    m["drift_atr"] = (C[last3].mean() - C[first3].mean()) / atr0   # net drift of closes inside base

    # ---------------------------------------------------------------- VOLUME
    m["vol_last3_base/prior_move"] = V[last3].mean() / V[prior_seg].mean()
    m["vol_base_avg"] = V[bs:be + 1].mean()
    m["vol_breakout/base_avg"] = V[bo] / V[bs:be + 1].mean()
    m["vol_next3_breakout/base_avg"] = V[bo:bo + 3].mean() / V[bs:be + 1].mean()

    # ---------------------------------------------------------------- BREAKOUT
    t_min = idx[bo].hour * 60 + idx[bo].minute
    m["breakout_in_0925_0940"] = "YES" if 9 * 60 + 25 <= t_min <= 9 * 60 + 40 else "no"
    m["breakout_bar_rng_atr"] = (H[bo] - L[bo]) / atr_prior[bo]
    if direction == "up":
        m["bo_close_vs_base_edge_atr"] = (C[bo] - bh) / atr0
    else:
        m["bo_close_vs_base_edge_atr"] = (bl - C[bo]) / atr0   # positive = closed beyond the low
    m["base_high"], m["base_low"] = bh, bl

    # MECHANICAL breakout: first bar after base_end (within 60 bars) that CLOSES beyond the base range
    # (above base high for up, below base low for down). The annotated bar above is where the impulse
    # starts by eye; this one is the strict "closed out of the base" bar.
    mech = None
    for t in range(be + 1, min(be + 61, len(C))):
        if (direction == "up" and C[t] > bh) or (direction == "down" and C[t] < bl):
            mech = t
            break
    if mech is None:
        m["mech_bo_time"], m["mech_bo_delay_bars"] = "none<=60", np.nan
        m["mech_bo_vol/base_avg"], m["mech_bo_in_0925_0940"] = np.nan, "-"
    else:
        tm = idx[mech].hour * 60 + idx[mech].minute
        m["mech_bo_time"] = idx[mech].strftime("%H:%M")
        m["mech_bo_delay_bars"] = mech - bo
        m["mech_bo_vol/base_avg"] = V[mech] / V[bs:be + 1].mean()
        m["mech_bo_in_0925_0940"] = "YES" if 9 * 60 + 25 <= tm <= 9 * 60 + 40 else "no"

    # EXTRA (not in the user's list): end-of-base state
    m["x_last3_pct_close_above_sma"] = float((C[last3] > sma[last3]).mean() * 100)
    m["x_last3_close_minus_sma_atr"] = float(((C[last3] - sma[last3]) / atr0).mean())
    m["x_last3_range_atr"] = (H[last3].max() - L[last3].min()) / atr0
    m["x_first3_range_atr"] = (H[first3].max() - L[first3].min()) / atr0
    m["x_last3/first3_range"] = m["x_last3_range_atr"] / m["x_first3_range_atr"]
    return m


rows = [measure(k) for k in ANNOTATIONS]
res = pd.DataFrame(rows).set_index("example").T

fmt_order = ["direction", "base_start", "base_end", "breakout", "breakout_in_0925_0940",
             "pm_dir", "pm_bars", "pm_pts", "pm_atr", "pm_pct",
             "capitulation", "cap_time", "cap_bar_color", "cap_rng_atr", "cap_volx",
             "base_len", "base_range_atr", "base_range_pct_of_move",
             "sma_slope_start", "sma_slope_end", "sma_net_chg_atr", "sma_crosses", "pct_close_above_sma",
             "contraction_last/first",
             "low_1st_half_vs_2nd", "low_delta_atr", "swing_lows_seq", "swing_lows_net_atr",
             "pullback_depths_atr", "pullback_trend", "pullback_last/first_half", "drift_atr",
             "vol_last3_base/prior_move", "vol_base_avg", "vol_breakout/base_avg", "vol_next3_breakout/base_avg",
             "breakout_bar_rng_atr", "bo_close_vs_base_edge_atr",
             "mech_bo_time", "mech_bo_delay_bars", "mech_bo_vol/base_avg", "mech_bo_in_0925_0940",
             "x_last3_pct_close_above_sma", "x_last3_close_minus_sma_atr", "x_last3_range_atr",
             "x_first3_range_atr", "x_last3/first3_range", "base_high", "base_low"]


def fmtv(v):
    if isinstance(v, (float, np.floating)):
        return "nan" if np.isnan(v) else f"{v:.2f}"
    return str(v)


print("=" * 100)
print("GOOD (G1-G8) vs FAILED (F1-F2) - measurements (ET). See ANNOTATIONS for how base/breakout were picked.")
print("=" * 100)
view = res.loc[fmt_order].map(fmtv)
print(view.to_string())
view.to_csv(ROOT / "research" / "base_breakout_measure_results.csv")

# ---------------------------------------------------------------- separation analysis
print("\n" + "=" * 100)
print("SEPARATION: numeric measures - GOOD range [min..max] vs FAILED values")
print("=" * 100)
num_rows = [r for r in fmt_order if res.loc[r].map(lambda v: isinstance(v, (int, float, np.floating, np.integer))).all()]
sep_lines = []
for r in num_rows:
    g = res.loc[r, GOOD].astype(float)
    f = res.loc[r, FAILED].astype(float)
    if g.isna().any() or f.isna().any():
        continue
    gmin, gmax = g.min(), g.max()
    f_out_lo = (f < gmin).all()
    f_out_hi = (f > gmax).all()
    verdict = "CLEAN (both failed ABOVE good range)" if f_out_hi else \
              "CLEAN (both failed BELOW good range)" if f_out_lo else \
              "partial/none"
    gap = (f.min() - gmax) if f_out_hi else ((gmin - f.max()) if f_out_lo else 0.0)
    sep_lines.append((verdict, r, gmin, gmax, f.iloc[0], f.iloc[1], gap))
for verdict, r, gmin, gmax, f1, f2, gap in sorted(sep_lines, key=lambda t: (t[0] == "partial/none", t[1])):
    print(f"{verdict:38s} {r:30s} GOOD[{gmin:8.2f} .. {gmax:8.2f}]  F1={f1:8.2f}  F2={f2:8.2f}")

# ---------------------------------------------------------------- hypothesis scorecard
print("\n" + "=" * 100)
print("SCORECARD - how many examples show each feature from the idea (GOOD x/8, FAILED x/2)")
print("=" * 100)
num = lambda r: res.loc[r].astype(float)
feat = {
    "capitulation bar (formula, any colour)": res.loc["capitulation"] == "YES",
    "capitulation bar that is RED (a true selling climax)": (res.loc["capitulation"] == "YES") & (res.loc["cap_bar_color"] == "red"),
    "prior move was a DECLINE": res.loc["pm_dir"] == "decline",
    "SMA20 slope at base end >= -0.30 (flat/rising)": num("sma_slope_end") >= -0.30,
    "bars contract (last/first third range < 0.95)": num("contraction_last/first") < 0.95,
    "2nd-half low >= 1st-half low (lows hold/rise)": num("low_delta_atr") >= -0.10,
    "swing lows rising or flat (net >= -0.15 ATR)": num("swing_lows_net_atr") >= -0.15,
    "pullbacks shrinking (2nd half avg < 1st half avg)": res.loc["pullback_trend"] == "shrinking",
    "volume dry-up (last third / prior move < 1.0)": num("vol_last3_base/prior_move") < 1.0,
    "breakout bar vol >= 2x base avg (strict close-out bar)": num("mech_bo_vol/base_avg") >= 2.0,
    "breakout inside 09:25-09:40 ET": res.loc["mech_bo_in_0925_0940"] == "YES",
}
for k, s in feat.items():
    print(f"  {k:58s} GOOD {int(s[GOOD].sum())}/8   FAILED {int(s[FAILED].sum())}/2")

# ---------------------------------------------------------------- proposal check
print("\n" + "=" * 100)
print("PROPOSAL CHECK (verifies PROPOSED ranges on these 10 examples only - NOT a detector)")
print("=" * 100)
PROPOSED = {
    "A  SMA20 slope over last 10 bars of base >= -0.30 ATR": num("sma_slope_end") >= -0.30,
    "B  prior move <= 16 ATR14": num("pm_atr") <= 16.0,
    "C  close drift first->last third >= -1.5 ATR": num("drift_atr") >= -1.5,
    "D  swing-low net change first->last >= -3.0 ATR": num("swing_lows_net_atr") >= -3.0,
    "E  base length 30..160 bars": num("base_len").between(30, 160),
    "F  breakout bar closes beyond base range with vol >= 1.15x base avg": num("mech_bo_vol/base_avg") >= 1.15,
}
pc = pd.DataFrame(PROPOSED).T
pc.columns = list(res.columns)
print(pc.replace({True: "pass", False: "FAIL"}).to_string())
allpass = pc.all(axis=0)
print("\nALL rules pass:", ", ".join(k for k in res.columns if allpass[k]) or "none")
print("GOOD all pass :", bool(allpass[GOOD].all()), "  FAILED all rejected:", bool((~allpass[FAILED]).all()))
print("\nDone (read-only; nothing in the dashboard or any strategy was touched).")
