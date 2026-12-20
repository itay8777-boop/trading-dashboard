"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard or any strategy.
VAULT RULE: FROZEN SNAPSHOT truncated to [2019-01-01, 2023-12-31] immediately after loading; nothing from 2024
onward is loaded into any computation or printed. All times ET. Costs for EVERY trade: commission $1/side + slippage
2 ticks/side (0.25 pt tick), MNQ $2/pt -> a round trip costs 2 x 0.5 pt + 2 x $1 = 2.0 points = $4. GROSS = no costs.

PART 1 - DAILY SIGNAL (daily bars from the RTH session):
  DAY = RTH 09:30-15:59, all 390 one-minute bars present, not a roll date (data_cache/MNQ_rolls.json, read-only). Open =
  open of the 09:30 bar, close = close of the 15:59 bar ("the 16:00 close"), high/low over the RTH bars. Half-days and
  days with missing bars are dropped from the daily series. Roll-adjusted cache is assumed (the roll table was applied);
  every trade whose holding period (entry date .. exit date, calendar) contains a roll date is skipped, and so is a trade
  whose path needs two consecutive valid days more than 4 calendar days apart (missing data).
  SIGNALS (all known at day t's 16:00 close; entry = buy at that close):
    a  big down day  : (close/open - 1) <= the 20th percentile of the PREVIOUS 250 valid days' day returns (excl. day t)
    b  close near low: (close - low) / (high - low) <= 0.2
    c2 / c3 down streak: >= 2 / >= 3 consecutive closes below the previous close (streak reset after a >4-day data gap)
    d  RSI(2) < 10 on daily closes (Wilder smoothing, alpha 1/2; needs >= 10 prior days)
    e  a AND b
  TREND FILTER: none | close > SMA50 of the previous 50 closes (excl. day t) | close > SMA200 of the previous 200 closes
    (only on days that have 200 prior valid days - the count is reported).
  EXITS: 1/2/3 = sell at the 16:00 close of the 1st/2nd/3rd next valid day; 4 = sell at the first close above the entry
    close within 5 days (else at the day-5 close). One position at a time; a new entry is allowed at the same close at which
    the previous trade exits. Worst open loss = min 1-minute LOW from the entry bar to the exit bar, minus the entry price.
  BASELINE: buy at every valid day's 16:00 close with the same exit (and the same one-at-a-time rule). Baselines restricted to
    the same trend filter are shown as extra context ("same-filter baseline"), the PRE-SET TEST uses the unfiltered baseline.
  PRE-SET TEST: a combination PASSES only if, in BOTH 2019-2021 and 2022-2023: trades >= 30, NET PnL > 0, and NET PF >= the
    baseline's NET PF (same exit, same period) + 0.15. If nothing passes: stop after Part 1 (Part 2 not run).

PART 2 (runs only for the (signal, filter) sets that appear in a PASSING combination; the user's Part 2 text was cut off
  after entry c, so only what was stated is implemented):
  DAY t+1 = the next valid day after the signal day (needs a complete 18:00-09:30 overnight window, <= 4 calendar days from
  day t, no roll date in between). "Other days" = every other valid day meeting the same conditions.
  1 location of the low of day t+1 over the session 18:00 (evening before) .. 15:59: overnight (18:00-09:30) / first hour
    (09:30-10:30) / later.   2 gap = 09:30 open - day t close, filled the same day if RTH price trades back to day t's close.
  3 first hour direction (09:30 open -> 10:29 close) and whether 10:30 open -> 16:00 close continues it.
  4 below-then-reclaim of session VWAP (dashboard/vwap.py, anchor Session, hlc3) and of day t's close during RTH: "below" =
    a 1-min CLOSE below the level, "reclaim" = a later 1-min CLOSE above it (first event per day); what happens after =
    points from the reclaim bar's close to the 16:00 close.
  INTRADAY ENTRIES on day t+1, each with two exits (16:00 close of t+1, 16:00 close of t+2): (a) buy at the 09:30 open;
    (b) buy at the 10:30 open only if the first hour was UP; (c) ASSUMPTION - buy stop 1 tick above day t's close, active from
    the 09:30 open, filled at max(trigger, open of the triggering bar). Baseline = the same entry/exit on every valid day.
    The Part 1 test is reused as an informational flag (both periods >= 30 trades, net > 0, PF >= baseline PF + 0.15).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 500)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
ROLLS = ROOT / "data_cache" / "MNQ_rolls.json"
VAULT_START, VAULT_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2024-01-01")
P1_END = pd.Timestamp("2022-01-01")
MULT = 2.0
COST_PTS = 2.0
MIN_TRADES = 30
PF_MARGIN = 0.15
MAX_GAP_DAYS = 4


def hdr(t):
    print("\n" + "=" * 160 + f"\n{t}\n" + "=" * 160)


def period_of(ts):
    return "2019-2021" if pd.Timestamp(ts) < P1_END else "2022-2023"


# ================================================================= load (vault truncation first)
raw = pd.read_parquet(SNAPSHOT)
df = raw[(raw.index >= VAULT_START) & (raw.index < VAULT_END)].copy()
del raw
hdr("DATA (VAULT RULE: truncated to [2019-01-01, 2023-12-31])")
print(f"1m bars: {len(df):,}  {df.index.min()} -> {df.index.max()}")
R = sorted(pd.to_datetime([r["date"] for r in json.loads(ROLLS.read_text(encoding="utf-8")).get("rolls", [])]).date)
R_arr = np.array([pd.Timestamp(d).to_datetime64() for d in R])
idx = df.index
O1, H1, L1, C1 = (df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
mod = (idx.hour * 60 + idx.minute).to_numpy()

rth = df[(mod >= 570) & (mod < 960)]
g = rth.groupby(rth.index.date)
day = g.agg(n=("Close", "size"), Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"),
            first_t=("Close", lambda s: s.index[0]), last_t=("Close", lambda s: s.index[-1]))
day.index = pd.to_datetime(day.index)
rset = set(R)
ok = (day["n"] == 390) & (day["first_t"].dt.strftime("%H:%M") == "09:30") & (day["last_t"].dt.strftime("%H:%M") == "15:59") & \
     np.array([d.date() not in rset for d in day.index])
vd = day[ok].copy()
n_days = len(vd)
print(f"RTH days: {len(day):,}; valid daily bars (390 bars, not a roll date): {n_days:,}")
dates = vd.index
D_open, D_high, D_low, D_close = (vd[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
gap_days = np.concatenate([[0], np.diff(dates.values).astype("timedelta64[D]").astype(int)])   # calendar days since previous valid day
close_pos = np.array([int(idx.searchsorted(d + pd.Timedelta(hours=15, minutes=59))) for d in dates])   # 1-min position of each day's 15:59 bar
assert all(idx[p] == d + pd.Timedelta(hours=15, minutes=59) for p, d in zip(close_pos, dates))

# ================================================================= indicators (all use data through day t only; SMA/percentiles exclude t where stated)
s_close = pd.Series(D_close, index=dates)
day_ret = pd.Series(D_close / D_open - 1.0, index=dates)
q20_prev = day_ret.rolling(250).quantile(0.20).shift(1)                      # previous 250 days only
sig_a = (day_ret <= q20_prev).to_numpy() & q20_prev.notna().to_numpy()
rng = D_high - D_low
close_loc = np.where(rng > 0, (D_close - D_low) / np.where(rng > 0, rng, 1), np.nan)
sig_b = close_loc <= 0.2
down = np.concatenate([[False], D_close[1:] < D_close[:-1]]) & (gap_days <= MAX_GAP_DAYS)
streak = np.zeros(n_days, int)
for i in range(n_days):
    streak[i] = (streak[i - 1] + 1 if i > 0 and down[i] else (1 if down[i] else 0))
    if i > 0 and gap_days[i] > MAX_GAP_DAYS:
        streak[i] = 1 if down[i] else 0
sig_c2, sig_c3 = streak >= 2, streak >= 3
delta = s_close.diff()
gain, loss = delta.clip(lower=0), (-delta).clip(lower=0)
ag = gain.ewm(alpha=0.5, adjust=False, min_periods=2).mean()
al = loss.ewm(alpha=0.5, adjust=False, min_periods=2).mean()
rs = ag / al.replace(0, np.nan)
rsi2 = 100 - 100 / (1 + rs)
rsi2[(al == 0) & (ag > 0)] = 100.0       # no losses at all in the smoothed window
rsi2[(al == 0) & (ag == 0)] = 50.0       # flat
sig_d = (rsi2 < 10).to_numpy() & (np.arange(n_days) >= 10)
sig_e = sig_a & sig_b
sma50 = s_close.rolling(50).mean().shift(1)
sma200 = s_close.rolling(200).mean().shift(1)
filt = {"no filter": np.ones(n_days, bool),
        ">SMA50": (s_close > sma50).to_numpy() & sma50.notna().to_numpy(),
        ">SMA200": (s_close > sma200).to_numpy() & sma200.notna().to_numpy()}
have200 = sma200.notna().to_numpy()
print(f"days with a 200-day SMA (200 prior valid days): {int(have200.sum()):,} of {n_days:,} "
      f"(first one {dates[have200][0].date() if have200.any() else 'n/a'}); with a 50-day SMA: {int(sma50.notna().sum()):,}; "
      f"with the 250-day return percentile: {int(q20_prev.notna().sum()):,}")
print(f"signal days (before filters): a={int(sig_a.sum())} b={int(sig_b.sum())} c>=2={int(sig_c2.sum())} c>=3={int(sig_c3.sum())} "
      f"d={int(sig_d.sum())} e={int(sig_e.sum())}")

SIGNALS = {"a big down day (bottom 20%)": sig_a, "b close near low (<=0.2)": sig_b, "c2 down streak >=2": sig_c2,
           "c3 down streak >=3": sig_c3, "d RSI(2)<10": sig_d, "e a AND b": sig_e, "BASELINE (every day)": np.ones(n_days, bool)}
EXITS = {"hold 1d": ("hold", 1), "hold 2d": ("hold", 2), "hold 3d": ("hold", 3), "first up close (max 5d)": ("up", 5)}


# ================================================================= trade simulation
def roll_between(d0, d1):
    a, b = np.datetime64(d0), np.datetime64(d1)
    return bool(((R_arr >= a) & (R_arr <= b)).any())


def path_ok(i, e):
    return bool((gap_days[i + 1:e + 1] <= MAX_GAP_DAYS).all()) and not roll_between(dates[i], dates[e])


def exit_index(i, kind, n):
    if kind == "hold":
        e = i + n
        return e if e < n_days else None
    for k in range(1, n + 1):
        j = i + k
        if j >= n_days:
            return None
        if D_close[j] > D_close[i] or k == n:
            return j
    return None


def simulate(sig, exit_kind, exit_n):
    trades, free_from = [], 0
    for i in np.flatnonzero(sig):
        if i < free_from:
            continue
        e = exit_index(i, exit_kind, exit_n)
        if e is None or not path_ok(i, e):
            continue
        entry, exit_ = D_close[i], D_close[e]
        lo = L1[close_pos[i] + 1:close_pos[e] + 1].min()
        trades.append(dict(date=dates[i], exit_date=dates[e], days=e - i, entry=entry, exit=exit_, pts=exit_ - entry,
                           worst_open_pts=lo - entry))
        free_from = e
    return pd.DataFrame(trades)


def stat(t):
    if t is None or len(t) == 0:
        return dict(trades=0)
    pts = t["pts"].to_numpy(float)
    out = dict(trades=len(pts))
    for tag, p in (("gross", pts * MULT), ("net", (pts - COST_PTS) * MULT)):
        w, l = p[p > 0], p[p < 0]
        gl = -l.sum() if len(l) else 0.0
        eq = np.concatenate([[0.0], np.cumsum(p)])
        out[f"win_{tag}"] = (p > 0).mean() * 100
        out[f"pf_{tag}"] = (w.sum() / gl) if gl > 0 else np.inf
        out[f"pnl_{tag}"] = p.sum()
        out[f"dd_{tag}"] = float((np.maximum.accumulate(eq) - eq).max())
        out[f"worst_trade_{tag}"] = p.min()
    out["avg_pts"], out["avg_pts_net"] = pts.mean(), pts.mean() - COST_PTS
    out["ret_dd_net"] = out["pnl_net"] / out["dd_net"] if out["dd_net"] > 0 else np.nan
    out["worst_open_pts"] = t["worst_open_pts"].min()
    out["avg_hold_days"] = t["days"].mean()
    return out


PERIODS = ["ALL", "2019-2021", "2022-2023"]


def by_period(t, p):
    if len(t) == 0 or p == "ALL":
        return t
    return t[t["date"].map(period_of) == p]


# ================================================================= run everything
rows, base_pf = [], {}
for sname, sig in SIGNALS.items():
    for fname, fm in filt.items():
        for ename, (kind, n) in EXITS.items():
            tr = simulate(sig & fm, kind, n)
            for p in PERIODS:
                st = stat(by_period(tr, p))
                rows.append(dict(signal=sname, filter=fname, exit=ename, period=p, **st))
res = pd.DataFrame(rows)
res.to_csv(ROOT / "research" / "daily_reversal_study_results.csv", index=False)

# baseline (unfiltered) PF per exit x period  -> pre-set reference
base = res[(res["signal"].str.startswith("BASELINE")) & (res["filter"] == "no filter")].set_index(["exit", "period"])
res["base_pf_net"] = [base.loc[(e, p), "pf_net"] for e, p in zip(res["exit"], res["period"])]
sf = res[(res["signal"].str.startswith("BASELINE"))].set_index(["filter", "exit", "period"])
res["same_filter_base_pf_net"] = [sf.loc[(f, e, p), "pf_net"] if (f, e, p) in sf.index else np.nan
                                  for f, e, p in zip(res["filter"], res["exit"], res["period"])]


def passes(g):
    g = g.set_index("period")
    for p in ("2019-2021", "2022-2023"):
        if p not in g.index or g.loc[p, "trades"] < MIN_TRADES or not (g.loc[p, "pnl_net"] > 0) or \
                not (g.loc[p, "pf_net"] >= g.loc[p, "base_pf_net"] + PF_MARGIN):
            return False
    return True


score = []
for (s, f, e), g_ in res.groupby(["signal", "filter", "exit"], sort=False):
    if s.startswith("BASELINE"):
        continue
    gi = g_.set_index("period")
    row = dict(signal=s, filter=f, exit=e)
    for tag, p in (("p1", "2019-2021"), ("p2", "2022-2023")):
        row[f"n_{tag}"] = gi.loc[p, "trades"]
        row[f"win_{tag}"] = gi.loc[p, "win_net"] if gi.loc[p, "trades"] else np.nan
        row[f"pf_{tag}"] = gi.loc[p, "pf_net"] if gi.loc[p, "trades"] else np.nan
        row[f"basePF_{tag}"] = gi.loc[p, "base_pf_net"]
        row[f"net_{tag}"] = gi.loc[p, "pnl_net"] if gi.loc[p, "trades"] else 0.0
    row["n_all"] = gi.loc["ALL", "trades"]
    row["net_all"] = gi.loc["ALL", "pnl_net"] if gi.loc["ALL", "trades"] else 0.0
    row["ret/dd_all"] = gi.loc["ALL", "ret_dd_net"] if gi.loc["ALL", "trades"] else np.nan
    row["PASS"] = passes(g_)
    score.append(row)
score = pd.DataFrame(score)

# ================================================================= REPORT
hdr("BASELINE: buy every valid day's 16:00 close, same exits (NET and GROSS)")
b = res[res["signal"].str.startswith("BASELINE")][["filter", "exit", "period", "trades", "win_net", "pf_net", "pf_gross", "avg_pts", "pnl_net",
                                                    "pnl_gross", "dd_net", "ret_dd_net", "worst_trade_net", "worst_open_pts"]]
print(b.to_string(index=False))

hdr("PRE-SET TEST SCORECARD: signal x filter x exit  (NET; PASS = both periods trades>=30, net>0, PF >= baseline PF + 0.15)")
print(score.to_string(index=False))
n_pass = int(score["PASS"].sum())
print(f"\nCOMBINATIONS TESTED: {len(score)}   PASSING: {n_pass}")
if n_pass:
    print(score[score["PASS"]].to_string(index=False))

hdr("FULL DETAIL per combination and period (GROSS and NET) - signal rows only, sorted by NET PnL (ALL)")
det = res[~res["signal"].str.startswith("BASELINE")].copy()
cols = ["signal", "filter", "exit", "period", "trades", "win_net", "pf_net", "pf_gross", "avg_pts", "pnl_net", "pnl_gross", "dd_net", "dd_gross",
        "ret_dd_net", "worst_trade_net", "worst_open_pts"]
print(det[cols].to_string(index=False))

hdr("RESULT")
if n_pass == 0:
    best = score.sort_values("net_all", ascending=False).head(5)[["signal", "filter", "exit", "n_p1", "pf_p1", "basePF_p1", "n_p2", "pf_p2", "basePF_p2", "net_p1", "net_p2"]]
    print("NO combination passes the pre-set test -> STOP after Part 1; Part 2 is NOT run.")
    print("Closest (by total net PnL):\n" + best.to_string(index=False))
else:
    print(f"{n_pass} combination(s) pass the pre-set test - Part 2 would apply to these (see the PASS rows above).")


# =====================================================================================================================
# PART 2 - INTRADAY TIMING (only for the signal sets that passed Part 1)
# =====================================================================================================================
if n_pass:
    sys.path.insert(0, str(ROOT))
    from dashboard.vwap import compute_vwap  # noqa: E402  (read-only helper)

    hdr("PART 2 - INTRADAY TIMING on day t+1 (signal sets taken from the PASSING combinations of Part 1)")
    sets = score[score["PASS"]][["signal", "filter"]].drop_duplicates().values.tolist()
    set_masks = {f"{s_} | {f_}": (SIGNALS[s_] & filt[f_]) for s_, f_ in sets}
    print("signal sets analysed:", list(set_masks))

    p0930 = close_pos - 389
    assert all(idx[p] == d + pd.Timedelta(hours=9, minutes=30) for p, d in zip(p0930, dates))
    p1030 = p0930 + 60
    ov_start = np.zeros(n_days, int)
    night_ok = np.zeros(n_days, bool)
    for j in range(n_days):
        ev = dates[j] - pd.Timedelta(days=1) + pd.Timedelta(hours=18)
        a = int(idx.searchsorted(ev))
        ov_start[j] = a
        night_ok[j] = (p0930[j] - a == 930) and idx[a] == ev
    valid2 = np.zeros(n_days, bool)
    for j in range(1, n_days):
        valid2[j] = night_ok[j] and gap_days[j] <= MAX_GAP_DAYS and not roll_between(dates[j - 1], dates[j])
    print(f"day t+1 candidates (valid day, complete overnight window, <=4 days after the previous valid day, no roll): "
          f"{int(valid2.sum()):,} of {n_days:,}")
    vwap = compute_vwap(df, anchor="Session", source="hlc3")["vwap"].to_numpy(float)

    rec = []
    for j in np.flatnonzero(valid2):
        a, b, c = ov_start[j], p0930[j], close_pos[j]
        prev_close = D_close[j - 1]
        low_pos = a + int(np.argmin(L1[a:c + 1]))
        low_cls = "overnight" if low_pos < b else ("first hour" if low_pos < p1030[j] else "later")
        op = O1[b]
        gap = op - prev_close
        day_lo, day_hi = L1[b:c + 1].min(), H1[b:c + 1].max()
        filled = (day_lo <= prev_close) if gap > 0 else ((day_hi >= prev_close) if gap < 0 else np.nan)
        fh = C1[b + 59] - O1[b]
        rest = C1[c] - O1[p1030[j]]
        r = dict(j=j, date=dates[j], low_cls=low_cls, gap=gap, gap_pct=gap / prev_close * 100, filled=filled,
                 fh_up=fh > 0, fh_zero=fh == 0, rest_cont=(np.sign(rest) == np.sign(fh)) if fh != 0 and rest != 0 else np.nan)
        for name, lvl in (("vwap", None), ("lvl", prev_close)):
            cs = C1[b:c + 1]
            ref = vwap[b:c + 1] if lvl is None else np.full(len(cs), lvl)
            below = np.flatnonzero(cs < ref)
            ev_k = np.nan
            after = np.nan
            if len(below):
                k1 = below[0]
                up = np.flatnonzero(cs[k1 + 1:] > ref[k1 + 1:])
                if len(up):
                    k2 = k1 + 1 + up[0]
                    ev_k, after = k2, C1[c] - cs[k2]
            r[f"{name}_event"] = not np.isnan(ev_k)
            r[f"{name}_after"] = after
        rec.append(r)
    dd = pd.DataFrame(rec)
    dd["period"] = dd["date"].map(period_of)
    sig_next = {k: np.zeros(n_days, bool) for k in set_masks}
    for k, m in set_masks.items():
        sig_next[k][1:] = m[:-1]
    for k in set_masks:
        dd[k] = sig_next[k][dd["j"].to_numpy()]

    def z_prop(a, b):
        a, b = pd.Series(a).dropna().astype(float), pd.Series(b).dropna().astype(float)
        if len(a) < 5 or len(b) < 5:
            return np.nan
        p = (a.sum() + b.sum()) / (len(a) + len(b))
        se = np.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b)))
        return (a.mean() - b.mean()) / se if se > 0 else np.nan

    def t_mean(a, b):
        a, b = pd.Series(a).dropna().astype(float), pd.Series(b).dropna().astype(float)
        if len(a) < 5 or len(b) < 5:
            return np.nan
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        return (a.mean() - b.mean()) / se if se > 0 else np.nan

    groups = {"OTHER DAYS": None, **{k: k for k in set_masks}}
    def pick(g):
        if g is None:
            anyset = np.zeros(len(dd), bool)
            for k in set_masks:
                anyset |= dd[k].to_numpy()
            return dd[~anyset]
        return dd[dd[g]]

    others = pick(None)
    print("\n--- 1. WHERE THE LOW OF DAY t+1 IS MADE (session 18:00 .. 15:59; % of days) ---")
    rows = []
    for name, g in groups.items():
        d = pick(g)
        vc = d["low_cls"].value_counts(normalize=True) * 100
        rows.append(dict(group=name, n=len(d), overnight=vc.get("overnight", 0), first_hour=vc.get("first hour", 0), later=vc.get("later", 0),
                         z_overnight_vs_others=z_prop(d["low_cls"] == "overnight", others["low_cls"] == "overnight") if g else np.nan))
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n--- 2. GAP at 09:30 vs day t's close and same-day fill ---")
    rows = []
    for name, g in groups.items():
        d = pick(g)
        up, dn = d[d["gap"] > 0], d[d["gap"] < 0]
        rows.append(dict(group=name, n=len(d), gap_up_pct=len(up) / len(d) * 100, gap_down_pct=len(dn) / len(d) * 100,
                         gap_mean_pct=d["gap_pct"].mean(), gap_median_pct=d["gap_pct"].median(), p10_gap_pct=d["gap_pct"].quantile(.1),
                         p90_gap_pct=d["gap_pct"].quantile(.9), fill_after_gap_up=up["filled"].astype(float).mean() * 100,
                         fill_after_gap_down=dn["filled"].astype(float).mean() * 100,
                         z_fill_down_vs_others=z_prop(dn["filled"], others[others["gap"] < 0]["filled"]) if g else np.nan))
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n--- 3. FIRST HOUR DIRECTION and continuation (10:30 open -> 16:00 close in the same direction) ---")
    rows = []
    for name, g in groups.items():
        d = pick(g)
        up, dn = d[d["fh_up"]], d[(~d["fh_up"]) & (~d["fh_zero"])]
        rows.append(dict(group=name, n=len(d), first_hour_up_pct=d["fh_up"].mean() * 100,
                         cont_after_up=up["rest_cont"].astype(float).mean() * 100, cont_after_down=dn["rest_cont"].astype(float).mean() * 100,
                         cont_overall=d["rest_cont"].astype(float).mean() * 100,
                         z_up_vs_others=z_prop(d["fh_up"], others["fh_up"]) if g else np.nan))
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n--- 4. BELOW-THEN-RECLAIM of session VWAP and of day t's close (RTH), and what happens after (pts to 16:00 close) ---")
    rows = []
    for name, g in groups.items():
        d = pick(g)
        for lvl in ("vwap", "lvl"):
            ev = d[d[f"{lvl}_event"]]
            oth = others[others[f"{lvl}_event"]]
            rows.append(dict(group=name, level="session VWAP" if lvl == "vwap" else "day t close", n=len(d),
                             event_pct=d[f"{lvl}_event"].mean() * 100, n_events=len(ev), after_mean_pts=ev[f"{lvl}_after"].mean(),
                             after_median_pts=ev[f"{lvl}_after"].median(), after_pos_pct=(ev[f"{lvl}_after"] > 0).mean() * 100 if len(ev) else np.nan,
                             t_after_vs_others=t_mean(ev[f"{lvl}_after"], oth[f"{lvl}_after"]) if g else np.nan))
    print(pd.DataFrame(rows).to_string(index=False))

    # ------------------------------------------------------------------ intraday entries
    hdr("PART 2 - INTRADAY ENTRIES on day t+1 (exits: 16:00 close of t+1 and of t+2). Costs 2.0 pts round trip. (c) is an ASSUMPTION - see header.")

    def simulate_intraday(sig, entry_kind, exit_days):
        trades, last_exit_pos = [], -1
        for i in np.flatnonzero(sig):
            i1, ie = i + 1, i + exit_days
            if ie >= n_days or not valid2[i1] or not path_ok(i, ie):
                continue
            b, c1, ce = p0930[i1], close_pos[i1], close_pos[ie]
            if entry_kind == "a":
                k, entry = b, O1[b]
                first_loss_pos = k
            elif entry_kind == "b":
                if not C1[b + 59] > O1[b]:
                    continue
                k, entry = p1030[i1], O1[p1030[i1]]
                first_loss_pos = k
            else:
                trig = D_close[i] + 0.25
                hit = np.flatnonzero(H1[b:c1 + 1] >= trig)
                if not len(hit):
                    continue
                k = b + int(hit[0])
                entry = max(trig, O1[k])
                first_loss_pos = k + 1
            if k <= last_exit_pos:
                continue
            exit_ = C1[ce]
            lo = L1[first_loss_pos:ce + 1].min() if first_loss_pos <= ce else entry
            trades.append(dict(date=dates[i1], exit_date=dates[ie], days=exit_days - 1, entry=entry, exit=exit_, pts=exit_ - entry,
                               worst_open_pts=min(lo, entry) - entry))
            last_exit_pos = ce
        return pd.DataFrame(trades)

    ENTRIES = {"a buy 09:30 open": "a", "b buy 10:30 open if first hour UP": "b", "c buy stop day-t close + 1 tick": "c"}
    XDAYS = {"exit t+1 close": 1, "exit t+2 close": 2}
    allmask = np.ones(n_days, bool)
    irows = []
    for sname, mask in {"BASELINE (every day)": allmask, **set_masks}.items():
        for ename, ek in ENTRIES.items():
            for xname, xd in XDAYS.items():
                tr = simulate_intraday(mask, ek, xd + 0)
                for p in PERIODS:
                    irows.append(dict(set=sname, entry=ename, exit=xname, period=p, **stat(by_period(tr, p))))
    ires = pd.DataFrame(irows)
    ires.to_csv(ROOT / "research" / "daily_reversal_study_part2_entries.csv", index=False)
    bi = ires[ires["set"].str.startswith("BASELINE")].set_index(["entry", "exit", "period"])
    ires["base_pf_net"] = [bi.loc[(e, x, p), "pf_net"] for e, x, p in zip(ires["entry"], ires["exit"], ires["period"])]
    srows = []
    for (st_, en, ex_), g_ in ires.groupby(["set", "entry", "exit"], sort=False):
        gi = g_.set_index("period")
        row = dict(set=st_, entry=en, exit=ex_)
        okp = True
        for tag, p in (("p1", "2019-2021"), ("p2", "2022-2023")):
            n_ = gi.loc[p, "trades"]
            row[f"n_{tag}"] = n_
            row[f"win_{tag}"] = gi.loc[p, "win_net"] if n_ else np.nan
            row[f"pf_{tag}"] = gi.loc[p, "pf_net"] if n_ else np.nan
            row[f"basePF_{tag}"] = gi.loc[p, "base_pf_net"]
            row[f"net_{tag}"] = gi.loc[p, "pnl_net"] if n_ else 0.0
            if not (n_ >= MIN_TRADES and gi.loc[p, "pnl_net"] > 0 and gi.loc[p, "pf_net"] >= gi.loc[p, "base_pf_net"] + PF_MARGIN) or st_.startswith("BASELINE"):
                okp = False
        row["net_all"] = gi.loc["ALL", "pnl_net"] if gi.loc["ALL", "trades"] else 0.0
        row["ret/dd_all"] = gi.loc["ALL", "ret_dd_net"] if gi.loc["ALL", "trades"] else np.nan
        row["worst_trade_all"] = gi.loc["ALL", "worst_trade_net"] if gi.loc["ALL", "trades"] else np.nan
        row["worst_open_all"] = gi.loc["ALL", "worst_open_pts"] if gi.loc["ALL", "trades"] else np.nan
        row["PASS(info)"] = okp
        srows.append(row)
    sc2 = pd.DataFrame(srows)
    print(sc2.to_string(index=False))
    print(f"\nIntraday combinations flagged PASS (informational, Part 1 criterion): {int(sc2['PASS(info)'].sum())} of {int((~sc2['set'].str.startswith('BASELINE')).sum())}")

print("\nDone (read-only; nothing in the dashboard or any strategy was touched).")
