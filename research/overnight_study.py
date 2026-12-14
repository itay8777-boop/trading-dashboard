"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard or any strategy.
VAULT RULE: FROZEN SNAPSHOT truncated to [2019-01-01, 2023-12-31] immediately after loading. All times ET.
Costs for any trade: commission $1/side + slippage 2 ticks/side (0.25 pt tick), MNQ $2/point -> a round trip costs
2 x 0.5 pt slippage + 2 x $1 commission = 2.0 points = $4. GROSS = no costs, NET = after costs.
Buy-and-hold pays ONE round trip per period.

CALENDAR / DATA QUALITY (skip roll dates and days with missing bars):
  * VALID DAY  = RTH session with all 390 one-minute bars 09:30-15:59 AND not a roll date (data_cache/MNQ_rolls.json,
    read-only, same file First Hour Momentum uses).
  * "complete" for any window = the ONLY missing minutes are CME's old 16:15-16:29 ET equity-index halt (it existed until
    mid-2021, the file shows it missing every night until then) - anything else missing (e.g. sparse minutes in thin 2019
    MNQ) = missing bars -> skipped. Windows touching a roll date (any calendar date from start to end) are skipped.
  * OVERNIGHT PAIR = two consecutive valid days at most 4 calendar days apart, with a complete bar count in between.
    Friday -> Monday is the "weekend" trade (the same 16:00 close -> 09:30 open definition, it simply spans two more days).

STUDY 1  buy the 16:00 close (close of the 15:59 bar), sell the next valid day's 09:30 open. Compared with day-session-only
         (09:30 open -> 16:00 close, one trade per valid day) and buy-and-hold (one contract held through exactly the same
         valid segments - it is flat during skipped segments so all three use the same days; equity marked at every 09:30 and
         16:00). Net PnL, max drawdown (peak-to-trough of cumulative PnL from 0), return/drawdown = net PnL / max drawdown.
STUDY 2  hour-by-hour: for each hour bucket HH:00-HH:59 the point return = close of the HH:59 bar - open of the HH:00 bar,
         on complete hours only. There are 23 buckets (18:00 ... 16:00); the CME maintenance halt 17:00-17:59 has no bars, so
         there is no "17:00" bucket. Mean points, % positive, t-stat (mean / (std / sqrt n)), for ALL / 2019-2021 / 2022-2023.
         Also 3 multi-hour windows (18:00->03:00, 03:00->09:30, 18:00->09:30) as separate studies.
STUDY 3  overnight trades split by (a) day-session direction (up/down) and size (5 equal-count groups of the signed day
         return in %, and 5 groups of its absolute size), (b) close location in the day's RTH range ((C-L)/(H-L), 5 equal
         groups), (c) entry price above/below the 50-day SMA of the PREVIOUS 50 valid daily closes (excludes today),
         (d) weekday of the entry day (Friday night = weekend). Group cut points are from the whole 2019-2023 sample.
PRE-SET TEST for "clearly better than buy-and-hold in BOTH periods": in each period the group/hour has >= 50 trades, NET PnL
         > 0, and net PnL / max drawdown above buy-and-hold's net PnL / max drawdown for that same period.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
ROLLS = ROOT / "data_cache" / "MNQ_rolls.json"
VAULT_START, VAULT_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2024-01-01")
P1_END = pd.Timestamp("2022-01-01")  # P1 = 2019-2021 (before), P2 = 2022-2023 (from)
MULT = 2.0
COST_PTS = 2.0                     # round trip: 1.0 pt slippage + $2 commission (= 1.0 pt)
MIN_TRADES = 50
HALT = (960 + 15, 960 + 30)        # 16:15-16:29 as minute-of-day


def hdr(t):
    print("\n" + "=" * 150 + f"\n{t}\n" + "=" * 150)


def period_of(ts):
    return "2019-2021" if pd.Timestamp(ts) < P1_END else "2022-2023"


# ================================================================= load
raw = pd.read_parquet(SNAPSHOT)
df = raw[(raw.index >= VAULT_START) & (raw.index < VAULT_END)].copy()
del raw
hdr("DATA (VAULT RULE: truncated to [2019-01-01, 2023-12-31])")
print(f"1m bars: {len(df):,}  {df.index.min()} -> {df.index.max()}")
rolls = json.loads(ROLLS.read_text(encoding="utf-8")).get("rolls", [])
R = set(pd.to_datetime([r["date"] for r in rolls]).date)
print(f"roll dates in file: {len(R)} (the ones inside 2019-2023 are skipped)")

idx = df.index
O, H, L, C = (df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
mod = (idx.hour * 60 + idx.minute).to_numpy()


def pos_ge(ts):
    return int(idx.searchsorted(pd.Timestamp(ts), side="left"))


def touches_roll(start, end):
    d0, d1 = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    return any(d.date() in R for d in pd.date_range(d0, d1, freq="D"))


# ================================================================= valid RTH days
rth = df[(mod >= 570) & (mod < 960)]
g = rth.groupby(rth.index.date)
day = g.agg(n=("Close", "size"), Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"),
            first_t=("Close", lambda s: s.index[0]), last_t=("Close", lambda s: s.index[-1]))
day.index = pd.to_datetime(day.index)
day["valid"] = (day["n"] == 390) & (day["first_t"].dt.strftime("%H:%M") == "09:30") & \
               (day["last_t"].dt.strftime("%H:%M") == "15:59") & np.array([d.date() not in R for d in day.index])
vd = day[day["valid"]].copy()
print(f"RTH days: {len(day):,}; valid (390 bars, not a roll date): {len(vd):,}")


# ================================================================= overnight pairs
def night_complete(d, d2):
    a, b = d + pd.Timedelta(hours=16), d2 + pd.Timedelta(hours=9, minutes=30)
    n = pos_ge(b) - pos_ge(a)
    h0, h1 = pos_ge(d + pd.Timedelta(hours=16, minutes=15)), pos_ge(d + pd.Timedelta(hours=16, minutes=30))
    halt_bars = h1 - h0
    if halt_bars == 15:
        return n == 990
    if halt_bars == 0:
        return n == 975
    return False


pairs, skipped = [], dict(gap=0, roll=0, missing=0)
vdates = list(vd.index)
for d, d2 in zip(vdates[:-1], vdates[1:]):
    if (d2 - d).days > 4:
        skipped["gap"] += 1
        continue
    if touches_roll(d, d2):
        skipped["roll"] += 1
        continue
    if not night_complete(d, d2):
        skipped["missing"] += 1
        continue
    entry, exit_ = vd.loc[d, "Close"], vd.loc[d2, "Open"]
    pairs.append(dict(date=d, exit_date=d2, entry=entry, exit=exit_, pts=exit_ - entry, year=d.year, weekday=d.day_name(),
                      day_open=vd.loc[d, "Open"], day_high=vd.loc[d, "High"], day_low=vd.loc[d, "Low"], day_close=entry))
nt = pd.DataFrame(pairs)
print(f"overnight trades: {len(nt):,}   skipped pairs: {skipped}   (consecutive valid-day pairs: {len(vdates) - 1})")
nt["period"] = nt["date"].map(period_of)


# ================================================================= metrics helpers
def stat(pts, label="", pts_are_trades=True):
    pts = np.asarray(pts, float)
    if len(pts) == 0:
        return dict(group=label, trades=0)
    out = dict(group=label, trades=len(pts))
    for tag, p in (("gross", pts * MULT), ("net", (pts - COST_PTS) * MULT)):
        w, l = p[p > 0], p[p < 0]
        gl = -l.sum() if len(l) else 0.0
        eq = np.concatenate([[0.0], np.cumsum(p)])
        out[f"pos_{tag}"] = (p > 0).mean() * 100
        out[f"pf_{tag}"] = (w.sum() / gl) if gl > 0 else np.inf
        out[f"pnl_{tag}"] = p.sum()
        out[f"dd_{tag}"] = float((np.maximum.accumulate(eq) - eq).max())
    out["avg_pts"], out["med_pts"] = pts.mean(), np.median(pts)
    out["avg_pts_net"] = pts.mean() - COST_PTS
    out["ret_dd_net"] = out["pnl_net"] / out["dd_net"] if out["dd_net"] > 0 else np.nan
    out["t_stat"] = pts.mean() / (pts.std(ddof=1) / np.sqrt(len(pts))) if len(pts) > 2 and pts.std(ddof=1) > 0 else np.nan
    return out


PER = ["ALL", "2019-2021", "2022-2023"]


def sub_period(d, p, col="period"):
    return d if p == "ALL" else d[d[col] == p]


# ================================================================= STUDY 1
hdr("STUDY 1 - BASELINE overnight: buy the 16:00 close, sell the next 09:30 open, every valid night")
rows = [stat(nt["pts"], "ALL nights")]
for y, d in nt.groupby("year"):
    rows.append(stat(d["pts"], f"{y}"))
print(pd.DataFrame(rows).drop(columns=["t_stat", "ret_dd_net"]).to_string(index=False))
print("\nPeriod split:")
print(pd.DataFrame([stat(sub_period(nt, p)["pts"], p) for p in PER]).to_string(index=False))

# day-session-only trades and buy-and-hold segments
vd["period"] = [period_of(d) for d in vd.index]
vd["day_pts"] = vd["Close"] - vd["Open"]
seg = [(d + pd.Timedelta(hours=9, minutes=30), "day", vd.loc[d, "day_pts"], d) for d in vdates]
seg += [(r["date"] + pd.Timedelta(hours=16), "night", r["pts"], r["date"]) for _, r in nt.iterrows()]
seg = pd.DataFrame(seg, columns=["t", "kind", "pts", "date"]).sort_values("t").reset_index(drop=True)
seg["period"] = seg["t"].map(period_of)


def bh_stats(s):
    p = s["pts"].to_numpy(float) * MULT
    eq = np.concatenate([[0.0], np.cumsum(p)])
    dd = float((np.maximum.accumulate(eq) - eq).max())
    gross = p.sum()
    net = gross - COST_PTS * MULT                         # ONE round trip for the whole hold
    return dict(trades=1, pnl_gross=gross, pnl_net=net, dd_gross=dd, dd_net=dd, ret_dd_net=net / dd if dd > 0 else np.nan,
                pts=gross / MULT)


def line(name, st):
    return dict(strategy=name, trades=st.get("trades"), pnl_gross=st.get("pnl_gross"), pnl_net=st.get("pnl_net"),
                dd_net=st.get("dd_net"), ret_dd_net=st.get("ret_dd_net"))


hdr("STUDY 1 - COMPARISON: overnight vs day-session-only vs buy-and-hold (same valid days; net of costs)")
comp = []
bh_by_period = {}
for p in PER:
    ov = stat(sub_period(nt, p)["pts"])
    dy = stat(sub_period(vd, p)["day_pts"])
    bh = bh_stats(sub_period(seg, p))
    bh_by_period[p] = bh
    comp += [dict(period=p, **line("OVERNIGHT (16:00 close -> 09:30 open)", ov)),
             dict(period=p, **line("DAY SESSION only (09:30 open -> 16:00 close)", dy)),
             dict(period=p, **line("BUY & HOLD (same valid segments)", bh))]
print(pd.DataFrame(comp).to_string(index=False))
s_all = seg
print(f"\nBuy-and-hold points over the valid segments: ALL {bh_by_period['ALL']['pts']:,.1f}  "
      f"(overnight part {nt['pts'].sum():,.1f} + day part {vd['day_pts'].sum():,.1f})")
first_open, last_close = vd["Open"].iloc[0], vd["Close"].iloc[-1]
print(f"(raw first open -> last close of the series, NOT roll-safe and includes skipped days: {last_close - first_open:,.1f} pts)")

# ================================================================= STUDY 2
hdr("STUDY 2 - HOUR BY HOUR (point return open of HH:00 -> close of HH:59; complete hours only, roll dates skipped)")
hr = df.resample("1h").agg(Open=("Open", "first"), Close=("Close", "last"), n=("Close", "size"))
hr = hr[hr["n"] > 0]
d16 = df.index[(mod >= HALT[0]) & (mod < HALT[1])]
halt_days = pd.Series(1, index=d16).groupby(d16.normalize()).sum()          # bars present in the 16:15-16:29 window per day
hh = hr.index.hour
dates = hr.index.normalize()
halt_present = halt_days.reindex(dates).fillna(0).to_numpy()
complete = (hr["n"].to_numpy() == 60) | ((hh == 16) & (hr["n"].to_numpy() == 45) & (halt_present == 0))
rollflag = np.array([d.date() in R for d in dates])
hr = hr[complete & ~rollflag].copy()
hr["pts"] = hr["Close"] - hr["Open"]
hr["hour"] = hr.index.hour
hr["period"] = [period_of(t) for t in hr.index]
print(f"complete hourly buckets used: {len(hr):,} of {complete.size:,}")
order = list(range(18, 24)) + list(range(0, 17))
rows = []
for h in order:
    d = hr[hr["hour"] == h]
    r = dict(hour=f"{h:02d}:00")
    for p in PER:
        s = stat(sub_period(d, p)["pts"])
        sp = sub_period(d, p)["pts"]
        tag = {"ALL": "all", "2019-2021": "p1", "2022-2023": "p2"}[p]
        r[f"n_{tag}"] = s.get("trades")
        r[f"avg_{tag}"] = s.get("avg_pts")
        r[f"pos%_{tag}"] = (sp > 0).mean() * 100 if len(sp) else np.nan
        r[f"t_{tag}"] = s.get("t_stat")
        r[f"net_{tag}"] = s.get("pnl_net")
        r[f"ret/dd_{tag}"] = s.get("ret_dd_net")
        r[f"dd_{tag}"] = s.get("dd_net")
    rows.append(r)
hours = pd.DataFrame(rows)
print(hours[["hour", "n_all", "avg_all", "pos%_all", "t_all", "n_p1", "avg_p1", "pos%_p1", "t_p1", "n_p2", "avg_p2", "pos%_p2", "t_p2"]].to_string(index=False))
hours.to_csv(ROOT / "research" / "overnight_study_hours.csv", index=False)
cons = hours[(hours["avg_p1"] > 0) & (hours["avg_p2"] > 0) & (hours["t_p1"] >= 1.0) & (hours["t_p2"] >= 1.0)]
strong = hours[(hours["avg_p1"] > 0) & (hours["avg_p2"] > 0) & (hours["t_p1"] >= 2.0) & (hours["t_p2"] >= 2.0)]
print(f"\nHours with a POSITIVE mean in BOTH periods and t >= 1.0 in both: {list(cons['hour'])}")
print(f"Hours with a positive mean in both periods and t >= 2.0 in both: {list(strong['hour'])}")
print(f"Hours with a positive mean in both periods (any t): {list(hours[(hours['avg_p1'] > 0) & (hours['avg_p2'] > 0)]['hour'])}")
print(f"(23 hours tested - expect about 1-2 hours past |t| >= 2 in one period by chance alone)")

hdr("STUDY 2b - HOURS AS A STANDALONE 'long this hour every night' STRATEGY vs BUY & HOLD (NET of costs, per period)")
print("Buy & hold per period: net PnL / max DD / ratio  -> " + " | ".join(
    f"{p}: {bh_by_period[p]['pnl_net']:,.0f} / {bh_by_period[p]['dd_net']:,.0f} / {bh_by_period[p]['ret_dd_net']:.2f}" for p in PER[1:]))
rows = []
for _, r in hours.iterrows():
    ok = True
    for tag, p in (("p1", "2019-2021"), ("p2", "2022-2023")):
        ok &= (r[f"n_{tag}"] >= MIN_TRADES) and (r[f"net_{tag}"] > 0) and (r[f"ret/dd_{tag}"] > bh_by_period[p]["ret_dd_net"])
    rows.append(dict(hour=r["hour"], net_p1=r["net_p1"], dd_p1=r["dd_p1"], ratio_p1=r["ret/dd_p1"], net_p2=r["net_p2"],
                     dd_p2=r["dd_p2"], ratio_p2=r["ret/dd_p2"], beats_BH_both=ok))
print(pd.DataFrame(rows).to_string(index=False))

hdr("STUDY 2c - MULTI-HOUR WINDOWS (complete windows only, evenings Sun-Thu / mornings Mon-Fri, roll dates skipped)")


def window_returns(sh, sm, eh, em, cross_midnight):
    out = []
    for d in pd.date_range(df.index.min().normalize(), df.index.max().normalize(), freq="D"):
        s = d + pd.Timedelta(hours=sh, minutes=sm)
        e = (d + pd.Timedelta(days=1) if cross_midnight else d) + pd.Timedelta(hours=eh, minutes=em)
        a, b = pos_ge(s), pos_ge(e)
        need = int((e - s).total_seconds() / 60)
        if b - a != need or a >= len(idx) or idx[a] != s or touches_roll(s, e):
            continue
        out.append(dict(t=s, pts=C[b - 1] - O[a]))
    r = pd.DataFrame(out)
    r["period"] = r["t"].map(period_of)
    return r


wins = {"18:00 -> 03:00": window_returns(18, 0, 3, 0, True), "03:00 -> 09:30": window_returns(3, 0, 9, 30, False),
        "18:00 -> 09:30": window_returns(18, 0, 9, 30, True)}
rows = []
for name, w in wins.items():
    for p in PER:
        s = stat(sub_period(w, p)["pts"], f"{name} | {p}")
        rows.append(s)
print(pd.DataFrame(rows)[["group", "trades", "pos_net", "avg_pts", "med_pts", "t_stat", "pf_net", "pnl_net", "dd_net", "ret_dd_net"]].to_string(index=False))

# ================================================================= STUDY 3
hdr("STUDY 3 - WHAT THE DAY TELLS THE NIGHT (overnight trades; NET figures; split by period)")
nt["day_ret_pct"] = (nt["day_close"] / nt["day_open"] - 1) * 100
nt["dir"] = np.where(nt["day_ret_pct"] > 0, "day UP", "day DOWN/flat")
nt["q_signed"] = pd.qcut(nt["day_ret_pct"], 5, labels=["Q1 most negative", "Q2", "Q3", "Q4", "Q5 most positive"])
nt["q_size"] = pd.qcut(nt["day_ret_pct"].abs(), 5, labels=["S1 smallest move", "S2", "S3", "S4", "S5 largest move"])
rng_ = (nt["day_high"] - nt["day_low"]).replace(0, np.nan)
nt["close_loc"] = (nt["day_close"] - nt["day_low"]) / rng_
nt["q_loc"] = pd.qcut(nt["close_loc"], 5, labels=["L1 close near LOW", "L2", "L3", "L4", "L5 close near HIGH"])
vclose = vd["Close"]
sma_prev = vclose.rolling(50).mean().shift(1)
nt["sma50_prev"] = nt["date"].map(sma_prev)
nt["sma_side"] = np.where(nt["sma50_prev"].isna(), None, np.where(nt["day_close"] > nt["sma50_prev"], "ABOVE 50d SMA", "BELOW 50d SMA"))
nt["night"] = np.where(nt["weekday"] == "Friday", "Friday night (weekend)", "Mon-Thu nights")
print("quintile cut points - signed day return %:", [round(x, 3) for x in nt["day_ret_pct"].quantile([.2, .4, .6, .8])],
      "| |size| %:", [round(x, 3) for x in nt["day_ret_pct"].abs().quantile([.2, .4, .6, .8])],
      "| close location:", [round(x, 2) for x in nt["close_loc"].quantile([.2, .4, .6, .8])])

flag_rows = []


def group_table(col, title, categories=None):
    print(f"\n--- {title} ---")
    rows = []
    cats = categories or sorted(nt[col].dropna().astype(str).unique())
    for c in cats:
        d = nt[nt[col].astype(str) == str(c)]
        ok = True
        row = dict(group=str(c))
        for p in PER:
            s = stat(sub_period(d, p)["pts"])
            tag = {"ALL": "all", "2019-2021": "p1", "2022-2023": "p2"}[p]
            row[f"n_{tag}"] = s.get("trades")
            row[f"pos%_{tag}"] = s.get("pos_net")
            row[f"avg_{tag}"] = s.get("avg_pts")
            row[f"pf_{tag}"] = s.get("pf_net")
            row[f"net_{tag}"] = s.get("pnl_net")
            row[f"ratio_{tag}"] = s.get("ret_dd_net")
            if p != "ALL":
                ok &= (s.get("trades", 0) >= MIN_TRADES) and (s.get("pnl_net", -1) > 0) and (s.get("ret_dd_net", -1) > bh_by_period[p]["ret_dd_net"])
        row["beats_BH_both"] = ok
        rows.append(row)
        flag_rows.append(dict(split=title, **row))
    print(pd.DataFrame(rows).to_string(index=False))


print("Reference - buy-and-hold net PnL / max DD / ratio: " + " | ".join(
    f"{p}: {bh_by_period[p]['pnl_net']:,.0f} / {bh_by_period[p]['dd_net']:,.0f} / {bh_by_period[p]['ret_dd_net']:.2f}" for p in PER[1:]))
print("Reference - ALL overnight nights: " + " | ".join(
    f"{p}: {stat(sub_period(nt, p)['pts'])['pnl_net']:,.0f} / {stat(sub_period(nt, p)['pts'])['dd_net']:,.0f} / {stat(sub_period(nt, p)['pts'])['ret_dd_net']:.2f}" for p in PER[1:]))
group_table("dir", "3a-1 day-session DIRECTION", ["day UP", "day DOWN/flat"])
group_table("q_signed", "3a-2 day-session SIGNED return, 5 equal groups")
group_table("q_size", "3a-3 day-session SIZE (|return|), 5 equal groups")
group_table("q_loc", "3b close location in the day's RTH range, 5 equal groups")
group_table("sma_side", "3c entry price vs 50-day SMA of PREVIOUS daily closes", ["ABOVE 50d SMA", "BELOW 50d SMA"])
group_table("night", "3d Friday night (weekend) vs Mon-Thu nights", ["Mon-Thu nights", "Friday night (weekend)"])
group_table("weekday", "3d by weekday of the entry day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
pd.DataFrame(flag_rows).to_csv(ROOT / "research" / "overnight_study_study3.csv", index=False)

hdr("ANSWER SUMMARY - anything clearly better than BUY & HOLD in BOTH periods? (>= 50 trades, net > 0, net/max-DD above buy-and-hold in each period)")
fl = pd.DataFrame(flag_rows)
hit = fl[fl["beats_BH_both"]]
print("Study 3 groups passing:", hit[["split", "group", "n_p1", "net_p1", "ratio_p1", "n_p2", "net_p2", "ratio_p2"]].to_string(index=False) if len(hit) else "NONE")
print("Hours as standalone strategies passing: see Study 2b table (column beats_BH_both).")
print("\nDone (read-only; nothing in the dashboard or any strategy was touched).")
