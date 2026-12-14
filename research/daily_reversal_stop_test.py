"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard, any strategy, or daily_reversal_study.py.
VAULT RULE: FROZEN SNAPSHOT truncated to [2019-01-01, 2023-12-31] immediately after loading. All times ET.

Daily-bar construction, roll handling (data_cache/MNQ_rolls.json, read-only), the <=4-calendar-day path rule, one-position-at-a-time
simulation, exit rule, worst-open-loss definition and the cost model are copied VERBATIM from research/daily_reversal_study.py
(valid day = 390 RTH bars, not a roll date; commission $1/side + 2 ticks slippage/side, MNQ $2/pt -> 2.0 pts = $4 per round trip).

STRATEGY: signal b ((close - low)/(high - low) <= 0.2 on the RTH daily bar), no trend filter, buy at the 16:00 close, exit at the first
16:00 close ABOVE the entry close, max 5 days (day-5 close otherwise). Trades whose normal holding window (entry date .. normal exit date)
contains a roll date or a >4-day data gap are skipped - the SAME eligibility for every K, so only the stop differs.

DISASTER STOP: ATR = mean of the last 14 daily RTH ranges (high - low) INCLUDING the entry day (known at the entry day's close; days
before 14 valid days exist have no ATR and are excluded for EVERY variant, so all variants use the same signal set). Stop = entry - K x ATR,
K = 1.5, 2, 3, 4, and NO STOP. Checked on EVERY 1-minute bar at ALL hours, from the bar after the entry bar through the bar of the normal
exit: the stop triggers when a bar's LOW <= stop; the fill is the stop price, or that bar's OPEN if the bar opens at/below the stop (gap -
worse than the stop). If the stop and the normal exit are the same 15:59 bar the stop wins (conservative). Costs as usual: the same 2.0 pts
round trip on every trade (a stopped trade gets no extra penalty).
A stopped trade frees the position immediately (the next entry is allowed at the first 16:00 close at or after the stop time), so the
trade SEQUENCE under a stop can differ from the no-stop sequence. The "10 worst no-stop trades" table therefore ALSO shows each trade
simulated STANDALONE under each K (same entry, ignoring the chain), which is the pure effect of the stop on that trade.
Worst open loss = min 1-minute LOW from the entry bar to the actual exit minus the entry price (points).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
ROLLS = ROOT / "data_cache" / "MNQ_rolls.json"
VAULT_START, VAULT_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2024-01-01")
P1_END = pd.Timestamp("2022-01-01")
MULT = 2.0
COST_PTS = 2.0
MAX_GAP_DAYS = 4
KS = [1.5, 2.0, 3.0, 4.0, None]
KNAME = {1.5: "K=1.5", 2.0: "K=2", 3.0: "K=3", 4.0: "K=4", None: "NO STOP"}


def hdr(t):
    print("\n" + "=" * 170 + f"\n{t}\n" + "=" * 170)


def period_of(ts):
    return "2019-2021" if pd.Timestamp(ts) < P1_END else "2022-2023"


raw = pd.read_parquet(SNAPSHOT)
df = raw[(raw.index >= VAULT_START) & (raw.index < VAULT_END)].copy()
del raw
hdr("DATA (VAULT RULE: truncated to [2019-01-01, 2023-12-31])")
print(f"1m bars: {len(df):,}  {df.index.min()} -> {df.index.max()}")

R = sorted(pd.to_datetime([r["date"] for r in json.loads(ROLLS.read_text(encoding="utf-8")).get("rolls", [])]).date)
R_arr = np.array([pd.Timestamp(d).to_datetime64() for d in R])
rset = set(R)

idx = df.index
O1, H1, L1, C1 = (df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
mod = (idx.hour * 60 + idx.minute).to_numpy()
rth = df[(mod >= 570) & (mod < 960)]
g = rth.groupby(rth.index.date)
day = g.agg(n=("Close", "size"), Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"),
            first_t=("Close", lambda s: s.index[0]), last_t=("Close", lambda s: s.index[-1]))
day.index = pd.to_datetime(day.index)
ok = (day["n"] == 390) & (day["first_t"].dt.strftime("%H:%M") == "09:30") & (day["last_t"].dt.strftime("%H:%M") == "15:59") & \
     np.array([d.date() not in rset for d in day.index])
vd = day[ok].copy()
n_days = len(vd)
dates = vd.index
D_open, D_high, D_low, D_close = (vd[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
gap_days = np.concatenate([[0], np.diff(dates.values).astype("timedelta64[D]").astype(int)])
close_pos = np.array([int(idx.searchsorted(d + pd.Timedelta(hours=15, minutes=59))) for d in dates])
assert all(idx[p] == d + pd.Timedelta(hours=15, minutes=59) for p, d in zip(close_pos, dates))
print(f"valid daily bars: {n_days:,} of {len(day):,} RTH days")

rng = D_high - D_low
close_loc = np.where(rng > 0, (D_close - D_low) / np.where(rng > 0, rng, 1), np.nan)
sig_b = close_loc <= 0.2
atr14 = pd.Series(rng, index=dates).rolling(14).mean().to_numpy(float)        # includes the entry day itself
have_atr = np.isfinite(atr14)


def roll_between(d0, d1):
    a, b = np.datetime64(d0), np.datetime64(d1)
    return bool(((R_arr >= a) & (R_arr <= b)).any())


def path_ok(i, e):
    return bool((gap_days[i + 1:e + 1] <= MAX_GAP_DAYS).all()) and not roll_between(dates[i], dates[e])


def exit_index_up(i, n=5):
    for k in range(1, n + 1):
        j = i + k
        if j >= n_days:
            return None
        if D_close[j] > D_close[i] or k == n:
            return j
    return None


def run_trade(i, e, K):
    """One trade from the 16:00 close of day i; normal exit at the close of day e. Returns dict (standalone, ignores the chain)."""
    entry = D_close[i]
    a, b = close_pos[i] + 1, close_pos[e]
    stopped, exit_pos, exit_price = False, b, D_close[e]
    stop = np.nan
    gapped = False
    if K is not None:
        stop = entry - K * atr14[i]
        hit = np.flatnonzero(L1[a:b + 1] <= stop)
        if len(hit):
            m = a + int(hit[0])
            exit_price = O1[m] if O1[m] <= stop else stop
            gapped = bool(O1[m] <= stop)
            stopped, exit_pos = True, m
    lo = L1[a:exit_pos + 1].min()
    return dict(date=dates[i], exit_time=idx[exit_pos], entry=entry, exit=exit_price, pts=exit_price - entry, worst_open_pts=lo - entry,
                stopped=stopped, gapped=gapped, stop=stop, stop_dist=K * atr14[i] if K is not None else np.nan, atr=atr14[i],
                days=(e - i), exit_pos=exit_pos, e=e)


def simulate(sig, K):
    trades, free_from = [], 0
    for i in np.flatnonzero(sig):
        if i < free_from:
            continue
        e = exit_index_up(i)
        if e is None or not path_ok(i, e):
            continue
        t = run_trade(i, e, K)
        trades.append(t)
        free_from = int(np.searchsorted(close_pos, t["exit_pos"], side="left")) if t["stopped"] else e
    return pd.DataFrame(trades)


def stat(t):
    if t is None or len(t) == 0:
        return dict(trades=0)
    pts = t["pts"].to_numpy(float)
    out = dict(trades=len(pts), stopped=int(t["stopped"].sum()))
    for tag, p in (("gross", pts * MULT), ("net", (pts - COST_PTS) * MULT)):
        w, l = p[p > 0], p[p < 0]
        gl = -l.sum() if len(l) else 0.0
        eq = np.concatenate([[0.0], np.cumsum(p)])
        out[f"win_{tag}"] = (p > 0).mean() * 100
        out[f"pf_{tag}"] = (w.sum() / gl) if gl > 0 else np.inf
        out[f"pnl_{tag}"] = p.sum()
        out[f"dd_{tag}"] = float((np.maximum.accumulate(eq) - eq).max())
        out[f"worst_trade_{tag}"] = p.min()
    out["avg_pts"] = pts.mean()
    out["ret_dd_net"] = out["pnl_net"] / out["dd_net"] if out["dd_net"] > 0 else np.nan
    out["ret_dd_gross"] = out["pnl_gross"] / out["dd_gross"] if out["dd_gross"] > 0 else np.nan
    out["worst_open_pts"] = t["worst_open_pts"].min()
    return out


# ================================================================= self-check: copied logic reproduces daily_reversal_study.py
hdr("SELF-CHECK (NO STOP, signal b, first up close, no ATR restriction) must equal daily_reversal_study.py: 165 trades / net $18,922.50")
chk = stat(simulate(sig_b, None))
print(f"  trades={chk['trades']}  net=${chk['pnl_net']:,.2f}  ->  {'MATCH' if chk['trades'] == 165 and abs(chk['pnl_net'] - 18922.50) < 0.01 else 'MISMATCH'}")
if not (chk["trades"] == 165 and abs(chk["pnl_net"] - 18922.50) < 0.01):
    raise SystemExit("self-check failed")

sig = sig_b & have_atr
print(f"signal b days: {int(sig_b.sum())}; with a 14-day ATR available (used for ALL variants): {int(sig.sum())} "
      f"(excluded: {int(sig_b.sum() - sig.sum())} at the very start of the data)")

# ================================================================= main comparison
hdr("RESULTS per K (NET and GROSS; periods by entry date). Worst trade in $, worst open loss in points; 'stopped' = trades closed by the stop")
rows, trades_by_k = [], {}
for K in KS:
    t = simulate(sig, K)
    trades_by_k[K] = t
    for p in ["ALL", "2019-2021", "2022-2023"]:
        sub = t if p == "ALL" else t[t["date"].map(period_of) == p]
        rows.append(dict(stop=KNAME[K], period=p, **stat(sub)))
res = pd.DataFrame(rows)
res.to_csv(ROOT / "research" / "daily_reversal_stop_test_results.csv", index=False)
cols = ["stop", "period", "trades", "stopped", "win_net", "pf_net", "pf_gross", "avg_pts", "pnl_net", "pnl_gross", "dd_net", "dd_gross",
        "ret_dd_net", "ret_dd_gross", "worst_trade_net", "worst_trade_gross", "worst_open_pts"]
print(res[cols].to_string(index=False))

hdr("STOP FILLS: how often the fill was a GAP (bar opened at/below the stop) and how much worse than the stop")
for K in KS[:-1]:
    t = trades_by_k[K]
    s = t[t["stopped"]]
    if len(s):
        slip = (s["stop"] - s["exit"])
        print(f"  {KNAME[K]:7s}: stopped {len(s):3d} of {len(t)}; filled at a gap-open: {int(s['gapped'].sum())}; extra loss vs the stop price: "
              f"mean {slip.mean():.1f} pts, max {slip.max():.1f} pts;  avg stop distance {s['stop_dist'].mean():.0f} pts (avg ATR {s['atr'].mean():.0f})")
    else:
        print(f"  {KNAME[K]:7s}: never triggered")

# ================================================================= 10 worst NO-STOP trades
hdr("THE 10 WORST NO-STOP TRADES and what each K would have done to the same trade (STANDALONE: same entry, ignoring the trade chain)")
ns = trades_by_k[None].copy()
ns["net_usd"] = (ns["pts"] - COST_PTS) * MULT
worst = ns.sort_values("net_usd").head(10)
out = []
for _, r in worst.iterrows():
    i = int(np.flatnonzero(dates == r["date"])[0])
    e = int(r["e"])
    row = dict(entry_date=r["date"].date(), exit_time=str(r["exit_time"])[:16], entry=r["entry"], exit=r["exit"], hold_days=int(r["days"]),
               atr=r["atr"], NOSTOP_loss_usd=r["net_usd"], worst_open_pts=r["worst_open_pts"])
    for K in KS[:-1]:
        t = run_trade(i, e, K)
        net = (t["pts"] - COST_PTS) * MULT
        row[f"{KNAME[K]}_usd"] = net
        row[f"{KNAME[K]}_how"] = ("STOP gap" if t["gapped"] else "STOP") + (f" @{str(t['exit_time'])[5:16]}" if t["stopped"] else "") if t["stopped"] else "not hit"
    out.append(row)
w = pd.DataFrame(out)
print(w.to_string(index=False))
print("\n(stop distance in points = K x ATR; e.g. for the first trade K=2 means " +
      f"{2 * worst.iloc[0]['atr']:.0f} pts below the entry)")
tot = {KNAME[K]: sum(((run_trade(int(np.flatnonzero(dates == r['date'])[0]), int(r['e']), K)['pts'] - COST_PTS) * MULT) for _, r in worst.iterrows())
       for K in KS[:-1]}
print(f"Sum of the 10 trades: NO STOP ${worst['net_usd'].sum():,.0f}  | " + "  ".join(f"{k} ${v:,.0f}" for k, v in tot.items()))
print("\nDone (read-only; nothing in the dashboard or any strategy was touched).")
