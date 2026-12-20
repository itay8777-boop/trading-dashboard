"""
VAULT TEST - RUN ONCE. RESEARCH ONLY - does not modify the dashboard, any strategy, or research/daily_reversal_study.py.
The daily-bar construction, roll handling, one-position-at-a-time simulation, exits, worst-open-loss and cost model below are
copied VERBATIM from research/daily_reversal_study.py (same 390-bar valid days, same roll-date skipping, same <=4-calendar-day
path rule, commission $1/side + 2 ticks slippage/side, MNQ $2/pt = 2.0 pts = $4 per round trip).

ONE-TIME UNLOCK of the vault boundary for THIS test only: [2024-01-01, end of the frozen snapshot]. Signal b ("close near the low":
(close - low)/(high - low) <= 0.2) uses only the signal day's own bar, so it needs no lookback and nothing before 2024 enters the
OOS computation (the 250-day percentile of signal a is not tested here).

SELF-CHECK FIRST: the copied logic is run on the already-used vault window [2019-01-01, 2023-12-31] and must reproduce the Part 1
results exactly (signal b hold 2d: 184 trades / net $23,414.50; first up close: 165 / $18,922.50; baseline hold 2d: 555 /
$15,058.00; baseline first up close: 503 / $25,236.50). If it does not, the script aborts BEFORE touching any 2024+ bar.

PRE-SET PASS CRITERIA (fixed before running, not to be changed after seeing results):
  PRIMARY   signal b, no trend filter, HOLD 2 DAYS            : PASS if net PF >= 1.25 and net PnL > 0.
  SECONDARY signal b, no trend filter, FIRST UP CLOSE (max 5d): PASS if net PF >= 1.25 and net PnL > 0.
Baseline = buy every valid day's 16:00 close with the same exit, same period (for reference only).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
ROLLS = ROOT / "data_cache" / "MNQ_rolls.json"
MULT = 2.0
COST_PTS = 2.0
MAX_GAP_DAYS = 4
PASS_PF = 1.25


def hdr(t):
    print("\n" + "=" * 150 + f"\n{t}\n" + "=" * 150)


R = sorted(pd.to_datetime([r["date"] for r in json.loads(ROLLS.read_text(encoding="utf-8")).get("rolls", [])]).date)
R_arr = np.array([pd.Timestamp(d).to_datetime64() for d in R])
rset = set(R)


class Ctx:
    """Daily series + 1-minute arrays for one window (built exactly like daily_reversal_study.py)."""

    def __init__(self, df):
        self.idx = df.index
        self.L1 = df["Low"].to_numpy(float)
        mod = (df.index.hour * 60 + df.index.minute).to_numpy()
        rth = df[(mod >= 570) & (mod < 960)]
        g = rth.groupby(rth.index.date)
        day = g.agg(n=("Close", "size"), Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"),
                    first_t=("Close", lambda s: s.index[0]), last_t=("Close", lambda s: s.index[-1]))
        day.index = pd.to_datetime(day.index)
        ok = (day["n"] == 390) & (day["first_t"].dt.strftime("%H:%M") == "09:30") & (day["last_t"].dt.strftime("%H:%M") == "15:59") & \
             np.array([d.date() not in rset for d in day.index])
        vd = day[ok].copy()
        self.n_rth_days, self.n_days = len(day), len(vd)
        self.dates = vd.index
        self.D_open, self.D_high, self.D_low, self.D_close = (vd[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
        self.gap_days = np.concatenate([[0], np.diff(self.dates.values).astype("timedelta64[D]").astype(int)])
        self.close_pos = np.array([int(self.idx.searchsorted(d + pd.Timedelta(hours=15, minutes=59))) for d in self.dates])
        assert all(self.idx[p] == d + pd.Timedelta(hours=15, minutes=59) for p, d in zip(self.close_pos, self.dates))
        rng = self.D_high - self.D_low
        close_loc = np.where(rng > 0, (self.D_close - self.D_low) / np.where(rng > 0, rng, 1), np.nan)
        self.sig_b = close_loc <= 0.2
        self.sig_all = np.ones(self.n_days, bool)

    def roll_between(self, d0, d1):
        a, b = np.datetime64(d0), np.datetime64(d1)
        return bool(((R_arr >= a) & (R_arr <= b)).any())

    def path_ok(self, i, e):
        return bool((self.gap_days[i + 1:e + 1] <= MAX_GAP_DAYS).all()) and not self.roll_between(self.dates[i], self.dates[e])

    def exit_index(self, i, kind, n):
        if kind == "hold":
            e = i + n
            return e if e < self.n_days else None
        for k in range(1, n + 1):
            j = i + k
            if j >= self.n_days:
                return None
            if self.D_close[j] > self.D_close[i] or k == n:
                return j
        return None

    def simulate(self, sig, exit_kind, exit_n):
        trades, free_from = [], 0
        for i in np.flatnonzero(sig):
            if i < free_from:
                continue
            e = self.exit_index(i, exit_kind, exit_n)
            if e is None or not self.path_ok(i, e):
                continue
            entry, exit_ = self.D_close[i], self.D_close[e]
            lo = self.L1[self.close_pos[i] + 1:self.close_pos[e] + 1].min()
            trades.append(dict(date=self.dates[i], exit_date=self.dates[e], days=e - i, entry=entry, exit=exit_, pts=exit_ - entry,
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
    return out


EXITS = {"HOLD 2 DAYS": ("hold", 2), "FIRST UP CLOSE (max 5d)": ("up", 5)}

# ================================================================= load, split, SELF-CHECK on the vault window
raw = pd.read_parquet(SNAPSHOT)
vault = raw[(raw.index >= "2019-01-01") & (raw.index < "2024-01-01")].copy()
oos = raw[raw.index >= pd.Timestamp("2024-01-01")].copy()
del raw

hdr("SELF-CHECK on the already-used vault window [2019-01-01, 2023-12-31] - must reproduce Part 1 exactly")
cv = Ctx(vault)
expect = {("b", "HOLD 2 DAYS"): (184, 23414.50), ("b", "FIRST UP CLOSE (max 5d)"): (165, 18922.50),
          ("base", "HOLD 2 DAYS"): (555, 15058.00), ("base", "FIRST UP CLOSE (max 5d)"): (503, 25236.50)}
good = True
for (which, en), (n_exp, net_exp) in expect.items():
    t = cv.simulate(cv.sig_b if which == "b" else cv.sig_all, *EXITS[en])
    s = stat(t)
    match = s["trades"] == n_exp and abs(s["pnl_net"] - net_exp) < 0.01
    good &= match
    print(f"  {which:5s} {en:25s}: trades={s['trades']:4d} net=${s['pnl_net']:,.2f}  expected {n_exp} / ${net_exp:,.2f}  {'MATCH' if match else 'MISMATCH'}")
if not good:
    raise SystemExit("SELF-CHECK FAILED - copied logic differs from daily_reversal_study.py; aborting before any 2024+ computation.")
del cv, vault

# ================================================================= OOS (2024-01-01 -> end of snapshot), run once
hdr("OUT-OF-SAMPLE RUN (ONE-TIME UNLOCK): [2024-01-01, end of frozen snapshot]")
co = Ctx(oos)
print(f"1m bars: {len(oos):,}  {oos.index.min()} -> {oos.index.max()}   RTH days: {co.n_rth_days:,}   valid daily bars: {co.n_days:,}")
print(f"signal b days: {int(co.sig_b.sum())} of {co.n_days}")


def report(title, trades, base_trades, criteria):
    hdr(title)
    s, b = stat(trades), stat(base_trades)
    cols = ["trades", "win_net", "pf_net", "pf_gross", "avg_pts", "pnl_net", "pnl_gross", "dd_net", "ret_dd_net", "worst_trade_net", "worst_open_pts"]
    rows = [dict(row="SIGNAL b (ALL 2024+)", **{c: s.get(c) for c in cols}), dict(row="BASELINE every day (ALL 2024+)", **{c: b.get(c) for c in cols})]
    for y in sorted(trades["date"].dt.year.unique()):
        rows.append(dict(row=f"SIGNAL b  {y}", **{c: stat(trades[trades["date"].dt.year == y]).get(c) for c in cols}))
    for y in sorted(base_trades["date"].dt.year.unique()):
        rows.append(dict(row=f"BASELINE  {y}", **{c: stat(base_trades[base_trades["date"].dt.year == y]).get(c) for c in cols}))
    print(pd.DataFrame(rows).to_string(index=False))
    passed = bool(s["pf_net"] >= PASS_PF and s["pnl_net"] > 0)
    print(f"  PRE-SET CRITERIA: net PF >= {PASS_PF:.2f} AND net PnL > 0   ->   net PF {s['pf_net']:.3f}, net PnL ${s['pnl_net']:,.2f}")
    print(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    return passed, s


res = {}
for label, en in (("PRIMARY: signal b, no filter, HOLD 2 DAYS", "HOLD 2 DAYS"), ("SECONDARY: signal b, no filter, FIRST UP CLOSE (max 5 days)", "FIRST UP CLOSE (max 5d)")):
    t = co.simulate(co.sig_b, *EXITS[en])
    bt = co.simulate(co.sig_all, *EXITS[en])
    res[label] = report(label, t, bt, None)

hdr("SUMMARY")
for label, (p, s) in res.items():
    print(f"  {label}: {'PASS' if p else 'FAIL'}  (n={s['trades']}, net PF={s['pf_net']:.3f}, net=${s['pnl_net']:,.2f})")
print("\nDone. Frozen snapshot used:", SNAPSHOT, "(OOS window [2024-01-01, end], run ONCE)")
