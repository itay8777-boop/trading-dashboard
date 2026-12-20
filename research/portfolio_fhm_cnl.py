"""
RESEARCH ONLY - read-only. Does NOT modify the dashboard or any strategy: it CALLS the two dashboard engines
  - First Hour Momentum (built-in)           library defaults (parse_strategy_inputs of FIRST_HOUR_MOMENTUM_CODE)
  - Close Near Low Reversal (built-in)       library defaults, USE_STOP = False (no stop): CLOSE_LOC_MAX 0.2, MAX_HOLD_DAYS 5
on the FROZEN snapshot, FULL period (the user unlocked 2024+ for this study), 1 MNQ each, commission $1/side, slippage 2 ticks,
MNQ $2/pt. Periods: 2019-2021 / 2022-2023 / 2024-end (to the end of the snapshot), plus ALL.

DAILY PnL (mark-to-market at each 16:00 close): the mark of a day is the close of that day's LAST RTH bar (15:59 bar = the 16:00
close; early-close days use their last RTH bar). Equity at a mark = net PnL of all trades closed at or before the mark + the open
PnL of trades still open: (mark close - entry fill) x size x $2 - the entry commission ($1; slippage is already inside the fill).
Daily PnL = change in equity between consecutive marks. Realized exits after a mark (overnight stops) land in the next day. The
sum of the daily series equals the engines' total net PnL (checked).
METRICS on a daily series (computed inside each period from 0): net PnL; max drawdown (peak-to-trough of cumulative daily PnL, $);
return/DD = net / max DD; worst day; worst week (calendar week ending Sunday); longest time to recover = the longest span in
calendar days from a high-water mark to the next time equity gets back to it (or to the end of the period, flagged "unrecovered").
OVERLAP (item 3) is measured on 1-minute bars: a strategy is "in a position" from the entry bar to the exit bar; open PnL per
minute = (close - entry fill) x size x $2 (before exit costs).
EQUAL RISK (item 4): each strategy is scaled (fractional contracts, theory only) so its full-period max drawdown equals First Hour
Momentum's 1-contract max drawdown; combined = the sum. Return/DD of the combination does not depend on the common target.
SIZING (item 5): contracts N such that 1.5 x (historical max drawdown of N contracts) <= the allowed drawdown (10/15/20% of
$100,000). Expected yearly net PnL = full-period net PnL x N / years of data. For the combined row an integer search over
(FHM, CNL) contract counts picks the mix with the highest expected yearly net that still fits (both >= 1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 300)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

from dashboard import strategy as S  # noqa: E402  (engines are called read-only)

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
MULT = 2.0
COMM_SIDE = 1.0
COMMON = dict(cash=100_000.0, size=1.0, multiplier=MULT, slippage_ticks=2.0, commission_per_contract=COMM_SIDE, market_order=True)
PERIODS = [("ALL", None, None), ("2019-2021", None, "2022-01-01"), ("2022-2023", "2022-01-01", "2024-01-01"), ("2024-end", "2024-01-01", None)]
ACCOUNT = 100_000.0


def hdr(t):
    print("\n" + "=" * 170 + f"\n{t}\n" + "=" * 170)


def make_ov(code):
    raw = {it["name"]: it["value"] for it in S.parse_strategy_inputs(code)}

    def ov(param, default, caster=float):
        for name, p in S.RECOGNIZED_STRATEGY_INPUTS.items():
            if p == param and name in raw:
                try:
                    return caster(raw[name])
                except (TypeError, ValueError):
                    continue
        return default
    return ov


# ================================================================= run the two engines (library defaults)
df = pd.read_parquet(SNAPSHOT)
hdr("DATA: frozen snapshot, full period")
print(f"1m bars: {len(df):,}  {df.index.min()} -> {df.index.max()}")
idx = df.index
C1 = df["Close"].to_numpy(float)
n1 = len(df)

ov = make_ov(S.FIRST_HOUR_MOMENTUM_CODE)
fhm = S.run_first_hour_momentum_backtest(
    df, **COMMON, enable_long=ov("enable_long", True, bool), enable_short=ov("enable_short", True, bool),
    use_structural_stop=ov("use_structural_stop", True, bool), stop_pct=ov("stop_pct", 0.5), enable_add_on=ov("enable_add_on", True, bool),
    add_stop_shared=ov("add_stop_shared", False, bool), add_stop_pct=ov("add_stop_pct", 0.5), use_30m_trail=ov("use_30m_trail", True, bool),
    max_r_pct=ov("max_r_pct", 1.0), min_fh_pct=ov("min_fh_pct", 0.125))["_trades"].copy()
ov = make_ov(S.CLOSE_NEAR_LOW_REVERSAL_CODE)
cnl = S.run_close_near_low_reversal_backtest(
    df, **COMMON, close_loc_max=ov("close_loc_max", 0.2), max_hold_days=ov("max_hold_days", 5, int),
    use_stop=ov("use_stop", False, bool), stop_atr_k=ov("stop_atr_k", 2.0))["_trades"].copy()
print(f"\nFIRST HOUR MOMENTUM : {len(fhm):,} legs, net ${fhm['PnL'].sum():,.2f}   (reference on this snapshot: 1,318 legs / $31,431.04)")
print(f"CLOSE NEAR LOW REV. : {len(cnl):,} trades, net ${cnl['PnL'].sum():,.2f}   (USE_STOP = False)")
for name, t in (("FHM", fhm), ("CNL", cnl)):
    t["entry_pos"] = idx.get_indexer(pd.to_datetime(t["EntryTime"]))
    t["exit_pos"] = idx.get_indexer(pd.to_datetime(t["ExitTime"]))
    assert (t["entry_pos"] >= 0).all() and (t["exit_pos"] >= 0).all(), f"{name}: trade time not on the 1-minute index"
    t["sign"] = np.sign(t["Size"].to_numpy(float))
    t["size_abs"] = t["Size"].abs()

# ================================================================= marks (16:00 close of each RTH day) and daily PnL
minute = (idx.hour * 60 + idx.minute).to_numpy()
rth_pos = np.flatnonzero((minute >= 570) & (minute < 960))
rth_dates = idx[rth_pos].normalize().to_numpy()
uniq, first_i, counts = np.unique(rth_dates, return_index=True, return_counts=True)
mark_pos = rth_pos[first_i + counts - 1]
mark_dates = pd.DatetimeIndex(uniq)
print(f"daily marks (RTH days): {len(mark_dates):,}  {mark_dates[0].date()} -> {mark_dates[-1].date()}")


def daily_pnl(t):
    ex_sorted = t.sort_values("exit_pos")
    cum = np.concatenate([[0.0], np.cumsum(ex_sorted["PnL"].to_numpy(float))])
    realized = cum[np.searchsorted(ex_sorted["exit_pos"].to_numpy(), mark_pos, side="right")]
    mtm = np.zeros(len(mark_pos))
    for _, r in t.iterrows():
        k0 = np.searchsorted(mark_pos, r["entry_pos"], side="left")
        k1 = np.searchsorted(mark_pos, r["exit_pos"], side="left")
        if k1 > k0:
            mtm[k0:k1] += (C1[mark_pos[k0:k1]] - r["EntryPrice"]) * r["Size"] * MULT - COMM_SIDE * r["size_abs"]
    equity = realized + mtm
    d = np.diff(np.concatenate([[0.0], equity]))
    return pd.Series(d, index=mark_dates), equity[-1]


d_f, eq_f = daily_pnl(fhm)
d_c, eq_c = daily_pnl(cnl)
print(f"check - sum of daily PnL vs engine net PnL:  FHM {d_f.sum():,.2f} vs {fhm['PnL'].sum():,.2f}   |   CNL {d_c.sum():,.2f} vs {cnl['PnL'].sum():,.2f} "
      f"(CNL difference = open position at the end of the data: {d_c.sum() - cnl['PnL'].sum():,.2f})")
pd.DataFrame({"FHM": d_f, "CNL": d_c, "COMBINED_1plus1": d_f + d_c}).to_csv(ROOT / "research" / "portfolio_fhm_cnl_daily.csv")


# ================================================================= metrics
def period_slice(s, a, b):
    m = np.ones(len(s), bool)
    if a:
        m &= s.index >= pd.Timestamp(a)
    if b:
        m &= s.index < pd.Timestamp(b)
    return s[m]


def recovery(d):
    """Longest span (calendar days) from a high-water mark to the next time equity gets back to it; the last span is flagged if unrecovered."""
    cum = d.cumsum().to_numpy()
    dates = d.index
    hwm, peak_date, spans = 0.0, dates[0] - pd.Timedelta(days=1), []
    for date, c in zip(dates, cum):
        if c >= hwm:
            if date - peak_date > pd.Timedelta(days=1):
                spans.append((date - peak_date, peak_date, date, False))
            hwm, peak_date = c, date
    if cum[-1] < hwm:
        spans.append((dates[-1] - peak_date, peak_date, dates[-1], True))
    if not spans:
        return 0, "", False
    span = max(spans, key=lambda x: x[0])
    return span[0].days, f"{span[1].date()}->{span[2].date()}", span[3]


def metrics(d):
    if len(d) == 0:
        return {}
    cum = d.cumsum().to_numpy()
    eq = np.concatenate([[0.0], cum])
    dd = float((np.maximum.accumulate(eq) - eq).max())
    wk = d.resample("W-SUN").sum()
    rec_days, rec_span, rec_open = recovery(d)
    return dict(net=float(d.sum()), max_dd=dd, ret_dd=(d.sum() / dd if dd > 0 else np.nan), worst_day=float(d.min()), worst_day_date=str(d.idxmin().date()),
                worst_week=float(wk.min()), worst_week_end=str(wk.idxmin().date()), longest_recovery_days=rec_days, recovery_span=rec_span + (" (unrecovered)" if rec_open else ""))


def metric_table(series_map, title):
    hdr(title)
    rows = []
    for name, s in series_map.items():
        for p, a, b in PERIODS:
            rows.append(dict(strategy=name, period=p, **metrics(period_slice(s, a, b))))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


comb = d_f + d_c
res1 = metric_table({"FHM alone": d_f, "CNL alone": d_c, "COMBINED 1+1": comb}, "1. EACH STRATEGY ALONE AND COMBINED (1 + 1 contracts), daily mark-to-market")

# ================================================================= 2. correlation and the other strategy's behaviour on the worst days
hdr("2. CORRELATION OF DAILY PnL (Pearson; 'both active' = days when both series are non-zero)")
rows = []
for p, a, b in PERIODS:
    f_, c_ = period_slice(d_f, a, b), period_slice(d_c, a, b)
    both = (f_ != 0) & (c_ != 0)
    rows.append(dict(period=p, days=len(f_), corr_all_days=f_.corr(c_), corr_rank_all_days=f_.rank().corr(c_.rank()), days_both_active=int(both.sum()),
                     corr_both_active=f_[both].corr(c_[both]) if both.sum() > 5 else np.nan, days_FHM_active=int((f_ != 0).sum()), days_CNL_active=int((c_ != 0).sum())))
print(pd.DataFrame(rows).to_string(index=False))

hdr("2b. THE 20 WORST DAYS OF EACH STRATEGY - what the OTHER one did on those days (full period)")
for name, s, o_name, o in (("FHM", d_f, "CNL", d_c), ("CNL", d_c, "FHM", d_f)):
    w = s.nsmallest(20).index
    t = pd.DataFrame({f"{name} PnL": s[w], f"{o_name} PnL that day": o[w]})
    print(f"\n--- worst 20 days of {name} ---")
    print(t.to_string())
    other = o[w]
    print(f"  {o_name} on those 20 days: sum ${other.sum():,.2f}, mean ${other.mean():,.2f}, positive {int((other > 0).sum())}, negative {int((other < 0).sum())}, flat {int((other == 0).sum())};  "
          f"{name} on those days sums ${s[w].sum():,.2f}  -> combined ${(s[w] + other).sum():,.2f}")
    print(f"  for reference: {o_name}'s average day (all days) ${o.mean():,.2f}; average on days it is active ${o[o != 0].mean():,.2f}")

# ================================================================= 3. overlap on 1-minute bars
hdr("3. HOW OFTEN BOTH ARE IN A POSITION AT THE SAME TIME (1-minute resolution) and the combined worst OPEN loss then")
open_f = np.zeros(n1)
open_c = np.zeros(n1)
in_f = np.zeros(n1, bool)
in_c = np.zeros(n1, bool)
for t, arr, flag in ((fhm, open_f, in_f), (cnl, open_c, in_c)):
    for _, r in t.iterrows():
        a, b = int(r["entry_pos"]), int(r["exit_pos"])
        arr[a:b + 1] += (C1[a:b + 1] - r["EntryPrice"]) * r["Size"] * MULT
        flag[a:b + 1] = True
both = in_f & in_c
days_all = pd.Series(idx.normalize())
fhm_days = set(idx[in_f].normalize())
both_days = idx[both].normalize()
print(f"FHM in a position: {int(in_f.sum()):,} minutes on {len(fhm_days)} days;  CNL in a position: {int(in_c.sum()):,} minutes ({in_c.sum() / n1 * 100:.1f}% of all minutes)")
print(f"BOTH in a position: {int(both.sum()):,} minutes ({both.sum() / max(in_f.sum(), 1) * 100:.1f}% of FHM's position minutes) on {len(set(both_days))} days "
      f"= {len(set(both_days)) / len(fhm_days) * 100:.1f}% of FHM's trading days")
comb_open = open_f + open_c
mb = comb_open[both]
print(f"\nCombined OPEN PnL while both are in a position: worst ${mb.min():,.2f} (minute {idx[both][int(np.argmin(mb))]}), 5th percentile ${np.percentile(mb, 5):,.2f}, median ${np.median(mb):,.2f}")
print(f"  on those same minutes: FHM alone worst open ${open_f[both].min():,.2f}, CNL alone worst open ${open_c[both].min():,.2f}  (sum of the two worsts ${open_f[both].min() + open_c[both].min():,.2f})")
print(f"For reference - worst open PnL over ALL minutes: FHM ${open_f[in_f].min():,.2f}, CNL ${open_c[in_c].min():,.2f}, combined 1+1 ${comb_open[in_f | in_c].min():,.2f}")
per_day = pd.Series(comb_open[both], index=both_days).groupby(level=0).min()
print("\nWorst 10 overlap days by combined open loss:")
w10 = per_day.nsmallest(10)
tab = pd.DataFrame({"combined_worst_open": w10})
tab["FHM_worst_open_that_day"] = [open_f[both][both_days == d].min() for d in w10.index]
tab["CNL_worst_open_that_day"] = [open_c[both][both_days == d].min() for d in w10.index]
print(tab.to_string())
print(f"\noverlap days with a combined open loss worse than -$1,000: {int((per_day < -1000).sum())} of {len(per_day)};  worse than -$2,000: {int((per_day < -2000).sum())}")

# ================================================================= 4. equal risk
dd_f, dd_c = metrics(d_f)["max_dd"], metrics(d_c)["max_dd"]
scale_c = dd_f / dd_c
hdr(f"4. EQUAL RISK: each scaled to the same full-period max drawdown (target = FHM 1-contract max DD ${dd_f:,.0f}); scale FHM x1.00, CNL x{scale_c:.2f} (fractional contracts, theory)")
d_c_s = d_c * scale_c
res4 = metric_table({"FHM (x1.00)": d_f, f"CNL (x{scale_c:.2f})": d_c_s, "COMBINED equal-risk": d_f + d_c_s}, "4. same metrics")
print(f"\ncorrelation is scale-free (unchanged). Combined 1+1 return/DD (all) {metrics(comb)['ret_dd']:.2f}  vs  equal-risk combined {metrics(d_f + d_c_s)['ret_dd']:.2f}")

# ================================================================= 5. position sizing
years = (mark_dates[-1] - mark_dates[0]).days / 365.25
hdr(f"5. POSITION SIZING: account ${ACCOUNT:,.0f}, real drawdown assumed 1.5 x the historical worst; data span {years:.2f} years")
ds = {"FHM": d_f, "CNL": d_c}
dd1 = {k: metrics(v)["max_dd"] for k, v in ds.items()}
net1 = {k: float(v.sum()) for k, v in ds.items()}
pair_dd, pair_net = metrics(comb)["max_dd"], float(comb.sum())
print(f"1-contract historical max DD: FHM ${dd1['FHM']:,.0f}, CNL ${dd1['CNL']:,.0f}, FHM+CNL (1+1) ${pair_dd:,.0f};  net PnL per 1 contract (full period): FHM ${net1['FHM']:,.0f}, CNL ${net1['CNL']:,.0f}")
rows = []
for pct in (0.10, 0.15, 0.20):
    allowed = ACCOUNT * pct
    row = dict(max_acceptable_DD=f"{pct * 100:.0f}% (${allowed:,.0f})")
    for k in ("FHM", "CNL"):
        n = int(allowed // (1.5 * dd1[k]))
        row[f"{k}_contracts"] = n
        row[f"{k}_net_per_yr"] = net1[k] * n / years
        row[f"{k}_1.5xDD_$"] = 1.5 * dd1[k] * n
    npair = int(allowed // (1.5 * pair_dd))
    row["pairs_(1+1)_x"] = npair
    row["pairs_net_per_yr"] = pair_net * npair / years
    rows.append(row)
sz = pd.DataFrame(rows)
print(sz.to_string(index=False))


def max_dd_of(s_vals):
    eq = np.concatenate([[0.0], np.cumsum(s_vals)])
    return float((np.maximum.accumulate(eq) - eq).max())


f_vals, c_vals = d_f.to_numpy(), d_c.to_numpy()
print("\nBest INTEGER mix of both strategies (both >= 1 contract) under the same rule, maximizing expected yearly net:")
mix_rows = []
for pct in (0.10, 0.15, 0.20):
    allowed = ACCOUNT * pct
    best = None
    for nf in range(0, 151):
        for nc in range(0, 151):
            if nf == 0 or nc == 0:
                continue
            dd = max_dd_of(nf * f_vals + nc * c_vals)
            if 1.5 * dd <= allowed:
                net = (nf * f_vals + nc * c_vals).sum() / years
                if best is None or net > best[2]:
                    best = (nf, nc, net, dd)
    if best:
        nf, nc, net, dd = best
        per = {p: period_slice(nf * d_f + nc * d_c, a, b).sum() / max((period_slice(d_f, a, b).index[-1] - period_slice(d_f, a, b).index[0]).days / 365.25, 1e-9)
               for p, a, b in PERIODS[1:]}
        mix_rows.append(dict(max_acceptable_DD=f"{pct * 100:.0f}%", FHM_contracts=nf, CNL_contracts=nc, hist_maxDD=dd, assumed_real_DD=1.5 * dd,
                             expected_net_per_yr=net, pct_of_account=net / ACCOUNT * 100, **{f"yr_net_{p}": v for p, v in per.items()}))
    else:
        mix_rows.append(dict(max_acceptable_DD=f"{pct * 100:.0f}%", FHM_contracts=0, CNL_contracts=0))
print(pd.DataFrame(mix_rows).to_string(index=False))
print("\nExpected yearly net per case as % of the $100,000 account:")
for _, r in sz.iterrows():
    print(f"  {r['max_acceptable_DD']:>14s}: FHM {r['FHM_contracts']:>2d} ct -> ${r['FHM_net_per_yr']:>9,.0f}/yr ({r['FHM_net_per_yr'] / ACCOUNT * 100:5.1f}%) | CNL {r['CNL_contracts']:>2d} ct -> "
          f"${r['CNL_net_per_yr']:>9,.0f}/yr ({r['CNL_net_per_yr'] / ACCOUNT * 100:5.1f}%) | pairs x{r['pairs_(1+1)_x']} -> ${r['pairs_net_per_yr']:>9,.0f}/yr ({r['pairs_net_per_yr'] / ACCOUNT * 100:5.1f}%)")
res1.to_csv(ROOT / "research" / "portfolio_fhm_cnl_item1.csv", index=False)
print("\nDone (read-only; nothing in the dashboard or any strategy was touched).")
