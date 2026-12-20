"""
RESEARCH ONLY - standalone, read-only. Does NOT modify the dashboard or any strategy: it calls
dashboard.strategy.run_first_hour_momentum_backtest (the "First Hour Momentum (built-in)" engine,
FINAL DEFAULT settings: long+short, structural stop, add-on leg ON, 30-min trail ON, MAX_R_PCT 1.0,
MIN_FH_PCT 0.125) read-only on the FROZEN snapshot and splits the resulting trades by VIX regime.
VAULT RULE: the snapshot is truncated to [2019-01-01, 2023-12-31] immediately after loading, and the
VIX / VIX3M files are truncated to <= 2023-12-31 as well - nothing from 2024 onward is used.
Costs / account (the dashboard's Account defaults, same as every prior FHM check): 1 contract, MNQ
$2/point, slippage 2 ticks, commission $1/side.

TRADES = engine legs (BASE leg and ADD-ON leg are each one trade, as in the dashboard's trade count).

NO LOOKAHEAD: for trading day D, only the PREVIOUS trading day P's closes are used, where P = the last
date strictly before D that has a row in BOTH data_cache/vix_daily.csv and vix3m_daily.csv (the
previous regular US trading day - CBOE publishes a few real VIX values on US market holidays where
VIX3M has none; those dates are skipped so VIX and VIX3M always refer to the same day). VIX's daily
close is at ~16:15 ET on P, FHM enters at 10:30 ET on D. Asserted below (P < D for every trade).
  vix_prev   = VIX close on P
  vix_chg    = VIX close on P / VIX close on the common date before P - 1   (previous day's % change)
  ratio_prev = VIX close on P / VIX3M close on P                             (term structure)

SPLITS: (a) VIX level: 3 equal-count groups by trading DAY (cut points = 33rd/67th percentile of the
previous-day VIX over all trading days with a trade, computed once on the whole 2019-2023 sample so
both periods use the same cut points - in-sample cut points) and fixed bands <15 / 15-20 / 20-25 /
>=25; (b) previous-day VIX change: > +10% big rise, < -10% big drop, otherwise normal; (c) term
structure: VIX/VIX3M > 1.0 stress vs <= 1.0 normal. Long and short trades are also shown separately
for (a) and (c). For each group x period (ALL / 2019-2021 / 2022-2023): trades, win rate, PF, net PnL,
avg PnL/trade, max drawdown (cumulative realized PnL in exit order, from 0).
"BETTER/WORSE in BOTH periods" flag (fixed before looking at results): group avg PnL/trade is on the
same side of the REST-of-trades avg in BOTH periods, with >= 50 trades per period AND a PF gap of at
least 0.15 vs the rest in both periods. A Welch t-stat (ALL) is shown for context; with this many
splits some will look good by chance - treat single flags with care.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 500)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

from dashboard.strategy import run_first_hour_momentum_backtest  # noqa: E402

SNAPSHOT = ROOT / "research" / "_mnq_1m_snapshot_first_hour_addon.parquet"
VIX_CSV = ROOT / "data_cache" / "vix_daily.csv"
VIX3M_CSV = ROOT / "data_cache" / "vix3m_daily.csv"
VAULT_START = pd.Timestamp("2019-01-01")
VAULT_END = pd.Timestamp("2024-01-01")  # exclusive
P1_START, P1_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
P2_START, P2_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")

BIG_MOVE = 0.10
MIN_N_PERIOD = 50
PF_GAP = 0.15


def hdr(t):
    print("\n" + "=" * 140 + f"\n{t}\n" + "=" * 140)


def assign_period(d):
    d = pd.Timestamp(d)
    if P1_START <= d <= P1_END:
        return "2019-2021"
    if P2_START <= d <= P2_END:
        return "2022-2023"
    return None


# ================================================================= LOAD + VAULT-TRUNCATE
hdr("DATA (VAULT RULE: snapshot and VIX files truncated to <= 2023-12-31 before any computation)")
raw = pd.read_parquet(SNAPSHOT)
df = raw[(raw.index >= VAULT_START) & (raw.index < VAULT_END)].copy()
del raw
print(f"MNQ 1m bars: {len(df):,}  {df.index.min()} -> {df.index.max()}")


def load_close(path):
    d = pd.read_csv(path)
    d["DATE"] = pd.to_datetime(d["DATE"], format="%m/%d/%Y")
    d = d[d["DATE"] < VAULT_END].sort_values("DATE").set_index("DATE")
    return d["CLOSE"].astype(float)


vix = load_close(VIX_CSV)
vix3m = load_close(VIX3M_CSV)
common = vix.index.intersection(vix3m.index)
vix_c, vix3m_c = vix.loc[common], vix3m.loc[common]
print(f"VIX rows (<=2023-12-31): {len(vix):,}   VIX3M rows: {len(vix3m):,}   common dates: {len(common):,} "
      f"({common.min().date()} -> {common.max().date()})")

# ================================================================= ENGINE (read-only)
hdr("FIRST HOUR MOMENTUM - dashboard engine, final default settings, read-only")
stats = run_first_hour_momentum_backtest(
    df, cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0,
    commission_per_contract=1.0, market_order=True,
    enable_long=True, enable_short=True, use_structural_stop=True, stop_pct=0.5,
    enable_add_on=True, add_stop_shared=False, add_stop_pct=0.5, use_30m_trail=True,
    max_r_pct=1.0, min_fh_pct=0.125)
tr = stats["_trades"].copy()
tr["EntryTime"] = pd.to_datetime(tr["EntryTime"])
tr["ExitTime"] = pd.to_datetime(tr["ExitTime"])
print(f"legs (trades): {len(tr):,}   net PnL: ${tr['PnL'].sum():,.2f}   "
      f"directions: {tr['Direction'].value_counts().to_dict()}   legs: {tr['Leg'].value_counts().to_dict()}")
assert tr["EntryTime"].min() >= VAULT_START and tr["EntryTime"].max() < VAULT_END

# ================================================================= MAP VIX (previous trading day only)
tr["day"] = tr["EntryTime"].dt.normalize()
common_arr = common.values  # sorted datetime64


def prev_common_pos(day):
    """index (in `common`) of the last common date strictly BEFORE `day`."""
    return int(np.searchsorted(common_arr, np.datetime64(day), side="left")) - 1


days = sorted(tr["day"].unique())
feat = {}
for d in days:
    p = prev_common_pos(d)
    assert p >= 1, f"no previous VIX data for {d}"
    P, PP = common[p], common[p - 1]
    assert P < d
    feat[d] = dict(prev_date=P, vix_prev=vix_c.loc[P], vix3m_prev=vix3m_c.loc[P],
                    vix_chg=vix_c.loc[P] / vix_c.loc[PP] - 1.0, ratio_prev=vix_c.loc[P] / vix3m_c.loc[P])
fdf = pd.DataFrame.from_dict(feat, orient="index")
tr = tr.join(fdf, on="day")
assert (tr["prev_date"] < tr["day"]).all(), "lookahead check failed"
print(f"trading days with trades: {len(days):,}; every trade mapped to a PREVIOUS-day VIX/VIX3M close "
      f"(asserted prev_date < trade day).")
print(f"ratio exactly 1.0 (ties, counted as 'normal'): {(fdf['ratio_prev'] == 1.0).sum()} days")
tr["period"] = tr["EntryTime"].map(assign_period)
tr["is_long"] = tr["Direction"].astype(str).str.upper().str.startswith("L")

# ================================================================= GROUP DEFINITIONS
q33, q67 = fdf["vix_prev"].quantile([1 / 3, 2 / 3])
print(f"VIX-level tercile cut points (by trading day, whole 2019-2023 sample): low <= {q33:.2f} < medium <= {q67:.2f} < high")
print(f"days per tercile: {(fdf['vix_prev'] <= q33).sum()} / {((fdf['vix_prev'] > q33) & (fdf['vix_prev'] <= q67)).sum()} / {(fdf['vix_prev'] > q67).sum()}")

tr["g_tercile"] = np.where(tr["vix_prev"] <= q33, "1 low", np.where(tr["vix_prev"] <= q67, "2 medium", "3 high"))
tr["g_fixed"] = np.select([tr["vix_prev"] < 15, tr["vix_prev"] < 20, tr["vix_prev"] < 25],
                          ["1 below 15", "2 15-20", "3 20-25"], "4 above 25")
tr["g_change"] = np.select([tr["vix_chg"] > BIG_MOVE, tr["vix_chg"] < -BIG_MOVE],
                           ["1 big rise (>+10%)", "3 big drop (<-10%)"], "2 normal")
tr["g_term"] = np.where(tr["ratio_prev"] > 1.0, "2 stress (VIX/VIX3M>1.0)", "1 normal (<=1.0)")


# ================================================================= METRICS
def stat_row(sub):
    if len(sub) == 0:
        return dict(trades=0, win=np.nan, pf=np.nan, net=0.0, avg=np.nan, maxdd=0.0)
    p = sub.sort_values("ExitTime")["PnL"].to_numpy(float)
    wins, losses = p[p > 0], p[p < 0]
    gl = -losses.sum() if len(losses) else 0.0
    pf = (wins.sum() / gl) if gl > 0 else np.inf
    eq = np.concatenate([[0.0], np.cumsum(p)])
    return dict(trades=len(p), win=(p > 0).mean() * 100, pf=pf, net=p.sum(), avg=p.mean(),
                maxdd=float((np.maximum.accumulate(eq) - eq).max()))


def welch_t(a, b):
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va, vb = a.var(ddof=1), b.var(ddof=1)
    den = np.sqrt(va / len(a) + vb / len(b))
    return (a.mean() - b.mean()) / den if den > 0 else np.nan


def table(col, data, title, base_all):
    hdr(title)
    rows, flags = [], []
    groups = sorted(data[col].unique())
    for g in groups:
        sub_g = data[data[col] == g]
        rest = data[data[col] != g]
        flag_info = {}
        for period in ["ALL", "2019-2021", "2022-2023"]:
            sg = sub_g if period == "ALL" else sub_g[sub_g["period"] == period]
            sr = rest if period == "ALL" else rest[rest["period"] == period]
            r = stat_row(sg)
            r_rest = stat_row(sr)
            rows.append(dict(group=g, period=period, **r))
            flag_info[period] = (r, r_rest)
        # BOTH-periods flag
        better = worse = True
        for period in ["2019-2021", "2022-2023"]:
            r, rr = flag_info[period]
            if r["trades"] < MIN_N_PERIOD or rr["trades"] < MIN_N_PERIOD:
                better = worse = False
                break
            if not (r["avg"] > rr["avg"] and r["pf"] >= rr["pf"] + PF_GAP):
                better = False
            if not (r["avg"] < rr["avg"] and r["pf"] <= rr["pf"] - PF_GAP):
                worse = False
        t_all = welch_t(sub_g["PnL"].to_numpy(float), rest["PnL"].to_numpy(float))
        flags.append(dict(group=g, flag="BETTER in both" if better else ("WORSE in both" if worse else "-"),
                           t_vs_rest_ALL=t_all))
    out = pd.DataFrame(rows)
    out.insert(0, "split", title.split(" - ")[0])
    print(out.drop(columns="split").to_string(index=False))
    fl = pd.DataFrame(flags)
    print("\n  flags (both-periods test; t = Welch t of group vs rest, ALL period):")
    print(fl.to_string(index=False))
    return out, fl


results = []
flag_results = []

# ALL TRADES baseline
hdr("ALL TRADES (reference)")
base_rows = []
for period in ["ALL", "2019-2021", "2022-2023"]:
    sub = tr if period == "ALL" else tr[tr["period"] == period]
    base_rows.append(dict(group="ALL TRADES", period=period, **stat_row(sub)))
print(pd.DataFrame(base_rows).to_string(index=False))
for side_name, mask in [("LONG", tr["is_long"]), ("SHORT", ~tr["is_long"])]:
    for period in ["ALL", "2019-2021", "2022-2023"]:
        sub = tr[mask] if period == "ALL" else tr[mask & (tr["period"] == period)]
        base_rows.append(dict(group=f"ALL {side_name}", period=period, **stat_row(sub)))
print(pd.DataFrame(base_rows[3:]).to_string(index=False))

splits = [("g_tercile", "3a-i VIX LEVEL - 3 equal-count groups"),
          ("g_fixed", "3a-ii VIX LEVEL - fixed bands"),
          ("g_change", "3b VIX CHANGE on the previous day"),
          ("g_term", "3c TERM STRUCTURE VIX/VIX3M")]
for col, title in splits:
    o, f = table(col, tr, title + " - ALL trades (long + short)", None)
    results.append(o.assign(side="ALL"))
    flag_results.append(f.assign(split=title, side="ALL"))

hdr("4. LONG and SHORT separately for 3a and 3c")
for side_name, mask in [("LONG", tr["is_long"]), ("SHORT", ~tr["is_long"])]:
    sub = tr[mask]
    for col, title in [("g_tercile", "3a-i VIX LEVEL terciles"), ("g_fixed", "3a-ii VIX LEVEL fixed bands"),
                       ("g_term", "3c TERM STRUCTURE")]:
        o, f = table(col, sub, f"{title} - {side_name} trades only", None)
        results.append(o.assign(side=side_name))
        flag_results.append(f.assign(split=title, side=side_name))

pd.concat(results).to_csv(ROOT / "research" / "fhm_vix_test_results.csv", index=False)
flags_all = pd.concat(flag_results)
flags_all.to_csv(ROOT / "research" / "fhm_vix_test_flags.csv", index=False)

hdr("ANSWER SUMMARY: groups flagged BETTER/WORSE in BOTH periods (>=50 trades each period, PF gap >= 0.15 vs rest)")
hit = flags_all[flags_all["flag"] != "-"]
print(hit.to_string(index=False) if len(hit) else "NONE - no VIX condition passes the both-periods test.")
print(f"\n(number of group tests run: {len(flags_all)} - expect a few flags by chance alone)")
print("\nDone (read-only; nothing in the dashboard or any strategy was touched).")
