"""
RESEARCH ONLY - read-only. STEP 4: first exit test for the best 2 (group, entry) pairs of step 3.
FROZEN snapshot, VAULT RULE: 2019-2023 only (see research/bbr_study_lib.py). No strategy is built or tuned.

SELECTION (pre-registered in research/bbr_prior_drop_study.py BEFORE any result was seen, applied mechanically
here to research/bbr_prior_drop_results.csv): eligible = >= 100 signals in BOTH periods; score = the minimum over
(stops S2,S3 x periods) of [%reaching +2R before the stop (group) - same for matched RANDOM]; top 2 scores.

TRADES: long only, one trade at a time (a signal that occurs at/before the previous trade's exit bar is skipped).
  Entry A = close of the reversal bar; entry B = buy stop 1 tick above the reversal bar's high valid 3 bars.
  Stops: S2 = lowest low of the last 10 bars - 1 tick;  S3 = lowest low of the last 10 bars - 0.5 x ATR(14).
  Exits (each separately, the stop always active; same bar stop+target -> STOP wins; a bar gapping below the stop
  fills at its open; targets fill at the target level):
    SMA = target is the SMA(21) middle band, recomputed each bar (level = SMA after the previous bar, causal),
          max hold 60 minutes then exit at that bar's close. A signal whose entry is already at/above the SMA has
          no target and is skipped.
    2R  = target entry + 2R (R = entry - stop), max hold 60 minutes then exit at that bar's close.
    T30 = time exit at the close of the last bar within 30 minutes of entry.
  (The 60-minute cap on SMA/2R is a choice made here because no maximum hold was specified; it matches the
  horizon of the step-3 study. The cap exit is counted as a normal exit.)
COSTS: commission 1.0 per side + slippage 2 ticks (0.5 pt) applied adversely to the entry AND to every exit (stop,
  target, time); MNQ multiplier $2/pt. GROSS = no costs, NET = with costs. Max drawdown = peak-to-trough of the
  cumulative closed-trade equity in $, within each scope.
BASELINE: RANDOM entries at the same times of day (matched on period + 15-minute slot, one random bar per signal),
  same entry mechanic, stop distance = the signals' distance in ATR units (sampled with replacement from the
  signals' R/ATR of the same period), same exits, one trade at a time. 5 independent draws; numbers are the mean.
PRE-SET PASS TEST (a combination passes only if, in BOTH periods): >= 100 trades, net PnL > 0, net PF >= 1.15,
  and net PF >= random-baseline net PF + 0.15 ("clearly above").
"""
import numpy as np
import pandas as pd

import bbr_study_lib as L  # noqa: E402
from bbr_study_lib import bbr  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
RNG = np.random.default_rng(31)
N_DRAWS = 5
MIN_TRADES, MIN_PF, PF_MARGIN = 100, 1.15, 0.15

# ------------------------------------------------------------------------------------------ selection (pre-registered)
L.hdr("SELECTION of the best 2 groups (pre-registered rule, applied to research/bbr_prior_drop_results.csv)")
res = pd.read_csv(L.RES / "bbr_prior_drop_results.csv")
cand = []
for (g, et), d in res[res["kind"] == "BBR"].groupby(["group", "entry"]):
    ok_n = True
    edges = []
    nmin = BIG = 10 ** 9
    for sn in ("S2", "S3"):
        for sc in L.PERIODS:
            b = d[(d["stop"] == sn) & (d["scope"] == sc)]
            r = res[(res["kind"] == "RANDOM") & (res["group"] == g) & (res["entry"] == et)
                    & (res["stop"] == sn) & (res["scope"] == sc)]
            if b.empty or r.empty:
                ok_n = False
                continue
            nmin = min(nmin, int(b["n"].iloc[0]))
            edges.append(float(b["pct_+2R"].iloc[0] - r["pct_+2R"].iloc[0]))
    eligible = ok_n and nmin >= MIN_TRADES and len(edges) == 4
    cand.append({"group": g, "entry": et, "eligible": eligible, "min_signals_in_a_period": nmin if nmin < BIG else 0,
                 "score(min edge in +2R pct-pts)": min(edges) if edges else np.nan,
                 **{f"edge_{sn}_{sc}": e for (sn, sc), e in zip([(a, b) for a in ("S2", "S3") for b in L.PERIODS], edges)}})
cand = pd.DataFrame(cand).sort_values(["eligible", "score(min edge in +2R pct-pts)", "min_signals_in_a_period"],
                                      ascending=[False, False, False])
print(cand.to_string(index=False))
best = cand[cand["eligible"]].head(2)[["group", "entry"]].to_records(index=False).tolist()
print("\nSELECTED (group, entry):", best)

GROUP_DEFS = {"BASE": (0, 0.0)}
GROUP_DEFS.update({f"D{b}x{a}": (b, float(a)) for b in (10, 20) for a in (4, 6, 8)})


def group_signals(name):
    b, a = GROUP_DEFS[name]
    mk = bbr.signal_masks(L.m1, L.ind, 0.5, 0.75, 30.0, 3, drop_bars=b, drop_atr=a if a else bbr.DEFAULT_DROP_ATR)
    return np.flatnonzero(mk["signal"] & L.base_valid)


def trades_for(sig_bars, entry_type, stop_fn, exit_kind):
    s_i, e, entry, _ = L.entries_for(sig_bars, entry_type)
    stop = stop_fn(s_i, e, entry)
    tr = L.simulate_trades(s_i, e, entry, stop, entry_b=(entry_type == "B"), exit_kind=exit_kind)
    tr = L.one_at_a_time(tr)
    gross, net = L.pnl_columns(tr)
    tr["gross"], tr["net"] = gross, net
    tr["period"] = L.per[tr["sig"].to_numpy()]
    return tr


def metrics(tr):
    out = {}
    for scope, mask in (("all", np.ones(len(tr), bool)), (L.PERIODS[0], tr["period"].to_numpy() == 0),
                        (L.PERIODS[1], tr["period"].to_numpy() == 1)):
        d = tr[mask]
        pg, pn = L.perf(d["gross"].to_numpy()), L.perf(d["net"].to_numpy())
        out[scope] = {"trades": pg["trades"], "win%_net": pn["win%"], "PF_gross": pg["PF"], "PF_net": pn["PF"],
                      "gross_pnl": pg["pnl"], "net_pnl": pn["pnl"], "maxDD_net": pn["maxDD"],
                      "exit_stop%": 100 * (d["kind"] == "stop").mean() if len(d) else np.nan,
                      "exit_target%": 100 * (d["kind"] == "target").mean() if len(d) else np.nan,
                      "exit_time%": 100 * (d["kind"] == "time").mean() if len(d) else np.nan}
    return out


rows, verdicts = [], []
for gname, et in best:
    sig = group_signals(gname)
    for sn in ("S2", "S3"):
        sf = (lambda s_, e_, en_, sn=sn: L.stop_price(s_, sn))
        # signals' stop distance in ATR (for the random baseline)
        s_i, e, entry, _ = L.entries_for(sig, et)
        rho_all = (entry - L.stop_price(s_i, sn)) / L.atr[s_i]
        rho_by_period = {p: rho_all[L.per[s_i] == p] for p in (0, 1)}
        for ek in ("SMA", "2R", "T30"):
            tr = trades_for(sig, et, sf, ek)
            m = metrics(tr)
            # random baseline, N_DRAWS draws
            draws = []
            for _ in range(N_DRAWS):
                rb = L.random_matched(sig, RNG, ratio=1)
                rb = rb[np.isin(L.per[rb], [0, 1])]
                rho_r = np.array([RNG.choice(rho_by_period[p]) if len(rho_by_period[p]) else np.nan for p in L.per[rb]])
                rho_map = dict(zip(rb.tolist(), rho_r.tolist()))
                rf = (lambda s_, e_, en_, rm=rho_map: en_ - np.array([rm[int(x)] for x in s_]) * L.atr[s_])
                draws.append(metrics(trades_for(rb, et, rf, ek)))
            for scope in ("all", *L.PERIODS):
                base = {k: np.nanmean([dd[scope][k] for dd in draws]) for k in draws[0][scope]}
                rows.append({"group": gname, "entry": et, "stop": sn, "exit": ek, "scope": scope,
                             **{f"sig_{k}": v for k, v in m[scope].items()},
                             **{f"rand_{k}": v for k, v in base.items()}})
            # pre-set pass test
            ok, why = True, []
            for sc in L.PERIODS:
                s = m[sc]
                rnd_pf = np.nanmean([dd[sc]["PF_net"] for dd in draws])
                if s["trades"] < MIN_TRADES: ok = False; why.append(f"{sc}: trades {s['trades']}<{MIN_TRADES}")
                if not s["net_pnl"] > 0: ok = False; why.append(f"{sc}: net PnL {s['net_pnl']:.0f}<=0")
                if not s["PF_net"] >= MIN_PF: ok = False; why.append(f"{sc}: net PF {s['PF_net']:.2f}<{MIN_PF}")
                if not s["PF_net"] >= rnd_pf + PF_MARGIN: ok = False; why.append(f"{sc}: PF {s['PF_net']:.2f} not >= random {rnd_pf:.2f}+{PF_MARGIN}")
            verdicts.append({"group": gname, "entry": et, "stop": sn, "exit": ek, "PASS": ok, "why_not": "; ".join(why)})

R = pd.DataFrame(rows)
R.to_csv(L.RES / "bbr_exit_test_results.csv", index=False)
V = pd.DataFrame(verdicts)
V.to_csv(L.RES / "bbr_exit_test_verdicts.csv", index=False)

COLS = ["group", "entry", "stop", "exit", "sig_trades", "sig_win%_net", "sig_PF_gross", "sig_PF_net", "sig_gross_pnl",
        "sig_net_pnl", "sig_maxDD_net", "sig_exit_stop%", "sig_exit_target%", "sig_exit_time%",
        "rand_trades", "rand_win%_net", "rand_PF_net", "rand_net_pnl"]
for scope in ("all", *L.PERIODS):
    L.hdr(f"RESULTS [{scope}]  (signal vs random baseline mean of {N_DRAWS} draws; costs: 1.0/side + 2 ticks slippage)")
    print(R[R["scope"] == scope][COLS].to_string(index=False))
L.hdr("PRE-SET PASS TEST (BOTH periods: >=100 trades, net PnL>0, net PF>=1.15, net PF >= random + 0.15)")
print(V.to_string(index=False))
print(f"\nPASSING combinations: {int(V['PASS'].sum())} of {len(V)}")
assert L.t.max() < L.VAULT_EXCL
print("\nVAULT CHECK PASSED: no data from 2024-01-01 onward was loaded or used.")
