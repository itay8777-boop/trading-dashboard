"""
RESEARCH ONLY - NEAR_LOOKBACK in {2, 5, 10} on the FROZEN snapshot (VAULT RULE: 2019-2023 only; the library reads the
snapshot with a Date < 2024-01-01 filter + hard assert; nothing from 2024 onward is loaded or printed).

CHECK 1 (unchanged at 2): the new bbr.signal_masks(near_lookback=2) is compared with an independent copy of the OLD formula
  (near = near_bar | near_bar[i-1]) over the whole snapshot - the masks must be identical.
PART A - AFTER-ENTRY STUDY (same method as bbr_after_entry_study.py): signals NEAR_ATR .5 / BODY_FRAC .75 / RSI<30 (bar or 3 before),
  NEAR_LOOKBACK L; validity rules of the library (21-bar lookback <= 30 min, no roll dates, warm-up). ENTRY B (user's rule: buy stop
  = reversal bar high + 1 tick, valid 3 bars, fills at max(open, trigger)) with STOP S1 = reversal bar low - 1 tick (R = entry - stop),
  and ENTRY A (close of the reversal bar) with the same stop for comparison. 60 minutes after entry, no exit. Per signal:
  MFE / MAE in ATR(14) of the reversal bar, +1R / +2R reached BEFORE the stop (same bar -> stop first; for entry B the fill bar's low
  also counts). RANDOM = random valid bars matched on (period, 15-minute time-of-day slot), 5 per signal, same entry type and stop rule.
PART B - EXIT TEST with the built-in strategy engine (dashboard.strategy.run_bb_rsi_reversal_backtest, all defaults = the user's rules:
  ENTRY_MODE 2 / ENTRY_VALID_BARS 3 / STOP_MODE 1 / EXIT_MODE 4 / TP_POINTS 30 / MAX_HOLD_MIN 0, one trade at a time), only NEAR_LOOKBACK
  varied. NET = commission 1.0 per side + 2 ticks slippage per side; GROSS = the same trades with zero commission and zero slippage.
"""
import numpy as np
import pandas as pd

import bbr_study_lib as L  # noqa: E402  (asserts the vault)
from bbr_study_lib import bbr  # noqa: E402
from dashboard.strategy import run_bb_rsi_reversal_backtest  # noqa: E402

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
RNG = np.random.default_rng(23)
LOOKBACKS = (2, 5, 10)
N, TICK, BIG = L.N, L.TICK, L.BIG
PER_NAMES = {0: "2019-2021", 1: "2022-2023"}


def masks_for(lb):
    return bbr.signal_masks(L.m1, L.ind, 0.5, 0.75, 30.0, 3, near_lookback=lb)


# ------------------------------------------------------------------------------------------------ CHECK 1
L.hdr("CHECK 1 - NEAR_LOOKBACK = 2 reproduces the old rule exactly (whole 2019-2023 snapshot)")
lo, lw, at = L.l, L.ind["lower"].to_numpy(), L.atr
with np.errstate(invalid="ignore"):
    nb = lo <= lw + 0.5 * at
old_near = nb | np.r_[False, nb[:-1]]
m2 = masks_for(2)
print("near mask identical:", bool((m2["near"] == old_near).all()), "| signal mask identical to old-formula signal:",
      bool((m2["signal"] == (old_near & m2["oversold"] & m2["candle"] & m2["drop"])).all()))
assert (m2["near"] == old_near).all()

# ------------------------------------------------------------------------------------------------ PART A
L.hdr("PART A - after-entry study (60 min after entry, no exit), entry B (buy stop high+1 tick, 3 bars) / entry A, stop = reversal low - 1 tick")


def outcomes(s_i, e, entry, stop, entry_b):
    hi, ok = L.window_hi(e, 60)
    keep = ok & (entry - stop > 0)
    s_i, e, entry, stop, hi = s_i[keep], e[keep], entry[keep], stop[keep], hi[keep]
    out = []
    ar = np.arange(60)[None, :]
    for s0 in range(0, len(e), 15000):
        sl = slice(s0, s0 + 15000)
        ee, en, st, hh = e[sl], entry[sl], stop[sl], hi[sl]
        cols = ee[:, None] + 1 + ar
        valid = cols <= hh[:, None]
        cc = np.minimum(cols, N - 1)
        Hm = np.where(valid, L.h[cc], np.nan)
        Lm = np.where(valid, L.l[cc], np.nan)
        mfe = np.maximum(np.nanmax(Hm, axis=1) - en, 0.0)
        mae = np.maximum(en - np.nanmin(Lm, axis=1), 0.0)
        sm = (Lm <= st[:, None]) & valid
        k_stop = np.where(sm.any(axis=1), sm.argmax(axis=1), BIG)
        if entry_b:
            k_stop = np.where(L.l[ee] <= st, -1, k_stop)
        R = en - st
        res = {"mfe": mfe, "mae": mae, "R": R, "stopped": k_stop < BIG}
        for mult in (1, 2):
            hit = (Hm >= (en + mult * R)[:, None]) & valid
            k = np.where(hit.any(axis=1), hit.argmax(axis=1), BIG + 1)
            res[f"r{mult}"] = k < k_stop                      # strictly before the stop bar (same bar -> stop first)
        out.append(pd.DataFrame(res))
    d = pd.concat(out, ignore_index=True)
    d.insert(0, "sig", s_i)
    d["mfe_atr"] = d["mfe"] / L.atr[d["sig"].to_numpy()]
    d["mae_atr"] = d["mae"] / L.atr[d["sig"].to_numpy()]
    return d


def summarize(d, scope, n_signal_bars=None):
    sel = np.ones(len(d), bool) if scope == "all" else (L.per[d["sig"].to_numpy()] == (0 if scope == PER_NAMES[0] else 1))
    x = d[sel]
    if len(x) == 0:
        return {"scope": scope, "n": 0}
    return {"scope": scope, "n": len(x),
            "MFE_ATR_med": x["mfe_atr"].median(), "MAE_ATR_med": x["mae_atr"].median(),
            "R_med_pts": x["R"].median(), "pct_+1R_before_stop": 100 * x["r1"].mean(),
            "pct_+2R_before_stop": 100 * x["r2"].mean(), "pct_stopped_60m": 100 * x["stopped"].mean()}


rowsA = []
sig_by_lb = {}
for lb in LOOKBACKS:
    sig = np.flatnonzero(masks_for(lb)["signal"] & L.base_valid)
    sig_by_lb[lb] = sig
    days = {"all": L.total_days, PER_NAMES[0]: L.days_per_period[0], PER_NAMES[1]: L.days_per_period[1]}
    for et in ("B", "A"):
        s_i, e, entry, _ = L.entries_for(sig, et)
        stop = L.l[s_i] - TICK
        d = outcomes(s_i, e, entry, stop, et == "B")
        # random bars matched on period + time of day, 5 per signal, same entry type / stop rule
        rb = L.random_matched(sig, RNG, ratio=5)
        rs, re_, ren, _ = L.entries_for(rb, et)
        dr = outcomes(rs, re_, ren, L.l[rs] - TICK, et == "B")
        for scope in ("all", PER_NAMES[0], PER_NAMES[1]):
            sg = sig if scope == "all" else sig[L.per[sig] == (0 if scope == PER_NAMES[0] else 1)]
            r = summarize(d, scope)
            rr = summarize(dr, scope)
            rowsA.append({"lookback": lb, "entry": et, "scope": scope, "signal_bars": len(sg),
                          "signal_bars_per_day": len(sg) / days[scope], **{k: v for k, v in r.items() if k != "scope"},
                          **{"rand_" + k: v for k, v in rr.items() if k not in ("scope",)}})
A = pd.DataFrame(rowsA)
A.to_csv(L.RES / "bbr_near_lookback_afterentry.csv", index=False)
COLA = ["lookback", "scope", "signal_bars", "signal_bars_per_day", "n", "MFE_ATR_med", "MAE_ATR_med", "R_med_pts",
        "pct_+1R_before_stop", "pct_+2R_before_stop", "pct_stopped_60m",
        "rand_n", "rand_MFE_ATR_med", "rand_MAE_ATR_med", "rand_pct_+1R_before_stop", "rand_pct_+2R_before_stop", "rand_pct_stopped_60m"]
for et, title in (("B", "ENTRY B (user's rule: buy stop above the reversal bar high within 3 bars)"), ("A", "ENTRY A (close of the reversal bar)")):
    L.hdr(f"PART A - {title} - stop reversal low - 1 tick")
    print(A[A["entry"] == et][COLA].to_string(index=False))

# ------------------------------------------------------------------------------------------------ PART B
L.hdr("PART B - exit test with the user's rules (built-in engine; only NEAR_LOOKBACK varies)")
COSTS = {"NET": dict(slippage_ticks=2.0, commission_per_contract=1.0), "GROSS": dict(slippage_ticks=0.0, commission_per_contract=0.0)}
rowsB, trades_net = [], {}
for lb in LOOKBACKS:
    res = {}
    for nm, cst in COSTS.items():
        st = run_bb_rsi_reversal_backtest(L.m1, cash=100000.0, size=1.0, multiplier=2.0, market_order=True,
                                          near_lookback=lb, **cst)
        res[nm] = st["_trades"]
    tn, tg = res["NET"], res["GROSS"]
    assert len(tn) == len(tg) and (tn["EntryTime"].to_numpy() == tg["EntryTime"].to_numpy()).all()
    trades_net[lb] = tn
    yr = pd.to_datetime(tn["EntryTime"]).dt.year.to_numpy()
    for scope, msk in (("all", np.ones(len(tn), bool)), (PER_NAMES[0], yr <= 2021), (PER_NAMES[1], yr >= 2022)):
        pn, pg = tn["PnL"].to_numpy(float)[msk], tg["PnL"].to_numpy(float)[msk]
        fn, fg = L.perf(pn), L.perf(pg)
        d = tn[msk]
        rowsB.append({"lookback": lb, "scope": scope, "trades": fn["trades"], "win%_net": fn["win%"], "win%_gross": fg["win%"],
                      "PF_net": fn["PF"], "PF_gross": fg["PF"], "net_pnl": fn["pnl"], "gross_pnl": fg["pnl"],
                      "maxDD_net": fn["maxDD"], "maxDD_gross": fg["maxDD"],
                      "med_stop_pts": d["StopDistPts"].median(), "target%": 100 * (d["ExitReason"] == "TARGET").mean(),
                      "stop%": 100 * (d["ExitReason"] == "STOP").mean(), "roll%": 100 * (d["ExitReason"] == "ROLL").mean(),
                      "med_hold_min": d["HoldMin"].median(), "max_hold_min": d["HoldMin"].max()})
B = pd.DataFrame(rowsB)
B.to_csv(L.RES / "bbr_near_lookback_exit_test.csv", index=False)
for scope in ("all", PER_NAMES[0], PER_NAMES[1]):
    print(f"\n[{scope}]")
    print(B[B["scope"] == scope].drop(columns="scope").to_string(index=False))

n2 = trades_net[2]
print("\nL=2 sanity vs the previously reported default run: trades", len(n2), "| net", round(float(n2['PnL'].sum()), 2),
      "(previous report: 4097 trades, -21,358.00)")
assert len(n2) == 4097 and abs(float(n2["PnL"].sum()) + 21358.0) < 1e-6
assert L.t.max() < L.VAULT_EXCL
print("\nVAULT CHECK PASSED: max timestamp loaded =", L.t.max())
