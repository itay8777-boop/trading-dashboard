"""
RESEARCH ONLY - read-only. STEP 3: after-entry study of "BB RSI Reversal" with the optional PRIOR_DROP condition.
No exits are chosen here. FROZEN snapshot, VAULT RULE: 2019-2023 only (see research/bbr_study_lib.py).

Method = research/bbr_after_entry_study.py: 60 minutes after entry, NO exit, entry A (close of the reversal bar)
and entry B (buy stop 1 tick above the reversal bar's high, valid for the next 3 bars).
STOPS: S2 = lowest low of the last 10 bars - 1 tick;  S3 = lowest low of the last 10 bars - 0.5 x ATR.
GROUPS (default BBR settings NEAR_ATR 0.5, BODY_FRAC 0.75, RSI<30 on the bar or the 3 bars before):
  BASE = no PRIOR_DROP;  D<bars>x<atr> = BASE + PRIOR_DROP with DROP_BARS in {10, 20} x DROP_ATR in {4, 6, 8}.
  Each group is compared with RANDOM 1-minute bars matched on (period, 15-minute time-of-day slot), 5 per signal,
  with the same entry type and the same stop formulas computed from the random bar.
REPORTED PER GROUP: signals per day; MFE / MAE in ATR (median, ATR of the signal bar); % reaching the SMA(21)
  before the stop (CAUSAL: the level at bar j is the SMA after bar j-1; not comparable for random bars, which often
  start at/above the SMA); % reaching +1R and +2R before the stop; % stopped within 60 minutes. Splits: 2019-2021
  vs 2022-2023, and the session of the reversal bar (Asia 18:00-03:00 / Europe 03:00-09:30 / US 09:30-16:00).
  Conservative fill rule: stop and target in the same bar -> the stop counts first.

PRE-REGISTERED SELECTION RULE FOR STEP 4 ("the best 2 groups" - fixed BEFORE any result was seen):
  Candidates = every (BBR group incl. BASE, entry A/B) pair. For each pair and each stop (S2, S3) and each period:
      edge = %reaching +2R before the stop (group) - %reaching +2R before the stop (matched RANDOM).
  A pair is eligible only if it has >= 100 signals in BOTH periods (for that entry, after the window filter).
  score = the MINIMUM of edge over (2 stops x 2 periods) (worst case). The 2 eligible pairs with the highest score
  are tested in step 4 (tie-break: more signals in the smaller period). research/bbr_exit_test.py applies this rule
  mechanically to research/bbr_prior_drop_results.csv.
"""
import numpy as np
import pandas as pd

import bbr_study_lib as L  # noqa: E402  (same folder)
from bbr_study_lib import bbr  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 800)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
RNG = np.random.default_rng(23)
RAND_RATIO = 5

L.hdr("DATA (frozen snapshot, vault: index < 2024-01-01 only)")
print(f"1m bars: {L.N:,}  {L.t.min()} -> {L.t.max()};  valid bars: {L.base_valid.sum():,};  trading days per year: "
      f"{L.days_per_year.to_dict()} (total {L.total_days})")

GROUP_DEFS = [("BASE", 0, 0.0)] + [(f"D{b}x{a}", b, float(a)) for b in (10, 20) for a in (4, 6, 8)]
groups = {}
for name, b, a in GROUP_DEFS:
    mk = bbr.signal_masks(L.m1, L.ind, near_atr=0.5, body_frac=0.75, rsi_level=30.0, rsi_window=3,
                          drop_bars=b, drop_atr=a if a else bbr.DEFAULT_DROP_ATR)
    groups[name] = np.flatnonzero(mk["signal"] & L.base_valid)
print(pd.DataFrame({"group": list(groups), "signals": [len(v) for v in groups.values()],
                    "per_day": [len(v) / L.total_days for v in groups.values()],
                    "% of BASE": [100 * len(v) / len(groups["BASE"]) for v in groups.values()]}).to_string(index=False))

SCOPES = {"all": lambda s: np.ones(len(s), bool), "2019-2021": lambda s: L.per[s] == 0,
          "2022-2023": lambda s: L.per[s] == 1,
          "Asia": lambda s: L.SESSIONS["Asia"][s], "Europe": lambda s: L.SESSIONS["Europe"][s],
          "US": lambda s: L.SESSIONS["US"][s]}
DAYS = {"all": L.total_days, "2019-2021": L.days_per_period[0], "2022-2023": L.days_per_period[1],
        "Asia": L.total_days, "Europe": L.total_days, "US": L.total_days}


def summarize(out, scope, n_days_scope=None):
    d = out[SCOPES[scope](out["sig"].to_numpy())]
    r = {"scope": scope, "n": len(d)}
    if len(d) == 0:
        return r
    r["per_day"] = len(d) / DAYS[scope]
    r["MFE_ATR_med"] = d["mfe_atr"].median()
    r["MAE_ATR_med"] = d["mae_atr"].median()
    r["MFE_R_med"] = d["mfe_R"].median()
    r["MAE_R_med"] = d["mae_R"].median()
    r["R_med_pts"] = d["R"].median()
    r["pct_SMA21"] = 100 * d["sma_before_stop"].mean()
    r["pct_+1R"] = 100 * d["r1_before_stop"].mean()
    r["pct_+2R"] = 100 * d["r2_before_stop"].mean()
    r["pct_stopped_60m"] = 100 * d["stopped"].mean()
    return r


rows = []
L.hdr("RUNNING groups x entries A/B x stops S2/S3 (+ matched RANDOM for every group)")
for gname, sig in groups.items():
    rnd = L.random_matched(sig, RNG, RAND_RATIO)
    for kind, sigs in (("BBR", sig), ("RANDOM", rnd)):
        for et in ("A", "B"):
            s_i, e, entry, _ = L.entries_for(sigs, et)
            for sn in ("S2", "S3"):
                out, n_excl = L.path_outcomes(s_i, e, entry, L.stop_price(s_i, sn), entry_b=(et == "B"))
                for scope in SCOPES:
                    r = summarize(out, scope)
                    if r["n"] == 0 and scope != "all":
                        continue
                    r.update({"kind": kind, "group": gname, "entry": et, "stop": sn,
                              "signals_before_window_filter": len(s_i) if scope == "all" else np.nan,
                              "excluded": n_excl if scope == "all" else np.nan})
                    rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(L.RES / "bbr_prior_drop_results.csv", index=False)

COLS = ["group", "kind", "n", "per_day", "MFE_ATR_med", "MAE_ATR_med", "pct_SMA21", "pct_+1R", "pct_+2R", "pct_stopped_60m"]
for scope in SCOPES:
    for et in ("A", "B"):
        for sn in ("S2", "S3"):
            d = res[(res["scope"] == scope) & (res["entry"] == et) & (res["stop"] == sn)].copy()
            d["_o"] = d["group"].map({g: i for i, g in enumerate(groups)})
            d["_k"] = (d["kind"] == "RANDOM").astype(int)
            d = d.sort_values(["_o", "_k"])
            L.hdr(f"[{scope}]  ENTRY {et}  STOP {sn}   (BBR rows vs matched RANDOM rows; RANDOM n is 5x the signals)")
            print(d[COLS].to_string(index=False))

L.hdr("EXCLUSIONS (signals dropped for a gap > 10 min in the 60-minute window / incomplete window / stop not below entry)")
ex = res[(res["scope"] == "all") & (res["kind"] == "BBR")][["group", "entry", "stop", "signals_before_window_filter", "excluded"]]
print(ex.to_string(index=False))
assert L.t.max() < L.VAULT_EXCL
print("\nVAULT CHECK PASSED: no data from 2024-01-01 onward was loaded or used.")
