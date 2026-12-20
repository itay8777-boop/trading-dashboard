"""
RESEARCH ONLY - run the built-in 'BB RSI Reversal' engine with the NEW DEFAULTS on the FROZEN snapshot (2019-2023, vault rule).
Defaults: ENTRY_MODE 2, ENTRY_VALID_BARS 3, STOP_MODE 1, EXIT_MODE 4, TP_POINTS 30, MAX_HOLD_MIN 0; costs commission 1.0/side,
slippage 2 ticks, multiplier 2, size 1. Prints the report numbers (no data from 2024 onward is loaded).
"""
import numpy as np
import pandas as pd

import bbr_study_lib as L  # noqa: E402  (asserts the vault)
from dashboard.strategy import run_bb_rsi_reversal_backtest  # noqa: E402

pd.set_option("display.width", 220)
KW = dict(cash=100000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True)


def stats(tr, label):
    pnl = tr["PnL"].to_numpy(float)
    win = pnl > 0
    gp, gl = pnl[win].sum(), -pnl[~win].sum()
    eq = np.cumsum(pnl)
    dd = (np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq).max()
    reasons = tr["ExitReason"].value_counts(normalize=True) * 100
    print(f"\n=== {label} ===")
    print(f"trades {len(tr)} | win rate {win.mean()*100:.2f}% | PF {gp/gl:.3f} | net PnL {pnl.sum():,.2f} | max DD (closed-trade) {dd:,.2f}")
    print(f"median stop distance {tr['StopDistPts'].median():.2f} pts (mean {tr['StopDistPts'].mean():.2f}, p10 {tr['StopDistPts'].quantile(.1):.2f}, p90 {tr['StopDistPts'].quantile(.9):.2f})")
    print("exit reasons %:", {k: round(v, 2) for k, v in reasons.items()})
    print(f"holding time: median {tr['HoldMin'].median():.0f} min, longest {tr['HoldMin'].max():.0f} min "
          f"({tr['HoldMin'].max()/60:.1f} h = {tr['HoldMin'].max()/1440:.2f} d); mean {tr['HoldMin'].mean():.0f} min")


st = run_bb_rsi_reversal_backtest(L.m1, **KW)   # every strategy input at its new default
tr = st["_trades"]
assert tr["ExitTime"].max() < L.VAULT_EXCL
stats(tr, "NEW DEFAULTS, 2019-2023 (whole frozen snapshot)")
y = pd.to_datetime(tr["EntryTime"]).dt.year
for name, mask in {"2019-2021": y <= 2021, "2022-2023": y >= 2022}.items():
    stats(tr[mask], f"NEW DEFAULTS, entries {name}")
print("\nlongest-held trades:")
print(tr.sort_values("HoldMin", ascending=False).head(3)[["EntryTime", "ExitTime", "HoldMin", "ExitReason", "PnL"]].to_string(index=False))
print("\nVAULT CHECK PASSED: max timestamp loaded =", L.t.max())
