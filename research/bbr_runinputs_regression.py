"""
REGRESSION for the run-inputs/banner/details change: the OLD strategy module (backup) vs the NEW one on the FROZEN snapshot
(2019-2023, vault rule) and on the recent live window. NEAR_LOOKBACK=2: every column of the trade list must be IDENTICAL
(including the Details text). NEAR_LOOKBACK=5/10: every column identical EXCEPT DistBandATR / Details (the distance now comes from
the bar that satisfied NEAR). Also prints the new Details for the 2026-12-06 20:06 trade.
"""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
import dashboard  # noqa
backup = sorted(ROOT.glob("backups_bbr_runinputs_*"))[-1] / "strategy.py"
spec = importlib.util.spec_from_file_location("dashboard._strategy_old", backup)
old = importlib.util.module_from_spec(spec); sys.modules["dashboard._strategy_old"] = old; spec.loader.exec_module(old)
from dashboard import strategy as new  # noqa
import bbr_study_lib as L  # asserts the vault
KW = dict(cash=1e5, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True)
ok_all = True
def cmp(a, b, skip=()):
    cols = [c for c in a.columns if c not in skip]
    assert list(a.columns) == list(b.columns), "column set differs"
    return len(a) == len(b) and all(a[c].astype(str).reset_index(drop=True).equals(b[c].astype(str).reset_index(drop=True)) for c in cols)
for lb in (2, 5, 10):
    for em, ex in ((2, 4), (1, 2)):               # new defaults path and a legacy path
        kw = dict(KW, near_lookback=lb, entry_mode=em, exit_mode=ex, stop_mode=1 if ex == 4 else 2)
        a = old.run_bb_rsi_reversal_backtest(L.m1, **kw)["_trades"]
        b = new.run_bb_rsi_reversal_backtest(L.m1, **kw)["_trades"]
        same_all = cmp(a, b)
        same_ex = cmp(a, b, skip=("DistBandATR", "Details"))
        need = same_all if lb == 2 else same_ex
        ok_all &= need
        print(f"snapshot 2019-2023 near_lookback={lb} entry_mode={em} exit_mode={ex}: trades {len(a)}/{len(b)} | all columns identical: {same_all} | identical except DistBandATR/Details: {same_ex}  -> {'OK' if need else 'FAIL'}")
        if lb > 2 and em == 2:
            diff = (a["DistBandATR"].to_numpy() != b["DistBandATR"].to_numpy())
            print(f"     DistBandATR changed on {diff.sum()} of {len(a)} trades; new values <= NEAR_ATR(0.5) for all: {bool((b['DistBandATR'] <= 0.5 + 1e-9).all())}  (old: {(a['DistBandATR'] <= 0.5 + 1e-9).mean()*100:.1f}% satisfied)")
print("\nALL REGRESSION CHECKS OK:", ok_all)
assert ok_all and L.t.max() < L.VAULT_EXCL
# recent live window (2026 only) - the 20:06 example
df = pd.read_parquet(ROOT / "data_cache" / "MNQ_1m_ext.parquet", engine="pyarrow",
                     filters=[("Date", ">=", pd.Timestamp("2026-11-20")), ("Date", "<", pd.Timestamp("2026-12-08"))]).sort_index()
for lb in (2, 5):
    a = old.run_bb_rsi_reversal_backtest(df, **KW, near_lookback=lb)["_trades"]; b = new.run_bb_rsi_reversal_backtest(df, **KW, near_lookback=lb)["_trades"]
    print(f"live window near_lookback={lb}: trades {len(a)}/{len(b)}, identical except Details cols: {cmp(a, b, skip=('DistBandATR','Details'))}, all identical: {cmp(a, b)}")
t = b[pd.to_datetime(b["RevBarTime"]) == pd.Timestamp("2026-12-06 20:06")]
print("\nOLD details:", a[pd.to_datetime(a['RevBarTime']) == pd.Timestamp('2026-12-06 20:06')]["Details"].iloc[0])
print("NEW details:", t["Details"].iloc[0])
