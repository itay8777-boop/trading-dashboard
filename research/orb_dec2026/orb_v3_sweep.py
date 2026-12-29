"""מחקר 5: אחרי הפילטרים, האם האופטימום של שאר הפרמטרים זז? סריקה קטנה עם IS/OOS."""
import os, sys, itertools; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from dashboard import lab
from dashboard.data import load_full_history
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
COMMON = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True, fill_mode="realistic", exit_slippage_ticks=3.0)
V3 = dict(TARGET_RR=1.5, RANGE_MINUTES=15, BUFFER_PTS=0, MIN_RANGE_PTS=40, MAX_RANGE_PTS=150, LAST_ENTRY_MIN=60, BE_R=1.0, TRAIL_R=1.5, PREV_DAY_MODE=1, MIN_BRK_VOL=3.0)
df = load_full_history("MNQ", "15m", extended_hours=True)
rows = []
grid = dict(TARGET_RR=[1.0, 1.5, 2.0, 3.0], LAST_ENTRY_MIN=[45, 60, 90], MAX_RANGE_PTS=[150, 200, 300], TRAIL_R=[0, 1.5, 2.0], BE_R=[0, 1.0])
for combo in itertools.product(*grid.values()):
    o = lab.code_overrides(lab.ENGINES["orb"]["code"]); o.update(V3); o.update(dict(zip(grid, combo)))
    tr = lab.run_engine("orb", df, COMMON, o)["_trades"]
    if len(tr) < 100: continue
    eq = tr.PnL.cumsum(); dd = float((eq - eq.cummax()).min()); a = tr[tr.EntryTime < "2024-01-01"].PnL; b = tr[tr.EntryTime >= "2024-01-01"].PnL; yrs = tr.groupby(pd.DatetimeIndex(tr.EntryTime).year).PnL.sum()
    rows.append(dict(zip(grid, combo), n=len(tr), net=round(tr.PnL.sum()), pf=round(pf(tr.PnL), 2), pf_IS=round(pf(a), 2), pf_OOS=round(pf(b), 2), maxDD=round(dd), ratio=round(tr.PnL.sum()/-dd, 1), pos_yrs=int((yrs > 0).sum())))
R = pd.DataFrame(rows); R.to_csv("reports/research/orb_v3_sweep.csv", index=False); pd.set_option("display.width", 220)
print(f"{len(R)} combos | PF>1.3 in both halves: {((R.pf_IS>1.3)&(R.pf_OOS>1.3)).mean()*100:.0f}% | median PF {R.pf.median():.2f}")
for k in grid: print(f"  {k}: median ratio {R.groupby(k).ratio.median().round(1).to_dict()} | median PF_OOS {R.groupby(k).pf_OOS.median().round(2).to_dict()}")
print("--- top 10 by net/DD with PF_OOS>1.4 and 8 positive years:"); print(R[(R.pf_OOS > 1.4) & (R.pos_yrs == 8)].sort_values("ratio", ascending=False).head(10).to_string(index=False))
print("--- 30m with v3 filters:")
d30 = load_full_history("MNQ", "30m", extended_hours=True)
for pdm in (0, 1):
    o = lab.code_overrides(lab.ENGINES["orb"]["code"]); o.update(V3); o.update(dict(PREV_DAY_MODE=pdm, MIN_BRK_VOL=0)); tr = lab.run_engine("orb", d30, COMMON, o)["_trades"]
    a = tr[tr.EntryTime < "2024-01-01"].PnL; b = tr[tr.EntryTime >= "2024-01-01"].PnL; print(f"  prev_day_mode={pdm}: n {len(tr)} net {tr.PnL.sum():,.0f} PF {pf(tr.PnL):.2f} IS {pf(a):.2f} OOS {pf(b):.2f}")
os._exit(0)
