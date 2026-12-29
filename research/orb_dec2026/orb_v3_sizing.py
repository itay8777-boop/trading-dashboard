"""מחקר 7: גודל פוזיציה: חוזה קבוע מול סיכון קבוע בדולרים לעסקה (חוזים לפי מרחק הסטופ)."""
import os, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from dashboard import lab
from dashboard.data import load_full_history
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
COMMON = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True, fill_mode="realistic", exit_slippage_ticks=3.0)
V3 = dict(TARGET_RR=1.5, RANGE_MINUTES=15, BUFFER_PTS=0, MIN_RANGE_PTS=40, MAX_RANGE_PTS=150, LAST_ENTRY_MIN=60, BE_R=1.0, TRAIL_R=1.5, PREV_DAY_MODE=1, MIN_BRK_VOL=3.0)
df = load_full_history("MNQ", "15m", extended_hours=True)
o = lab.code_overrides(lab.ENGINES["orb"]["code"]); o.update(V3); tr = lab.run_engine("orb", df, COMMON, o)["_trades"].copy()
risk_pts = (tr.EntryPrice - tr.SL).abs(); risk_usd = risk_pts * 2.0 + 2.0 * 1.0 * 2   # סיכון לחוזה: מרחק סטופ x 2$ + עמלות + סליפג' משוער
def stats(pnl, label):
    eq = pnl.cumsum(); dd = float((eq - eq.cummax()).min()); yrs = pnl.groupby(pd.DatetimeIndex(tr.EntryTime).year).sum()
    print(f"  {label:34s}: net {pnl.sum():>9,.0f} | maxDD {dd:>8,.0f} | net/DD {pnl.sum()/-dd:5.1f} | worst yr {yrs.min():>7,.0f} | avg contracts {getattr(pnl, 'contracts', 1):.2f}")
print("=== v3, 15m. סיכון לעסקה (קבוע) מול חוזה אחד קבוע, מנורמל לאותו סיכון ממוצע")
one = tr.PnL; stats(one, "חוזה אחד קבוע")
for risk in (100, 150, 200):
    k = np.maximum(1, np.floor(risk / risk_usd)); pnl = tr.PnL * k; pnl.contracts = float(k.mean())
    stats(pnl, f"סיכון קבוע {risk}$ לעסקה (חוזים שלמים)")
# השוואה הוגנת: מנרמלים כך שהממוצע של החוזים = 1
k = (1 / risk_usd); k = k / k.mean(); pnl = tr.PnL * k; pnl.contracts = 1.0; stats(pnl, "סיכון קבוע, מנורמל לממוצע חוזה 1")
print("\n--- התפלגות מרחק הסטופ (נק'):", risk_pts.describe()[["min", "25%", "50%", "75%", "max"]].round(1).to_dict())
os._exit(0)
