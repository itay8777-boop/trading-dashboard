"""מחקר 8: על העסקאות של v3, האם נשאר עוד משהו שמפריד טובות מרעות? (ADX, VWAP, RSI, שעה, יום)"""
import os, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
sys.argv = ["x"]
exec(open("reports/research/engine_features.py").read().split("pd.set_option(\"display.width\", 200)")[0])   # טוען את features()
pd.set_option("display.width", 200)
V3 = dict(TARGET_RR=1.5, RANGE_MINUTES=15, BUFFER_PTS=0, MIN_RANGE_PTS=40, MAX_RANGE_PTS=150, LAST_ENTRY_MIN=60, BE_R=1.0, TRAIL_R=1.5, PREV_DAY_MODE=1, MIN_BRK_VOL=3.0)
F = features("orb", "15m", V3)
print(f"v3: n {len(F)} PF {pf(F.pnl):.2f}")
def tab(col, q=None):
    cat = pd.qcut(F[col], q, duplicates="drop") if q else F[col]; g = F.groupby(cat, observed=True)
    print(f"-- {col}"); print(pd.DataFrame({"n": g.size(), "net": g.pnl.sum().round(0), "pf": g.pnl.apply(pf).round(2), "pf_IS": F[~F.oos].groupby(cat[~F.oos], observed=True).pnl.apply(pf).round(2), "pf_OOS": F[F.oos].groupby(cat[F.oos], observed=True).pnl.apply(pf).round(2)}).to_string())
for col in ("side", "regime", "weekday", "hour"): tab(col)
for col in ("adx14", "rsi14", "signed_vwap", "bar_range_atr", "prev_range_atr"): tab(col, 3)
os._exit(0)
