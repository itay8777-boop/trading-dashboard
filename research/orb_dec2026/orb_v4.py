"""מחקר 9: v4 = v3 + יעד 2R + כניסה עד 45 דק' + סטופ נגרר 2R, ופילטר מרחק מ-VWAP בתוך המנוע."""
import os, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from dashboard import lab
from dashboard.data import load_full_history
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
def run(df, mode="realistic", slip=2.0, comm=1.0, **ov):
    common = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=slip, commission_per_contract=comm, market_order=True, fill_mode=mode, exit_slippage_ticks=slip*1.5)
    o = lab.code_overrides(lab.ENGINES["orb"]["code"]); o.update(ov); return lab.run_engine("orb", df, common, o)["_trades"]
def line(tr):
    eq = tr.PnL.cumsum(); dd = float((eq - eq.cummax()).min()); a = tr[tr.EntryTime < "2024-01-01"].PnL; b = tr[tr.EntryTime >= "2024-01-01"].PnL; yrs = tr.groupby(pd.DatetimeIndex(tr.EntryTime).year).PnL.sum()
    return f"n {len(tr):>4} net {tr.PnL.sum():>8,.0f} PF {pf(tr.PnL):.2f} IS {pf(a):.2f} OOS {pf(b):.2f} | maxDD {dd:>7,.0f} net/DD {tr.PnL.sum()/-dd:4.1f} | +yrs {int((yrs>0).sum())}/{len(yrs)} | avg$ {tr.PnL.mean():.0f} | worst yr {yrs.min():,.0f}"
d15 = load_full_history("MNQ", "15m", extended_hours=True)
V3 = dict(TARGET_RR=1.5, RANGE_MINUTES=15, BUFFER_PTS=0, MIN_RANGE_PTS=40, MAX_RANGE_PTS=150, LAST_ENTRY_MIN=60, BE_R=1.0, TRAIL_R=1.5, PREV_DAY_MODE=1, MIN_BRK_VOL=3.0)
V4 = dict(V3, TARGET_RR=2.0, LAST_ENTRY_MIN=45, TRAIL_R=2.0)
print("v3                 :", line(run(d15, **V3)))
print("v4                 :", line(run(d15, **V4)))
for thr in (1.0, 1.5, 2.0, 2.5):
    print(f"v4 + VWAP >= {thr} ATR :", line(run(d15, **V4, MIN_VWAP_DIST_ATR=thr)))
print("--- v4 שורט בלבד   :", line(run(d15, **V4, ALLOW_LONG=False)))
print("--- v4 לונג בלבד   :", line(run(d15, **V4, ALLOW_SHORT=False)))
tr = run(d15, **V4); yrs = tr.groupby(pd.DatetimeIndex(tr.EntryTime).year).PnL.agg(["size", "sum"]); yrs["pf"] = tr.groupby(pd.DatetimeIndex(tr.EntryTime).year).PnL.apply(pf)
print("\n=== v4 לפי שנה:"); print(yrs.round(2).to_string())
print("--- עלויות:"); [print(f"  slip {sl} comm {cm}: {line(run(d15, slip=float(sl), comm=cm, **V4))}") for sl, cm in ((0, 1.0), (4, 1.0), (8, 1.5))]
print("--- מילוי גרוע:", line(run(d15, mode="worst", **V4)))
rng = np.random.default_rng(9); p = tr.PnL.to_numpy(); dds = []; neg = 0
for _ in range(3000):
    smp = rng.choice(p, len(p), replace=True); c = smp.cumsum(); dds.append((c - np.maximum.accumulate(c)).min()); neg += smp.sum() < 0
print(f"--- Monte Carlo v4: median maxDD {np.median(dds):,.0f} | 95% worst {np.percentile(dds, 5):,.0f} | P(net<0) {neg/30:.1f}%")
ex = np.where(np.isclose(tr.ExitPrice, tr.TP, atol=0.6), "tp", np.where(tr.PnL < 0, "stop/trail loss", "trail/time profit")); print("--- exits:", pd.Series(ex).value_counts().to_dict(), "| win%", round((tr.PnL > 0).mean()*100))
print("--- 5m with v4 (vol filter off, prev-day on):", line(run(load_full_history("MNQ", "5m", extended_hours=True), **dict(V4, MIN_BRK_VOL=0))))
os._exit(0)
