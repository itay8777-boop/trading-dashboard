"""מחקר 4: הפילטרים בתוך המנוע (לא אחרי המעשה): שנה-שנה, 5m/15m, שורט בלבד, עלויות, Monte Carlo."""
import os, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from dashboard import lab
from dashboard.data import load_full_history
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
V2 = dict(TARGET_RR=1.5, RANGE_MINUTES=15, BUFFER_PTS=0, MIN_RANGE_PTS=40, MAX_RANGE_PTS=150, LAST_ENTRY_MIN=60, BE_R=1.0, TRAIL_R=1.5)
def run(df, mode="realistic", slip=2.0, comm=1.0, **ov):
    common = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=slip, commission_per_contract=comm, market_order=True, fill_mode=mode, exit_slippage_ticks=slip*1.5)
    o = lab.code_overrides(lab.ENGINES["orb"]["code"]); o.update(V2); o.update(ov); return lab.run_engine("orb", df, common, o)["_trades"]
def line(tr):
    if tr.empty: return "no trades"
    eq = tr.PnL.cumsum(); dd = float((eq - eq.cummax()).min()); a = tr[tr.EntryTime < "2024-01-01"].PnL; b = tr[tr.EntryTime >= "2024-01-01"].PnL; yrs = tr.groupby(pd.DatetimeIndex(tr.EntryTime).year).PnL.sum()
    return f"n {len(tr):>5} net {tr.PnL.sum():>8,.0f} PF {pf(tr.PnL):.2f} IS {pf(a):.2f} OOS {pf(b):.2f} | maxDD {dd:>7,.0f} net/DD {tr.PnL.sum()/-dd:4.1f} | +yrs {int((yrs>0).sum())}/{len(yrs)} | avg$ {tr.PnL.mean():.0f}"
d15 = load_full_history("MNQ", "15m", extended_hours=True); d5 = load_full_history("MNQ", "5m", extended_hours=True)
variants = {"v2": {}, "v2 + נגד אתמול": dict(PREV_DAY_MODE=1), "v2 + נפח>=3": dict(MIN_BRK_VOL=3.0), "v2 + נגד אתמול + נפח>=3": dict(PREV_DAY_MODE=1, MIN_BRK_VOL=3.0),
            "v2 + נגד אתמול + נפח>=3 + ATR<=0.36": dict(PREV_DAY_MODE=1, MIN_BRK_VOL=3.0, MIN_RANGE_PTS=0, MAX_RANGE_PTS=10000, MIN_RANGE_ATR=0.1, MAX_RANGE_ATR=0.36),
            "v2 + עם אתמול (ביקורת)": dict(PREV_DAY_MODE=2)}
print("=== 15m, לונג+שורט"); [print(f"  {k:40s}: {line(run(d15, **v))}") for k, v in variants.items()]
print("=== 15m, שורט בלבד"); [print(f"  {k:40s}: {line(run(d15, ALLOW_LONG=False, **v))}") for k, v in variants.items() if "ביקורת" not in k]
print("=== 5m, לונג+שורט"); [print(f"  {k:40s}: {line(run(d5, **v))}") for k, v in variants.items() if "ביקורת" not in k]
best = dict(PREV_DAY_MODE=1, MIN_BRK_VOL=3.0)
tr = run(d15, **best); yrs = tr.groupby(pd.DatetimeIndex(tr.EntryTime).year).PnL.agg(["size", "sum"]); yrs["pf"] = tr.groupby(pd.DatetimeIndex(tr.EntryTime).year).PnL.apply(pf)
print("\n=== v3 = v2 + נגד אתמול + נפח>=3 (15m) לפי שנה:"); print(yrs.round(2).to_string())
print("--- עלויות:"); [print(f"  slip {sl} comm {cm}: {line(run(d15, slip=float(sl), comm=cm, **best))}") for sl, cm in ((0, 1.0), (4, 1.0), (8, 1.5))]
print("--- מילוי גרוע:", line(run(d15, mode="worst", **best)))
rng = np.random.default_rng(5); p = tr.PnL.to_numpy(); dds = []; neg = 0
for _ in range(3000):
    smp = rng.choice(p, len(p), replace=True); c = smp.cumsum(); dds.append((c - np.maximum.accumulate(c)).min()); neg += smp.sum() < 0
print(f"--- Monte Carlo: median maxDD {np.median(dds):,.0f} | 95% worst {np.percentile(dds, 5):,.0f} | P(net<0) {neg/30:.1f}%")
print("--- שכנים (יציבות הסף של הנפח):"); [print(f"  MIN_BRK_VOL={v}: {line(run(d15, PREV_DAY_MODE=1, MIN_BRK_VOL=v))}") for v in (2.0, 2.5, 3.0, 3.5, 4.0)]
os._exit(0)
