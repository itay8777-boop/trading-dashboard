"""מחקר 6: Walk-forward מתגלגל: בכל שנה בוחרים פרמטרים לפי השנתיים שלפניה ובודקים על השנה עצמה."""
import os, sys, itertools; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from dashboard import lab
from dashboard.data import load_full_history
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
COMMON = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True, fill_mode="realistic", exit_slippage_ticks=3.0)
BASE = dict(RANGE_MINUTES=15, BUFFER_PTS=0, MIN_RANGE_PTS=40, MAX_RANGE_PTS=150, BE_R=1.0, PREV_DAY_MODE=1)
grid = dict(TARGET_RR=[1.5, 2.0], MIN_BRK_VOL=[2.0, 3.0, 4.0], LAST_ENTRY_MIN=[45, 60], TRAIL_R=[1.5, 2.0])
df = load_full_history("MNQ", "15m", extended_hours=True)
cache = {}
def trades(ov):
    key = tuple(sorted(ov.items()))
    if key not in cache:
        o = lab.code_overrides(lab.ENGINES["orb"]["code"]); o.update(BASE); o.update(ov); cache[key] = lab.run_engine("orb", df, COMMON, o)["_trades"]
    return cache[key]
combos = [dict(zip(grid, c)) for c in itertools.product(*grid.values())]
all_tr = {i: trades(c) for i, c in enumerate(combos)}
out = []; oos_parts = []
for year in range(2021, 2027):
    fit_lo, fit_hi, test_lo, test_hi = f"{year-2}-01-01", f"{year}-01-01", f"{year}-01-01", f"{year+1}-01-01"
    best, best_score = None, -1e9
    for i, c in enumerate(combos):
        t = all_tr[i]; fit = t[(t.EntryTime >= fit_lo) & (t.EntryTime < fit_hi)]
        if len(fit) < 60: continue
        eq = fit.PnL.cumsum(); dd = float((eq - eq.cummax()).min()); score = fit.PnL.sum() / -dd if dd < 0 else fit.PnL.sum()
        if score > best_score: best, best_score = i, score
    t = all_tr[best]; test = t[(t.EntryTime >= test_lo) & (t.EntryTime < test_hi)]; oos_parts.append(test)
    out.append(dict(year=year, chosen=combos[best], n=len(test), net=round(test.PnL.sum()), pf=round(pf(test.PnL), 2)))
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80)
print(pd.DataFrame(out).to_string(index=False))
oos = pd.concat(oos_parts); eq = oos.PnL.cumsum(); dd = float((eq - eq.cummax()).min())
print(f"\nשרשור מחוץ למדגם 2021-2026: n {len(oos)} net {oos.PnL.sum():,.0f} PF {pf(oos.PnL):.2f} maxDD {dd:,.0f} net/DD {oos.PnL.sum()/-dd:.1f} | +yrs {sum(1 for r in out if r['net']>0)}/{len(out)}")
# להשוואה: v3 קבוע על אותן שנים
t = trades(dict(TARGET_RR=1.5, MIN_BRK_VOL=3.0, LAST_ENTRY_MIN=60, TRAIL_R=1.5)); same = t[t.EntryTime >= "2021-01-01"]; eq = same.PnL.cumsum(); dd = float((eq - eq.cummax()).min())
print(f"v3 קבוע על 2021-2026: n {len(same)} net {same.PnL.sum():,.0f} PF {pf(same.PnL):.2f} maxDD {dd:,.0f} net/DD {same.PnL.sum()/-dd:.1f}")
os._exit(0)
