"""מחקר 2: פילטרים מועמדים על ORB 15m v2, בודדים ובזוגות, עם IS/OOS, ירידה ושנים חיוביות."""
import os, itertools, numpy as np, pandas as pd
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
F = pd.read_csv("reports/research/orb15_v2_trade_features.csv")
F["entry_min"] = (F.entry_hour * 60).round()
filters = {
    "בסיס (ללא פילטר)": np.ones(len(F), bool),
    "נגד כיוון אתמול": ~F.with_prev_ret.astype(bool),
    "ADX14 > 25": F.adx14 > 25,
    "נפח פריצה > 3x ממוצע": F.brk_vol_ratio > 3,
    "טווח פתיחה <= 0.36 ATR יומי": F.or_vs_datr <= 0.36,
    "כניסה עד 10:29": F.entry_min < 630,
    "בלי יום שני": F.weekday != 0,
    "נר פריצה > 1.7 ATR": F.brk_bar_range_atr > 1.7,
    "מרחק מ-VWAP > 2.5 ATR": F.signed_dist_vwap > 2.5,
    "RSI < 35 או > 66": (F.rsi14 < 35) | (F.rsi14 > 66),
}
def row(mask, name):
    sub = F[mask]
    if len(sub) < 60: return None
    eq = sub.pnl.cumsum(); dd = float((eq - eq.cummax()).min()); yrs = sub.groupby("year").pnl.sum()
    return dict(filter=name, n=len(sub), net=round(sub.pnl.sum()), pf=round(pf(sub.pnl), 2), pf_IS=round(pf(sub.pnl[~sub.oos]), 2), pf_OOS=round(pf(sub.pnl[sub.oos]), 2),
                net_OOS=round(sub.pnl[sub.oos].sum()), maxDD=round(dd), ratio=round(sub.pnl.sum() / -dd, 1) if dd < 0 else np.nan, pos_yrs=f"{int((yrs>0).sum())}/{len(yrs)}", avg=round(sub.pnl.mean(), 1),
                short_pf=round(pf(sub.pnl[sub.side == "short"]), 2), long_pf=round(pf(sub.pnl[sub.side == "long"]), 2))
rows = [row(m, n) for n, m in filters.items()]
names = [n for n in filters if n != "בסיס (ללא פילטר)"]
for a, b in itertools.combinations(names, 2):
    r = row(filters[a] & filters[b], f"{a} + {b}")
    if r: rows.append(r)
for a, b, c in itertools.combinations(["נגד כיוון אתמול", "ADX14 > 25", "נפח פריצה > 3x ממוצע", "טווח פתיחה <= 0.36 ATR יומי", "כניסה עד 10:29"], 3):
    r = row(filters[a] & filters[b] & filters[c], f"{a} + {b} + {c}")
    if r: rows.append(r)
R = pd.DataFrame([r for r in rows if r]); R.to_csv("reports/research/orb15_v2_filters.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 70)
print("=== פילטרים בודדים:"); print(R[R["filter"].isin(filters.keys())].to_string(index=False))
good = R[(R.pf_IS > 1.25) & (R.pf_OOS > 1.25) & (R.n >= 250)].sort_values("ratio", ascending=False)
print("\n=== שילובים שמחזיקים בשני החצאים (PF > 1.25 בכל חצי, לפחות 250 עסקאות), לפי רווח/ירידה:"); print(good.head(15).to_string(index=False))
os._exit(0)
