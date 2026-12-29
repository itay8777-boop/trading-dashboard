"""מחקר 1: מאפיינים ברגע הכניסה של ORB 15m v2 -> איזה פילטרים משפרים ומחזיקים בשני חצאי התקופה."""
import os, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from dashboard import lab, strategy as S
from dashboard.data import load_full_history
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
V2 = dict(TARGET_RR=1.5, RANGE_MINUTES=15, BUFFER_PTS=0, MIN_RANGE_PTS=40, MAX_RANGE_PTS=150, LAST_ENTRY_MIN=60, BE_R=1.0, TRAIL_R=1.5)
COMMON = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True, fill_mode="realistic", exit_slippage_ticks=3.0)
df = load_full_history("MNQ", "15m", extended_hours=True)
o = lab.code_overrides(lab.ENGINES["orb"]["code"]); o.update(V2)
tr = lab.run_engine("orb", df, COMMON, o)["_trades"].copy()
pos = {t: i for i, t in enumerate(df.index)}
fi = np.array([pos[t] for t in tr.EntryTime]); si = fi - 1                      # בר האות = הבר שלפני המילוי
c, h, l, v, op = [df[k].to_numpy(float) for k in ("Close", "High", "Low", "Volume", "Open")]
# --- אינדיקטורים על 15 דקות (ידועים בסגירת בר האות)
rsi = S.rsi(c, 14) if hasattr(S, "rsi") else pd.Series(c).diff().pipe(lambda d: 100 - 100/(1 + d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean() / (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean())).to_numpy()
rsi = np.asarray(rsi, float)
atr15 = S._atr(h, l, c, 14)
ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy(); ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
vol_avg = pd.Series(v).rolling(20).mean().to_numpy()
vwap = S.session_vwap(df) if hasattr(S, "session_vwap") else np.full(len(c), np.nan)
# ADX(14) על 15 דקות
up = np.diff(h, prepend=h[0]); dn = -np.diff(l, prepend=l[0])
plus_dm = np.where((up > dn) & (up > 0), up, 0.0); minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
tr_ = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1))))
atr_w = pd.Series(tr_).ewm(alpha=1/14, adjust=False).mean().to_numpy()
pdi = 100 * pd.Series(plus_dm).ewm(alpha=1/14, adjust=False).mean().to_numpy() / atr_w
mdi = 100 * pd.Series(minus_dm).ewm(alpha=1/14, adjust=False).mean().to_numpy() / atr_w
dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi == 0, np.nan, pdi + mdi); adx = pd.Series(dx).ewm(alpha=1/14, adjust=False).mean().to_numpy()
bbw = (pd.Series(c).rolling(20).std() * 4 / pd.Series(c).rolling(20).mean()).to_numpy() * 100   # רוחב בולינגר באחוזים
# --- נתונים יומיים (ידועים בתחילת היום)
rg = S._daily_regime(df.index, c, h, l, 150, 10)
day = df.index.normalize(); d = df.groupby(day).agg(O=("Open","first"), H=("High","max"), L=("Low","min"), C=("Close","last"))
d["range"] = d.H - d.L; d["atr14"] = d["range"].rolling(14).mean(); d["prev_range_atr"] = (d["range"] / d["atr14"]).shift(1)
d["prev_ret"] = d.C.pct_change().shift(1) * 100; d["prev_close_loc"] = ((d.C - d.L) / (d.H - d.L)).shift(1)
rth_open = df[(df.index.hour == 9) & (df.index.minute == 30)].Open.groupby(day[(df.index.hour == 9) & (df.index.minute == 30)]).first()
rth_close = df[(df.index.hour == 15) & (df.index.minute == 45)].Close.groupby(day[(df.index.hour == 15) & (df.index.minute == 45)]).last()
gap = (rth_open / rth_close.shift(1) - 1) * 100
or_bar = df[(df.index.hour == 9) & (df.index.minute == 30)]; or_size = (or_bar.High - or_bar.Low).groupby(day[(df.index.hour == 9) & (df.index.minute == 30)]).first()
or_vol = or_bar.Volume.groupby(day[(df.index.hour == 9) & (df.index.minute == 30)]).first(); or_vol_avg = or_vol.rolling(20).mean().shift(1)
et = pd.DatetimeIndex(tr.EntryTime); dday = et.normalize()
F = pd.DataFrame({
    "side": np.where(tr.Size > 0, "long", "short"), "pnl": tr.PnL.to_numpy(), "year": et.year, "oos": et >= pd.Timestamp("2024-01-01"),
    "weekday": et.dayofweek, "entry_hour": et.hour + et.minute / 60,
    "gap_pct": gap.reindex(dday).to_numpy(), "or_vs_datr": (or_size.reindex(dday) / d.atr14.reindex(dday)).to_numpy(),
    "or_vol_ratio": (or_vol.reindex(dday) / or_vol_avg.reindex(dday)).to_numpy(),
    "prev_range_atr": d.prev_range_atr.reindex(dday).to_numpy(), "prev_ret_pct": d.prev_ret.reindex(dday).to_numpy(), "prev_close_loc": d.prev_close_loc.reindex(dday).to_numpy(),
    "regime": np.where(rg["bull"][fi], "bull", np.where(rg["bear"][fi], "bear", "neutral")),
    "rsi14": rsi[si], "adx14": adx[si], "bbw_pct": bbw[si], "brk_vol_ratio": v[si] / vol_avg[si],
    "dist_vwap_atr": (c[si] - vwap[si]) / atr15[si], "ema_trend": np.where(ema20[si] > ema50[si], "up", "down"),
    "brk_bar_range_atr": (h[si] - l[si]) / atr15[si], "month": et.month,
})
F["signed_dist_vwap"] = np.where(F.side == "long", F.dist_vwap_atr, -F.dist_vwap_atr)      # חיובי = פורץ בכיוון של הצד של VWAP
F["with_ema"] = np.where(F.side == "long", F.ema_trend == "up", F.ema_trend == "down")
F["with_prev_ret"] = np.where(F.side == "long", F.prev_ret_pct > 0, F.prev_ret_pct < 0)
F["gap_with"] = np.where(F.side == "long", F.gap_pct, -F.gap_pct)
F.to_csv("reports/research/orb15_v2_trade_features.csv", index=False)
print(f"trades {len(F)} | net {F.pnl.sum():,.0f} | PF {pf(F.pnl):.2f} | IS PF {pf(F.pnl[~F.oos]):.2f} OOS PF {pf(F.pnl[F.oos]):.2f}")
def table(col, bins=None, labels=None, q=None):
    x = F[col]
    if q: cat = pd.qcut(x, q, duplicates="drop")
    elif bins is not None: cat = pd.cut(x, bins, labels=labels)
    else: cat = x
    g = F.groupby(cat, observed=True)
    out = pd.DataFrame({"n": g.size(), "net": g.pnl.sum().round(0), "pf": g.pnl.apply(pf).round(2), "avg": g.pnl.mean().round(1),
                        "pf_IS": F[~F.oos].groupby(cat[~F.oos], observed=True).pnl.apply(pf).round(2), "pf_OOS": F[F.oos].groupby(cat[F.oos], observed=True).pnl.apply(pf).round(2)})
    print(f"\n--- {col}"); print(out.to_string())
pd.set_option("display.width", 200)
for col in ("side", "regime", "weekday", "ema_trend", "with_ema", "with_prev_ret"): table(col)
table("entry_hour", bins=[9.7, 10.0, 10.25, 10.5, 10.75], labels=["09:45", "10:00", "10:15", "10:30"])
for col in ("gap_with", "or_vs_datr", "or_vol_ratio", "prev_range_atr", "prev_close_loc", "rsi14", "adx14", "bbw_pct", "brk_vol_ratio", "signed_dist_vwap", "brk_bar_range_atr"): table(col, q=4)
table("month")
os._exit(0)
