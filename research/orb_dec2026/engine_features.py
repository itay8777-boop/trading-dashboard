"""מחקר 3: אותו ניתוח מאפיינים לכל מנוע: מה מסביר את הרווח/הפסד שלו, והאם פילטר מציל אותו."""
import os, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from dashboard import lab, strategy as S
from dashboard.data import load_full_history
pf = lambda x: (x[x>0].sum() / -x[x<0].sum()) if (x<0).any() else float("inf")
COMMON = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True, fill_mode="realistic", exit_slippage_ticks=3.0)
def features(key, tf, overrides=None):
    df = load_full_history("MNQ", tf, extended_hours=True)
    o = lab.code_overrides(lab.ENGINES[key]["code"]); o.update(overrides or {})
    tr = lab.run_engine(key, df, COMMON, o)["_trades"].copy()
    if tr.empty: return None
    pos = {t: i for i, t in enumerate(df.index)}; fi = np.array([pos[t] for t in tr.EntryTime]); si = np.maximum(fi - 1, 0)
    c, h, l, v = [df[k].to_numpy(float) for k in ("Close", "High", "Low", "Volume")]
    d = pd.Series(c).diff(); rsi = (100 - 100/(1 + d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean() / (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean())).to_numpy()
    atr = S._atr(h, l, c, 14); ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy(); ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
    vol_avg = pd.Series(v).rolling(20).mean().to_numpy(); vwap = S.session_vwap(df)
    up = np.diff(h, prepend=h[0]); dn = -np.diff(l, prepend=l[0]); pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    trr = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1)))); aw = pd.Series(trr).ewm(alpha=1/14, adjust=False).mean().to_numpy()
    pdi = 100 * pd.Series(pdm).ewm(alpha=1/14, adjust=False).mean().to_numpy() / aw; mdi = 100 * pd.Series(mdm).ewm(alpha=1/14, adjust=False).mean().to_numpy() / aw
    adx = pd.Series(100 * np.abs(pdi - mdi) / np.where(pdi + mdi == 0, np.nan, pdi + mdi)).ewm(alpha=1/14, adjust=False).mean().to_numpy()
    rg = S._daily_regime(df.index, c, h, l, 150, 10)
    day = df.index.normalize(); dd_ = df.groupby(day).agg(H=("High","max"), L=("Low","min"), C=("Close","last")); dd_["range"] = dd_.H - dd_.L; dd_["atr14"] = dd_["range"].rolling(14).mean()
    dd_["prev_ret"] = dd_.C.pct_change().shift(1) * 100; dd_["prev_range_atr"] = (dd_["range"] / dd_.atr14).shift(1)
    et = pd.DatetimeIndex(tr.EntryTime); dday = et.normalize()
    F = pd.DataFrame({"side": np.where(tr.Size > 0, "long", "short"), "pnl": tr.PnL.to_numpy(), "year": et.year, "oos": et >= pd.Timestamp("2024-01-01"), "weekday": et.dayofweek, "hour": et.hour,
                      "regime": np.where(rg["bull"][fi], "bull", np.where(rg["bear"][fi], "bear", "neutral")), "rsi14": rsi[si], "adx14": adx[si], "vol_ratio": v[si] / vol_avg[si],
                      "dist_vwap_atr": (c[si] - vwap[si]) / atr[si], "ema_up": ema20[si] > ema50[si], "prev_ret": dd_.prev_ret.reindex(dday).to_numpy(), "prev_range_atr": dd_.prev_range_atr.reindex(dday).to_numpy(),
                      "bar_range_atr": (h[si] - l[si]) / atr[si]})
    F["with_ema"] = np.where(F.side == "long", F.ema_up, ~F.ema_up); F["with_prev_ret"] = np.where(F.side == "long", F.prev_ret > 0, F.prev_ret < 0)
    F["with_regime"] = np.where(F.side == "long", F.regime == "bull", F.regime == "bear"); F["signed_vwap"] = np.where(F.side == "long", F.dist_vwap_atr, -F.dist_vwap_atr)
    F["rth"] = (F.hour >= 9) & (F.hour < 16)
    return F
def report(key, tf, overrides=None):
    F = features(key, tf, overrides)
    if F is None: print(f"\n##### {key} {tf}: no trades"); return
    print(f"\n##### {lab.ENGINES[key]['title']} ({key}) {tf}: n {len(F)} net {F.pnl.sum():,.0f} PF {pf(F.pnl):.2f} | IS {pf(F.pnl[~F.oos]):.2f} OOS {pf(F.pnl[F.oos]):.2f}")
    def tab(col, q=None):
        cat = pd.qcut(F[col], q, duplicates="drop") if q else F[col]; g = F.groupby(cat, observed=True)
        out = pd.DataFrame({"n": g.size(), "net": g.pnl.sum().round(0), "pf": g.pnl.apply(pf).round(2), "pf_IS": F[~F.oos].groupby(cat[~F.oos], observed=True).pnl.apply(pf).round(2), "pf_OOS": F[F.oos].groupby(cat[F.oos], observed=True).pnl.apply(pf).round(2)})
        print(f"-- {col}"); print(out.to_string())
    for col in ("side", "regime", "with_regime", "with_ema", "with_prev_ret", "rth", "weekday"): tab(col)
    for col in ("rsi14", "adx14", "vol_ratio", "signed_vwap", "prev_range_atr", "bar_range_atr"): tab(col, 4)
    F.to_csv(f"reports/research/features_{key}_{tf}.csv", index=False)
pd.set_option("display.width", 200)
for key, tf in (("vwap_revert", "5m"), ("fib_golden", "15m"), ("wyckoff", "15m"), ("hammer_rsi", "15m"), ("ma_pullback", "15m")):
    try: report(key, tf)
    except Exception as e: print(f"\n##### {key} {tf}: ERROR {e}")
os._exit(0)
