"""VWAP indicator - replica of TradingView's built-in VWAP (Pine v6).

מודול עצמאי, לא תלוי ב-strategy.py/app.py - compute_vwap() היא פונקציית החישוב
היחידה שמייצרת את הערכים (גם לציור על הגרף דרך /api/vwap ב-app.py, וגם זמינה
לכל אסטרטגיה עתידית שתרצה בדיוק את אותם ערכים, ללא כפילות-לוגיקה). לא נוגע ב-
self.vwap/session_vwap הקיימים ב-strategy.py (אלה ממשיכים לשרת בקטסטים קיימים
בדיוק כמו קודם) - זהו אינדיקטור-תצוגה נפרד, לפי הבקשה המפורשת "Indicator only".

עוגן-איפוס (CME, שעוני ET): הסשן מתחיל 18:00 ET, לא חצות - "יום-הסשן" של בר הוא
התאריך הקלנדרי שלו ועוד יום אחד אם השעה >=18 (כלומר Sunday 18:00 -> "Monday",
בדיוק כמוסכמת החוזים העתידיים). Week/Month/Quarter/Year/Decade/Century כולם
מקובצים לפי יום-הסשן הזה (לא לפי התאריך הגולמי של הבר) - כך שבר של יום ראשון
18:00 בתחילת ינואר שייך נכון לעוגן-החודש של ינואר גם אם ה-timestamp הגולמי שלו
עדיין בדצמבר.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import resample_ohlcv

SOURCES = ("open", "high", "low", "close", "hl2", "hlc3", "ohlc4", "hlcc4")
ANCHORS = ("Session", "Week", "Month", "Quarter", "Year", "Decade", "Century")
BAND_MODES = ("Standard Deviation", "Percentage")


def compute_source(df: pd.DataFrame, source: str) -> pd.Series:
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    if source == "open":
        return o
    if source == "high":
        return h
    if source == "low":
        return l
    if source == "close":
        return c
    if source == "hl2":
        return (h + l) / 2
    if source == "hlc3":
        return (h + l + c) / 3
    if source == "ohlc4":
        return (o + h + l + c) / 4
    if source == "hlcc4":
        return (h + l + 2 * c) / 4
    raise ValueError(f"unknown source: {source!r}")


def session_date_series(index: pd.DatetimeIndex) -> pd.Series:
    """יום-הסשן (CME, 18:00 ET) של כל בר - ראו הסבר במבוא לקובץ."""
    hour = index.hour.to_numpy()
    base_date = pd.Series(index, index=index).dt.normalize()
    return base_date + pd.to_timedelta(np.where(hour >= 18, 1, 0), unit="D")


def anchor_key(df: pd.DataFrame, anchor: str) -> pd.Series:
    """מפתח-קיבוץ ל-groupby.cumsum() - מתאפס (ערך חדש) בכל פעם שמתחיל עוגן חדש.
    הסוג (Timestamp/int) לא חשוב - רק hashable ושונה בכל עוגן חדש."""
    sess = session_date_series(df.index)
    if anchor == "Session":
        return sess
    if anchor == "Week":
        return sess.dt.to_period("W-SUN").dt.start_time  # שבוע שני-ראשון, איפוס ב-Sunday 18:00
    if anchor == "Month":
        return sess.dt.to_period("M").dt.start_time
    if anchor == "Quarter":
        return sess.dt.to_period("Q").dt.start_time
    if anchor == "Year":
        return sess.dt.to_period("Y").dt.start_time
    if anchor == "Decade":
        return sess.dt.year // 10 * 10
    if anchor == "Century":
        return sess.dt.year // 100 * 100
    raise ValueError(f"unknown anchor: {anchor!r}")


def _vwap_on(df: pd.DataFrame, *, anchor: str, source: str, band_mode: str,
             multipliers: tuple) -> pd.DataFrame:
    """מחשבת vwap+bands על df כמו שהוא (בלי resample) - משמש גם ישירות וגם
    אחרי resample_ohlcv לטיים-פריים מותאם-אישית."""
    src = compute_source(df, source)
    vol = df["Volume"].astype(float)
    key = anchor_key(df, anchor)

    cum_v = vol.groupby(key).cumsum()
    cum_pv = (src * vol).groupby(key).cumsum()
    vwap = cum_pv / cum_v.replace(0, np.nan)

    out = pd.DataFrame({"vwap": vwap, "group": key.astype(str)}, index=df.index)

    if band_mode == "Standard Deviation":
        # sqrt(cum(volume*source^2)/cum(volume) - vwap^2) - בדיוק ta.vwap(src, anchor, 1) ב-Pine.
        cum_pv2 = (src.pow(2) * vol).groupby(key).cumsum()
        mean_sq = cum_pv2 / cum_v.replace(0, np.nan)
        stdev = np.sqrt((mean_sq - vwap.pow(2)).clip(lower=0))
        for m in multipliers:
            out[f"upper_{m}"] = vwap + stdev * m
            out[f"lower_{m}"] = vwap - stdev * m
    elif band_mode == "Percentage":
        basis = vwap * 0.01  # multiplier 1.0 = 1%
        for m in multipliers:
            out[f"upper_{m}"] = vwap + basis * m
            out[f"lower_{m}"] = vwap - basis * m
    else:
        raise ValueError(f"unknown band_mode: {band_mode!r}")

    return out.bfill()  # אותה מוסכמה כמו session_vwap הקיים - ממלא את ה-NaN ההתחלתי בלבד


def compute_vwap(df: pd.DataFrame, *, anchor: str = "Session", source: str = "hlc3",
                  band_mode: str = "Standard Deviation",
                  multipliers: tuple = (1.0, 2.0, 3.0),
                  timeframe: str | None = None) -> pd.DataFrame:
    """VWAP + רצועות, מתאפס בכל עוגן - רפליקה של Pine v6 ta.vwap/Built-in VWAP.

    מחזירה DataFrame מאונדקס כמו df (או, אם timeframe ניתן ושונה מ-"chart"/1m,
    מחושב על ברים גסים יותר *סגורים* ואז ממופה חזרה לכל בר-בסיס - לא-repainting:
    בר-בסיס מקבל את ערך הבר הגס האחרון שכבר *נסגר* ממש (end_time <= זמן-הבר),
    לא את הבר הגס הנוכחי/עדיין-פתוח). עמודות: vwap, group (מפתח-העוגן, לזיהוי
    גבולות-עוגן לצורך שבירת הקו בצד הלקוח), upper_<m>/lower_<m> לכל multiplier.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["vwap", "group"], index=df.index if df is not None else None)

    if timeframe and timeframe != "chart" and timeframe != "1m":
        coarse = resample_ohlcv(df, timeframe)
        if coarse.empty:
            return pd.DataFrame(index=df.index, columns=["vwap", "group"])
        coarse_result = _vwap_on(coarse, anchor=anchor, source=source,
                                  band_mode=band_mode, multipliers=multipliers)
        # resample_ohlcv משתמש ב-label="left" - תחילת-הבר היא ה-index; בר נסגר
        # רק ב-index+rule. ממפים כל בר-בסיס לבר הגס האחרון שכבר נסגר ממש בזמנו
        # (merge_asof על end_time של הברים הגסים, לא על תחילתם) - כדי שלא
        # "יקדים" את עצמו (repainting) על הבר הגס שעדיין לא נגמר.
        # allow_exact_matches=True (לא False): בר גס שנסגר *בדיוק* ברגע תחילת
        # בר-הבסיס הנוכחי (end_time == t) כבר ידוע במלואו באותו רגע - זה לא
        # lookahead, אז מותר (ובאמת רצוי) להשתמש בו כבר מהבר הזה, לא לחכות לבר
        # הבסיס הבא.
        rule_seconds = {
            "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
            "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800,
        }.get(timeframe)
        coarse_end = coarse_result.index + (pd.Timedelta(seconds=rule_seconds) if rule_seconds else pd.Timedelta(0))
        lookup = coarse_result.copy()
        lookup["_end"] = coarse_end
        lookup = lookup.sort_values("_end")
        base = pd.DataFrame({"_t": df.index}, index=df.index).sort_index()
        merged = pd.merge_asof(base, lookup.reset_index(drop=True), left_on="_t", right_on="_end",
                                direction="backward", allow_exact_matches=True)
        merged.index = df.index
        return merged.drop(columns=["_t", "_end"])

    return _vwap_on(df, anchor=anchor, source=source, band_mode=band_mode, multipliers=multipliers)
