"""מנוע האסטרטגיה: קומפילציה של קוד שהמשתמש כותב והרצתו כבקטסט.

המשתמש כותב שתי פונקציות — init/next — בדיוק כמו ב-Strategy Tester של TradingView,
והן נעטפות למחלקת Strategy של backtesting.py. הבחירה ב-backtesting.py היא מכוונת:
היא מפיקה בדיוק את מערך הסטטיסטיקות ש-ui_components יודע להציג (Sharpe, Sortino,
Buy & Hold, Max Drawdown), כך שפאנל הביצועים כאן זהה לזה שבאפליקציה הקיימת.
"""
from __future__ import annotations

import ast
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

from .data import to_display_naive
# session_date_series: אותו חישוב-סשן שהגרף/ה-VWAP משתמשים בו (dashboard/vwap.py) -
# run_streak_small_body_backtest למטה משתמש בו לזיהוי רציפות-סשן, לא ב-session_vwap()
# הישן בקובץ הזה (זה משרת רק את build_strategy_class, מנוע-הקוד-החופשי).
from .vwap import session_date_series
# bb_rsi_reversal (בסוף הקובץ): הסיגנל מגיע מ-dashboard/bbr.py - אותו מודול של סימוני-האינדיקטור בגרף
# ושל המחקר (research/bbr_*.py), בלי שום לוגיקת-סיגנל כפולה כאן.
from . import bbr

# שורות בקוד ה-Pine Editor שמסתיימות ב-"# input" נחשפות כשדות עריכה בלשונית
# Settings ("Strategy Inputs" - ראו app.py: strategy-inputs-container).
# ast.literal_eval (לא eval) על צד ימין ה-"=" - בטוח, לא מריץ קוד שרירותי, רק
# מפרש literal פשוט (מספר/בוליאני). שורות עם ביטוי מורכב מדי לפירוש-literal
# (משתנה אחר, קריאת פונקציה) פשוט מדולגות בשקט - לא כל "# input" חייב להיות נתמך.
_INPUT_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*#\s*input\s*$")

# מנועי הבקטסט המהירים (run_fast_sma_crossover_backtest, run_hammer_breakout_backtest
# למטה) הם וקטוריים-קבועים-מראש - לא מריצים את קוד ה-Pine Editor בפועל (ראו
# app.py: run_or_switch, שבוחר איזה מהם להריץ לפי detect_builtin_strategy).
# לכן רק שמות-משתנה שמצביעים במפורש על פרמטר אמיתי של אחד המנועים באמת
# משפיעים על התוצאה; כל שאר ה-"# input" שמזוהים עדיין מוצגים בממשק (שקיפות:
# המשתמש רואה מה קיים בקוד), אבל בלי אפקט עד שמנוע מהיר יתמוך בהם. אליאסים
# נפוצים בלבד - לא ניחוש חופשי לפי שם, כדי לא "לזייף" תמיכה שלא קיימת.
RECOGNIZED_STRATEGY_INPUTS = {
    "SMA_LENGTH": "sma_period",
    "SMA_PERIOD": "sma_period",
    "STOP_LOSS_PTS": "stop_loss_pts",
    "MAX_BODY_PTS": "max_body_pts",
    "MIN_STD_BEFORE": "min_std_before",
    "EXCLUDE_OPEN_HOURS": "exclude_open_hours",
    "BREAK_EVEN_PTS": "break_even_pts",
    "USE_BREAK_EVEN": "use_break_even",
    "PEAK_DISTANCE_PTS": "peak_distance_pts",
    "EXIT_DISTANCE_PTS": "exit_distance_pts",
    "MIN_DISTANCE_PTS": "min_distance_pts",
    "STREAK_LENGTH": "streak_length",
    "HOLD_BARS": "hold_bars",
    "USE_PRIOR_LOW_EXIT": "use_prior_low_exit",
    "USE_STOP_LOSS": "use_stop_loss",
    "USE_VOLATILITY_FILTER": "use_volatility_filter",
    "VOLATILITY_THRESHOLD": "volatility_threshold",
    "POC_POSITION_MAX": "poc_position_max",
    "SKIP_FIRST_MINUTES": "skip_first_minutes",
    "MIN_STREAK": "min_streak",
    "BODY_RATIO": "body_ratio",
    "STOP_BUFFER_TICKS": "stop_buffer_ticks",
    "TRAIL_ACTIVATE": "trail_activate",
    "USE_FIXED_STOP": "use_fixed_stop",
    "START_HOUR_ET": "start_hour_et",
    "END_HOUR_ET": "end_hour_et",
    "USE_FIXED_TP": "use_fixed_tp",
    "TAKE_PROFIT_PTS": "take_profit_pts",
    "USE_LOWEST_VOLUME": "use_lowest_volume",
    "ENABLE_LONG": "enable_long",
    "ENABLE_SHORT": "enable_short",
    "USE_STRUCTURAL_STOP": "use_structural_stop",
    "STOP_PCT": "stop_pct",
    "ENABLE_ADD_ON": "enable_add_on",
    "ADD_STOP_SHARED": "add_stop_shared",
    "ADD_STOP_PCT": "add_stop_pct",
    "USE_30M_TRAIL": "use_30m_trail",
    "MAX_R_PCT": "max_r_pct",
    "MIN_FH_PCT": "min_fh_pct",
    "CLOSE_LOC_MAX": "close_loc_max",
    "MAX_HOLD_DAYS": "max_hold_days",
    "USE_STOP": "use_stop",
    "STOP_ATR_K": "stop_atr_k",
    # bb_rsi_reversal (תצוגה בלבד; ראו BB_RSI_REVERSAL_CODE בסוף הקובץ)
    "NEAR_ATR": "near_atr",
    "NEAR_LOOKBACK": "near_lookback",
    "BODY_FRAC": "body_frac",
    "RSI_LEVEL": "rsi_level",
    "RSI_ON_BAR_ONLY": "rsi_on_bar_only",
    "USE_PRIOR_DROP": "use_prior_drop",
    "DROP_BARS": "drop_bars",
    "DROP_ATR": "drop_atr",
    "ENTRY_MODE": "entry_mode",
    "STOP_MODE": "stop_mode",
    "EXIT_MODE": "exit_mode",
    "TIME_EXIT_MIN": "time_exit_min",
    "ENTRY_VALID_BARS": "entry_valid_bars",
    "TP_POINTS": "tp_points",
    "MAX_HOLD_MIN": "max_hold_min",
    "FHM_ENABLE": "fhm_enable",
    "FHM_CONTRACTS": "fhm_contracts",
    "FHM_ENABLE_LONG": "fhm_enable_long",
    "FHM_ENABLE_SHORT": "fhm_enable_short",
    "FHM_USE_STRUCTURAL_STOP": "fhm_use_structural_stop",
    "FHM_STOP_PCT": "fhm_stop_pct",
    "FHM_ENABLE_ADD_ON": "fhm_enable_add_on",
    "FHM_ADD_STOP_SHARED": "fhm_add_stop_shared",
    "FHM_ADD_STOP_PCT": "fhm_add_stop_pct",
    "FHM_USE_30M_TRAIL": "fhm_use_30m_trail",
    "FHM_MAX_R_PCT": "fhm_max_r_pct",
    "FHM_MIN_FH_PCT": "fhm_min_fh_pct",
    "CNL_ENABLE": "cnl_enable",
    "CNL_CONTRACTS": "cnl_contracts",
    "CNL_CLOSE_LOC_MAX": "cnl_close_loc_max",
    "CNL_MAX_HOLD_DAYS": "cnl_max_hold_days",
    "CNL_USE_STOP": "cnl_use_stop",
    "CNL_STOP_ATR_K": "cnl_stop_atr_k",
}


def parse_strategy_inputs(code: str) -> list[dict]:
    """סורקת את קוד ה-Pine Editor ומחזירה את כל משתני ה-"# input" שזוהו, לפי
    סדר הופעתם בקוד. כל פריט: {"name", "value", "type" ("int"/"float"/"bool"),
    "recognized" (True אם יש לו אפקט אמיתי על run_fast_sma_crossover_backtest -
    ראו RECOGNIZED_STRATEGY_INPUTS)}. שמות כפולים - האחרון בקוד מנצח (תואם
    לאיך שפייתון עצמו היה מתנהג: הקצאה חוזרת דורסת את הקודמת)."""
    seen: dict[str, dict] = {}
    for line in (code or "").splitlines():
        m = _INPUT_LINE_RE.match(line)
        if not m:
            continue
        name, raw_value = m.group(1), m.group(2)
        try:
            value = ast.literal_eval(raw_value)
        except (ValueError, SyntaxError):
            continue  # ביטוי לא-literal (משתנה/קריאת פונקציה) - לא נתמך, מדולג
        # bool הוא תת-מחלקה של int בפייתון - הבדיקה חייבת לבוא קודם, אחרת
        # True/False היו מסווגים בטעות כ-int.
        if isinstance(value, bool):
            type_name = "bool"
        elif isinstance(value, int):
            type_name = "int"
        elif isinstance(value, float):
            type_name = "float"
        else:
            continue  # מחרוזת/רשימה/וכו' - אין עדיין ווידג'ט מתאים לזה
        seen[name] = {"name": name, "value": value, "type": type_name,
                      "recognized": name in RECOGNIZED_STRATEGY_INPUTS}
    return list(seen.values())


class StrategyCompileError(Exception):
    """שגיאה בקוד האסטרטגיה — מוצגת למשתמש כמו שהיא."""


# ------------------------------------------------------------------ אינדיקטורים
# כולם מקבלים מערך ומחזירים מערך, כדי שיעבדו ישירות עם self.I(...) בקוד המשתמש.
def sma(values, n):
    return pd.Series(values).rolling(int(n)).mean().to_numpy()


def ema(values, n):
    return pd.Series(values).ewm(span=int(n), adjust=False).mean().to_numpy()


def rsi(values, n=14):
    s = pd.Series(values)
    delta = s.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / int(n), adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / int(n), adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50).to_numpy()


def session_vwap(df: pd.DataFrame) -> np.ndarray:
    """VWAP מצטבר שמתאפס בכל יום מסחר — ההגדרה שבה משתמש TradingView.

    VWAP שרץ ברצף על פני שבועות מפסיק להיות "המחיר הממוצע של הסשן" ונגרר אחרי
    ההיסטוריה, כך שהסיגנלים שנגזרים ממנו סוטים משמעותית. לכן האיפוס היומי כאן.
    """
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    day = pd.Series(df.index, index=df.index).dt.normalize()
    cum_pv = (typical * df["Volume"]).groupby(day).cumsum()
    cum_v = df["Volume"].groupby(day).cumsum()
    return (cum_pv / cum_v.replace(0, np.nan)).bfill().to_numpy()


DEFAULT_CODE = """\
def init(self):
    # זמינים אוטומטית: self.vwap (מתאפס כל יום), self.position_size
    # אינדיקטורים: sma / ema / rsi  —  למשל  self.I(sma, self.data.Close, 20)
    self.ma = self.I(sma, self.data.Close, 20)

def next(self):
    # כניסה כשהמחיר חוצה מעל ה-VWAP, יציאה כשהוא חוצה מתחתיו
    if not self.position and self.data.Close[-1] > self.vwap[-1]:
        self.buy(size=self.position_size)
    elif self.position and self.data.Close[-1] < self.vwap[-1]:
        self.position.close()
"""


def _compile(code: str):
    ns: dict = {"pd": pd, "np": np, "crossover": crossover,
                "sma": sma, "ema": ema, "rsi": rsi}
    try:
        exec(code, ns)
    except Exception as exc:
        raise StrategyCompileError(f"שגיאה בקוד: {exc}") from exc

    user_init, user_next = ns.get("init"), ns.get("next")
    if not callable(user_init) or not callable(user_next):
        raise StrategyCompileError(
            "הקוד חייב להגדיר בדיוק שתי פונקציות: def init(self) ו-def next(self)"
        )
    return user_init, user_next


def build_strategy_class(code: str, position_size: int):
    user_init, user_next = _compile(code)

    class UserStrategy(Strategy):
        _size = position_size

        def init(self):
            vwap = session_vwap(self.data.df)
            self.vwap = self.I(lambda: vwap, name="VWAP", overlay=True)
            self.position_size = self._size
            try:
                user_init(self)
            except Exception as exc:
                raise StrategyCompileError(f"שגיאה ב-init: {exc}") from exc

        def next(self):
            try:
                user_next(self)
            except Exception as exc:
                raise StrategyCompileError(f"שגיאה ב-next: {exc}") from exc

    return UserStrategy


def run_backtest(df: pd.DataFrame, code: str, *, cash: float = 100_000.0,
                 size: int = 100, commission_pct: float = 0.0):
    """מריץ את האסטרטגיה ומחזיר את אובייקט הסטטיסטיקות של backtesting.py."""
    if df is None or len(df) < 2:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)
    bt = Backtest(df, build_strategy_class(code, int(size)),
                  cash=float(cash), commission=float(commission_pct) / 100.0,
                  exclusive_orders=True)
    try:
        # backtesting.py מזהיר (warnings.warn) על כל הזמנה שנדחתה בגלל מרווח בטחון
        # לא מספיק - על היסטוריה של מיליוני ברים (למשל 7 שנים של MNQ ב-1m) ו-size
        # שגדול מדי ביחס להון, זה קרה כמעט על כל בר בנפרד: מיליוני אזהרות שהציפו
        # את הלוג ו(warnings module overhead) האטו את הריצה עצמה משמעותית. האזהרה
        # לא מעשית ברמת-בר בודד - הסטטיסטיקות הסופיות מ-bt.run() כבר משקפות נכון
        # כמה הזמנות נדחו.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            return bt.run()
    except StrategyCompileError:
        raise
    except Exception as exc:
        raise StrategyCompileError(f"שגיאה בהרצה: {exc}") from exc


# גודל טיק סטנדרטי של MNQ (Micro E-mini Nasdaq-100): 0.25 נקודה. משמש להמרת
# "סליפג' בטיקים" (מה שהמשתמש מזין) למחיר בפועל. לא מוצג/ניתן לעריכה בממשק -
# המשתמש ביקש רק שדה סליפג' ב"טיקים", לא גודל-טיק לכל סימבול; אם ירצה לסחור
# בחוזה אחר עם גודל טיק שונה זה יצטרך הרחבה נפרדת.
MNQ_TICK_SIZE = 0.25


def run_fast_sma_crossover_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                    size: float = 1.0, commission_pct: float = 0.0,
                                    sma_period: int = 20,
                                    multiplier: float = 1.0,
                                    slippage_ticks: float = 0.0,
                                    commission_per_contract: float = 0.0,
                                    market_order: bool = True,
                                    tick_size: float = MNQ_TICK_SIZE) -> dict:
    """מנוע וקטורי (numpy/pandas) מיוחד לאסטרטגיית חציית SMA20 - לא לולאת בר-אחר-בר
    כמו run_backtest/backtesting.py. משמש את "Full backtest" (2.5 מיליון ברים):
    profiling מדד ש-backtesting.py, בגלל חשבונאות פר-בר (הזמנות/מרווח/equity),
    לוקח כ-12,500 ברים/שנייה בלבד - כ-3.4 דקות על 7 שנות MNQ ב-1m, בלי קשר
    לכמות הליבה של האסטרטגיה עצמה. וקטוריזציה מלאה אפשרית רק לאסטרטגיה קבועה
    מראש (לא קוד שרירותי של המשתמש) - זו הסיבה שזה מנוע נפרד, לא תחליף כללי.

    שלבים:
    1. SMA על כל המערך בבת אחת (pandas.rolling) - לא בר-אחר-בר.
    2. חציות (כניסה/יציאה) כמסכות בוליאניות וקטוריות על כל המערך.
    3. בניית העסקאות עצמן היא כן לולאה, אבל רק על אירועי-חצייה (בדרך כלל אלפים
       בודדים, לא מיליונים) - זניח בזמן ריצה לעומת השלב הראשון.

    עלויות ביצוע (לשונית Settings בממשק):
    - multiplier: ערך-הנקודה של החוזה — תנועה של נקודה אחת שווה size*multiplier
      דולר (למשל MNQ: 1 נקודה = 2$ לחוזה). בלי זה PnL היה בנקודות מחיר גולמיות,
      לא בדולרים אמיתיים.
    - slippage_ticks: מוחסר ממחיר הכניסה ומתווסף-בהיפוך למחיר היציאה (בכיוון
      הגרוע ביותר עבור long) — לא מוחל אם market_order=False (הזמנת Limit
      ממלאת במחיר המבוקש בדיוק, בהגדרה, ולכן בלי סליפג').
    - commission_per_contract: סכום קבוע לחוזה, נגבה פעמיים לכל עסקה (כניסה
      ויציאה) — לא אחוז מערך העסקה כמו commission_pct הישן.

    מחזירה dict בפורמט תואם בדיוק למה ש-panels.py/ui_components.py/to_markers/
    build_performance_chart כבר יודעים לצייר (Equity Final [$], Return [%],
    Max. Drawdown [%], Buy & Hold Return [%], _trades עם EntryTime/ExitTime/
    EntryPrice/ExitPrice/Size/PnL/ReturnPct) - בלי צורך לשנות אותם בכלל.
    """
    if df is None or len(df) < sma_period + 2:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    close = df["Close"].to_numpy(dtype=float)
    n = len(close)
    sma = df["Close"].rolling(sma_period).mean().to_numpy(dtype=float)

    prev_close = np.empty(n)
    prev_close[0] = np.nan
    prev_close[1:] = close[:-1]
    prev_sma = np.empty(n)
    prev_sma[0] = np.nan
    prev_sma[1:] = sma[:-1]

    valid = ~np.isnan(sma) & ~np.isnan(prev_sma)
    entry_signal = valid & (prev_close < prev_sma) & (close > sma)
    exit_signal = valid & (prev_close > prev_sma) & (close < sma)

    entry_idx = np.flatnonzero(entry_signal)
    exit_idx = np.flatnonzero(exit_signal)

    # ממזגים את שני מערכי-האירועים לפי סדר זמן (עדיין וקטורי - concatenate+argsort
    # על כמה אלפי אינדקסים, לא על מיליוני ברים).
    all_idx = np.concatenate([entry_idx, exit_idx])
    is_entry = np.concatenate([
        np.ones(len(entry_idx), dtype=bool), np.zeros(len(exit_idx), dtype=bool),
    ])
    order = np.argsort(all_idx, kind="stable")
    all_idx = all_idx[order]
    is_entry = is_entry[order]

    times = df.index.to_numpy()
    open_ = df["Open"].to_numpy(dtype=float)
    size = float(size)

    # מחיר/זמן המילוי: לא הבר שבו הזוהה הסימן, אלא הבר *הבא* אחריו (open שלו) -
    # תואם את trade_on_close=False (ברירת המחדל ב-run_backtest/backtesting.py):
    # הזמנה שמוגשת תוך next() על סמך נתוני הבר הנוכחי מתמלאת בפתיחת הבר הבא,
    # לא בסגירת הבר שעליו התקבלה ההחלטה. בלי זה קיבלנו את מספר העסקאות הנכון
    # (156,113 - החצייה עצמה כן וקטורית ונכונה) אבל PnL שגוי לגמרי (3,706$
    # במקום 15,811$ שמדד run_backtest על אותה אסטרטגיה בדיוק).
    def _fill(i: int) -> int | None:
        return i + 1 if i + 1 < n else None

    # הלולאה היחידה כאן: רק על אירועי-חצייה (כניסה+יציאה יחד, בדרך כלל אלפים
    # בודדים גם על 7 שנים) - לא על כל בר. "long-only, עמדה אחת בכל רגע" בדיוק
    # כמו exclusive_orders=True שהיה ב-run_backtest.
    entry_times, exit_times, entry_prices, exit_prices = [], [], [], []
    entry_fill_idxs, exit_fill_idxs = [], []
    in_position = False
    pending_fill_i = 0
    for i, entry_flag in zip(all_idx.tolist(), is_entry.tolist()):
        fill_i = _fill(i)
        if fill_i is None:
            continue  # סימן על הבר האחרון - אין בר הבא שבו למלא את ההזמנה
        if entry_flag and not in_position:
            pending_fill_i = fill_i
            in_position = True
        elif not entry_flag and in_position:
            entry_times.append(times[pending_fill_i])
            exit_times.append(times[fill_i])
            entry_prices.append(open_[pending_fill_i])
            exit_prices.append(open_[fill_i])
            entry_fill_idxs.append(pending_fill_i)
            exit_fill_idxs.append(fill_i)
            in_position = False

    n_trades = len(entry_times)
    raw_entry_prices_arr = np.asarray(entry_prices, dtype=float)
    raw_exit_prices_arr = np.asarray(exit_prices, dtype=float)

    # סליפג': מוחל רק על הזמנת Market (הזמנת Limit ממלאת במחיר המבוקש בהגדרה,
    # אין לה סליפג'). מחיר-כניסה גרוע יותר (גבוה יותר ל-long), מחיר-יציאה גרוע
    # יותר (נמוך יותר) - בדיוק כיוון ההפסד הצפוי מהחלקה בביצוע אמיתי.
    slippage_amount = (float(slippage_ticks) * float(tick_size)) if market_order else 0.0
    entry_prices_arr = raw_entry_prices_arr + slippage_amount
    exit_prices_arr = raw_exit_prices_arr - slippage_amount

    # PnL בדולרים אמיתיים: תנועת מחיר (אחרי סליפג') כפול size כפול ערך-הנקודה
    # של החוזה (multiplier) - למשל על MNQ, נקודה אחת = 2$ לחוזה.
    pnl = (exit_prices_arr - entry_prices_arr) * size * multiplier

    # עמלה קבועה לחוזה, גבייה בשני הצדדים (כניסה+יציאה) - "2 commissions" לעסקה.
    commission_total = float(commission_per_contract) * size * 2.0
    pnl = pnl - commission_total

    if commission_pct:
        # תאימות לאחור: עמלה כאחוז מערך העסקה (על המחירים הגולמיים, לפני
        # סליפג') - עקבי עם commission ב-Backtest(...) של backtesting.py.
        # ברירת המחדל היא 0, ולא מוצג יותר בממשק (הוחלף ב-Settings), אבל
        # נשאר נתמך אם קורא אחר לפונקציה מעביר אותו.
        pnl = pnl - (raw_entry_prices_arr + raw_exit_prices_arr) * size * (commission_pct / 100.0)

    return_frac = np.divide(
        exit_prices_arr - entry_prices_arr, entry_prices_arr,
        out=np.zeros(n_trades), where=entry_prices_arr != 0,
    )

    # Equity מלא לכל בר (mark-to-market על עמדה פתוחה, לא רק ברגע הסגירה) - כדי
    # ש-Max Drawdown ישקף גם נפילה זמנית בזמן שעמדה עדיין פתוחה, לא רק את
    # התוצאה הסופית של כל עסקה. עדיין וקטורי לגמרי (בלי לולאת בר-אחר-בר):
    # position_flag בנוי מ-cumsum של +1/-1 בנקודות המילוי, ומחיר-הכניסה "נגרר
    # קדימה" (ffill) מנקודת הכניסה - position_flag==0 מאפס את התרומה בזמן שטוח,
    # כך שערך ה-ffill הישן/לא-רלוונטי בין עסקאות לא משפיע על התוצאה.
    entry_idx_arr = np.asarray(entry_fill_idxs, dtype=np.int64)
    exit_idx_arr = np.asarray(exit_fill_idxs, dtype=np.int64)
    position_delta = np.zeros(n)
    np.add.at(position_delta, entry_idx_arr, 1.0)
    np.add.at(position_delta, exit_idx_arr, -1.0)
    position_flag = np.cumsum(position_delta)

    # ffill של מחיר-הכניסה *האפקטיבי* (אחרי סליפג') - זה המחיר שבו העמדה באמת
    # נפתחה, ולכן ה-mark-to-market בזמן שהיא פתוחה חייב להיגזר ממנו, לא מהמחיר
    # הגולמי לפני סליפג'.
    entry_price_series = pd.Series(np.nan, index=np.arange(n))
    entry_price_series.iloc[entry_idx_arr] = entry_prices_arr
    entry_price_ffilled = entry_price_series.ffill().to_numpy()
    unrealized = np.where(position_flag > 0, (close - entry_price_ffilled) * size * multiplier, 0.0)

    realized_pnl_step = np.zeros(n)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n else 0.0

    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0

    first_close = float(close[0]) if n else 0.0
    last_close = float(close[-1]) if n else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(entry_times),
        "ExitTime": pd.to_datetime(exit_times),
        "EntryPrice": entry_prices_arr,
        "ExitPrice": exit_prices_arr,
        "Size": np.full(n_trades, size),  # תמיד long - כניסה רק על חצייה כלפי מעלה
        "PnL": pnl,
        "ReturnPct": return_frac,
    })

    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }


# אסטרטגיות מובנות נוספות נבחרות ב-app.py:run_or_switch לפי שורת-הסימון
# הראשונה בקוד ("# strategy: <key>") - לא הרצת קוד שרירותי, בדיוק כמו
# run_fast_sma_crossover_backtest. קוד בלי סימון (למשל DEFAULT_CODE, או
# אסטרטגיה שנשמרה לפני התכונה הזו) ממשיך להריץ את מנוע חציית-ה-SMA כרגיל -
# תאימות לאחור מלאה.
_BUILTIN_STRATEGY_RE = re.compile(r"^#\s*strategy:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def detect_builtin_strategy(code: str) -> str | None:
    """קוראת רק את השורה הראשונה הלא-ריקה בקוד (לא מריצה כלום) ומחפשת סימון
    "# strategy: <key>". None אם אין סימון כזה - ברירת המחדל (חציית SMA)."""
    for line in (code or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = _BUILTIN_STRATEGY_RE.match(stripped)
        return m.group(1) if m else None
    return None


# ======================================================= hammer_breakout
# מנוע מובנה, נבחר ב-app.py:run_or_switch לפי סימון "# strategy: hammer_breakout"
# (ראו detect_builtin_strategy למעלה). long-only: hammer מגדיר "רמת-פריצה" (high + טיק אחד), וכניסה
# מתבצעת רק אם הבר *הבא* ממש (לא כל בר עתידי) נוגע ברמה הזו - הזמנת-stop
# תקפה לבר אחד בלבד, לא מחכה ללא הגבלת זמן.
HAMMER_BREAKOUT_CODE = """\
# strategy: hammer_breakout
# Signal candle sets a breakout trigger = signal bar's high + 1 tick.
# Signal shape - EITHER of two bullish-reversal patterns qualifies:
#   Type 1 (classic hammer): upper_wick <= 10% of range AND
#     lower_wick >= 60% of range AND close >= open AND body > 0.
#   Type 2 (bullish strong candle): close >= open AND body >= 40% of range
#     AND lower_wick >= 20% of range AND upper_wick <= 15% of range.
# Extra filters - must hold on top of the shape match:
#   abs(close-open) <= MAX_BODY_PTS on the signal candle itself (applies to
#   both Type 1 and Type 2), AND the standard deviation of the 20 closes
#   strictly before the signal candle must be >= MIN_STD_BEFORE (entry
#   quality filter only - skip signals that form after an unusually quiet
#   stretch; this has no effect on the exit), AND - if EXCLUDE_OPEN_HOURS is
#   on - the signal candle must NOT fall in the 09:00-11:00 ET window (skip
#   the open-volatility whipsaw hours).
# Long entry: only if the very next bar's high crosses above the trigger
#             AND that same bar's close is also above the trigger (a wick
#             through the level that closes back below it doesn't count) -
#             single-bar stop order, not an open-ended wait. Fill price is
#             the trigger itself, not the next bar's open.
# Exit - two conditions, whichever comes first:
#   1. Stop Loss: price drops STOP_LOSS_PTS below entry price.
#   2. SMA20 Distance Exit: on every bar after entry, distance = close -
#      SMA20 (20-bar rolling mean of Close) is tracked. Once distance has
#      reached at least PEAK_DISTANCE_PTS above SMA20 at any point since
#      entry (the "peak" is armed - and stays armed for the rest of the
#      trade, even if distance later drops), exit at the close of the first
#      subsequent bar where distance drops back below EXIT_DISTANCE_PTS.
STOP_LOSS_PTS = 5             # input
MAX_BODY_PTS = 7              # input
MIN_STD_BEFORE = 20           # input
EXCLUDE_OPEN_HOURS = False    # input
PEAK_DISTANCE_PTS = 30        # input
EXIT_DISTANCE_PTS = 5         # input
"""


def _find_first_stop_or_exit_signal(low: np.ndarray, exit_signal_trigger: np.ndarray, start: int,
                                    n: int, sl_level: float) -> int | None:
    """מוצאת את האינדקס הראשון (>= start) שבו low<=sl_level (סטופ) *או*
    exit_signal_trigger[i] אמת (סיגנל-יציאה מבוסס-צורה, למשל Inverted Hammer -
    ראו הקורא), בלי לבנות פרוסה של *כל* שארית המערך בכל קריאה. חלון-חיפוש
    גדל בהדרגה (4096, 16384, ...) - קריטי לביצועים: numpy מחשב את ההשוואה
    האלמנט-מול-אלמנט על *כל* הפרוסה לפני ש-argmax בכלל מריץ (אין
    קיצור-דרך/short-circuit ב-numpy), אז פרוסה של "כל השארית" עולה O(n)
    *לכל עסקה בנפרד* גם כשההתאמה עצמה קרובה - קריטי לעמוד בדרישת "מתחת
    ל-10 שניות" על 2.5 מיליון ברים.

    exit_signal_trigger מחושב *מראש* פעם אחת על כל המערך - בלתי-תלוי בעסקה
    הספציפית, ולכן זול לחשב פעם אחת בחוץ ולהעביר כפרמטר, לא לחשב מחדש לכל
    עסקה.
    """
    chunk = 4096
    pos = start
    while pos < n:
        end = min(n, pos + chunk)
        seg_low = low[pos:end]
        seg_exit_signal = exit_signal_trigger[pos:end]
        hit = (seg_low <= sl_level) | seg_exit_signal
        if hit.any():
            return pos + int(np.argmax(hit))
        pos = end
        chunk *= 4  # לא נמצא בחלון קטן - כנראה נדרש חלון גדול משמעותית, מכפילים מהר
    return None


def _find_first_sl_exit_signal_or_arm(low: np.ndarray, high: np.ndarray,
                                      exit_signal_trigger: np.ndarray, start: int, n: int,
                                      sl_level: float, arm_level: float) -> int | None:
    """שלב 1 של Break Even: מוצאת את האינדקס הראשון (>= start) שבו מתקיים אחד
    משלושה - low<=sl_level (הסטופ המקורי), exit_signal_trigger[i] אמת
    (Inverted Hammer Exit), או high>=arm_level (המחיר עלה BREAK_EVEN_PTS מעל
    הכניסה - "מזין" את Break Even) - אותו חלון-חיפוש-גדל בדיוק כמו
    _find_first_stop_or_exit_signal. לא קובעת *איזה* מהשלושה קרה בפועל (זה
    מטופל בקוד הקורא, שצריך את סדר-העדיפות המדויק בין השלושה במקרה של
    בר-תיקו) - רק את מיקום הבר הראשון.
    """
    chunk = 4096
    pos = start
    while pos < n:
        end = min(n, pos + chunk)
        seg_low = low[pos:end]
        seg_high = high[pos:end]
        seg_exit_signal = exit_signal_trigger[pos:end]
        hit = (seg_low <= sl_level) | seg_exit_signal | (seg_high >= arm_level)
        if hit.any():
            return pos + int(np.argmax(hit))
        pos = end
        chunk *= 4
    return None


def _find_first_sl_or_distance_exit(low: np.ndarray, distance: np.ndarray, start: int, n: int,
                                    sl_level: float, peak_distance_pts: float,
                                    exit_distance_pts: float, peak_so_far: float,
                                    ) -> tuple[int | None, float]:
    """SMA20 Distance Exit (hammer_breakout, במקום Break Even): מוצאת את
    האינדקס הראשון (>= start) שבו low<=sl_level (Stop Loss) *או* ה-Distance-
    Exit מתקיים - ה-"peak" (המרחק המקסימלי של distance=close-SMA20 מאז
    הכניסה) הגיע אי-פעם ל->=peak_distance_pts *וגם* ה-distance בבר הזה עצמו
    ירד מתחת ל-exit_distance_pts. בניגוד ל-exit_signal_trigger הסטטי
    (Inverted Hammer Exit וכו') ב-שתי הפונקציות למעלה, "האם כבר הושג שיא"
    הוא מצב תלוי-מסלול (תלוי בבר-הכניסה הספציפי של העסקה) - אי אפשר לחשב
    boolean array גלובלי מראש. כל צ'אנק מחשב cummax מקומי
    (np.maximum.accumulate) ומשרשר עם peak_so_far שנכנס מבחוץ (0.0 בקריאה
    הראשונה לכל עסקה) - בדיוק running-max רגיל, רק שמפוצל לצ'אנקים גדלים
    (4096, 16384, ...) מאותה סיבת-ביצועים כמו שתי הפונקציות למעלה. מחזירה
    גם את peak_so_far המעודכן - כדי שקריאה הבאה (אם לא נמצא כאן, עם חלון
    גדול יותר) תמשיך מהשיא הנכון, לא תתחיל מ-0.0 מחדש. distance צפוי כבר
    "מטופל" מ-NaN (למשל np.nan_to_num(..., nan=-np.inf)) לפני הקריאה
    הראשונה - אין טיפול ב-NaN כאן.
    """
    chunk = 4096
    pos = start
    peak = peak_so_far
    while pos < n:
        end = min(n, pos + chunk)
        seg_low = low[pos:end]
        seg_distance = distance[pos:end]
        running_peak = np.maximum(peak, np.maximum.accumulate(seg_distance))
        distance_exit = (running_peak >= peak_distance_pts) & (seg_distance < exit_distance_pts)
        hit = (seg_low <= sl_level) | distance_exit
        if hit.any():
            i = int(np.argmax(hit))
            return pos + i, float(running_peak[i])
        peak = float(running_peak[-1]) if len(running_peak) else peak
        pos = end
        chunk *= 4
    return None, peak


def run_hammer_breakout_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                 size: float = 1.0,
                                 multiplier: float = 1.0,
                                 slippage_ticks: float = 0.0,
                                 commission_per_contract: float = 0.0,
                                 market_order: bool = True,
                                 tick_size: float = MNQ_TICK_SIZE,
                                 stop_loss_pts: float = 20.0,
                                 max_body_pts: float = 7.0,
                                 min_std_before: float = 20.0,
                                 exclude_open_hours: bool = True,
                                 peak_distance_pts: float = 30.0,
                                 exit_distance_pts: float = 15.0,
                                 debug_log_hammers: bool = False) -> dict:
    """long-only, וקטורי לגמרי: פריצת-stop אחרי נר-סיגנל bullish-reversal.

    שלבים:
    1. זיהוי נר-סיגנל על כל המערך בבת אחת (numpy) - שני סוגי-צורה אפשריים,
       "או" ביניהם (מספיק שאחד מתקיים), שניהם יחסית לטווח הבר כולו (לא לגוף):
       rng=high-low, body=|close-open|, lower_wick=min(open,close)-low,
       upper_wick=high-max(open,close), green=close>=open.
         Type 1 (hammer קלאסי):   upper_wick<=0.1*rng AND lower_wick>=0.6*rng
                                   AND body>0 AND green.
         Type 2 (bullish strong): green AND body>=0.4*rng
                                   AND lower_wick>=0.2*rng AND upper_wick<=0.15*rng.
       שני סוגי-הצורה כוללים body>0/green במפורש כתנאי-סף - מוציא דוג'י
       מוחלט ו-rng==0 (בר שטוח) אוטומטית, אחרת type2 עם rng==0 היה "עובר"
       באופן שגוי (0>=0.4*0 אמת).
       עוד תנאים חייבים להתקיים *בנוסף* לצורה (AND, לא חלק מ"או" הצורה, וחלים
       זהה על שני הסוגים):
         - body (|close-open|) של נר-הסיגנל עצמו <= max_body_pts - "נר-ענק"
           (body גדול מדי, גם אם הצורה היחסית-לטווח תקינה) פסול.
         - סטיית-התקן (sample std, ddof=1) של ה-Close על 20 הברים *שלפני*
           נר-הסיגנל (לא כולל אותו) חייבת להיות >= min_std_before - אותה
           טכניקה בדיוק כמו dashboard/pattern_scanner.py:scan_hammers
           (rolling(20).std().shift(1) - "20 הברים שלפני", לא כולל את הבר
           עצמו) - מדלגים על סיגנל שנוצר אחרי מקטע שקט מדי. **סינון-כניסה
           בלבד** - אין לזה שום השפעה על היציאה (ראו שלב 3 למטה, שמבוסס
           כולו על Inverted Hammer Exit, לא על סטיית-תקן).
         - אם exclude_open_hours=True: נר-הסיגנל לא יכול ליפול בחלון
           09:00-11:00 שעון ET (חצי-פתוח [9,11) - שעה 11 עצמה כן מותרת) -
           נמצא בניתוח נפרד שהחלון הזה אחראי לכ-46% מכל עסקאות ה-stop-loss.
           df.index כבר בשעון ET tz-naive (ראו ib_data.py) - משתמשים
           ב-df.index.hour ישירות, בלי המרת אזור-זמן.
    2. רמת-פריצה לכל נר-סיגנל: trigger = high(signal) + tick_size. כניסה רק אם
       גם ה-high וגם ה-close של הבר *הבא ממש* (לא כל בר עתידי - הזמנת-stop
       לבר אחד בלבד) מגיעים ל-trigger או יותר - וקטורי: signal_idx+1 מול
       trigger, השוואת איברים-מול-איברים על שניהם. תנאי-הסגירה הוא תיקון
       מפורש: פתיל שחוצה את ה-trigger אבל נסגר מתחתיו שוב *לא* נחשב פריצה -
       מדלגים על נר-הסיגנל הזה לגמרי (לא מחכים לבר הבא). מחיר המילוי הוא
       ה-trigger עצמו (כפי שהתבקש במפורש - *לא* ה-open של הבר הבא, ולכן,
       בשונה משני המנועים האחרים כאן, slippage *לא* מוחל על הכניסה/יציאה -
       כל המחירים כאן מוגדרים כמחירי-סף/סגירה מדויקים בדרישה, לא
       הזמנות-Market; market_order/slippage_ticks עדיין מתקבלים כפרמטרים
       (עקביות-ממשק עם common_kwargs ב-app.py) אבל לא משפיעים על שום מחיר כאן.
    3. יציאה - שני תנאים במקביל, מי שקורה קודם:
         - Stop Loss: sl_level = entry_price - stop_loss_pts, נבדק מול ה-low
           של כל בר.
         - SMA20 Distance Exit: distance = close - SMA20 (ממוצע-נע פשוט של
           20 ה-Close האחרונים, rolling(20).mean() - מחושב פעם אחת מראש על
           כל המערך, לא תלוי בעסקה הספציפית). "peak" - המרחק המקסימלי של
           distance שנצפה מאז הכניסה (כולל הבר הנוכחי) - הוא מצב תלוי-מסלול
           (בשונה מ-Inverted Hammer Exit הסטטי), ולכן מחושב per-trade עם
           running-max מצטבר (_find_first_sl_or_distance_exit, חלון-חיפוש
           גדל בצ'אנקים כמו שתי הפונקציות האחרות כאן, אבל משרשר cummax בין
           צ'אנקים במקום boolean array סטטי). היציאה מופעלת רק אחרי
           שה-peak הגיע אי-פעם ל->=peak_distance_pts (מאז אותה נקודה,
           "נדלק" לתמיד עבור העסקה הזו, גם אם ה-distance יורד מתחת לזה
           אחר-כך), *וגם* ה-distance בבר הנוכחי ירד מתחת ל-exit_distance_pts
           - יציאה ב-Close של אותו בר.
       סדר-עדיפות בתיקו על אותו בר: אם ה-low נגע ב-sl_level - זו היציאה,
       יציאה ב-sl_level (הסטופ הוא הזמנה תוך-ברית, "מקדים" את ה-Distance
       Exit). אחרת - SMA20 Distance Exit, יציאה ב-Close.
    4. הלולאה היחידה היא על אירועי-פריצה (בדרך כלל אלפים-עשרות-אלפים, לא
       מיליונים), ובלעדיות (מדלגים לאירוע הבא רק אחרי סגירת העסקה הנוכחית) -
       ולכן זמן ריצה מהיר (שניות בודדות על 2.5 מיליון ברים).
    """
    if df is None or len(df) < 3:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    times = df.index.to_numpy()
    open_ = df["Open"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    n = len(close)

    rng = high - low
    body = np.abs(close - open_)
    lower_wick = np.minimum(open_, close) - low
    upper_wick = high - np.maximum(open_, close)
    green = close >= open_

    body_ok = body <= max_body_pts  # נר-ענק פסול, בלי קשר לצורה היחסית-לטווח - חל על שני הסוגים

    is_hammer_shape = (
        (upper_wick <= 0.1 * rng) & (lower_wick >= 0.6 * rng)
        & (body > 0) & green & body_ok
    )
    is_strong_bullish_shape = (
        green & (body >= 0.4 * rng)
        & (lower_wick >= 0.2 * rng) & (upper_wick <= 0.15 * rng)
        & (body > 0) & body_ok
    )
    is_signal_shape = is_hammer_shape | is_strong_bullish_shape

    # סטיית-התקן (sample std, ddof=1 - ברירת המחדל של pandas) של ה-Close על 20
    # הברים *שלפני* נר-הסיגנל (לא כולל אותו) - סינון-כניסה בלבד, אין לזה שום
    # קשר ליציאה (Inverted Hammer Exit, ראו למטה): rolling(20).std() בעמדה i
    # מביט על close[i-19..i] (20 ברים שמסתיימים ב-i, כולל); shift(1) מזיז את
    # זה בר אחד קדימה כך שהערך בעמדה i הופך לסטיית-התקן על close[i-20..i-1] -
    # "20 הברים שלפני", בלי לכלול את i עצמו. NaN בברים הראשונים (פחות מ-20
    # ברים לפניהם) -> ההשוואה מולה נותנת False אוטומטית (לא צריך guard נפרד).
    idx_all = np.arange(n)
    std_before_20 = (
        pd.Series(close).rolling(window=20, min_periods=20).std().shift(1).to_numpy()
    )
    std_ok = std_before_20 >= min_std_before

    is_hammer = is_signal_shape & std_ok

    if exclude_open_hours:
        # 09:00-11:00 ET (חצי-פתוח [9,11) - שעה 11 עצמה מותרת) - נמצא בניתוח
        # נפרד שהחלון הזה אחראי לכ-46% מכל עסקאות ה-stop-loss. df.index כבר
        # tz-naive בשעון ET (ראו ib_data.py), אז df.index.hour הוא ישירות
        # השעה בניו יורק - אין צורך בהמרת אזור-זמן נוספת.
        hour_et = df.index.hour.to_numpy()
        in_open_hours = (hour_et >= 9) & (hour_et < 11)
        is_hammer &= ~in_open_hours

    is_hammer &= idx_all <= n - 2  # צריך "בר הבא" קיים כדי לבדוק פריצה

    hammer_idx = np.flatnonzero(is_hammer)

    if debug_log_hammers:
        # דיבוג: OHLC המדויק של *כל* נר שסומן כסיגנל (לא רק כאלה שהובילו
        # לכניסה בפועל) - כדי לוודא שה-mask עצמו עובד נכון, בנפרד לגמרי
        # מהשאלה אם/מתי נפתחת עסקה על סמך הפריצה שאחריו.
        for i in hammer_idx:
            kind = "hammer" if is_hammer_shape[i] else "strong_bullish"
            print(
                f"[hammer-debug] idx={i} time={times[i]} type={kind} "
                f"O={open_[i]} H={high[i]} L={low[i]} C={close[i]} "
                f"rng={rng[i]:.4f} upper_wick={upper_wick[i]:.4f} "
                f"lower_wick={lower_wick[i]:.4f} body={body[i]:.4f} "
                f"close>=open:{bool(green[i])} "
                f"std_before={std_before_20[i]:.4f}",
                flush=True,
            )

    trigger_at_hammer = high[hammer_idx] + tick_size
    # פריצה אמיתית: גם ה-high וגם ה-close של בר-המילוי חייבים להגיע ל-trigger -
    # פתיל שחוצה את הרמה ונסגר מתחתיה שוב לא נחשב (מונע כניסה על "wick" שנכשל
    # מיד). לא ממתינים לבר נוסף - נר-הסיגנל נפסל לגמרי אם זה קורה.
    breakout_hit = (
        (high[hammer_idx + 1] >= trigger_at_hammer)
        & (close[hammer_idx + 1] >= trigger_at_hammer)
    )
    entry_signal_idx = hammer_idx[breakout_hit]  # אינדקס ה-hammer עצמו (לא בר-המילוי)
    entry_trigger = trigger_at_hammer[breakout_hit]

    # SMA20 Distance Exit: distance = close - SMA20 (ממוצע-נע פשוט על 20 ה-Close
    # האחרונים, כולל הבר הנוכחי - rolling(20).mean(), לא shift(1): בשונה
    # מ-std_before_20 למעלה שמשמש לסינון-כניסה על הבר *שלפני* הסיגנל, כאן
    # מדובר ביציאה - הבר הנוכחי עצמו רלוונטי). מחושב פעם אחת מראש על כל
    # המערך, לא תלוי בעסקה הספציפית. NaN בברים הראשונים (פחות מ-20 ברים
    # לפניהם, כולל) מוחלף ב--inf כדי ש-np.maximum.accumulate לא "יזהם" קדימה
    # (np.maximum(x, NaN) הוא NaN) - שקול ל"עדיין לא הגענו לשיא" (אף פעם לא
    # יעבור peak_distance_pts), בלי טיפול-NaN מפורש בתוך _find_first_sl_or_distance_exit.
    sma20 = pd.Series(close).rolling(window=20, min_periods=20).mean().to_numpy()
    distance = np.nan_to_num(close - sma20, nan=-np.inf)

    n_events = len(entry_signal_idx)

    entry_times, exit_times = [], []
    entry_prices, exit_prices = [], []
    entry_fill_idxs, exit_idxs = [], []

    ptr = 0
    while ptr < n_events:
        hammer_i = int(entry_signal_idx[ptr])
        fill_i = hammer_i + 1  # הבר שבו הפריצה בפועל נוגעת ב-trigger
        entry_price = float(entry_trigger[ptr])
        sl_level = entry_price - stop_loss_pts

        # Stop Loss או SMA20 Distance Exit - מי שקורה קודם (ראו
        # _find_first_sl_or_distance_exit וסדר-העדיפות בתיקו בדוקסטרינג).
        # peak_so_far=0.0: תחילת המעקב אחר peak היא fill_i+1 (הבר הראשון
        # שנבדק), לא הבר הקודם - אותה מוסכמה בדיוק כמו stage1 בשני המנועים
        # האחרים (שגם הם מתחילים לבדוק מ-fill_i+1, לא מ-fill_i עצמו).
        exit_i_opt, _peak = _find_first_sl_or_distance_exit(
            low, distance, fill_i + 1, n, sl_level, peak_distance_pts, exit_distance_pts, 0.0
        )

        if exit_i_opt is None:
            exit_i = n - 1
            exit_price = float(close[exit_i])
        elif low[exit_i_opt] <= sl_level:
            exit_i = exit_i_opt
            exit_price = sl_level
        else:
            exit_i = exit_i_opt
            exit_price = float(close[exit_i])

        entry_times.append(times[fill_i])
        exit_times.append(times[exit_i])
        entry_prices.append(entry_price)
        exit_prices.append(exit_price)
        entry_fill_idxs.append(fill_i)
        exit_idxs.append(exit_i)

        # מדלגים לאירוע-הכניסה הבא *אחרי* שהעסקה הזו נסגרה - בלעדיות, אותה
        # מוסכמה בדיוק כמו שני המנועים האחרים.
        ptr += 1
        while ptr < n_events and entry_signal_idx[ptr] <= exit_i:
            ptr += 1

    n_trades = len(entry_prices)
    entry_prices_arr = np.asarray(entry_prices, dtype=float)
    exit_prices_arr = np.asarray(exit_prices, dtype=float)
    entry_idx_arr = np.asarray(entry_fill_idxs, dtype=np.int64)
    exit_idx_arr = np.asarray(exit_idxs, dtype=np.int64)

    pnl = (exit_prices_arr - entry_prices_arr) * size * multiplier
    commission_total = float(commission_per_contract) * size * 2.0
    pnl = pnl - commission_total

    return_frac = np.divide(
        exit_prices_arr - entry_prices_arr, entry_prices_arr,
        out=np.zeros(n_trades), where=entry_prices_arr != 0,
    )

    # Equity מלא לכל בר (mark-to-market על עמדה פתוחה) - אותה טכניקה בדיוק
    # כמו שני המנועים האחרים.
    position_delta = np.zeros(n)
    np.add.at(position_delta, entry_idx_arr, 1.0)
    np.add.at(position_delta, exit_idx_arr, -1.0)
    position_flag = np.cumsum(position_delta)

    entry_price_series = pd.Series(np.nan, index=np.arange(n))
    entry_price_series.iloc[entry_idx_arr] = entry_prices_arr
    entry_price_ffilled = entry_price_series.ffill().to_numpy()
    unrealized = np.where(position_flag > 0, (close - entry_price_ffilled) * size * multiplier, 0.0)

    realized_pnl_step = np.zeros(n)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n else 0.0

    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0

    first_close = float(close[0]) if n else 0.0
    last_close = float(close[-1]) if n else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(entry_times),
        "ExitTime": pd.to_datetime(exit_times),
        "EntryPrice": entry_prices_arr,
        "ExitPrice": exit_prices_arr,
        "Size": np.full(n_trades, size),  # תמיד long
        "PnL": pnl,
        "ReturnPct": return_frac,
    })

    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }


# ================================================ hammer_swing_exit
# מנוע עצמאי לגמרי (כפילות מכוונת מול שאר המנועים בקובץ - כל אסטרטגיה
# מובנית כאן היא פונקציה נפרדת, לא שיתוף קוד עם דגלים). כניסה: hammer/
# strong-bullish -> פריצה ב-close של הבר הבא, ואותו Stop Loss כמו שאר
# המנועים - אבל היציאה השנייה היא סטופ-נגרר מבוסס מבנה-מחיר: "swing low
# break" (הבר הנוכחי שובר מתחת ל-low של הבר *שלפניו*, לא מרחק קבוע
# מהכניסה) - וה-Break Even אופציונלי (USE_BREAK_EVEN), כדי לאפשר להשוות
# תוצאות עם/בלי Break Even.
HAMMER_SWING_EXIT_CODE = """\
# strategy: hammer_swing_exit
# Signal candle sets a breakout trigger = signal bar's high + 1 tick.
# Signal shape - EITHER of two bullish-reversal patterns qualifies:
#   Hammer: upper_wick <= 10% of range AND lower_wick >= 60% of range AND
#     close >= open AND body > 0.
#   Strong bullish: close >= open AND body >= 40% of range AND
#     lower_wick >= 20% of range AND upper_wick <= 15% of range.
# Extra filter: abs(close-open) <= MAX_BODY_PTS on the signal candle itself
#   (applies to both shapes). No volatility or time-of-day entry filter.
# Long entry: only if the very next bar's close crosses above the trigger -
#             single-bar stop order, not an open-ended wait. Fill price is
#             the trigger itself, not the next bar's open.
# Exit - whichever comes first:
#   1. Stop Loss: price drops STOP_LOSS_PTS below entry price. This is the
#      INITIAL stop only - see Break Even below, which can replace it.
#   2. Swing Low Exit: on any bar after entry, if that bar's LOW breaks
#      below the PREVIOUS bar's LOW, exit at that bar's CLOSE. A trailing
#      stop based on price structure, not a fixed distance from entry.
#   3. Break Even (optional - see USE_BREAK_EVEN): once price rises
#      BREAK_EVEN_PTS above entry, the stop moves from STOP_LOSS_PTS below
#      entry up to breakeven (entry price itself) - the trade can then only
#      exit at breakeven or better. When USE_BREAK_EVEN is False, this step
#      is skipped entirely: only Stop Loss and Swing Low Exit apply.
STOP_LOSS_PTS = 5       # input
MAX_BODY_PTS = 7        # input
BREAK_EVEN_PTS = 10     # input
USE_BREAK_EVEN = False  # input
"""


def run_hammer_swing_exit_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                   size: float = 1.0,
                                   multiplier: float = 1.0,
                                   slippage_ticks: float = 0.0,
                                   commission_per_contract: float = 0.0,
                                   market_order: bool = True,
                                   tick_size: float = MNQ_TICK_SIZE,
                                   stop_loss_pts: float = 5.0,
                                   max_body_pts: float = 7.0,
                                   break_even_pts: float = 10.0,
                                   use_break_even: bool = True,
                                   debug_log_hammers: bool = False) -> dict:
    """long-only, וקטורי לגמרי - עצמאי לחלוטין (כפילות מכוונת, לא שיתוף קוד
    עם דגלים - כל מנוע מובנה בקובץ הזה הוא פונקציה עצמאית).

    שלבים:
    1-2. זיהוי-סיגנל וכניסה: hammer/strong-bullish -> trigger=high+tick ->
       כניסה כש-close של הבר הבא >= trigger.
    3. יציאה - שלושה תנאים, מי שקורה קודם:
       - Stop Loss: sl_level = entry_price - stop_loss_pts, מול ה-low.
       - Swing Low Exit ("סטופ נגרר מבוסס מבנה"): swing_low_break[i] =
         low[i] < low[i-1] (i>=1; אין "בר קודם" ל-i=0, False שם) - מחושב
         מראש על כל המערך, לא תלוי בעסקה הספציפית.
         יציאה ב-Close של הבר שבו זה קרה.
       - Break Even: רק אם use_break_even=True - חיפוש דו-שלבי
         (_find_first_sl_exit_signal_or_arm ואז שלב 2 אחרי armed), עם
         swing_low_break כתנאי-היציאה השני. כש-use_break_even=False השלב
         הזה לא קיים בכלל: מחפשים ישירות עם _find_first_stop_or_exit_signal
         (Stop Loss + Swing Low Exit בלבד, בלי arm_level/high בכלל) - שלב
         יחיד, לא שניים.
    4. הלולאה היחידה היא על אירועי-פריצה, ובלעדיות - אותו סדר-גודל של זמן
       ריצה (שניות בודדות על 2.5 מיליון ברים) כמו שאר המנועים.
    """
    if df is None or len(df) < 3:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    times = df.index.to_numpy()
    open_ = df["Open"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    n = len(close)

    rng = high - low
    body = np.abs(close - open_)
    lower_wick = np.minimum(open_, close) - low
    upper_wick = high - np.maximum(open_, close)
    green = close >= open_

    body_ok = body <= max_body_pts  # נר-ענק פסול, בלי קשר לצורה היחסית-לטווח - חל על שני הסוגים

    is_hammer_shape = (
        (upper_wick <= 0.1 * rng) & (lower_wick >= 0.6 * rng)
        & (body > 0) & green & body_ok
    )
    is_strong_bullish_shape = (
        green & (body >= 0.4 * rng)
        & (lower_wick >= 0.2 * rng) & (upper_wick <= 0.15 * rng)
        & (body > 0) & body_ok
    )
    is_signal_shape = is_hammer_shape | is_strong_bullish_shape

    idx_all = np.arange(n)
    is_hammer = is_signal_shape & (idx_all <= n - 2)  # צריך "בר הבא" קיים כדי לבדוק פריצה

    hammer_idx = np.flatnonzero(is_hammer)

    if debug_log_hammers:
        for i in hammer_idx:
            kind = "hammer" if is_hammer_shape[i] else "strong_bullish"
            print(
                f"[hammer-swing-exit-debug] idx={i} time={times[i]} type={kind} "
                f"O={open_[i]} H={high[i]} L={low[i]} C={close[i]} "
                f"rng={rng[i]:.4f} upper_wick={upper_wick[i]:.4f} "
                f"lower_wick={lower_wick[i]:.4f} body={body[i]:.4f} "
                f"close>=open:{bool(green[i])}",
                flush=True,
            )

    trigger_at_hammer = high[hammer_idx] + tick_size
    # פריצה: רק close של בר-המילוי חייב להגיע ל-trigger - גורר high>=trigger
    # אוטומטית (close<=high תמיד), אז אין תנאי נפרד על ה-high.
    breakout_hit = close[hammer_idx + 1] >= trigger_at_hammer
    entry_signal_idx = hammer_idx[breakout_hit]  # אינדקס ה-hammer עצמו (לא בר-המילוי)
    entry_trigger = trigger_at_hammer[breakout_hit]

    # Swing Low Exit: הבר הנוכחי שובר מתחת ל-low של הבר שלפניו - מחושב מראש
    # על כל המערך, לא תלוי בעסקה הספציפית (אותה מוסכמה בדיוק כמו
    # inv_hammer_exit_trigger בשני המנועים האחרים). אין "בר קודם" ל-i=0.
    swing_low_break = np.zeros(n, dtype=bool)
    swing_low_break[1:] = low[1:] < low[:-1]

    n_events = len(entry_signal_idx)

    entry_times, exit_times = [], []
    entry_prices, exit_prices = [], []
    entry_fill_idxs, exit_idxs = [], []

    ptr = 0
    while ptr < n_events:
        hammer_i = int(entry_signal_idx[ptr])
        fill_i = hammer_i + 1  # הבר שבו הפריצה בפועל נוגעת ב-trigger
        entry_price = float(entry_trigger[ptr])
        sl_level = entry_price - stop_loss_pts

        if use_break_even:
            arm_level = entry_price + break_even_pts
            stage1_i = _find_first_sl_exit_signal_or_arm(low, high, swing_low_break,
                                                         fill_i + 1, n, sl_level, arm_level)

            if stage1_i is None:
                exit_i = n - 1
                exit_price = float(close[exit_i])
            elif low[stage1_i] <= sl_level:
                exit_i = stage1_i
                exit_price = sl_level
            elif swing_low_break[stage1_i]:
                exit_i = stage1_i
                exit_price = float(close[exit_i])
            elif low[stage1_i] <= entry_price:
                exit_i = stage1_i
                exit_price = entry_price
            else:
                stage2_i = _find_first_stop_or_exit_signal(low, swing_low_break,
                                                           stage1_i + 1, n, entry_price)
                if stage2_i is None:
                    exit_i = n - 1
                    exit_price = float(close[exit_i])
                else:
                    exit_i = stage2_i
                    be_hit_here = low[exit_i] <= entry_price
                    exit_price = entry_price if be_hit_here else float(close[exit_i])
        else:
            # Break Even מבוטל לגמרי (USE_BREAK_EVEN=False) - Stop Loss +
            # Swing Low Exit בלבד, שלב יחיד, בלי arm_level/high בכלל.
            found_i = _find_first_stop_or_exit_signal(low, swing_low_break,
                                                      fill_i + 1, n, sl_level)
            if found_i is None:
                exit_i = n - 1
                exit_price = float(close[exit_i])
            elif low[found_i] <= sl_level:
                exit_i = found_i
                exit_price = sl_level
            else:
                exit_i = found_i
                exit_price = float(close[exit_i])

        entry_times.append(times[fill_i])
        exit_times.append(times[exit_i])
        entry_prices.append(entry_price)
        exit_prices.append(exit_price)
        entry_fill_idxs.append(fill_i)
        exit_idxs.append(exit_i)

        # מדלגים לאירוע-הכניסה הבא *אחרי* שהעסקה הזו נסגרה - בלעדיות.
        ptr += 1
        while ptr < n_events and entry_signal_idx[ptr] <= exit_i:
            ptr += 1

    n_trades = len(entry_prices)
    entry_prices_arr = np.asarray(entry_prices, dtype=float)
    exit_prices_arr = np.asarray(exit_prices, dtype=float)
    entry_idx_arr = np.asarray(entry_fill_idxs, dtype=np.int64)
    exit_idx_arr = np.asarray(exit_idxs, dtype=np.int64)

    pnl = (exit_prices_arr - entry_prices_arr) * size * multiplier
    commission_total = float(commission_per_contract) * size * 2.0
    pnl = pnl - commission_total

    return_frac = np.divide(
        exit_prices_arr - entry_prices_arr, entry_prices_arr,
        out=np.zeros(n_trades), where=entry_prices_arr != 0,
    )

    position_delta = np.zeros(n)
    np.add.at(position_delta, entry_idx_arr, 1.0)
    np.add.at(position_delta, exit_idx_arr, -1.0)
    position_flag = np.cumsum(position_delta)

    entry_price_series = pd.Series(np.nan, index=np.arange(n))
    entry_price_series.iloc[entry_idx_arr] = entry_prices_arr
    entry_price_ffilled = entry_price_series.ffill().to_numpy()
    unrealized = np.where(position_flag > 0, (close - entry_price_ffilled) * size * multiplier, 0.0)

    realized_pnl_step = np.zeros(n)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n else 0.0

    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0

    first_close = float(close[0]) if n else 0.0
    last_close = float(close[-1]) if n else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(entry_times),
        "ExitTime": pd.to_datetime(exit_times),
        "EntryPrice": entry_prices_arr,
        "ExitPrice": exit_prices_arr,
        "Size": np.full(n_trades, size),  # תמיד long
        "PnL": pnl,
        "ReturnPct": return_frac,
    })

    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }


# ================================================ down_streak_reversion
# מנוע עצמאי לגמרי (כפילות מכוונת, לא שיתוף קוד עם דגלים - כל מנוע מובנה
# בקובץ הזה הוא פונקציה נפרדת). המנוע *הפשוט* ביותר מבין המובנים כאן: יציאה
# טהורה מבוססת-זמן (בלי Stop Loss/יעד/trailing) - אין צורך בשום חיפוש
# חלון-גדל (_find_first_*), כי אינדקס-היציאה של כל עסקה ידוע מיד ברגע
# הכניסה (entry_idx+hold_bars), לא תלוי בשום דבר שקורה אחר-כך במחיר. נבחר
# ב-app.py:run_or_switch לפי סימון "# strategy: down_streak_reversion".
DOWN_STREAK_REVERSION_CODE = """\
# strategy: down_streak_reversion
# Down bar at i: close[i] < low[i-1] (i=0 has no prior bar -> not a down bar).
# Down streak of length STREAK_LENGTH: exactly STREAK_LENGTH consecutive down
#   bars, bounded by non-down bars on both sides (the bar right before the
#   streak is NOT a down bar, and the streak is broken by the very next bar -
#   caught the moment it ends, not mid-run).
# Long entry: at the OPEN of the bar immediately after the streak ends -
#             unconditional (not a stop/trigger order like the hammer
#             strategies - always fills).
# Exit - depends on USE_PRIOR_LOW_EXIT:
#   OFF (default): purely time-based - close the position at the CLOSE of the
#     bar HOLD_BARS bars after the entry bar (HOLD_BARS=1 exits one bar after
#     entry). This is the only exit condition unless USE_STOP_LOSS is also on.
#   ON: REPLACES the time exit. Exit as soon as a bar's LOW trades below the
#     LOW of the bar right before it (intrabar touch) - exit at that broken
#     level (the previous bar's low), not at the close. The level trails:
#     each new bar is compared to the one just before it. If it never
#     triggers, the position is held to the close of the last available bar.
# Optional stop-loss (USE_STOP_LOSS, works alongside whichever exit above is
#   active): if price trades STOP_LOSS_PTS points below the entry price
#   (intrabar touch), exit at that stop level. If the stop and the other
#   exit would both trigger on the same bar, the stop takes priority
#   (worst-case fill assumption).
# Only one position open at a time: a streak that completes while a position
# is already open is skipped entirely (not queued).
# Optional entry filter (USE_VOLATILITY_FILTER): only affects WHICH streak
#   signals are taken - never the entry price, the exit logic, or anything
#   else. Volatility = standard deviation of the last 20 one-minute returns
#   (return[i] = close[i]/close[i-1]-1), using the 20 bars up to and
#   including the streak-end bar (the bar right before entry) - no look-ahead
#   into the entry bar itself. When ON, a streak signal is skipped entirely
#   (not queued, not delayed) if that volatility is below
#   VOLATILITY_THRESHOLD. When OFF, every streak signal is taken, exactly as
#   without this filter.
STREAK_LENGTH = 3              # input
HOLD_BARS = 1                  # input
USE_PRIOR_LOW_EXIT = True      # input
USE_STOP_LOSS = False          # input
STOP_LOSS_PTS = 5              # input
USE_VOLATILITY_FILTER = True   # input
VOLATILITY_THRESHOLD = 0.0004  # input
"""


def run_down_streak_reversion_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                       size: float = 1.0,
                                       multiplier: float = 1.0,
                                       slippage_ticks: float = 0.0,
                                       commission_per_contract: float = 0.0,
                                       market_order: bool = True,
                                       tick_size: float = MNQ_TICK_SIZE,
                                       streak_length: int = 3,
                                       hold_bars: int = 1,
                                       use_prior_low_exit: bool = False,
                                       use_stop_loss: bool = False,
                                       stop_loss_pts: float = 5.0,
                                       use_volatility_filter: bool = True,
                                       volatility_threshold: float = 0.0004,
                                       debug_log_streaks: bool = False) -> dict:
    """long-only, וקטורי לגמרי - עצמאי לחלוטין. ראו הערת המודול למעלה: זה
    היה המנוע הפשוט ביותר מבין המובנים כאן (יציאה תנאי-זמן טהור בלבד) -
    עדיין נכון כשברירות-המחדל של שני הדגלים החדשים (use_prior_low_exit,
    use_stop_loss) כבויות: הענף הזה (ראו למטה) זהה שורה-בשורה למה שהיה כאן
    לפני ההוספה, כדי לא לשנות שום התנהגות קיימת.

    שלבים:
    1. down bar: close[i] < low[i-1] (i=0 - False, אין בר קודם) - מחושב
       וקטורית פעם אחת על כל המערך.
    2. down streak: אורך-רצף-רצוף וקטורי (runlen[i] = i - last_non_down_idx,
       טריק "האינדקס-הלא-אדום האחרון" + np.maximum.accumulate - אותה טכניקה
       שכבר שימשה בניתוחי-המחקר הנפרדים על האסטרטגיה הזו). streak-end בדיוק
       באורך streak_length: runlen[e]==streak_length (מבטיח אוטומטית
       שהבר-לפני-הרצף אינו down - זו הבניית runlen עצמה, לא בדיקה נפרדת)
       *וגם* הבר הבא (e+1) אינו down (runlen[e+1]==0) - "נתפס ברגע שהוא
       נגמר", לא נר-אמצע של רצף ארוך יותר.
    3. כניסה: ב-open של הבר מיד אחרי streak-end (e+1), ללא תנאי (לא
       הזמנת-stop כמו המנועים האחרים - כניסה מיידית, בדיוק כמו
       run_fast_sma_crossover_backtest).
    4. יציאה - תלוי בדגלים (ברירת המחדל של שניהם - False):
       - use_prior_low_exit=False, use_stop_loss=False (ברירת המחדל, ההתנהגות
         המקורית): exit_idx = entry_idx + hold_bars בדיוק, יציאה ב-Close של
         אותו בר - בלי שום חיפוש-חלון, קוד זהה למה שהיה כאן לפני התכונה הזו.
       - use_stop_loss=True בלבד: אותו יציאת-זמן קבועה כמו למעלה, אבל נבדק
         first-hit של low<=sl_level בחלון *חסום* [fill_i+1, fill_i+hold_i] -
         אם נמצא, יציאה מוקדמת ב-sl_level; אחרת ממשיכים כרגיל ליציאת-הזמן.
         חלון קטן וידוע-מראש (hold_bars) - לא צריך את טכניקת-הצ'אנקים-הגדלים.
       - use_prior_low_exit=True (עם/בלי use_stop_loss): מחליף לגמרי את
         יציאת-הזמן. prior_low_break[i] = low[i] < low[i-1] (i>=1, אחרת
         False) - מערך סטטי, לא תלוי-עסקה, מחושב פעם אחת על כל המערך (אותה
         מוסכמה בדיוק כמו swing_low_break ב-run_hammer_swing_exit_backtest).
         מחפשים first-hit ב-_find_first_stop_or_exit_signal (כבר קיימת,
         משמשת גם את מנועי-ה-hammer) בחלון *לא-חסום* [fill_i+1, n) -
         sl_level=entry_price-stop_loss_pts אם use_stop_loss, אחרת -inf (כדי
         שתנאי ה-Stop Loss בתוך הפונקציה המשותפת לעולם לא יתקיים). בתיקו על
         אותו בר - ה-Stop Loss מנצח (low[i]<=sl_level נבדק קודם), בדיוק כפי
         שהתבקש. יציאה: אם ה-Stop Loss ניצח - ב-sl_level; אחרת -
         ב-low[i-1] (הרמה שנשברה בפועל, לא ה-close של הבר). לא נמצא כלל עד
         סוף הנתונים - מחזיקים עד ה-Close של הבר האחרון (אותה מוסכמה בדיוק
         כמו מנועי ה-hammer כש-_find_first_stop_or_exit_signal מחזירה None).
    5. בלעדיות: אותה מוסכמה בדיוק כמו שאר המנועים - מדלגים על אירוע-כניסה
       הבא כל עוד entry_idx שלו <= exit_idx של העסקה הפתוחה.

    סינון-כניסה אופציונלי (use_volatility_filter, ברירת המחדל True): מיושם
    *לפני* לולאת-העסקאות, כמסכה על entry_signal_idx בלבד - לא נוגע במחיר-
    כניסה, ביציאה, או בכל דבר אחר בהמשך. volatility = סטיית-התקן (ddof=1,
    ברירת המחדל של pandas) של 20 התשואות-של-דקה האחרונות (תשואה[i] =
    close[i]/close[i-1]-1), על החלון המסתיים *בבר-סוף-הרצף* (fill_i-1, הבר
    ממש לפני הכניסה) - בדיוק "20 הברים עד ובכולל בר-סוף-הרצף", בלי הצצה
    לתוך בר-הכניסה עצמו. מחושב וקטורית פעם אחת על כל המערך
    (pandas rolling(20).std(), אותה טכניקה בדיוק כמו std_before_20 ב-
    run_hammer_breakout_backtest) ואז נבדק per-candidate על ידי אינדוקס
    ב-entry_signal_idx-1. NaN (פחות מ-20 ברים לפניו - רק ממש בתחילת
    ההיסטוריה) מוחלף ב--inf לפני ההשוואה - סיגנל כזה נכשל בסינון (לא ניתן
    לאשר שהוא עומד בסף, אז נפסל) כשהדגל דלוק. כש-use_volatility_filter=False,
    entry_signal_idx לא נוגע בכלל - זהה לחלוטין למה שהיה כאן לפני התכונה הזו.

    עלויות: בשונה מהמנועים מבוססי-hammer (שם מחיר-הכניסה/היציאה מוגדר
    כרמת-סף/סגירה מדויקת לפי הדרישה, ולכן slippage לא מוחל בהם בכלל) -
    כאן הכניסה היא מילוי-שוק בלתי-מותנה ב-open, מבנית זהה לגמרי לכניסה
    ב-run_fast_sma_crossover_backtest - אז slippage_ticks מוחל כאן באותה
    צורה בדיוק (רק על הזמנת Market; Limit ממלאת במחיר המבוקש בהגדרה, בלי
    סליפג'). הערה: slippage מוחל *אחרי* קביעת exit_price (לרבות sl_level/
    prior-low level) - אותה מוסכמה בדיוק כמו הענף המקורי, לא שונה כאן.
    """
    if df is None or len(df) < int(streak_length) + 2:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    times = df.index.to_numpy()
    open_ = df["Open"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    n = len(close)

    down = np.zeros(n, dtype=bool)
    down[1:] = close[1:] < low[:-1]

    idx_all = np.arange(n)
    last_non_down = np.maximum.accumulate(np.where(~down, idx_all, -1))
    runlen = idx_all - last_non_down

    streak_len_i = int(streak_length)
    hold_i = int(hold_bars)

    is_streak_end = (
        (idx_all + 1 < n) & (runlen == streak_len_i)
        & (runlen[np.clip(idx_all + 1, 0, n - 1)] == 0)
    )
    streak_end_idx = np.flatnonzero(is_streak_end)

    if debug_log_streaks:
        for e in streak_end_idx:
            nxt = times[e + 1] if e + 1 < n else None
            print(f"[down-streak-debug] streak_end_idx={e} time={times[e]} "
                  f"runlen={runlen[e]} entry_bar_time={nxt}", flush=True)

    entry_signal_idx = streak_end_idx + 1                     # הבר שבו נכנסים (open שלו) - לא streak_end עצמו
    entry_signal_idx = entry_signal_idx[entry_signal_idx + hold_i < n]  # בר-היציאה חייב להתקיים

    if use_volatility_filter:
        # סינון-כניסה אופציונלי - ראו דוקסטרינג. מסכה על entry_signal_idx
        # בלבד, לפני לולאת-העסקאות - לא משנה מחיר-כניסה/יציאה של שום עסקה
        # שכן נכנסת, רק מסיר מועמדים. וקטורי פעם אחת על כל המערך.
        ret = pd.Series(close).pct_change()
        vol20 = ret.rolling(window=20, min_periods=20).std().to_numpy()
        vol20_filled = np.nan_to_num(vol20, nan=-np.inf)  # אין-מספיק-היסטוריה -> נכשל בסינון
        # ה-20 ברים "עד ובכולל בר-סוף-הרצף" = fill_i-1 (הבר ממש לפני הכניסה) -
        # entry_signal_idx-1 בדיוק, בלי הצצה לתוך בר-הכניסה עצמו.
        vol_at_streak_end = vol20_filled[entry_signal_idx - 1]
        entry_signal_idx = entry_signal_idx[vol_at_streak_end >= float(volatility_threshold)]

    n_events = len(entry_signal_idx)

    # prior_low_break: מערך סטטי, לא תלוי-עסקה, מחושב פעם אחת - אותה מוסכמה
    # בדיוק כמו swing_low_break ב-run_hammer_swing_exit_backtest. רלוונטי רק
    # כש-use_prior_low_exit=True (ראו דוקסטרינג) - מחושב בכל מקרה (זול,
    # וקטורי) כדי לא להסתעף בקוד לפי הדגל בשלב הזה.
    prior_low_break = np.zeros(n, dtype=bool)
    prior_low_break[1:] = low[1:] < low[:-1]

    use_prior_low_exit_b = bool(use_prior_low_exit)
    use_stop_loss_b = bool(use_stop_loss)
    stop_loss_pts_f = float(stop_loss_pts)

    entry_times, exit_times = [], []
    entry_prices, exit_prices = [], []
    entry_fill_idxs, exit_idxs = [], []

    ptr = 0
    while ptr < n_events:
        fill_i = int(entry_signal_idx[ptr])   # כניסה ב-open של הבר הזה, בלי תנאי
        entry_price = float(open_[fill_i])
        sl_level = entry_price - stop_loss_pts_f

        if use_prior_low_exit_b:
            # מחליף לגמרי את יציאת-הזמן - חלון *לא-חסום* עד סוף הנתונים.
            # sl_level אמיתי רק אם use_stop_loss; אחרת -inf כדי שהתנאי
            # low<=sl_level בתוך הפונקציה המשותפת לעולם לא יתקיים.
            search_sl_level = sl_level if use_stop_loss_b else -np.inf
            exit_i_opt = _find_first_stop_or_exit_signal(
                low, prior_low_break, fill_i + 1, n, search_sl_level
            )
            if exit_i_opt is None:
                exit_i = n - 1
                exit_price = float(close[exit_i])
            elif use_stop_loss_b and low[exit_i_opt] <= sl_level:
                # תיקו על אותו בר - ה-Stop Loss מנצח (worst-case fill), בדיוק כפי שהתבקש.
                exit_i = exit_i_opt
                exit_price = sl_level
            else:
                exit_i = exit_i_opt
                exit_price = float(low[exit_i - 1])  # הרמה שנשברה בפועל, לא ה-close של הבר
        elif use_stop_loss_b:
            # יציאת-הזמן הרגילה נשארת, אבל נבדק first-hit של הסטופ בחלון
            # *חסום* [fill_i+1, fill_i+hold_i] - חלון קטן וידוע-מראש, בלי
            # צורך בטכניקת-הצ'אנקים-הגדלים.
            exit_i = fill_i + hold_i
            window_low = low[fill_i + 1: exit_i + 1]
            hit = window_low <= sl_level
            if hit.any():
                exit_i = fill_i + 1 + int(np.argmax(hit))
                exit_price = sl_level
            else:
                exit_price = float(close[exit_i])
        else:
            # ברירת המחדל המקורית - זהה שורה-בשורה למה שהיה כאן לפני התכונה הזו.
            exit_i = fill_i + hold_i
            exit_price = float(close[exit_i])     # תנאי-יציאה יחיד: מבוסס-זמן בלבד

        entry_times.append(times[fill_i])
        exit_times.append(times[exit_i])
        entry_prices.append(entry_price)
        exit_prices.append(exit_price)
        entry_fill_idxs.append(fill_i)
        exit_idxs.append(exit_i)

        # מדלגים לאירוע-הכניסה הבא *אחרי* שהעסקה הזו נסגרה - בלעדיות, אותה
        # מוסכמה בדיוק כמו שאר המנועים.
        ptr += 1
        while ptr < n_events and entry_signal_idx[ptr] <= exit_i:
            ptr += 1

    n_trades = len(entry_prices)
    raw_entry_prices_arr = np.asarray(entry_prices, dtype=float)
    raw_exit_prices_arr = np.asarray(exit_prices, dtype=float)
    entry_idx_arr = np.asarray(entry_fill_idxs, dtype=np.int64)
    exit_idx_arr = np.asarray(exit_idxs, dtype=np.int64)

    # סליפג': מוחל רק על הזמנת Market (ראו דוקסטרינג) - מחיר-כניסה גרוע יותר
    # (גבוה יותר), מחיר-יציאה גרוע יותר (נמוך יותר) - אותה מוסכמה בדיוק כמו
    # run_fast_sma_crossover_backtest.
    slippage_amount = (float(slippage_ticks) * float(tick_size)) if market_order else 0.0
    entry_prices_arr = raw_entry_prices_arr + slippage_amount
    exit_prices_arr = raw_exit_prices_arr - slippage_amount

    pnl = (exit_prices_arr - entry_prices_arr) * size * multiplier
    commission_total = float(commission_per_contract) * size * 2.0
    pnl = pnl - commission_total

    return_frac = np.divide(
        exit_prices_arr - entry_prices_arr, entry_prices_arr,
        out=np.zeros(n_trades), where=entry_prices_arr != 0,
    )

    # Equity מלא לכל בר (mark-to-market על עמדה פתוחה) - אותה טכניקה בדיוק
    # כמו שאר המנועים.
    position_delta = np.zeros(n)
    np.add.at(position_delta, entry_idx_arr, 1.0)
    np.add.at(position_delta, exit_idx_arr, -1.0)
    position_flag = np.cumsum(position_delta)

    entry_price_series = pd.Series(np.nan, index=np.arange(n))
    entry_price_series.iloc[entry_idx_arr] = entry_prices_arr
    entry_price_ffilled = entry_price_series.ffill().to_numpy()
    unrealized = np.where(position_flag > 0, (close - entry_price_ffilled) * size * multiplier, 0.0)

    realized_pnl_step = np.zeros(n)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n else 0.0

    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0

    first_close = float(close[0]) if n else 0.0
    last_close = float(close[-1]) if n else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(entry_times),
        "ExitTime": pd.to_datetime(exit_times),
        "EntryPrice": entry_prices_arr,
        "ExitPrice": exit_prices_arr,
        "Size": np.full(n_trades, size),  # תמיד long
        "PnL": pnl,
        "ReturnPct": return_frac,
    })

    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }


# ================================================ overnight_val_reversion - תצוגה בלבד
# פונקציה עצמאית נוספת (כפילות מכוונת, אותה מוסכמה כמו כל מנוע בקובץ הזה) -
# מחשבת את אותם POC/VAH/VAL של חלון-הלילה שה-strategy למעלה משתמש בהם, אבל
# בשביל אינדיקטור-תצוגה בלבד (ראו app.py:/api/overnight_levels ו-
# assets/indicators.js) - לא נקראת על ידי run_overnight_val_reversion_backtest
# ולא משפיעה עליו בשום צורה (ואין לה גישה/יכולת לשלוח הזמנות - מחזירה רק
# מספרים). קיימת בנפרד כדי לא לגעת במנוע-האסטרטגיה הקיים בכלל.
def compute_daily_overnight_value_areas(df: pd.DataFrame) -> pd.DataFrame:
    """מחזירה DataFrame אחד-לכל-יום (אינדקס: תאריך היום, tz-naive, שעון ET) עם
    העמודות poc/val/vah/poc_position (כמו בסטרטגיה) ו-rth_open_time/
    rth_close_time (חותמות-הזמן המדויקות של הבר הראשון/אחרון ב-RTH של אותו
    יום - נחוצות כדי לדעת היכן לצייר כל קו). ימים בלי סשן RTH, או בלי חלון-
    לילה קודם (היום הראשון בנתונים), או עם Value Area מנוונת (VAH==VAL) -
    פשוט לא מופיעים בתוצאה.

    האלגוריתם זהה לזה שבתוך run_overnight_val_reversion_backtest (bins של 5
    נקודות, נפח לפי Close, הרחבת Value Area בצעד-בין-יחיד עד 70% מהנפח,
    העדפת הבין העליון בתיקו) - קוד נפרד (לא קריאה לפונקציה המשותפת), באותה
    מוסכמה של כפילות-מכוונת כמו שאר הקובץ, כדי לא לגעת במנוע הקיים. אומת
    במפורש מול תוצאות המנוע עצמו (EntryPrice בפועל, עם slippage=0) בסקריפט
    בדיקה נפרד - לא רק "אותו קוד בערך".
    """
    if df is None or len(df) < 2:
        return pd.DataFrame(columns=["poc", "val", "vah", "poc_position",
                                     "rth_open_time", "rth_close_time"])

    BIN_WIDTH = 5.0
    VALUE_AREA_PCT = 0.70
    RTH_START_MIN = 9 * 60 + 30
    RTH_END_MIN = 16 * 60

    idx = df.index
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    volume = df["Volume"].to_numpy(dtype=float)
    times = idx.to_numpy()
    n = len(close)

    minutes_of_day = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
    rth_mask = (minutes_of_day >= RTH_START_MIN) & (minutes_of_day < RTH_END_MIN)
    day_label = idx.normalize()

    rth_positions = np.flatnonzero(rth_mask)
    if len(rth_positions) == 0:
        return pd.DataFrame(columns=["poc", "val", "vah", "poc_position",
                                     "rth_open_time", "rth_close_time"])
    rth_series = pd.Series(rth_positions, index=pd.Index(day_label[rth_mask], name="day"))
    rth_idx_by_day: dict = {d: g.to_numpy() for d, g in rth_series.groupby(level=0, observed=True)}
    sorted_days = sorted(rth_idx_by_day.keys())

    day_code = {d: i for i, d in enumerate(sorted_days)}
    overnight_day_code = np.full(n, -1, dtype=np.int64)
    for i in range(1, len(sorted_days)):
        day = sorted_days[i]
        prior_day = sorted_days[i - 1]
        start_pos = int(rth_idx_by_day[prior_day][-1])
        end_pos = int(rth_idx_by_day[day][0])
        if end_pos > start_pos + 1:
            overnight_day_code[start_pos + 1:end_pos] = day_code[day]

    bin_idx = np.floor(close / BIN_WIDTH).astype(np.int64)
    valid_overnight = overnight_day_code >= 0
    vp = pd.DataFrame({
        "day_code": overnight_day_code[valid_overnight],
        "bin_idx": bin_idx[valid_overnight],
        "volume": volume[valid_overnight],
    })
    vol_by_bin = vp.groupby(["day_code", "bin_idx"], observed=True)["volume"].sum()

    rows = []
    for dc, day_vols in vol_by_bin.groupby(level=0, observed=True):
        bin_vol = {b: v for (_, b), v in day_vols.items()}
        total_vol = sum(bin_vol.values())
        poc_bin = max(bin_vol, key=bin_vol.get)
        poc_price = poc_bin * BIN_WIDTH + BIN_WIDTH / 2
        lo = hi = poc_bin
        cum = bin_vol[poc_bin]
        target = VALUE_AREA_PCT * total_vol
        while cum < target:
            next_lo = lo - 1 if (lo - 1) in bin_vol else None
            next_hi = hi + 1 if (hi + 1) in bin_vol else None
            if next_lo is None and next_hi is None:
                break
            elif next_lo is None:
                hi = next_hi
                cum += bin_vol[next_hi]
            elif next_hi is None:
                lo = next_lo
                cum += bin_vol[next_lo]
            elif bin_vol[next_hi] >= bin_vol[next_lo]:
                hi = next_hi
                cum += bin_vol[next_hi]
            else:
                lo = next_lo
                cum += bin_vol[next_lo]
        val_price = lo * BIN_WIDTH
        vah_price = hi * BIN_WIDTH + BIN_WIDTH
        if vah_price == val_price:
            continue  # Value Area מנוונת - לא כלולה (אותה מוסכמה כמו הסטרטגיה)
        day = sorted_days[dc]
        day_rth_idx = rth_idx_by_day[day]
        rows.append({
            "day": day, "poc": poc_price, "val": val_price, "vah": vah_price,
            "poc_position": (poc_price - val_price) / (vah_price - val_price),
            "rth_open_time": times[day_rth_idx[0]], "rth_close_time": times[day_rth_idx[-1]],
        })

    if not rows:
        return pd.DataFrame(columns=["poc", "val", "vah", "poc_position",
                                     "rth_open_time", "rth_close_time"])
    return pd.DataFrame(rows).set_index("day").sort_index()


# סגול אחיד לכניסה וליציאה - בדיוק כמו חצי הכניסה/יציאה של Strategy Tester ב-TradingView
# (שם צובעים את שני האירועים באותו צבע, ולא ירוק/אדום לפי סוג האירוע).
ENTRY_COLOR = "#C77DFF"
EXIT_COLOR = "#C77DFF"
LABEL_COLOR = "#FFFFFF"


def to_markers(trades: pd.DataFrame, epoch_fn) -> list[dict]:
    """נקודות הסימון על הגרף — אחת לכניסה ואחת ליציאה של כל עסקה.

    כל נקודה נושאת את **מחיר** הכניסה/היציאה בפועל, ולא רק את זמן הנר, כדי שהמשולש
    יצויר בדיוק על גובה המחיר שבו העסקה נפתחה או נסגרה. הציור עצמו נעשה ב-canvas
    ב-assets/chart.js: ל-Lightweight Charts יש רק סימונים שנצמדים לנר (aboveBar/
    belowBar/inBar) ואין דרך למקם סימון על מחיר מדויק.

    כניסה: משולש ירוק עם "long" (או "short") בלבן מתחתיו.
    יציאה: משולש אדום עם "exit" בלבן מתחתיו.
    חוד המשולש מצביע אל המחיר עצמו.
    """
    if trades is None or trades.empty:
        return []

    # ממירים את *כל* חותמות הזמן בבת אחת (וקטורי - אותה שיטה בדיוק כמו
    # to_chart_payload ב-data.py), לא בקריאה בודדת ל-epoch_fn לכל שורה בלולאה.
    # על "Full backtest" (כל ההיסטוריה - יכול לצאת 150K+ עסקאות) קריאה סקלרית
    # לכל שורה (epoch_fn בונה pd.DatetimeIndex חדש בכל קריאה) מדדנו שלוקחת
    # מעל 30 שניות; הגרסה הווקטורית הזו לוקחת עשיריות שנייה - זה בדיוק מה
    # שהפך מ"בקטסט מהיר אבל התצוגה עדיין תקועה" ל"מהיר מקצה לקצה".
    entry_epoch = to_display_naive(pd.DatetimeIndex(trades["EntryTime"])) \
        .astype("datetime64[s]").astype("int64").to_numpy()
    exit_epoch = to_display_naive(pd.DatetimeIndex(trades["ExitTime"])) \
        .astype("datetime64[s]").astype("int64").to_numpy()
    is_long_arr = (trades["Size"] > 0).to_numpy()
    entry_price_arr = trades["EntryPrice"].to_numpy()
    exit_price_arr = trades["ExitPrice"].to_numpy()
    # ExitReason - עמודה נוספת, אופציונלית (לא קיימת ברוב האסטרטגיות): אם קיימת,
    # משמשת כטקסט סימון-היציאה (למשל "STOP"/"TRAIL") במקום "exit" הקבוע.
    # תאימות לאחור מלאה - בלי העמודה הזו שום דבר כאן לא משתנה.
    has_exit_reason = "ExitReason" in trades.columns
    exit_reason_arr = trades["ExitReason"].to_numpy() if has_exit_reason else None
    # EntryLabel - עמודה נוספת, אופציונלית (לא קיימת ברוב האסטרטגיות): אם קיימת
    # *וגם* לא ריקה בשורה הזו, משמשת כטקסט סימון-הכניסה (למשל "add", ל-add-on
    # של first_hour_momentum) במקום "long"/"short" הקבועים. תאימות לאחור מלאה -
    # בלי העמודה הזו, או כשהיא ריקה בשורה, שום דבר כאן לא משתנה.
    has_entry_label = "EntryLabel" in trades.columns
    entry_label_arr = trades["EntryLabel"].to_numpy() if has_entry_label else None

    points = []
    for i in range(len(trades)):
        is_long = bool(is_long_arr[i])
        entry_text = "long" if is_long else "short"
        if has_entry_label:
            label = entry_label_arr[i]
            if isinstance(label, str) and label:
                entry_text = label
        points.append({
            "time": int(entry_epoch[i]), "price": float(entry_price_arr[i]),
            "color": ENTRY_COLOR, "dir": "up" if is_long else "down",
            "text": entry_text,
        })
        points.append({
            "time": int(exit_epoch[i]), "price": float(exit_price_arr[i]),
            "color": EXIT_COLOR, "dir": "down" if is_long else "up",
            "text": str(exit_reason_arr[i]) if has_exit_reason else "exit",
        })

    points.sort(key=lambda m: m["time"])
    return points




# ======================================================== streak_small_body
# מנוע עצמאי לגמרי (אותה מוסכמה כמו כל מנוע בקובץ הזה) - זיהוי ה-trigger עצמו
# וקטורי (רצף lower-lows דרך run-length - אותה טכניקה כמו ב-sma20_base_cross
# שהוסר), אבל ההמתנה לאישור-כניסה (trigger ממתין יכול "להתחלף" ע"י trigger
# חדש-יותר, מבוטל ב-low-break/16:59) וה-exit (Hammer Swing trailing, אותו
# רעיון-עומק בדיוק כמו vwap_band2_retest שהוסר) הם state תלוי-רצף - לולאה
# סדרתית אחת, לא וקטוריזביליים.
STREAK_SMALL_BODY_CODE = """\
# strategy: streak_small_body
# Trigger bar t - all must hold:
#   1. Down streak: bars t-MIN_STREAK to t-1 each made a lower low than the
#      bar before them (low[i] < low[i-1] for every i in that span) - at
#      least MIN_STREAK in a row. Bar t itself may also make a lower low
#      (allowed, not required and not excluded).
#   2. Small body: body[t] <= BODY_RATIO * body[t-1], and body[t-1] > 0.
#      body = abs(close - open).
#   3. Below SMA20: close[t] < SMA20[t] (20-bar simple moving average of
#      close, plain, not session-reset).
#   4. Lowest volume (only if USE_LOWEST_VOLUME is True): volume[t] is
#      strictly lower than the volume of EVERY bar in the down streak - the
#      full actual run of consecutive lower-low bars ending at t-1, not just
#      the last MIN_STREAK of them (the streak can run longer than
#      MIN_STREAK; this condition covers all of it). When USE_LOWEST_VOLUME
#      is False (default), this condition is skipped entirely.
#   Every bar from t-MIN_STREAK-1 to t must be in the same session, no gap
#   or contract-roll date. No triggers in the first SKIP_FIRST_MINUTES
#   minutes after the 18:00 ET session reset.
# Waiting for entry (checked bar by bar, after bar t closes):
#   If a bar's high > high[t]: enter long at high[t] (or at that bar's open
#     if it opens above high[t]) - but ONLY if that bar's ET time is within
#     [START_HOUR_ET, END_HOUR_ET) (fractional hour, e.g. 10.5 = 10:30). If
#     the high breaks but the time is outside the window, no entry happens on
#     this bar - the wait simply continues (NOT cancelled - low-break,
#     replacement and session-end are the only things that cancel it).
#   If a bar's low < low[t] before that: cancel, no trade.
#   A bar that does both (breaks high[t] AND low[t]) -> cancel (conservative,
#     regardless of the hour window).
#   While waiting, a newer bar that itself qualifies as a trigger (all of the
#     conditions above) replaces the pending one - even if the old one hadn't
#     been broken yet.
#   Cancelled unconditionally at session end (16:59 ET).
# One position at a time: triggers while in a trade are ignored.
# Exit:
#   Stop = low[t] - STOP_BUFFER_TICKS * 0.25 (t = the trigger bar that was
#     finally confirmed into a trade, not necessarily the first one that
#     started the wait, if it was replaced) - or, if USE_FIXED_STOP is True,
#     stop = entry - STOP_LOSS_PTS instead (a fixed-points stop, ignoring the
#     trigger bar's low entirely). Everything else about the stop is
#     unchanged either way.
#   If USE_FIXED_TP is False (default - Hammer Swing trailing):
#     Before activation: exit at the stop if a bar's low <= stop.
#     Trailing activates the first time a bar's high >= entry + TRAIL_ACTIVATE.
#     After activation: exit at the close of the first bar where that bar's
#       low < the previous bar's low (rolling swing-low trail) - no stop
#       floor from here on.
#     A bar touching both stop and activation -> stop wins.
#     Entry bar itself: exits only on close < stop (not a low touch) - entry
#       bars whose low also touched the stop are counted separately as an
#       "ambiguous fill" diagnostic (printed to the server log, not a column).
#   If USE_FIXED_TP is True: trailing is OFF entirely - exit at the stop if a
#     bar's low <= stop, OR at entry + TAKE_PROFIT_PTS if a bar's high
#     reaches that level, whichever comes first. A bar touching both stop and
#     take profit -> stop wins. On the entry bar itself, take profit counts
#     only if that bar's close >= take profit (not a high touch) - the stop
#     side of the entry bar is unchanged (close < stop).
#   Either way: any open position is closed at 16:59 ET, at that bar's close.
# Long only, full 24h session.
MIN_STREAK = 5            # input
BODY_RATIO = 0.5          # input
STOP_BUFFER_TICKS = 1     # input
TRAIL_ACTIVATE = 10       # input
SKIP_FIRST_MINUTES = 30   # input
USE_FIXED_STOP = False    # input
STOP_LOSS_PTS = 15        # input
START_HOUR_ET = 0.0       # input
END_HOUR_ET = 24.0        # input
USE_FIXED_TP = False      # input
TAKE_PROFIT_PTS = 40      # input
USE_LOWEST_VOLUME = False # input
"""


def run_streak_small_body_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                    size: float = 1.0,
                                    multiplier: float = 1.0,
                                    slippage_ticks: float = 0.0,
                                    commission_per_contract: float = 0.0,
                                    market_order: bool = True,
                                    tick_size: float = MNQ_TICK_SIZE,
                                    min_streak: int = 5,
                                    body_ratio: float = 0.5,
                                    stop_buffer_ticks: float = 1.0,
                                    trail_activate: float = 10.0,
                                    skip_first_minutes: float = 30.0,
                                    use_fixed_stop: bool = False,
                                    stop_loss_pts: float = 15.0,
                                    start_hour_et: float = 0.0,
                                    end_hour_et: float = 24.0,
                                    use_fixed_tp: bool = False,
                                    take_profit_pts: float = 40.0,
                                    use_lowest_volume: bool = False) -> dict:
    """long-only. Trigger (וקטורי): רצף lower-lows (run-length, אותה טכניקה
    כמו ב-sma20_base_cross שהוסר) + body קטן יחסית לבר הקודם + מתחת ל-SMA20.

    המתנה-לאישור (לולאה סדרתית - "state תלוי-רצף"): כל בר הבא נבדק מול
    ה-trigger הממתין הנוכחי (שבירת high=כניסה, שבירת low=ביטול, שניהם באותו
    בר=ביטול שמרני); trigger חדש-יותר-כשיר מחליף את הממתין הישן בכל רגע (גם
    אם הישן עוד לא נשבר - נבדק אחרי שהבר הנוכחי לא הביא לכניסה/ביטול-סופי);
    ביטול מוחלט ב-16:59 ET.

    Exit (Hammer Swing trailing) - אותו רעיון-עומק ואותם helper-ים (עצמאיים,
    לא משותפים) בדיוק כמו run_vwap_band2_retest_backtest שהוסר: stage1/stage2
    + is_1659 + "ambiguous fill" diagnostic בבר-הכניסה. swing_low_break כאן
    הוא low[i]<low[i-1] (לא close<low[i-1]) - אותה מוסכמה מקורית בדיוק כמו
    run_hammer_swing_exit_backtest למעלה בקובץ הזה.

    use_fixed_stop=True: ה-stop ההתחלתי הוא entry-stop_loss_pts במקום
    low[t_trig]-stop_buffer_ticks*tick - שינוי יחיד, נקודתי, בנוסחת stop_level
    בלבד; כל שאר ה-exit (trailing/tie-break/entry-bar-rule/session-close)
    זהה לגמרי. ברירת המחדל (False) שומרת על ההתנהגות הקיימת ללא שינוי.

    start_hour_et/end_hour_et: מגבילים מתי מותר להיכנס לעסקה (שעה שברית ET
    של בר-הכניסה, לא של בר-הטריגר) - [start,end). אם high[t] נשבר אבל השעה
    מחוץ לטווח, הכניסה פשוט לא קורית באותו בר וההמתנה ממשיכה (לא מבוטלת -
    רק low-break/trigger-חדש-מחליף/16:59 מבטלים). ברירת המחדל 0.0-24.0 היא
    חלון שתמיד פתוח - שום שינוי בהתנהגות.

    use_fixed_tp=True: trailing כבוי לגמרי - חיפוש יחיד (לא דו-שלבי) בין stop
    ל-entry+take_profit_pts, "stop מנצח בתיקו" (נבדק ראשון, אותה מוסכמה כמו
    בכל מקום בקובץ הזה), בר-כניסה חריג לפי close (stop: close<stop, TP:
    close>=TP - לא low/high touch). משתמש-מחדש ב-find_stage1 (אותו helper
    עצמו, ללא שינוי) - הוא כבר מחפש בדיוק את התנאי המשולב הנדרש
    (low<=stop | is_1659 | high>=X); רק הפרשנות של "X נמצא" שונה כאן
    (יציאת-TP סופית, לא "הפעל trailing ועבור לשלב 2").

    use_lowest_volume=True: volume[t] חייב להיות נמוך-ממש מהמינימום על פני כל
    הריצה-בפועל של lower-lows שמסתיימת ב-t-1 (לא רק MIN_STREAK האחרונים -
    הריצה יכולה להיות ארוכה יותר) - משתמש-מחדש ב-group_id2/group_start2 של
    חישוב ה-streak עצמו (אותו group-reset בדיוק), רק עם cummin על הווליום
    (ברים שאינם lower-low עצמם מוסטים ל-inf כדי לא להשפיע על המינימום) במקום
    cumcount - וקטורי לגמרי, בלי צורך בלולאה נוספת."""
    if df is None or len(df) < 100:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    min_streak_i = int(min_streak)

    times = df.index.to_numpy()
    idx = df.index
    open_ = df["Open"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    volume = df["Volume"].to_numpy(dtype=float)
    n = len(close)
    sma = pd.Series(close).rolling(20).mean().to_numpy()
    body = np.abs(close - open_)

    # פער בין ברים ותאריכי-גלגול חוזה - אותו קוד בדיוק שחוזר בכל מנוע בקובץ
    # הזה (הועתק, לא שותף - אין helper משותף למנועים המובנים כאן).
    time_diff_min = np.empty(n)
    time_diff_min[0] = 1.0
    if n > 1:
        time_diff_min[1:] = np.diff(times) / np.timedelta64(1, "m")
    has_gap_before = ~np.isclose(time_diff_min, 1.0, atol=1e-6)
    has_gap_before[0] = True

    roll_dates: set = set()
    rolls_path = Path(__file__).resolve().parent.parent / "data_cache" / "MNQ_rolls.json"
    if rolls_path.exists():
        try:
            rolls_data = json.loads(rolls_path.read_text(encoding="utf-8"))
            roll_dates = set(pd.to_datetime([r["date"] for r in rolls_data.get("rolls", [])]).date)
        except (json.JSONDecodeError, OSError, KeyError):
            roll_dates = set()
    bar_date = idx.date
    is_roll_day = np.array([d in roll_dates for d in bar_date]) if roll_dates else np.zeros(n, dtype=bool)

    sess_date_vals = session_date_series(idx).to_numpy()
    is_1659 = (idx.hour.to_numpy() == 16) & (idx.minute.to_numpy() == 59)
    minutes_since_session_start = (times - (sess_date_vals - np.timedelta64(6, "h"))) / np.timedelta64(1, "m")
    time_ok = minutes_since_session_start >= float(skip_first_minutes)

    contiguous_pair = np.zeros(n, dtype=bool)
    contiguous_pair[1:] = (
        (sess_date_vals[1:] == sess_date_vals[:-1])
        & (~has_gap_before[1:])
        & (~is_roll_day[1:]) & (~is_roll_day[:-1])
    )
    reset = ~contiguous_pair
    group_start = np.zeros(n, dtype=np.int64)
    nz = np.where(reset)[0]
    group_start[nz] = nz
    group_start = np.maximum.accumulate(group_start)
    valid_run = np.arange(n) - group_start

    # רצף lower-lows (run-length) - אותה טכניקה בדיוק כמו "בארים מתחת לרצועה"
    # ב-sma20_base_cross שהוסר: lower_low_step[i]=low[i]<low[i-1]; ריצה
    # מתחילה-מחדש ב-i גם כש-i-1 לא היה בעצמו lower-low (לא רק כשהצמד לא
    # רציף-סשן/פער/גלגול) - אחרת ריצה הייתה "ממשיכה" בטעות דרך בר שלא
    # באמת המשיך את הירידה.
    lower_low_step = np.zeros(n, dtype=bool)
    lower_low_step[1:] = low[1:] < low[:-1]
    lower_low_step_prev = np.zeros(n, dtype=bool)
    lower_low_step_prev[1:] = lower_low_step[:-1]
    start_of_run = lower_low_step & (~contiguous_pair | ~lower_low_step_prev)
    group_id2 = np.cumsum(start_of_run)
    group_start2 = np.zeros(n, dtype=np.int64)
    nz2 = np.where(start_of_run)[0]
    group_start2[nz2] = nz2
    group_start2 = np.maximum.accumulate(group_start2)
    run_pos2 = np.arange(n) - group_start2 + 1
    streak = np.where(lower_low_step, run_pos2, 0)

    # מינימום-ווליום על פני הריצה-בפועל (לא רק MIN_STREAK האחרונים) - אותו
    # group_id2 בדיוק (אותם reset-points כמו הריצה עצמה), cummin על הווליום
    # עם ברים שאינם lower-low מוסטים ל-inf (לא יכולים "לנצח" את המינימום,
    # אבל גם לא נשאלים בפועל - streak_min_volume נקרא רק בברים lower_low).
    vol_for_streak = np.where(lower_low_step, volume, np.inf)
    streak_min_volume = pd.Series(vol_for_streak).groupby(group_id2).cummin().to_numpy()

    down_streak_ok = np.zeros(n, dtype=bool)
    down_streak_ok[1:] = streak[:-1] >= min_streak_i  # ריצה המסתיימת ב-t-1, נקראת ב-t

    body_prev = np.zeros(n, dtype=float)
    body_prev[1:] = body[:-1]
    small_body_ok = (body <= float(body_ratio) * body_prev) & (body_prev > 0)

    below_sma_ok = close < sma

    full_valid = valid_run >= (min_streak_i + 1)

    candidate_pre_volume = down_streak_ok & small_body_ok & below_sma_ok & full_valid & time_ok

    lowest_volume_ok = np.zeros(n, dtype=bool)
    lowest_volume_ok[1:] = volume[1:] < streak_min_volume[:-1]  # streak ending at t-1, נקרא ב-t

    if bool(use_lowest_volume):
        candidate = candidate_pre_volume & lowest_volume_ok
    else:
        candidate = candidate_pre_volume

    n_pre_volume = int(candidate_pre_volume.sum())
    n_also_lowest = int((candidate_pre_volume & lowest_volume_ok).sum())
    pct_also_lowest = 100.0 * n_also_lowest / n_pre_volume if n_pre_volume else float("nan")
    print(f"of {n_pre_volume} trigger bars passing all other conditions, {n_also_lowest} "
          f"({pct_also_lowest:.2f}%) also had the lowest volume in the streak", flush=True)

    # שעון-כניסה (ET) - שעה שברית של בר-הכניסה, לא של בר-הטריגר. ברירת המחדל
    # 0.0-24.0 היא חלון תמיד-פתוח (תואם כל בר).
    frac_hour = idx.hour.to_numpy().astype(float) + idx.minute.to_numpy().astype(float) / 60.0
    hour_ok = (frac_hour >= float(start_hour_et)) & (frac_hour < float(end_hour_et))

    swing_low_break = np.zeros(n, dtype=bool)
    swing_low_break[1:] = low[1:] < low[:-1]

    def find_stage1(start, stop_level, arm_level):
        """ראשון מבין: low<=stop_level / is_1659 (סגירת-סשן) / high>=arm_level -
        חלון-חיפוש-גדל, אותה טכניקה כמו בכל מנוע בקובץ הזה."""
        chunk = 4096
        pos = start
        while pos < n:
            end = min(n, pos + chunk)
            hit = (low[pos:end] <= stop_level) | is_1659[pos:end] | (high[pos:end] >= arm_level)
            if hit.any():
                return pos + int(np.argmax(hit))
            pos = end
            chunk *= 4
        return None

    def find_stage2(start):
        """ראשון מבין: swing_low_break / is_1659 - בלי stop בכלל אחרי activation."""
        chunk = 4096
        pos = start
        while pos < n:
            end = min(n, pos + chunk)
            hit = swing_low_break[pos:end] | is_1659[pos:end]
            if hit.any():
                return pos + int(np.argmax(hit))
            pos = end
            chunk *= 4
        return None

    trades: list[dict] = []
    ambiguous_entry_bar_count = 0
    pending: int | None = None
    pos = 1
    while pos < n:
        if pending is None:
            if candidate[pos]:
                pending = pos
            pos += 1
            continue

        t_trig = pending

        if is_1659[pos]:
            # ביטול מוחלט ב-16:59 - גם אם הבר הזה עצמו trigger כשיר, אין מקום
            # להמתין יותר באותו סשן (סגירת-סשן גוברת).
            pending = pos if candidate[pos] else None
            pos += 1
            continue

        broke_high = high[pos] > high[t_trig]
        broke_low = low[pos] < low[t_trig]

        if broke_high and broke_low:
            pending = pos if candidate[pos] else None  # ביטול שמרני
            pos += 1
            continue

        if broke_high and hour_ok[pos]:
            entry_pos = pos
            entry_price = float(open_[entry_pos]) if open_[entry_pos] > high[t_trig] else float(high[t_trig])
            if use_fixed_stop:
                stop_level = entry_price - float(stop_loss_pts)
            else:
                stop_level = float(low[t_trig]) - float(stop_buffer_ticks) * float(tick_size)

            if low[entry_pos] <= stop_level:
                ambiguous_entry_bar_count += 1

            exit_pos = exit_reason = exit_price = None
            if use_fixed_tp:
                # trailing כבוי לגמרי - חיפוש יחיד בין stop ל-TP קבוע, אותו
                # helper (find_stage1) בלי stage2 בכלל.
                tp_level = entry_price + float(take_profit_pts)
                if close[entry_pos] < stop_level:
                    exit_pos, exit_price, exit_reason = entry_pos, float(close[entry_pos]), "STOP"
                elif close[entry_pos] >= tp_level:
                    exit_pos, exit_price, exit_reason = entry_pos, float(close[entry_pos]), "TP"
                elif is_1659[entry_pos]:
                    exit_pos, exit_price, exit_reason = entry_pos, float(close[entry_pos]), "SESSION_END"
                else:
                    s1 = find_stage1(entry_pos + 1, stop_level, tp_level)
                    if s1 is None:
                        exit_pos, exit_price, exit_reason = n - 1, float(close[n - 1]), "DATA_END"
                    elif low[s1] <= stop_level:
                        exit_pos, exit_price, exit_reason = s1, stop_level, "STOP"
                    elif is_1659[s1]:
                        exit_pos, exit_price, exit_reason = s1, float(close[s1]), "SESSION_END"
                    else:  # high[s1] >= tp_level
                        exit_pos, exit_price, exit_reason = s1, tp_level, "TP"
            else:
                arm_level = entry_price + float(trail_activate)
                if close[entry_pos] < stop_level:
                    exit_pos, exit_price, exit_reason = entry_pos, float(close[entry_pos]), "STOP"
                elif is_1659[entry_pos]:
                    exit_pos, exit_price, exit_reason = entry_pos, float(close[entry_pos]), "SESSION_END"
                elif high[entry_pos] >= arm_level:
                    s2 = find_stage2(entry_pos + 1)
                    if s2 is None:
                        exit_pos, exit_price, exit_reason = n - 1, float(close[n - 1]), "DATA_END"
                    elif is_1659[s2]:
                        exit_pos, exit_price, exit_reason = s2, float(close[s2]), "SESSION_END"
                    else:
                        exit_pos, exit_price, exit_reason = s2, float(close[s2]), "TRAIL"
                else:
                    s1 = find_stage1(entry_pos + 1, stop_level, arm_level)
                    if s1 is None:
                        exit_pos, exit_price, exit_reason = n - 1, float(close[n - 1]), "DATA_END"
                    elif low[s1] <= stop_level:
                        exit_pos, exit_price, exit_reason = s1, stop_level, "STOP"
                    elif is_1659[s1]:
                        exit_pos, exit_price, exit_reason = s1, float(close[s1]), "SESSION_END"
                    else:  # high[s1] >= arm_level - activation
                        s2 = find_stage2(s1 + 1)
                        if s2 is None:
                            exit_pos, exit_price, exit_reason = n - 1, float(close[n - 1]), "DATA_END"
                        elif is_1659[s2]:
                            exit_pos, exit_price, exit_reason = s2, float(close[s2]), "SESSION_END"
                        else:
                            exit_pos, exit_price, exit_reason = s2, float(close[s2]), "TRAIL"

            trades.append({
                "trigger_pos": t_trig, "entry_pos": entry_pos, "exit_pos": exit_pos,
                "exit_reason": exit_reason, "stop_level": stop_level,
                "raw_entry_price": entry_price, "raw_exit_price": float(exit_price),
            })
            pending = None
            pos = exit_pos + 1
            continue

        if broke_low:
            pending = pos if candidate[pos] else None
            pos += 1
            continue

        # לא שבר high ולא low - trigger חדש-יותר-כשיר עדיין מחליף את הממתין.
        if candidate[pos]:
            pending = pos
        pos += 1

    print(f"ambiguous entry-bar fills (low touched stop, close did not): "
          f"{ambiguous_entry_bar_count} of {len(trades)} trades", flush=True)

    n_trades = len(trades)
    entry_idx_arr = np.array([t["entry_pos"] for t in trades], dtype=np.int64)
    exit_idx_arr = np.array([t["exit_pos"] for t in trades], dtype=np.int64)
    trigger_idx_arr = np.array([t["trigger_pos"] for t in trades], dtype=np.int64)
    raw_entry_prices_arr = np.array([t["raw_entry_price"] for t in trades], dtype=float)
    raw_exit_prices_arr = np.array([t["raw_exit_price"] for t in trades], dtype=float)
    exit_reason_arr = np.array([t["exit_reason"] for t in trades], dtype=object)
    stop_level_arr = np.array([t["stop_level"] for t in trades], dtype=float)

    # long: סליפג' גרוע = כניסה יקרה יותר, יציאה זולה יותר - אותה מוסכמה בדיוק
    # כמו שאר המנועים. עמלה נגבית פעמיים כרגיל.
    slippage_amount = (float(slippage_ticks) * float(tick_size)) if market_order else 0.0
    entry_prices_arr = raw_entry_prices_arr + slippage_amount
    exit_prices_arr = raw_exit_prices_arr - slippage_amount
    pnl = (exit_prices_arr - entry_prices_arr) * size * multiplier
    commission_total = float(commission_per_contract) * size * 2.0
    pnl = pnl - commission_total
    return_frac = np.divide(
        exit_prices_arr - entry_prices_arr, entry_prices_arr,
        out=np.zeros(n_trades), where=entry_prices_arr != 0,
    )

    times_index = df.index
    entry_times = times_index[entry_idx_arr] if n_trades else pd.DatetimeIndex([])
    exit_times = times_index[exit_idx_arr] if n_trades else pd.DatetimeIndex([])
    trigger_times = times_index[trigger_idx_arr] if n_trades else pd.DatetimeIndex([])

    position_delta = np.zeros(n)
    np.add.at(position_delta, entry_idx_arr, 1.0)
    np.add.at(position_delta, exit_idx_arr, -1.0)
    position_flag = np.cumsum(position_delta)

    entry_price_series = pd.Series(np.nan, index=np.arange(n))
    entry_price_series.iloc[entry_idx_arr] = entry_prices_arr
    entry_price_ffilled = entry_price_series.ffill().to_numpy()
    unrealized = np.where(position_flag > 0, (close - entry_price_ffilled) * size * multiplier, 0.0)

    realized_pnl_step = np.zeros(n)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n else 0.0

    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0

    first_close = float(close[0]) if n else 0.0
    last_close = float(close[-1]) if n else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(entry_times),
        "ExitTime": pd.to_datetime(exit_times),
        "TriggerTime": pd.to_datetime(trigger_times),
        "EntryPrice": entry_prices_arr,
        "ExitPrice": exit_prices_arr,
        "Size": np.full(n_trades, size),  # תמיד long
        "PnL": pnl,
        "ReturnPct": return_frac,
        "ExitReason": exit_reason_arr,
        "StopLevel": stop_level_arr,
        "StopDistance": raw_entry_prices_arr - stop_level_arr,
    })

    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }


# =================================================================== first_hour_momentum
# מנוע עצמאי לגמרי (אותה מוסכמה כמו כל מנוע בקובץ הזה) - אבל בצורה שונה
# מהותית משאר המנועים: RTH בלבד, "יום מסחר מלא" (390 ברי-RTH רצופים, לא
# יום-גלגול) - בדיוק כמו research/first_hour_test.py, לא מודל-הסשן
# (18:00 ET reset) של שאר הקובץ. לכל-היותר עסקה אחת ביום (long או short,
# אף פעם שניהם) - אין "position אחד בכל רגע" לנהל כי אין כלל חפיפה אפשרית.
FIRST_HOUR_MOMENTUM_CODE = """\
# strategy: first_hour_momentum
# RTH only (09:30-16:00 ET), full trading days only (exactly 390 consecutive
#   1-minute RTH bars that day, not a contract-roll date) - same filter as
#   research/first_hour_test.py.
# First hour: 09:30 bar's open -> 10:30 bar's open.
#   First hour UP and ENABLE_LONG: long at the 10:30 bar's open.
#   First hour DOWN and ENABLE_SHORT: short at the 10:30 bar's open.
#   Flat first hour, or the matching direction disabled: no trade.
# Exit: close of the 15:59 bar, unless the stop is hit first - checked on
#   every bar from the 10:30 entry bar itself through 15:59 inclusive (no
#   entry-bar exception) - exit AT the stop on a hit.
#   Stop (long) = first-hour low - 1 tick, or entry*(1-STOP_PCT/100) if
#     USE_STRUCTURAL_STOP is False.
#   Stop (short) = first-hour high + 1 tick, or entry*(1+STOP_PCT/100).
# ADD-ON (optional, ENABLE_ADD_ON): at most one per day, same size as the
#   base entry. LONG day only, and only if the base entry is still open
#   (not yet stopped): YH = previous full trading day's RTH high. Eligible
#   only if today did not open above YH and no first-hour (09:30-10:29) bar
#   had High > YH. After the 10:30 entry bar, the first bar with High > YH
#   adds a long at YH + 1 tick (or that bar's open if it opens above). SHORT
#   day mirrors with YL = previous day's RTH low. ADD_STOP_SHARED True: the
#   add-on uses the base trade's own stop (both exit together on a hit).
#   False: the add-on gets its own stop = its own entry -/+ ADD_STOP_PCT%,
#   checked independently from its own entry bar through 15:59 inclusive.
# USE_30M_TRAIL (optional): replaces "hold to 16:00" with a 30-min bar
#   trailing exit for EACH leg independently (base and add-on, if any). 11
#   fixed, non-overlapping 30-min blocks from 10:30 (same grid for both
#   legs). A leg's own hard stop (its normal stop above) is checked every
#   1-minute bar as the floor throughout. Once that leg's OWN +1R is
#   touched intrabar (R = that leg's entry to its own stop), it is armed;
#   from the block containing the trigger onward, it exits at the close of
#   the first block whose Close breaks beyond the PREVIOUS block's Low
#   (long) / High (short). ExitReason for a trailing exit is "TRAIL30".
# MAX_R_PCT (0 = off): skip the WHOLE day (base and add-on both) if the
#   base's stop distance R exceeds MAX_R_PCT% of the entry price.
# MIN_FH_PCT (0 = off): skip the whole day if abs(first-hour move) is below
#   MIN_FH_PCT% of the 09:30 open.
# At most one base trade per day (plus its optional add-on).
ENABLE_LONG = True          # input
ENABLE_SHORT = True         # input
USE_STRUCTURAL_STOP = True  # input
STOP_PCT = 0.5              # input
ENABLE_ADD_ON = True        # input
ADD_STOP_SHARED = False     # input
ADD_STOP_PCT = 0.5          # input
USE_30M_TRAIL = True        # input
MAX_R_PCT = 1.0             # input
MIN_FH_PCT = 0.125          # input
"""


def run_first_hour_momentum_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                      size: float = 1.0,
                                      multiplier: float = 1.0,
                                      slippage_ticks: float = 0.0,
                                      commission_per_contract: float = 0.0,
                                      market_order: bool = True,
                                      tick_size: float = MNQ_TICK_SIZE,
                                      enable_long: bool = True,
                                      enable_short: bool = True,
                                      use_structural_stop: bool = True,
                                      stop_pct: float = 0.5,
                                      enable_add_on: bool = True,
                                      add_stop_shared: bool = False,
                                      add_stop_pct: float = 0.5,
                                      use_30m_trail: bool = True,
                                      max_r_pct: float = 1.0,
                                      min_fh_pct: float = 0.125) -> dict:
    """אותו היגיון בדיוק כמו research/first_hour_test.py (long) ו-
    research/first_hour_short_test.py (short) - RTH בלבד, "יום מסחר מלא"
    (390 ברי-RTH רצופים, לא יום-גלגול), לא session/18:00-ET כמו שאר המנועים
    בקובץ הזה. ה-stop נבדק על low/high בכל בר מ-10:30 (כולל) עד 15:59
    (כולל) - בלי יוצא-מהכלל לבר-הכניסה (אותה מוסכמה בדיוק כמו simulate()/
    simulate_short() במחקר - לא כמו find_exit_long/short בסקריפטי yhigh_*
    האחרים, שיש להם כלל-close נפרד לבר-הכניסה).

    Size חתום (+size ל-long, -size ל-short): נוסחת pnl=(exit-entry)*size*
    multiplier עובדת נכון משני הכיוונים בלי branch נפרד, ו-to_markers()
    כבר תומך בזה גנרית (is_long = Size>0) - בלי שום שינוי נדרש שם.

    מיקומי entry/exit הם אינדקסים-מוחלטים במערך-המלא (df) מהתחלה - לא
    local-position בתוך היום - כדי ש-entry_idx_arr/exit_idx_arr בסוף יהיו
    כבר תקפים ישירות לבניית position_flag/unrealized, בלי מיפוי נוסף."""
    if df is None or len(df) < 100:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    idx_full = df.index
    open_full = df["Open"].to_numpy(dtype=float)
    high_full = df["High"].to_numpy(dtype=float)
    low_full = df["Low"].to_numpy(dtype=float)
    close_full = df["Close"].to_numpy(dtype=float)
    n_full = len(close_full)

    def _bar30_trail_exit(direction, entry_price, hard_stop, R, entry_local, abspos):
        """ראו research/first_hour_combo_test.py (sim_bar30_trailing_leg) - אותו
        היגיון בדיוק: ה-stop הקשיח של הרגל (hard_stop) נבדק בכל בר כמו תמיד; ברגע
        שה-R *של הרגל הזו* (entry_price->hard_stop) נוגע תוך-יומית, "armed", ומ-
        הבלוק שמכיל את הטריגר ואילך יוצאים בסגירה של הבלוק הראשון שסוגר מעבר
        לשפל/שיא הבלוק הקודם (רשת-30-דקות קבועה מ-10:30, זהה לשתי הרגליים)."""
        r_trigger = entry_price + R if direction == "LONG" else entry_price - R
        armed = False
        for k in range(entry_local, 390):
            p = int(abspos[k])
            if direction == "LONG":
                if low_full[p] <= hard_stop:
                    return p, hard_stop, "STOP"
            else:
                if high_full[p] >= hard_stop:
                    return p, hard_stop, "STOP"
            if not armed:
                if direction == "LONG" and high_full[p] >= r_trigger:
                    armed = True
                elif direction == "SHORT" and low_full[p] <= r_trigger:
                    armed = True
            if (k - 60) % 30 == 29:
                block_idx = (k - 60) // 30
                if armed and block_idx >= 1:
                    prev_abs = abspos[60 + 30 * (block_idx - 1): 60 + 30 * (block_idx - 1) + 30]
                    prev_low = float(low_full[prev_abs].min())
                    prev_high = float(high_full[prev_abs].max())
                    close_p = float(close_full[p])
                    if direction == "LONG" and close_p < prev_low:
                        return p, close_p, "TRAIL30"
                    if direction == "SHORT" and close_p > prev_high:
                        return p, close_p, "TRAIL30"
        last_p = int(abspos[389])
        return last_p, float(close_full[last_p]), "TIME"

    minute_of_day = idx_full.hour.to_numpy() * 60 + idx_full.minute.to_numpy()
    rth_mask = (minute_of_day >= 9 * 60 + 30) & (minute_of_day < 16 * 60)
    rth_abs = np.where(rth_mask)[0]
    rth_dates = idx_full[rth_mask].date

    roll_dates: set = set()
    rolls_path = Path(__file__).resolve().parent.parent / "data_cache" / "MNQ_rolls.json"
    if rolls_path.exists():
        try:
            rolls_data = json.loads(rolls_path.read_text(encoding="utf-8"))
            roll_dates = set(pd.to_datetime([r["date"] for r in rolls_data.get("rolls", [])]).date)
        except (json.JSONDecodeError, OSError, KeyError):
            roll_dates = set()

    # קיבוץ-לפי-יום של המיקומים-המוחלטים (לא local) - "יום מסחר מלא" =
    # בדיוק 390 ברי-RTH רצופים (ממילא רציפים כי rth_mask שומר על סדר
    # כרונולוגי), לא יום-גלגול.
    date_to_abspos: dict = {}
    if len(rth_abs):
        order = np.argsort(rth_dates, kind="stable")
        sorted_dates = rth_dates[order]
        sorted_abs = rth_abs[order]
        uniq_dates, start_idx, counts = np.unique(sorted_dates, return_index=True, return_counts=True)
        for ud, si, cnt in zip(uniq_dates, start_idx, counts):
            if cnt == 390 and ud not in roll_dates:
                date_to_abspos[ud] = sorted_abs[si:si + cnt]

    sorted_dates = sorted(date_to_abspos.keys())
    # enable_add_on או use_30m_trail: מדלגים על היום הראשון בדאטה כולו (אין לו
    # "יום קודם" שממנו YH/YL נגזרים) - בדיוק כמו research/first_hour_addon_test.py
    # ו-research/first_hour_combo_test.py (שם ה-add-on, ה-base וה-30-min-trailing
    # תמיד נבדקים יחד באותה לולאת-ימים, אז הדילוג הזה חל גם על קונפיגורציות בלי
    # add-on בכלל - config 2 של first_hour_combo_test.py, 30m-trailing בלי add-on,
    # כן מדלג על היום הראשון, רק כי זה אותו לולאת-ימים ששאר הקונפיגורציות שם
    # משתמשות בה). כש-enable_add_on וגם use_30m_trail כבויים (ברירת המחדל של
    # שניהם) הלולאה ממשיכה לכלול את היום הזה בדיוק כמו קודם - "התוצאות חייבות
    # להתאים ל-baseline הקיים" כששניהם False.
    start_i = 1 if (enable_add_on or use_30m_trail) else 0
    trades: list[dict] = []
    for i in range(start_i, len(sorted_dates)):
        d = sorted_dates[i]
        abspos = date_to_abspos[d]
        rth_open = float(open_full[abspos[0]])
        price_1030 = float(open_full[abspos[60]])
        is_up = price_1030 > rth_open
        is_down = price_1030 < rth_open

        if is_up and enable_long:
            direction = "LONG"
        elif is_down and enable_short:
            direction = "SHORT"
        else:
            continue

        entry_pos = int(abspos[60])
        entry_price = price_1030
        if direction == "LONG":
            if use_structural_stop:
                first_hour_low = float(low_full[abspos[0:60]].min())
                stop_level = first_hour_low - float(tick_size)
            else:
                stop_level = entry_price * (1 - float(stop_pct) / 100.0)
        else:
            if use_structural_stop:
                first_hour_high = float(high_full[abspos[0:60]].max())
                stop_level = first_hour_high + float(tick_size)
            else:
                stop_level = entry_price * (1 + float(stop_pct) / 100.0)

        # MAX_R_PCT / MIN_FH_PCT (0 = כבוי): דילוג על היום *כולו* - גם ה-base
        # וגם ה-add-on (ה-continue מדלג גם על בלוק ה-add-on למטה, באותה
        # איטרציה) - ראו research/first_hour_filter_grid_test.py.
        if float(max_r_pct) > 0 or float(min_fh_pct) > 0:
            r_base_pct = abs(entry_price - stop_level) / entry_price * 100.0 if entry_price else 0.0
            fh_move_pct = abs(price_1030 - rth_open) / rth_open * 100.0 if rth_open else 0.0
            if (float(max_r_pct) > 0 and r_base_pct > float(max_r_pct)) or \
               (float(min_fh_pct) > 0 and fh_move_pct < float(min_fh_pct)):
                continue

        exit_pos = exit_price = exit_reason = None
        stop_hit_local_k = None
        for k in range(60, 390):
            p = int(abspos[k])
            if direction == "LONG":
                if low_full[p] <= stop_level:
                    exit_pos, exit_price, exit_reason = p, stop_level, "STOP"
                    stop_hit_local_k = k
                    break
            else:
                if high_full[p] >= stop_level:
                    exit_pos, exit_price, exit_reason = p, stop_level, "STOP"
                    stop_hit_local_k = k
                    break
        base_stopped = exit_pos is not None
        if exit_pos is None:
            exit_pos = int(abspos[389])
            exit_price = float(close_full[abspos[389]])
            exit_reason = "TIME"

        # stop_hit_local_k/base_stopped למעלה נשארים מבוססים על ה-stop הקבוע
        # הרגיל בלבד (לא מושפעים מ-use_30m_trail) - זו אותה "הפניה קבועה"
        # שמשמשת לזכאות ה-add-on (config-independent, ראו המחקר). use_30m_trail
        # רק מחליף את ה-exit בפועל של הרגל הזו (PnL/תצוגה), לא את חלון הזכאות.
        if use_30m_trail:
            R_base = abs(entry_price - stop_level)
            exit_pos, exit_price, exit_reason = _bar30_trail_exit(
                direction, entry_price, stop_level, R_base, 60, abspos)

        trades.append({
            "entry_pos": entry_pos, "exit_pos": exit_pos, "exit_reason": exit_reason,
            "direction": direction,
            "raw_entry_price": entry_price, "raw_exit_price": float(exit_price),
            "leg": "BASE",
        })

        # ---------------------------------------------------------- ADD-ON
        # ראו research/first_hour_addon_test.py (_find_addon_trigger /
        # _addon_leg_shared_stop / _addon_leg_own_stop) - אותו היגיון בדיוק,
        # רק עם אינדקסים מוחלטים (abspos) במקום מערך days נפרד.
        if enable_add_on and i > 0:
            prev_abspos = date_to_abspos[sorted_dates[i - 1]]
            limit_local = stop_hit_local_k if base_stopped else 390  # גבול עליון לא-כולל
            if limit_local > 61:
                addon_entry_local = None
                addon_entry_pos = None
                addon_entry_price = None
                if direction == "LONG":
                    yh = float(high_full[prev_abspos].max())
                    first_hour_highs = high_full[abspos[0:60]]
                    if rth_open <= yh and not (first_hour_highs > yh).any():
                        for k in range(61, limit_local):
                            p = int(abspos[k])
                            if high_full[p] > yh:
                                trigger_level = yh + float(tick_size)
                                bar_open = float(open_full[p])
                                addon_entry_price = bar_open if bar_open > trigger_level else trigger_level
                                addon_entry_local, addon_entry_pos = k, p
                                break
                else:
                    yl = float(low_full[prev_abspos].min())
                    first_hour_lows = low_full[abspos[0:60]]
                    if rth_open >= yl and not (first_hour_lows < yl).any():
                        for k in range(61, limit_local):
                            p = int(abspos[k])
                            if low_full[p] < yl:
                                trigger_level = yl - float(tick_size)
                                bar_open = float(open_full[p])
                                addon_entry_price = bar_open if bar_open < trigger_level else trigger_level
                                addon_entry_local, addon_entry_pos = k, p
                                break

                if addon_entry_local is not None:
                    # ה-stop הקשיח המוקצה לרגל הזו - משותף (base) או עצמאי (own%)
                    # - בלי שום קשר ל-use_30m_trail: זה תמיד הרצפה שה-trailing
                    # (אם מופעל) בודק מעליה, ובדיוק מה ש-R של הרגל נגזר ממנו.
                    if add_stop_shared:
                        addon_stop_level = stop_level
                    else:
                        if direction == "LONG":
                            addon_stop_level = addon_entry_price * (1 - float(add_stop_pct) / 100.0)
                        else:
                            addon_stop_level = addon_entry_price * (1 + float(add_stop_pct) / 100.0)

                    if use_30m_trail:
                        R_addon = abs(addon_entry_price - addon_stop_level)
                        addon_exit_pos, addon_exit_price, addon_exit_reason = _bar30_trail_exit(
                            direction, addon_entry_price, addon_stop_level, R_addon,
                            addon_entry_local, abspos)
                    elif add_stop_shared:
                        if base_stopped:
                            addon_exit_pos = exit_pos
                            addon_exit_price = addon_stop_level
                            addon_exit_reason = "STOP"
                        else:
                            addon_exit_pos = int(abspos[389])
                            addon_exit_price = float(close_full[abspos[389]])
                            addon_exit_reason = "TIME"
                    else:
                        addon_exit_pos = addon_exit_price = addon_exit_reason = None
                        for k in range(addon_entry_local, 390):
                            p = int(abspos[k])
                            if direction == "LONG":
                                if low_full[p] <= addon_stop_level:
                                    addon_exit_pos, addon_exit_price, addon_exit_reason = p, addon_stop_level, "STOP"
                                    break
                            else:
                                if high_full[p] >= addon_stop_level:
                                    addon_exit_pos, addon_exit_price, addon_exit_reason = p, addon_stop_level, "STOP"
                                    break
                        if addon_exit_pos is None:
                            addon_exit_pos = int(abspos[389])
                            addon_exit_price = float(close_full[abspos[389]])
                            addon_exit_reason = "TIME"

                    trades.append({
                        "entry_pos": addon_entry_pos, "exit_pos": addon_exit_pos,
                        "exit_reason": addon_exit_reason, "direction": direction,
                        "raw_entry_price": addon_entry_price, "raw_exit_price": float(addon_exit_price),
                        "leg": "ADD",
                    })

    n_trades = len(trades)
    entry_idx_arr = np.array([t["entry_pos"] for t in trades], dtype=np.int64)
    exit_idx_arr = np.array([t["exit_pos"] for t in trades], dtype=np.int64)
    raw_entry_prices_arr = np.array([t["raw_entry_price"] for t in trades], dtype=float)
    raw_exit_prices_arr = np.array([t["raw_exit_price"] for t in trades], dtype=float)
    exit_reason_arr = np.array([t["exit_reason"] for t in trades], dtype=object)
    direction_arr = np.array([t["direction"] for t in trades], dtype=object)
    leg_arr = np.array([t["leg"] for t in trades], dtype=object)
    signed_size = np.where(direction_arr == "LONG", size, -size) if n_trades else np.array([])

    # long: כניסה יקרה יותר/יציאה זולה יותר. short: כניסה זולה יותר/יציאה
    # יקרה יותר - שניהם "גרוע עבור הטריידר", אותה מוסכמה בדיוק כמו
    # research/first_hour_short_test.py.
    slippage_amount = (float(slippage_ticks) * float(tick_size)) if market_order else 0.0
    entry_prices_arr = np.where(direction_arr == "LONG",
                                 raw_entry_prices_arr + slippage_amount,
                                 raw_entry_prices_arr - slippage_amount) if n_trades else np.array([])
    exit_prices_arr = np.where(direction_arr == "LONG",
                                raw_exit_prices_arr - slippage_amount,
                                raw_exit_prices_arr + slippage_amount) if n_trades else np.array([])
    # size חתום: pnl=(exit-entry)*size*multiplier נכון משני הכיוונים בלי branch.
    pnl = (exit_prices_arr - entry_prices_arr) * signed_size * multiplier
    commission_total = float(commission_per_contract) * np.abs(signed_size) * 2.0
    pnl = pnl - commission_total
    return_frac = np.divide(
        (exit_prices_arr - entry_prices_arr) * np.sign(signed_size), entry_prices_arr,
        out=np.zeros(n_trades), where=entry_prices_arr != 0,
    ) if n_trades else np.array([])

    times_index = df.index
    entry_times = times_index[entry_idx_arr] if n_trades else pd.DatetimeIndex([])
    exit_times = times_index[exit_idx_arr] if n_trades else pd.DatetimeIndex([])

    # ספירת-פוזיציות-פתוחות גנרית (לא מניחה "לכל היותר פוזיציה אחת בכל רגע"):
    # עם ADD-ON הבסיס וה-add-on יכולים להיות פתוחים בו-זמנית, אז unrealized
    # לא יכול יותר להסתמך על ffill של "מחיר הכניסה האחרון" (היה מתעלם מהרגל
    # השנייה כשחופפות) - net_size/net_entry_value מצטברים על פני *כל* הרגליים
    # הפתוחות כרגע, ומתכנסים בדיוק לנוסחה הקודמת (position_flag/ffill) כש-
    # לכל-היותר רגל אחת פתוחה בכל רגע (enable_add_on=False) - שקילות אלגברית
    # מלאה, לא שינוי התנהגות ל-baseline.
    position_count_delta = np.zeros(n_full)
    np.add.at(position_count_delta, entry_idx_arr, 1.0)
    np.add.at(position_count_delta, exit_idx_arr, -1.0)
    position_count = np.cumsum(position_count_delta)

    net_size_delta = np.zeros(n_full)
    np.add.at(net_size_delta, entry_idx_arr, signed_size)
    np.add.at(net_size_delta, exit_idx_arr, -signed_size)
    net_size = np.cumsum(net_size_delta)

    net_entry_value_delta = np.zeros(n_full)
    np.add.at(net_entry_value_delta, entry_idx_arr, signed_size * entry_prices_arr)
    np.add.at(net_entry_value_delta, exit_idx_arr, -signed_size * entry_prices_arr)
    net_entry_value = np.cumsum(net_entry_value_delta)

    unrealized = np.where(position_count > 1e-9,
                           (close_full * net_size - net_entry_value) * multiplier, 0.0)

    realized_pnl_step = np.zeros(n_full)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n_full else 0.0

    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0

    first_close = float(close_full[0]) if n_full else 0.0
    last_close = float(close_full[-1]) if n_full else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    entry_label_arr = np.where(leg_arr == "ADD", "add", "") if n_trades else np.array([])

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(entry_times),
        "ExitTime": pd.to_datetime(exit_times),
        "EntryPrice": entry_prices_arr,
        "ExitPrice": exit_prices_arr,
        "Size": signed_size,
        "PnL": pnl,
        "ReturnPct": return_frac,
        "ExitReason": exit_reason_arr,
        "Direction": direction_arr,
        "Leg": leg_arr,
        "EntryLabel": entry_label_arr,
    })

    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }


# ======================================================= close_near_low_reversal
# מנוע מובנה, נבחר ב-app.py:run_or_switch לפי סימון "# strategy: close_near_low_reversal" (ראו
# detect_builtin_strategy למעלה). long-only, בדיוק הלוגיקה של research/daily_reversal_stop_test.py
# (ו-research/daily_reversal_study.py): נרות יומיים של RTH בלבד, אות בסגירת 16:00, יציאה בסגירה
# הראשונה מעל המחיר, סטופ-אסון לפי ATR יומי, בדיקת הסטופ על כל נר-דקה בכל השעות.
# df חייב להיות ה-1m המלא כולל שעות מורחבות (app.py טוען אותו במיוחד בשביל הענף הזה).
CLOSE_NEAR_LOW_REVERSAL_CODE = """\
# strategy: close_near_low_reversal
# Daily bars from the RTH session (09:30 open - 16:00 close). Roll dates are skipped, and no trade
#   is taken whose holding period crosses a roll date. One trade at a time.
# SIGNAL: at the 16:00 ET close, (close - low) / (high - low) of the day's RTH range <= CLOSE_LOC_MAX
#   -> buy at that 16:00 close (the 15:59 bar close). Marker: CNL.
# EXIT: at the first 16:00 close ABOVE the entry price (UP_CLOSE), or at the 16:00 close of day
#   MAX_HOLD_DAYS (MAX_DAYS).
# DISASTER STOP (only when USE_STOP = True; default False = no stop at all): entry - STOP_ATR_K x ATR,
#   ATR = mean of the last 14 daily RTH ranges (high - low), including the entry day. Checked on every
#   1-minute bar at ALL hours (overnight included). If price opens below the stop, the fill is that
#   bar's open. Marker: STOP. STOP_ATR_K is ignored when USE_STOP = False.
# (Logic and numbers: research/daily_reversal_stop_test.py.)
CLOSE_LOC_MAX = 0.2   # input
MAX_HOLD_DAYS = 5     # input
USE_STOP = False      # input
STOP_ATR_K = 2.0      # input
"""


def _load_mnq_roll_dates() -> set:
    rolls_path = Path(__file__).resolve().parent.parent / "data_cache" / "MNQ_rolls.json"
    if not rolls_path.exists():
        return set()
    try:
        rolls_data = json.loads(rolls_path.read_text(encoding="utf-8"))
        return set(pd.to_datetime([r["date"] for r in rolls_data.get("rolls", [])]).date)
    except (json.JSONDecodeError, OSError, KeyError):
        return set()


def run_close_near_low_reversal_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                          size: float = 1.0,
                                          multiplier: float = 1.0,
                                          slippage_ticks: float = 0.0,
                                          commission_per_contract: float = 0.0,
                                          market_order: bool = True,
                                          tick_size: float = MNQ_TICK_SIZE,
                                          close_loc_max: float = 0.2,
                                          max_hold_days: int = 5,
                                          use_stop: bool = False,
                                          stop_atr_k: float = 2.0) -> dict:
    """df = the FULL 1-minute history including extended hours (needed for the all-hours stop check)."""
    if df is None or len(df) < 100:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    idx1 = df.index
    O1 = df["Open"].to_numpy(dtype=float)
    H1 = df["High"].to_numpy(dtype=float)
    L1 = df["Low"].to_numpy(dtype=float)
    C1 = df["Close"].to_numpy(dtype=float)
    n1 = len(df)

    # ---- daily RTH bars: 390 one-minute bars 09:30-15:59, not a roll date
    minute = idx1.hour.to_numpy() * 60 + idx1.minute.to_numpy()
    rth_pos = np.flatnonzero((minute >= 570) & (minute < 960))
    if len(rth_pos) == 0:
        raise StrategyCompileError("אין נרות RTH בדאטה")
    rth_dates = idx1[rth_pos].normalize().to_numpy()
    uniq, first_i, counts = np.unique(rth_dates, return_index=True, return_counts=True)
    first_pos = rth_pos[first_i]
    last_pos = rth_pos[first_i + counts - 1]
    roll_dates = _load_mnq_roll_dates()
    roll_arr = np.array(sorted(pd.Timestamp(d).to_datetime64() for d in roll_dates)) if roll_dates else np.array([], dtype="datetime64[ns]")
    valid = (counts == 390) & (minute[first_pos] == 570) & (minute[last_pos] == 959)
    valid &= np.array([pd.Timestamp(d).date() not in roll_dates for d in uniq], dtype=bool)
    sel = np.flatnonzero(valid)
    n_days = len(sel)
    if n_days < 20:
        raise StrategyCompileError("אין מספיק ימי RTH מלאים")
    dates = pd.DatetimeIndex(uniq[sel])
    close_pos = last_pos[sel]
    D_close = C1[close_pos]
    D_high = np.maximum.reduceat(H1[rth_pos], first_i)[sel]
    D_low = np.minimum.reduceat(L1[rth_pos], first_i)[sel]
    rng = D_high - D_low
    close_loc = np.where(rng > 0, (D_close - D_low) / np.where(rng > 0, rng, 1), np.nan)
    gap_days = np.concatenate([[0], np.diff(dates.values).astype("timedelta64[D]").astype(int)])
    atr14 = pd.Series(rng).rolling(14).mean().to_numpy(dtype=float)  # includes the entry day itself

    use_stop = bool(use_stop) and float(stop_atr_k) > 0  # stop_atr_k is ignored unless USE_STOP is on
    sig = close_loc <= float(close_loc_max)
    if use_stop:
        sig = sig & np.isfinite(atr14)  # a stop needs an ATR; days before 14 valid days exist can't trade
    max_n = max(1, int(max_hold_days))
    max_gap_days = 4  # a trade needs consecutive valid days at most 4 calendar days apart (no missing data)

    entry_pos_l, exit_pos_l, entry_raw_l, exit_raw_l, reasons, worst_open_l = [], [], [], [], [], []
    free_from = 0
    for i in np.flatnonzero(sig):
        if i < free_from:
            continue
        e = None
        for k in range(1, max_n + 1):
            j = i + k
            if j >= n_days:
                break
            if D_close[j] > D_close[i] or k == max_n:
                e = j
                break
        if e is None:
            continue
        if not (gap_days[i + 1:e + 1] <= max_gap_days).all():
            continue
        if roll_arr.size and ((roll_arr >= dates[i].to_datetime64()) & (roll_arr <= dates[e].to_datetime64())).any():
            continue
        entry = D_close[i]
        a, b = close_pos[i] + 1, close_pos[e]
        stopped = False
        exit_pos, exit_raw = b, D_close[e]
        reason = "UP_CLOSE" if D_close[e] > entry else "MAX_DAYS"
        if use_stop:
            stop = entry - float(stop_atr_k) * atr14[i]
            hit = np.flatnonzero(L1[a:b + 1] <= stop)
            if len(hit):
                m = a + int(hit[0])
                exit_raw = O1[m] if O1[m] <= stop else stop  # gap below the stop fills at the bar's open
                exit_pos, stopped, reason = m, True, "STOP"
        lo = L1[a:exit_pos + 1].min()
        entry_pos_l.append(int(close_pos[i]))
        exit_pos_l.append(int(exit_pos))
        entry_raw_l.append(float(entry))
        exit_raw_l.append(float(exit_raw))
        reasons.append(reason)
        worst_open_l.append(float(lo - entry))
        free_from = int(np.searchsorted(close_pos, exit_pos, side="left")) if stopped else e

    n_trades = len(entry_raw_l)
    slippage_amount = (float(slippage_ticks) * float(tick_size)) if market_order else 0.0
    entry_prices_arr = np.asarray(entry_raw_l, dtype=float)
    exit_prices_arr = np.asarray(exit_raw_l, dtype=float)
    entry_idx_arr = np.asarray(entry_pos_l, dtype=np.int64)
    exit_idx_arr = np.asarray(exit_pos_l, dtype=np.int64)

    entry_fill_arr = entry_prices_arr + slippage_amount
    exit_fill_arr = exit_prices_arr - slippage_amount
    pnl = (exit_fill_arr - entry_fill_arr) * size * multiplier
    commission_total = float(commission_per_contract) * size * 2.0
    pnl = pnl - commission_total
    return_frac = np.divide(exit_fill_arr - entry_fill_arr, entry_fill_arr,
                            out=np.zeros(n_trades), where=entry_fill_arr != 0)

    position_delta = np.zeros(n1)
    np.add.at(position_delta, entry_idx_arr, 1.0)
    np.add.at(position_delta, exit_idx_arr, -1.0)
    position_flag = np.cumsum(position_delta)

    entry_price_series = pd.Series(np.nan, index=np.arange(n1))
    entry_price_series.iloc[entry_idx_arr] = entry_fill_arr
    entry_price_ffilled = entry_price_series.ffill().to_numpy()
    unrealized = np.where(position_flag > 0, (C1 - entry_price_ffilled) * size * multiplier, 0.0)

    realized_pnl_step = np.zeros(n1)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n1 else 0.0

    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0
    first_close = float(C1[0]) if n1 else 0.0
    last_close = float(C1[-1]) if n1 else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(idx1[entry_idx_arr]),
        "ExitTime": pd.to_datetime(idx1[exit_idx_arr]),
        "EntryPrice": entry_fill_arr,
        "ExitPrice": exit_fill_arr,
        "Size": np.full(n_trades, size),  # always long
        "PnL": pnl,
        "ReturnPct": return_frac,
        "ExitReason": np.array(reasons, dtype=object),
        "EntryLabel": np.full(n_trades, "CNL", dtype=object),
        "WorstOpen": np.asarray(worst_open_l, dtype=float),  # worst open loss in points (min 1-min low - entry)
    })

    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }


# ======================================================= portfolio_fhm_cnl
# Portfolio of two EXISTING built-in strategies - this block does NOT contain any trading logic of its own: it calls
# run_first_hour_momentum_backtest and run_close_near_low_reversal_backtest on the same 1-minute data and merges
# their trades. Contracts are passed as each engine's own `size`, so they multiply that strategy's PnL AND costs per trade.
def _prefixed_inputs_block(code: str, prefix: str) -> str:
    return "".join(f"{prefix}{it['name']} = {it['value']!r}  # input\n" for it in parse_strategy_inputs(code))


PORTFOLIO_FHM_CNL_CODE = (
    "# strategy: portfolio_fhm_cnl\n"
    "# Runs the EXISTING engines of 'First Hour Momentum (built-in)' and 'Close Near Low Reversal (built-in)' on\n"
    "# the same 1-minute data and merges their trades into one result. Each strategy keeps its own one-trade-at-a-\n"
    "# time rule; the two can be in a position at the same time (separate positions).\n"
    "# *_CONTRACTS multiplies that strategy's PnL and costs per trade. The Account 'Contracts per trade' field is\n"
    "# ignored here. Every FHM_* / CNL_* input has the same meaning and default as in the library strategy.\n"
    "# Trades are labeled FHM / CNL in the trade list; chart markers: FHM long / FHM short / FHM add / CNL.\n"
    "# section: First Hour Momentum (FHM_ inputs)\n"
    "FHM_ENABLE = True  # input\n"
    "FHM_CONTRACTS = 1  # input\n"
    + _prefixed_inputs_block(FIRST_HOUR_MOMENTUM_CODE, "FHM_")
    + "# section: Close Near Low Reversal (CNL_ inputs)\n"
    "CNL_ENABLE = True  # input\n"
    "CNL_CONTRACTS = 1  # input\n"
    + _prefixed_inputs_block(CLOSE_NEAR_LOW_REVERSAL_CODE, "CNL_")
)


def _mtm_drawdown_pct(close: np.ndarray, idx: pd.DatetimeIndex, trades: pd.DataFrame, cash: float, multiplier: float) -> float:
    """Bar-level mark-to-market max drawdown in % of the running equity peak (negative number) - the same formula the
    single-strategy engines use for stats["Max. Drawdown [%]"]; open positions are marked at every 1-minute close."""
    n = len(close)
    if trades.empty:
        return 0.0
    a = idx.get_indexer(pd.DatetimeIndex(trades["EntryTime"]))
    b = idx.get_indexer(pd.DatetimeIndex(trades["ExitTime"]))
    realized = np.zeros(n)
    np.add.at(realized, b, trades["PnL"].to_numpy(dtype=float))
    unreal = np.zeros(n)
    for ai, bi, ep, sz in zip(a, b, trades["EntryPrice"].to_numpy(dtype=float), trades["Size"].to_numpy(dtype=float)):
        unreal[ai:bi] += (close[ai:bi] - ep) * sz * multiplier
    equity = cash + np.cumsum(realized) + unreal
    running_max = np.maximum.accumulate(equity)
    dd = np.where(running_max > 0, (equity - running_max) / running_max * 100, 0.0)
    return float(dd.min())


def _breakdown_row(name: str, trades: pd.DataFrame, max_dd_pct: float, cash: float) -> dict:
    pnl = trades["PnL"].to_numpy(dtype=float) if len(trades) else np.array([])
    gp, gl = float(pnl[pnl > 0].sum()), float(-pnl[pnl <= 0].sum())
    return dict(name=name, trades=int(len(pnl)), net=float(pnl.sum()), pf=(gp / gl) if gl > 0 else None,
                win_rate=float((pnl > 0).mean() * 100) if len(pnl) else 0.0, max_dd=abs(max_dd_pct) / 100 * cash)


def run_portfolio_fhm_cnl_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                    size: float = 1.0,  # ignored - contracts are per strategy (FHM_CONTRACTS / CNL_CONTRACTS)
                                    multiplier: float = 1.0,
                                    slippage_ticks: float = 0.0,
                                    commission_per_contract: float = 0.0,
                                    market_order: bool = True,
                                    tick_size: float = MNQ_TICK_SIZE,
                                    fhm_enable: bool = True, fhm_contracts: int = 1,
                                    fhm_enable_long: bool = True, fhm_enable_short: bool = True,
                                    fhm_use_structural_stop: bool = True, fhm_stop_pct: float = 0.5,
                                    fhm_enable_add_on: bool = True, fhm_add_stop_shared: bool = False,
                                    fhm_add_stop_pct: float = 0.5, fhm_use_30m_trail: bool = True,
                                    fhm_max_r_pct: float = 1.0, fhm_min_fh_pct: float = 0.125,
                                    cnl_enable: bool = True, cnl_contracts: int = 1,
                                    cnl_close_loc_max: float = 0.2, cnl_max_hold_days: int = 5,
                                    cnl_use_stop: bool = False, cnl_stop_atr_k: float = 2.0) -> dict:
    """df = the FULL 1-minute history including extended hours (both engines need it)."""
    n_f, n_c = int(round(float(fhm_contracts))), int(round(float(cnl_contracts)))
    run_f, run_c = bool(fhm_enable) and n_f >= 1, bool(cnl_enable) and n_c >= 1
    if not (run_f or run_c):
        raise StrategyCompileError("הפעל לפחות אסטרטגיה אחת (FHM_ENABLE / CNL_ENABLE) עם מספר חוזים חיובי")
    cost_kw = dict(cash=cash, multiplier=multiplier, slippage_ticks=slippage_ticks,
                   commission_per_contract=commission_per_contract, market_order=market_order)
    parts, engine_stats = [], {}
    if run_f:
        st = run_first_hour_momentum_backtest(
            df, **cost_kw, size=float(n_f), tick_size=tick_size,
            enable_long=fhm_enable_long, enable_short=fhm_enable_short, use_structural_stop=fhm_use_structural_stop,
            stop_pct=fhm_stop_pct, enable_add_on=fhm_enable_add_on, add_stop_shared=fhm_add_stop_shared,
            add_stop_pct=fhm_add_stop_pct, use_30m_trail=fhm_use_30m_trail, max_r_pct=fhm_max_r_pct, min_fh_pct=fhm_min_fh_pct)
        t = st["_trades"].copy()
        t["Source"] = "FHM"
        is_long = (t["Direction"] == "LONG").to_numpy()
        base = np.where(is_long, "FHM long", "FHM short")
        t["EntryLabel"] = np.where((t["Leg"] == "ADD").to_numpy(), "FHM add", base)
        t["ExitReason"] = "FHM " + t["ExitReason"].astype(str)
        parts.append(t)
        engine_stats["FHM"] = st
    if run_c:
        st = run_close_near_low_reversal_backtest(
            df, **cost_kw, size=float(n_c), tick_size=tick_size, close_loc_max=cnl_close_loc_max,
            max_hold_days=int(cnl_max_hold_days), use_stop=cnl_use_stop, stop_atr_k=cnl_stop_atr_k)
        t = st["_trades"].copy()
        t["Source"] = "CNL"
        t["EntryLabel"] = "CNL"
        t["ExitReason"] = "CNL " + t["ExitReason"].astype(str)
        parts.append(t)
        engine_stats["CNL"] = st

    trades = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    trades = trades.sort_values(["EntryTime", "ExitTime"], kind="stable").reset_index(drop=True)

    close = df["Close"].to_numpy(dtype=float)
    idx = df.index
    if len(engine_stats) == 1:  # a single strategy enabled -> exactly that engine's own drawdown figure
        (only,) = engine_stats.values()
        combined_dd_pct = float(only["Max. Drawdown [%]"])
    else:
        combined_dd_pct = _mtm_drawdown_pct(close, idx, trades, cash, multiplier)
    breakdown = []
    for src, label in (("FHM", "First Hour Momentum (FHM)"), ("CNL", "Close Near Low Reversal (CNL)")):
        if src in engine_stats:
            sub = trades[trades["Source"] == src]
            breakdown.append(_breakdown_row(label, sub, float(engine_stats[src]["Max. Drawdown [%]"]), cash))
    breakdown.append(_breakdown_row("Combined", trades, combined_dd_pct, cash))

    total_pnl = float(trades["PnL"].sum())
    equity_final = cash + total_pnl
    first_close, last_close = float(close[0]), float(close[-1])
    return {
        "Equity Final [$]": equity_final,
        "Return [%]": (equity_final - cash) / cash * 100 if cash else 0.0,
        "Max. Drawdown [%]": combined_dd_pct,
        "Buy & Hold Return [%]": ((last_close - first_close) / first_close * 100) if first_close else 0.0,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades,
        "_breakdown": breakdown,
    }



# ======================================================= bb_rsi_reversal
# תצוגה בלבד (בדיקת הכניסות על הגרף) - LONG ONLY, נרות 1 דקה. הסיגנל מגיע מ-dashboard/bbr.py (אותו מודול של סימוני האינדיקטור "BB RSI
# Reversal" בגרף). המסלולים הישנים (EXIT_MODE 1/2/3, חלון 60/TIME_EXIT_MIN דקות) הם בדיוק research/bbr_exit_test.py (דרך
# research/bbr_study_lib.py), מועתקים כמו שהם - ראו research/bbr_strategy_parity_test.py. EXIT_MODE 4 (ברירת-מחדל חדשה) הוא מסלול
# פתוח-ללא-הגבלת-זמן: יציאה רק בסטופ/טארגט (או ROLL ביום רול). לא משנה/משתמש באף מנוע אחר.
BB_RSI_REVERSAL_CODE = """\
# strategy: bb_rsi_reversal
# LONG ONLY, 1-minute bars. VIEWING tool for the entries - not a tuned/approved strategy (research/bbr_exit_test.py: 0 of 12
# tested combinations passed the pre-set test). Signal = dashboard/bbr.py (the same code that draws the "BB RSI Reversal"
# chart indicator's BBR markers):
#   1. NEAR: the low of at least one of the last NEAR_LOOKBACK bars (reversal bar included; 2 = the reversal bar or the bar before)
#      <= that bar's own lower 3-sigma Bollinger band (SMA21, population stdev) + NEAR_ATR x ATR(14).
#   2. OVERSOLD: RSI(14, Wilder) < RSI_LEVEL on the reversal bar or any of the 3 bars before it
#      (RSI_ON_BAR_ONLY = True -> on the reversal bar itself only).
#   3. REVERSAL CANDLE: green bar whose body <= BODY_FRAC x the average body of the previous 3 bars, and >= 2 of those 3 bars red.
#   4. USE_PRIOR_DROP (OFF by default): over the DROP_BARS bars before the reversal bar, price fell at least DROP_ATR x ATR
#      (from the highest high to the lowest low at/after it).
# ENTRY_MODE: 2 (default) = BUY STOP at the reversal bar's high + 1 tick, valid for the next ENTRY_VALID_BARS bars (fills at the
#   bar's open if it gaps above; not triggered in time -> the signal is cancelled);  1 = at the close of the reversal bar.
# ONE TRADE AT A TIME: while a trade is open every new signal (and any new pending buy stop) is ignored; if two pending buy
#   stops overlap, the one that fills first opens the trade and the other is cancelled.
# STOP_MODE: 1 (default) = reversal bar low - 1 tick;  2 = lowest low of the last 10 bars - 1 tick;  3 = that low - 0.5 x ATR.
#   Active for the whole trade; checked on every 1-minute bar at all hours; a gap through the stop fills at that bar's open.
# EXIT_MODE: 4 (default) = fixed target entry + TP_POINTS, NO time limit: the trade exits ONLY at the stop, the target, or -
#   if it is still open on a contract roll date - at the close of the last bar before the roll (reason ROLL). It may stay open
#   overnight and over weekends. MAX_HOLD_MIN = 0 means no limit (>0 = exit at the close of the last bar within that many
#   minutes, reason TIME; applies to EXIT_MODE 4 only). Same bar stop and target -> the STOP wins. The target is checked from
#   the bar after the entry bar.
#   Older modes (kept): 1 = SMA21 target recomputed each bar (max hold 60 min); 2 = target entry + 2R (max hold 60 min);
#   3 = time exit after TIME_EXIT_MIN minutes. They only trade signals whose forward window is complete and gap-free.
# Exit reasons on the chart: STOP / TARGET / ROLL (and SMA21 / TIME for the older modes). Costs come from the Settings fields.
# Roll dates are skipped for signals and entries. A trade still open at the very end of the data is not listed yet.
NEAR_ATR = 0.5             # input
NEAR_LOOKBACK = 2          # input
BODY_FRAC = 0.75           # input
RSI_LEVEL = 30             # input
RSI_ON_BAR_ONLY = False    # input
USE_PRIOR_DROP = False     # input
DROP_BARS = 20             # input
DROP_ATR = 4               # input
ENTRY_MODE = 2             # input
ENTRY_VALID_BARS = 3       # input
STOP_MODE = 1              # input
EXIT_MODE = 4              # input
TP_POINTS = 30             # input
MAX_HOLD_MIN = 0           # input
TIME_EXIT_MIN = 30         # input
"""


def _bbr_resolve_entries(sig, entry_mode, valid_bars, o, h, c, tmin, n, tick):
    """-> (sig kept, entry bar e, entry price). Mode 1: at the close of the reversal bar. Mode 2: buy stop at high+tick valid for
    the next `valid_bars` bars (first bar whose high >= trigger fills at max(open, trigger)); the validity window must not hide
    a data gap (its clock span <= valid_bars + 7 minutes; = 10 for the original 3 bars)."""
    sig = np.asarray(sig, dtype=np.int64)
    if entry_mode == 1:
        return sig, sig.copy(), c[sig]
    k = int(valid_bars)
    sig = sig[sig + k < n]
    trig = h[sig] + tick
    near = (tmin[sig + k] - tmin[sig]) <= k + 7
    sig, trig = sig[near], trig[near]
    hit = np.column_stack([h[sig + j] >= trig for j in range(1, k + 1)]) if len(sig) else np.zeros((0, k), dtype=bool)
    any_hit = hit.any(axis=1)
    sig, trig, hit = sig[any_hit], trig[any_hit], hit[any_hit]
    e = sig + hit.argmax(axis=1) + 1
    return sig, e, np.maximum(o[e], trig)


def _bbr_first_stop_or_target(low, high, start, limit, sl, tp):
    """First bar in [start, limit) with low <= sl (stop) or high >= tp (target); a same-bar tie -> STOP. -> (idx, kind) or (None, None).
    Chunked + growing window, like the other engines' searches (no O(n) slice per trade)."""
    pos = int(start)
    chunk = 1024
    while pos < limit:
        end = min(int(limit), pos + chunk)
        s_hit = low[pos:end] <= sl
        t_hit = high[pos:end] >= tp
        hit = s_hit | t_hit
        if hit.any():
            j = int(np.argmax(hit))
            return pos + j, ("stop" if s_hit[j] else "target")
        pos = end
        chunk = min(chunk * 4, 1 << 20)
    return None, None


def _bbr_open_ended_exits(e, entry, stop, tp_points, entry_b, o, h, l, c, tmin, roll_day, max_hold_min, n):
    """EXIT_MODE 4: for each trade find the first stop/target bar with NO time limit (overnight/weekends allowed). Returns arrays
    (resolved, exit_bar, exit_price, reason). A trade still open on a roll date closes at the close of the last bar before the roll
    (ROLL); with max_hold_min > 0 it closes at the close of the last bar within that many minutes (TIME). Unresolved (end of data)
    -> resolved False."""
    m = len(e)
    resolved = np.zeros(m, dtype=bool)
    ex_bar = np.zeros(m, dtype=np.int64)
    ex_px = np.zeros(m)
    reason = np.empty(m, dtype=object)
    roll_starts = np.flatnonzero(roll_day & ~np.r_[False, roll_day[:-1]])
    for k in range(m):
        ek = int(e[k])
        en, st = float(entry[k]), float(stop[k])
        tp = en + float(tp_points)
        if entry_b and l[ek] <= st:                 # the fill bar itself traded down through the stop -> stopped in the fill bar
            resolved[k], ex_bar[k], ex_px[k], reason[k] = True, ek, st, "STOP"
            continue
        pos = int(np.searchsorted(roll_starts, ek, side="right"))
        r = int(roll_starts[pos]) if pos < len(roll_starts) else n          # first bar of the next roll date
        t_lim = int(np.searchsorted(tmin, tmin[ek] + max_hold_min, side="right")) if max_hold_min > 0 else n
        limit = min(r, t_lim, n)
        idx, kind = _bbr_first_stop_or_target(l, h, ek + 1, limit, st, tp)
        if kind == "stop":
            resolved[k], ex_bar[k], ex_px[k], reason[k] = True, idx, min(st, o[idx]), "STOP"      # gap through the stop -> that bar's open
        elif kind == "target":
            resolved[k], ex_bar[k], ex_px[k], reason[k] = True, idx, tp, "TARGET"
        elif r < n and r <= t_lim:
            resolved[k], ex_bar[k], ex_px[k], reason[k] = True, r - 1, c[r - 1], "ROLL"
        elif max_hold_min > 0 and t_lim < n:
            resolved[k], ex_bar[k], ex_px[k], reason[k] = True, t_lim - 1, c[t_lim - 1], "TIME"
    return resolved, ex_bar, ex_px, reason


def _bbr_select_sequential(sig, e, ex_bar, priority="fill"):
    """One trade at a time. A candidate is eligible only if its signal bar is AFTER the previous accepted trade's exit bar (a
    signal/pending order created while a trade is open is ignored). priority='fill': candidates are taken in order of fill bar (the
    pending order that fills first opens the trade, the other overlapping one is cancelled); 'signal': chronological by signal bar
    (the older order wins - the rule research/bbr_exit_test.py used). Returns a boolean accept mask aligned to the inputs."""
    order = np.lexsort((sig, e)) if priority == "fill" else np.lexsort((e, sig))
    accept = np.zeros(len(sig), dtype=bool)
    busy = -1
    for k in order:
        if sig[k] > busy:
            accept[k] = True
            busy = ex_bar[k]
    return accept


def _bbr_fmt_hold(minutes):
    minutes = int(round(minutes))
    d, rem = divmod(minutes, 1440)
    hh, mm = divmod(rem, 60)
    if d:
        return f"{d}d {hh}h {mm}m"
    return f"{hh}h {mm}m" if hh else f"{mm}m"




def run_bb_rsi_reversal_backtest(df: pd.DataFrame, *, cash: float = 100_000.0,
                                  size: float = 1.0,
                                  multiplier: float = 1.0,
                                  slippage_ticks: float = 0.0,
                                  commission_per_contract: float = 0.0,
                                  market_order: bool = True,
                                  tick_size: float = MNQ_TICK_SIZE,
                                  near_atr: float = 0.5,
                                  near_lookback: int = 2,
                                  body_frac: float = 0.75,
                                  rsi_level: float = 30.0,
                                  rsi_on_bar_only: bool = False,
                                  use_prior_drop: bool = False,
                                  drop_bars: int = 20,
                                  drop_atr: float = 4.0,
                                  entry_mode: int = 2,
                                  entry_valid_bars: int = 3,
                                  stop_mode: int = 1,
                                  exit_mode: int = 4,
                                  tp_points: float = 30.0,
                                  max_hold_min: int = 0,
                                  time_exit_min: int = 30) -> dict:
    """df = the FULL 1-minute history (the signal is defined on 1-minute bars; indicators run over the whole sequence like
    TradingView). Long only, one trade at a time."""
    if df is None or len(df) < bbr.WARMUP_BARS + 100:
        raise StrategyCompileError("אין מספיק נרות להרצה")
    print(f"Backtest starting on {len(df)} bars from {df.index[0]} to {df.index[-1]}", flush=True)

    idx = df.index
    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    n = len(c)
    tmin = idx.to_numpy().astype("datetime64[m]").astype("int64")
    tick = float(tick_size)

    entry_mode = 2 if int(entry_mode) == 2 else 1
    entry_valid_bars = max(1, min(20, int(entry_valid_bars)))
    stop_mode = int(stop_mode) if int(stop_mode) in (1, 2, 3) else 1
    exit_mode = int(exit_mode) if int(exit_mode) in (1, 2, 3, 4) else 4
    max_hold_min = max(0, int(max_hold_min))
    horizon = int(max(1, min(240, int(time_exit_min)))) if exit_mode == 3 else 60
    drop_b = max(2, min(20, int(drop_bars))) if bool(use_prior_drop) else 0

    ind = bbr.compute_indicators(df)
    masks = bbr.signal_masks(df, ind, near_atr=float(near_atr), body_frac=float(body_frac),
                             rsi_level=float(rsi_level),
                             rsi_window=0 if bool(rsi_on_bar_only) else bbr.DEFAULT_RSI_WINDOW,
                             drop_bars=drop_b, drop_atr=float(drop_atr),
                             near_lookback=max(1, min(21, int(near_lookback))))
    sma = ind["sma"].to_numpy()
    lower = ind["lower"].to_numpy()
    atr = ind["atr"].to_numpy()
    rsi = ind["rsi"].to_numpy()
    sma_prev = np.r_[np.nan, sma[:-1]]       # causal: the SMA level known at each bar's open

    # ---- data validity (same rules as research/bbr_study_lib.py)
    roll_dates = _load_mnq_roll_dates()
    if roll_dates:
        roll_ts = pd.to_datetime(sorted(roll_dates))
        sess_lbl = (idx - pd.Timedelta(hours=18)).normalize()
        roll_day = np.asarray(sess_lbl.isin(roll_ts) | idx.normalize().isin(roll_ts))
    else:
        roll_day = np.zeros(n, dtype=bool)
    gap10 = np.zeros(n, dtype=bool)
    gap10[1:] = np.diff(tmin) > 10
    cg = np.cumsum(gap10)
    lookback_ok = np.zeros(n, dtype=bool)
    lookback_ok[20:] = (tmin[20:] - tmin[:-20]) <= 30
    fin = np.isfinite(sma) & np.isfinite(lower) & np.isfinite(atr) & np.isfinite(rsi)
    base_valid = lookback_ok & (np.arange(n) >= bbr.WARMUP_BARS) & ~roll_day & fin
    sig = np.flatnonzero(masks["signal"] & base_valid).astype(np.int64)

    # ---- entry + stop
    sig, e, entry = _bbr_resolve_entries(sig, entry_mode, entry_valid_bars, o, h, c, tmin, n, tick)
    low10 = pd.Series(l).rolling(10).min().to_numpy()
    if stop_mode == 1:
        stop = l[sig] - tick                                   # reversal bar low - 1 tick
    elif stop_mode == 2:
        stop = low10[sig] - tick
    else:
        stop = low10[sig] - 0.5 * atr[sig]

    entry_b = entry_mode == 2
    if exit_mode == 4:
        # ---- open-ended: no time limit; the entry bar must not be on a roll date; stop below entry
        keep = (entry - stop > 0) & ~roll_day[e]
        sig, e, entry, stop = sig[keep], e[keep], entry[keep], stop[keep]
        resolved, ex_bar, ex_px, ex_reason = _bbr_open_ended_exits(
            e, entry, stop, float(tp_points), entry_b, o, h, l, c, tmin, roll_day, max_hold_min, n)
        sig, e, entry, stop = sig[resolved], e[resolved], entry[resolved], stop[resolved]
        ex_bar, ex_px, ex_reason = ex_bar[resolved], ex_px[resolved], ex_reason[resolved]
    else:
        # ---- legacy fixed-window modes (identical to research/bbr_study_lib.simulate_trades): window must be gap-free, stop below entry
        hi = np.searchsorted(tmin, tmin[e] + horizon, side="right") - 1
        hic = np.minimum(hi, n - 1)
        ok = (hi > e) & (tmin[hic] >= tmin[e] + horizon - 10) & ((cg[hic] - cg[e]) == 0)
        keep = ok & (entry - stop > 0)
        if exit_mode == 1:
            keep &= sma[e] > entry                              # entry already at/above the SMA -> no target -> no trade
        sig, e, entry, stop, hi = sig[keep], e[keep], entry[keep], stop[keep], hi[keep]

        BIG = 10 ** 6
        ar = np.arange(horizon)[None, :]
        ex_bar_l, ex_px_l, ex_reason_l = [], [], []
        for s0 in range(0, len(e), 15000):
            sl = slice(s0, s0 + 15000)
            ee, en, st, hh = e[sl], entry[sl], stop[sl], hi[sl]
            R = en - st
            cols = ee[:, None] + 1 + ar
            valid = cols <= hh[:, None]
            cc = np.minimum(cols, n - 1)
            Hm = np.where(valid, h[cc], np.nan)
            Lm = np.where(valid, l[cc], np.nan)
            Om = np.where(valid, o[cc], np.nan)
            sm = (Lm <= st[:, None]) & valid
            k_stop = np.where(sm.any(axis=1), sm.argmax(axis=1), BIG)
            fill_bar_stop = (l[ee] <= st) if entry_b else np.zeros(len(ee), dtype=bool)

            def _first(mask):
                return np.where(mask.any(axis=1), mask.argmax(axis=1), BIG + 1)

            if exit_mode == 1:
                Tm = np.where(valid, sma_prev[cc], np.nan)
                k_t = _first((Hm >= Tm) & valid)
            elif exit_mode == 2:
                tgt = en + 2 * R
                k_t = _first((Hm >= tgt[:, None]) & valid)
            else:
                k_t = np.full(len(ee), BIG + 1)
            stop_first = (k_stop < BIG) & (k_stop <= k_t)
            tgt_first = (k_t < k_stop) & (k_t <= BIG)
            kk_s = np.minimum(k_stop, horizon - 1)
            stop_fill = np.minimum(st, Om[np.arange(len(ee)), kk_s])
            stop_fill = np.where(np.isnan(stop_fill), st, stop_fill)
            kk_t = np.minimum(k_t, horizon - 1)
            if exit_mode == 1:
                tprice = Tm[np.arange(len(ee)), kk_t]
            elif exit_mode == 2:
                tprice = tgt
            else:
                tprice = np.zeros(len(ee))
            exit_bar = np.where(fill_bar_stop, ee, np.where(stop_first, ee + 1 + kk_s,
                                                              np.where(tgt_first, ee + 1 + kk_t, hh)))
            exit_px = np.where(fill_bar_stop, st, np.where(stop_first, stop_fill,
                                                            np.where(tgt_first, tprice, c[np.minimum(hh, n - 1)])))
            tgt_name = "SMA21" if exit_mode == 1 else "TARGET"
            reason = np.where(fill_bar_stop | stop_first, "STOP", np.where(tgt_first, tgt_name, "TIME"))
            ex_bar_l.append(exit_bar)
            ex_px_l.append(exit_px)
            ex_reason_l.append(reason)
        if len(e):
            ex_bar = np.concatenate(ex_bar_l).astype(np.int64)
            ex_px = np.concatenate(ex_px_l).astype(float)
            ex_reason = np.concatenate(ex_reason_l).astype(object)
        else:
            ex_bar, ex_px, ex_reason = np.zeros(0, np.int64), np.zeros(0), np.zeros(0, dtype=object)

    # ---- one trade at a time
    # EXIT_MODE 4 (the new rules): real-time ordering - when two pending buy stops overlap, the one that FILLS first opens the trade.
    # EXIT_MODE 1/2/3 (legacy): the exact research ordering (research/bbr_exit_test.py - the OLDER signal wins), so the old settings
    # keep reproducing the research trade for trade. Entry mode 1 (fill == signal bar) is identical under both.
    accept = _bbr_select_sequential(sig, e, ex_bar, "fill" if exit_mode == 4 else "signal")
    order = np.lexsort((sig, e))
    order = order[accept[order]]                       # chronological by entry bar
    sig, e, entry, stop = sig[order], e[order], entry[order], stop[order]
    ex_bar, ex_px, ex_reason = ex_bar[order], ex_px[order], ex_reason[order]

    n_trades = len(sig)
    slippage_amount = (float(slippage_ticks) * tick) if market_order else 0.0
    entry_fill_arr = entry + slippage_amount
    exit_fill_arr = ex_px - slippage_amount
    pnl = (exit_fill_arr - entry_fill_arr) * size * multiplier
    pnl = pnl - float(commission_per_contract) * size * 2.0
    return_frac = np.divide(exit_fill_arr - entry_fill_arr, entry_fill_arr,
                            out=np.zeros(n_trades), where=entry_fill_arr != 0)

    entry_idx_arr = e.astype(np.int64)
    exit_idx_arr = ex_bar.astype(np.int64)
    position_delta = np.zeros(n)
    np.add.at(position_delta, entry_idx_arr, 1.0)
    np.add.at(position_delta, exit_idx_arr, -1.0)
    position_flag = np.cumsum(position_delta)
    entry_price_series = pd.Series(np.nan, index=np.arange(n))
    if n_trades:
        entry_price_series.iloc[entry_idx_arr] = entry_fill_arr
    entry_price_ffilled = entry_price_series.ffill().to_numpy()
    unrealized = np.where(position_flag > 0, (c - entry_price_ffilled) * size * multiplier, 0.0)
    realized_pnl_step = np.zeros(n)
    np.add.at(realized_pnl_step, exit_idx_arr, pnl)
    realized_pnl_cum = np.cumsum(realized_pnl_step)

    equity_curve = cash + realized_pnl_cum + unrealized
    running_max = np.maximum.accumulate(equity_curve)
    drawdown_pct = np.where(running_max > 0, (equity_curve - running_max) / running_max * 100, 0.0)
    max_dd_pct = float(drawdown_pct.min()) if n else 0.0
    equity_final = cash + float(pnl.sum())
    return_total_pct = (equity_final - cash) / cash * 100 if cash else 0.0
    first_close = float(c[0]) if n else 0.0
    last_close = float(c[-1]) if n else 0.0
    buy_hold_pct = ((last_close - first_close) / first_close * 100) if first_close else 0.0

    # ---- per-trade details (reversal bar, RSI, band, distance from the band in ATR, stop distance, holding time)
    rev_idx = sig
    rev_time = pd.DatetimeIndex(idx[rev_idx]) if n_trades else pd.DatetimeIndex([])
    rev_il = to_display_naive(rev_time) if n_trades else rev_time
    rsi_rev = rsi[rev_idx] if n_trades else np.zeros(0)
    band_rev = lower[rev_idx] if n_trades else np.zeros(0)
    # distance of the NEAR bar from its own band, in that bar's ATR (negative = below the band): the bar within the last
    # NEAR_LOOKBACK bars (reversal bar included) with the smallest distance = the one that satisfied "near" (it is <= NEAR_ATR).
    # NEAR_LOOKBACK = 2 -> exactly the old fmin(reversal bar, previous bar) (same values, same text); above 2 the bar offset is shown.
    nl = max(1, min(21, int(near_lookback)))
    if n_trades:
        offs = np.arange(nl)
        bars_k = np.maximum(rev_idx[:, None] - offs[None, :], 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            d_mat = (l[bars_k] - lower[bars_k]) / atr[bars_k]
        dist_atr = np.fmin.reduce(d_mat, axis=1)
        near_off = np.where(np.isnan(d_mat), np.inf, d_mat).argmin(axis=1)
    else:
        dist_atr, near_off = np.zeros(0), np.zeros(0, dtype=int)
    stop_dist = entry - stop                                              # points, from the entry price
    hold_min = (tmin[exit_idx_arr] - tmin[entry_idx_arr]).astype(float) if n_trades else np.zeros(0)
    details = np.array([
        f"Rev {rev_time[i]:%Y-%m-%d %H:%M} ET / {rev_il[i]:%H:%M} IL · RSI {rsi_rev[i]:.1f} · band {band_rev[i]:.2f} · "
        f"{dist_atr[i]:+.2f} ATR{(' (bar -%d)' % near_off[i]) if (nl > 2 and near_off[i] > 0) else ''} · stop {stop_dist[i]:.2f} pts · held {_bbr_fmt_hold(hold_min[i])} · {ex_reason[i]}"
        for i in range(n_trades)], dtype=object)

    trades_df = pd.DataFrame({
        "EntryTime": pd.to_datetime(idx[entry_idx_arr]),
        "ExitTime": pd.to_datetime(idx[exit_idx_arr]),
        "EntryPrice": entry_fill_arr,
        "ExitPrice": exit_fill_arr,
        "Size": np.full(n_trades, size),  # always long
        "PnL": pnl,
        "ReturnPct": return_frac,
        "ExitReason": ex_reason,
        "EntryLabel": np.full(n_trades, "BBR", dtype=object),
        "RevBarTime": rev_time,
        "RSI": rsi_rev,
        "BandValue": band_rev,
        "DistBandATR": dist_atr,
        "StopDistPts": stop_dist,
        "HoldMin": hold_min,
        "Details": details,
    })
    return {
        "Equity Final [$]": equity_final,
        "Return [%]": return_total_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Buy & Hold Return [%]": buy_hold_pct,
        "Sharpe Ratio": None,
        "Sortino Ratio": None,
        "_trades": trades_df,
    }
