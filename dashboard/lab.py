"""
lab.py — "מעבדת אסטרטגיות": קטלוג האסטרטגיות המובנות, הרצה אחידה של המנועים
המהירים, ואופטימיזציית פרמטרים.

מרכז במקום אחד את מה שהיה מפוזר בין app.py (if/elif לפי המנוע) ל-strategy.py
(תבניות הקוד ורשימת ה-inputs המוכרים): לכל מנוע רשומה אחת עם שם בעברית, הסבר,
תבנית הקוד, מפת הפרמטרים (שם ה-"# input" -> פרמטר המנוע) והפונקציה שמריצה.

הוספת אסטרטגיה מובנית חדשה = פונקציית מנוע ב-strategy.py + רשומה אחת ב-ENGINES.
"""
from __future__ import annotations

import itertools
import re
import math
import time

import numpy as np
import pandas as pd

from . import strategy as S

# ------------------------------------------------------------------ רישום המנועים
# params: (INPUT_NAME, engine_kwarg, caster, default)
_I, _F, _B = int, float, None   # _B = בוליאני (ראו _cast)
MNQ_TICK = 0.25


def _cast(caster, raw):
    """המרה בטוחה של ערך מהממשק: בוליאני מרשימה/מחרוזת, מספרים בלי NaN/inf."""
    if caster is _B:
        if isinstance(raw, list): return bool(raw)
        if isinstance(raw, str): return raw.strip().lower() in ("1", "true", "on", "yes", "כן")
        return bool(raw)
    v = float(raw)
    if not math.isfinite(v):
        raise ValueError("ערך לא סופי")
    return int(round(v)) if caster is _I else v

# ------------------------------------------------------------------ אפשרויות ביצוע משותפות
# קבוצות "יציאה" ו"סינון" שמתווספות לכל אסטרטגיה שרצה דרך הסימולטור המשותף. השמות
# שכבר קיימים בתבנית של המנוע (למשל BE_R ב-ORB) לא מתווספים שוב.
SHARED_EXEC_PARAMS = [
    # (שם קלט, שם ב-exec_opts, טיפוס, ברירת מחדל, קבוצה)
    ("BE_R", "be_r", _F, 0.0, "exit"), ("TRAIL_R", "trail_r", _F, 0.0, "exit"),
    ("TIME_STOP_BARS", "time_stop_bars", _I, 0, "exit"), ("EXIT_TIME", "exit_time", _I, 0, "exit"),
    ("ALLOW_LONG", "allow_long", _B, True, "filter"), ("ALLOW_SHORT", "allow_short", _B, True, "filter"),
    ("SESSION_START", "session_start", _I, 0, "filter"), ("SESSION_END", "session_end", _I, 0, "filter"),
    ("REGIME_MA", "regime_ma", _I, 0, "filter"), ("REGIME_MODE", "regime_mode", _I, 1, "filter"),
]
SHARED_EXEC_NAMES = {p[0] for p in SHARED_EXEC_PARAMS}
_SHARED_HEADERS = {"exit": "# section: יציאה (משותף לכל האסטרטגיות)", "filter": "# section: סינון (משותף לכל האסטרטגיות)"}


def _with_shared_block(code: str) -> str:
    """מוסיף לתבנית את שורות ה-# input המשותפות שעדיין לא קיימות בה, בשתי קבוצות."""
    present = {it["name"] for it in S.parse_strategy_inputs(code)}
    out = code if code.endswith("\n") else code + "\n"
    for group in ("exit", "filter"):
        lines = [f"{name} = {default!r}  # input" for name, _k, _c, default, g in SHARED_EXEC_PARAMS if g == group and name not in present]
        if lines:
            out += _SHARED_HEADERS[group] + "\n" + "\n".join(lines) + "\n"
    return out


def _attach_shared(engines: dict) -> dict:
    for key, eng in engines.items():
        if not eng.get("shared_exec"):
            continue
        eng["code"] = _with_shared_block(eng["code"])
        own = {p[0] for p in eng["params"]}
        eng["exec_params"] = [(n, k, c, d) for n, k, c, d, _g in SHARED_EXEC_PARAMS if n not in own]
    return engines


def _params_from_code(code: str) -> list:
    """רשימת params לרשומת ENGINES ישירות מתוך שורות ה-"# input" של התבנית, כשהשם
    של ה-kwarg במנוע הוא שם הקלט באותיות קטנות (המוסכמה במנועים של איתי)."""
    out = []
    for it in S.parse_strategy_inputs(code):
        v = it["value"]
        caster = _B if isinstance(v, bool) else (_I if isinstance(v, int) else _F)
        out.append((it["name"], it["name"].lower(), caster, v))
    return out


ENGINES: dict[str, dict] = {
    "sma_cross": {
        "timeframe": "15m",
        "title": "חציית ממוצע נע (SMA)",
        "desc": "לונג כשהסגירה חוצה מעל ממוצע SMA, יציאה כשחוצה מתחתיו. "
                "האסטרטגיה הבסיסית ביותר — טובה כקו ייחוס להשוואה.",
        "code": S.SMA_CODE,
        "params": [("SMA_PERIOD", "sma_period", _I, 20)],
        "runner": S.run_fast_sma_crossover_backtest,
        "default_marker": True,
    },
    "hammer_rsi": {
        "timeframe": "15m",
        "shared_exec": True,
        "title": "נר פטיש + RSI",
        "desc": "היפוך: נר פטיש (או פטיש הפוך), עם פילטר RSI קיצוני שאפשר לכבות. סטופ ויעד קבועים "
                "בנקודות. לונג ושורט.",
        "code": S.HAMMER_RSI_CODE,
        "params": [("USE_RSI", "use_rsi", _B, True), ("RSI_PERIOD", "rsi_period", _I, 14), ("RSI_OVERSOLD", "rsi_oversold", _F, 30.0),
                   ("RSI_OVERBOUGHT", "rsi_overbought", _F, 70.0), ("HAMMER_RATIO", "hammer_ratio", _F, 2.0),
                   ("STOP_LOSS_PTS", "stop_loss_pts", _F, 50.0), ("TAKE_PROFIT_PTS", "take_profit_pts", _F, 100.0)],
        "runner": S.run_hammer_rsi_backtest,
    },
    "fib_golden": {
        "timeframe": "15m",
        "shared_exec": True,
        "title": "פיבונאצ'י + יחס הזהב",
        "desc": "נקודות מפנה מגדירות רגל; כניסה בתיקון 0.618 עם אישור RSI/נר, "
                "סטופ מעבר לנקודת המפנה, יעד בהארכת 1.618. לונג ושורט.",
        "code": S.FIB_GOLDEN_CODE,
        "params": [("SWING_BARS", "swing_bars", _I, 20), ("MIN_LEG_PTS", "min_leg_pts", _F, 40.0),
                   ("ENTRY_FIB", "entry_fib", _F, 0.618), ("STOP_FIB", "stop_fib", _F, 1.0),
                   ("STOP_BUFFER_PTS", "stop_buffer_pts", _F, 5.0), ("TARGET_EXT", "target_ext", _F, 1.618),
                   ("RSI_CONFIRM", "rsi_confirm", _B, True), ("RSI_LEN", "rsi_len", _I, 14),
                   ("RSI_LONG_MAX", "rsi_long_max", _F, 45.0), ("RSI_SHORT_MIN", "rsi_short_min", _F, 55.0),
                   ("CANDLE_CONFIRM", "candle_confirm", _B, True), ("EMA_TREND", "ema_trend", _I, 200),
                   ("ALLOW_SHORT", "allow_short", _B, True)],
        "runner": S.run_fib_golden_backtest,
    },
    "orb": {
        "timeframe": "15m",
        "shared_exec": True,
        "title": "פריצת טווח פתיחה (ORB)",
        "desc": "הגבוה/הנמוך של הדקות הראשונות בסשן האמריקאי מגדירים טווח; סגירה "
                "מחוצה לו = כניסה. סטופ בצד השני, יעד לפי יחס סיכון/סיכוי, יציאה בסוף היום.",
        "code": S.ORB_CODE,
        "params": [("RANGE_MINUTES", "range_minutes", _I, 15), ("BUFFER_PTS", "buffer_pts", _F, 2.0),
                   ("STOP_PTS", "stop_pts", _F, 0.0), ("TARGET_RR", "target_rr", _F, 2.0),
                   ("MIN_RANGE_PTS", "min_range_pts", _F, 20.0), ("MAX_RANGE_PTS", "max_range_pts", _F, 200.0),
                   ("LAST_ENTRY_MIN", "last_entry_min", _I, 180), ("ALLOW_SHORT", "allow_short", _B, True),
                   ("ALLOW_LONG", "allow_long", _B, True), ("REGIME_MA", "regime_ma", _I, 0), ("REGIME_SLOPE", "regime_slope", _I, 10), ("REGIME_MODE", "regime_mode", _I, 1),
                   ("BE_R", "be_r", _F, 0.0), ("TRAIL_R", "trail_r", _F, 0.0),
                   ("MIN_RANGE_ATR", "min_range_atr", _F, 0.0), ("MAX_RANGE_ATR", "max_range_atr", _F, 0.0),
                   ("MIN_RANGE_PCT", "min_range_pct", _F, 0.0), ("MAX_RANGE_PCT", "max_range_pct", _F, 0.0),
                   ("PREV_DAY_MODE", "prev_day_mode", _I, 0), ("MIN_BRK_VOL", "min_brk_vol", _F, 0.0), ("MIN_VWAP_DIST_ATR", "min_vwap_dist_atr", _F, 0.0)],
        "runner": S.run_orb_backtest,
    },
    "ma_pullback": {
        "timeframe": "15m",
        "shared_exec": True,
        "title": "חזרה לממוצע היומי במגמה",
        "desc": "המבנה מהגרף הגבוה (יומי / 4 שעות / שעה): ממוצע נע עולה = מגמת עלייה. על הטיים-פריים הנסחר מחכים לנגיעה "
                "באזור הממוצע ולנר שסוגר חזרה מעליו, סטופ מתחת לשפל הנגיעה, יעד ביחס סיכון-סיכוי. "
                "מחקר נוב' 2026: בלי יתרון יציב אחרי עלויות (PF חציוני 0.94 עד 1.03). נשאר ככלי מחקר.",
        "code": S.MA_PULLBACK_CODE,
        "params": [("MA_LEN", "ma_len", _I, 150), ("REGIME_SLOPE", "regime_slope", _I, 10),
                   ("TOUCH_ATR", "touch_atr", _F, 0.5), ("RECLAIM_ATR", "reclaim_atr", _F, 0.1),
                   ("TOUCH_WINDOW", "touch_window", _I, 36), ("STOP_ATR", "stop_atr", _F, 0.5),
                   ("STOP_PTS", "stop_pts", _F, 0.0), ("TARGET_RR", "target_rr", _F, 2.0),
                   ("MAX_BARS", "max_bars", _I, 400), ("RTH_ONLY", "rth_only", _B, True),
                   ("ALLOW_SHORT", "allow_short", _B, False), ("HTF_HOURS", "htf_hours", _I, 24)],
        "runner": S.run_ma_pullback_backtest,
    },
    "wyckoff": {
        "timeframe": "15m",
        "shared_exec": True,
        "title": "וויקוף: Spring / Upthrust",
        "desc": "טווח מסחר (צבירה/הפצה) בין תמיכה להתנגדות; שבירה כוזבת מתחת לתמיכה "
                "שנסגרת חזרה בטווח, על נפח נמוך, עם אישור בנר הבא. יעד ההתנגדות, סטופ מתחת ל-Spring.",
        "code": S.WYCKOFF_CODE,
        "params": [("RANGE_BARS", "range_bars", _I, 40), ("RANGE_ATR_MULT", "range_atr_mult", _F, 6.0),
                   ("SPRING_PEN_PTS", "spring_pen_pts", _F, 5.0), ("VOL_MAX_RATIO", "vol_max_ratio", _F, 1.2),
                   ("CONFIRM_NEXT", "confirm_next", _B, True), ("TARGET_FRAC", "target_frac", _F, 1.0),
                   ("STOP_BUFFER_PTS", "stop_buffer_pts", _F, 8.0), ("MAX_BARS", "max_bars", _I, 120),
                   ("EMA_TREND", "ema_trend", _I, 0), ("ALLOW_SHORT", "allow_short", _B, True)],
        "runner": S.run_wyckoff_backtest,
    },
    "vwap_revert": {
        "timeframe": "5m",
        "shared_exec": True,
        "title": "חזרה ל-VWAP",
        "desc": "כשהמחיר מתרחק מה-VWAP היומי ו-RSI קיצוני ומתהפך — נכנסים נגד "
                "התנועה עם יעד ב-VWAP וסטופ קבוע. סשן רגיל בלבד כברירת מחדל.",
        "code": S.VWAP_REVERT_CODE,
        "params": [("DEVIATION_PTS", "deviation_pts", _F, 40.0), ("RSI_LEN", "rsi_len", _I, 14),
                   ("RSI_LONG_MAX", "rsi_long_max", _F, 30.0), ("RSI_SHORT_MIN", "rsi_short_min", _F, 70.0),
                   ("STOP_PTS", "stop_pts", _F, 30.0), ("RTH_ONLY", "rth_only", _B, True),
                   ("ALLOW_SHORT", "allow_short", _B, True)],
        "runner": S.run_vwap_revert_backtest,
    },
    # ---- המנועים של איתי (מוזגו מ-main). עצמאיים: בלי מודל מילוי ריאלי.
    "hammer_breakout": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "פטיש + פריצה",
        "desc": "נר פטיש או נר שורי חזק קובע טריגר (High + טיק). כניסה רק אם הנר הבא פורץ וסוגר מעליו. "
                "יציאה בסטופ או כשהמרחק מ-SMA20 נסוג אחרי שיא. לונג בלבד.",
        "code": S.HAMMER_BREAKOUT_CODE,
        "params": [("STOP_LOSS_PTS", "stop_loss_pts", _F, 5.0), ("MAX_BODY_PTS", "max_body_pts", _F, 7.0),
                   ("MIN_STD_BEFORE", "min_std_before", _F, 20.0), ("EXCLUDE_OPEN_HOURS", "exclude_open_hours", _B, False),
                   ("PEAK_DISTANCE_PTS", "peak_distance_pts", _F, 30.0), ("EXIT_DISTANCE_PTS", "exit_distance_pts", _F, 5.0)],
        "runner": S.run_hammer_breakout_backtest,
    },
    "hammer_swing_exit": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "פטיש + יציאת סווינג",
        "desc": "אותה כניסה של פטיש+פריצה; יציאה כשה-Low שובר את ה-Low הקודם (סטופ נגרר מבני), "
                "סטופ התחלתי קבוע ואופציית ברייק-איבן.",
        "code": S.HAMMER_SWING_EXIT_CODE,
        "params": [("STOP_LOSS_PTS", "stop_loss_pts", _F, 5.0), ("MAX_BODY_PTS", "max_body_pts", _F, 7.0),
                   ("BREAK_EVEN_PTS", "break_even_pts", _F, 10.0), ("USE_BREAK_EVEN", "use_break_even", _B, False)],
        "runner": S.run_hammer_swing_exit_backtest,
    },
    "down_streak_reversion": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "רצף ירידות",
        "desc": "אחרי בדיוק N נרות יורדים (סגירה מתחת ל-Low הקודם) נכנסים לונג בפתיחה הבאה. "
                "יציאה לפי זמן או בשבירת Low קודם, עם פילטר תנודתיות אופציונלי.",
        "code": S.DOWN_STREAK_REVERSION_CODE,
        "params": [("STREAK_LENGTH", "streak_length", _I, 3), ("HOLD_BARS", "hold_bars", _I, 1),
                   ("USE_PRIOR_LOW_EXIT", "use_prior_low_exit", _B, True), ("USE_STOP_LOSS", "use_stop_loss", _B, False),
                   ("STOP_LOSS_PTS", "stop_loss_pts", _F, 5.0), ("USE_VOLATILITY_FILTER", "use_volatility_filter", _B, True),
                   ("VOLATILITY_THRESHOLD", "volatility_threshold", _F, 0.0004)],
        "runner": S.run_down_streak_reversion_backtest,
    },
    "streak_small_body": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "רצף נרות קטנים",
        "desc": "אחרי רצף של N נרות עם גוף קטן נכנסים עם הפריצה; סטופ מעבר לרצף, סטופ נגרר אחרי רווח. "
                "מנוע עצמאי של איתי, מילוי לפי הקוד שלו.",
        "code": S.STREAK_SMALL_BODY_CODE, "params": _params_from_code(S.STREAK_SMALL_BODY_CODE),
        "runner": S.run_streak_small_body_backtest,
    },
    "first_hour_momentum": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "מומנטום השעה הראשונה",
        "desc": "כיוון השעה הראשונה של הסשן קובע את העסקה, סטופ מבני, תוספת פוזיציה אופציונלית וסטופ נגרר של 30 דק'. "
                "מנוע עצמאי של איתי.",
        "code": S.FIRST_HOUR_MOMENTUM_CODE, "params": _params_from_code(S.FIRST_HOUR_MOMENTUM_CODE),
        "runner": S.run_first_hour_momentum_backtest,
    },
    "close_near_low_reversal": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "סגירה ליד השפל, היפוך",
        "desc": "יום שנסגר קרוב לשפל שלו: קנייה למחרת עם החזקה של עד כמה ימים, סטופ ATR אופציונלי. "
                "מנוע עצמאי של איתי.",
        "code": S.CLOSE_NEAR_LOW_REVERSAL_CODE, "params": _params_from_code(S.CLOSE_NEAR_LOW_REVERSAL_CODE),
        "runner": S.run_close_near_low_reversal_backtest,
    },
    "portfolio_fhm_cnl": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "תיק: שעה ראשונה + סגירה ליד השפל",
        "desc": "שני המנועים של איתי יחד על אותם נתונים, כל אחד עם מספר חוזים משלו, והעסקאות ממוזגות לתוצאה אחת.",
        "code": S.PORTFOLIO_FHM_CNL_CODE, "params": _params_from_code(S.PORTFOLIO_FHM_CNL_CODE),
        "runner": S.run_portfolio_fhm_cnl_backtest,
    },
    "bb_rsi_reversal": {
        "timeframe": "1m",
        "owner": "itay",
        "title": "BB + RSI היפוך",
        "desc": "נר שנסגר קרוב לרצועת בולינגר התחתונה עם RSI נמוך, כניסה בפריצה בנרות הבאים, "
                "כמה מצבי סטופ ויציאה. מנוע עצמאי של איתי עם אינדיקטור תואם על הגרף.",
        "code": S.BB_RSI_REVERSAL_CODE, "params": _params_from_code(S.BB_RSI_REVERSAL_CODE),
        "runner": S.run_bb_rsi_reversal_backtest,
    },
}
ENGINES = _attach_shared(ENGINES)

# שמות ה-"# input" המוכרים לכל מנוע (משלים את RECOGNIZED_STRATEGY_INPUTS ב-strategy.py
# כך שגם המנועים החדשים מסומנים כ"נתמכים" בלשונית Settings).
for _key, _eng in ENGINES.items():
    for _name, _param, _c, _d in _eng["params"]:
        S.RECOGNIZED_STRATEGY_INPUTS.setdefault(_name, _param)


def engine_key_for_code(code: str) -> str:
    """המנוע שהקוד הנוכחי מפעיל: לפי '# strategy: <key>' בשורה הראשונה, אחרת
    ברירת המחדל (חציית SMA) — בדיוק אותה החלטה כמו run_or_switch המקורי."""
    key = S.detect_builtin_strategy(code or "")
    return key if key in ENGINES else "sma_cross"


def engine_params(key: str) -> list[tuple]:
    return ENGINES[key]["params"]


def build_kwargs(key: str, overrides: dict) -> dict:
    """ערכי ה-"# input" (כפי שנערכו בלשונית Settings או כפי שנכתבו בקוד) ->
    ארגומנטים למנוע. ערך חסר/לא תקין -> ברירת המחדל של הרשומה."""
    kwargs = {}
    for name, param, caster, default in ENGINES[key]["params"]:
        raw = overrides.get(name)
        if raw is None or raw == "":
            kwargs[param] = default
            continue
        try:
            kwargs[param] = _cast(caster, raw)
        except (TypeError, ValueError):
            kwargs[param] = default
    return kwargs


def exec_options(key: str, overrides: dict) -> dict:
    """ערכי קבוצות "יציאה"/"סינון" המשותפות (אם המנוע תומך) -> מילון exec_opts לסימולטור."""
    out = {}
    for name, k, caster, default in ENGINES[key].get("exec_params", []):
        raw = overrides.get(name)
        if raw is None or raw == "":
            out[k] = default; continue
        try:
            out[k] = _cast(caster, raw)
        except (TypeError, ValueError):
            out[k] = default
    return out


_LEN_HINT = ("LEN", "PERIOD", "BARS", "WINDOW", "MINUTES", "LOOKBACK", "STREAK")


def _validate(key: str, kwargs: dict, overrides: dict) -> None:
    """ערכים שאין להם משמעות -> הודעה ברורה במקום חריגה גולמית או תוצאה שקטה."""
    for name, param, caster, default in ENGINES[key]["params"]:
        v = kwargs.get(param)
        if v is None or isinstance(v, bool):
            continue
        if caster is _I and any(h in name for h in _LEN_HINT) and v <= 0 and name not in ("TIME_STOP_BARS", "REGIME_MA", "EMA_TREND", "HTF_HOURS", "LAST_ENTRY_MIN"):
            raise S.StrategyCompileError(f"{param_en(name)}: חייב להיות מספר חיובי (התקבל {v})")
        if isinstance(v, float) and not math.isfinite(v):
            raise S.StrategyCompileError(f"{param_en(name)}: ערך לא תקין")


def _bar_minutes(df: pd.DataFrame) -> float:
    if len(df) < 3:
        return 0.0
    d = np.diff(df.index.values[:5000].astype("datetime64[s]").astype(np.int64))
    d = d[d > 0]
    return float(np.median(d)) / 60.0 if len(d) else 0.0


def run_engine(key: str, df: pd.DataFrame, common: dict, overrides: dict) -> dict:
    import inspect
    runner = ENGINES[key]["runner"]
    if ENGINES[key].get("timeframe") == "1m" and not ENGINES[key].get("shared_exec") and _bar_minutes(df) > 1.5:
        raise S.StrategyCompileError(f"\"{ENGINES[key]['title']}\" בנויה לנרות דקה. עבור לטיים-פריים 1m (הגרף עכשיו על {_bar_minutes(df):g} דקות).")
    params = inspect.signature(runner).parameters
    common = {k: v for k, v in common.items() if k in params}
    kwargs = build_kwargs(key, overrides)
    _validate(key, kwargs, overrides)
    if "exec_opts" in params and ENGINES[key].get("exec_params"):
        kwargs["exec_opts"] = exec_options(key, overrides)
    return runner(df, **common, **kwargs)


def code_overrides(code: str) -> dict:
    """ערכי ה-"# input" כפי שכתובים בקוד (ברירת המחדל כשלא נערכו בממשק)."""
    return {it["name"]: it["value"] for it in S.parse_strategy_inputs(code or "")}


# ------------------------------------------------------------------ כתיבת ערכים לקוד
_INPUT_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*=\s*)(.+?)(\s*#\s*input\s*)$")


def _fmt_input_value(v) -> str:
    """ערך לשורת '# input': בוליאני -> True/False, שלם -> ללא נקודה, שבר -> repr מלא (0.125 נשאר 0.125)."""
    if isinstance(v, bool): return "True" if v else "False"
    if isinstance(v, (int, np.integer)): return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return repr(v)
    if math.isfinite(f) and f == int(f) and abs(f) < 1e15 and not isinstance(v, float): return str(int(f))
    return repr(f) if math.isfinite(f) else "0"


def apply_inputs_to_code(code: str, values: dict) -> str:
    """מחליף את הערך בשורות '<NAME> = <value>  # input' לפי המילון, בלי לגעת
    בשאר הקוד. כך "החל" מהאופטימיזציה מעדכן גם את העורך וגם את שדות Settings
    (שנבנים מחדש מהקוד)."""
    out = []
    for line in (code or "").splitlines():
        m = _INPUT_LINE.match(line)
        if m and m.group(2) in values:
            v = values[m.group(2)]
            if isinstance(v, bool):
                txt = "True" if v else "False"
            elif isinstance(v, float) and float(v).is_integer() and abs(v) < 1e9 and not _looks_float(m.group(4)):
                txt = str(int(v))
            else:
                txt = repr(float(v)) if isinstance(v, float) else str(v)
            line = f"{m.group(1)}{m.group(2)}{m.group(3)}{txt}{m.group(5)}"
        out.append(line)
    return "\n".join(out) + ("\n" if (code or "").endswith("\n") else "")


def _looks_float(raw: str) -> bool:
    return "." in raw.strip()


# ------------------------------------------------------------------ סטטיסטיקות קצרות
def quick_stats(stats: dict, cash: float) -> dict:
    tr: pd.DataFrame = stats["_trades"]
    n = len(tr)
    pnl = tr["PnL"] if n else pd.Series(dtype=float)
    wins = int((pnl > 0).sum()) if n else 0
    gp = float(pnl[pnl > 0].sum()) if n else 0.0
    gl = float(abs(pnl[pnl <= 0].sum())) if n else 0.0
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    net = float(stats["Equity Final [$]"]) - cash
    return {
        "trades": n, "win_rate": (wins / n * 100) if n else 0.0, "pf": pf,
        "net": net, "ret_pct": float(stats["Return [%]"]),
        "max_dd_pct": abs(float(stats["Max. Drawdown [%]"])),
        "avg_trade": (net / n) if n else 0.0,
    }


# ------------------------------------------------------------------ אופטימיזציה
MAX_COMBOS = 400


def grid_error(lo, hi, step) -> str:
    """הסבר קצר למה value_grid החזיר רשימה ריקה (הודעה אחידה הטעתה גם משתמשים וגם QA)."""
    try:
        lo, hi, step = float(lo), float(hi), float(step)
    except (TypeError, ValueError):
        return "מלא את שלושת השדות: מ-, עד, צעד."
    if not all(math.isfinite(x) for x in (lo, hi, step)):
        return "הערכים חייבים להיות מספרים סופיים."
    if step <= 0:
        return "הצעד חייב להיות גדול מאפס."
    if hi < lo:
        return "\"עד\" קטן מ\"מ-\"."
    if (hi - lo) / step > MAX_COMBOS:
        return f"יותר מדי ערכים ({int((hi - lo) / step) + 1:,}); המקסימום {MAX_COMBOS}. הגדל את הצעד או צמצם את הטווח."
    return "טווח לא תקין."


def value_grid(lo, hi, step) -> list:
    try:
        lo, hi, step = float(lo), float(hi), float(step)
    except (TypeError, ValueError):
        return []
    if step <= 0 or hi < lo or not all(math.isfinite(x) for x in (lo, hi, step)):
        return []
    # תקרה לפני np.arange: טווח כמו 8..10^9 בצעד 3 היה מנסה להקצות מאות מיליוני ערכים
    # ותוקע את השרת (ממצא QA). יותר מ-MAX_COMBOS ערכים לפרמטר אחד ממילא לא נסרקים.
    if (hi - lo) / step > MAX_COMBOS:
        return []
    vals = np.arange(lo, hi + step * 0.5, step)
    return [float(round(v, 6)) for v in vals]


def optimize(key: str, df: pd.DataFrame, common: dict, base_overrides: dict,
             grid: dict[str, list], split_frac: float = 0.7,
             max_combos: int = MAX_COMBOS) -> dict:
    """מריץ את המנוע על כל שילובי הפרמטרים ב-grid. הדירוג לפי החלק הראשון של
    ההיסטוריה (in-sample, split_frac), והחלק השני (out-of-sample) מוצג ליד כל
    שורה — כדי לראות אם התוצאה מחזיקה על נתונים שלא שימשו לבחירה."""
    names = list(grid.keys())
    combos = list(itertools.product(*[grid[n] for n in names]))
    truncated = len(combos) > max_combos
    combos = combos[:max_combos]
    cut = int(len(df) * float(split_frac))
    df_in, df_out = df.iloc[:cut], df.iloc[cut:]
    cash = float(common.get("cash", 100_000.0))
    rows = []; skipped = []
    t0 = time.time()
    unknown = [n_ for n_ in names if n_ not in {p[0] for p in ENGINES[key]["params"]} | {p[0] for p in ENGINES[key].get("exec_params", [])}]
    for combo in combos:
        ov = dict(base_overrides)
        ov.update(dict(zip(names, combo)))
        try:
            s_in = quick_stats(run_engine(key, df_in, common, ov), cash)
            s_out = quick_stats(run_engine(key, df_out, common, ov), cash)
        except S.StrategyCompileError as exc:
            skipped.append((dict(zip(names, combo)), str(exc)))
            continue
        rows.append({"params": dict(zip(names, combo)), "in": s_in, "out": s_out})
    rows.sort(key=lambda r: r["in"]["net"], reverse=True)
    return {"rows": rows, "names": names, "truncated": truncated, "n_combos": len(combos), "skipped": skipped, "unknown_params": unknown,
            "seconds": time.time() - t0, "in_from": str(df_in.index[0])[:10] if len(df_in) else "",
            "in_to": str(df_in.index[-1])[:10] if len(df_in) else "",
            "out_from": str(df_out.index[0])[:10] if len(df_out) else "",
            "out_to": str(df_out.index[-1])[:10] if len(df_out) else ""}


# ================================================================ שלב 2: טווח, היסטוריה, השוואה
from collections import deque
import itertools as _it

import plotly.graph_objects as go

RANGE_OPTIONS = [
    ("all", "כל ההיסטוריה"), ("1y", "שנה אחרונה"), ("6m", "6 חודשים"),
    ("3m", "3 חודשים"), ("1m", "חודש אחרון"), ("chart", "הטווח שבגרף"),
]
_RANGE_DAYS = {"1y": 365, "6m": 182, "3m": 91, "1m": 30}


def slice_range(df: pd.DataFrame, bt_range: str | None, window: dict | None,
                epoch_to_source=None) -> tuple[pd.DataFrame, str]:
    """חותך את ההיסטוריה לטווח שנבחר בסרגל הבקטסט. 'chart' = הטווח הנראה כרגע
    בגרף (window: {from,to} epochs במוסכמת התצוגה, מומרים עם epoch_to_source).
    מחזיר (df, תווית קריאה)."""
    if df is None or not len(df):
        return df, ""
    key = bt_range or "all"
    if key == "chart" and window and window.get("from") and window.get("to") and epoch_to_source:
        try:
            lo = epoch_to_source(int(window["from"]))
            hi = epoch_to_source(int(window["to"]))
            out = df[(df.index >= lo) & (df.index <= hi)]
            if len(out) > 10:
                return out, f"הטווח שבגרף ({lo:%d/%m/%y}–{hi:%d/%m/%y})"
        except Exception:
            pass
        key = "all"
    if key in _RANGE_DAYS:
        cutoff = df.index[-1] - pd.Timedelta(days=_RANGE_DAYS[key])
        return df[df.index >= cutoff], dict(RANGE_OPTIONS)[key]
    return df, "כל ההיסטוריה"


RUN_HISTORY: deque = deque(maxlen=40)
_run_ids = _it.count(1)
_KEEP_TRADES = 12   # רק הריצות האחרונות שומרות את טבלת העסקאות (לעקומת ההשוואה)
_HISTORY_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "run_history.json"


def _save_history() -> None:
    """שומר את ההיסטוריה (בלי טבלאות העסקאות) כדי שתשרוד הפעלה מחדש."""
    try:
        import json
        from dashboard.data import atomic_write_text
        rows = [{k: v for k, v in r.items() if k != "trades"} for r in RUN_HISTORY]
        atomic_write_text(_HISTORY_PATH, json.dumps(rows, ensure_ascii=False))
    except Exception:
        pass


def _load_history() -> None:
    try:
        import json
        if not _HISTORY_PATH.exists():
            return
        rows = json.loads(_HISTORY_PATH.read_text(encoding="utf-8"))
        for r in reversed(rows):
            r["trades"] = None
            RUN_HISTORY.appendleft(r)
        if rows:
            global _run_ids
            _run_ids = _it.count(max(r["id"] for r in rows) + 1)
    except Exception:
        pass


_load_history()


def record_run(*, key: str, symbol: str, timeframe: str, range_label: str,
               params: dict, stats: dict, cash: float) -> dict:
    rec = {
        "id": next(_run_ids), "at": pd.Timestamp.now().strftime("%d/%m %H:%M:%S"),
        "key": key, "title": ENGINES[key]["title"], "symbol": symbol, "timeframe": timeframe,
        "range": range_label, "params": {k: v for k, v in params.items() if k in {n for n, *_ in ENGINES[key]["params"]}},
        "cash": cash, "q": quick_stats(stats, cash),
        "bh": float(stats.get("Buy & Hold Return [%]", 0.0)),
        "trades": stats["_trades"][["EntryTime", "ExitTime", "EntryPrice", "ExitPrice", "Size", "PnL"]].copy(),
    }
    RUN_HISTORY.appendleft(rec)
    for old in list(RUN_HISTORY)[_KEEP_TRADES:]:
        old["trades"] = None
    _save_history()
    return rec


def get_run(rid: int):
    return next((r for r in RUN_HISTORY if r["id"] == rid), None)


def delete_run(rid: int):
    for r in list(RUN_HISTORY):
        if r["id"] == rid:
            RUN_HISTORY.remove(r)
    _save_history()


def run_code(rec: dict) -> str:
    """קוד האסטרטגיה של ריצה מההיסטוריה, עם הפרמטרים שלה כתובים בשורות ה-# input."""
    return apply_inputs_to_code(ENGINES[rec["key"]]["code"], rec["params"])


def compare_figure(recs: list[dict]) -> go.Figure:
    fig = go.Figure()
    colors = ["#2962FF", "#26A69A", "#FF9800", "#EF5350"]
    for i, r in enumerate(recs):
        tr = r.get("trades")
        if tr is None or tr.empty:
            continue
        o = tr.sort_values("ExitTime")
        x = o["ExitTime"].to_numpy(); y = np.cumsum(o["PnL"].to_numpy(dtype=float))
        if len(x) > 1500:
            idx = np.linspace(0, len(x) - 1, 1500).astype(int); x, y = x[idx], y[idx]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="\u202b" + f"{r['title']} · {r['timeframe']} · #{r['id']}" + "\u202c",
                                 line=dict(color=colors[i % len(colors)], width=1.6)))
    fig.update_layout(height=280, margin=dict(l=10, r=20, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#B2B5BE", size=11),
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")
    fig.update_xaxes(gridcolor="#2A2E37", zeroline=False)
    fig.update_yaxes(gridcolor="#2A2E37", zeroline=True, zerolinecolor="#3a3f4a", tickprefix="$")
    return fig


# ================================================================ תוויות בעברית לפרמטרים
# שם ה-"# input" בקוד נשאר באנגלית (הוא מזהה), אבל בממשק מציגים תווית קריאה.
LABELS: dict[str, tuple[str, str]] = {
    # שם ה-input -> (שם באנגלית כמקובל בפלטפורמות מסחר, הסבר בעברית)
    "SMA_PERIOD": ("SMA Length", "אורך הממוצע הנע"), "SMA_LENGTH": ("SMA Length", "אורך הממוצע הנע"),
    "USE_RSI": ("RSI Filter", "להפעיל פילטר RSI"), "RSI_PERIOD": ("RSI Length", "אורך RSI"), "RSI_LEN": ("RSI Length", "אורך RSI"),
    "RSI_OVERSOLD": ("RSI Oversold", "רמת מכירת יתר"), "RSI_OVERBOUGHT": ("RSI Overbought", "רמת קניית יתר"),
    "HAMMER_RATIO": ("Wick / Body Ratio", "יחס פתיל לגוף"),
    "STOP_LOSS_PTS": ("Stop Loss (pts)", "סטופ בנקודות"), "TAKE_PROFIT_PTS": ("Take Profit (pts)", "יעד בנקודות"),
    "MAX_BODY_PTS": ("Max Body (pts)", "גוף נר מקסימלי"), "MIN_STD_BEFORE": ("Min Std Before", "סטיית תקן מינימלית לפני האות"),
    "EXCLUDE_OPEN_HOURS": ("Skip 09:00-11:00", "לדלג על שעות הפתיחה"), "PEAK_DISTANCE_PTS": ("Peak Distance (pts)", "מרחק שיא מ-SMA20"),
    "EXIT_DISTANCE_PTS": ("Exit Distance (pts)", "מרחק יציאה מ-SMA20"), "BREAK_EVEN_PTS": ("Break-even (pts)", "מעבר לברייק-איבן אחרי"),
    "USE_BREAK_EVEN": ("Use Break-even", "להפעיל ברייק-איבן"), "MIN_DISTANCE_PTS": ("Min Distance (pts)", "מרחק מינימלי מהממוצע"),
    "STREAK_LENGTH": ("Streak Length", "אורך הרצף"), "HOLD_BARS": ("Hold Bars", "נרות החזקה"),
    "USE_PRIOR_LOW_EXIT": ("Prior-Low Exit", "יציאה בשבירת Low קודם"), "USE_STOP_LOSS": ("Use Stop Loss", "להפעיל סטופ"),
    "USE_VOLATILITY_FILTER": ("Volatility Filter", "פילטר תנודתיות"), "VOLATILITY_THRESHOLD": ("Volatility Threshold", "סף תנודתיות"),
    "SWING_BARS": ("Swing Lookback", "נרות לזיהוי נקודת מפנה"), "MIN_LEG_PTS": ("Min Leg Size (pts)", "רגל מינימלית בנקודות"),
    "ENTRY_FIB": ("Entry Retracement", "רמת פיבונאצ'י לכניסה"), "STOP_FIB": ("Stop Retracement", "רמת פיבונאצ'י לסטופ"),
    "STOP_BUFFER_PTS": ("Stop Buffer (pts)", "מרווח סטופ בנקודות"), "TARGET_EXT": ("Target Extension", "הארכת פיבונאצ'י ליעד"),
    "RSI_CONFIRM": ("RSI Confirmation", "אישור RSI"), "RSI_LONG_MAX": ("Max RSI for Long", "RSI מקסימלי ללונג"),
    "RSI_SHORT_MIN": ("Min RSI for Short", "RSI מינימלי לשורט"), "CANDLE_CONFIRM": ("Candle Confirmation", "אישור נר"),
    "EMA_TREND": ("Trend EMA Length", "EMA למגמה, 0 = כבוי"), "ALLOW_SHORT": ("Allow Shorts", "לאפשר שורט"),
    "RANGE_MINUTES": ("Opening Range (min)", "דקות טווח הפתיחה"), "BUFFER_PTS": ("Breakout Buffer (pts)", "מרווח פריצה"),
    "STOP_PTS": ("Stop Loss (pts)", "סטופ בנקודות"), "TARGET_RR": ("Reward / Risk", "יחס יעד לסיכון"),
    "MIN_RANGE_PTS": ("Min Range (pts)", "טווח מינימלי"), "MAX_RANGE_PTS": ("Max Range (pts)", "טווח מקסימלי"),
    "LAST_ENTRY_MIN": ("Last Entry (min)", "כניסה אחרונה, דקות מהפתיחה"),
    "REGIME_MA": ("Daily Regime SMA", "ממוצע יומי למשטר, 0 = כבוי"), "REGIME_SLOPE": ("Regime Slope (days)", "ימים לשיפוע הממוצע"),
    "MA_LEN": ("Daily SMA Length", "אורך הממוצע היומי"), "TOUCH_ATR": ("Touch Zone (ATR)", "אזור הנגיעה ב-ATR יומי"),
    "RECLAIM_ATR": ("Reclaim Margin (ATR)", "מרווח הסגירה מעל הממוצע"), "TOUCH_WINDOW": ("Touch Window (bars)", "חלון נרות לנגיעה"),
    "STOP_ATR": ("Stop Below Low (ATR)", "סטופ מתחת לשפל הנגיעה"), "MAX_BARS": ("Time Exit (bars)", "יציאה אחרי נרות"),
    "MIN_RANGE_PCT": ("Min Range (% of price)", "טווח מינימלי באחוז מהמחיר, 0 = כבוי"), "MAX_RANGE_PCT": ("Max Range (% of price)", "טווח מקסימלי באחוז מהמחיר"),
    "ALLOW_LONG": ("Allow Long", "לאפשר לונג"),
    "MIN_VWAP_DIST_ATR": ("Min Distance from VWAP (ATR)", "מרחק הפריצה מה-VWAP בכיוון העסקה, 0 = כבוי"),
    "PREV_DAY_MODE": ("Prev-Day Filter", "0 כבוי, 1 רק נגד כיוון אתמול, 2 רק איתו"), "MIN_BRK_VOL": ("Breakout Volume (x avg)", "נפח נר הפריצה ביחס לממוצע, 0 = כבוי"),
    "TIME_STOP_BARS": ("Time Stop (bars)", "יציאה אחרי N נרות, 0 = כבוי"), "EXIT_TIME": ("Exit Time (HHMM)", "יציאה כפויה בשעה, ניו-יורק, 0 = כבוי"),
    "SESSION_START": ("Session Start (HHMM)", "כניסות רק משעה, 0 = כבוי"), "SESSION_END": ("Session End (HHMM)", "כניסות רק עד שעה, 0 = כבוי"),
    "MIN_STREAK": ("Min Streak", "אורך רצף מינימלי"), "BODY_RATIO": ("Body Ratio", "יחס גוף לטווח"), "STOP_BUFFER_TICKS": ("Stop Buffer (ticks)", "מרווח סטופ בטיקים"),
    "TRAIL_ACTIVATE": ("Trail Activate (pts)", "הפעלת סטופ נגרר אחרי"), "SKIP_FIRST_MINUTES": ("Skip First Minutes", "לדלג על הדקות הראשונות"), "USE_FIXED_STOP": ("Fixed Stop", "סטופ קבוע"),
    "START_HOUR_ET": ("Start Hour (ET)", "שעת התחלה"), "END_HOUR_ET": ("End Hour (ET)", "שעת סיום"), "USE_FIXED_TP": ("Fixed Target", "יעד קבוע"), "USE_LOWEST_VOLUME": ("Lowest Volume Filter", "פילטר נפח נמוך"),
    "ENABLE_LONG": ("Enable Long", "לונג פעיל"), "ENABLE_SHORT": ("Enable Short", "שורט פעיל"), "USE_STRUCTURAL_STOP": ("Structural Stop", "סטופ מבני"), "STOP_PCT": ("Stop (%)", "סטופ באחוזים"),
    "ENABLE_ADD_ON": ("Add-on Entry", "תוספת פוזיציה"), "ADD_STOP_SHARED": ("Shared Add-on Stop", "סטופ משותף לתוספת"), "ADD_STOP_PCT": ("Add-on Stop (%)", "סטופ לתוספת באחוזים"),
    "USE_30M_TRAIL": ("30m Trail", "סטופ נגרר 30 דק'"), "MAX_R_PCT": ("Max Risk (%)", "סיכון מקסימלי באחוזים"), "MIN_FH_PCT": ("Min First-Hour Move (%)", "תנועה מינימלית בשעה הראשונה"),
    "CLOSE_LOC_MAX": ("Close Location Max", "מיקום הסגירה בטווח, מקסימום"), "MAX_HOLD_DAYS": ("Max Hold (days)", "החזקה מקסימלית בימים"), "USE_STOP": ("Use Stop", "להפעיל סטופ"), "STOP_ATR_K": ("Stop (ATR x)", "סטופ בכפולות ATR"),
    "NEAR_ATR": ("Near Band (ATR)", "קרבה לרצועה ב-ATR"), "NEAR_LOOKBACK": ("Near Lookback", "נרות אחורה לקרבה"), "BODY_FRAC": ("Body Fraction", "חלק הגוף מהטווח"), "RSI_LEVEL": ("RSI Level", "רמת RSI"),
    "RSI_ON_BAR_ONLY": ("RSI on Signal Bar Only", "RSI רק בנר האות"), "USE_PRIOR_DROP": ("Require Prior Drop", "לדרוש ירידה קודמת"), "DROP_BARS": ("Drop Bars", "נרות הירידה"), "DROP_ATR": ("Drop (ATR)", "עומק הירידה ב-ATR"),
    "ENTRY_MODE": ("Entry Mode", "מצב כניסה"), "ENTRY_VALID_BARS": ("Entry Valid (bars)", "תוקף הכניסה בנרות"), "STOP_MODE": ("Stop Mode", "מצב סטופ"), "EXIT_MODE": ("Exit Mode", "מצב יציאה"),
    "TP_POINTS": ("Target (pts)", "יעד בנקודות"), "MAX_HOLD_MIN": ("Max Hold (min)", "החזקה מקסימלית בדקות"), "TIME_EXIT_MIN": ("Time Exit (min)", "יציאת זמן בדקות"),
    "BE_R": ("Break-even at (R)", "סטופ לכניסה אחרי רווח של R, 0 = כבוי"), "TRAIL_R": ("Trailing Stop (R)", "סטופ נגרר במרחק R מהשיא, 0 = כבוי"),
    "MIN_RANGE_ATR": ("Min Range (daily ATR)", "טווח מינימלי כחלק מ-ATR יומי, 0 = לפי נקודות"), "MAX_RANGE_ATR": ("Max Range (daily ATR)", "טווח מקסימלי כחלק מ-ATR יומי"),
    "HTF_HOURS": ("Regime Timeframe (hours)", "טיים-פריים למבנה: 24 יומי, 4, 1"), "REGIME_MODE": ("Regime Mode", "1 = רק עם המגמה, 2 = חוסם נגד המגמה"),
    "DEVIATION_PTS": ("VWAP Deviation (pts)", "מרחק מ-VWAP"), "RTH_ONLY": ("RTH Only", "סשן רגיל בלבד"),
    "RANGE_BARS": ("Range Lookback", "נרות לזיהוי הטווח"), "RANGE_ATR_MULT": ("Max Range Width (×ATR)", "רוחב טווח מקסימלי"),
    "SPRING_PEN_PTS": ("Spring Penetration (pts)", "חדירה מינימלית מתחת לתמיכה"), "VOL_MAX_RATIO": ("Max Volume (×avg)", "נפח מקסימלי ביחס לממוצע"),
    "CONFIRM_NEXT": ("Next-Bar Confirmation", "אישור בנר הבא"), "TARGET_FRAC": ("Target (× range)", "יעד כחלק מרוחב הטווח"),
    "MAX_BARS": ("Max Bars in Trade", "מקסימום נרות בעסקה"),
}


def param_en(name: str) -> str:
    return LABELS.get(name, (name.replace("_", " ").title(), ""))[0]


def param_he(name: str) -> str:
    return LABELS.get(name, ("", ""))[1]


def param_label(name: str) -> str:
    """'English (עברית)' — כמו בפלטפורמות מסחר, עם ההסבר בעברית בסוגריים."""
    en, he = LABELS.get(name, (name.replace("_", " ").title(), ""))
    return f"{en} ({he})" if he else en


def fmt_value(v) -> str:
    if isinstance(v, bool):
        return "כן" if v else "לא"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


# ================================================================ מונטה קרלו
def monte_carlo(trades: pd.DataFrame, cash: float, n_sims: int = 1000, seed: int = 7,
                bootstrap: bool = True, max_paths: int = 60) -> dict:
    """מערבב את סדר העסקאות (או דוגם מחדש עם החזרה) n_sims פעמים ומחזיר את
    התפלגות הרווח הסופי וה-Drawdown המקסימלי. התוצאה: אחוזונים, הסתברות
    לרווח, ומדגם של מסלולי הון לציור."""
    pnl = trades["PnL"].to_numpy(dtype=float)
    n = len(pnl)
    if n < 5:
        return {"n": n, "ok": False}
    rng = np.random.default_rng(seed)
    finals = np.empty(n_sims); dds = np.empty(n_sims); dd_pcts = np.empty(n_sims)
    paths = []
    step = max(1, n // 400)
    for i in range(n_sims):
        sample = rng.choice(pnl, size=n, replace=True) if bootstrap else rng.permutation(pnl)
        cum = np.cumsum(sample)
        peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
        dd = cum - peak
        finals[i] = cum[-1]; dds[i] = dd.min(); dd_pcts[i] = (dd / (cash + peak)).min() * 100
        if len(paths) < max_paths:
            paths.append(cum[::step])
    actual_cum = np.cumsum(pnl)
    actual_peak = np.maximum.accumulate(np.concatenate([[0.0], actual_cum]))[1:]
    actual_dd = float((actual_cum - actual_peak).min())
    q = lambda a, p: float(np.percentile(a, p))
    return {
        "n": n, "ok": True, "n_sims": n_sims, "bootstrap": bootstrap,
        "final": {"p5": q(finals, 5), "p25": q(finals, 25), "p50": q(finals, 50), "p75": q(finals, 75), "p95": q(finals, 95),
                  "mean": float(finals.mean()), "actual": float(actual_cum[-1])},
        "dd": {"p5": q(dds, 5), "p50": q(dds, 50), "p95": q(dds, 95), "worst": float(dds.min()), "actual": actual_dd,
               "p95_pct": q(dd_pcts, 5)},
        "p_profit": float((finals > 0).mean() * 100),
        "p_dd_worse_than_actual": float((dds < actual_dd).mean() * 100),
        "risk_of_ruin_20": float((dd_pcts <= -20).mean() * 100),
        "paths": np.array(paths), "path_x": np.arange(0, n, step)[:len(paths[0])] if paths else np.array([]),
        "actual_path": actual_cum[::step],
    }


# ================================================================ Walk-forward
def walk_forward(key: str, df: pd.DataFrame, common: dict, base_overrides: dict,
                 grid: dict[str, list], n_windows: int = 5, train_frac: float = 0.7,
                 rank_by: str = "net", max_combos: int = MAX_COMBOS) -> dict:
    """אופטימיזציה מתגלגלת: ההיסטוריה נחתכת ל-n_windows חלונות רצופים; בכל חלון
    בוחרים את הפרמטרים הטובים ביותר על החלק הראשון (train) ובודקים אותם על
    החלק שאחריו (test). סך ה-test הוא ביצוע "כפי שהיה קורה בפועל" למי שמכוונן
    מחדש כל תקופה. rank_by: 'net' או 'pf'."""
    names = list(grid.keys())
    combos = list(itertools.product(*[grid[n] for n in names]))[:max_combos]
    n = len(df)
    edges = np.linspace(0, n, n_windows + 1).astype(int)
    cash = float(common.get("cash", 100_000.0))
    windows = []
    oos_trades = []
    t0 = time.time()
    for w in range(n_windows):
        seg = df.iloc[edges[w]:edges[w + 1]]
        cut = int(len(seg) * train_frac)
        train, test = seg.iloc[:cut], seg.iloc[cut:]
        if len(train) < 200 or len(test) < 50:
            continue
        best = None
        for combo in combos:
            ov = dict(base_overrides); ov.update(dict(zip(names, combo)))
            try:
                st = quick_stats(run_engine(key, train, common, ov), cash)
            except S.StrategyCompileError:
                continue
            score = st["net"] if rank_by == "net" else (st["pf"] if np.isfinite(st["pf"]) else -1)
            if st["trades"] < 3:
                score = -1e18
            if best is None or score > best[0]:
                best = (score, dict(zip(names, combo)), st)
        if best is None:
            continue
        ov = dict(base_overrides); ov.update(best[1])
        try:
            res_test = run_engine(key, test, common, ov)
        except S.StrategyCompileError:
            continue
        st_test = quick_stats(res_test, cash)
        oos_trades.append(res_test["_trades"])
        windows.append({
            "window": w + 1, "train_from": str(train.index[0])[:10], "train_to": str(train.index[-1])[:10],
            "test_from": str(test.index[0])[:10], "test_to": str(test.index[-1])[:10],
            "params": best[1], "train": best[2], "test": st_test,
        })
    all_oos = pd.concat(oos_trades) if oos_trades else pd.DataFrame(columns=["ExitTime", "PnL"])
    oos_net = float(all_oos["PnL"].sum()) if len(all_oos) else 0.0
    # יציבות פרמטרים: כמה חלונות בחרו את אותו ערך לכל פרמטר
    stability = {}
    for nm in names:
        vals = [w["params"][nm] for w in windows]
        if vals:
            top = max(set(vals), key=vals.count)
            stability[nm] = {"mode": top, "share": vals.count(top) / len(vals) * 100}
    return {
        "windows": windows, "names": names, "seconds": time.time() - t0,
        "oos_net": oos_net, "oos_trades": int(len(all_oos)),
        "oos_pf": (lambda p: (p[p > 0].sum() / abs(p[p <= 0].sum())) if (p <= 0).any() and abs(p[p <= 0].sum()) > 0 else float("inf"))(all_oos["PnL"].to_numpy(dtype=float)) if len(all_oos) else 0.0,
        "profitable_windows": sum(1 for w in windows if w["test"]["net"] > 0),
        "stability": stability, "oos_curve": all_oos.sort_values("ExitTime") if len(all_oos) else None,
    }


# ================================================================ רגישות לעלויות
def cost_sensitivity(key: str, df: pd.DataFrame, common: dict, overrides: dict,
                     slippages=(0, 2, 4, 8), commissions=(0.0, 1.0, 1.5)) -> dict:
    """אותה אסטרטגיה עם כמה רמות סליפג' (כניסה; ביציאה = ×1.5) ועמלות. אסטרטגיה
    שמתה ב-4 טיקים לא תשרוד בשוק אמיתי."""
    cash = float(common.get("cash", 100_000.0))
    rows = []
    for slip in slippages:
        for comm in commissions:
            c = dict(common); c["slippage_ticks"] = float(slip); c["exit_slippage_ticks"] = float(slip) * 1.5
            c["commission_per_contract"] = float(comm); c["fill_mode"] = "realistic"
            try:
                q = quick_stats(run_engine(key, df, c, overrides), cash)
            except S.StrategyCompileError:
                continue
            rows.append({"slip": slip, "comm": comm, "net": q["net"], "pf": q["pf"], "trades": q["trades"], "win": q["win_rate"]})
    base = next((r for r in rows if r["slip"] == 0 and r["comm"] == 0.0), None)
    return {"rows": rows, "slippages": list(slippages), "commissions": list(commissions), "base_net": base["net"] if base else None}


# ================================================================ פסק דין אוטומטי
def verdict(trades: pd.DataFrame, cash: float, multiplier: float = 2.0, size: float = 1.0,
            range_start=None, range_end=None) -> dict:
    """ירוק / צהוב / אדום לפי רשימה קבועה, מחושב על העסקאות של הריצה:
    PF על 30% האחרונים של טווח הבדיקה (מחוץ למדגם) מעל 1.1, לפחות 80% שנים חיוביות,
    שורד עוד 4 טיקים לעסקה (2 כניסה + 2 יציאה), לפחות 100 עסקאות, ורווח חיובי."""
    out = {"level": "red", "checks": [], "oos_pf": float("nan"), "pos_years": 0, "years": 0}
    if trades is None or trades.empty:
        out["checks"].append(("אין עסקאות", False)); return out
    pnl = trades["PnL"].to_numpy(float)
    et = pd.DatetimeIndex(trades["EntryTime"])
    t0 = pd.Timestamp(range_start) if range_start is not None else et.min()
    t1 = pd.Timestamp(range_end) if range_end is not None else et.max()
    cut = t0 + (t1 - t0) * 0.7
    oos = pnl[et >= cut]
    pf = lambda x: (x[x > 0].sum() / -x[x < 0].sum()) if (x < 0).any() else (float("inf") if (x > 0).any() else 0.0)
    oos_pf = pf(oos) if len(oos) else 0.0
    yrs = pd.Series(pnl).groupby(et.year).sum(); pos = int((yrs > 0).sum()); ny = int(len(yrs))
    stress = pnl - 4 * MNQ_TICK * float(multiplier) * float(size)
    checks = [
        (f"PF מחוץ למדגם {oos_pf:.2f} (נדרש מעל 1.10, {len(oos)} עסקאות)", oos_pf > 1.10 and len(oos) >= 30),
        (f"שנים חיוביות {pos} מתוך {ny} (נדרש 80%)", ny > 0 and pos / ny >= 0.8),
        (f"שורד עוד 4 טיקים לעסקה: PF {pf(stress):.2f}", pf(stress) > 1.0),
        (f"{len(pnl)} עסקאות (נדרש 100 לפחות)", len(pnl) >= 100),
        (f"רווח נקי {pnl.sum():,.0f}$", pnl.sum() > 0),
    ]
    ok = sum(1 for _c, v in checks if v)
    out.update(checks=checks, oos_pf=oos_pf, pos_years=pos, years=ny,
               level=("green" if ok == len(checks) else "yellow" if pnl.sum() > 0 and ok >= 3 else "red"))
    return out


# ------------------------------------------------------------------ הסברים (סימן שאלה ליד כל פרמטר / מדד)
PARAM_HELP: dict[str, str] = {
    "RANGE_MINUTES": "כמה דקות מפתיחת הסשן (09:30 ניו-יורק) מגדירות את טווח הפתיחה. 15 = השיא והשפל של הרבע שעה הראשונה.",
    "BUFFER_PTS": "כמה נקודות מעבר לקצה הטווח הסגירה צריכה לעבור כדי להיחשב פריצה. 0 = מספיק לסגור מעבר לקצה.",
    "STOP_PTS": "סטופ קבוע בנקודות מהכניסה. 0 = הסטופ בצד השני של טווח הפתיחה (ברירת המחדל, מומלץ).",
    "TARGET_RR": "היעד כמכפלה של הסיכון. 2 = אם הסטופ במרחק 50 נקודות, היעד במרחק 100.",
    "MIN_RANGE_PTS": "ימים שטווח הפתיחה שלהם קטן מזה מדולגים (רעש). MAX_RANGE_PTS מדלג על ימים עם טווח גדול מדי (כבר קרתה תנועה).",
    "MAX_RANGE_PTS": "ימים שטווח הפתיחה שלהם גדול מזה מדולגים. 150 נקודות עבד הכי טוב 2019 עד 2026, אבל הטווחים גדלים עם השנים.",
    "LAST_ENTRY_MIN": "כמה דקות אחרי הפתיחה עוד מותר להיכנס. אחרי 10:30 הפריצות נחלשות בבירור במחקר.",
    "ALLOW_SHORT": "לאפשר עסקאות שורט (פריצה למטה). רוב הרווח של ORB מגיע מהשורטים.",
    "ALLOW_LONG": "לאפשר עסקאות לונג (פריצה למעלה).",
    "BE_R": "אחרי רווח של כך וכך R, הסטופ עובר לנקודת הכניסה. 1 = אחרי שהעסקה הרוויחה כמו הסיכון שלה. 0 = כבוי.",
    "TRAIL_R": "סטופ נגרר במרחק של כך וכך R מהשיא של העסקה. 0 = כבוי. 2 מאפשר לימי מגמה לרוץ.",
    "PREV_DAY_MODE": "1 = לסחור רק נגד כיוון היום הקודם (לונג אחרי יום ירידה, שורט אחרי יום עלייה). במחקר זה הכפיל את ה-PF. 2 = ההפך. 0 = כבוי.",
    "MIN_BRK_VOL": "נפח נר הפריצה חייב להיות לפחות פי כך וכך מהממוצע של 20 הנרות שלפניו. 3 מסנן פריצות חלשות. 0 = כבוי.",
    "MIN_VWAP_DIST_ATR": "הפריצה חייבת להיות רחוקה מה-VWAP של היום, בכיוון העסקה, לפחות כך וכך ATR. מסנן פריצות סביב הממוצע. 0 = כבוי.",
    "REGIME_MA": "פילטר משטר יומי לפי ממוצע נע של כך וכך ימים. במחקר על ORB זה הזיק, מומלץ 0.",
    "REGIME_SLOPE": "כמה ימים אחורה משווים את הממוצע כדי להחליט אם הוא עולה או יורד.",
    "REGIME_MODE": "1 = רק עם המגמה. 2 = רק לחסום נגד המגמה.",
    "TIME_STOP_BARS": "יציאה כפויה אחרי כך וכך נרות אם לא יצאנו קודם. 0 = כבוי.",
    "EXIT_TIME": "שעת יציאה כפויה בשעון ניו-יורק, בפורמט HHMM. 1555 = 15:55. 0 = כבוי.",
    "SESSION_START": "כניסות רק משעה זו (HHMM, ניו-יורק). 0 = כבוי.", "SESSION_END": "כניסות רק עד שעה זו (HHMM, ניו-יורק). 0 = כבוי.",
    "MIN_RANGE_ATR": "טווח פתיחה מינימלי כחלק מה-ATR היומי של אתמול (0.2 = חמישית). חלופה לפילטר בנקודות שלא תלויה ברמת המחיר.",
    "MAX_RANGE_ATR": "טווח פתיחה מקסימלי כחלק מה-ATR היומי של אתמול.",
    "MIN_RANGE_PCT": "טווח פתיחה מינימלי באחוז מהמחיר. 0.3 = 0.3%.", "MAX_RANGE_PCT": "טווח פתיחה מקסימלי באחוז מהמחיר.",
    "SMA_PERIOD": "אורך הממוצע הנע בנרות.", "RSI_PERIOD": "אורך ה-RSI בנרות.", "RSI_OVERSOLD": "מתחת לערך זה RSI נחשב מכירת יתר (אות לונג).", "RSI_OVERBOUGHT": "מעל ערך זה RSI נחשב קניית יתר (אות שורט).",
    "STOP_LOSS_PTS": "סטופ בנקודות מהכניסה.", "TAKE_PROFIT_PTS": "יעד בנקודות מהכניסה.", "HAMMER_RATIO": "כמה פעמים הפתיל צריך להיות ארוך מהגוף כדי שהנר ייחשב פטיש.",
    "USE_RSI": "דלוק = הפטיש חייב לבוא עם RSI קיצוני. כבוי = פטיש טהור.",
    "SWING_BARS": "כמה נרות משני הצדדים מאשרים נקודת מפנה. גדול יותר = מפנים משמעותיים יותר אבל מאוחרים יותר.",
    "MIN_LEG_PTS": "אורך מינימלי של הרגל (משפל לשיא) בנקודות כדי למדוד עליה פיבונאצ'י.",
    "ENTRY_FIB": "רמת הפיבונאצ'י שבה נכנסים (0.618 = יחס הזהב).", "STOP_FIB": "רמת הפיבונאצ'י שמעבר לה הסטופ.", "TARGET_EXT": "היעד כהארכת פיבונאצ'י (1.0 = סוף הרגל, 1.618 = הארכה).",
    "RSI_CONFIRM": "לדרוש אישור RSI לכניסה.", "RSI_LEN": "אורך ה-RSI.", "RSI_LONG_MAX": "RSI מקסימלי ללונג.", "RSI_SHORT_MIN": "RSI מינימלי לשורט.",
    "CANDLE_CONFIRM": "לדרוש נר אישור (דחייה) ברמה לפני הכניסה.", "EMA_TREND": "לסחור רק בכיוון EMA באורך זה. 0 = כבוי.",
    "DEVIATION_PTS": "מרחק מה-VWAP בנקודות שממנו נכנסים נגד התנועה.", "RTH_ONLY": "רק בסשן הרגיל 09:30 עד 16:00.",
    "RANGE_BARS": "אורך טווח המסחר (צבירה) בנרות.", "RANGE_ATR_MULT": "גובה הטווח המקסימלי ב-ATR.", "SPRING_PEN_PTS": "כמה נקודות מתחת לתמיכה ה-Spring חודר.",
    "VOL_MAX_RATIO": "הנפח ב-Spring חייב להיות נמוך מפי כך מהממוצע.", "CONFIRM_NEXT": "לדרוש שהנר הבא יאשר (סגירה חזרה בטווח).", "TARGET_FRAC": "היעד כחלק מגובה הטווח.", "STOP_BUFFER_PTS": "מרווח סטופ מתחת לשפל ה-Spring.", "MAX_BARS": "יציאה אחרי כך וכך נרות.",
    "MA_LEN": "אורך הממוצע בגרף הגבוה.", "TOUCH_ATR": "עד כמה קרוב לממוצע נחשב נגיעה, ב-ATR יומי.", "RECLAIM_ATR": "כמה מעל הממוצע הסגירה צריכה להיות כדי להיחשב חזרה.", "TOUCH_WINDOW": "כמה נרות אחורה מחפשים נגיעה.", "STOP_ATR": "סטופ מתחת לשפל הנגיעה, ב-ATR.", "HTF_HOURS": "24 = ממוצע יומי, 4 = ארבע שעות, 1 = שעתי.",
}
METRIC_HELP: dict[str, str] = {
    "רווח נקי": "סך הרווח אחרי עמלות וסליפג', בדולרים, לחוזה אחד.",
    "עסקאות": "מספר העסקאות שנסגרו. פחות מ-100 = קשה להסיק מסקנות.",
    "אחוז זכייה": "חלק העסקאות שהסתיימו ברווח. לבד זה לא אומר כלום, חשוב יחד עם גודל הרווח מול ההפסד.",
    "Profit Factor": "סך הרווחים חלקי סך ההפסדים. 1.0 = אפס. מעל 1.3 אחרי עלויות נחשב טוב. מעל 2 נדיר ודורש חשד.",
    "Drawdown מקסימלי": "הירידה הגדולה ביותר מהשיא של עקומת ההון. זה מה שתרגיש בחשבון בתקופה הרעה.",
    "ממוצע לעסקה": "רווח ממוצע לעסקה אחרי עלויות. אם זה קרוב לעלות של 2 טיקים, היתרון לא ישרוד.",
    "משך עסקה ממוצע": "כמה זמן העסקה הממוצעת פתוחה.",
    "קנה והחזק": "מה היה קורה אם פשוט היית קונה בתחילת התקופה ומחזיק. נקודת ייחוס.",
}
