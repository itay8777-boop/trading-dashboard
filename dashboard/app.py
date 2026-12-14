"""דשבורד Dash: גרף TradingView Lightweight Charts + פאנל אסטרטגיה מתחתיו.

הפעלה:  .venv/bin/python -m dashboard.app     ואז http://127.0.0.1:8050
דורש TWS/IB Gateway פתוח על 127.0.0.1:7497 עם API מופעל.

הפריסה: הגרף תופס את מלוא הרוחב, ומתחתיו פאנל נפתח/נסגר עם שתי לשוניות —
Strategy Tester (ביצועים, תשואה, עסקאות) ו-Settings (תת-לשונית Strategy: עורך
הקוד/Pine Editor; תת-לשונית Account: הגדרות חשבון/ביצוע).
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import flask
import pandas as pd
from dash import ALL, Dash, Input, Output, State, callback, callback_context, dcc, html, no_update

# ייבוא מוחלט — מגיע ל-chart.py שבשורש הפרויקט (גרף הביצועים של Plotly),
# ולא ל-dashboard/chart.py שנטען כ-`.chart`.
from chart import _evenly_sampled_indices, build_performance_chart

from . import bbr, cup_handle, live, panels
from . import vwap
from .chart import build_history_chunk_payload, build_live_bar_payload, build_payload
from .data import (
    INITIAL_DAYS,
    TIMEFRAME_ORDER,
    DataError,
    from_display_epoch,
    load_full_history,
    load_lod_window_from_1m_cache,
    load_ohlcv,
    load_ohlcv_preferring_1m_cache,
    warm_cache,
)
from .strategy import (
    BB_RSI_REVERSAL_CODE,
    CLOSE_NEAR_LOW_REVERSAL_CODE,
    DEFAULT_CODE,
    DOWN_STREAK_REVERSION_CODE,
    FIRST_HOUR_MOMENTUM_CODE,
    HAMMER_SWING_EXIT_CODE,
    PORTFOLIO_FHM_CNL_CODE,
    RECOGNIZED_STRATEGY_INPUTS,
    STREAK_SMALL_BODY_CODE,
    StrategyCompileError,
    compute_daily_overnight_value_areas,
    detect_builtin_strategy,
    parse_strategy_inputs,
    run_bb_rsi_reversal_backtest,
    run_close_near_low_reversal_backtest,
    run_down_streak_reversion_backtest,
    run_fast_sma_crossover_backtest,
    run_first_hour_momentum_backtest,
    run_hammer_breakout_backtest,
    run_hammer_swing_exit_backtest,
    run_portfolio_fhm_cnl_backtest,
    run_streak_small_body_backtest,
    to_markers,
)

DEFAULT_SYMBOL = "MNQ"
DEFAULT_TF = "1m"

# מחמם את קאש ה-1m בזיכרון ברקע ברגע שהמודול נטען (לפני שהמשתמש בכלל פתח את
# הדפדפן) - כדי שהגלילה הראשונה שלו כבר לא תשלם את עלות הקריאה החד-פעמית
# מהדיסק. ראו warm_cache/_load_cache.
warm_cache(DEFAULT_SYMBOL)

# הנר הפתוח מתעדכן בזיכרון מ-reqHistoricalData(keepUpToDate=True) (dashboard/
# live.py) — ה-Interval רק קורא אותו, לא נוגע ב-IB, אז אפשר אינטרוול קצר בלי
# לחשוש מ-pacing. 200 מ"ש (5/שנייה) במקום 1000 - כדי שכל עדכון-בר שמגיע מ-IB
# (ראו live.py) יוצג כמעט מיד בדפדפן, לא יחכה עד לטיק ה-Interval הבא.
LIVE_INTERVAL_MS = 200

# הנרות נשמרים בצד השרת ולא ב-dcc.Store: כמה אלפי נרות הם מאות KB של JSON שהיו
# נוסעים לדפדפן ובחזרה בכל הרצה. ההנחה היא תהליך יחיד — מספיק לשימוש מקומי.
_FRAMES: dict[tuple[str, str], object] = {}
_RESULTS: dict[str, object] = {}

# מטמון ל-vwap.compute_vwap על *כל* ההיסטוריה (ראו /api/vwap) - בלעדיו כל בקשה
# (וה-polling ב-indicators.js שולח אחת חדשה בכל שינוי טווח-נראה, כלומר כמעט בכל
# גלילה) מריצה groupby/cumsum מחדש על כל ה-1m ההיסטורי (מיליוני שורות, ~2
# שניות) - זה בדיוק מה שגרם לתחושת "ה-VWAP לא מתעדכן בגלילה". המטמון כאן הוא
# רק ל-*שלב החישוב המלא* (לא תלוי בחלון-הנראה from/to, רק בסימבול+הגדרות+כמות-
# הדאטה) - חיתוך לחלון הנראה (ראו למטה) עדיין רץ בכל בקשה, זה כבר זול. מפתח
# המטמון כולל את גודל ה-df ואת ה-timestamp האחרון שלו - כך בר חדש שמגיע מבטל
# אוטומטית את המטמון. _VWAP_CACHE_LOCK: עם app.run(threaded=True) כמה בקשות
# יכולות להגיע ממש ביחד (למשל כש-VWAP נדלק מחדש אחרי רענון-דף, ראו
# restoreVwapActiveOnLoad ב-indicators.js) - בלי הנעילה, כל אחת הייתה מפספסת
# את המטמון ומריצה את כל החישוב היקר בעצמה ("thundering herd"); עם הנעילה
# רק הראשונה באמת מחשבת, השאר ממתינות ואז קוראות את מה שהיא כבר שמה במטמון.
_VWAP_FULL_CACHE: dict[tuple, object] = {}
_VWAP_CACHE_LOCK = threading.Lock()

# אינדיקטור-תצוגה "Cup & Handle" (assets/indicators.js, DEFS.cuphandle) - אותו דגם-
# מטמון בדיוק כמו ה-VWAP למעלה: זיהוי התבניות (dashboard/cup_handle.py) רץ פעם אחת
# על כל ההיסטוריה (לא תלוי בחלון-הנראה), ממופתח ב-(symbol, timeframe, len(df),
# timestamp-אחרון) כך שבר חדש מבטל את המטמון אוטומטית; חיתוך לחלון הנראה רץ בכל
# בקשה (זול). תלוי גם ב-timeframe (בניגוד ל-Overnight VA Levels) כי לכל טיים-פריים
# יש swings/תבניות נפרדות משלו - ראו cup_handle.py.
_CUP_HANDLE_CACHE: dict[tuple, object] = {}
_CUP_HANDLE_CACHE_LOCK = threading.Lock()

# V3 בלבד (לא v2 - v2 נשאר מהיר מספיק על כל ההיסטוריה, בדיוק כמו קודם, לא נוגעים
# בו): ה-state machine של V3 (_find_v3_pattern_for_a, cup_handle.py) יקר הרבה יותר
# מ-v2 בפייתון טהור - על כל ה-1m (2.6M+ ברים) זה תפס את כל תהליך ה-Flask (יחיד-
# thread) למספר דקות, מקפיא את כל הדשבורד (ראו הדיון בצ'אט). הפתרון: חותכים רק
# חלון חסום סביב הטווח המבוקש (from/to) + buffer - לא כל ההיסטוריה - ומריצים V3
# רק על החתיכה הזו. ה-buffer-before (1,500 בר, לבקשת המשתמש) נותן מרווח-ביטחון
# גדול בהרבה מהמינימום התיאורטי (V3_SEARCH_MAX_BARS=300, התקרה של האלגוריתם עצמו
# על המרחק המקסימלי A->E) כדי שגם ה-warmup של ATR14/SMA20 וגם ה"התייצבות" של
# ה-zigzag state machine (שמתחיל "מאפס" בתחילת כל חתיכה, ללא זיכרון ממה שלפניה)
# יתכנסו לפני שמגיעים לטווח המבוקש בפועל. ה-buffer-after חייב להיות
# >= V3_SEARCH_MAX_BARS (לא "קטן" סתם) אחרת תבנית שה-A שלה בתוך הטווח אבל ה-E
# שלה קצת אחריו תיחתך ותיתן תוצאה שונה מריצה על היסטוריה מלאה - ראו PARITY TEST
# (research/cup_handle_v3_parity_test.py) שמוודא בפועל (לא רק בתיאוריה) שהחיתוך
# הזה נותן בדיוק את אותן תבניות כמו ריצה על כל ההיסטוריה, בתוך הטווח המבוקש.
_CUP_HANDLE_V3_BUFFER_BEFORE_BARS = 1500
_CUP_HANDLE_V3_BUFFER_AFTER_BARS = cup_handle.V3_SEARCH_MAX_BARS + 50
_CUP_HANDLE_V3_CACHE_MAX_ENTRIES = 300
# מטמון רב-חתיכות (לא סלוט יחיד כמו _CUP_HANDLE_CACHE למעלה): assets/indicators.js
# (requestCupHandleWindow) מבקש טווחים חלקיים-גדלים תוך גלילה (אותה טכניקה בדיוק
# כמו ה-VWAP), אז "חזרה לאזור" צריכה למצוא אותו עדיין במטמון - לא להיגרס ע"י
# הבקשה הבאה. OrderedDict + popitem(last=False) = LRU-ish bounded cache.
_CUP_HANDLE_V3_CACHE: "OrderedDict[tuple, list]" = OrderedDict()
_CUP_HANDLE_V3_CACHE_LOCK = threading.Lock()

# סימוני-עסקאות (משולשים) נשלחים לגרף לפי דרישה, רק על טווח הזמן הנראה כרגע -
# לא כל 150K+ העסקאות בבת אחת. הם מצוירים ידנית על ה-canvas בכל פריים (ראו
# dashboard/assets/chart.js: createTradeMarkers), ולולאה על מאות אלפי נקודות
# בכל תזוזת עכבר/גלילה היא בדיוק מה שהקפיא את כל הטאב אחרי "Full backtest" -
# לא רק את הגרף, את כל הדף (אותו thread ראשי מריץ גם קליק/גלילה/רינדור).
# assets/chart.js קורא ל-/api/markers (למטה) בכל שינוי טווח נראה, בדיוק כמו
# מדרג-הפירוט של הנרות עצמם (/api/lod) - כך שגלילה ל-2019 מציגה את עסקאות 2019,
# וזום ל-2023 מציג את עסקאות 2023, בלי לשלוח יותר מ-MAX_VISIBLE_MARKER_TRADES
# עסקאות (= עד פי 2 נקודות-סימון) בכל תשובה.
MAX_VISIBLE_MARKER_TRADES = 250

# "List of Trades" מוצג בעמודים של כמה שורות - 150K+ שורות DOM בטבלה אחת (גם
# אחרי אופטימיזציית בניית ה-HTML עצמה) עדיין מקפיאות את הדפדפן ברגע שהוא מנסה
# לפרסר/לצייר אותן. ראו ui_components.trades_table_html.
TRADES_PAGE_SIZE = 100

# פילטר תקופה מעל גרף ה-Performance (Overview) - בדיוק כמו ב-Strategy Tester
# של TradingView. "range" (ברירת מחדל) ו-"all" שקולים באפליקציה הזו: הבקטסט
# תמיד רץ על כל הקאש (ראו run_or_switch), אז "טווח הגרף הזמין" הוא ממילא כל
# ההיסטוריה - נשארים שני ערכים נפרדים רק כי זה בדיוק המינוח של TradingView.
# משפיע רק על גרף ה-Overview ועל Key stats - לא נוגע בגרף הנרות הראשי, לא
# בבקטסט עצמו, ולא בלשוניות Performance Summary/List of Trades (ראו _result_body).
PERIOD_LABELS = {
    "range": "Available chart range",
    "7d": "Last 7 Days",
    "30d": "Last 30 Days",
    "90d": "Last 90 Days",
    "365d": "Last 365 Days",
    "all": "Entire History",
    "custom": "Custom Range",
}
_PERIOD_DAYS = {"7d": 7, "30d": 30, "90d": 90, "365d": 365}

# ספריית אסטרטגיות שמורות של Pine Editor - קובץ JSON מקומי ולא זיכרון-תהליך
# (כמו _FRAMES/_RESULTS), כדי שהאסטרטגיות ישרדו גם הפעלה מחדש של השרת, בדיוק
# כמו ה-"My Scripts" של TradingView. assets/strategy_library.js קורא/כותב
# דרך /api/strategies* למטה; אין כאן dcc.Store/callback של Dash בכלל - הלשונית
# "Pine Editor" (code-input) והגדרות (Settings) מתעדכנות ישירות מה-JS דרך
# dash_clientside.set_props, בלי סבב-חזור לשרת.
STRATEGIES_FILE = Path(__file__).resolve().parent.parent / "strategies.json"
_STRATEGIES_LOCK = threading.Lock()

# אסטרטגיות מובנות (built-in) - תמיד מופיעות בספריית האסטרטגיות (ליד לשונית
# Pine Editor), בלי צורך לשמור אותן ל-strategies.json בכלל: ראו _load_strategies
# למטה, שממזג אותן עם השמורות-משתמש בזמן קריאה, לא כותב אותן לדיסק. כך אי-אפשר
# "למחוק" אותן בטעות (מחיקה דרך /api/strategies/delete פשוט לא תמצא אותן בקובץ),
# והן ממשיכות להופיע גם על strategies.json ריק/חדש. שם מזהה זהה לשם שנשמר -
# שמירה בשם הזה על ידי המשתמש פשוט "תדרוס חזותית" (לא לצמיתות) את המובנית.
BUILTIN_STRATEGIES = [
    {"name": "Hammer Swing Exit (built-in)", "code": HAMMER_SWING_EXIT_CODE, "settings": {}},
    {"name": "Down-Streak Reversion (built-in)", "code": DOWN_STREAK_REVERSION_CODE, "settings": {}},
    {"name": "Streak Small Body (built-in)", "code": STREAK_SMALL_BODY_CODE, "settings": {}},
    {"name": "First Hour Momentum (built-in)", "code": FIRST_HOUR_MOMENTUM_CODE, "settings": {}},
    {"name": "Close Near Low Reversal (built-in)", "code": CLOSE_NEAR_LOW_REVERSAL_CODE, "settings": {}},
    {"name": "Portfolio: FHM + CNL (built-in)", "code": PORTFOLIO_FHM_CNL_CODE, "settings": {}},
    # settings = the costs research/bbr_exit_test.py used (1 contract, MNQ $2/pt, slippage 2 ticks, commission 1.0 per side)
    # - loading this strategy applies them to the Account fields, so a UI run matches the research numbers.
    {"name": "BB RSI Reversal (built-in)", "code": BB_RSI_REVERSAL_CODE,
     "settings": {"capital": 100000, "contracts": 1, "multiplier": 2, "slippage": 2, "commission": 1.0}},
]
_BUILTIN_STRATEGY_NAMES = {s["name"] for s in BUILTIN_STRATEGIES}


def _load_strategies() -> list[dict]:
    saved: list[dict] = []
    if STRATEGIES_FILE.exists():
        try:
            with STRATEGIES_FILE.open("r", encoding="utf-8") as f:
                data = json.load(f)
            saved = data.get("strategies", []) if isinstance(data, dict) else []
        except (json.JSONDecodeError, OSError):
            saved = []
    user_only = [s for s in saved if s.get("name") not in _BUILTIN_STRATEGY_NAMES]
    return BUILTIN_STRATEGIES + user_only


def _save_strategies(strategies: list[dict]) -> None:
    with STRATEGIES_FILE.open("w", encoding="utf-8") as f:
        json.dump({"strategies": strategies}, f, ensure_ascii=False, indent=2)


def _html(markup: str, **kw):
    """מזריק HTML גולמי שנבנה ב-Python (טבלאות TradingView) לתוך עץ ה-Dash."""
    return dcc.Markdown(markup, dangerously_allow_html=True, **kw)


def _vwap_input(id, type, className=None, value=None, step=None, min=None, max=None):
    """Placeholder ל-<input> אמיתי בדיאלוג הגדרות VWAP.

    html.Input לא קיים ב-dash.html 4.4.1 (השם שמור ל-dcc.Input, שלא תומך
    type="checkbox"/"color"). הפתרון: span-placeholder עם data-vwap-* שנקרא
    ע"י materializeVwapInputs() ב-indicators.js ומוחלף ב-<input> DOM אמיתי -
    בלי שכבת-עטיפה נוספת (לא dcc.Markdown/dangerously_allow_html, כדי לא
    לשבש את ה-flex-row של vwap-set-row/vwap-style-row).
    """
    data = {"data-vwap-id": id, "data-vwap-type": type}
    if className is not None:
        data["data-vwap-class"] = className
    if value is not None:
        data["data-vwap-value"] = str(value)
    if step is not None:
        data["data-vwap-step"] = str(step)
    if min is not None:
        data["data-vwap-min"] = str(min)
    if max is not None:
        data["data-vwap-max"] = str(max)
    return html.Span(id=f"{id}__slot", className="vwap-input-slot", **data)


def _ch_input(id, type, className=None, value=None, step=None, min=None, max=None):
    """כמו _vwap_input למעלה, אבל לדיאלוג הגדרות Cup & Handle (cuphandle-settings-
    overlay) - data-ch-* נפרד, נקרא ע"י materializeCupHandleInputs() ב-indicators.js.
    שתי תפריטי-ההגדרות עצמאיים לגמרי זה מזה, בכוונה (בדיוק כמו ש-VWAP ו-Cup & Handle
    הם שני אינדיקטורים בלתי-תלויים)."""
    data = {"data-ch-id": id, "data-ch-type": type}
    if className is not None:
        data["data-ch-class"] = className
    if value is not None:
        data["data-ch-value"] = str(value)
    if step is not None:
        data["data-ch-step"] = str(step)
    if min is not None:
        data["data-ch-min"] = str(min)
    if max is not None:
        data["data-ch-max"] = str(max)
    return html.Span(id=f"{id}__slot", className="ch-input-slot", **data)


def _bbr_input(id, type, className=None, value=None, step=None, min=None, max=None):
    """כמו _ch_input, לדיאלוג הגדרות "BB RSI Reversal" (bbr-settings-overlay) - data-bbr-*
    נפרד, נקרא ע"י materializeBbrInputs() ב-indicators.js (html.Input לא קיים ב-dash.html)."""
    data = {"data-bbr-id": id, "data-bbr-type": type}
    if className is not None:
        data["data-bbr-class"] = className
    if value is not None:
        data["data-bbr-value"] = str(value)
    if step is not None:
        data["data-bbr-step"] = str(step)
    if min is not None:
        data["data-bbr-min"] = str(min)
    if max is not None:
        data["data-bbr-max"] = str(max)
    return html.Span(id=f"{id}__slot", className="bbr-input-slot", **data)


def _ic_chart_svg():
    """אייקון "עקומת מדדים" בכפתור Indicators - כמו ב-TradingView (לא טקסט/אימוג'י)."""
    return html.Img(src=(
        "data:image/svg+xml;utf8,"
        "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' "
        "fill='none' stroke='%239296A3' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M3 17l4-9 5 6 4-8 5 11'/></svg>"
    ), className="indicators-btn-icon")


def _indicator_row(key: str, label: str, params: list[tuple[str, float]], has_settings: bool = False):
    """שורה אחת בתפריט Indicators - ראו assets/indicators.js: הפרמטרים נקראים
    ישירות מה-DOM (id="ind-{key}-{param}") בלחיצה על Add, לא דרך State של Dash -
    כל האינדיקטור (חישוב + ציור כ-series על הגרף) הוא לוגיקת-לקוח טהורה.
    has_settings=True (VWAP, Cup & Handle) מוסיף כפתור גלגל-שיניים שפותח דיאלוג-
    הגדרות ייעודי (vwap-settings-overlay / cuphandle-settings-overlay) - שאר
    השורות לא משתנות כלל."""
    param_fields = []
    for pname, pdefault in params:
        param_fields.append(html.Div(className="indicator-param", children=[
            html.Span(pname, className="indicator-param-label"),
            dcc.Input(id=f"ind-{key}-{pname}", type="number", value=pdefault,
                      className="indicator-param-input"),
        ]))
    children = [
        html.Span(label, className="indicator-row-name"),
        html.Div(className="indicator-row-params", children=param_fields),
    ]
    if has_settings:
        children.append(html.Button("⚙", id=f"ind-{key}-settings", className="indicator-settings-btn",
                                     title=f"{label} settings"))
    children += [
        html.Button("Add", id=f"ind-{key}-add", className="indicator-add-btn"),
        html.Button("✕", id=f"ind-{key}-remove", className="indicator-remove-btn",
                    style={"display": "none"}, title=f"Remove {label}"),
    ]
    return html.Div(className="indicator-row", **{"data-key": key}, children=children)


def _strategy_inputs_section(code: str):
    """בונה את תוכן "Strategy Inputs" בלשונית Settings, לפי משתני "# input" שזוהו
    בקוד ה-Pine Editor הנוכחי (ראו strategy.parse_strategy_inputs). כל שדה הוא
    רכיב Dash אמיתי (לא HTML גולמי כמו שאר פאנל הביצועים) - כדי שהערך שהמשתמש
    עורך יהיה קריא בחזרה דרך State({"type":"strategy-input","name":ALL}, ...)
    ב-run_or_switch. ה-id הוא dict תלוי-שם (pattern-matching) כי מספר וזהות
    השדות משתנים לפי הקוד - לא ניתן לדעת אותם מראש בזמן בניית ה-layout.
    """
    inputs = parse_strategy_inputs(code)
    if not inputs:
        return html.Div("לא זוהו משתני \"# input\" בקוד הנוכחי.", className="settings-hint")

    # Optional "# section: <title>" comment lines in the code start a header row above the inputs that follow them
    # (renderer-only - parse_strategy_inputs ignores these lines; code without them renders exactly as before).
    section_of, cur_section = {}, None
    for line in (code or "").splitlines():
        m_sec = re.match(r"^\s*#\s*section:\s*(.+?)\s*$", line)
        if m_sec:
            cur_section = m_sec.group(1)
            continue
        m_in = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*#\s*input\s*$", line)
        if m_in and cur_section:
            section_of[m_in.group(1)] = cur_section

    fields = []
    last_section = None
    for item in inputs:
        name, value, type_name = item["name"], item["value"], item["type"]
        sec = section_of.get(name)
        if sec and sec != last_section:
            fields.append(html.Div(sec, className="ctl-label",
                                   style={"flexBasis": "100%", "fontWeight": "600", "fontSize": "12px",
                                          "marginTop": "6px", "borderBottom": "1px solid var(--border)", "paddingBottom": "3px"}))
            last_section = sec
        label = name if item["recognized"] else f"{name} (לא נתמך במנוע המהיר)"
        field_id = {"type": "strategy-input", "name": name}
        if type_name == "bool":
            control = dcc.Checklist(
                id=field_id, options=[{"label": "", "value": "on"}],
                value=["on"] if value else [], className="strategy-input-checkbox",
            )
        else:
            control = dcc.Input(
                id=field_id, type="number", value=value,
                # step="any" (לא 0.01) - 0.01 דוחה בוולידציית-HTML5-native כל ערך
                # עם יותר משתי ספרות אחרי הנקודה (למשל 0.125 - 0.125/0.01=12.5,
                # לא כפולה שלמה), והשדה חוזר ל-Dash כ-None בלי שום הודעת שגיאה
                # גלויה - בדיוק מה שתפס MIN_FH_PCT=0.125 הזה. "any" מבטל את
                # בדיקת-ה-step לגמרי (רק מוודא שזה מספר תקין בכלל) - הרחבה טהורה
                # של הטווח המתקבל, לא משנה שום ברירת-מחדל/התנהגות קיימת.
                step=1 if type_name == "int" else "any",
                className="num-input tiny", debounce=True,
            )
        fields.append(html.Div(className="settings-field", children=[
            html.Span(label, className="ctl-label"), control,
        ]))
    return html.Div(className="settings-grid", children=fields)


def build_layout() -> html.Div:
    return html.Div([
        dcc.Store(id="tf-store", data=DEFAULT_TF),
        dcc.Store(id="chart-store"),
        dcc.Store(id="chart-sink"),
        dcc.Store(id="live-store"),
        dcc.Store(id="live-sink"),
        # מתמלא ב-JS (clientside) מיד בלחיצה על "Add to chart" - רק כדי לשמש
        # כ-Input שמפעיל את run_or_switch למטה; הבקטסט עצמו תמיד רץ על כל
        # ההיסטוריה, לא על טווח התצוגה הנוכחי בגרף.
        dcc.Store(id="run-window-store"),
        dcc.Store(id="last-run-inputs"),     # snapshot of the form/code of the last run (banner "Settings changed")
        dcc.Store(id="panel-open", data=True),
        dcc.Interval(id="live-interval", interval=LIVE_INTERVAL_MS, n_intervals=0),

        html.Div(className="topbar", children=[
            # debounce=True משדר את הערך רק ביציאה מהשדה, כך שלא רצה שאיבה על כל תו.
            # ב-Dash הזה Enter לבדו אינו מבצע commit, ולכן assets/chart.js הופך Enter
            # ל-blur — וכך הקלדת סימבול + Enter טוענת אותו, כמצופה.
            dcc.Input(id="symbol-input", value=DEFAULT_SYMBOL, debounce=True,
                      className="symbol-input", placeholder="Symbol"),
            html.Div(className="tf-group", children=[
                html.Button(tf, id={"type": "tf-btn", "tf": tf},
                            className="tf-btn active" if tf == DEFAULT_TF else "tf-btn")
                for tf in TIMEFRAME_ORDER
            ]),
            html.Div(className="sep"),
            # תפריט "Indicators" - לגמרי בצד לקוח (assets/indicators.js): חישוב
            # האינדיקטורים וציורם כ-series על הגרף לא צריכים סבב לשרת בכלל (בניגוד
            # לבקטסט עצמו) - בדיוק כמו שהגרף הראשי כבר מנוהל ב-JS טהור. השדות
            # (אורך/std) נקראים ישירות מה-DOM בלחיצה על Add, לא דרך State של Dash.
            html.Div(className="indicators-wrap", children=[
                html.Button(id="indicators-btn", className="indicators-btn", children=[
                    _ic_chart_svg(),
                    html.Span("Indicators", className="indicators-btn-label"),
                    html.Span("▾", className="indicators-btn-caret"),
                ]),
                html.Div(id="indicators-menu", className="indicators-menu",
                         style={"display": "none"}, children=[
                             _indicator_row("sma", "SMA", [("length", 20)]),
                             _indicator_row("ema", "EMA", [("length", 20)]),
                             _indicator_row("vwap", "VWAP", [], has_settings=True),
                             _indicator_row("rsi", "RSI", [("length", 14)]),
                             _indicator_row("bb", "Bollinger Bands", [("length", 20), ("std", 2)]),
                             _indicator_row("overnightva", "Overnight VA Levels", []),
                             _indicator_row("cuphandle", "Cup & Handle", [], has_settings=True),
                             _indicator_row("bbr", "BB RSI Reversal", [], has_settings=True),
                         ]),
            ]),
            html.Div(className="sep"),
            dcc.Loading(html.Div(id="status", className="status"), type="dot", color="#2962FF"),
        ]),

        html.Div(id="workspace", className="workspace", children=[
            html.Div(className="chart-pane", children=[
                html.Div(id="chart-container"),
                # הספירה-לאחור בפועל היא countdownEl שנוצר דינמית ב-chart.js
                # (ensureChart), לא div סטטי כאן.

                # מוצג ב-JS (assets/chart.js: requestMarkersWindow) כשיש בטווח
                # הנראה יותר עסקאות מ-MAX_VISIBLE_MARKER_TRADES - ראו /api/markers.
                html.Div(id="marker-note", className="marker-note", style={"display": "none"}),

                html.Div(id="goto-modal-overlay", className="goto-modal-overlay", children=[
                    html.Div(id="goto-modal", className="goto-modal", children=[
                        html.Div(className="goto-modal-header", children=[
                            html.Span("Go to", className="goto-modal-title"),
                            html.Button("✕", id="goto-close", className="goto-modal-close"),
                        ]),
                        html.Div(className="goto-tabs", children=[
                            html.Button("Date", id="goto-tab-date", className="goto-tab goto-tab-active"),
                            html.Button("Custom range", id="goto-tab-range", className="goto-tab"),
                        ]),
                        html.Div(id="goto-pane-date", className="goto-pane", children=[
                            html.Div(className="goto-row", children=[
                                dcc.Input(id="goto-date", type="date", className="goto-date-input"),
                                dcc.Input(id="goto-time", type="time", value="00:00", className="goto-time-input"),
                            ]),
                        ]),
                        html.Div(id="goto-pane-range", className="goto-pane", style={"display": "none"}, children=[
                            html.Div(className="goto-row", children=[
                                dcc.Input(id="goto-range-from-date", type="date", className="goto-date-input"),
                                dcc.Input(id="goto-range-from-time", type="time", value="00:00", className="goto-time-input"),
                            ]),
                            html.Div(className="goto-row", children=[
                                dcc.Input(id="goto-range-to-date", type="date", className="goto-date-input"),
                                dcc.Input(id="goto-range-to-time", type="time", value="00:00", className="goto-time-input"),
                            ]),
                        ]),
                        html.Div(className="goto-modal-footer", children=[
                            html.Button("Cancel", id="goto-cancel", className="goto-cancel-btn"),
                            html.Button("Go to", id="goto-submit", className="goto-submit-btn"),
                        ]),
                    ]),
                ]),

                # דיאלוג הגדרות VWAP - אותה מוסכמה בדיוק כמו goto-modal-overlay
                # למעלה (overlay+תיבה, class "open" לפתיחה/סגירה, כפתורי-טאב
                # בדיוק כמו goto-tab-date/range). כל השדות נקראים/נכתבים ישירות
                # מה-DOM ב-assets/indicators.js (לא State של Dash) - עקבי עם
                # "כל אינדיקטור הוא לוגיקת-לקוח טהורה" שכבר נהוג כאן.
                html.Div(id="vwap-settings-overlay", className="goto-modal-overlay", children=[
                    html.Div(id="vwap-settings-modal", className="goto-modal vwap-settings-modal", children=[
                        html.Div(className="goto-modal-header", children=[
                            html.Span("VWAP Settings", className="goto-modal-title"),
                            html.Button("✕", id="vwap-settings-close", className="goto-modal-close"),
                        ]),
                        html.Div(className="goto-tabs", children=[
                            html.Button("Inputs", id="vwap-tab-inputs", className="goto-tab goto-tab-active"),
                            html.Button("Style", id="vwap-tab-style", className="goto-tab"),
                        ]),

                        # כל פקד כאן html.* גולמי (לא dcc.Dropdown/dcc.Checklist) בכוונה:
                        # dcc.Dropdown הוא רכיב-React עם מצב פנימי משלו (react-select) -
                        # אי אפשר לקרוא/לכתוב לו ערך ב-JS וניל פשוט בצורה אמינה (בניגוד
                        # ל-<select>/<input type=checkbox> אמיתיים). כל הדיאלוג הזה הוא
                        # לוגיקת-לקוח טהורה (כמו כל אינדיקטור אחר כאן) שקוראת/כותבת ישירות
                        # מה-DOM, אז html.Select/html.Option הם הבחירה הנכונה לתפריטים.
                        # לשדות checkbox/number/color אין html.Input ב-dash.html 4.4.1 (השם
                        # שמור ל-dcc.Input, שלא תומך type="checkbox"/"color") - משתמשים ב-
                        # _vwap_input(): placeholder שמוחלף ב-<input> DOM אמיתי ע"י
                        # materializeVwapInputs() ב-indicators.js (ראו שם).
                        html.Div(id="vwap-pane-inputs", className="goto-pane vwap-settings-pane", children=[
                            html.Div(className="vwap-set-row", children=[
                                _vwap_input("vwap-in-hide1d", "checkbox", className="vwap-set-check"),
                                html.Span("Hide VWAP on 1D or Above", className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Anchor Period", className="vwap-set-label"),
                                html.Select(id="vwap-in-anchor", className="vwap-set-dropdown", children=[
                                    html.Option(a, value=a) for a in
                                    ["Session", "Week", "Month", "Quarter", "Year", "Decade", "Century"]
                                ]),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Source", className="vwap-set-label"),
                                html.Select(id="vwap-in-source", className="vwap-set-dropdown", children=[
                                    html.Option(s, value=s) for s in
                                    ["open", "high", "low", "close", "hl2", "hlc3", "ohlc4", "hlcc4"]
                                ]),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Offset", className="vwap-set-label"),
                                _vwap_input("vwap-in-offset", "number", value=0, step=1,
                                            className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Bands Calculation Mode", className="vwap-set-label"),
                                html.Select(id="vwap-in-bandmode", className="vwap-set-dropdown", children=[
                                    html.Option(m, value=m) for m in ["Standard Deviation", "Percentage"]
                                ]),
                            ]),
                            html.Div(className="vwap-set-section-title", children="Bands"),
                            *[html.Div(className="vwap-set-row", children=[
                                _vwap_input(f"vwap-in-band{i}-on", "checkbox", className="vwap-set-check"),
                                html.Span(f"Band #{i}", className="vwap-set-label"),
                                _vwap_input(f"vwap-in-band{i}-mult", "number", value=float(i), step=0.1,
                                            className="vwap-set-number"),
                            ]) for i in (1, 2, 3)],
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Timeframe", className="vwap-set-label"),
                                html.Select(id="vwap-in-timeframe", className="vwap-set-dropdown", children=[
                                    html.Option("Chart", value="chart"), html.Option("1m", value="1m"),
                                    html.Option("5m", value="5m"), html.Option("15m", value="15m"),
                                    html.Option("1h", value="1h"),
                                ]),
                            ]),
                        ]),

                        html.Div(id="vwap-pane-style", className="goto-pane vwap-settings-pane",
                                 style={"display": "none"}, children=[
                            html.Div(className="vwap-style-row", children=[
                                _vwap_input("vwap-style-vwap-show", "checkbox", className="vwap-set-check"),
                                html.Span("VWAP", className="vwap-style-label"),
                                _vwap_input("vwap-style-vwap-color", "color", value="#2962FF",
                                            className="vwap-color-input"),
                                _vwap_input("vwap-style-vwap-width", "number", value=1, min=1, max=6,
                                            className="vwap-width-input"),
                            ]),
                            *[html.Div(className="vwap-style-row", children=[
                                _vwap_input(f"vwap-style-band{i}-on", "checkbox", className="vwap-set-check"),
                                html.Span(f"Band #{i}", className="vwap-style-label"),
                                _vwap_input(f"vwap-style-band{i}-color", "color",
                                            value=["#2E7D32", "#808000", "#008080"][i - 1],
                                            className="vwap-color-input"),
                                _vwap_input(f"vwap-style-band{i}-width", "number", value=1, min=1, max=6,
                                            className="vwap-width-input"),
                                html.Label(className="vwap-fill-check", children=[
                                    _vwap_input(f"vwap-style-band{i}-fill-on", "checkbox"),
                                    " Fill",
                                ]),
                                _vwap_input(f"vwap-style-band{i}-fill-color", "color",
                                            value=["#2E7D32", "#808000", "#008080"][i - 1],
                                            className="vwap-color-input"),
                            ]) for i in (1, 2, 3)],
                            html.Div(className="vwap-set-row", children=[
                                _vwap_input("vwap-style-labels-on-scale", "checkbox",
                                            className="vwap-set-check"),
                                html.Span("Labels on price scale", className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _vwap_input("vwap-style-values-in-status", "checkbox",
                                            className="vwap-set-check"),
                                html.Span("Values in status line", className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _vwap_input("vwap-style-bands-affect-scale", "checkbox",
                                            className="vwap-set-check"),
                                html.Span("Bands affect price scale", className="vwap-set-label"),
                            ]),
                        ]),

                        html.Div(className="goto-modal-footer", children=[
                            html.Button("Defaults", id="vwap-settings-defaults", className="goto-cancel-btn"),
                            html.Button("Cancel", id="vwap-settings-cancel", className="goto-cancel-btn"),
                            html.Button("OK", id="vwap-settings-ok", className="goto-submit-btn"),
                        ]),
                    ]),
                ]),

                # דיאלוג הגדרות "Cup & Handle" (ind-cuphandle-settings) - אותה מוסכמה
                # בדיוק כמו vwap-settings-overlay למעלה (html.* גולמי + _ch_input
                # placeholders + materializeCupHandleInputs ב-JS), דיאלוג יחיד בלי
                # טאבים (4 שדות בלבד, לפי המשימה: DETECTION_VERSION, MA20_SUPPORT,
                # HANDLE_DEPTH max, RIM range) - שינוי כלשהו משתחזר מיידית (v3 redraw
                # ב-requestCupHandleWindow, אותו מנגנון כמו applyVwapSettings).
                html.Div(id="cuphandle-settings-overlay", className="goto-modal-overlay", children=[
                    html.Div(id="cuphandle-settings-modal", className="goto-modal vwap-settings-modal", children=[
                        html.Div(className="goto-modal-header", children=[
                            html.Span("Cup & Handle Settings", className="goto-modal-title"),
                            html.Button("✕", id="cuphandle-settings-close", className="goto-modal-close"),
                        ]),
                        html.Div(className="goto-pane vwap-settings-pane", children=[
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Detection Version", className="vwap-set-label"),
                                html.Select(id="ch-in-version", className="vwap-set-dropdown", children=[
                                    html.Option("v3", value="v3"), html.Option("v2", value="v2"),
                                ]),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _ch_input("ch-in-ma20", "checkbox", className="vwap-set-check"),
                                html.Span("MA20 Support (v3 only)", className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Handle Depth Max (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-handledepth", "number", value=0.60, step=0.05,
                                          min=0.05, max=1.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Rim Range Min (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-rimmin", "number", value=-0.40, step=0.05,
                                          min=-2.0, max=2.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Rim Range Max (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-rimmax", "number", value=0.60, step=0.05,
                                          min=-2.0, max=2.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Cup Min ATR (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-cupminatr", "number", value=3.0, step=0.5,
                                          min=0.0, max=20.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Cup Max Bars (v3 only, blank = off)", className="vwap-set-label"),
                                _ch_input("ch-in-cupmaxbars", "number", value=40, step=1,
                                          min=0, max=2000, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Cup Max ATR (v3 only, blank = off)", className="vwap-set-label"),
                                _ch_input("ch-in-cupmaxatr", "number", step=0.5,
                                          min=0.0, max=50.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Handle Min Frac (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-handleminfrac", "number", value=0.20, step=0.05,
                                          min=0.0, max=1.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Handle Max Frac (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-handlemaxfrac", "number", value=0.60, step=0.05,
                                          min=0.0, max=1.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Handle Min Red Bars (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-handleminredbars", "number", value=2, step=1,
                                          min=0, max=20, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Handle Max Single Drop (v3 only, blank = off)",
                                          className="vwap-set-label"),
                                _ch_input("ch-in-handlemaxsingledrop", "number", step=0.05,
                                          min=0.0, max=1.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Handle Max Bars (v3 only, blank = off)", className="vwap-set-label"),
                                _ch_input("ch-in-handlemaxbars", "number", value=12, step=1,
                                          min=0, max=500, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _ch_input("ch-in-quietbreakout", "checkbox", className="vwap-set-check"),
                                html.Span("Quiet Before Breakout (v3 only)", className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("Quiet Frac (v3 only)", className="vwap-set-label"),
                                _ch_input("ch-in-quietfrac", "number", value=0.8, step=0.05,
                                          min=0.0, max=2.0, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _ch_input("ch-in-handleconverge", "checkbox", className="vwap-set-check"),
                                html.Span("Handle Converge (v3 only)", className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _ch_input("ch-in-handlelowearly", "checkbox", className="vwap-set-check"),
                                html.Span("Handle Low Early (v3 only)", className="vwap-set-label"),
                            ]),
                        ]),
                        html.Div(className="goto-modal-footer", children=[
                            html.Button("Defaults", id="cuphandle-settings-defaults", className="goto-cancel-btn"),
                            html.Button("Cancel", id="cuphandle-settings-cancel", className="goto-cancel-btn"),
                            html.Button("OK", id="cuphandle-settings-ok", className="goto-submit-btn"),
                        ]),
                    ]),
                ]),

                # דיאלוג הגדרות "BB RSI Reversal" (ind-bbr-settings) - אותה מוסכמה כמו
                # cuphandle-settings-overlay (placeholders _bbr_input + materializeBbrInputs).
                # תצוגה בלבד: NEAR_ATR / BODY_FRAC / RSI level. ברירות-מחדל: 0.5 / 0.75 / 30
                # (RSI < רמה על בר-ההיפוך או על 3 הברים שלפניו, ראו dashboard/bbr.py).
                html.Div(id="bbr-settings-overlay", className="goto-modal-overlay", children=[
                    html.Div(id="bbr-settings-modal", className="goto-modal vwap-settings-modal", children=[
                        html.Div(className="goto-modal-header", children=[
                            html.Span("BB RSI Reversal Settings", className="goto-modal-title"),
                            html.Button("✕", id="bbr-settings-close", className="goto-modal-close"),
                        ]),
                        html.Div(className="goto-pane vwap-settings-pane", children=[
                            html.Div(className="vwap-set-row", children=[
                                html.Span("NEAR_ATR (low within x ATR of lower 3σ band)", className="vwap-set-label"),
                                _bbr_input("bbr-in-nearatr", "number", value=0.5, step=0.25,
                                           min=0, max=5, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("NEAR_LOOKBACK (bars incl. the reversal bar in which a low must be near the band; 2 = bar + previous)",
                                          className="vwap-set-label"),
                                _bbr_input("bbr-in-nearlookback", "number", value=2, step=1,
                                           min=1, max=21, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("BODY_FRAC (green body <= x * avg body of previous 3)",
                                          className="vwap-set-label"),
                                _bbr_input("bbr-in-bodyfrac", "number", value=0.75, step=0.05,
                                           min=0.05, max=3, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("RSI level (RSI(14) < level)", className="vwap-set-label"),
                                _bbr_input("bbr-in-rsilevel", "number", value=30, step=1,
                                           min=1, max=99, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _bbr_input("bbr-in-rsibaronly", "checkbox", className="vwap-set-check"),
                                html.Span("RSI on the reversal bar only (default: bar or the 3 bars before)",
                                          className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                _bbr_input("bbr-in-dropon", "checkbox", className="vwap-set-check"),
                                html.Span("PRIOR_DROP: only after a sharp fall (OFF by default)",
                                          className="vwap-set-label"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("DROP_BARS (bars before the reversal bar, 2-20)", className="vwap-set-label"),
                                _bbr_input("bbr-in-dropbars", "number", value=20, step=1,
                                           min=2, max=20, className="vwap-set-number"),
                            ]),
                            html.Div(className="vwap-set-row", children=[
                                html.Span("DROP_ATR (fall from highest high to lowest low >= x ATR)",
                                          className="vwap-set-label"),
                                _bbr_input("bbr-in-dropatr", "number", value=6, step=0.5,
                                           min=0.5, max=20, className="vwap-set-number"),
                            ]),
                        ]),
                        html.Div(className="goto-modal-footer", children=[
                            html.Button("Defaults", id="bbr-settings-defaults", className="goto-cancel-btn"),
                            html.Button("Cancel", id="bbr-settings-cancel", className="goto-cancel-btn"),
                            html.Button("OK", id="bbr-settings-ok", className="goto-submit-btn"),
                        ]),
                    ]),
                ]),
            ]),

            # סרגל תחתון מתחת לציר הזמן של הגרף - כמו ב-TradingView: שורה קבועה
            # (לא absolute מעל הגרף כמו קודם) עם כפתורי "Go to"/"חזרה לעכשיו"
            # בזרימה רגילה. שניהם עדיין מזוהים לפי אותם id-ים (goto-btn/
            # reset-live-btn) - assets/chart.js מוצא אותם לפי id ולא לפי מיקום
            # ב-DOM, אז שום לוגיקת JS לא צריכה להשתנות בעקבות ההעברה.
            html.Div(className="chart-bottom-toolbar", children=[
                html.Button(
                    html.Img(src="/assets/goto.svg", className="goto-btn-icon"),
                    id="goto-btn", className="goto-btn", title="Go to date",
                ),
                # מוצג רק כשגללו הרחק מהקצה החי (assets/chart.js:
                # updateResetLiveVisibility, לפי timeScale().scrollPosition());
                # בלחיצה - scrollToRealTime().
                html.Button("⏭", id="reset-live-btn", className="reset-live-btn",
                            title="Back to live", style={"display": "none"}),
                # שעון בזמן אמת בשעון ישראל (Asia/Jerusalem) - עם קיץ/חורף אוטומטי
                # דרך Intl בדפדפן (assets/clock.js), לא offset קבוע (UTC+2 בחורף,
                # UTC+3 בקיץ - קבוע היה מראה שעה שגויה חצי מהשנה).
                html.Div(id="market-clock", className="market-clock"),
            ]),

            html.Div(className="bottom-panel", children=[
                html.Div(className="panel-bar", children=[
                    dcc.Tabs(id="panel-tabs", value="tester", className="panel-tabs",
                             parent_className="panel-tabs-parent", children=[
                                 dcc.Tab(label="Strategy Tester", value="tester",
                                         className="ptab", selected_className="ptab-sel"),
                                 dcc.Tab(label="Settings", value="settings",
                                         className="ptab", selected_className="ptab-sel"),
                             ]),
                    html.Button("⌄", id="panel-toggle", n_clicks=0, className="panel-toggle",
                                title="פתח/סגור את הפאנל"),
                ]),
                html.Div(id="panel-body", className="panel-body", children=[
                    html.Div(id="tester-pane", children=[
                        # dcc.Loading עוטף את שני ה-Output-ים של run_or_switch (למטה) -
                        # Dash מזהה לבד קריאת callback פעילה שמשפיעה על ילד עטוף ומציג
                        # ספינר אוטומטית. בלי זה, לחיצה על "Add to chart" לא נתנה שום
                        # משוב חזותי במשך כל משך הריצה (בקטסט על 7 שנות MNQ/1m יכול
                        # לקחת כ-3 דקות, backtesting.py מריץ בר-אחר-בר בפייתון, לא
                        # מוקטר) - בדיוק מה שנראה כאילו "הכפתור לא עושה כלום".
                        html.Div(id="run-inputs-warning", className="run-inputs-warning", style={"display": "none"}),
                        html.Div(id="run-inputs-banner", className="run-inputs-banner", style={"display": "none"}),
                        dcc.Loading(html.Div(id="key-stats"), type="dot", color="#2962FF"),
                        dcc.Tabs(id="result-tabs", value="overview", className="result-tabs",
                                 children=[
                                     dcc.Tab(label="Overview", value="overview",
                                             className="rtab", selected_className="rtab-sel"),
                                     dcc.Tab(label="Performance Summary", value="summary",
                                             className="rtab", selected_className="rtab-sel"),
                                     dcc.Tab(label="List of Trades", value="trades",
                                             className="rtab", selected_className="rtab-sel"),
                                 ]),
                        # פילטר תקופה מעל גרף ה-Performance - מוצג רק בלשונית overview
                        # (ראו run_or_switch: Output("perf-period-bar","style")). Custom Range
                        # פותח שני שדות תאריך (perf-custom-range) - טוגל טהור ב-JS, בלי
                        # סבב לשרת (ראו clientside_callback למטה).
                        dcc.Store(id="perf-period", data="range"),
                        html.Div(id="perf-period-bar", className="perf-period-bar", children=[
                            dcc.Dropdown(
                                id="perf-period-select",
                                options=[{"label": label, "value": key} for key, label in PERIOD_LABELS.items()],
                                value="range", clearable=False, searchable=False,
                                className="perf-period-dropdown",
                            ),
                            html.Div(id="perf-custom-range", className="perf-custom-range",
                                     style={"display": "none"}, children=[
                                         dcc.Input(id="perf-custom-from", type="date",
                                                   className="perf-custom-date"),
                                         html.Span("\u2192", className="perf-custom-arrow"),
                                         dcc.Input(id="perf-custom-to", type="date",
                                                   className="perf-custom-date"),
                                     ]),
                        ]),
                        dcc.Loading(html.Div(id="result-body", className="result-body",
                                 children=_html(panels.empty(
                                     "פתחו Settings ← Strategy, כתבו אסטרטגיה ולחצו "
                                     "\u25b6 Add to chart כדי לראות ביצועים."))),
                                    type="dot", color="#2962FF"),
                        # ניווט עמודים ל"List of Trades" - מוצג רק בלשונית trades וכשיש
                        # יותר מ-TRADES_PAGE_SIZE עסקאות (ראו run_or_switch/_trades_pagination_state).
                        dcc.Store(id="trades-page", data=0),
                        html.Div(id="trades-pagination", className="trades-pagination",
                                 style={"display": "none"}, children=[
                                     html.Button("\u2039 Prev", id="trades-prev-btn", n_clicks=0,
                                                 className="trades-page-btn"),
                                     html.Span(id="trades-page-info", className="trades-page-info"),
                                     html.Button("Next \u203a", id="trades-next-btn", n_clicks=0,
                                                 className="trades-page-btn"),
                                 ]),
                    ]),
                    # Settings: שתי תת-לשוניות - "Strategy" (עורך הקוד/Pine Editor, נפתחת
                    # כברירת מחדל - value="strategy") ו-"Account" (הגדרות חשבון/ביצוע,
                    # שהיו קודם כל תוכן לשונית Settings לבדה). switch_settings_subtab
                    # למטה מטפל במעבר ביניהן, באותה מוסכמה בדיוק כמו switch_panel_tab.
                    html.Div(id="settings-pane", style={"display": "none"}, children=[
                        html.Div(className="settings-subtabs-bar", children=[
                            dcc.Tabs(id="settings-subtabs", value="strategy",
                                     className="settings-subtabs", children=[
                                         dcc.Tab(label="Strategy", value="strategy",
                                                 className="stab", selected_className="stab-sel"),
                                         dcc.Tab(label="Account", value="account",
                                                 className="stab", selected_className="stab-sel"),
                                     ]),
                        ]),
                        html.Div(id="settings-strategy-subpane", children=[
                            html.Div(className="editor-row", children=[
                                html.Div("כתוב def init(self) ו-def next(self). "
                                         "זמינים: self.vwap (מתאפס כל יום), self.position_size, "
                                         "sma / ema / rsi / crossover.", className="editor-hint"),
                                html.Div(className="editor-controls", children=[
                                    # ספריית האסטרטגיות (רשימת שמורות + Save/Delete) - כפתור
                                    # רגיל בזרימה רגילה עם תפריט נפתח מתחתיו (position:relative
                                    # על strategy-lib-wrap), לא אלמנט צף הממוקם ב-JS מעל
                                    # כותרת-לשונית כמו קודם: עכשיו זה סתם תוכן בתוך תת-הלשונית
                                    # "Strategy", לא צריך יותר את הטריק הזה.
                                    html.Div(className="strategy-lib-wrap", children=[
                                        html.Button([
                                            html.Span("Strategy library", className="strategy-lib-btn-label"),
                                            html.Span("▾", className="strategy-lib-caret"),
                                        ], id="strategy-lib-arrow", className="strategy-lib-btn",
                                            title="Strategy library"),
                                        html.Div(id="strategy-lib-menu", className="strategy-lib-menu",
                                                 style={"display": "none"}),
                                    ]),
                                    html.Button("▶  Add to chart", id="run-btn", n_clicks=0,
                                                className="run-btn",
                                                title="בקטסט על כל ההיסטוריה"),
                                ]),
                            ]),
                            dcc.Textarea(id="code-input", value=DEFAULT_CODE, className="code-area",
                                         spellCheck=False),
                            html.Div(id="run-error", className="run-error"),
                            html.Div(id="run-inputs-warning2", className="run-inputs-warning", style={"display": "none"}),
                            html.Div(id="run-inputs-banner2", className="run-inputs-banner", style={"display": "none"}),
                        ]),
                        html.Div(id="settings-account-subpane", style={"display": "none"}, children=[
                            html.Div(className="settings-hint",
                                     children="הגדרות חשבון וביצוע — משפיעות על חישוב הבקטסט "
                                              "(PnL, סליפג' ועמלות) בלחיצה הבאה על Add to chart."),
                            html.Div(className="settings-grid", children=[
                                html.Div(className="settings-field", children=[
                                    html.Span("Account Value", className="ctl-label"),
                                    dcc.Input(id="account-value-input", type="number", value=100000,
                                              min=1000, className="num-input tiny", debounce=True),
                                ]),
                                html.Div(className="settings-field", children=[
                                    html.Span("Contracts per trade", className="ctl-label"),
                                    dcc.Input(id="contracts-input", type="number", value=1, min=1,
                                              step=1, className="num-input tiny", debounce=True),
                                ]),
                                html.Div(className="settings-field", children=[
                                    html.Span("Contract multiplier", className="ctl-label"),
                                    dcc.Input(id="multiplier-input", type="number", value=2, min=0,
                                              step=0.01, className="num-input tiny", debounce=True),
                                ]),
                                html.Div(className="settings-field", children=[
                                    html.Span("Slippage (ticks)", className="ctl-label"),
                                    dcc.Input(id="slippage-input", type="number", value=2, min=0,
                                              step=1, className="num-input tiny", debounce=True),
                                ]),
                                html.Div(className="settings-field", children=[
                                    html.Span("Commission / contract", className="ctl-label"),
                                    dcc.Input(id="settings-commission-input", type="number", value=1.0,
                                              min=0, step=0.01, className="num-input tiny", debounce=True),
                                ]),
                                html.Div(className="settings-field", children=[
                                    html.Span("Order type", className="ctl-label"),
                                    dcc.Dropdown(id="order-type-input", className="settings-dropdown",
                                                 options=[{"label": "Market", "value": "Market"},
                                                          {"label": "Limit", "value": "Limit"}],
                                                 value="Market", clearable=False, searchable=False),
                                ]),
                            ]),
                            # "Strategy Inputs" - שדות שזוהו אוטומטית מ-"# input" בקוד ה-Pine
                            # Editor (ראו strategy.parse_strategy_inputs/_strategy_inputs_section).
                            # מתעדכן בכל שינוי בקוד (Input("code-input","value") למטה); הערכים
                            # שהמשתמש עורך כאן נקראים ב-run_or_switch דרך pattern-matching
                            # State ומשפיעים בפועל רק על שמות מוכרים (RECOGNIZED_STRATEGY_INPUTS) -
                            # שאר השדות מוצגים לשקיפות בלבד, בלי אפקט על המנוע המהיר עדיין.
                            html.Div(className="settings-section-title", children="Strategy Inputs"),
                            html.Div(id="strategy-inputs-container",
                                     children=_strategy_inputs_section(DEFAULT_CODE)),
                        ]),
                    ]),
                ]),
            ]),
        ]),

        # מודל "שם אסטרטגיה" - נפתח מ-"Save current strategy"/"Save as new strategy"
        # בתפריט ספריית האסטרטגיות (ראו strategy-lib-menu למעלה). מבנה זהה בכוונה
        # ל-goto-modal-overlay (overlay קבוע + תיבה, נפתח/נסגר ע"י class "open"),
        # רק עם שדה טקסט יחיד במקום תאריך/טווח.
        html.Div(id="strategy-save-modal-overlay", className="strategy-save-modal-overlay", children=[
            html.Div(className="strategy-save-modal", children=[
                html.Div(className="strategy-save-modal-header", children=[
                    html.Span("Save strategy", className="strategy-save-modal-title"),
                    html.Button("✕", id="strategy-save-close", className="strategy-save-modal-close"),
                ]),
                dcc.Input(id="strategy-save-name-input", type="text", placeholder="Strategy name",
                          maxLength=80, className="strategy-save-name-input"),
                html.Div(className="strategy-save-modal-footer", children=[
                    html.Button("Cancel", id="strategy-save-cancel", className="goto-cancel-btn"),
                    html.Button("Save", id="strategy-save-confirm", className="goto-submit-btn"),
                ]),
            ]),
        ]),
    ])


app = Dash(
    __name__,
    title="Strategy Dashboard",
    external_scripts=[
        # גרסה מוצמדת בכוונה: גרסה צפה עלולה לקפוץ ל-major חדש ולשבור את ה-API.
        "https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"
    ],
)
app.layout = build_layout()


# ---------------------------------------------------------------- סרגל עליון
@callback(
    Output("tf-store", "data"),
    Output({"type": "tf-btn", "tf": ALL}, "className"),
    Input({"type": "tf-btn", "tf": ALL}, "n_clicks"),
    State("tf-store", "data"),
    prevent_initial_call=True,
)
def pick_timeframe(_clicks, current):
    trigger = callback_context.triggered_id
    tf = trigger["tf"] if trigger else current
    return tf, ["tf-btn active" if t == tf else "tf-btn" for t in TIMEFRAME_ORDER]


@callback(
    Output("chart-store", "data"),
    Output("status", "children"),
    Output("status", "className"),
    Input("symbol-input", "value"),
    Input("tf-store", "data"),
)
def load_chart(symbol, timeframe):
    """שאיבה מ-IB בכל שינוי סימבול או טיים-פריים, וציור מחדש."""
    symbol = (symbol or "").strip().upper()
    if not symbol:
        return no_update, "הזן סימבול", "status error"
    try:
        df = load_ohlcv_preferring_1m_cache(symbol, timeframe, days=INITIAL_DAYS[timeframe], extended_hours=True)
    except DataError as exc:
        return no_update, str(exc), "status error"

    _FRAMES[(symbol, timeframe)] = df
    _RESULTS.pop("last", None)
    live.subscribe(symbol, timeframe)  # מעביר את מנוי ה-streaming לסימבול/טיים-פריים החדשים
    years = (df.index.max() - df.index.min()).days / 365.25
    status = (f"{len(df):,} bars · {df.index.min():%b %d, %Y} → {df.index.max():%b %d, %Y} "
              f"({years:.1f}y)")
    return build_payload(df, symbol, timeframe), status, "status"


@callback(
    Output("live-store", "data"),
    Input("live-interval", "n_intervals"),
    State("symbol-input", "value"),
    State("tf-store", "data"),
    prevent_initial_call=True,
)
def push_live_update(_n, symbol, timeframe):
    """טיק תקופתי (כל 200 מ"ש, ראו LIVE_INTERVAL_MS): קורא את הנר הפתוח מהזיכרון
    של dashboard/live.py — לא נוגע ב-IB בכלל, reqHistoricalData(keepUpToDate=True)
    כבר רץ ברקע ומעדכן את _bar בכל פעם ש-IB דוחף עדכון לבר האחרון (ראו live.py:
    on_bar_update). לכן אפשר לקרוא לזה בלי שום עלות."""
    symbol = (symbol or "").strip().upper()
    if not symbol or (symbol, timeframe) not in _FRAMES:
        return no_update
    bar = live.get_live_bar(symbol, timeframe)
    payload = build_live_bar_payload(bar, symbol, timeframe) if bar else {
        "symbol": symbol, "timeframe": timeframe, "candles": [], "volume": []
    }
    # הטיימר מוצג רק כשהשוק "חי" בפועל (טיק אמיתי הגיע לאחרונה - ראו
    # live.is_market_live) - לא לפי חישוב שעון-לוח קבוע כמו קודם, שהראה ספירה
    # גם כששוק סגור/TWS מנותק ואין שום טיק בפועל. marketOpen=False אומר ל-JS
    # (assets/chart.js: updateLive) להסתיר את הטיימר לגמרי; חוזר אוטומטית
    # ברגע שטיק חדש מגיע (marketOpen שוב True בקריאה הבאה).
    market_live = live.is_market_live(symbol, timeframe)
    payload["marketOpen"] = market_live
    if market_live:
        payload["secondsToClose"] = live.seconds_to_close(timeframe)
    if bar:
        print(f"Sending live bar to chart: close={bar['close']}", flush=True)
        print(f"Sending to chart: close={bar['close']}", flush=True)
    return payload


def _lod_window_payload(symbol: str, tier: str, center_epoch: int, span: float, seq) -> dict:
    """מדרג-פירוט (LOD): assets/chart.js קורא לזה (דרך /api/lod, לא Dash callback -
    ראו למטה) בכל שינוי זום/גלילה עם הרזולוציה (tier) שמתאימה לרוחב הטווח הנראה
    כרגע ומרכז (center) - לא כל ההיסטוריה בבת אחת, רק חלון סביב מה שבאמת נראה
    על המסך (עם רווח נוסף לגלילה קלה). ככה שום פעולה לא דוחפת מיליוני נרות
    לדפדפן: מזוגם רחוק => tier גס (למשל 1d) עם מעט נקודות; מתקרבים => tier
    עדין (עד 1m) אבל רק לחלון הזמן הצר שבתצוגה.
    """
    center = from_display_epoch(center_epoch)
    # buffer גדול מהטווח הנראה עצמו (לא רק 1.5x) - כדי שגלילה רציפה באותו כיוון
    # תמשיך לקבל דאטה שכבר טעון בלי לבקש שוב על כל תזוזה קטנה. זו הסיבה
    # שגלילה "הרגישה תקועה" - כל תזוזה קטנה מעבר לחיץ הצר הקודם דרשה סבב חדש.
    buffer = pd.Timedelta(seconds=span * 3)
    from_ts = center - buffer
    end_dt = center + buffer
    print(f"[lod] request symbol={symbol} tier={tier} seq={seq} "
          f"center_epoch={center_epoch} center={center} span={span}s "
          f"from_ts={from_ts} end_dt={end_dt}", flush=True)
    # בלי ההגבלה הזו, כל בקשה סביב "עכשיו" (הנפוצה ביותר) הייתה מבקשת עד לתוך
    # העתיד - ו-fetch_ohlcv (need_tail: anchor > cached_max) היה מפרש את זה
    # כ"תמיד חסר נתונים חדשים", מתחבר בפועל ל-IB בכל בקשת LOD במקום לענות
    # ישירות מהקאש. אין דאטה מעבר לרגע האמיתי בכל מקרה.
    now = pd.Timestamp.now()
    if end_dt > now:
        end_dt = now

    empty_payload = {"symbol": symbol, "tier": tier, "seq": seq, "candles": [], "volume": []}

    # קודם מנסים לדגום מתוך קאש ה-1m הקיים (מהיר, בלי לגעת ב-IB בכלל) - חשוב
    # במיוחד לחוזים עתידיים שבהם רק קאש ה-1m עמוק (ראו load_lod_window_from_1m_cache).
    # רק אם אין שם כלום לחלון הזה נופלים חזרה לשאיבה הטבעית של ה-tier עצמו.
    df = load_lod_window_from_1m_cache(symbol, tier, use_rth=False, from_ts=from_ts, to_ts=end_dt)
    print(f"[lod]   1m-cache-resample -> {'MISS' if df is None or df.empty else f'{len(df)} rows'}", flush=True)
    if df is None or df.empty:
        days = max(1, int((buffer * 2).total_seconds() // 86400) + 1)
        try:
            df = load_ohlcv(symbol, tier, days=days, end_date=end_dt, extended_hours=True)
            print(f"[lod]   native load_ohlcv(days={days}) -> {len(df)} rows", flush=True)
        except DataError as exc:
            print(f"[lod]   native load_ohlcv failed: {exc}", flush=True)
            return empty_payload
    if df is None or df.empty:
        print("[lod]   -> EMPTY payload returned", flush=True)
        return empty_payload
    print(f"[lod]   -> returning {len(df)} rows, {df.index.min()} -> {df.index.max()}", flush=True)

    # build_history_chunk_payload שם את הטיים-פריים במפתח "timeframe" - assets/chart.js
    # קורא כאן "tier" (זו לא בהכרח currentTimeframe הרשמי, ראו applyLodWindow), אז
    # מוסיפים אותו במפורש בנוסף.
    payload = build_history_chunk_payload(df, symbol, tier)
    payload["tier"] = tier
    payload["seq"] = seq
    return payload


@app.server.route("/api/lod")
def api_lod():
    """נתיב Flask ישיר (לא Dash callback) לבקשות LOD - עוקף את מנגנון ה-callback
    של Dash (Store, כפתור מוסתר, סבב serialization של כל עץ ה-state) בשביל הנתיב
    החם ביותר באפליקציה: כל תזוזת עכבר/גלגלת. assets/chart.js קורא לזה ישירות
    עם fetch() - סבב הלוך-חזור קצר משמעותית מלחיצה על כפתור מוסתר + Store.
    """
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper()
    tier = args.get("tier")
    # int(...): args.get מחזיר תמיד מחרוזת (זה query string) - assets/chart.js
    # משווה payload.seq !== lodRequestSeq בהשוואה מחמירה (===), ומספר לעולם לא
    # שווה למחרוזת שלו ב-JS. בלי ההמרה כאן כל תשובת LOD הייתה נפסלת בשקט כ"מיושנת"
    # (seq לא תואם), גם כשהיא בדיוק העדכנית ביותר - זה בדיוק מה שגרם לגלילה אחורה
    # להיראות "שבורה לגמרי" אחרי המעבר מ-Dash Store (ששמר את הטיפוס המספרי) ל-fetch().
    try:
        seq = int(args.get("seq"))
    except (TypeError, ValueError):
        seq = args.get("seq")
    empty = {"symbol": symbol, "tier": tier, "seq": seq, "candles": [], "volume": []}
    try:
        center_epoch = int(args.get("center"))
        span = float(args.get("span"))
    except (TypeError, ValueError):
        return flask.jsonify(empty)
    if not symbol or not tier:
        return flask.jsonify(empty)
    return flask.jsonify(_lod_window_payload(symbol, tier, center_epoch, span, seq))


@app.server.route("/api/markers")
def api_markers():
    """נתיב Flask ישיר (כמו /api/lod) לסימוני-עסקאות: assets/chart.js קורא לזה
    בכל שינוי טווח נראה בגרף (requestMarkersWindow), ומקבל רק את העסקאות שחופפות
    לחלון הזה - לא את כל 156K+ העסקאות של "Full backtest" בבת אחת. כל 156K+
    העסקאות עצמן נשארות בזיכרון השרת (_RESULTS["last"]) לכל אורך החיים של
    התוצאה; כאן רק מסננים תת-קבוצה קטנה בכל בקשה.
    """
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper()
    timeframe = args.get("timeframe") or ""
    try:
        seq = int(args.get("seq"))
    except (TypeError, ValueError):
        seq = args.get("seq")
    empty = {"symbol": symbol, "timeframe": timeframe, "seq": seq, "markers": [], "note": ""}

    saved = _RESULTS.get("last")
    if not saved:
        return flask.jsonify(empty)
    stats, _cash, saved_symbol, saved_timeframe = saved
    # תוצאה של סימבול/טיים-פריים אחר (המשתמש החליף בינתיים) - לא רלוונטית לגרף הנוכחי.
    if symbol != saved_symbol or timeframe != saved_timeframe:
        return flask.jsonify(empty)

    try:
        from_epoch = int(args.get("from"))
        to_epoch = int(args.get("to"))
    except (TypeError, ValueError):
        return flask.jsonify(empty)

    trades = stats["_trades"]
    if trades.empty:
        return flask.jsonify(empty)

    from_ts = from_display_epoch(from_epoch)
    to_ts = from_display_epoch(to_epoch)
    # חפיפה עם החלון הנראה, לא רק כניסה/יציאה שלמות בתוכו - עסקה שנפתחה לפני
    # הגלילה הנוכחית ועוד לא נסגרה (או להפך) עדיין צריכה להופיע.
    in_view = trades[(trades["EntryTime"] <= to_ts) & (trades["ExitTime"] >= from_ts)]

    note = ""
    if len(in_view) > MAX_VISIBLE_MARKER_TRADES:
        total_in_view = len(in_view)
        idx = _evenly_sampled_indices(total_in_view, MAX_VISIBLE_MARKER_TRADES)
        in_view = in_view.iloc[idx]
        note = (f"Showing {len(in_view):,} of {total_in_view:,} trades in this view "
                "- zoom in for more detail")

    markers = to_markers(in_view, _epoch) if len(in_view) else []
    return flask.jsonify({"symbol": symbol, "timeframe": timeframe, "seq": seq,
                          "markers": markers, "note": note})


# מדידת-זמן זמנית לאבחון "VWAP מגיע מאוחר בגלילה" - before/after_request גנרי
# (לא נוגע בגוף api_vwap בכלל, אז מכסה גם את כל נתיבי ה-return המוקדמים שלו)
# כדי לראות בלוג השרת כמה זמן כל בקשה *בפועל* לוקחת תחת שימוש אמיתי (גלילה
# רציפה), לא רק תחת curl בודד. אפשר להסיר אחרי שהבעיה תיסגר.
@app.server.before_request
def _vwap_timing_start():
    if flask.request.path == "/api/vwap":
        flask.g._vwap_t0 = time.perf_counter()


@app.server.after_request
def _vwap_timing_end(response):
    if flask.request.path == "/api/vwap" and hasattr(flask.g, "_vwap_t0"):
        dt_ms = (time.perf_counter() - flask.g._vwap_t0) * 1000
        print(f"[vwap-timing] {dt_ms:.0f}ms from={flask.request.args.get('from')} "
              f"to={flask.request.args.get('to')} anchor={flask.request.args.get('anchor')} "
              f"seq={flask.request.args.get('seq')}", flush=True)
    return response


@app.server.route("/api/vwap")
def api_vwap():
    """נתיב Flask ישיר (כמו /api/markers) לאינדיקטור VWAP -
    תצוגה בלבד, לא נוגע בשום אסטרטגיה/בקטסט. מחשב תמיד על *כל* ההיסטוריה
    (load_full_history) כדי שהעוגן (גם Week/Month/Quarter/Year/Decade/Century)
    יהיה נכון גם כשהחלון-הנראה הוא רק חלק קטן מהעוגן - בלי תלות באיזה טווח כבר
    טעון בדפדפן (ראו vwap.compute_vwap) - ורק אז חותך למה שחופף לטווח הנראה
    הנוכחי, בדיוק כמו /api/markers."""
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper()
    empty = {"symbol": symbol, "points": [], "mults": []}
    if not symbol:
        return flask.jsonify(empty)
    try:
        from_epoch = int(args.get("from"))
        to_epoch = int(args.get("to"))
    except (TypeError, ValueError):
        return flask.jsonify(empty)

    anchor = args.get("anchor") or "Session"
    source = args.get("source") or "hlc3"
    band_mode = args.get("band_mode") or "Standard Deviation"
    vwap_tf = args.get("vwap_tf") or "chart"
    try:
        mults = [float(m) for m in (args.get("mults") or "1,2").split(",") if m]
    except ValueError:
        mults = [1.0, 2.0]
    if anchor not in vwap.ANCHORS or source not in vwap.SOURCES or band_mode not in vwap.BAND_MODES:
        return flask.jsonify(empty)

    try:
        df = load_full_history(symbol, "1m", extended_hours=True)
    except DataError:
        return flask.jsonify(empty)
    if df is None or df.empty:
        return flask.jsonify(empty)

    cache_key = (symbol, anchor, source, band_mode, tuple(mults), vwap_tf, len(df), df.index[-1])
    with _VWAP_CACHE_LOCK:
        cached_result = _VWAP_FULL_CACHE.get(cache_key)
        if cached_result is not None:
            result = cached_result
        else:
            result = vwap.compute_vwap(df, anchor=anchor, source=source, band_mode=band_mode,
                                        multipliers=tuple(mults), timeframe=vwap_tf)
            _VWAP_FULL_CACHE.clear()  # רק תוצאה אחת בכל רגע - הגדרות ישנות/df ישן ממילא לא רלוונטיים יותר
            _VWAP_FULL_CACHE[cache_key] = result
    if result is None or result.empty:
        return flask.jsonify(empty)

    from_ts = from_display_epoch(from_epoch)
    to_ts = from_display_epoch(to_epoch)
    window = result[(result.index >= from_ts) & (result.index <= to_ts)]
    if window.empty:
        return flask.jsonify(empty)

    from .data import to_display_naive  # ייבוא מאוחר - אותה סיבה בדיוק כמו ב-/api/overnight_levels
    epoch_list = to_display_naive(window.index).astype("datetime64[s]").astype("int64").tolist()
    # window.iloc[i]/row.get(...) בלולאת-Python על כל שורה היה שני צוואר-הבקבוק
    # (אחרי המטמון על compute_vwap): .iloc per-row בונה אובייקט Series חדש בכל
    # קריאה - יקר, ומחזיק את ה-GIL לאורך כל הלולאה (בניגוד לפעולות פנימיות של
    # numpy/pandas שמשחררות אותו) - בדיוק זה מה שגרם לבקשות VWAP "להיתקע" מאחורי
    # ה-live-interval callback (200 מ"ש) גם אחרי threaded=True. שליפת מערכי-numpy
    # *פעם אחת* לפני הלולאה והחזקת תשומות הלולאה כמה שיותר C-level פותרת את זה -
    # בלי לגעת בערכים/בנוסחה עצמה (vwap.py לא נוגע).
    vwap_arr = window["vwap"].to_numpy()
    group_list = window["group"].astype(str).tolist()
    band_arrs = [(window.get(f"upper_{m}"), window.get(f"lower_{m}")) for m in mults]
    band_arrs = [(u.to_numpy() if u is not None else None, l.to_numpy() if l is not None else None)
                 for u, l in band_arrs]

    points = []
    for i in range(len(window)):
        vwap_val = vwap_arr[i]
        if pd.isna(vwap_val):
            continue
        p = {"t": int(epoch_list[i]), "v": float(vwap_val), "g": group_list[i]}
        # מפתחות-JSON לפי *מיקום* הרצועה (u0/l0/u1/l1/...), לא לפי ערך-המכפיל
        # עצמו (u{m}) - ב-JS אין float אמיתי (1.0 === 1, "" + 1.0 === "1"),
        # אז מפתח לפי f"u{m}" (Python: "u1.0") לעולם לא תואם לצד הלקוח ("u1").
        # mults (הרשימה שמוחזרת) כבר נותנת את ה-value-אמיתי per position.
        for bi, (u_arr, l_arr) in enumerate(band_arrs):
            u = u_arr[i] if u_arr is not None else None
            l = l_arr[i] if l_arr is not None else None
            p[f"u{bi}"] = None if u is None or pd.isna(u) else float(u)
            p[f"l{bi}"] = None if l is None or pd.isna(l) else float(l)
        points.append(p)
    return flask.jsonify({"symbol": symbol, "points": points, "mults": mults})


@app.server.route("/api/overnight_levels")
def api_overnight_levels():
    """נתיב Flask ישיר (כמו /api/lod, /api/markers) לאינדיקטור-התצוגה "Overnight
    VA Levels" (assets/indicators.js) - תצוגה בלבד, לא מריץ שום אסטרטגיה ולא
    שולח שום הזמנה. ה-POC/VAH/VAL מחושבים ב-Python (strategy.py:
    compute_daily_overnight_value_areas - פונקציה נפרדת, לא נוגעת
    ב-run_overnight_val_reversion_backtest) ולא בצד-הלקוח, כי גבולות ה-RTH
    (09:30/16:00 ET) הם מושג בשעון ניו-יורק, ואילו candle.time בגרף הוא
    "UTC מזויף" של שעון ישראל (ראו data.py: DISPLAY_TZ) - שחזור נכון של
    הגבולות האלה מתוך epoch-התצוגה ב-JS היה דורש להפוך שתי המרות-אזור-זמן
    תלויות-שעון-קיץ נפרדות (ישראל ו-ארה"ב, עם תאריכי-מעבר שונים), בדיוק סוג
    הבאג העדין שהפרויקט הזה נזהר ממנו לאורך כל המחקר שקדם לאינדיקטור הזה.
    קורא תמיד להיסטוריית ה-1m המלאה (load_full_history) - בדיוק כמו
    שהאסטרטגיה עצמה תמיד רצה על 1m מלא, בלי קשר לטיים-פריים המוצג בגרף.
    """
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper()
    empty = {"symbol": symbol, "levels": []}
    if not symbol:
        return flask.jsonify(empty)
    try:
        df = load_full_history(symbol, "1m", extended_hours=True)
    except DataError:
        return flask.jsonify(empty)
    if df is None or df.empty:
        return flask.jsonify(empty)

    levels = compute_daily_overnight_value_areas(df)
    if levels.empty:
        return flask.jsonify(empty)

    from .data import to_display_naive  # ייבוא מאוחר - אותה סיבה בדיוק כמו _epoch למטה
    open_epoch = to_display_naive(pd.DatetimeIndex(levels["rth_open_time"])) \
        .astype("datetime64[s]").astype("int64").to_numpy()
    close_epoch = to_display_naive(pd.DatetimeIndex(levels["rth_close_time"])) \
        .astype("datetime64[s]").astype("int64").to_numpy()

    poc_arr = levels["poc"].to_numpy()
    val_arr = levels["val"].to_numpy()
    vah_arr = levels["vah"].to_numpy()
    rows = [
        {"poc": float(poc_arr[i]), "val": float(val_arr[i]), "vah": float(vah_arr[i]),
         "rth_open_epoch": int(open_epoch[i]), "rth_close_epoch": int(close_epoch[i])}
        for i in range(len(levels))
    ]
    return flask.jsonify({"symbol": symbol, "levels": rows})


@app.server.route("/api/bbr")
def api_bbr():
    """נתיב Flask ישיר (כמו /api/vwap, /api/cup_handle) לאינדיקטור-התצוגה "BB RSI Reversal"
    (assets/indicators.js, DEFS.bbr) - תצוגה בלבד: לא מריץ שום אסטרטגיה ולא שולח שום הזמנה.
    כל החישוב (בולינגר 3-סיגמא עם stdev אוכלוסייה כמו TradingView, RSI/ATR של Wilder עם
    זריעת-SMA כמו ta.rma, וכללי הסיגנל) הוא ב-dashboard/bbr.py - אותו מודול שמחקר
    research/bbr_after_entry_study.py קורא, כך שמה שמצויר כאן הוא בדיוק מה שנמדד שם.

    רק 1m (המושג "בר 1-דקה" הוא חלק מההגדרה). קורא את קאש ה-1m המשותף בזיכרון (_load_cache,
    בלי .copy() כמו ש-load_full_history עושה) וחותך חלון + WARMUP_BARS לפניו כדי שהחלקת-Wilder
    תתכנס. הקאש מכיל ברים *סגורים* בלבד (live.py מתמיד רק ברים שנסגרו), ולכן אין סיגנל
    "repaint" על הבר שעדיין נבנה.

    תשובה: lines = [[t, sma, upper3, lower3], ...] (t = epoch "UTC מזויף" של שעון ישראל, כמו
    שאר ה-API), signals = [t, ...] של ברי-היפוך שעוברים את כל שלושת התנאים.
    """
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper()
    timeframe = args.get("timeframe") or "1m"
    empty = {"symbol": symbol, "timeframe": timeframe, "lines": [], "signals": []}
    if not symbol or timeframe != "1m":
        return flask.jsonify(empty)

    def _f(name, default):
        try:
            return float(args.get(name, default))
        except (TypeError, ValueError):
            return default

    near_atr = _f("near_atr", bbr.DEFAULT_NEAR_ATR)
    near_lookback = max(1, min(21, int(_f("near_lookback", bbr.DEFAULT_NEAR_LOOKBACK))))
    body_frac = _f("body_frac", bbr.DEFAULT_BODY_FRAC)
    rsi_level = _f("rsi_level", bbr.DEFAULT_RSI_LEVEL)
    rsi_window = 0 if (args.get("rsi_bar_only") or "0") in ("1", "true", "True") else bbr.DEFAULT_RSI_WINDOW
    # PRIOR_DROP (אופציונלי, כבוי כברירת מחדל): רק כש-drop_on=1 מועבר DROP_BARS>0 ל-bbr.compute_all.
    drop_on = (args.get("drop_on") or "0") in ("1", "true", "True")
    drop_bars = max(2, min(20, int(_f("drop_bars", 20)))) if drop_on else 0
    drop_atr = _f("drop_atr", bbr.DEFAULT_DROP_ATR)
    try:
        from_epoch = int(args.get("from"))
        to_epoch = int(args.get("to"))
    except (TypeError, ValueError):
        return flask.jsonify(empty)

    from ib_data import _load_cache  # ייבוא מאוחר - אותה סיבה כמו ב-/api/overnight_levels
    from .data import to_display_naive
    df = _load_cache(symbol, "1m", use_rth=False)
    if df is None or df.empty:
        return flask.jsonify(empty)

    from_ts = from_display_epoch(from_epoch)
    to_ts = from_display_epoch(to_epoch)
    start_pos = max(0, int(df.index.searchsorted(from_ts)) - bbr.WARMUP_BARS)
    end_pos = int(df.index.searchsorted(to_ts, side="right"))
    chunk = df.iloc[start_pos:end_pos]
    if len(chunk) < bbr.BB_LEN + 5:
        return flask.jsonify(empty)

    ind, masks = bbr.compute_all(chunk, near_atr=near_atr, body_frac=body_frac,
                                 rsi_level=rsi_level, rsi_window=rsi_window,
                                 drop_bars=drop_bars, drop_atr=drop_atr, near_lookback=near_lookback)
    in_win = chunk.index >= from_ts
    show = in_win & ind["sma"].notna().to_numpy()
    if not show.any():
        return flask.jsonify(empty)
    disp = to_display_naive(chunk.index)
    epochs = disp.to_numpy().astype("datetime64[s]").astype("int64")
    lines = [[int(t), round(float(s), 4), round(float(u), 4), round(float(l), 4)]
             for t, s, u, l in zip(epochs[show], ind["sma"].to_numpy()[show],
                                   ind["upper"].to_numpy()[show], ind["lower"].to_numpy()[show])]
    sig = masks["signal"] & in_win
    signals = [int(t) for t in epochs[sig]]
    return flask.jsonify({"symbol": symbol, "timeframe": timeframe, "lines": lines, "signals": signals})


@app.server.route("/api/cup_handle")
def api_cup_handle():
    """נתיב Flask ישיר (כמו /api/vwap, /api/overnight_levels) לאינדיקטור-התצוגה
    "Cup & Handle" (assets/indicators.js, DEFS.cuphandle) - תצוגה בלבד, לא מריץ
    שום אסטרטגיה ולא שולח שום הזמנה. הזיהוי עצמו (dashboard/cup_handle.py,
    detect_cup_handle) הוא הפונקציה המשותפת היחידה שגם research/cup_handle_detect.py
    (המחקר הסטטיסטי על ה-FROZEN snapshot) קורא לה - כך שהתבניות שמצוירות כאן
    הן בדיוק מה שהמחקר מדווח עליו, לא מימוש שני שעלול להתבדר.

    בניגוד ל-Overnight VA Levels (שתמיד רץ על 1m מלא בלי קשר לגרף) - כאן התבניות
    תלויות ב-timeframe עצמו (לכל טיים-פריים יש swings/תבניות נפרדות משלו, בדיוק
    כמו שהמשימה דרשה: "Each timeframe has its own swings and its own patterns"),
    אז ה-resample קורה כאן (resample_ohlcv, אותה פונקציה שה-candles של הגרף עצמם
    עוברים בה) לפי ה-timeframe שהבקשה מציינת, ולא על 1m קבוע.

    V3 SETTINGS (dashboard/cup_handle.py's detect_cup_handle): detection_version
    ("v3"/"v2"), ma20_support (0/1), handle_depth_max, rim_min/rim_max, cup_min_atr -
    כל חמשתם מגיעים מה-query string (assets/indicators.js: requestCupHandleWindow,
    שקורא אותם מ-cupHandleSettings החי, בדיוק כמו ש-VWAP שולח את vwapSettings).
    ברירות-המחדל כאן זהות לברירות-המחדל של detect_cup_handle עצמו - קריאה בלי
    הפרמטרים האלה (למשל כל קורא ישן) מתנהגת זהה לקודם.
    """
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper()
    timeframe = args.get("timeframe") or "1m"
    detection_version = args.get("detection_version") or cup_handle.DETECTION_VERSION_DEFAULT
    ma20_support = (args.get("ma20_support") or "0") in ("1", "true", "True")
    try:
        handle_depth_max = float(args.get("handle_depth_max", cup_handle.HANDLE_DEPTH_MAX_V3_DEFAULT))
    except (TypeError, ValueError):
        handle_depth_max = cup_handle.HANDLE_DEPTH_MAX_V3_DEFAULT
    try:
        rim_min = float(args.get("rim_min", cup_handle.RIM_RANGE_V3_DEFAULT[0]))
        rim_max = float(args.get("rim_max", cup_handle.RIM_RANGE_V3_DEFAULT[1]))
    except (TypeError, ValueError):
        rim_min, rim_max = cup_handle.RIM_RANGE_V3_DEFAULT
    try:
        cup_min_atr = float(args.get("cup_min_atr", cup_handle.CUP_MIN_ATR_V3_DEFAULT))
    except (TypeError, ValueError):
        cup_min_atr = cup_handle.CUP_MIN_ATR_V3_DEFAULT

    def _optional_float(name, default):
        # "" (שדה ריק בדיאלוג - ch-in-cupmaxbars/cupmaxatr/handlemaxsingledrop) => None = כבוי,
        # בדיוק כמו ברירת-המחדל של cup_handle.py עצמו (CUP_MAX_BARS_V3_DEFAULT=None וכו').
        raw = args.get(name)
        if raw is None or raw == "":
            return default
        try:
            return float(raw)
        except (TypeError, ValueError):
            return default

    cup_max_bars = _optional_float("cup_max_bars", cup_handle.CUP_MAX_BARS_V3_DEFAULT)
    cup_max_atr = _optional_float("cup_max_atr", cup_handle.CUP_MAX_ATR_V3_DEFAULT)
    handle_max_single_drop = _optional_float("handle_max_single_drop",
                                              cup_handle.HANDLE_MAX_SINGLE_DROP_V3_DEFAULT)
    try:
        handle_min_frac = float(args.get("handle_min_frac", cup_handle.HANDLE_MIN_FRAC_V3_DEFAULT))
    except (TypeError, ValueError):
        handle_min_frac = cup_handle.HANDLE_MIN_FRAC_V3_DEFAULT
    try:
        handle_min_red_bars = int(float(args.get("handle_min_red_bars",
                                                   cup_handle.HANDLE_MIN_RED_BARS_V3_DEFAULT)))
    except (TypeError, ValueError):
        handle_min_red_bars = cup_handle.HANDLE_MIN_RED_BARS_V3_DEFAULT
    try:
        handle_max_frac = float(args.get("handle_max_frac", cup_handle.HANDLE_MAX_FRAC_V3_DEFAULT))
    except (TypeError, ValueError):
        handle_max_frac = cup_handle.HANDLE_MAX_FRAC_V3_DEFAULT
    handle_max_bars = _optional_float("handle_max_bars", cup_handle.HANDLE_MAX_BARS_V3_DEFAULT)
    quiet_before_breakout = (args.get("quiet_before_breakout",
                                       "1" if cup_handle.QUIET_BEFORE_BREAKOUT_DEFAULT else "0")
                              in ("1", "true", "True"))
    try:
        quiet_frac = float(args.get("quiet_frac", cup_handle.QUIET_FRAC_V3_DEFAULT))
    except (TypeError, ValueError):
        quiet_frac = cup_handle.QUIET_FRAC_V3_DEFAULT
    handle_converge = (args.get("handle_converge", "1" if cup_handle.HANDLE_CONVERGE_DEFAULT else "0")
                        in ("1", "true", "True"))
    handle_low_early = (args.get("handle_low_early", "1" if cup_handle.HANDLE_LOW_EARLY_DEFAULT else "0")
                         in ("1", "true", "True"))

    empty = {"symbol": symbol, "timeframe": timeframe, "patterns": []}
    if not symbol:
        return flask.jsonify(empty)
    try:
        from_epoch = int(args.get("from"))
        to_epoch = int(args.get("to"))
    except (TypeError, ValueError):
        return flask.jsonify(empty)

    try:
        df1m = load_full_history(symbol, "1m", extended_hours=True)
    except DataError:
        return flask.jsonify(empty)
    if df1m is None or df1m.empty:
        return flask.jsonify(empty)

    from .data import resample_ohlcv, to_display_naive  # ייבוא מאוחר - אותה סיבה כמו _epoch למטה
    bars = df1m if timeframe == "1m" else resample_ohlcv(df1m, timeframe)
    if bars is None or bars.empty:
        return flask.jsonify(empty)

    from_ts = from_display_epoch(from_epoch)
    to_ts = from_display_epoch(to_epoch)

    if detection_version == "v2":
        # v2 נשאר בדיוק כמו קודם - כל ההיסטוריה, מטמון סלוט-יחיד - מהיר מספיק
        # (289 תבניות על כל ה-1m, לא בעיית-ביצועים) ולא נוגעים בהתנהגות שכבר
        # אומתה. רק v3 (למטה) עובר לחיתוך-חלון, ראו ההערה הארוכה ליד
        # _CUP_HANDLE_V3_BUFFER_BEFORE_BARS.
        cache_key = (symbol, timeframe, len(bars), bars.index[-1],
                     detection_version, ma20_support, handle_depth_max, rim_min, rim_max)
        with _CUP_HANDLE_CACHE_LOCK:
            cached_result = _CUP_HANDLE_CACHE.get(cache_key)
            if cached_result is not None:
                patterns = cached_result
            else:
                patterns = cup_handle.detect_cup_handle(bars, detection_version="v2")
                _CUP_HANDLE_CACHE.clear()
                _CUP_HANDLE_CACHE[cache_key] = patterns
    else:
        # v3: חותכים חלון חסום סביב [from_ts, to_ts] + buffer (ראו ההערה למעלה),
        # ומריצים V3 רק עליו - לא על כל ההיסטוריה. positions לפי searchsorted על
        # האינדקס (עולה-מונוטונית, timestamps ET) - תקף גם ל-5m/15m/30m (resample
        # שומר על סדר כרונולוגי).
        start_pos = max(0, int(bars.index.searchsorted(from_ts)) - _CUP_HANDLE_V3_BUFFER_BEFORE_BARS)
        end_pos = min(len(bars),
                      int(bars.index.searchsorted(to_ts, side="right")) + _CUP_HANDLE_V3_BUFFER_AFTER_BARS)
        chunk = bars.iloc[start_pos:end_pos]
        if chunk.empty:
            return flask.jsonify(empty)
        chunk_key = (symbol, timeframe, detection_version, ma20_support, handle_depth_max,
                     rim_min, rim_max, cup_min_atr, cup_max_bars, cup_max_atr,
                     handle_min_frac, handle_min_red_bars, handle_max_single_drop, handle_max_frac,
                     handle_max_bars, quiet_before_breakout, quiet_frac, handle_converge,
                     handle_low_early, chunk.index[0], chunk.index[-1], len(chunk))
        with _CUP_HANDLE_V3_CACHE_LOCK:
            cached_result = _CUP_HANDLE_V3_CACHE.get(chunk_key)
            if cached_result is not None:
                _CUP_HANDLE_V3_CACHE.move_to_end(chunk_key)
                patterns = cached_result
            else:
                patterns = cup_handle.detect_cup_handle(
                    chunk, detection_version="v3", ma20_support=ma20_support,
                    handle_depth_max=handle_depth_max, rim_range=(rim_min, rim_max),
                    cup_min_atr=cup_min_atr, cup_max_bars=cup_max_bars, cup_max_atr=cup_max_atr,
                    handle_min_frac=handle_min_frac, handle_min_red_bars=handle_min_red_bars,
                    handle_max_single_drop=handle_max_single_drop, handle_max_frac=handle_max_frac,
                    handle_max_bars=handle_max_bars, quiet_before_breakout=quiet_before_breakout,
                    quiet_frac=quiet_frac, handle_converge=handle_converge,
                    handle_low_early=handle_low_early)
                _CUP_HANDLE_V3_CACHE[chunk_key] = patterns
                if len(_CUP_HANDLE_V3_CACHE) > _CUP_HANDLE_V3_CACHE_MAX_ENTRIES:
                    _CUP_HANDLE_V3_CACHE.popitem(last=False)
    if not patterns:
        return flask.jsonify(empty)

    in_view = [p for p in patterns if p["a_time"] <= to_ts and p["e_time"] >= from_ts]
    if not in_view:
        return flask.jsonify(empty)

    def pt(p, label):
        ts = to_display_naive(pd.DatetimeIndex([p[f"{label}_time"]]))[0]
        epoch = int(ts.to_datetime64().astype("datetime64[s]").astype("int64"))
        return {"t": epoch, "p": float(p[f"{label}_price"])}

    def epoch_of(ts):
        naive = to_display_naive(pd.DatetimeIndex([ts]))[0]
        return int(naive.to_datetime64().astype("datetime64[s]").astype("int64"))

    def weakness_span(p):
        # None when no qualifying weakness sequence was found (e.g. handle_weakness_mode=False
        # calls, or in principle any caller not using the shared detector's own hard filter).
        if p.get("weakness_start_time") is None or pd.isna(p.get("weakness_start_time")):
            return None
        return {"start_t": epoch_of(p["weakness_start_time"]), "end_t": epoch_of(p["weakness_end_time"])}

    out = [
        {"points": {label: pt(p, label) for label in ("a", "b", "c", "d", "e")},
         "handle_high": float(p["handle_high"]), "weakness": weakness_span(p)}
        for p in in_view
    ]
    return flask.jsonify({"symbol": symbol, "timeframe": timeframe, "patterns": out})


# ------------------------------------------------------ ספריית אסטרטגיות (Pine Editor)
@app.server.route("/api/strategies")
def api_strategies_list():
    """כל האסטרטגיות השמורות (שם/קוד/הגדרות) - assets/strategy_library.js קורא
    לזה בכל פתיחה של תפריט "Strategy library" (Settings ← Strategy)."""
    with _STRATEGIES_LOCK:
        strategies = _load_strategies()
    return flask.jsonify({"strategies": strategies})


@app.server.route("/api/strategies/save", methods=["POST"])
def api_strategies_save():
    """שומר/מחליף אסטרטגיה לפי שם (upsert) - גם "Save current strategy" וגם
    "Save as new strategy" בתפריט קוראים לנתיב הזה; ה-JS שולח את השם שהמשתמש
    הזין בתיבת הטקסט (ראו strategy-save-name-input)."""
    body = flask.request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()
    if not name:
        return flask.jsonify({"ok": False, "error": "שם ריק"}), 400
    entry = {
        "name": name,
        "code": body.get("code") or "",
        "settings": body.get("settings") or {},
    }
    with _STRATEGIES_LOCK:
        strategies = [s for s in _load_strategies() if s.get("name") != name]
        strategies.append(entry)
        strategies.sort(key=lambda s: (s.get("name") or "").lower())
        _save_strategies(strategies)
    return flask.jsonify({"ok": True, "strategies": strategies})


@app.server.route("/api/strategies/delete", methods=["POST"])
def api_strategies_delete():
    """מוחק אסטרטגיה שמורה לפי שם - "Delete strategy" בתפריט."""
    body = flask.request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()
    with _STRATEGIES_LOCK:
        strategies = [s for s in _load_strategies() if s.get("name") != name]
        _save_strategies(strategies)
    return flask.jsonify({"ok": True, "strategies": strategies})


# ---------------------------------------------------------------- פאנל תחתון
@callback(
    Output("panel-open", "data"),
    Output("workspace", "className"),
    Output("panel-toggle", "children"),
    Input("panel-toggle", "n_clicks"),
    State("panel-open", "data"),
    prevent_initial_call=True,
)
def toggle_panel(_n, is_open):
    is_open = not is_open
    return is_open, ("workspace" if is_open else "workspace collapsed"), ("⌄" if is_open else "⌃")


@callback(
    Output("tester-pane", "style"),
    Output("settings-pane", "style"),
    Input("panel-tabs", "value"),
)
def switch_panel_tab(tab):
    show, hide = {"display": "block"}, {"display": "none"}
    return (
        show if tab == "tester" else hide,
        show if tab == "settings" else hide,
    )


@callback(
    Output("settings-strategy-subpane", "style"),
    Output("settings-account-subpane", "style"),
    Input("settings-subtabs", "value"),
)
def switch_settings_subtab(subtab):
    """תת-הלשוניות של Settings - "Strategy" (עורך הקוד, ברירת המחדל) ו-"Account"
    (הגדרות חשבון/ביצוע) - אותה מוסכמה בדיוק כמו switch_panel_tab למעלה."""
    show, hide = {"display": "block"}, {"display": "none"}
    return (
        show if subtab != "account" else hide,
        show if subtab == "account" else hide,
    )


@callback(
    Output("strategy-inputs-container", "children"),
    Input("code-input", "value"),
)
def update_strategy_inputs(code):
    """מרענן את "Strategy Inputs" (לשונית Settings ← Account) בכל שינוי בקוד
    ה-Pine Editor - ראו _strategy_inputs_section. שים לב: זה בונה את השדות
    מחדש מהערכים שבטקסט הקוד עצמו, כך שעריכת ערך שדה ואז שינוי חלק *אחר* של
    הקוד תאפס אותו שדה בחזרה לברירת המחדל שבטקסט - מגבלה מוכרת, לא נפתרה כאן."""
    return _strategy_inputs_section(code or "")


def _trades_pagination_state(tab: str, trade_count: int, page: int):
    """סטייל/טקסט ניווט העמודים ל"List of Trades" - מוצג רק בלשונית הזו, ורק
    כשבאמת יש יותר מעמוד אחד."""
    if tab != "trades" or trade_count <= TRADES_PAGE_SIZE:
        return {"display": "none"}, ""
    n_pages = max(1, -(-trade_count // TRADES_PAGE_SIZE))  # ceil division
    return ({"display": "flex"},
            f"Page {page + 1} / {n_pages} ({trade_count:,} trades)")


def _perf_period_bar_style(tab: str):
    """פילטר התקופה רלוונטי רק לגרף ה-Overview - מוסתר בשאר הלשוניות."""
    return {"display": "flex"} if tab == "overview" else {"display": "none"}


def _filter_trades_by_period(trades: pd.DataFrame, period: str,
                             custom_from: str | None, custom_to: str | None) -> pd.DataFrame:
    """מסנן עסקאות לתקופה שנבחרה בפילטר מעל גרף ה-Performance (Overview) -
    "range"/"all" שקולים (ראו PERIOD_LABELS למעלה - הבקטסט תמיד רץ על כל הקאש).
    מסננים לפי ExitTime (מתי העסקה נסגרה בפועל, לא מתי נפתחה) - זו הנקודה שבה
    ה-PnL שלה נכנס בפועל ל-equity, אותה מוסכמה בדיוק כמו build_performance_chart
    (ordered = trades.sort_values("ExitTime")). "Last N days" נמדד מהעסקה
    האחרונה בדאטה (לא מ-"היום" בפועל) - הדאטה עצמו כבר מתעדכן live עד עכשיו,
    אז זה בפועל אותו דבר, אבל נשאר נכון גם אם ההיסטוריה לא מגיעה עד היום."""
    if trades.empty or not period or period in ("range", "all"):
        return trades
    if period == "custom":
        if not custom_from or not custom_to:
            return trades
        try:
            start = pd.Timestamp(custom_from)
            end = pd.Timestamp(custom_to) + pd.Timedelta(days=1)  # כולל את כל יום ה-"עד"
        except (ValueError, TypeError):
            return trades
        return trades[(trades["ExitTime"] >= start) & (trades["ExitTime"] < end)]
    days = _PERIOD_DAYS.get(period)
    if days is None:
        return trades
    anchor = trades["ExitTime"].max()
    start = anchor - pd.Timedelta(days=days)
    return trades[trades["ExitTime"] >= start]


def _key_stats_body(stats, cash: float, period: str, custom_from, custom_to):
    """Key stats תמיד לפי הפילטר הנוכחי - גם כשלא נמצאים בלשונית Overview
    (הכותרת יושבת מעל הלשוניות, לא בתוכן, ראו requirement המפורש)."""
    trades = stats["_trades"]
    if trades.empty or not period or period in ("range", "all"):
        return _html(panels.key_stats(stats, cash))
    filtered = _filter_trades_by_period(trades, period, custom_from, custom_to)
    label = PERIOD_LABELS.get(period, period)
    return _html(panels.key_stats_for_period(filtered, cash, len(trades), label))


# ---------------------------------------------------------------- run inputs: log + banner + dropped-inputs warning
# ADDITIVE ONLY (does not touch run_or_switch or any engine): fires on exactly the same trigger as the run
# (run-window-store, i.e. "Add to chart" / selecting a strategy from the library) and receives exactly the same State values.
#  1. prints ONE server-log line per run with the strategy inputs as received;
#  2. stores a snapshot of the form + code (last-run-inputs) -> the clientside callback below shows "Settings changed" when the
#     form later differs from it;
#  3. shows a warning when the strategy inputs are dropped (the form fields do not match the inputs parsed from the code):
#     run_or_switch then silently falls back to the built-in defaults (its race-condition guard) - here it is made visible.
@callback(
    Output("last-run-inputs", "data"),
    Output("run-inputs-warning", "children"),
    Output("run-inputs-warning", "style"),
    Output("run-inputs-warning2", "children"),
    Output("run-inputs-warning2", "style"),
    Input("run-window-store", "data"),
    State("code-input", "value"),
    State("account-value-input", "value"), State("contracts-input", "value"),
    State("multiplier-input", "value"), State("slippage-input", "value"),
    State("settings-commission-input", "value"), State("order-type-input", "value"),
    State({"type": "strategy-input", "name": ALL}, "value"),
    State({"type": "strategy-input", "name": ALL}, "id"),
    prevent_initial_call=True,
)
def record_run_inputs(_window_data, code, account_value, contracts, multiplier, slippage_ticks,
                      commission_per_contract, order_type, input_values, input_ids):
    code = code or ""
    form = {}
    for val, id_dict in zip(input_values or [], input_ids or []):
        if isinstance(id_dict, dict) and id_dict.get("name"):
            form[id_dict["name"]] = bool(val) if isinstance(val, list) else val
    account = {"account_value": account_value, "contracts": contracts, "multiplier": multiplier,
               "slippage": slippage_ticks, "commission": commission_per_contract, "order_type": order_type}
    code_names = [item["name"] for item in parse_strategy_inputs(code)]
    dropped = set(code_names) != set(form)
    strategy_key = detect_builtin_strategy(code)
    print(f"[run-inputs] strategy={strategy_key} inputs_applied={not dropped} "
          f"inputs={json.dumps(form, sort_keys=True, default=str)} account={json.dumps(account, sort_keys=True, default=str)}",
          flush=True)
    snapshot = {"inputs": form, "account": account, "code": code}
    if not dropped:
        return snapshot, "", {"display": "none"}, "", {"display": "none"}
    missing = sorted(set(code_names) - set(form))
    extra = sorted(set(form) - set(code_names))
    msg = ("⚠ Strategy inputs were NOT applied - the form fields do not match the inputs in the code, so the built-in "
           "defaults were used for this run."
           + (f" Missing in the form: {', '.join(missing)}." if missing else "")
           + (f" Not in the code: {', '.join(extra)}." if extra else "")
           + " Re-select the strategy (or reload the page), then click Add to chart.")
    print(f"[run-inputs] WARNING inputs dropped (form != code): missing_in_form={missing} not_in_code={extra} "
          f"-> defaults were used", flush=True)
    return snapshot, msg, {"display": "block"}, msg, {"display": "block"}


# "Settings changed" banner: pure JS, compares the live form/code with the snapshot of the last run.
app.clientside_callback(
    """
    function(last, code, acct, contracts, mult, slip, comm, otype, vals, ids) {
        var HIDE = {display: "none"};
        if (!last) return ["", HIDE, "", HIDE];
        var diffs = [];
        var same = function (a, b) {
            if (typeof a === "boolean" || typeof b === "boolean") return !!a === !!b;
            if (a === null || a === undefined || a === "" || b === null || b === undefined || b === "") return (a === b) || (a == b);
            var na = Number(a), nb = Number(b);
            if (!isNaN(na) && !isNaN(nb)) return na === nb;
            return a === b;
        };
        var cur = {};
        (ids || []).forEach(function (id, i) {
            if (id && id.name) { var v = vals[i]; cur[id.name] = Array.isArray(v) ? v.length > 0 : v; }
        });
        var old = last.inputs || {};
        Object.keys(cur).forEach(function (k) {
            if (!(k in old)) diffs.push(k + " (new field)");
            else if (!same(cur[k], old[k])) diffs.push(k + " " + old[k] + " \u2192 " + cur[k]);
        });
        Object.keys(old).forEach(function (k) { if (!(k in cur)) diffs.push(k + " (field gone)"); });
        var nowAcct = {account_value: acct, contracts: contracts, multiplier: mult, slippage: slip, commission: comm, order_type: otype};
        var oa = last.account || {};
        Object.keys(nowAcct).forEach(function (k) {
            if (!same(nowAcct[k], oa[k])) diffs.push(k + " " + oa[k] + " \u2192 " + nowAcct[k]);
        });
        if ((code || "") !== (last.code || "")) diffs.push("strategy code");
        if (!diffs.length) return ["", HIDE, "", HIDE];
        var msg = "\u26A0 Settings changed - click Add to chart to re-run.  (" + diffs.join(", ") + ")";
        var SHOW = {display: "block"};
        return [msg, SHOW, msg, SHOW];
    }
    """,
    Output("run-inputs-banner", "children"),
    Output("run-inputs-banner", "style"),
    Output("run-inputs-banner2", "children"),
    Output("run-inputs-banner2", "style"),
    Input("last-run-inputs", "data"),
    Input("code-input", "value"),
    Input("account-value-input", "value"), Input("contracts-input", "value"),
    Input("multiplier-input", "value"), Input("slippage-input", "value"),
    Input("settings-commission-input", "value"), Input("order-type-input", "value"),
    Input({"type": "strategy-input", "name": ALL}, "value"),
    State({"type": "strategy-input", "name": ALL}, "id"),
)


# ---------------------------------------------------------------- הרצת אסטרטגיה
@callback(
    Output("chart-store", "data", allow_duplicate=True),
    Output("key-stats", "children"),
    Output("result-body", "children"),
    Output("run-error", "children"),
    Output("panel-tabs", "value"),
    Output("trades-page", "data"),
    Output("trades-pagination", "style"),
    Output("trades-page-info", "children"),
    Output("perf-period-bar", "style"),
    Input("run-window-store", "data"),
    Input("result-tabs", "value"),
    Input("trades-prev-btn", "n_clicks"),
    Input("trades-next-btn", "n_clicks"),
    Input("perf-period-select", "value"),
    Input("perf-custom-from", "value"),
    Input("perf-custom-to", "value"),
    State("symbol-input", "value"), State("tf-store", "data"),
    State("code-input", "value"),
    # מקור-האמת היחיד להגדרות הבקטסט הוא לשונית Settings - Pine Editor כבר לא
    # מכיל שדות Qty/Capital/Comm% משלו (הוסרו; ראו לשונית ההיסטוריה).
    State("account-value-input", "value"), State("contracts-input", "value"),
    State("multiplier-input", "value"), State("slippage-input", "value"),
    State("settings-commission-input", "value"), State("order-type-input", "value"),
    # "Strategy Inputs" (Settings) - pattern-matching כי מספר/זהות השדות תלויים
    # בקוד ה-Pine Editor הנוכחי, לא ידועים מראש (ראו _strategy_inputs_section).
    State({"type": "strategy-input", "name": ALL}, "value"),
    State({"type": "strategy-input", "name": ALL}, "id"),
    State("trades-page", "data"),
    prevent_initial_call=True,
)
def run_or_switch(_window_data, result_tab, _prev_n, _next_n, period, custom_from, custom_to,
                   symbol, timeframe, _code,
                   account_value, contracts, multiplier, slippage_ticks,
                   commission_per_contract, order_type,
                   strategy_input_values, strategy_input_ids, current_page):
    """מריץ בקטסט על כל ההיסטוריה (run-window-store, מ-"Add to chart" - כן, למרות
    השם: לפי בקשה מפורשת "Add to chart" רץ תמיד על כל הקאש), או רק מציג תוצאות
    שכבר קיימות ב-_RESULTS["last"] אחרי החלפת לשונית-תוצאות רגילה/דפדוף בטבלת
    העסקאות/שינוי פילטר התקופה מעל גרף ה-Overview. סינכרוני כאן (לא thread נפרד)
    בטוח: המנוע הווקטורי (run_fast_sma_crossover_backtest) מסיים תוך כ-2-3
    שניות על 2.5 מיליון ברים, לא כמה דקות כמו backtesting.py הכללי - חסימה
    קצרה כזו של ה-callback סבירה, לא צריך תשתית job/polling נפרדת.

    שים לב: period/custom_from/custom_to משפיעים *רק* על key-stats ועל גרף
    ה-Overview (דרך _key_stats_body/_result_body) - הבקטסט עצמו (df_backtest,
    למטה) תמיד רץ על כל ההיסטוריה בלי קשר לפילטר, ו-Performance Summary/List
    of Trades (בתוך _result_body) גם הם תמיד מציגים את כל ההיסטוריה."""
    triggered = callback_context.triggered_id
    symbol = (symbol or "").strip().upper()
    df = _FRAMES.get((symbol, timeframe))
    cash = float(account_value or 100_000)
    size = float(contracts or 1)
    perf_bar_style = _perf_period_bar_style(result_tab)

    # "Strategy Inputs": מיישמים רק שמות מוכרים (RECOGNIZED_STRATEGY_INPUTS) על
    # המנוע המהיר שנבחר - ראו _strategy_inputs_section להסבר המלא. dcc.Checklist
    # (בוליאני) מחזיר רשימה (["on"]/[]), לא ערך יחיד.
    strategy_overrides = {
        id_dict.get("name"): (bool(val) if isinstance(val, list) else val)
        for val, id_dict in zip(strategy_input_values, strategy_input_ids)
        if isinstance(id_dict, dict) and id_dict.get("name")
    }

    # מגן מפני race condition בזמן החלפת אסטרטגיה מהתפריט: loadAndRun
    # ב-strategy_library.js משנה כמה props בבת אחת (code-input, ואז מיד
    # run-window-store) בלי לחכות שהשרת יספיק לעדכן את strategy-inputs-container
    # לברירות-המחדל של האסטרטגיה *החדשה* קודם - אז ה-State כאן עלול לשקף
    # עדיין את שדות-הקלט של האסטרטגיה ה*קודמת*. מזהים את זה בכך שקבוצת השמות
    # שהתקבלה לא תואמת את מה ש-parse_strategy_inputs מפרש כרגע מתוך _code (שכן
    # מתעדכן תמיד, כי code-input עצמו הוא ה-State שקרא ל-callback הזה בכלל) -
    # אם לא תואם, ה-container בבירור עדיין לא התעדכן: מתעלמים מכל ה-overrides
    # (שייכים לאסטרטגיה הקודמת) ומשתמשים בברירות-המחדל המובנות של המנוע עצמו,
    # שתמיד נכונות לקוד הנוכחי.
    current_input_names = {item["name"] for item in parse_strategy_inputs(_code)}
    provided_names = {
        id_dict.get("name") for id_dict in strategy_input_ids if isinstance(id_dict, dict)
    }
    if current_input_names != provided_names:
        strategy_overrides = {}

    def _override(engine_param: str, default, caster=float):
        """קלט מוכר בודד: RECOGNIZED_STRATEGY_INPUTS ממפה כמה שמות-משתנה
        אפשריים לאותו engine_param (למשל SMA_LENGTH/SMA_PERIOD -> sma_period) -
        לוקחים את הראשון שבאמת מופיע בקוד הנוכחי."""
        for name, param in RECOGNIZED_STRATEGY_INPUTS.items():
            if param != engine_param:
                continue
            raw = strategy_overrides.get(name)
            if raw is None:
                continue
            try:
                return caster(raw)
            except (TypeError, ValueError):
                continue
        return default

    # בוחרים איזה מנוע וקטורי להריץ לפי שורת-הסימון הראשונה בקוד (# strategy:
    # <key>) - לא מריצים את הקוד עצמו. בלי סימון (DEFAULT_CODE, או אסטרטגיה
    # ישנה שנשמרה לפני התכונה הזו) - ברירת המחדל היא חציית-SMA, כמו קודם.
    builtin_key = detect_builtin_strategy(_code)

    if triggered == "run-window-store":
        # תמיד כל ההיסטוריה - לא רק החלון הנראה בגרף (ראו הערת הפונקציה למעלה).
        df_backtest = load_full_history(symbol, timeframe, extended_hours=True)
        source = "load_full_history"
        # לא "or df": load_full_history יכולה להחזיר DataFrame אמיתי (לא
        # None), ו-pandas אוסר bool() מרומז על DataFrame ("truth value is
        # ambiguous") - "X or Y" חייב להעריך את bool(X) כדי להחליט, אז זה קורס
        # בכל פעם שיש קאש עמוק אמיתי - בדיוק למה הכפתור "לא עשה כלום" בעבר.
        if df_backtest is None:
            df_backtest = df
            source = "_FRAMES fallback (load_full_history returned None - no 1m cache for this symbol)"
        if df_backtest is None:
            return (no_update, no_update, no_update, "טען נתונים קודם", no_update,
                    no_update, no_update, no_update, no_update)
        print(f"[backtest] source={source} (button='Add to chart') "
              f"symbol={symbol} timeframe={timeframe} "
              f"Backtest running on {len(df_backtest):,} bars from "
              f"{df_backtest.index.min():%Y-%m-%d} to {df_backtest.index.max():%Y-%m-%d}", flush=True)
        common_kwargs = dict(
            cash=cash, size=size,
            multiplier=float(multiplier or 1),
            slippage_ticks=float(slippage_ticks or 0),
            commission_per_contract=float(commission_per_contract or 0),
            market_order=(order_type != "Limit"),
        )
        try:
            if builtin_key == "hammer_breakout":
                # "hammer_breakout" נשאר כאן בכוונה (המנוע עצמו, run_hammer_breakout_backtest,
                # לא הוסר מ-strategy.py) - האסטרטגיה השמורה "hamer std" משתמשת
                # בסימון הזה בקוד שלה, אז חייבים לשמור על הענף הזה כדי שהיא
                # תמשיך לעבוד, למרות שהערך המובנה "Hammer Breakout" הוסר
                # מ-BUILTIN_STRATEGIES (התפריט) לפי בקשה מפורשת.
                stats = run_hammer_breakout_backtest(
                    df_backtest, **common_kwargs,
                    stop_loss_pts=_override("stop_loss_pts", 20.0),
                    max_body_pts=_override("max_body_pts", 7.0),
                    min_std_before=_override("min_std_before", 20.0),
                    exclude_open_hours=_override("exclude_open_hours", True, caster=bool),
                    peak_distance_pts=_override("peak_distance_pts", 30.0),
                    exit_distance_pts=_override("exit_distance_pts", 15.0),
                )
            elif builtin_key == "hammer_swing_exit":
                stats = run_hammer_swing_exit_backtest(
                    df_backtest, **common_kwargs,
                    stop_loss_pts=_override("stop_loss_pts", 5.0),
                    max_body_pts=_override("max_body_pts", 7.0),
                    break_even_pts=_override("break_even_pts", 10.0),
                    use_break_even=_override("use_break_even", True, caster=bool),
                )
            elif builtin_key == "down_streak_reversion":
                stats = run_down_streak_reversion_backtest(
                    df_backtest, **common_kwargs,
                    streak_length=int(_override("streak_length", 3)),
                    hold_bars=int(_override("hold_bars", 1)),
                    use_prior_low_exit=_override("use_prior_low_exit", False, caster=bool),
                    use_stop_loss=_override("use_stop_loss", False, caster=bool),
                    stop_loss_pts=_override("stop_loss_pts", 5.0),
                    use_volatility_filter=_override("use_volatility_filter", True, caster=bool),
                    volatility_threshold=_override("volatility_threshold", 0.0004),
                )
            elif builtin_key == "streak_small_body":
                stats = run_streak_small_body_backtest(
                    df_backtest, **common_kwargs,
                    min_streak=int(_override("min_streak", 5)),
                    body_ratio=_override("body_ratio", 0.5),
                    stop_buffer_ticks=_override("stop_buffer_ticks", 1.0),
                    trail_activate=_override("trail_activate", 10.0),
                    skip_first_minutes=int(_override("skip_first_minutes", 30)),
                    use_fixed_stop=_override("use_fixed_stop", False, caster=bool),
                    stop_loss_pts=_override("stop_loss_pts", 15.0),
                    start_hour_et=_override("start_hour_et", 0.0),
                    end_hour_et=_override("end_hour_et", 24.0),
                    use_fixed_tp=_override("use_fixed_tp", False, caster=bool),
                    take_profit_pts=_override("take_profit_pts", 40.0),
                    use_lowest_volume=_override("use_lowest_volume", False, caster=bool),
                )
            elif builtin_key == "first_hour_momentum":
                stats = run_first_hour_momentum_backtest(
                    df_backtest, **common_kwargs,
                    enable_long=_override("enable_long", True, caster=bool),
                    enable_short=_override("enable_short", True, caster=bool),
                    use_structural_stop=_override("use_structural_stop", True, caster=bool),
                    stop_pct=_override("stop_pct", 0.5),
                    enable_add_on=_override("enable_add_on", True, caster=bool),
                    add_stop_shared=_override("add_stop_shared", False, caster=bool),
                    add_stop_pct=_override("add_stop_pct", 0.5),
                    use_30m_trail=_override("use_30m_trail", True, caster=bool),
                    max_r_pct=_override("max_r_pct", 1.0),
                    min_fh_pct=_override("min_fh_pct", 0.125),
                )
            elif builtin_key == "close_near_low_reversal":
                # needs the FULL 1m history incl. extended hours (RTH daily bars + all-hours stop check);
                # df_backtest (the chart timeframe) is left untouched.
                df1m_full = load_full_history(symbol, "1m", extended_hours=True)
                if df1m_full is None:
                    return (no_update, no_update, no_update, "טען נתונים קודם", no_update,
                            no_update, no_update, no_update, no_update)
                stats = run_close_near_low_reversal_backtest(
                    df1m_full, **common_kwargs,
                    close_loc_max=_override("close_loc_max", 0.2),
                    max_hold_days=_override("max_hold_days", 5, caster=int),
                    use_stop=_override("use_stop", False, caster=bool),
                    stop_atr_k=_override("stop_atr_k", 2.0),
                )
            elif builtin_key == "portfolio_fhm_cnl":
                # calls the existing FHM and CNL engines on the FULL 1m history incl. extended hours
                df1m_full = load_full_history(symbol, "1m", extended_hours=True)
                if df1m_full is None:
                    return (no_update, no_update, no_update, "טען נתונים קודם", no_update,
                            no_update, no_update, no_update, no_update)
                stats = run_portfolio_fhm_cnl_backtest(
                    df1m_full, **common_kwargs,
                    fhm_enable=_override("fhm_enable", True, caster=bool),
                    fhm_contracts=_override("fhm_contracts", 1, caster=int),
                    fhm_enable_long=_override("fhm_enable_long", True, caster=bool),
                    fhm_enable_short=_override("fhm_enable_short", True, caster=bool),
                    fhm_use_structural_stop=_override("fhm_use_structural_stop", True, caster=bool),
                    fhm_stop_pct=_override("fhm_stop_pct", 0.5),
                    fhm_enable_add_on=_override("fhm_enable_add_on", True, caster=bool),
                    fhm_add_stop_shared=_override("fhm_add_stop_shared", False, caster=bool),
                    fhm_add_stop_pct=_override("fhm_add_stop_pct", 0.5),
                    fhm_use_30m_trail=_override("fhm_use_30m_trail", True, caster=bool),
                    fhm_max_r_pct=_override("fhm_max_r_pct", 1.0),
                    fhm_min_fh_pct=_override("fhm_min_fh_pct", 0.125),
                    cnl_enable=_override("cnl_enable", True, caster=bool),
                    cnl_contracts=_override("cnl_contracts", 1, caster=int),
                    cnl_close_loc_max=_override("cnl_close_loc_max", 0.2),
                    cnl_max_hold_days=_override("cnl_max_hold_days", 5, caster=int),
                    cnl_use_stop=_override("cnl_use_stop", False, caster=bool),
                    cnl_stop_atr_k=_override("cnl_stop_atr_k", 2.0),
                )
            elif builtin_key == "bb_rsi_reversal":
                # LONG ONLY on the FULL 1-minute history (the signal is defined on 1m bars, whatever the chart timeframe is);
                # the signal comes from dashboard/bbr.py (same as the chart indicator), costs from the Settings fields.
                df1m_full = load_full_history(symbol, "1m", extended_hours=True)
                if df1m_full is None:
                    return (no_update, no_update, no_update, "טען נתונים קודם", no_update,
                            no_update, no_update, no_update, no_update)
                stats = run_bb_rsi_reversal_backtest(
                    df1m_full, **common_kwargs,
                    near_atr=_override("near_atr", 0.5),
                    near_lookback=_override("near_lookback", 2, caster=int),
                    body_frac=_override("body_frac", 0.75),
                    rsi_level=_override("rsi_level", 30.0),
                    rsi_on_bar_only=_override("rsi_on_bar_only", False, caster=bool),
                    use_prior_drop=_override("use_prior_drop", False, caster=bool),
                    drop_bars=_override("drop_bars", 20, caster=int),
                    drop_atr=_override("drop_atr", 4.0),
                    entry_mode=_override("entry_mode", 2, caster=int),
                    entry_valid_bars=_override("entry_valid_bars", 3, caster=int),
                    stop_mode=_override("stop_mode", 1, caster=int),
                    exit_mode=_override("exit_mode", 4, caster=int),
                    tp_points=_override("tp_points", 30.0),
                    max_hold_min=_override("max_hold_min", 0, caster=int),
                    time_exit_min=_override("time_exit_min", 30, caster=int),
                )
            elif builtin_key == "cup_handle":
                # strategy removed - stale code with this marker must not silently run the default SMA engine
                raise StrategyCompileError("אסטרטגיית Cup & Handle הוסרה מהספרייה (האינדיקטור על הגרף ממשיך לעבוד)")
            else:
                stats = run_fast_sma_crossover_backtest(
                    df_backtest, **common_kwargs,
                    sma_period=int(_override("sma_period", 20)),
                )
        except StrategyCompileError as exc:
            return (no_update, no_update, no_update, str(exc), no_update,
                    no_update, no_update, no_update, no_update)
        _RESULTS["last"] = (stats, cash, symbol, timeframe)
        trade_count = len(stats["_trades"])
        # לא שולחים סימונים כאן בכלל - assets/chart.js מבקש אותם לפי דרישה
        # דרך /api/markers ברגע שהוא רואה backtestReady, על הטווח הנראה כרגע
        # בגרף, ואז שוב בכל שינוי טווח (בדיוק כמו LOD לנרות עצמם).
        payload = {"symbol": symbol, "timeframe": timeframe, "candles": [], "volume": [],
                   "markers": [], "backtestReady": True}
        page = 0
        pag_style, page_info = _trades_pagination_state(result_tab, trade_count, page)
        # אחרי הרצה עוברים אוטומטית ללשונית התוצאות — זה מה שרוצים לראות עכשיו.
        return (payload, _key_stats_body(stats, cash, period, custom_from, custom_to),
                _result_body(result_tab, stats, cash, page=page,
                             period=period, custom_from=custom_from, custom_to=custom_to),
                "", "tester", page, pag_style, page_info, perf_bar_style)

    saved = _RESULTS.get("last")
    if not saved:
        return (no_update, no_update, no_update, no_update, no_update,
                no_update, no_update, no_update, no_update)
    stats, cash, _saved_symbol, _saved_timeframe = saved
    trade_count = len(stats["_trades"])
    page = current_page or 0
    n_pages = max(1, -(-trade_count // TRADES_PAGE_SIZE))
    if triggered == "trades-next-btn":
        page = min(page + 1, n_pages - 1)
    elif triggered == "trades-prev-btn":
        page = max(page - 1, 0)
    # triggered == "result-tabs"/"perf-period-select"/"perf-custom-from"/"perf-custom-to":
    # מחליפים לשונית/תקופה בלבד, נשארים על אותו עמוד.

    pag_style, page_info = _trades_pagination_state(result_tab, trade_count, page)
    body = _result_body(result_tab, stats, cash, page=page,
                        period=period, custom_from=custom_from, custom_to=custom_to)
    key_stats_out = _key_stats_body(stats, cash, period, custom_from, custom_to)
    # לשונית-תוצאות/עמוד/תקופה - רק מרנדרים את מה שכבר קיים, בלי לגעת בגרף/בלשונית העליונה.
    return (no_update, key_stats_out, body, no_update, no_update,
            page, pag_style, page_info, perf_bar_style)


def _result_body(tab: str, stats, cash: float, page: int = 0,
                 period: str = "range", custom_from: str | None = None, custom_to: str | None = None):
    if tab == "summary":
        return _html(panels.performance_summary(stats, cash))
    if tab == "trades":
        return _html(panels.trades_list(stats, page=page, page_size=TRADES_PAGE_SIZE))

    # tab == "overview": כאן בלבד מוחל פילטר התקופה - Performance Summary/List
    # of Trades תמיד מציגים את כל ההיסטוריה (ראו requirement המפורש).
    trades = stats["_trades"]
    if trades.empty:
        return _html(panels.empty("לא בוצעו עסקאות."))
    filtered = _filter_trades_by_period(trades, period, custom_from, custom_to)
    if filtered.empty:
        return _html(panels.empty("אין עסקאות בטווח התאריכים שנבחר."))
    fig = build_performance_chart(filtered, start_time=filtered["EntryTime"].min())
    fig.update_layout(height=260, margin=dict(l=10, r=80, t=28, b=10))
    return dcc.Graph(figure=fig, config={"displayModeBar": False},
                     style={"height": "260px"})


from .data import _epoch  # noqa: E402  (מיובא כאן כדי להימנע מייבוא מעגלי בזמן טעינה)


# הציור עצמו רץ בדפדפן — שולחים את המטען ל-assets/chart.js בלי סבב נוסף לשרת.
app.clientside_callback(
    "function(payload) { return window.dash_clientside.chart.render(payload); }",
    Output("chart-sink", "data"),
    Input("chart-store", "data"),
)

# טוגל טהור ב-JS: שדות "Custom Range" מוצגים רק כשזו הבחירה בפילטר התקופה -
# לא צריך סבב לשרת בשביל הצגה/הסתרה של שני שדות תאריך.
app.clientside_callback(
    """
    function(period) {
        return period === "custom" ? {display: "flex"} : {display: "none"};
    }
    """,
    Output("perf-custom-range", "style"),
    Input("perf-period-select", "value"),
)

# עדכון לייב: series.update() על הנר האחרון בלבד, לא setData() מלא — זול, ולא נוגע
# בזום/פאן של המשתמש (בניגוד ל-render למעלה, שמיועד לטעינה מלאה/החלפת סימבול).
app.clientside_callback(
    "function(payload) { return window.dash_clientside.chart.updateLive(payload); }",
    Output("live-sink", "data"),
    Input("live-store", "data"),
)

# מדרג-פירוט (LOD): assets/chart.js קורא ל-/api/lod ישירות עם fetch() בכל שינוי
# זום/גלילה (ראו requestLodWindow שם) ומיישם את התשובה בעצמו דרך
# window.dash_clientside.chart.applyLodWindow - אין כאן Store/callback של Dash
# בכלל, בכוונה: זה הנתיב הכי חם באפליקציה, וסבב-הלוך-חזור דרך Dash (Store +
# כפתור מוסתר + עוד Store) הוסיף שכבת serialization/dispatch מיותרת לגמרי.

# run-window-store מתמלא ב-JS מיד בלחיצה על "Add to chart", מהטווח הנראה כרגע
# בגרף (window.__currentVisibleRange, מתעדכן בכל שינוי זום/גלילה - ראו
# onVisibleTimeRangeChanged ב-chart.js). run_or_switch למעלה מגיב לשינוי ב-Store
# הזה, לא ישירות ל-n_clicks - כך run_or_switch יודע בדיוק על איזה טווח להריץ.
app.clientside_callback(
    """
    function(n_clicks) {
        if (!n_clicks) return window.dash_clientside.no_update;
        var vr = window.__currentVisibleRange || {};
        return {from: vr.from, to: vr.to, n: n_clicks};
    }
    """,
    Output("run-window-store", "data"),
    Input("run-btn", "n_clicks"),
    prevent_initial_call=True,
)

# משוב מיידי בלחיצה על "Add to chart": run_or_switch (למעלה) לוקח כ-2-3 שניות
# על כל ההיסטוריה, וה-dcc.Loading על key-stats/result-body לא נראה בכלל כל עוד
# לשונית "Pine Editor" עדיין פתוחה (tester-pane מוסתר עד ש-run_or_switch עצמו
# מחליף לשונית, בסוף הריצה). בלי המשוב המיידי הזה המשתמש לא רואה שום דבר במשך
# כל משך הריצה - בדיוק הבאג המקורי. עוברים ללשונית Tester ומשביתים את הכפתור
# מיד עם הלחיצה (JS טהור, בלי סבב לשרת) כדי שלא יהיה אפשר להתחיל ריצה שנייה
# במקביל לראשונה.
app.clientside_callback(
    """
    function(n_clicks) {
        if (!n_clicks) {
            return [window.dash_clientside.no_update, window.dash_clientside.no_update,
                    window.dash_clientside.no_update];
        }
        return ["tester", true, "Running..."];
    }
    """,
    Output("panel-tabs", "value", allow_duplicate=True),
    Output("run-btn", "disabled"),
    Output("run-btn", "children"),
    Input("run-btn", "n_clicks"),
    prevent_initial_call=True,
)

# מאפסים את הכפתור ברגע ש-run_or_switch בצד השרת סיים (result-body תמיד מתעדכן
# ממנו, גם בסוף ריצה אמיתית וגם במעבר לשונית-תוצאות רגיל - איפוס במקרה השני
# תמים לגמרי, הכפתור כבר היה במצב רגיל).
app.clientside_callback(
    """
    function(_children) {
        return [false, "\\u25b6  Add to chart"];
    }
    """,
    Output("run-btn", "disabled", allow_duplicate=True),
    Output("run-btn", "children", allow_duplicate=True),
    Input("result-body", "children"),
    prevent_initial_call=True,
)


if __name__ == "__main__":
    # threaded=True: בלי זה שרת-הפיתוח של Flask תהליך-יחיד/בקשה-אחת-בכל-רגע -
    # ה-live-interval callback (LIVE_INTERVAL_MS=200, פולינג לייב-נתונים) יורה
    # POST /_dash-update-component כמעט ברצף, ואז כל בקשה אחרת (כולל /api/vwap)
    # עומדת בתור מאחוריו - זו הייתה הסיבה האמיתית ל"VWAP מגיע מאוחר בגלילה"
    # (נמדד: ~4.7 שניות לבקשה בזמן גלילה פעילה, מול ~0.2 שניות ב-curl מבודד).
    # threading.Lock כבר בשימוש היום ב-live.py (_lock)/_STRATEGIES_LOCK -
    # הקוד כבר בנוי לגישה מ-threads מרובים, אז זה לא מוסיף סיכון חדש.
    app.run(debug=False, port=8060, threaded=True)
