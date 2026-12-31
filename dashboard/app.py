"""דשבורד Dash: גרף TradingView Lightweight Charts + פאנל אסטרטגיה מתחתיו.

הפעלה:  .venv/bin/python -m dashboard.app     ואז http://127.0.0.1:8050
דורש TWS/IB Gateway פתוח על 127.0.0.1:7497 עם API מופעל.

הפריסה: הגרף תופס את מלוא הרוחב, ומתחתיו פאנל נפתח/נסגר עם שתי לשוניות —
Strategy Tester (ביצועים, תשואה, עסקאות) ו-Pine Editor (כתיבת קוד האסטרטגיה).
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import flask
import numpy as np
import pandas as pd
from dash import ALL, Dash, Input, Output, State, callback, callback_context, dcc, html, no_update

# ייבוא מוחלט — מגיע ל-chart.py שבשורש הפרויקט (גרף הביצועים של Plotly),
# ולא ל-dashboard/chart.py שנטען כ-`.chart`.
from chart import _evenly_sampled_indices, build_performance_chart

from . import audit, bbr, cup_handle, lab, live, panels, paper, results, vwap
from .chart import build_history_chunk_payload, build_live_bar_payload, build_payload
from .data import (
    from_display_epoch,
    to_display_naive,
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
    HAMMER_RSI_CODE,
    FIB_GOLDEN_CODE,
    RECOGNIZED_STRATEGY_INPUTS,
    StrategyCompileError,
    detect_builtin_strategy,
    compute_daily_overnight_value_areas,
    parse_strategy_inputs,
    run_fast_sma_crossover_backtest,
    run_hammer_rsi_backtest,
    run_fib_golden_backtest,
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
_GLOBAL_RESULTS: dict[str, object] = {}
_SESSIONS: dict[str, dict] = {}


def _R() -> dict:
    """מצב התוצאות של הדפדפן הנוכחי. המזהה מגיע בעוגייה sl_sid (assets/session.js);
    מחוץ להקשר של בקשה (בניית ה-layout, threads) - מילון גלובלי."""
    try:
        sid = flask.request.cookies.get("sl_sid") if flask.has_request_context() else None
    except Exception:
        sid = None
    if not sid:
        return _GLOBAL_RESULTS
    if len(_SESSIONS) > 50 and sid not in _SESSIONS:
        _SESSIONS.pop(next(iter(_SESSIONS)))
    return _SESSIONS.setdefault(sid, {})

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
TRADES_PAGE_SIZE = results.TRADES_PAGE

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
# (כמו _FRAMES/_R()), כדי שהאסטרטגיות ישרדו גם הפעלה מחדש של השרת, בדיוק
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
    {"name": f"{eng['title']} (built-in)", "code": eng["code"], "settings": {}}
    for key, eng in lab.ENGINES.items() if not eng.get("default_marker")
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
    from dashboard.data import atomic_write_text
    atomic_write_text(STRATEGIES_FILE, json.dumps({"strategies": strategies}, ensure_ascii=False, indent=2) + "\n")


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
        html.Button("הוסף", id=f"ind-{key}-add", className="indicator-add-btn"),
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

    groups: list[tuple[str | None, list]] = []     # (כותרת קבוצה, כרטיסים) לפי סדר ההופעה
    for item in inputs:
        name, value, type_name = item["name"], item["value"], item["type"]
        sec = section_of.get(name)
        if not groups or groups[-1][0] != sec:
            groups.append((sec, []))
        fields = groups[-1][1]
        en, he = lab.param_en(name), lab.param_he(name)
        label = [html.Span([en, html.Span("?", className="help-q", title=lab.PARAM_HELP.get(name, he or name))], className="ctl-en"),
                 html.Span((he or "") + ("" if item["recognized"] else " · לא פעיל"), className="ctl-he")]
        field_id = {"type": "strategy-input", "name": name}
        if type_name == "bool":
            control = dcc.Checklist(
                id=field_id, options=[{"label": "", "value": "on"}],
                value=["on"] if value else [], className="strategy-input-checkbox",
            )
        else:
            control = dcc.Input(
                id=field_id, type="number", value=value,
                step=1 if type_name == "int" else "any",
                className="num-input tiny", debounce=0.5,
            )
        fields.append(html.Div(className=("settings-field param-field" + (" is-bool" if type_name == "bool" else "")), title=name,
                               **{"data-orig": str(value).lower() if type_name == "bool" else f"{value:g}"},
                               children=[html.Div(label, className="ctl-label"), control,
                                         html.Button("↺", className="param-reset", title="חזרה לערך שנטען", **{"data-name": name})]))
    # הקבוצה הראשונה (הפרמטרים של האסטרטגיה עצמה) פתוחה; הקבוצות המשותפות מקופלות
    out = []
    for i, (sec, fields) in enumerate(groups):
        title = sec or "פרמטרי האסטרטגיה"
        out.append(html.Details(open=(i == 0), className="param-group", children=[
            html.Summary([html.Span(title, className="param-group-title"), html.Span(f"{len(fields)}", className="param-group-count")]),
            html.Div(className="settings-grid", children=fields),
        ]))
    return html.Div(out, className="param-groups")



def _common_settings(account_value, contracts, multiplier, slippage_ticks, commission, order_type) -> dict:
    """הגדרות ביצוע משותפות לכל ההרצות, עם גבולות הגיוניים: הון ≥ 1,000, לפחות חוזה אחד,
    מכפיל חיובי, סליפג' ועמלה לא שליליים. ערך שלילי/ריק מהטופס חוזר לברירת המחדל."""
    def _num(v, default):
        try:
            x = float(v)
            return x if math.isfinite(x) else default
        except (TypeError, ValueError):
            return default
    cash = _num(account_value, 100_000.0)
    if cash < 1000: cash = 100_000.0
    size = max(1.0, float(int(_num(contracts, 1.0))))
    mult = _num(multiplier, 2.0)
    if mult <= 0: mult = 2.0
    return dict(cash=cash, size=size, multiplier=mult,
                slippage_ticks=max(0.0, _num(slippage_ticks, 0.0)),
                commission_per_contract=max(0.0, _num(commission, 0.0)),
                market_order=(order_type != "Limit"),
                exit_slippage_ticks=float(_R().get("exit_slip", 3)), fill_mode=_R().get("fill_mode", "realistic"))

def _fmt_money(v: float) -> str:
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(v):,.0f}"


def _catalog_children():
    """לשונית "אסטרטגיות": כרטיסים בשלוש קבוצות (שלנו, של איתי, גרסאות שמורות) עם
    התוצאה האחרונה, פסק דין, וכפתורי טעינה/הרצה."""
    by_engine = _R().get("by_engine", {})
    def card(key, eng):
        last = by_engine.get(key)
        if last:
            st = last["stats"]
            result = html.Div(className=("cat-result pos" if st["net"] > 0 else "cat-result neg"), children=[
                html.Div(f"ריצה אחרונה · {last['symbol']} {last['timeframe']} · {last['at']}", className="cat-result-when"),
                html.Div(className="cat-stats", children=[
                    html.Div([html.Span(_fmt_money(st["net"]), className="v"), html.Span("רווח נקי", className="k")]),
                    html.Div([html.Span(str(st["trades"]), className="v"), html.Span("עסקאות", className="k")]),
                    html.Div([html.Span(f"{st['pf']:.2f}", className="v"), html.Span("PF", className="k")]),
                    html.Div([html.Span(f"{st['max_dd_pct']:.1f}%", className="v"), html.Span("ירידה", className="k")]),
                ]),
            ])
        else:
            result = html.Div("עדיין לא הורץ", className="cat-result none")
        v = (last or {}).get("verdict"); pill, tip = _verdict_pill(v) if v else ("", "")
        badge = html.Span("מילוי עצמי, לא מאומת", className="cat-badge warn", title="המנוע הזה לא עובר דרך הסימולטור המשותף") if not eng.get("shared_exec") and key != "sma_cross" else None
        return html.Div(className="cat-card", children=[
            html.Div(className="cat-head", children=[html.Div(eng["title"], className="cat-title"), html.Span(pill, title=tip), badge]),
            html.Div(eng["desc"], className="cat-desc"),
            result,
            html.Div(className="cat-actions", children=[
                html.Button("טען", id={"type": "catalog-load", "key": key}, n_clicks=0, className="cat-btn"),
                html.Button("טען והרץ", id={"type": "catalog-run", "key": key}, n_clicks=0, className="cat-btn primary"),
            ]),
        ])
    ours = [card(k, e) for k, e in lab.ENGINES.items() if e.get("owner") != "itay"]
    his = [card(k, e) for k, e in lab.ENGINES.items() if e.get("owner") == "itay"]
    saved = []
    with _STRATEGIES_LOCK:
        _versions = [x for x in _load_strategies() if x.get("name") not in _BUILTIN_STRATEGY_NAMES]
    _versions.sort(key=lambda x: (not bool((x.get("settings") or {}).get("favorite")), (x.get("name") or "").lower()))
    for vdef in _versions:
        st = vdef.get("settings") or {}
        key = lab.engine_key_for_code(vdef.get("code", ""))
        fav = bool(st.get("favorite"))
        saved.append(html.Div(className="cat-card saved" + (" fav" if fav else ""), children=[
            html.Div(className="cat-head", children=[html.Button("★" if fav else "☆", id={"type": "ver-fav", "name": vdef["name"]}, n_clicks=0, className="fav-btn", title="מועדף: ראשון ברשימות"),
                                                     html.Div(vdef["name"], className="cat-title")]),
            html.Div(f"{lab.ENGINES[key]['title']} · " + " · ".join(x for x in (st.get("timeframe"), st.get("saved_at"), st.get("saved_by")) if x), className="cat-desc"),
            html.Div(st.get("note"), className="cat-note") if st.get("note") else None,
            html.Div(className="cat-actions", children=[
                html.Button("טען גרסה", id={"type": "catalog-version", "name": vdef["name"]}, n_clicks=0, className="cat-btn primary"),
            ]),
        ]))
    def section(title, cards, sub=None):
        return html.Div(className="cat-section", children=[
            html.Div(className="cat-section-head", children=[html.Span(title, className="cat-section-title"), html.Span(f"{len(cards)}", className="param-group-count"), html.Span(sub or "", className="pane-sub")]),
            html.Div(cards, className="cat-grid") if cards else html.Div("אין עדיין", className="settings-hint"),
        ])
    return [
        html.Div("לחיצה על \"טען\" פותחת את האסטרטגיה בלשונית בדיקה עם הפרמטרים שלה. \"טען והרץ\" גם מריץ על הטיים-פריים הנוכחי.", className="pane-sub cat-intro"),
        section("גרסאות שמורות", saved, "ערכים שנשמרו בשם, כולל טיים-פריים והגדרות"),
        section("אסטרטגיות", ours, "רצות דרך הסימולטור המשותף עם מילוי ריאלי"),
        section("אסטרטגיות נוספות", his, "מילוי לפי הקוד של כל מנוע, עדיין לא דרך הסימולטור המשותף"),
    ]


def _fld(label, control):
    return html.Div(className="settings-field", children=[html.Span(label, className="ctl-label"), control])


def _optimizer_children():
    return [
        html.Div(className="pane-head", children=[
            html.Div("אופטימיזציית פרמטרים", className="pane-title"),
            html.Div("בוחרים פרמטר אחד או שניים, טווח וצעד. הדירוג לפי 70% הראשונים של ההיסטוריה; "
                     "העמודות \"מחוץ למדגם\" מראות את אותם ערכים על 30% האחרונים, כדי לא להתאהב בתוצאה שלא מחזיקה.",
                     className="pane-sub"),
        ]),
        html.Div(id="opt-engine-label", className="opt-engine"),
        html.Div(className="opt-card", children=[
            html.Div(className="opt-row", children=[
                _fld("פרמטר 1", dcc.Dropdown(id="opt-p1", className="settings-dropdown opt-dd", clearable=False, searchable=False)),
                _fld("מ-", dcc.Input(id="opt-p1-min", type="number", step="any", className="num-input tiny")),
                _fld("עד", dcc.Input(id="opt-p1-max", type="number", step="any", className="num-input tiny")),
                _fld("צעד", dcc.Input(id="opt-p1-step", type="number", step="any", className="num-input tiny")),
            ]),
            html.Div(className="opt-row", children=[
                _fld("פרמטר 2 (אופציונלי)", dcc.Dropdown(id="opt-p2", className="settings-dropdown opt-dd", clearable=True,
                                                     searchable=False, placeholder="ללא")),
                _fld("מ-", dcc.Input(id="opt-p2-min", type="number", step="any", className="num-input tiny")),
                _fld("עד", dcc.Input(id="opt-p2-max", type="number", step="any", className="num-input tiny")),
                _fld("צעד", dcc.Input(id="opt-p2-step", type="number", step="any", className="num-input tiny")),
            ]),
            html.Div(className="opt-row opt-run-row", children=[
                html.Button("▶  הרץ אופטימיזציה", id="opt-run-btn", n_clicks=0, className="run-btn"),
                html.Span(id="opt-status", className="opt-status"),
            ]),
        ]),
        dcc.Loading(html.Div(id="opt-results", className="opt-results"), type="dot", color="#2962FF"),
        dcc.Store(id="opt-store"),
        html.Div(className="pane-head wf-head", children=[
            html.Div("Walk-forward: אופטימיזציה מתגלגלת", className="pane-title"),
            html.Div("ההיסטוריה נחתכת לחלונות רצופים. בכל חלון בוחרים את הפרמטרים הטובים ביותר על 70% הראשונים "
                     "ובודקים אותם על 30% שאחריהם. סך ה\"מחוץ למדגם\" של כל החלונות הוא הביצוע הכן ביותר שאפשר לקבל "
                     "לפרמטרים שנבחרו באופטימיזציה, ו\"יציבות\" אומרת אם אותם ערכים נבחרים שוב ושוב.",
                     className="pane-sub"),
        ]),
        html.Div(className="opt-card", children=[
            html.Div(className="opt-row", children=[
                _fld("חלונות", dcc.Input(id="wf-windows", type="number", value=5, min=2, max=12, step=1, className="num-input tiny")),
                _fld("דירוג לפי", dcc.Dropdown(id="wf-rank", className="settings-dropdown opt-dd", clearable=False, searchable=False,
                                              options=[{"label": "רווח נקי", "value": "net"}, {"label": "Profit Factor", "value": "pf"}], value="net")),
                html.Div(className="settings-field", children=[html.Span("\u00a0", className="ctl-label"),
                    html.Button("▶  הרץ Walk-forward", id="wf-run-btn", n_clicks=0, className="run-btn",
                                title="משתמש באותם פרמטרים וטווחים שהוגדרו למעלה")]),
            ]),
        ]),
        dcc.Loading(html.Div(id="wf-results", className="opt-results"), type="dot", color="#2962FF"),
        html.Div(className="pane-head wf-head", children=[
            html.Div("רגישות לעלויות", className="pane-title"),
            html.Div("אותה אסטרטגיה ואותם פרמטרים, עם 4 רמות סליפג' ו-3 רמות עמלה (12 ריצות). "
                     "התא של 2 טיקים ו-1.00$ הוא המציאות ב-MNQ; 4 טיקים ו-1.50$ הוא תרחיש קשה (חדשות, לילה).",
                     className="pane-sub"),
        ]),
        html.Div(className="opt-row opt-run-row", children=[
            html.Button("▶  הרץ בדיקת עלויות", id="sens-run-btn", n_clicks=0, className="run-btn"),
        ]),
        dcc.Loading(html.Div(id="sens-results", className="opt-results"), type="dot", color="#2962FF"),
    ]



def build_layout() -> html.Div:
    return html.Div([
        dcc.Store(id="tf-store", data=DEFAULT_TF, storage_type="local"),
        dcc.Store(id="pending-run"),
        dcc.Store(id="chart-store"),
        dcc.Store(id="chart-sink"),
        dcc.Store(id="live-store"),
        dcc.Store(id="live-sink"),
        # מתמלא ב-JS (clientside) מיד בלחיצה על "Add to chart" - רק כדי לשמש
        # כ-Input שמפעיל את run_or_switch למטה; הבקטסט עצמו תמיד רץ על כל
        # ההיסטוריה, לא על טווח התצוגה הנוכחי בגרף.
        dcc.Store(id="run-window-store"),
        dcc.Store(id="last-run-inputs"),
        # מצייני "ההגדרות השתנו" של הגרסה הישנה: קיימים כדי שה-callbacks שמוציאים אליהם לא יישברו (הבאנר הוחלף בתג "לא עדכני")
        html.Div(id="run-inputs-banner", style={"display": "none"}), html.Div(id="run-inputs-banner2", style={"display": "none"}),
        html.Div(id="run-inputs-warning", style={"display": "none"}), html.Div(id="run-inputs-warning2", style={"display": "none"}),     # snapshot of the form/code of the last run (banner "Settings changed")
        dcc.Store(id="panel-open", data=True),
        dcc.Interval(id="live-interval", interval=LIVE_INTERVAL_MS, n_intervals=0),

        html.Div(className="topbar", children=[
            html.Div(className="brand", children=[html.Span("Strategy", className="brand-a"), html.Span("Lab", className="brand-b")]),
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
                    html.Span("אינדיקטורים", className="indicators-btn-label"),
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
            html.Button("☾", id="theme-toggle", className="theme-toggle", title="מצב בהיר / כהה", n_clicks=0),
        ]),

        html.Div(id="workspace", className="workspace", children=[
            html.Div(className="bottom-panel", children=[
            html.Div(className="lab-head", children=[
                dcc.Dropdown(id="strategy-select", className="settings-dropdown strategy-dd", clearable=False, searchable=False,
                             options=[{"label": eng["title"], "value": key} for key, eng in lab.ENGINES.items()],
                             value="sma_cross"),
                html.Span(id="lab-head-result", className="lab-head-result"),
                html.Span(id="stale-badge", className="stale-badge"),
                html.Span(id="lab-verdict", className="lab-verdict", title=""),
                html.Button("קבע כבסיס", id="base-set-btn", n_clicks=0, className="base-btn", title="הריצה הנוכחית תהיה נקודת הייחוס; כל ריצה הבאה תוצג לעומתה"),
                dcc.Dropdown(id="version-select", className="settings-dropdown version-dd", clearable=True, searchable=False,
                             placeholder="גרסאות שמורות", options=[]),
                html.Button("✕", id="ver-del-btn", n_clicks=0, className="cat-btn ver-del", title="מחיקת הגרסה השמורה שנבחרה", style={"display": "none"}),
            ]),
                html.Div(className="panel-bar", children=[
                    dcc.Tabs(id="panel-tabs", value="tester", className="panel-tabs", persistence=True,
                             parent_className="panel-tabs-parent", children=[
                                 dcc.Tab(label="אסטרטגיות", value="catalog",
                                         className="ptab", selected_className="ptab-sel"),
                                 dcc.Tab(label="בדיקה", value="tester",
                                         className="ptab", selected_className="ptab-sel"),
                                 dcc.Tab(label="עמידות", value="optimize",
                                         className="ptab", selected_className="ptab-sel"),
                                 dcc.Tab(label="נייר", value="paper",
                                         className="ptab", selected_className="ptab-sel"),
                                 dcc.Tab(label="היסטוריה", value="history",
                                         className="ptab", selected_className="ptab-sel"),
                                 dcc.Tab(label="עוד", value="more",
                                         className="ptab ptab-more", selected_className="ptab-sel"),
                             ]),
                    # חץ ספריית האסטרטגיות, ליד לשונית "Pine Editor" - כמו ב-TradingView.
                    # dcc.Tab לא מאפשר להטמיע רכיב בתוך כותרת הלשונית עצמה (label הוא
                    # טקסט בלבד), אז זה אלמנט נפרד הממוקם ב-JS מעל הלשונית (ראו
                    # assets/strategy_library.js: positionArrow) - חייב .panel-bar
                    # עם position:relative בשביל זה (ראו style.css).
                    html.Div("▾", id="strategy-lib-arrow", className="strategy-lib-arrow",
                             title="Strategy library"),
                    html.Div(id="strategy-lib-menu", className="strategy-lib-menu",
                             style={"display": "none"}),
                    html.Button("⌄", id="panel-toggle", n_clicks=0, className="panel-toggle",
                                title="פתח/סגור את הפאנל"),
                ]),
                html.Div(id="panel-body", className="panel-body", children=[
                    html.Div(id="tester-pane", children=[
                        # סרגל עבודה (שלב 2): פרמטרים + טווח + הרצה ליד התוצאות, בלי לעבור לשוניות.
                        html.Div(className="tester-bar", children=[
                            html.Div(className="tester-bar-row", children=[
                                html.Div(className="wb-head", children=[
                                    html.Div(id="wb-title", className="wb-title"),
                                    html.Details(id="wb-explain", className="wb-explain", children=[html.Summary("מה האסטרטגיה עושה?"), html.Div(id="wb-explain-body")]),
                                    html.Div(id="run-label", className="run-label"),
                                    html.Div(id="lab-delta", className="summary-strip"),
                                    html.Span(id="engine-key", style={"display": "none"}),
                                ]),
                                html.Div(className="wb-actions", children=[
                                    html.Span("טווח", className="ctl-label"),
                                    dcc.Dropdown(id="bt-range", className="settings-dropdown bt-range-dd", persistence=True,
                                                 options=[{"label": l, "value": k} for k, l in lab.RANGE_OPTIONS],
                                                 value="all", clearable=False, searchable=False),
                                    html.Button("▶  הרץ בדיקה", id="tester-run-btn", n_clicks=0, className="run-btn",
                                                title="הרצת האסטרטגיה עם הפרמטרים שלמטה (או Enter בכל שדה)"),
                                ]),
                            ]),
                            html.Details(className="wb-more", children=[
                                html.Summary("עוד אפשרויות: שמירת גרסה · הרצה אוטומטית · ריבוי טיים-פריימים"),
                                html.Div(className="wb-more-row", children=[
                                    html.Div(className="multi-tf-wrap", children=[
                                        html.Span("הרץ על:", className="ctl-label"),
                                        dcc.Checklist(id="tf-multi", options=[{"label": t, "value": t} for t in ("1m", "5m", "15m", "30m", "1h")],
                                                      value=[], inline=True, className="tf-multi", persistence=True),
                                        html.Button("הרץ על כולם", id="multi-run-btn", n_clicks=0, className="run-btn secondary", title="מריץ את האסטרטגיה עם הערכים הנוכחיים על כל הטיים-פריימים המסומנים"),
                                    ]),
                                    html.Div(className="ver-save", children=[
                                        html.Button("חזור לערכים שנטענו", id="revert-btn", n_clicks=0, className="cat-btn", title="מחזיר את כל הפרמטרים לערכים של האסטרטגיה או הגרסה שנטענה"),
                                        dcc.Input(id="ver-note", type="text", placeholder="הערה לגרסה (לא חובה)", className="num-input ver-note", debounce=True),
                                        dcc.Input(id="ver-name", type="text", placeholder="שם לגרסה, למשל: וויקוף שמרני", className="num-input ver-input", debounce=True),
                                        html.Button("שמור גרסה", id="ver-save-btn", n_clicks=0, className="cat-btn", title="שומר את האסטרטגיה עם הערכים שהזנת, בשם שתבחר"),
                                        html.Span(id="ver-msg", className="opt-status"),
                                    ]),
                                    html.Label(className="auto-run", title="מריץ מחדש בכל שינוי פרמטר (לא על נרות דקה)", children=[
                                        dcc.Checklist(id="auto-run", options=[{"label": "", "value": "on"}], value=["on"], persistence=True,
                                                      className="strategy-input-checkbox"),
                                        html.Span("הרצה אוטומטית"),
                                    ]),
                                ]),
                            ]),
                            html.Div(id="strategy-inputs-container",
                                     children=_strategy_inputs_section(lab.ENGINES["sma_cross"]["code"])),
                        ]),
                        # dcc.Loading עוטף את שני ה-Output-ים של run_or_switch (למטה) -
                        # Dash מזהה לבד קריאת callback פעילה שמשפיעה על ילד עטוף ומציג
                        # ספינר אוטומטית. בלי זה, לחיצה על "Add to chart" לא נתנה שום
                        # משוב חזותי במשך כל משך הריצה (בקטסט על 7 שנות MNQ/1m יכול
                        # לקחת כ-3 דקות, backtesting.py מריץ בר-אחר-בר בפייתון, לא
                        # מוקטר) - בדיוק מה שנראה כאילו "הכפתור לא עושה כלום".
                        html.Div(id="tester-error", className="tester-error", hidden=True),
                        dcc.Loading(html.Div(id="multi-tf-table"), type="dot", color="#2962FF"),
                        dcc.Loading(html.Div(id="key-stats"), type="dot", color="#2962FF"),
                        dcc.Tabs(id="result-tabs", value="overview", className="result-tabs",
                                 children=[
                                     dcc.Tab(label="סקירה", value="overview",
                                             className="rtab", selected_className="rtab-sel"),
                                     dcc.Tab(label="ביצועים", value="summary",
                                             className="rtab", selected_className="rtab-sel"),
                                     dcc.Tab(label="עסקאות", value="trades",
                                             className="rtab", selected_className="rtab-sel"),
                                     dcc.Tab(label="חודשי", value="monthly",
                                             className="rtab", selected_className="rtab-sel"),
                                     dcc.Tab(label="מונטה קרלו", value="montecarlo",
                                             className="rtab", selected_className="rtab-sel"),
                                 ]),
                        # פילטר תקופה מעל גרף ה-Performance - מוצג רק בלשונית overview
                        # (ראו run_or_switch: Output("perf-period-bar","style")). Custom Range
                        # פותח שני שדות תאריך (perf-custom-range) - טוגל טהור ב-JS, בלי
                        # סבב לשרת (ראו clientside_callback למטה).
                        dcc.Store(id="perf-period", data="range"),
                        html.Div(id="perf-period-bar", className="perf-period-bar", style={"display": "none"}, children=[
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
                        html.Div(id="trade-filters", className="trade-filters", style={"display": "none"}, children=[
                            _fld("מיון", dcc.Dropdown(id="tr-sort", className="settings-dropdown opt-dd", clearable=False, searchable=False, value="time_desc",
                                                    options=[{"label": "אחרונות קודם", "value": "time_desc"}, {"label": "ראשונות קודם", "value": "time_asc"},
                                                             {"label": "הרווח הגדול ביותר", "value": "pnl_desc"}, {"label": "ההפסד הגדול ביותר", "value": "pnl_asc"},
                                                             {"label": "הארוכות ביותר", "value": "dur_desc"}])),
                            _fld("כיוון", dcc.Dropdown(id="tr-side", className="settings-dropdown", clearable=False, searchable=False, value="all",
                                                    options=[{"label": "הכל", "value": "all"}, {"label": "לונג", "value": "long"}, {"label": "שורט", "value": "short"}])),
                            _fld("תוצאה", dcc.Dropdown(id="tr-result", className="settings-dropdown", clearable=False, searchable=False, value="all",
                                                     options=[{"label": "הכל", "value": "all"}, {"label": "רווח", "value": "win"}, {"label": "הפסד", "value": "loss"}])),
                            _fld("סכום מינימלי ($)", dcc.Input(id="tr-min", type="number", value=0, min=0, step="any", className="num-input tiny", debounce=True)),
                        ]),
                        dcc.Loading(html.Div(id="result-body", className="result-body",
                                 children=_html(panels.empty(
                                     "בחר אסטרטגיה בבורר שלמעלה, כוונן פרמטרים ולחץ Enter או \"הרץ בדיקה\"."))),
                                    type="dot", color="#2962FF"),
                        # ניווט עמודים ל"List of Trades" - מוצג רק בלשונית trades וכשיש
                        # יותר מ-TRADES_PAGE_SIZE עסקאות (ראו run_or_switch/_trades_pagination_state).
                        dcc.Store(id="trades-page", data=0),
                        html.Div(id="trades-pagination", className="trades-pagination",
                                 style={"display": "none"}, children=[
                                     html.Button("‹ הקודם", id="trades-prev-btn", n_clicks=0,
                                                 className="trades-page-btn"),
                                     html.Span(id="trades-page-info", className="trades-page-info"),
                                     html.Button("הבא ›", id="trades-next-btn", n_clicks=0,
                                                 className="trades-page-btn"),
                                 ]),
                    ]),
                    html.Div(id="more-pane", style={"display": "none"}, className="rtl-pane", children=[
                        dcc.Tabs(id="more-tabs", value="editor", className="result-tabs", children=[
                            dcc.Tab(label="קוד", value="editor", className="rtab", selected_className="rtab-sel"),
                            dcc.Tab(label="הגדרות חשבון", value="settings", className="rtab", selected_className="rtab-sel"),
                            dcc.Tab(label="ביקורת נתונים", value="audit", className="rtab", selected_className="rtab-sel"),
                        ]),
                    ]),
                    html.Div(id="editor-pane", style={"display": "none"}, className="rtl-pane", children=[
                        html.Div(className="editor-row", children=[
                            html.Div("הקוד מגדיר את האסטרטגיה והפרמטרים שלה (שורות עם # input הופכות לשדות בבודק). "
                                     "שורת # strategy: בראש הקוד קובעת איזה מנוע מובנה רץ.", className="editor-hint"),
                            html.Div(className="editor-controls", children=[
                                html.Button("▶  הרץ", id="run-btn", n_clicks=0,
                                            className="run-btn",
                                            title="בקטסט על כל ההיסטוריה"),
                            ]),
                        ]),
                        html.Div("שים לב: בגרסה הנוכחית רצים רק המנועים המובנים (לפי שורת # strategy). "
                                 "קוד חופשי בפונקציות init/next עדיין אינו מורץ; שינוי הפרמטרים כן משפיע.",
                                 className="editor-note"),
                        dcc.Textarea(id="code-input", value=lab.ENGINES["sma_cross"]["code"], className="code-area", persistence=True, persistence_type="local",
                                     spellCheck=False),
                        html.Div(id="run-error", className="run-error"),
                    ]),
                    html.Div(id="settings-pane", style={"display": "none"}, className="rtl-pane", children=[
                        html.Div(className="settings-hint",
                                 children="הגדרות חשבון וביצוע. משפיעות על חישוב הרווח, הסליפג' והעמלות בריצה הבאה."),
                        html.Div(className="settings-grid", children=[
                            html.Div(className="settings-field", children=[
                                html.Span("הון התחלתי ($)", className="ctl-label"),
                                dcc.Input(id="account-value-input", type="number", value=100000,
                                          min=1000, className="num-input tiny", debounce=True),
                            ]),
                            html.Div(className="settings-field", children=[
                                html.Span("חוזים לעסקה", className="ctl-label"),
                                dcc.Input(id="contracts-input", type="number", value=1, min=1,
                                          step=1, className="num-input tiny", debounce=True),
                            ]),
                            html.Div(className="settings-field", children=[
                                html.Span("מכפיל חוזה", className="ctl-label"),
                                dcc.Input(id="multiplier-input", type="number", value=2, min=0,
                                          step=0.01, className="num-input tiny", debounce=True),
                            ]),
                            html.Div(className="settings-field", children=[
                                html.Span("סליפג' (טיקים)", className="ctl-label"),
                                dcc.Input(id="slippage-input", type="number", value=2, min=0,
                                          step=1, className="num-input tiny", debounce=True),
                            ]),
                            html.Div(className="settings-field", children=[
                                html.Span("עמלה לחוזה ($)", className="ctl-label"),
                                dcc.Input(id="settings-commission-input", type="number", value=1.0,
                                          min=0, step="any", className="num-input tiny", debounce=True),
                                html.Span("לצד, כולל עמלות בורסה. ברירת מחדל 1.00$ (שמרני; MNQ ב-IB בפועל כ-0.75$)", className="settings-hint"),
                            ]),
                            html.Div(className="settings-field", children=[
                                html.Span("סליפג' ביציאה בסטופ (טיקים)", className="ctl-label"),
                                dcc.Input(id="exit-slippage-input", type="number", value=3, min=0, step=1,
                                          className="num-input tiny", debounce=True),
                                html.Span("סטופ הוא פקודת שוק בתנועה ומחליק יותר מהכניסה", className="settings-hint"),
                            ]),
                            html.Div(className="settings-field", children=[
                                html.Span("מודל מילוי", className="ctl-label"),
                                dcc.Dropdown(id="fill-mode-input", className="settings-dropdown", clearable=False, searchable=False, value="realistic",
                                             options=[{"label": "ריאלי", "value": "realistic"}, {"label": "תרחיש גרוע", "value": "worst"},
                                                      {"label": "אופטימי (ישן)", "value": "optimistic"}]),
                            ]),
                            html.Div(className="settings-field", children=[
                                html.Span("סוג פקודה", className="ctl-label"),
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
                        html.Div(className="settings-hint",
                                 children="פרמטרי האסטרטגיה עצמה נמצאים בראש לשונית \"בודק אסטרטגיות\"."),
                    ]),
                    html.Div(id="audit-pane", style={"display": "none"}, className="rtl-pane", children=[
                        html.Div(className="pane-head", children=[
                            html.Div("ביקורת נתונים", className="pane-title"),
                            html.Div("מה הבקטסט באמת רץ עליו: תקינות קאש הדקה, פערים, קפיצות, וגלגולי חוזים. "
                                     "ביקורת על 2.5 מיליון נרות לוקחת כמה שניות.", className="pane-sub"),
                        ]),
                        html.Button("▶  הרץ ביקורת על הסימבול הנוכחי", id="audit-run-btn", n_clicks=0, className="run-btn"),
                        dcc.Loading(html.Div(id="audit-body", style={"marginTop": "12px"}), type="dot", color="#2962FF"),
                    ]),
                    html.Div(id="catalog-pane", style={"display": "none"}, className="rtl-pane",
                             children=_catalog_children()),
                    html.Div(id="optimize-pane", style={"display": "none"}, className="rtl-pane",
                             children=_optimizer_children()),
                    html.Div(id="history-pane", style={"display": "none"}, className="rtl-pane",
                             children=[html.Div(id="history-list"), html.Div(id="history-compare")]),
                    html.Div(id="paper-pane", style={"display": "none"}, className="rtl-pane", children=[
                        html.Div(className="pane-head", children=[
                            html.Div("מסחר בנייר", className="pane-title"),
                            html.Div("האסטרטגיה שבעורך רצה על נרות חיים מ-IB ורושמת כניסות ויציאות, בלי לשלוח פקודות. "
                                     "הלוגיקה זהה לבקטסט: מילוי בפתיחת הנר הבא, אותם סטופ ויעד. עסקאות נספרות מהנר הסגור הראשון אחרי הפתיחה.",
                                     className="pane-sub"),
                        ]),
                        html.Div(className="opt-card", children=[
                            html.Div(className="opt-row", children=[
                                html.Div(id="paper-strategy-label", className="opt-engine"),
                                html.Button("▶  התחל סשן בנייר", id="paper-start-btn", n_clicks=0, className="run-btn",
                                            title="משתמש בסימבול ובטיים-פריים שנבחרו למעלה ובפרמטרים שבבודק"),
                                html.Span(id="paper-msg", className="opt-status"),
                            ]),
                        ]),
                        dcc.Interval(id="paper-interval", interval=5000, n_intervals=0),
                        html.Div(id="paper-body"),
                    ]),
                ]),
            ]),
            html.Div(id="col-resizer", className="col-resizer", title="גרור לשינוי רוחב · לחיצה כפולה לכיווץ הפאנל"),
            html.Div(className="chart-pane", children=[
                html.Div(id="chart-container"),
                html.Div(id="chart-toolbar", className="chart-toolbar", children=[
                    html.Button("‹", id="ct-prev", className="ct-btn", title="עסקה קודמת (←)"),
                    html.Span("—", id="ct-counter", className="ct-counter", title="עסקה נוכחית / סה\"כ"),
                    html.Button("›", id="ct-next", className="ct-btn", title="עסקה הבאה (→)"),
                    html.Span(className="ct-sep"),
                    html.Button("⟲", id="ct-fit", className="ct-btn", title="איפוס זום (R)"),
                    html.Button("⏭", id="ct-now", className="ct-btn", title="קפיצה לעכשיו (N)"),
                    html.Button("⛶", id="ct-full", className="ct-btn", title="גרף במסך מלא (G)"),
                    html.Button("⇅", id="ct-layout", className="ct-btn", title="החלפת פריסה: גרף לצד הפאנל / גרף מעל הפאנל"),
                    html.Span(className="ct-sep"),
                    html.Button("▶|", id="ct-replay", className="ct-btn", title="צעד אחר צעד (P): מסתיר את העתיד ומתקדם נר-נר מהעסקה הנבחרת"),
                    html.Button("📷", id="ct-shot", className="ct-btn", title="צילום הגרף ללוח (C), להדבקה בוואטסאפ"),
                    html.Span(className="ct-sep"),
                    html.Button("▤", id="ct-eq", className="ct-btn on", title="רצועת עקומת הון (E)"),
                    html.Button("◐", id="ct-sess", className="ct-btn on", title="הצללת סשן רגיל של ארה\"ב (S)"),
                    html.Button("▦", id="ct-ctx", className="ct-btn on", title="טווח הבדיקה וחלונות Walk-forward"),
                    html.Span(className="ct-sep"),
                    html.Button("─", id="ct-hline", className="ct-btn", title="קו אופקי (H): לחיצה על הגרף"),
                    html.Button("╱", id="ct-tline", className="ct-btn", title="קו מגמה (T): שתי לחיצות על הגרף"),
                    html.Button("✕", id="ct-clear", className="ct-btn", title="מחיקת כל הקווים שציירת"),
                ]),
                html.Div(id="chart-datawin", className="chart-datawin"),
                html.Div(id="chart-tooltip", className="chart-tooltip", style={"display": "none"}),
                html.Div(id="equity-strip", className="equity-strip"),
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
    title="Strategy Lab",
    external_stylesheets=[
        "https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;600;700&display=swap",
    ],
    external_scripts=[
        # גרסה מוצמדת בכוונה: גרסה צפה עלולה לקפוץ ל-major חדש ולשבור את ה-API.
        "https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"
    ],
)
app.layout = build_layout()


@app.server.errorhandler(Exception)
def _api_errors(exc):
    """נתיבי /api/* מחזירים JSON 400 על קלט לא תקין (epoch ענק, nan, סימבול חסר) במקום דף HTML 500;
    כל השאר ממשיך כרגיל (Dash מטפל בשגיאות ה-callbacks שלו בעצמו)."""
    if not flask.request.path.startswith("/api/"):
        raise exc
    if isinstance(exc, (ValueError, KeyError, TypeError, OverflowError, NotImplementedError, pd.errors.OutOfBoundsDatetime)):
        return flask.jsonify({"error": "bad request", "detail": str(exc)[:200]}), 400
    print(f"[api] {flask.request.path}: {exc!r}", flush=True)
    return flask.jsonify({"error": "internal", "detail": str(exc)[:200]}), 500

app.clientside_callback(
    """function(p) { if (p && window.__pendingRun) window.__pendingRun(); return window.dash_clientside.no_update; }""",
    Output("pending-run", "data", allow_duplicate=True), Input("pending-run", "data"), prevent_initial_call=True,
)
app.clientside_callback(
    """function(tf) { var order = %s; return order.map(function(t){ return t === tf ? "tf-btn active" : "tf-btn"; }); }""" % json.dumps(list(TIMEFRAME_ORDER)),
    Output({"type": "tf-btn", "tf": ALL}, "className", allow_duplicate=True), Input("tf-store", "data"), prevent_initial_call="initial_duplicate",
)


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
    from_cache_note = ""
    try:
        df = load_ohlcv_preferring_1m_cache(symbol, timeframe, days=INITIAL_DAYS[timeframe], extended_hours=True)
    except DataError as exc:
        # IB לא זמין (Gateway סגור / API כבוי): מציגים את הקאש המקומי במקום גרף שחור.
        cached = load_full_history(symbol, timeframe, extended_hours=True)
        if cached is None or cached.empty:
            return no_update, str(exc), "status error"
        cutoff = cached.index[-1] - pd.Timedelta(days=INITIAL_DAYS[timeframe])
        df = cached[cached.index >= cutoff]
        from_cache_note = " · מהקאש (IB מנותק)"

    _FRAMES[(symbol, timeframe)] = df
    _R().pop("last", None)
    live.subscribe(symbol, timeframe)  # מעביר את מנוי ה-streaming לסימבול/טיים-פריים החדשים
    years = (df.index.max() - df.index.min()).days / 365.25
    status = (f"{len(df):,} bars · {df.index.min():%b %d, %Y} → {df.index.max():%b %d, %Y} "
              f"({years:.1f}y){from_cache_note}")
    return build_payload(df, symbol, timeframe), status, ("status warn" if from_cache_note else "status")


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
    from dashboard.data import now_source_naive
    now = now_source_naive()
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
    העסקאות עצמן נשארות בזיכרון השרת (_R()["last"]) לכל אורך החיים של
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

    saved = _R().get("last")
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


# ------------------------------------------------------ ספריית אסטרטגיות (Pine Editor)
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
    לזה בכל פתיחה של התפריט ליד לשונית Pine Editor."""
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
    Output("editor-pane", "style"),
    Output("settings-pane", "style"),
    Output("catalog-pane", "style"),
    Output("optimize-pane", "style"),
    Output("history-pane", "style"),
    Output("paper-pane", "style"),
    Output("more-pane", "style"),
    Output("audit-pane", "style"),
    Input("panel-tabs", "value"), Input("more-tabs", "value"),
)
def switch_panel_tab(tab, more):
    show, hide = {"display": "block"}, {"display": "none"}
    in_more = tab == "more"
    return (
        show if tab == "tester" else hide,
        show if (in_more and more == "editor") else hide,
        show if (in_more and more == "settings") else hide,
        show if tab == "catalog" else hide,
        show if tab == "optimize" else hide,
        show if tab == "history" else hide,
        show if tab == "paper" else hide,
        show if in_more else hide,
        show if (in_more and more == "audit") else hide,
    )


@callback(
    Output("strategy-inputs-container", "children"),
    Input("code-input", "value"),
)
def update_strategy_inputs(code):
    """מרענן את "Strategy Inputs" (לשונית Settings) בכל שינוי בקוד ה-Pine Editor -
    ראו _strategy_inputs_section. שים לב: זה בונה את השדות מחדש מהערכים
    שבטקסט הקוד עצמו, כך שעריכת ערך שדה ואז שינוי חלק *אחר* של הקוד תאפס אותו
    שדה בחזרה לברירת המחדל שבטקסט - מגבלה מוכרת, לא נפתרה כאן."""
    return _strategy_inputs_section(code or "")


def _trades_pagination_state(tab: str, trade_count: int, page: int):
    """סטייל/טקסט ניווט העמודים ל"List of Trades" - מוצג רק בלשונית הזו, ורק
    כשבאמת יש יותר מעמוד אחד."""
    if tab != "trades" or trade_count <= TRADES_PAGE_SIZE:
        return {"display": "none"}, ""
    n_pages = max(1, -(-trade_count // TRADES_PAGE_SIZE))  # ceil division
    return ({"display": "flex"},
            f"עמוד {page + 1} מתוך {n_pages} · {trade_count:,} עסקאות")


def _perf_period_bar_style(tab: str):
    """פילטר התקופה רלוונטי רק לגרף ה-Overview - מוסתר בשאר הלשוניות."""
    return {"display": "none"}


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
    """כרטיסי ה-KPI בראש התוצאות (results.kpi_tiles). פילטר התקופה הישן בוטל -
    הטווח נבחר לפני הריצה בסרגל העבודה."""
    return results.kpi_tiles(stats, cash, baseline=_R().get("baseline"))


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
    State("bt-range", "value"),
    prevent_initial_call=True,
)
def run_or_switch(_window_data, result_tab, _prev_n, _next_n, period, custom_from, custom_to,
                   symbol, timeframe, _code,
                   account_value, contracts, multiplier, slippage_ticks,
                   commission_per_contract, order_type,
                   strategy_input_values, strategy_input_ids, current_page, bt_range="all"):
    """מריץ בקטסט על כל ההיסטוריה (run-window-store, מ-"Add to chart" - כן, למרות
    השם: לפי בקשה מפורשת "Add to chart" רץ תמיד על כל הקאש), או רק מציג תוצאות
    שכבר קיימות ב-_R()["last"] אחרי החלפת לשונית-תוצאות רגילה/דפדוף בטבלת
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

    # מגן מפני race condition (מאיתי): החלפת אסטרטגיה מהספרייה משנה את code-input
    # ואת run-window-store כמעט יחד, ולפעמים שדות-הקלט ב-State עדיין שייכים
    # לאסטרטגיה הקודמת. אם קבוצת השמות לא תואמת לקוד הנוכחי - מתעלמים מהם
    # ומשתמשים בברירות-המחדל של המנוע.
    current_input_names = {item["name"] for item in parse_strategy_inputs(_code)}
    provided_names = {id_dict.get("name") for id_dict in strategy_input_ids if isinstance(id_dict, dict)}
    if provided_names and current_input_names != provided_names:
        strategy_overrides = {}

    # בוחרים איזה מנוע וקטורי להריץ לפי שורת-הסימון הראשונה בקוד (# strategy:
    # <key>) - לא מריצים את הקוד עצמו. בלי סימון (DEFAULT_CODE, או אסטרטגיה
    # ישנה שנשמרה לפני התכונה הזו) - ברירת המחדל היא חציית-SMA, כמו קודם.
    builtin_key = lab.engine_key_for_code(_code)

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
        df_backtest, range_label = lab.slice_range(df_backtest, bt_range, _window_data, from_display_epoch)
        if df_backtest is None or len(df_backtest) < 50:
            return (no_update, no_update, no_update, "אין מספיק נרות בטווח שנבחר", no_update,
                    no_update, no_update, no_update, no_update)
        print(f"[backtest] source={source} (button='Add to chart') "
              f"symbol={symbol} timeframe={timeframe} "
              f"Backtest running on {len(df_backtest):,} bars from "
              f"{df_backtest.index.min():%Y-%m-%d} to {df_backtest.index.max():%Y-%m-%d}", flush=True)
        common_kwargs = _common_settings(cash, size, multiplier, slippage_ticks, commission_per_contract, order_type)
        try:
            stats = lab.run_engine(builtin_key, df_backtest, common_kwargs, strategy_overrides)
        except StrategyCompileError as exc:
            # ריצה שנכשלה לא משאירה על המסך את התוצאה של האסטרטגיה הקודמת (ממצא QA D6):
            # מנקים סיכום/תווית, ומציגים את השגיאה במקום אריחי ה-KPI, עם הכוונה כשאפשר.
            msg = str(exc)
            if "RTH" in msg:
                msg += " · האסטרטגיה צריכה ימי מסחר רגילים שלמים: נסה טיים-פריים 1m או 5m וטווח \"כל ההיסטוריה\"."
            _R()["last_summary"] = None
            _R()["last_label"] = f"הריצה נכשלה · {lab.ENGINES[builtin_key]['title']} · {symbol} {timeframe}"
            return (no_update, html.Div(msg, className="run-error kpi-error"), no_update, msg, no_update,
                    no_update, no_update, no_update, no_update)
        _R()["last"] = (stats, cash, symbol, timeframe)
        _R()["last_range"] = (df_backtest.index[0], df_backtest.index[-1])
        _R().pop("wf", None)
        try:
            _q = lab.quick_stats(stats, cash); _tr = stats.get("_trades")
            _eq = _tr["PnL"].cumsum() if _tr is not None and len(_tr) else None
            _dd = float((_eq - _eq.cummax()).min()) if _eq is not None else 0.0
            _R()["last_summary"] = {"key": builtin_key, "timeframe": timeframe, "range": range_label, "net": _q["net"], "pf": _q["pf"],
                                        "stamp": {"key": builtin_key, "timeframe": timeframe, "bt_range": bt_range, "symbol": symbol,
                                                  "params": {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in strategy_overrides.items()}},
                                        "trades": _q["trades"], "max_dd": _dd, "ratio": (_q["net"] / -_dd) if _dd < 0 else float("nan"),
                                        "verdict": lab.verdict(_tr, cash, float(multiplier or 1), size, df_backtest.index[0], df_backtest.index[-1])}
        except Exception as _exc:   # פסק הדין לא יפיל ריצה
            print(f"[verdict] {_exc!r}", flush=True)
        rec = lab.record_run(key=builtin_key, symbol=symbol, timeframe=timeframe, range_label=range_label,
                             params=strategy_overrides, stats=stats, cash=cash)
        _R()["last_label"] = (f"ריצה #{rec['id']} · {rec['title']} · {symbol} {timeframe} · "
                                  f"{range_label} · {len(df_backtest):,} נרות · {rec['at']}")
        _R().setdefault("by_engine", {})[builtin_key] = {
            "verdict": (_R().get("last_summary") or {}).get("verdict"),
            "symbol": symbol, "timeframe": timeframe, "at": pd.Timestamp.now().strftime("%d/%m %H:%M"),
            "stats": lab.quick_stats(stats, cash), "params": dict(strategy_overrides),
        }
        trade_count = results.filtered_count(stats, _R().get("trade_filter"))
        # לא שולחים סימונים כאן בכלל - assets/chart.js מבקש אותם לפי דרישה
        # דרך /api/markers ברגע שהוא רואה backtestReady, על הטווח הנראה כרגע
        # בגרף, ואז שוב בכל שינוי טווח (בדיוק כמו LOD לנרות עצמם).
        payload = {"symbol": symbol, "timeframe": timeframe, "candles": [], "volume": [],
                   "markers": [], "backtestReady": True}
        page = 0
        pag_style, page_info = _trades_pagination_state(result_tab, trade_count, page)
        # אחרי הרצה עוברים אוטומטית ללשונית התוצאות — זה מה שרוצים לראות עכשיו.
        hints = []
        eng_tf = lab.ENGINES[builtin_key].get("timeframe")
        if trade_count == 0 and eng_tf and eng_tf != timeframe:
            hints.append(f"0 עסקאות: האסטרטגיה מיועדת לנרות {eng_tf}, והריצה הייתה על {timeframe}.")
        empty = [lab.param_en(k) for k, v in strategy_overrides.items() if v is None]
        if empty:
            hints.append("שדות ריקים רצו עם ברירת המחדל: " + ", ".join(empty) + ".")
        return (payload, _key_stats_body(stats, cash, period, custom_from, custom_to),
                _result_body(result_tab, stats, cash, page=page,
                             period=period, custom_from=custom_from, custom_to=custom_to),
                (html.Div(" ".join(hints), className="run-hint") if hints else ""), "tester", page, pag_style, page_info, perf_bar_style)

    saved = _R().get("last")
    if not saved:
        return (no_update, no_update, no_update, no_update, no_update,
                no_update, no_update, no_update, no_update)
    stats, cash, _saved_symbol, _saved_timeframe = saved
    trade_count = results.filtered_count(stats, _R().get("trade_filter"))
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
        return results.performance_table(stats, cash)
    if tab == "trades":
        return results.trades_table(stats, page=page, page_size=TRADES_PAGE_SIZE, flt=_R().get("trade_filter"))
    if tab == "monthly":
        return results.monthly(stats, cash)
    if tab == "montecarlo":
        return results.monte_carlo_view(stats, cash)
    return results.overview(stats, cash)



# ================================================================ מעבדת אסטרטגיות (lab.py)
def _opt_param_options(code: str):
    key = lab.engine_key_for_code(code)
    present = {it["name"] for it in parse_strategy_inputs(code or "")}
    opts = [{"label": lab.param_label(name), "value": name}
            for name, _p, caster, _d in lab.engine_params(key)
            if caster is not None and name in present]
    return key, opts


@callback(
    Output("opt-p1", "options"), Output("opt-p2", "options"),
    Output("opt-p1", "value"), Output("opt-engine-label", "children"),
    Output("wb-title", "children"), Output("paper-strategy-label", "children"),
    Output("strategy-select", "value"), Output("engine-key", "children"),
    Input("code-input", "value"),
)
def refresh_opt_params(code):
    key, opts = _opt_param_options(code)
    first = opts[0]["value"] if opts else None
    title = lab.ENGINES[key]["title"]
    return opts, opts, first, f"אסטרטגיה בעורך: {title}", title, f"אסטרטגיה: {title}", key, key


def _suggest_range(name, code):
    """טווח התחלתי סביר סביב הערך שבקוד: חצי עד כפול, בכ-8 צעדים."""
    if not name:
        return None, None, None
    cur = lab.code_overrides(code).get(name)
    if not isinstance(cur, (int, float)) or isinstance(cur, bool):
        return None, None, None
    cur = float(cur)
    if cur == 0:
        return 0, 10, 1
    lo, hi = cur * 0.5, cur * 2.0
    step = (hi - lo) / 8
    if float(cur).is_integer() and cur >= 4:
        lo, hi, step = int(round(lo)), int(round(hi)), max(1, int(round(step)))
    else:
        step = round(step, 3)
    return lo, hi, step


@callback(
    Output("opt-p1-min", "value"), Output("opt-p1-max", "value"), Output("opt-p1-step", "value"),
    Input("opt-p1", "value"), State("code-input", "value"),
)
def suggest_p1_range(name, code):
    return _suggest_range(name, code)


@callback(
    Output("opt-p2-min", "value"), Output("opt-p2-max", "value"), Output("opt-p2-step", "value"),
    Input("opt-p2", "value"), State("code-input", "value"),
)
def suggest_p2_range(name, code):
    return _suggest_range(name, code)


@callback(
    Output("opt-results", "children"), Output("opt-store", "data"), Output("opt-status", "children"),
    Input("opt-run-btn", "n_clicks"),
    State("code-input", "value"), State("symbol-input", "value"), State("tf-store", "data"),
    State("account-value-input", "value"), State("contracts-input", "value"),
    State("multiplier-input", "value"), State("slippage-input", "value"),
    State("settings-commission-input", "value"), State("order-type-input", "value"),
    State({"type": "strategy-input", "name": ALL}, "value"),
    State({"type": "strategy-input", "name": ALL}, "id"),
    State("opt-p1", "value"), State("opt-p1-min", "value"), State("opt-p1-max", "value"), State("opt-p1-step", "value"),
    State("opt-p2", "value"), State("opt-p2-min", "value"), State("opt-p2-max", "value"), State("opt-p2-step", "value"),
    State("bt-range", "value"),
    prevent_initial_call=True,
)
def run_optimizer(n_clicks, code, symbol, timeframe, account_value, contracts, multiplier, slippage_ticks,
                  commission, order_type, in_vals, in_ids, p1, p1_lo, p1_hi, p1_st, p2, p2_lo, p2_hi, p2_st,
                  bt_range="all"):
    if not n_clicks:
        return no_update, no_update, no_update
    symbol = (symbol or "").strip().upper()
    key = lab.engine_key_for_code(code)
    grid = {}
    if p1:
        vals = lab.value_grid(p1_lo, p1_hi, p1_st)
        if not vals:
            return html.Div("פרמטר 1: " + lab.grid_error(p1_lo, p1_hi, p1_st), className="run-error"), no_update, ""
        grid[p1] = vals
    if p2 and p2 != p1:
        vals = lab.value_grid(p2_lo, p2_hi, p2_st)
        if not vals:
            return html.Div("פרמטר 2: " + lab.grid_error(p2_lo, p2_hi, p2_st), className="run-error"), no_update, ""
        grid[p2] = vals
    if not grid:
        return html.Div("בחר לפחות פרמטר אחד.", className="run-error"), no_update, ""
    df = load_full_history(symbol, timeframe, extended_hours=True)
    if df is None:
        df = _FRAMES.get((symbol, timeframe))
    if df is None:
        return html.Div("טען נתונים קודם (בחר סימבול וטיים-פריים למעלה).", className="run-error"), no_update, ""
    df, range_label = lab.slice_range(df, "all" if bt_range == "chart" else bt_range, None)
    overrides = lab.code_overrides(code)
    overrides.update({
        id_dict.get("name"): (bool(val) if isinstance(val, list) else val)
        for val, id_dict in zip(in_vals, in_ids) if isinstance(id_dict, dict) and id_dict.get("name")
    })
    common = _common_settings(account_value, contracts, multiplier, slippage_ticks, commission, order_type)
    res = lab.optimize(key, df, common, overrides, grid)
    rows = res["rows"]
    if not rows:
        return html.Div("לא התקבלו תוצאות.", className="run-error"), no_update, ""
    header = [html.Th(lab.param_en(n), title=f"{lab.param_he(n)} ({n})") for n in res["names"]] + [
        html.Th("עסקאות"), html.Th("זכייה %"), html.Th("PF"), html.Th("רווח נקי"), html.Th("DD %"),
        html.Th("מחוץ למדגם: רווח"), html.Th("מחוץ למדגם: PF"), html.Th("")]
    body = []
    for i, r in enumerate(rows[:60]):
        a, b = r["in"], r["out"]
        body.append(html.Tr(className=("opt-best" if i == 0 else ""), children=(
            [html.Td(f"{v:g}") for v in r["params"].values()] + [
                html.Td(a["trades"]), html.Td(f"{a['win_rate']:.0f}"), html.Td(f"{a['pf']:.2f}"),
                html.Td(_fmt_money(a["net"]), className=("pos" if a["net"] > 0 else "neg")),
                html.Td(f"{a['max_dd_pct']:.1f}"),
                html.Td(_fmt_money(b["net"]), className=("pos" if b["net"] > 0 else "neg")),
                html.Td(f"{b['pf']:.2f}"),
                html.Td(html.Button("החל", id={"type": "opt-apply", "index": i}, n_clicks=0, className="cat-btn")),
            ])))
    extra = (f" · {len(res.get('skipped', []))} שילובים דולגו ({res['skipped'][0][1][:60]})" if res.get("skipped") else "") + \
            (f" · פרמטר לא מוכר למנוע: {', '.join(res['unknown_params'])}" if res.get("unknown_params") else "")
    note = (f"{res['n_combos']} שילובים ב-{res['seconds']:.1f} שניות · {symbol} {timeframe} · {range_label}{extra} · "
            f"במדגם {res['in_from']} עד {res['in_to']} · מחוץ למדגם {res['out_from']} עד {res['out_to']}"
            + (" · נחתך ל-400 שילובים, צמצם את הטווח" if res["truncated"] else ""))
    table = html.Table(className="opt-table", children=[html.Thead(html.Tr(header)), html.Tbody(body)])
    store = [r["params"] for r in rows[:60]]
    heat = None
    if len(res["names"]) == 2:
        n1, n2 = res["names"]
        xs = sorted({r["params"][n1] for r in rows}); ys = sorted({r["params"][n2] for r in rows})
        z_out = [[next((r["out"]["pf"] for r in rows if r["params"][n1] == x and r["params"][n2] == y), None) for x in xs] for y in ys]
        z_in = [[next((r["in"]["pf"] for r in rows if r["params"][n1] == x and r["params"][n2] == y), None) for x in xs] for y in ys]
        import plotly.graph_objects as go
        fig = go.Figure()
        for name, z, vis in (("מחוץ למדגם", z_out, True), ("בתוך המדגם", z_in, False)):
            fig.add_trace(go.Heatmap(z=z, x=[f"{x:g}" for x in xs], y=[f"{y:g}" for y in ys], zmid=1.0, colorscale="RdYlGn", zmin=0.6, zmax=1.6,
                                     visible=vis, name=name, hovertemplate=f"{lab.param_en(n1)}=%{{x}}<br>{lab.param_en(n2)}=%{{y}}<br>PF %{{z:.2f}}<extra>{name}</extra>"))
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=36, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#C8CDD6", size=11), xaxis_title=lab.param_en(n1), yaxis_title=lab.param_en(n2),
                          updatemenus=[dict(type="buttons", direction="right", x=0, y=1.18, xanchor="left",
                                            buttons=[dict(label="PF מחוץ למדגם", method="update", args=[{"visible": [True, False]}]),
                                                     dict(label="PF בתוך המדגם", method="update", args=[{"visible": [False, True]}])])])
        heat = html.Div([html.Div("מפת חום: אזור רחב וירוק עדיף על תא בודד בהיר", className="pane-sub"),
                         dcc.Graph(figure=fig, config={"displayModeBar": False})], className="opt-heat")
    return [html.Div(note, className="opt-note"), heat, html.Div(table, className="opt-table-wrap")], store, ""


@callback(
    Output("code-input", "value", allow_duplicate=True),
    Output("panel-tabs", "value", allow_duplicate=True),
    Output("opt-status", "children", allow_duplicate=True),
    Input({"type": "opt-apply", "index": ALL}, "n_clicks"),
    State("opt-store", "data"), State("code-input", "value"),
    prevent_initial_call=True,
)
def apply_optimized(n_clicks_list, store, code):
    trig = callback_context.triggered_id
    if not isinstance(trig, dict) or not any(n for n in n_clicks_list if n):
        return no_update, no_update, no_update
    idx = trig.get("index")
    if store is None or idx is None or idx >= len(store):
        return no_update, no_update, no_update
    return lab.apply_inputs_to_code(code, store[idx]), "tester", "הערכים הוחלו בכרטיסי הפרמטרים. לחץ \"הרץ בדיקה\" להרצה מלאה."


@callback(
    Output("catalog-pane", "children", allow_duplicate=True),
    Input({"type": "ver-fav", "name": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def toggle_favorite(n_clicks_list):
    trig = callback_context.triggered_id
    if not isinstance(trig, dict) or not any(n for n in n_clicks_list if n):
        return no_update
    with _STRATEGIES_LOCK:
        allv = _load_strategies(); user = [x for x in allv if x.get("name") not in _BUILTIN_STRATEGY_NAMES]
        for x in user:
            if x.get("name") == trig.get("name"):
                x.setdefault("settings", {})["favorite"] = not bool(x["settings"].get("favorite"))
        _save_strategies(user)
    return _catalog_children()


@callback(
    Output("version-select", "value", allow_duplicate=True),
    Input({"type": "catalog-version", "name": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def catalog_version(n_clicks_list):
    trig = callback_context.triggered_id
    if not isinstance(trig, dict) or not any(n for n in n_clicks_list if n):
        return no_update
    return trig.get("name")


@callback(
    Output("code-input", "value", allow_duplicate=True),
    Output("panel-tabs", "value", allow_duplicate=True),
    Output("tf-store", "data", allow_duplicate=True), Output({"type": "tf-btn", "tf": ALL}, "className", allow_duplicate=True),
    Output("pending-run", "data"),
    Input({"type": "catalog-load", "key": ALL}, "n_clicks"),
    Input({"type": "catalog-run", "key": ALL}, "n_clicks"),
    State("tf-store", "data"),
    prevent_initial_call=True,
)
def catalog_action(load_clicks, run_clicks, cur_tf):
    """טעינה מהכרטיס מביאה גם את הטיים-פריים של האסטרטגיה; "טען והרץ" מסמן ריצה
    שתתבצע (assets/hotkeys.js) אחרי שהגרף עבר לטיים-פריים הזה."""
    NU = no_update
    trig = callback_context.triggered_id
    if not isinstance(trig, dict) or not (any(n for n in load_clicks if n) or any(n for n in run_clicks if n)):
        return NU, NU, NU, [NU] * len(TIMEFRAME_ORDER), NU
    key = trig.get("key")
    if key not in lab.ENGINES:
        return NU, NU, NU, [NU] * len(TIMEFRAME_ORDER), NU
    code = lab.ENGINES[key]["code"]; tf = lab.ENGINES[key].get("timeframe") or cur_tf
    classes = ["tf-btn active" if t == tf else "tf-btn" for t in TIMEFRAME_ORDER]
    pending = {"n": int(time.time() * 1000)} if trig.get("type") == "catalog-run" else NU
    return code, "tester", tf, classes, pending


@callback(
    Output("catalog-pane", "children"),
    Input("panel-tabs", "value"),
    prevent_initial_call=True,
)
def refresh_catalog(tab):
    if tab != "catalog":
        return no_update
    return _catalog_children()



# ---------------------------------------------------------------- שלב 2: סרגל עבודה + היסטוריה
@callback(
    Output("multi-tf-table", "children"),
    Input("multi-run-btn", "n_clicks"),
    State("code-input", "value"), State("symbol-input", "value"), State("tf-multi", "value"),
    State("account-value-input", "value"), State("contracts-input", "value"), State("multiplier-input", "value"),
    State("slippage-input", "value"), State("settings-commission-input", "value"), State("order-type-input", "value"),
    State({"type": "strategy-input", "name": ALL}, "value"), State({"type": "strategy-input", "name": ALL}, "id"),
    State("bt-range", "value"),
    prevent_initial_call=True,
)
def run_multi_timeframe(n, code, symbol, tfs, account_value, contracts, multiplier, slippage_ticks, commission, order_type, in_vals, in_ids, bt_range):
    if not n:
        return no_update
    if not tfs:
        return html.Div("סמן לפחות טיים-פריים אחד ליד הכפתור.", className="settings-hint")
    symbol = (symbol or "").strip().upper(); key = lab.engine_key_for_code(code)
    overrides = lab.code_overrides(code)
    overrides.update({d.get("name"): (bool(v) if isinstance(v, list) else v) for v, d in zip(in_vals, in_ids) if isinstance(d, dict) and d.get("name")})
    cash = float(account_value or 100_000); size = float(contracts or 1)
    common = _common_settings(cash, size, multiplier, slippage_ticks, commission, order_type)
    rows = []
    for tf in [t for t in TIMEFRAME_ORDER if t in (tfs or [])]:
        df = load_full_history(symbol, tf, extended_hours=True)
        if df is None:
            rows.append(html.Tr([html.Td(tf), html.Td("אין נתונים", colSpan=7)])); continue
        df, _label = lab.slice_range(df, "all" if bt_range == "chart" else bt_range, None)
        try:
            st = lab.run_engine(key, df, common, overrides)
        except StrategyCompileError as exc:
            rows.append(html.Tr([html.Td(tf), html.Td(str(exc), colSpan=7, className="muted")])); continue
        q = lab.quick_stats(st, cash); tr = st.get("_trades")
        eq = tr["PnL"].cumsum() if tr is not None and len(tr) else None
        dd = float((eq - eq.cummax()).min()) if eq is not None else 0.0
        v = lab.verdict(tr, cash, float(multiplier or 1), size, df.index[0], df.index[-1])
        pill, tip = _verdict_pill(v)
        rows.append(html.Tr([html.Td(tf, className="metric"), html.Td(q["trades"]), html.Td(_fmt_money(q["net"]), className=("pos" if q["net"] > 0 else "neg")),
                             html.Td(f"{q['pf']:.2f}"), html.Td(_fmt_money(dd), className="neg"), html.Td(f"{(q['net'] / -dd) if dd < 0 else float('nan'):.1f}"),
                             html.Td(f"{v['oos_pf']:.2f}"), html.Td(pill, title=tip)]))
    head = html.Tr([html.Th("טיים-פריים"), html.Th("עסקאות"), html.Th("רווח נקי"), html.Th("PF"), html.Th("ירידה מקס'"), html.Th("רווח/ירידה"), html.Th("PF מחוץ למדגם"), html.Th("פסק דין")])
    return html.Div(className="table-wrap", children=html.Table(className="perf-table multi-tf", children=[html.Thead(head), html.Tbody(rows)]))


@callback(
    Output("run-btn", "n_clicks", allow_duplicate=True),
    Input("tester-run-btn", "n_clicks"), State("run-btn", "n_clicks"),
    prevent_initial_call=True,
)
def tester_run(n, run_n):
    if not n:
        return no_update
    return (run_n or 0) + 1


@callback(Output("run-label", "children"), Input("key-stats", "children"), prevent_initial_call=True)
def show_run_label(_):
    return _R().get("last_label", "")


def _history_list_children():
    if not lab.RUN_HISTORY:
        return html.Div(className="empty-state", children=[
            html.Div("עדיין אין ריצות", className="empty-title"),
            html.Div("כל לחיצה על \"הרץ בדיקה\" או \"טען והרץ\" נרשמת כאן, ואפשר להשוות בין ריצות.", className="empty-sub")])
    header = html.Tr([html.Th("השווה"), html.Th("#"), html.Th("שעה"), html.Th("אסטרטגיה"), html.Th("סימבול"),
                      html.Th("טווח"), html.Th("עסקאות"), html.Th("זכייה %"), html.Th("PF"), html.Th("רווח נקי"),
                      html.Th("DD %"), html.Th("פרמטרים"), html.Th("")])
    rows = []
    for r in lab.RUN_HISTORY:
        q = r["q"]
        params = " · ".join(f"{lab.param_en(k)}: {lab.fmt_value(v)}" for k, v in r["params"].items())
        rows.append(html.Tr(**{"data-run": r["id"]}, children=[
            html.Td(dcc.Checklist(id={"type": "hist-sel", "index": r["id"]}, options=[{"label": "", "value": "on"}],
                                  value=[], className="hist-sel")),
            html.Td(f"#{r['id']}"), html.Td(r["at"]), html.Td(r["title"]),
            html.Td(f"{r['symbol']} {r['timeframe']}"), html.Td(r["range"]),
            html.Td(q["trades"]), html.Td(f"{q['win_rate']:.0f}"), html.Td(f"{q['pf']:.2f}"),
            html.Td(_fmt_money(q["net"]), className=("pos" if q["net"] > 0 else "neg")),
            html.Td(f"{q['max_dd_pct']:.1f}"),
            html.Td(params, className="params", title=params),
            html.Td([html.Button("טען", id={"type": "hist-load", "index": r["id"]}, n_clicks=0, className="cat-btn"),
                     " ",
                     html.Button("✕", id={"type": "hist-del", "index": r["id"]}, n_clicks=0, className="cat-btn",
                                 title="מחיקה מההיסטוריה")]),
        ]))
    return [
        html.Div(className="pane-head", children=[
            html.Div("היסטוריית ריצות", className="pane-title"),
            html.Div("סמן עד 3 ריצות בעמודה \"השווה\" כדי לראות אותן זו לצד זו. \"טען\" מחזיר את הקוד והפרמטרים לעורך.",
                     className="pane-sub"),
        ]),
        html.Div(html.Table(className="hist-table", children=[html.Thead(header), html.Tbody(rows)]),
                 className="opt-table-wrap"),
    ]


@callback(
    Output("history-list", "children"),
    Input("panel-tabs", "value"), Input("key-stats", "children"),
    Input({"type": "hist-del", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def refresh_history(tab, _stats, del_clicks):
    trig = callback_context.triggered_id
    if isinstance(trig, dict) and trig.get("type") == "hist-del":
        if any(n for n in del_clicks if n):
            lab.delete_run(trig.get("index"))
        return _history_list_children()
    if tab != "history" and trig == "panel-tabs":
        return no_update
    return _history_list_children()


@callback(
    Output("history-compare", "children"),
    Input({"type": "hist-sel", "index": ALL}, "value"),
    State({"type": "hist-sel", "index": ALL}, "id"),
    prevent_initial_call=True,
)
def compare_runs(values, ids):
    chosen = [i["index"] for v, i in zip(values, ids) if v]
    recs = [lab.get_run(rid) for rid in chosen[:3]]
    recs = [r for r in recs if r]
    if not recs:
        return ""
    metrics = [("רווח נקי", lambda r: _fmt_money(r["q"]["net"]), lambda r: r["q"]["net"]),
               ("תשואה %", lambda r: f"{r['q']['ret_pct']:.1f}%", lambda r: r["q"]["ret_pct"]),
               ("קנה והחזק %", lambda r: f"{r['bh']:.1f}%", None),
               ("עסקאות", lambda r: str(r["q"]["trades"]), None),
               ("זכייה %", lambda r: f"{r['q']['win_rate']:.0f}%", None),
               ("Profit Factor", lambda r: f"{r['q']['pf']:.2f}", None),
               ("Drawdown מקסימלי", lambda r: f"{r['q']['max_dd_pct']:.1f}%", None),
               ("רווח ממוצע לעסקה", lambda r: _fmt_money(r["q"]["avg_trade"]), lambda r: r["q"]["avg_trade"])]
    cols = []
    for r in recs:
        rows = [html.Div(className="cmp-row", children=[
            html.Span(label), html.Span(fmt(r), className=("" if sign is None else ("pos" if sign(r) > 0 else "neg")))])
            for label, fmt, sign in metrics]
        cols.append(html.Div(className="cmp-col", children=[
            html.Div(f"#{r['id']} {r['title']}", className="cmp-title"),
            html.Div(f"{r['symbol']} {r['timeframe']} · {r['range']} · {r['at']}", className="cat-result-when"),
        ] + rows))
    fig = lab.compare_figure(recs)
    has_curves = any(r.get("trades") is not None for r in recs)
    return [html.Div(className="cmp-grid", children=cols),
            dcc.Graph(figure=fig, config={"displayModeBar": False}, style={"height": "280px"}) if has_curves
            else html.Div("עקומת ההון נשמרת רק ל-12 הריצות האחרונות.", className="settings-hint")]


@callback(
    Output("code-input", "value", allow_duplicate=True),
    Output("panel-tabs", "value", allow_duplicate=True),
    Input({"type": "hist-load", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def load_from_history(n_clicks_list):
    trig = callback_context.triggered_id
    if not isinstance(trig, dict) or not any(n for n in n_clicks_list if n):
        return no_update, no_update
    rec = lab.get_run(trig.get("index"))
    if not rec:
        return no_update, no_update
    return lab.run_code(rec), "tester"


@callback(Output("tester-error", "children"), Output("tester-error", "hidden"),
          Input("run-error", "children"), prevent_initial_call=True)
def mirror_run_error(text):
    text = (text or "").strip()
    return (f"⚠ {text}", False) if text else ("", True)


@callback(
    Output("wf-results", "children"),
    Input("wf-run-btn", "n_clicks"),
    State("code-input", "value"), State("symbol-input", "value"), State("tf-store", "data"),
    State("account-value-input", "value"), State("contracts-input", "value"),
    State("multiplier-input", "value"), State("slippage-input", "value"),
    State("settings-commission-input", "value"), State("order-type-input", "value"),
    State({"type": "strategy-input", "name": ALL}, "value"),
    State({"type": "strategy-input", "name": ALL}, "id"),
    State("opt-p1", "value"), State("opt-p1-min", "value"), State("opt-p1-max", "value"), State("opt-p1-step", "value"),
    State("opt-p2", "value"), State("opt-p2-min", "value"), State("opt-p2-max", "value"), State("opt-p2-step", "value"),
    State("bt-range", "value"), State("wf-windows", "value"), State("wf-rank", "value"),
    prevent_initial_call=True,
)
def run_walk_forward(n_clicks, code, symbol, timeframe, account_value, contracts, multiplier, slippage_ticks,
                     commission, order_type, in_vals, in_ids, p1, p1_lo, p1_hi, p1_st, p2, p2_lo, p2_hi, p2_st,
                     bt_range, n_windows, rank_by):
    if not n_clicks:
        return no_update
    symbol = (symbol or "").strip().upper()
    key = lab.engine_key_for_code(code)
    grid = {}
    if p1:
        vals = lab.value_grid(p1_lo, p1_hi, p1_st)
        if vals:
            grid[p1] = vals
    if p2 and p2 != p1:
        vals = lab.value_grid(p2_lo, p2_hi, p2_st)
        if vals:
            grid[p2] = vals
    if not grid:
        return html.Div("הגדר לפחות פרמטר אחד עם טווח וצעד תקינים (למעלה, באופטימיזציה).", className="run-error")
    df = load_full_history(symbol, timeframe, extended_hours=True)
    if df is None:
        df = _FRAMES.get((symbol, timeframe))
    if df is None:
        return html.Div("טען נתונים קודם.", className="run-error")
    df, range_label = lab.slice_range(df, "all" if bt_range == "chart" else bt_range, None)
    overrides = lab.code_overrides(code)
    overrides.update({id_dict.get("name"): (bool(val) if isinstance(val, list) else val)
                      for val, id_dict in zip(in_vals, in_ids) if isinstance(id_dict, dict) and id_dict.get("name")})
    common = _common_settings(account_value, contracts, multiplier, slippage_ticks, commission, order_type)
    wf = lab.walk_forward(key, df, common, overrides, grid, n_windows=int(n_windows or 5), rank_by=rank_by or "net")
    _R()["wf"] = [{"train_from": w["train_from"], "train_to": w["train_to"], "test_from": w["test_from"], "test_to": w["test_to"]}
                      for w in wf["windows"]]
    return results.walk_forward_view(wf, symbol, timeframe, range_label)


# ---------------------------------------------------------------- מסחר בנייר
@callback(
    Output("paper-msg", "children"),
    Input("paper-start-btn", "n_clicks"),
    State("code-input", "value"), State("symbol-input", "value"), State("tf-store", "data"),
    State("account-value-input", "value"), State("contracts-input", "value"),
    State("multiplier-input", "value"), State("slippage-input", "value"),
    State("settings-commission-input", "value"), State("order-type-input", "value"),
    State({"type": "strategy-input", "name": ALL}, "value"),
    State({"type": "strategy-input", "name": ALL}, "id"),
    prevent_initial_call=True,
)
def paper_start(n, code, symbol, timeframe, account_value, contracts, multiplier, slippage_ticks, commission,
                order_type, in_vals, in_ids):
    if not n:
        return no_update
    key = lab.engine_key_for_code(code)
    params = lab.code_overrides(code)
    params.update({id_dict.get("name"): (bool(val) if isinstance(val, list) else val)
                   for val, id_dict in zip(in_vals, in_ids) if isinstance(id_dict, dict) and id_dict.get("name")})
    common = _common_settings(account_value, contracts, multiplier, slippage_ticks, commission, order_type)
    s = paper.start_session(key=key, symbol=symbol, timeframe=timeframe, params=params, common=common)
    return f"סשן #{s['id']} נפתח ({s['title']} · {s['symbol']} {s['timeframe']}). הבדיקה הראשונה תוך כמה שניות."


@callback(
    Output("paper-body", "children"),
    Input("paper-interval", "n_intervals"), Input("panel-tabs", "value"), Input("paper-msg", "children"),
    Input({"type": "paper-stop", "index": ALL}, "n_clicks"), Input({"type": "paper-del", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def paper_refresh(_n, tab, _msg, stop_clicks, del_clicks):
    trig = callback_context.triggered_id
    if isinstance(trig, dict):
        if trig.get("type") == "paper-stop" and any(c for c in stop_clicks if c):
            paper.stop_session(int(trig["index"]))
        elif trig.get("type") == "paper-del" and any(c for c in del_clicks if c):
            paper.delete_session(int(trig["index"]))
    elif tab != "paper":
        return no_update
    return _paper_body()


def _paper_body():
    sessions = paper.list_sessions()
    if not sessions:
        return html.Div(className="empty-state", children=[
            html.Div("אין סשנים עדיין", className="empty-title"),
            html.Div("בחר אסטרטגיה, ודא ש-IB Gateway מחובר, ולחץ \"התחל סשן בנייר\".", className="empty-sub")])
    cards = []
    for s in sessions:
        q = paper.session_summary(s)
        running = s["status"] == "running"
        ib = s.get("ib")
        badge = html.Span("פעיל" if running else "נעצר", className=("badge on" if running else "badge off"))
        ibtxt = "IB מחובר" if ib else ("IB לא זמין" if ib is False else "ממתין לבדיקה ראשונה")
        meta = (f"נפתח {s['started_at']} · בדיקה אחרונה {s.get('last_check') or '—'} · {ibtxt} · "
                f"{s.get('bars', 0):,} נרות · נר סגור אחרון {str(s.get('last_bar') or '—')[:16]}"
                + (f" · מחיר {s.get('last_price'):,.2f}" if s.get("last_price") else ""))
        kpis = html.Div(className="paper-kpis", children=[
            html.Div([html.Span(results.money(q["net"]), className=f"v {results._cls(q['net'])}"), html.Span("רווח ממומש", className="k")]),
            html.Div([html.Span(results.money(q["unrealized"]), className=f"v {results._cls(q['unrealized'])}"), html.Span("לא ממומש", className="k")]),
            html.Div([html.Span(str(q["closed"]), className="v"), html.Span("עסקאות סגורות", className="k")]),
            html.Div([html.Span(str(q["open"]), className="v"), html.Span("פוזיציות פתוחות", className="k")]),
            html.Div([html.Span(f"{q['win_rate']:.0f}%", className="v"), html.Span("אחוז זכייה", className="k")]),
            html.Div([html.Span((f"{q['fill_gap_pts']:+.2f} נק'" if q.get("fill_gap_pts") is not None else "—"), className="v",
                               title="חיובי = המילוי שהבקטסט מניח גרוע מהמחיר שנראה בזיהוי (סליפג' אפקטיבי)"),
                      html.Span(f"פער מילוי ({q.get('fill_gap_n', 0)})", className="k")]),
        ])
        rows = []
        for t in sorted(s["trades"], key=lambda x: -x["id"])[:25]:
            is_open = t["status"] == "open"
            pnl = t["unrealized"] if is_open else t["pnl"]
            rows.append(html.Tr([
                html.Td(f"#{t['id']}", className="muted"),
                html.Td("לונג" if t["side"] == "long" else "שורט", className=("pos" if t["side"] == "long" else "neg")),
                html.Td(pd.Timestamp(t["entry_time"]).strftime("%d/%m %H:%M")), html.Td(f"{t['entry_price']:,.2f}"),
                html.Td(pd.Timestamp(t["exit_time"]).strftime("%d/%m %H:%M") if t["exit_time"] else "—"),
                html.Td(f"{t['exit_price']:,.2f}" if t["exit_price"] else "—"),
                html.Td(("פתוחה" if is_open else "סגורה"), className=("badge on" if is_open else "muted")),
                html.Td(results.money(pnl), className=results._cls(pnl)),
            ]))
        table = html.Div(html.Table(className="trades-table", children=[
            html.Thead(html.Tr([html.Th("#"), html.Th("כיוון"), html.Th("כניסה"), html.Th("מחיר"), html.Th("יציאה"), html.Th("מחיר"), html.Th("מצב"), html.Th("רווח/הפסד")])),
            html.Tbody(rows)]), className="table-wrap") if rows else html.Div("עדיין אין עסקאות בסשן הזה.", className="settings-hint")
        log = html.Div(className="paper-log", children=[html.Div(line) for line in (s.get("log") or [])[-10:][::-1]])
        err = html.Div(f"⚠ {s['error']}", className="tester-error") if s.get("error") else None
        params = " · ".join(f"{lab.param_en(k)}: {lab.fmt_value(v)}" for k, v in s["params"].items())
        cards.append(html.Div(className="paper-card", children=[
            html.Div(className="paper-head", children=[
                html.Div([html.Span(f"#{s['id']} {s['title']}", className="cat-title"), html.Span(f" · {s['symbol']} {s['timeframe']}", className="muted"), badge]),
                html.Div(className="cat-actions", children=[
                    html.Button("עצור", id={"type": "paper-stop", "index": s["id"]}, n_clicks=0, className="cat-btn", disabled=not running),
                    html.Button("מחק", id={"type": "paper-del", "index": s["id"]}, n_clicks=0, className="cat-btn"),
                ]),
            ]),
            html.Div(meta, className="cat-result-when"),
            html.Div(params, className="cat-result-when", title=params),
            err, kpis, table,
            html.Div("יומן", className="paper-log-title"), log,
        ]))
    return html.Div(cards)


@callback(
    Output("code-input", "value", allow_duplicate=True),
    Output("panel-tabs", "value", allow_duplicate=True),
    Output("version-select", "value", allow_duplicate=True),
    Input("strategy-select", "value"), State("code-input", "value"),
    prevent_initial_call=True,
)
def strategy_selected(key, code):
    """בחירה בבורר בראש הפאנל טוענת את האסטרטגיה מיד. אם הקוד כבר של אותה
    אסטרטגיה (הבורר סונכרן מהקוד) - לא נוגעים, כדי לא לדרוס פרמטרים שנערכו."""
    if not key or key not in lab.ENGINES or lab.engine_key_for_code(code) == key:
        return no_update, no_update, no_update
    return lab.ENGINES[key]["code"], "tester", None


def _verdict_pill(v: dict | None):
    if not v:
        return "", ""
    txt = {"green": "סחיר", "yellow": "גבולי", "red": "לא סחיר"}[v["level"]]
    tip = "\n".join(("✓ " if ok else "✗ ") + c for c, ok in v["checks"])
    return html.Span(txt, className=f"verdict-pill {v['level']}"), tip


def _delta_line():
    """רצועת סיכום מתחת לשם האסטרטגיה: רווח, PF, ירידה, עסקאות, יחס, ולכל אחד ההפרש מהבסיס."""
    cur, base = _R().get("last_summary"), _R().get("baseline")
    if not cur:
        return html.Div("עדיין לא הורץ. בחר אסטרטגיה למעלה, כוון פרמטרים ולחץ \"הרץ בדיקה\" (או Enter בכל שדה).", className="summary-empty")
    def chip(label, value_txt, cls, a=None, b=None, money=False):
        delta = None
        if base and a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a != b:
            diff = a - b
            delta = html.Span(("▲ " if diff > 0 else "▼ ") + (_fmt_money(abs(diff)) if money else f"{abs(diff):.2f}"),
                              className="chip-delta " + ("pos" if diff > 0 else "neg"))
        return html.Div(className=f"sum-chip {cls}", children=[html.Span(label, className="sum-k"), html.Span(value_txt, className="sum-v"), delta])
    ratio = cur.get("ratio"); dd = cur.get("max_dd", 0.0)
    chips = [
        chip("רווח נקי", _fmt_money(cur["net"]), "pos" if cur["net"] > 0 else "neg", cur["net"], base and base.get("net"), money=True),
        chip("PF", f"{cur['pf']:.2f}", "pos" if cur["pf"] > 1 else "neg", cur["pf"], base and base.get("pf")),
        chip("ירידה מקס'", _fmt_money(dd), "neg" if dd < 0 else "neu", dd, base and base.get("max_dd"), money=True),
        chip("רווח/ירידה", (f"{ratio:.1f}" if ratio is not None and np.isfinite(ratio) else "—"), "neu", ratio, base and base.get("ratio")),
        chip("עסקאות", f"{cur['trades']:,}", "neu"),
    ]
    tail = html.Span((f"בסיס: {base['net']:,.0f}$ · {base['timeframe']}" if base else "לחץ \"קבע כבסיס\" כדי להשוות כל שינוי לריצה הזו"), className="sum-base")
    v = cur.get("verdict") or {}
    why = html.Details(className="verdict-why", children=[html.Summary("למה פסק הדין הזה?"),
                                                           html.Ul([html.Li(("✓ " if ok else "✗ ") + c, className=("ok" if ok else "bad")) for c, ok in v.get("checks", [])])]) if v else None
    return html.Div([html.Div(chips + [tail], className="summary-strip-inner"), why])


@callback(Output("wb-explain-body", "children"), Input("code-input", "value"))
def explain_strategy(code):
    key = lab.engine_key_for_code(code); eng = lab.ENGINES[key]
    # שורות ההערה בראש התבנית (באנגלית, כמו שנכתבו) = כללי הכניסה/יציאה המדויקים
    rules = [l.lstrip("# ").rstrip() for l in (eng["code"] or "").splitlines() if l.startswith("#") and "strategy:" not in l and "input" not in l and "section:" not in l]
    main_params = [f"{lab.param_en(n)}: {lab.PARAM_HELP.get(n, lab.param_he(n))}" for n, *_ in eng["params"][:4]]
    return html.Div([
        html.P(eng["desc"], className="explain-desc"),
        html.Div("הכללים המדויקים:", className="explain-h"), html.Pre("\n".join(rules), className="explain-rules", dir="ltr"),
        html.Div("הפרמטרים שהכי משפיעים:", className="explain-h"), html.Ul([html.Li(t) for t in main_params]),
        html.Div(f"טיים-פריים מומלץ: {eng.get('timeframe', '')}", className="muted"),
    ])


@callback(Output("stale-badge", "children"), Output("stale-badge", "className"),
          Input("code-input", "value"), Input("tf-store", "data"), Input("bt-range", "value"), Input("symbol-input", "value"),
          Input({"type": "strategy-input", "name": ALL}, "value"), Input({"type": "strategy-input", "name": ALL}, "id"),
          Input("run-label", "children"), prevent_initial_call=True)
def freshness(code, tf, bt_range, symbol, in_vals, in_ids, _label):
    """האם התוצאה המוצגת עדיין תואמת למה שעל המסך (אסטרטגיה, טיים-פריים, טווח, ערכים)."""
    cur = _R().get("last_summary"); st = (cur or {}).get("stamp")
    if not st:
        return "", "stale-badge"
    params = {d.get("name"): (bool(v) if isinstance(v, list) else v) for v, d in zip(in_vals, in_ids) if isinstance(d, dict) and d.get("name")}
    reasons = []
    if lab.engine_key_for_code(code) != st["key"]: reasons.append("אסטרטגיה אחרת")
    if tf != st["timeframe"]: reasons.append(f"טיים-פריים {st['timeframe']}, עכשיו {tf}")
    if (bt_range or "all") != (st.get("bt_range") or "all"): reasons.append("טווח אחר")
    if (symbol or "").strip().upper() != st.get("symbol"): reasons.append("סימבול אחר")
    changed = []
    for k, v in params.items():
        old = st["params"].get(k)
        try:
            same = (bool(v) == bool(old)) if isinstance(old, bool) else (old is not None and v not in (None, "") and abs(float(v) - float(old)) < 1e-9)
        except (TypeError, ValueError):
            same = v == old
        if not same: changed.append(lab.param_en(k))
    if changed: reasons.append("שונו: " + ", ".join(changed[:4]) + ("…" if len(changed) > 4 else ""))
    if not reasons:
        return "", "stale-badge"
    return html.Span(["לא עדכני, הרץ שוב · ", html.Span(" · ".join(reasons), className="muted")], title="התוצאה המוצגת חושבה עם הגדרות אחרות"), "stale-badge on"


@callback(Output("lab-head-result", "children"), Output("strategy-select", "options"),
          Output("lab-verdict", "children"), Output("lab-verdict", "title"), Output("lab-delta", "children"),
          Input("key-stats", "children"), Input("code-input", "value"), Input("base-set-btn", "n_clicks"), prevent_initial_call=True)
def refresh_lab_head(_stats, code, _base_clicks):
    if callback_context.triggered_id == "base-set-btn" and _R().get("last_summary"):
        _R()["baseline"] = dict(_R()["last_summary"])
    cur = _R().get("last_summary")
    pill, tip = _verdict_pill(cur.get("verdict") if cur and lab.engine_key_for_code(code) == cur.get("key") else None)
    by = _R().get("by_engine", {})
    opts = []
    for key, eng in lab.ENGINES.items():
        last = by.get(key)
        tag = f"  ·  {_fmt_money(last['stats']['net'])}" if last else ""
        opts.append({"label": "\u200f" + eng["title"] + tag, "value": key})
    key = lab.engine_key_for_code(code)
    last = by.get(key)
    if not last:
        return html.Span("עדיין לא הורץ", className="muted"), opts, pill, tip, _delta_line()
    st = last["stats"]
    return html.Span([html.Span(_fmt_money(st["net"]), className=("pos" if st["net"] > 0 else "neg")),
                      html.Span(f" · {st['trades']} עסקאות · PF {st['pf']:.2f}", className="muted")]), opts, pill, tip, _delta_line()


# ---------------------------------------------------------------- כלי הגרף (assets/chart_tools.js)
def _ep(ts) -> int:
    from .data import _epoch as _e
    return int(_e(pd.Timestamp(ts)))


def _last_for(symbol: str, timeframe: str):
    saved = _R().get("last")
    if not saved:
        return None
    stats, cash, saved_symbol, saved_timeframe = saved
    if symbol != saved_symbol or timeframe != saved_timeframe:
        return None
    return stats, cash


@app.server.route("/api/trades")
def api_trades():
    """העסקאות שחופפות לטווח הנראה, עם סטופ/יעד וגיאומטריה - לציור על הגרף."""
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper(); timeframe = args.get("timeframe") or ""
    seq = args.get("seq")
    out = {"seq": seq, "trades": [], "total": 0}
    run_id = args.get("run")
    if run_id:
        rec = lab.get_run(int(run_id))
        if not rec or rec.get("trades") is None or rec["symbol"] != symbol or rec["timeframe"] != timeframe:
            return flask.jsonify(out)
        tr = rec["trades"].copy(); tr["ReturnPct"] = 0.0
    else:
        last = _last_for(symbol, timeframe)
        if not last:
            return flask.jsonify(out)
        stats, _cash = last
        tr = stats["_trades"]
    if tr.empty:
        return flask.jsonify(out)
    try:
        from_ts = from_display_epoch(int(args.get("from"))); to_ts = from_display_epoch(int(args.get("to")))
    except (TypeError, ValueError):
        return flask.jsonify(out)
    tr = tr.sort_values("EntryTime").reset_index(drop=True)
    tr["_i"] = np.arange(len(tr))
    view = tr[(tr["EntryTime"] <= to_ts) & (tr["ExitTime"] >= from_ts)]
    out["total"] = int(len(view))
    if len(view) > 400:
        view = view.iloc[_evenly_sampled_indices(len(view), 400)]
    rows = []
    has_sl = "SL" in view.columns; has_tp = "TP" in view.columns; has_ex = "Extra" in view.columns
    for _, r in view.iterrows():
        d = {"i": int(r["_i"]), "et": _ep(r["EntryTime"]), "xt": _ep(r["ExitTime"]),
             "ep": float(r["EntryPrice"]), "xp": float(r["ExitPrice"]), "side": "long" if r["Size"] > 0 else "short",
             "pnl": float(r["PnL"]), "ret": float(r["ReturnPct"]) * 100,
             "dur": float((pd.Timestamp(r["ExitTime"]) - pd.Timestamp(r["EntryTime"])).total_seconds() / 60)}
        if has_sl and np.isfinite(r["SL"]): d["sl"] = float(r["SL"])
        if has_tp and np.isfinite(r["TP"]): d["tp"] = float(r["TP"])
        if has_ex and isinstance(r["Extra"], list):
            geo = []
            for g in r["Extra"]:
                g2 = dict(g)
                for k in ("x1", "x2"):
                    if k in g2: g2[k] = _ep(g2[k])
                geo.append(g2)
            d["extra"] = geo
        rows.append(d)
    out["trades"] = rows
    return flask.jsonify(out)


@app.server.route("/api/trade_index")
def api_trade_index():
    """כל העסקאות בתמצית (זמן כניסה, רווח) לניווט קודם/הבא."""
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper(); timeframe = args.get("timeframe") or ""
    last = _last_for(symbol, timeframe)
    if not last:
        return flask.jsonify({"index": []})
    tr = last[0]["_trades"].sort_values("EntryTime")
    if tr.empty:
        return flask.jsonify({"index": []})
    et = to_display_naive(pd.DatetimeIndex(tr["EntryTime"])).astype("datetime64[s]").astype("int64").to_numpy()
    w = (tr["PnL"].to_numpy() > 0).astype(int)
    return flask.jsonify({"index": [[int(a), int(b)] for a, b in zip(et, w)]})


@app.server.route("/api/context")
def api_context():
    """הקשר לציור: טווח הבדיקה, חלונות Walk-forward, עקומת הון דגומה, ועסקאות נייר חיות."""
    args = flask.request.args
    symbol = (args.get("symbol") or "").strip().upper(); timeframe = args.get("timeframe") or ""
    out = {"tested": None, "wf": [], "equity": [], "paper": {"trades": [], "open": []}}
    last = _last_for(symbol, timeframe)
    if last:
        stats, _cash = last
        rng = _R().get("last_range")
        if rng:
            out["tested"] = {"from": _ep(rng[0]), "to": _ep(rng[1])}
        out["wf"] = [{k: _ep(pd.Timestamp(v)) for k, v in w.items()} for w in _R().get("wf", [])]
        tr = stats["_trades"]
        if not tr.empty:
            o = tr.sort_values("ExitTime")
            xt = to_display_naive(pd.DatetimeIndex(o["ExitTime"])).astype("datetime64[s]").astype("int64").to_numpy()
            cum = np.cumsum(o["PnL"].to_numpy(dtype=float))
            idx = _evenly_sampled_indices(len(cum), 3000)
            out["equity"] = [[int(xt[i]), float(round(cum[i], 2))] for i in idx]
    for sess in paper.list_sessions():
        if sess["symbol"] != symbol or sess["timeframe"] != timeframe or sess["status"] != "running":
            continue
        for t in sess["trades"]:
            d = {"side": t["side"], "et": _ep(t["entry_time"]), "ep": t["entry_price"], "id": t["id"], "session": sess["id"]}
            if t["status"] == "closed":
                d.update({"xt": _ep(t["exit_time"]), "xp": t["exit_price"], "pnl": t["pnl"]})
                out["paper"]["trades"].append(d)
            else:
                d.update({"unrealized": t.get("unrealized", 0.0)})
                out["paper"]["open"].append(d)
    return flask.jsonify(out)


# ---------------------------------------------------------------- סינון ומיון עסקאות
@callback(Output("trade-filters", "style"), Input("result-tabs", "value"))
def show_trade_filters(tab):
    return {"display": "flex"} if tab == "trades" else {"display": "none"}


@callback(
    Output("result-body", "children", allow_duplicate=True),
    Output("trades-page", "data", allow_duplicate=True),
    Output("trades-pagination", "style", allow_duplicate=True),
    Output("trades-page-info", "children", allow_duplicate=True),
    Input("tr-sort", "value"), Input("tr-side", "value"), Input("tr-result", "value"), Input("tr-min", "value"),
    State("result-tabs", "value"),
    prevent_initial_call=True,
)
def apply_trade_filters(sort, side, result, min_abs, tab):
    _R()["trade_filter"] = {"sort": sort, "side": side, "result": result, "min_abs": min_abs or 0}
    saved = _R().get("last")
    if tab != "trades" or not saved:
        return no_update, no_update, no_update, no_update
    stats, cash, _s, _t = saved
    count = results.filtered_count(stats, _R()["trade_filter"])
    style, info = _trades_pagination_state("trades", count, 0)
    return results.trades_table(stats, page=0, page_size=TRADES_PAGE_SIZE, flt=_R()["trade_filter"]), 0, style, info


# ---------------------------------------------------------------- גרסאות שמורות (אסטרטגיה + הערכים שהוזנו, בשם שנבחר)
def _user_versions() -> list[dict]:
    with _STRATEGIES_LOCK:
        return [s for s in _load_strategies() if s.get("name") not in _BUILTIN_STRATEGY_NAMES]


def _version_options():
    opts = []
    for v in sorted(_user_versions(), key=lambda x: (not bool((x.get("settings") or {}).get("favorite")), (x.get("name") or "").lower())):
        key = lab.engine_key_for_code(v.get("code", ""))
        tf = (v.get("settings") or {}).get("timeframe")
        star = "★ " if (v.get("settings") or {}).get("favorite") else ""
        opts.append({"label": "\u200f" + star + v["name"] + "  ·  " + lab.ENGINES[key]["title"] + (f"  ·  {tf}" if tf else ""), "value": v["name"]})
    return opts


@callback(Output("version-select", "options"), Input("panel-tabs", "value"))
def init_version_options(_tab):
    return _version_options()


@callback(
    Output("version-select", "options", allow_duplicate=True), Output("ver-msg", "children"),
    Output("version-select", "value", allow_duplicate=True), Output("ver-name", "value"),
    Input("ver-save-btn", "n_clicks"), Input("ver-del-btn", "n_clicks"),
    State("ver-name", "value"), State("code-input", "value"),
    State({"type": "strategy-input", "name": ALL}, "value"), State({"type": "strategy-input", "name": ALL}, "id"),
    State("account-value-input", "value"), State("contracts-input", "value"), State("multiplier-input", "value"),
    State("slippage-input", "value"), State("settings-commission-input", "value"), State("version-select", "value"),
    State("tf-store", "data"), State("bt-range", "value"), State("symbol-input", "value"), State("ver-note", "value"),
    prevent_initial_call=True,
)
def save_or_delete_version(n_save, n_del, name, code, in_vals, in_ids, capital, contracts, multiplier, slippage, commission, selected,
                           timeframe=None, bt_range=None, symbol=None, note=None):
    trig = callback_context.triggered_id
    if trig == "ver-del-btn":
        if not n_del or not selected:
            return no_update, no_update, no_update, no_update
        with _STRATEGIES_LOCK:
            rest = [s for s in _load_strategies() if s.get("name") != selected and s.get("name") not in _BUILTIN_STRATEGY_NAMES]
            _save_strategies(rest)
        return _version_options(), f"הגרסה \"{selected}\" נמחקה.", None, no_update
    if not n_save:
        return no_update, no_update, no_update, no_update
    name = (name or "").strip()
    overrides = {id_dict.get("name"): (bool(val) if isinstance(val, list) else val)
                 for val, id_dict in zip(in_vals, in_ids) if isinstance(id_dict, dict) and id_dict.get("name")}
    saved_code = lab.apply_inputs_to_code(code or "", overrides)
    if not name:   # בלי שם: שם אוטומטי מהאסטרטגיה והשעה, אפשר לשנות אחר כך
        name = f"{lab.ENGINES[lab.engine_key_for_code(saved_code)]['title']} · {pd.Timestamp.now():%d/%m %H:%M}"
    entry = {"name": name, "code": saved_code,
             "settings": {"capital": capital, "contracts": contracts, "multiplier": multiplier, "slippage": slippage, "commission": commission,
                          "timeframe": timeframe, "range": bt_range, "symbol": (symbol or "").strip().upper() or None,
                          "exit_slip": _R().get("exit_slip", 3), "fill_mode": _R().get("fill_mode", "realistic"),
                          "saved_at": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "saved_by": __import__("getpass").getuser(),
                          "note": (note or "").strip() or None}}
    with _STRATEGIES_LOCK:
        existing = _load_strategies()
        replaced = any(s.get("name") == name for s in existing)
        if replaced:   # שומרים את הסימון "מועדף" של הגרסה שמוחלפת
            prev = next(s for s in existing if s.get("name") == name)
            entry["settings"]["favorite"] = (prev.get("settings") or {}).get("favorite", False)
        rest = [s for s in existing if s.get("name") != name and s.get("name") not in _BUILTIN_STRATEGY_NAMES]
        rest.append(entry); rest.sort(key=lambda x: (x.get("name") or "").lower())
        _save_strategies(rest)
    # לא בוחרים את הגרסה בתפריט אחרי השמירה: כך בחירה שלה אחר כך תמיד נחשבת שינוי וטוענת אותה
    title = lab.ENGINES[lab.engine_key_for_code(saved_code)]['title']
    msg = f"עודכנה גרסה קיימת: \"{name}\" ({title})." if replaced else f"נשמר: \"{name}\" ({title})."
    return _version_options(), msg, None, ""


@callback(
    Output("code-input", "value", allow_duplicate=True),
    Output("panel-tabs", "value", allow_duplicate=True),
    Output("account-value-input", "value"), Output("contracts-input", "value"), Output("multiplier-input", "value"),
    Output("slippage-input", "value"), Output("settings-commission-input", "value"),
    Output("ver-del-btn", "style"),
    Output("tf-store", "data", allow_duplicate=True), Output({"type": "tf-btn", "tf": ALL}, "className", allow_duplicate=True),
    Output("bt-range", "value", allow_duplicate=True),
    Input("version-select", "value"),
    prevent_initial_call=True,
)
def load_version(name):
    NU = no_update
    if not name:
        return NU, NU, NU, NU, NU, NU, NU, {"display": "none"}, NU, [NU] * len(TIMEFRAME_ORDER), NU
    v = next((x for x in _user_versions() if x.get("name") == name), None)
    if not v:
        return NU, NU, NU, NU, NU, NU, NU, {"display": "none"}, NU, [NU] * len(TIMEFRAME_ORDER), NU
    st = v.get("settings") or {}
    g = lambda k: (st[k] if st.get(k) is not None else NU)
    tf = st.get("timeframe") if st.get("timeframe") in TIMEFRAME_ORDER else None
    tf_classes = (["tf-btn active" if t == tf else "tf-btn" for t in TIMEFRAME_ORDER]) if tf else [NU] * len(TIMEFRAME_ORDER)
    return (v.get("code", ""), "tester", g("capital"), g("contracts"), g("multiplier"), g("slippage"), g("commission"), {"display": "inline-block"},
            tf or NU, tf_classes, g("range"))


@callback(Output("fill-mode-input", "className"), Input("exit-slippage-input", "value"), Input("fill-mode-input", "value"))
def remember_fill_settings(exit_slip, mode):
    _R()["exit_slip"] = float(exit_slip or 0)
    _R()["fill_mode"] = mode or "realistic"
    return "settings-dropdown"


@callback(Output("audit-body", "children"), Input("audit-run-btn", "n_clicks"), State("symbol-input", "value"), prevent_initial_call=True)
def run_audit(n, symbol):
    if not n:
        return no_update
    return audit.audit_view(audit.audit_cache((symbol or "MNQ").strip().upper()))


@callback(
    Output("sens-results", "children"),
    Input("sens-run-btn", "n_clicks"),
    State("code-input", "value"), State("symbol-input", "value"), State("tf-store", "data"),
    State("account-value-input", "value"), State("contracts-input", "value"), State("multiplier-input", "value"),
    State("order-type-input", "value"),
    State({"type": "strategy-input", "name": ALL}, "value"), State({"type": "strategy-input", "name": ALL}, "id"),
    State("bt-range", "value"),
    prevent_initial_call=True,
)
def run_cost_sensitivity(n, code, symbol, timeframe, account_value, contracts, multiplier, order_type, in_vals, in_ids, bt_range):
    if not n:
        return no_update
    symbol = (symbol or "").strip().upper()
    key = lab.engine_key_for_code(code)
    df = load_full_history(symbol, timeframe, extended_hours=True)
    if df is None:
        df = _FRAMES.get((symbol, timeframe))
    if df is None:
        return html.Div("טען נתונים קודם.", className="run-error")
    df, range_label = lab.slice_range(df, "all" if bt_range == "chart" else bt_range, None)
    overrides = lab.code_overrides(code)
    overrides.update({id_dict.get("name"): (bool(val) if isinstance(val, list) else val)
                      for val, id_dict in zip(in_vals, in_ids) if isinstance(id_dict, dict) and id_dict.get("name")})
    common = dict(cash=float(account_value or 100_000), size=float(contracts or 1), multiplier=float(multiplier or 1),
                  market_order=(order_type != "Limit"))
    return results.cost_sensitivity_view(lab.cost_sensitivity(key, df, common, overrides), symbol, timeframe, range_label)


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
        return ["tester", true, "מריץ..."];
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
        return [false, "\\u25b6  הרץ"];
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
    app.run(debug=False, port=8050, threaded=True)
