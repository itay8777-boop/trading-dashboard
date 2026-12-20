"""Cup & Handle pattern detection - LONG patterns only.

מודול עצמאי, לא תלוי ב-app.py/strategy.py (בדיוק כמו vwap.py) - detect_cup_handle()
היא פונקציית הזיהוי היחידה, כך שגם המחקר הסטטיסטי (research/cup_handle_detect.py,
על ה-FROZEN snapshot) וגם אינדיקטור-התצוגה בדשבורד (דרך /api/cup_handle, על קאש
ה-1m החי) קוראים לאותה לוגיקה בדיוק - אין שני מימושים נפרדים שעלולים להתבדר.

קלט: DataFrame עם Open/High/Low/Close/Volume, DatetimeIndex, בלי שום שורת NaN
(האחריות להוציא gaps/ימי-roll היא של הקורא).

PHASE 1 REVISION 2 (הגביע): BOTTOM_ZONE=0.25, MIN_BOTTOM_BARS=2, MIN_LEFT=2, MIN_RIGHT=3
  הם הערכים הסופיים שהמשתמש בחר (אחרי טבלת-הרגישות הראשונה על הגביע) - לא עוד
  placeholder. חסם ה-NO SPIKE (Revision 1) הוסר לגמרי, הוחלף ב-BOTTOM CONFIRMATION:
  אזור-תחתית = [B_price, B_price+BOTTOM_ZONE*CUP_DEPTH], דורש לפחות MIN_BOTTOM_BARS
  ברים (בטווח A..C) עם Low בתוכו - פוסל "גביע מקו-אחד" (wick בודד שנוגע ב-B ומיד
  קופץ בחזרה) בלי לפסול ירידה חדה לגיטימית בצד שמאל. SPACING משתמש בשני פרמטרים
  נפרדים: (B_idx-A_idx)>=MIN_LEFT, (C_idx-B_idx)>=MIN_RIGHT.

REVISION 2b (רפקטור, לא שינוי-התנהגות): פוצל לשני שלבים נפרדים -
  _find_cup_candidates() (A/B/C בלבד, ה-zigzag+חוקי-הגביע) ו-_evaluate_handle()
  (D/E + כל חוקי ה-handle, לפי מועמד-גביע בודד). detect_cup_handle() עצמה רק
  מחברת את שני השלבים - אותה תוצאה בדיוק כמו קודם, רק כדי ש-research/
  cup_handle_handle_sensitivity.py יכל לבדוק הרבה שילובי-פרמטרים של ה-handle
  במהירות (לחשב את מועמדי-הגביע פעם אחת, ואז לנסות עשרות שילובי-handle זולים על
  כל אחד), בלי שום מימוש כפול של הלוגיקה. כל פרמטרי ה-handle
  (HANDLE_MAX_DURATION_FRAC, CONTRACTION_MAX, SINGLE_BAR_MODE, LOWS_HOLD_MAX) הם
  keyword arguments של detect_cup_handle.

ערכים סופיים (אחרי שתי טבלאות-רגישות - גביע ואז handle, כולל K ו-RIM_MATCH):
  K=1.0, RIM_MATCH=+-0.40, BOTTOM_ZONE=0.25, MIN_BOTTOM_BARS=2, MIN_LEFT=2,
  MIN_RIGHT=3, HANDLE_MAX_DURATION_FRAC=1.0, HANDLE_DEPTH_RANGE=[0.05,0.60],
  SINGLE_BAR_MODE='drop' (רק נפילת-Open-to-Close של נרות אדומים, לא ה-range של
  כל בר - ה"range" המקורי התברר כחמור מדי פי 13-16 בספירת-תבניות), CONTRACTION_MAX
  =1.0 (בפועל כבוי - תמיד <=1.0), LOWS_HOLD_MAX=2. אלה הם עכשיו ברירות-המחדל של
  כל הפרמטרים למטה - לא placeholder.

ALGORITHM (LONG only):
  1. ATR(14) Wilder - וקטורי.
  2. SWINGS: zigzag בלי lookahead (K=1.5*ATR כברירת מחדל, גם הוא פרמטר) - A ו-C
     מגיעים מה-zigzag (swings[i], swings[i+2]).
  3. CUP (A,B,C): B = Low גולמי הנמוך ביותר בין A ל-C. BOTTOM CONFIRMATION +
     SPACING + RIM_MATCH + CUP_DEPTH>=2*ATR, ראו למעלה.
  4. HANDLE - לא zigzag, סריקה קדימה מ-C+1 (ראו _find_handle): D = Low הנמוך
     ביותר שנצבר, E = הבר הראשון (אחרי >=HANDLE_MIN_BARS ברי-handle) שה-Close
     שלו עובר את ה-High הרץ מ-C. חסום ב-floor(HANDLE_MAX_DURATION_FRAC*CUP_DURATION)
     ברי-handle. לאחר מכן: HANDLE_DEPTH=(C-D)/CUP_DEPTH בטווח handle_depth_range;
     SINGLE_BAR_MODE קובע איך נבדק "אין בר-handle יחיד דומיננטי": 'range' (ברירת
     מחדל, Revision 1) = אף בר לא עולה על HANDLE_MAX_SINGLE_BAR_FRAC מעומק-ה-
     handle ב-range שלו (High-Low); 'drop' = אותו חסם, אבל רק על הנפילה (Open-
     Close) של ברים אדומים; 'off' = בלי בדיקה כזו בכלל. CONTRACTION (חובה) +
     LOWS_HOLD (חובה) + RED_SHRINK/HANDLE_VOL_RATIO (שמירה בלבד) - ראו תיעוד
     קודם, ללא שינוי בנוסחה עצמה, רק בפרמטר-הסף שלהם.
  5. מדידות ללא שינוי: CUP_DEPTH, RIM_MATCH, CUP_DURATION, ROUNDNESS, PRIOR_TREND.
  6. DEDUP ללא שינוי: תבניות ששורדות ומשתפות אותו בר E - נשמרת רק זו עם ה-A
     הכי מוקדם.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K_DEFAULT = 1.0
ATR_LENGTH_DEFAULT = 14
MIN_CUP_DEPTH_ATR = 2.0
RIM_MATCH_RANGE = (-0.40, 0.40)
HANDLE_DEPTH_RANGE = (0.05, 0.60)

# Cup parameters - FINAL values, chosen by the user from the Revision-2 cup sensitivity table.
CUP_BOTTOM_ZONE_FRAC_DEFAULT = 0.25
CUP_MIN_BOTTOM_BARS_DEFAULT = 2
CUP_MIN_LEFT_BARS_DEFAULT = 2
CUP_MIN_RIGHT_BARS_DEFAULT = 3

# Handle parameters - FINAL values, chosen by the user from the Revision-2b handle sensitivity
# table (research/cup_handle_handle_sensitivity.py).
HANDLE_MIN_BARS = 3
HANDLE_MAX_DURATION_FRAC_DEFAULT = 1.0
HANDLE_MAX_SINGLE_BAR_FRAC = 0.5
HANDLE_SINGLE_BAR_MODE_DEFAULT = "drop"  # "range" | "drop" | "off"
HANDLE_CONTRACTION_MAX_DEFAULT = 1.0
HANDLE_LOWS_HOLD_MAX_DEFAULT = 2

# SELLER WEAKNESS SEQUENCE (new, additive filter). HANDLE_WEAKNESS_MODE=False reproduces
# behavior byte-identical to before this feature existed; =True additionally requires the
# handle to contain a qualifying weakness run - see _find_weakness_sequence()'s docstring for
# the exact 4 conditions and the "previous bar = previous bar WITHIN the run" interpretive
# choice. Default is True (the new, final behavior) per the user's explicit request; False is
# kept only so the two can be compared side by side.
HANDLE_WEAKNESS_MODE_DEFAULT = True
WEAK_MIN_BARS_DEFAULT = 3
WEAK_RANGE_FRAC_DEFAULT = 0.7
WEAKNESS_END_WINDOW = 5  # the run must end within this many bars of the breakout E

# ============================================================================= V3 (default)
# V3 IDEA: after a decline, buyers show strength (strong rise), sellers try again and fail
# (higher low, often on SMA20), buyers break out. Unlike v2, C is NOT a fixed zigzag swing - it
# is a RUNNING candidate that "moves up" with every new high until a genuine pullback (a
# handle) forms; B allows W/double/triple bottoms (a new, deeper low restarts the search for a
# genuine recovery). See _find_v3_pattern_for_a()'s docstring for the exact state machine and
# the two interpretive choices it required (what happens when a completed handle fails
# validation; how B/C evolve together). DETECTION_VERSION="v3" is now the default;
# DETECTION_VERSION="v2" reproduces the exact prior algorithm (same function, untouched).
DETECTION_VERSION_DEFAULT = "v3"
RIM_RANGE_V3_DEFAULT = (-0.40, 0.60)
HANDLE_DEPTH_MAX_V3_DEFAULT = 0.60
MIN_HANDLE_BARS_V3 = 2
BOTTOM_ZONE_FRAC_V3 = 0.25
MIN_BOTTOM_BARS_V3 = 2
MA20_SUPPORT_DEFAULT = False
MA20_SUPPORT_ATR_FRAC_DEFAULT = 0.25
MA20_SLOPE_LOOKBACK_DEFAULT = 3
MA20_LENGTH = 20
V3_SEARCH_MAX_BARS = 300  # pragmatic safety cap, not part of the stated rules - see docstring

# V3 FIX (real decline-through-the-MA + meaningful size + one-pattern-per-breakout +
# no nesting): without these, "C is a running candidate" made every tiny pullback inside a
# steady uptrend look like a cup, and the same B/C/D/E kept getting reported once per earlier
# zigzag-high A that happened to decline into it. B must now be below SMA20 and C above it
# (real move through the MA, not noise around it), the cup must be >= CUP_MIN_ATR x ATR14 deep
# and >= MIN_AB_BARS_V3 bars wide (not a 1-2 bar wiggle), and the final aggregation in
# _detect_cup_handle_v3 collapses same-breakout duplicates (keep the A closest to B) and then
# greedily drops any pattern whose bars overlap an already-kept, earlier-breakout pattern - see
# that function's docstring for the exact two-pass algorithm.
CUP_MIN_ATR_V3_DEFAULT = 3.0
MIN_AB_BARS_V3_DEFAULT = 3
MIN_MA20_CLOSE_BELOW_BARS_V3_DEFAULT = 2

# V3 FIX 2 (cup too wide/deep, handle too short, handle = one giant candle - seen by comparing
# 2 GOOD vs 3 BAD marked examples, research/cup_handle_v3_step1_measurements.csv): cup length
# (A->C bars) and handle/cup length ratio cleanly separated GOOD from BAD on that data; a plain
# "biggest single handle bar's drop as % of handle depth" cap did NOT (it would have rejected a
# GOOD example too) so HANDLE_MAX_SINGLE_DROP is implemented but held OFF (None) by default -
# "at least HANDLE_MIN_RED_BARS red bars in the handle" (a count, not a magnitude) is what
# actually separated GOOD (4, 2 red bars) from BAD (1 red bar each) and is ON by default.
# CUP_MAX_BARS/CUP_MAX_ATR are None (disabled) until the user picks values from the
# research/cup_handle_v3_fix2_sensitivity.py sweep - not guessed here.
# Interpretive choice (consistent with the FAIL/RETRY split already used throughout this
# module): cup_duration (c_idx-a_idx) and cup_depth (a_price-b_price) are both monotonically
# NON-DECREASING over the whole forward scan for a fixed A (c_idx only ever advances forward;
# b_price only ever gets lower) - so once CUP_MAX_BARS/CUP_MAX_ATR is exceeded for a given A it
# can mathematically never un-exceed itself later in that same scan. These are therefore hard
# FAIL (checked inline in the main loop, short-circuiting the scan early - not just at handle-
# validation time) rather than RETRY, exactly like the existing D<=B/HANDLE_DEPTH_MAX checks.
# HANDLE_MIN_FRAC and HANDLE_MIN_RED_BARS are bar-count/ratio checks that a LONGER handle could
# still satisfy later, so - like the existing MIN_HANDLE_BARS check - they are RETRY.
CUP_MAX_BARS_V3_DEFAULT = 40
CUP_MAX_ATR_V3_DEFAULT = None
HANDLE_MIN_FRAC_V3_DEFAULT = 0.20
HANDLE_MIN_RED_BARS_V3_DEFAULT = 2
HANDLE_MAX_SINGLE_DROP_V3_DEFAULT = None

# V3 FIX 3 (from reviewing more of the live chart): A must be the TRUE PEAK between A and B
# (see _validate_v3_handle's docstring note), and patterns were still sometimes too big overall
# - HANDLE_MAX_FRAC caps handle_bars/cup_duration from above (mirrors HANDLE_MIN_FRAC, same
# RETRY category: a later C can still change cup_duration enough to flip this check either way).
HANDLE_MAX_FRAC_V3_DEFAULT = 0.6

# V3 FIX 4 (the core of the pattern: price STABILIZES right before the breakout - the last
# bars before E are small/quiet, then a green bar breaks above C; wide/choppy/long handles are
# not the pattern). All four are RETRY-category like the other length/shape checks above (not
# hard FAIL): a different, later C/handle attempt for the same A could still satisfy any of
# them, so none of them is monotonically irrecoverable the way D<=B or HANDLE_DEPTH_MAX are.
# HANDLE_MAX_BARS reuses the None=off convention (like CUP_MAX_BARS/CUP_MAX_ATR); the other
# three are plain booleans - see _validate_v3_handle for exactly which bars each one reads
# ("last 2 bars before E" = the last min(2, handle_bars) handle bars; HANDLE_CONVERGE's
# first/second-half split for an odd handle length gives the EXTRA bar to the FIRST half).
HANDLE_MAX_BARS_V3_DEFAULT = 12
# V3 FIX 5 (measured: QUIET_BEFORE_BREAKOUT/HANDLE_CONVERGE rejected 9 and 5 of the 15 GOOD
# examples at their stated thresholds - they don't separate good from bad on this user's data)
# - OFF by default now, per the user's explicit instruction. Kept fully implemented and in the
# settings gear (unchanged code above) so they can still be switched on from the chart.
QUIET_BEFORE_BREAKOUT_DEFAULT = False
QUIET_FRAC_V3_DEFAULT = 0.8
HANDLE_CONVERGE_DEFAULT = False
HANDLE_LOW_EARLY_DEFAULT = False


def atr_wilder(df: pd.DataFrame, length: int = ATR_LENGTH_DEFAULT) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def _detect_swings(H: np.ndarray, L: np.ndarray, atr: np.ndarray, k: float):
    """בלי lookahead: בכל בר i משתמשים רק ב-atr[i] (ידוע באותו בר). מחזיר שלוש
    מערכות מקבילות (positions, prices, is_high) של הקיצונים המאושרים, לפי הסדר
    הכרונולוגי - מתחלפים high/low/high/low... תמיד, מעצם בניית ה-state machine."""
    n = len(H)
    first_valid = np.argmax(~np.isnan(atr)) if np.isnan(atr).any() else 0
    if first_valid >= n - 1:
        return np.array([], dtype=int), np.array([]), np.array([], dtype=bool)

    seeking_high = True
    cand_price = H[first_valid]
    cand_idx = first_valid
    positions, prices, is_high = [], [], []

    for i in range(first_valid + 1, n):
        a = atr[i]
        if np.isnan(a):
            continue
        if seeking_high:
            if H[i] > cand_price:
                cand_price, cand_idx = H[i], i
            elif cand_price - L[i] >= k * a:
                positions.append(cand_idx); prices.append(cand_price); is_high.append(True)
                seeking_high = False
                cand_price, cand_idx = L[i], i
        else:
            if L[i] < cand_price:
                cand_price, cand_idx = L[i], i
            elif H[i] - cand_price >= k * a:
                positions.append(cand_idx); prices.append(cand_price); is_high.append(False)
                seeking_high = True
                cand_price, cand_idx = H[i], i

    return np.array(positions, dtype=int), np.array(prices, dtype=float), np.array(is_high, dtype=bool)


def _find_cup_candidates(H, L, C, atr, pos, price, is_high, idx, *,
                          min_cup_depth_atr: float, rim_match_range: tuple,
                          bottom_zone_frac: float, min_bottom_bars: int,
                          min_left_bars: int, min_right_bars: int) -> list[dict]:
    """שלב 1: רק A/B/C (ה-zigzag וחוקי-הגביע) - אין כאן שום דבר על ה-handle.
    מחזיר רשימת מועמדי-גביע (dict עם a_idx/b_idx/c_idx/cup_depth/... וכל השדות
    הדרושים כדי להעריך handle עליהם אחר כך), בלי דדופ (הדדופ קורה אחרי שה-handle
    כבר נקבע, לפי e_idx - ראו detect_cup_handle)."""
    candidates = []
    high_list_positions = np.where(is_high)[0]
    for li in high_list_positions:
        if li + 2 >= len(pos):
            continue
        a_idx, a_price = pos[li], price[li]
        c_li = li + 2
        if not is_high[c_li]:
            continue  # לא אמור לקרות - ה-zigzag מתחלף במדויק
        c_idx, c_price = pos[c_li], price[c_li]

        if c_idx <= a_idx + 1:
            continue
        b_window = L[a_idx + 1:c_idx]
        if len(b_window) == 0:
            continue
        b_rel = int(np.argmin(b_window))
        b_idx = a_idx + 1 + b_rel
        b_price = float(b_window[b_rel])

        if (b_idx - a_idx) < min_left_bars or (c_idx - b_idx) < min_right_bars:
            continue

        cup_depth = a_price - b_price
        if cup_depth <= 0:
            continue
        atr_at_a = atr[a_idx]
        if np.isnan(atr_at_a) or atr_at_a <= 0:
            continue
        cup_depth_atr = cup_depth / atr_at_a
        if cup_depth_atr < min_cup_depth_atr:
            continue

        bottom_zone_thresh = b_price + bottom_zone_frac * cup_depth
        cup_lows_for_bottom = L[a_idx:c_idx + 1]
        bottom_bar_count = int((cup_lows_for_bottom <= bottom_zone_thresh).sum())
        if bottom_bar_count < min_bottom_bars:
            continue

        rim_match = (c_price - a_price) / cup_depth
        if not (rim_match_range[0] <= rim_match <= rim_match_range[1]):
            continue

        cup_top = max(a_price, c_price)
        bottom_third_thresh = b_price + (cup_top - b_price) / 3.0
        roundness_pct = float((cup_lows_for_bottom <= bottom_third_thresh).mean() * 100.0)

        cup_duration = c_idx - a_idx
        prior_start = a_idx - cup_duration
        if prior_start >= 0 and C[prior_start] != 0:
            prior_trend_pct = float((C[a_idx] - C[prior_start]) / C[prior_start] * 100.0)
        else:
            prior_trend_pct = np.nan

        candidates.append(dict(
            a_idx=int(a_idx), a_time=idx[a_idx], a_price=float(a_price),
            b_idx=int(b_idx), b_time=idx[b_idx], b_price=float(b_price),
            c_idx=int(c_idx), c_time=idx[c_idx], c_price=float(c_price),
            cup_depth_points=float(cup_depth), cup_depth_pct=float(cup_depth / a_price * 100.0),
            cup_depth_atr=float(cup_depth_atr), rim_match=float(rim_match),
            cup_bottom_bars=bottom_bar_count, cup_duration_bars=int(cup_duration),
            roundness_pct=roundness_pct, prior_trend_pct=prior_trend_pct,
            atr_at_a=float(atr_at_a),
        ))
    return candidates


def _find_handle(C_idx, c_price, H, L, C, n, cup_duration, *,
                  handle_max_duration_frac: float = HANDLE_MAX_DURATION_FRAC_DEFAULT,
                  handle_min_bars: int = HANDLE_MIN_BARS):
    """סריקה קדימה מ-C+1 (ללא zigzag) - ראו תיעוד המודול. מחזירה dict עם
    e_idx/d_idx/d_price/handle_high, או None אם לא נמצא handle תקף (נתקל בחסם
    לפני breakout, או שהחסם עצמו קטן מ-handle_min_bars)."""
    max_handle_bars = int(cup_duration * handle_max_duration_frac)
    if max_handle_bars < handle_min_bars:
        return None

    running_high = c_price
    handle_low = None
    handle_low_idx = None
    t_limit = min(C_idx + 1 + max_handle_bars + 1, n)

    for t in range(C_idx + 1, t_limit):
        handle_bar_count = t - C_idx - 1
        if handle_bar_count >= handle_min_bars and C[t] > running_high:
            return dict(e_idx=t, d_idx=handle_low_idx, d_price=handle_low, handle_high=running_high)
        if handle_low is None or L[t] < handle_low:
            handle_low = L[t]
            handle_low_idx = t
        if H[t] > running_high:
            running_high = H[t]
    return None


def _check_weakness_run(handle_h, handle_l, ranges, start, end, weak_range_frac, avg_cup_bar_range):
    """Checks handle bars [start..end] (0-indexed within the handle, inclusive) as a candidate
    weakness run. 'Previous bar' for conditions 1/2/4 means the previous bar WITHIN this run
    (rel=0 is the run's own first bar and has no in-run previous bar) - see module docstring.
    Condition 3 (range <= weak_range_frac * avg_cup_bar_range) is an absolute per-bar check,
    zero tolerance, including the first bar. Condition 4's own "previous drop" chain only
    starts being checked from the run's 3rd bar onward (rel=2) - its 2nd bar (rel=1) produces
    the first real drop value with nothing earlier in the run to compare it against.
    Returns (ok, avg_range_ratio, total_drop_points)."""
    if avg_cup_bar_range <= 0:
        return False, None, None
    length = end - start + 1
    narrow_exceptions = 0
    drop_exceptions = 0
    total_drop = 0.0
    prev_drop = 0.0
    for rel in range(length):
        j = start + rel
        if ranges[j] > weak_range_frac * avg_cup_bar_range:
            return False, None, None
        if rel == 0:
            continue
        prev_j = j - 1
        if not (handle_h[j] < handle_h[prev_j]):
            return False, None, None
        if ranges[j] > ranges[prev_j]:
            narrow_exceptions += 1
            if narrow_exceptions > 1:
                return False, None, None
        this_drop = max(0.0, handle_l[prev_j] - handle_l[j])
        if rel >= 2 and this_drop > prev_drop:
            drop_exceptions += 1
            if drop_exceptions > 1:
                return False, None, None
        total_drop += this_drop
        prev_drop = this_drop
    avg_range_ratio = float(np.mean(ranges[start:end + 1])) / avg_cup_bar_range
    return True, avg_range_ratio, total_drop


def _find_weakness_sequence(handle_h, handle_l, weak_min_bars, weak_range_frac, avg_cup_bar_range):
    """Longest run of >= weak_min_bars consecutive handle bars satisfying all 4 weakness
    conditions, ending within the last WEAKNESS_END_WINDOW handle bars (ties broken by the
    latest-ending run). Returns None, or (start, end, avg_range_ratio, total_drop_points)."""
    n = len(handle_h)
    if n < weak_min_bars:
        return None
    ranges = handle_h - handle_l
    best = None
    for end in range(max(0, n - WEAKNESS_END_WINDOW), n):
        for start in range(0, end - weak_min_bars + 2):
            length = end - start + 1
            if length < weak_min_bars:
                continue
            ok, avg_ratio, total_drop = _check_weakness_run(
                handle_h, handle_l, ranges, start, end, weak_range_frac, avg_cup_bar_range)
            if ok and (best is None or length > best[0] or (length == best[0] and end > best[2])):
                best = (length, start, end, avg_ratio, total_drop)
    if best is None:
        return None
    _length, start, end, avg_ratio, total_drop = best
    return start, end, avg_ratio, total_drop


def _evaluate_handle(cand: dict, H, L, C, O, V, n, idx, *,
                      handle_depth_range: tuple, handle_max_duration_frac: float,
                      single_bar_mode: str, contraction_max: float, lows_hold_max: int,
                      handle_weakness_mode: bool = HANDLE_WEAKNESS_MODE_DEFAULT,
                      weak_min_bars: int = WEAK_MIN_BARS_DEFAULT,
                      weak_range_frac: float = WEAK_RANGE_FRAC_DEFAULT,
                      handle_min_bars: int = HANDLE_MIN_BARS):
    """שלב 2: מקבל מועמד-גביע בודד (מ-_find_cup_candidates) ומעריך עליו את כל
    חוקי ה-handle. מחזירה (pattern_dict, reason) - pattern_dict is None אם נפל
    באחד החוקים, ו-reason הוא אחד מ: NO_HANDLE, HANDLE_DEPTH, SINGLE_BAR, PRECUP,
    CONTRACTION, LOWS_HOLD, PASSED - משמש גם ל-funnel (research/
    cup_handle_sensitivity.py) וגם לזרימה הרגילה (detect_cup_handle מתעלמת מ-reason
    כש-pattern_dict לא None)."""
    a_idx, c_idx, c_price = cand["a_idx"], cand["c_idx"], cand["c_price"]
    cup_depth = cand["cup_depth_points"]
    cup_duration = cand["cup_duration_bars"]

    handle = _find_handle(c_idx, c_price, H, L, C, n, cup_duration,
                           handle_max_duration_frac=handle_max_duration_frac,
                           handle_min_bars=handle_min_bars)
    if handle is None:
        return None, "NO_HANDLE"
    e_idx, d_idx, d_price, handle_high = (handle["e_idx"], handle["d_idx"],
                                           handle["d_price"], handle["handle_high"])
    e_price = float(C[e_idx])
    handle_bars = e_idx - c_idx - 1

    handle_depth_points = c_price - d_price
    if handle_depth_points <= 0:
        return None, "HANDLE_DEPTH"
    handle_depth = handle_depth_points / cup_depth
    if not (handle_depth_range[0] <= handle_depth <= handle_depth_range[1]):
        return None, "HANDLE_DEPTH"

    handle_positions = np.arange(c_idx + 1, e_idx)
    handle_h = H[handle_positions]; handle_l = L[handle_positions]
    handle_o = O[handle_positions]; handle_c = C[handle_positions]
    handle_v = V[handle_positions]
    handle_ranges = handle_h - handle_l

    if single_bar_mode == "range":
        if float(handle_ranges.max()) > HANDLE_MAX_SINGLE_BAR_FRAC * handle_depth_points:
            return None, "SINGLE_BAR"
    elif single_bar_mode == "drop":
        is_red_sb = handle_c < handle_o
        drops = np.where(is_red_sb, handle_o - handle_c, 0.0)
        if float(drops.max()) > HANDLE_MAX_SINGLE_BAR_FRAC * handle_depth_points:
            return None, "SINGLE_BAR"
    elif single_bar_mode == "off":
        pass
    else:
        raise ValueError(f"unknown single_bar_mode: {single_bar_mode!r}")

    precup_start = c_idx - 5
    if precup_start < a_idx:
        return None, "PRECUP"
    precup_ranges = H[precup_start:c_idx] - L[precup_start:c_idx]
    avg_precup_range = float(precup_ranges.mean())
    avg_handle_range = float(handle_ranges.mean())
    contraction = avg_handle_range / avg_precup_range if avg_precup_range > 0 else np.nan
    if not (np.isfinite(contraction) and contraction <= contraction_max):
        return None, "CONTRACTION"

    half = handle_bars // 2
    running_min = np.inf
    new_low_count = 0
    for j in range(handle_bars):
        lo = handle_l[j]
        if j >= half and lo < running_min:
            new_low_count += 1
        if lo < running_min:
            running_min = lo
    if new_low_count > lows_hold_max:
        return None, "LOWS_HOLD"

    # SELLER WEAKNESS SEQUENCE - always searched for and saved (even when
    # handle_weakness_mode=False, so the two modes are directly comparable); only used as a
    # hard filter when handle_weakness_mode=True.
    cup_bar_ranges = H[a_idx:c_idx + 1] - L[a_idx:c_idx + 1]
    avg_cup_bar_range = float(cup_bar_ranges.mean())
    weakness = _find_weakness_sequence(handle_h, handle_l, weak_min_bars, weak_range_frac,
                                        avg_cup_bar_range)
    if handle_weakness_mode and weakness is None:
        return None, "WEAKNESS"
    if weakness is not None:
        w_start, w_end, weakness_avg_range_ratio, weakness_total_drop = weakness
        weakness_sequence_length = w_end - w_start + 1
        weakness_total_drop_frac = weakness_total_drop / handle_depth_points
        weakness_start_idx = int(handle_positions[w_start])
        weakness_end_idx = int(handle_positions[w_end])
    else:
        weakness_sequence_length = 0
        weakness_avg_range_ratio = np.nan
        weakness_total_drop_frac = np.nan
        weakness_start_idx = None
        weakness_end_idx = None

    is_red = handle_c < handle_o
    red_body = np.where(is_red, handle_o - handle_c, np.nan)
    first_half_red = red_body[:half]
    second_half_red = red_body[half:]
    fh_mean = np.nanmean(first_half_red) if np.any(~np.isnan(first_half_red)) else np.nan
    sh_mean = np.nanmean(second_half_red) if np.any(~np.isnan(second_half_red)) else np.nan
    red_shrink_ratio = (sh_mean / fh_mean) if (fh_mean and np.isfinite(fh_mean) and fh_mean > 0
                                                 and np.isfinite(sh_mean)) else np.nan

    cup_volume = float(V[a_idx:c_idx + 1].sum())
    handle_volume = float(handle_v.sum())
    handle_vol_ratio = (handle_volume / cup_volume) if cup_volume > 0 else np.nan

    pattern = dict(cand)
    pattern.update(
        d_idx=int(d_idx), d_time=idx[d_idx], d_price=float(d_price),
        e_idx=int(e_idx), e_time=idx[e_idx], e_price=float(e_price),
        handle_high=float(handle_high), handle_depth=float(handle_depth),
        handle_duration_bars=int(handle_bars),
        duration_ratio=float(handle_bars / cup_duration) if cup_duration > 0 else np.nan,
        seller_contraction=float(contraction), seller_lows_hold_new_lows=int(new_low_count),
        seller_red_shrink=float(red_shrink_ratio) if np.isfinite(red_shrink_ratio) else np.nan,
        seller_handle_vol_ratio=float(handle_vol_ratio) if np.isfinite(handle_vol_ratio) else np.nan,
        weakness_sequence_length=int(weakness_sequence_length),
        weakness_avg_range_ratio=float(weakness_avg_range_ratio) if np.isfinite(weakness_avg_range_ratio) else np.nan,
        weakness_total_drop_frac=float(weakness_total_drop_frac) if np.isfinite(weakness_total_drop_frac) else np.nan,
        weakness_start_idx=weakness_start_idx,
        weakness_start_time=idx[weakness_start_idx] if weakness_start_idx is not None else None,
        weakness_end_idx=weakness_end_idx,
        weakness_end_time=idx[weakness_end_idx] if weakness_end_idx is not None else None,
    )
    return pattern, "PASSED"


def sma(series: pd.Series, length: int = MA20_LENGTH) -> pd.Series:
    return series.rolling(length, min_periods=length).mean()


def _find_v3_pattern_for_a(a_idx, a_price, H, L, C, O, V, atr, ma20, idx, n, low_is_high,
                            low_pos, rim_range, handle_depth_max, min_handle_bars,
                            bottom_zone_frac, min_bottom_bars, ma20_support,
                            ma20_support_atr_frac, ma20_slope_lookback,
                            cup_min_atr, min_ab_bars, min_ma20_close_below_bars,
                            cup_max_bars, cup_max_atr, handle_min_frac, handle_min_red_bars,
                            handle_max_single_drop, handle_max_frac,
                            handle_max_bars, quiet_before_breakout, quiet_frac,
                            handle_converge, handle_low_early):
    """מריצה את ה-state machine של V3 (ראו תיעוד המודול) החל מ-A בודד. מחזירה pattern dict
    או None. 'RETRY' (אורך לא תקין של handle, או rim_match לא תקין) => C "זז למעלה" וממשיכים
    לסרוק; 'FAIL' (D<=B או handle_depth>max) => נכשל סופית בשביל ה-A הזה, בלי ניסיון נוסף -
    ראו את ההסבר המלא בתכנית שהוצגה למשתמש לגבי למה החלוקה הזו (לא שרירותית: 'האם C הוא שפה
    לגיטימית' מול 'האם ה-handle עצמו בצורה טובה').

    CUP_MAX_BARS/CUP_MAX_ATR are checked inside _validate_v3_handle, not here - FIX 3 (A MUST
    BE THE TRUE PEAK) can move a_idx AFTER this function has already committed to a b_idx, so
    cup length/depth measured against the ORIGINAL a_idx here would be wrong once corrected;
    _validate_v3_handle applies the A-correction first and only then checks these two (and
    everything else that depends on A)."""
    if a_idx + 1 >= n:
        return None
    b_idx, b_price = a_idx + 1, L[a_idx + 1]
    c_idx, c_price = a_idx + 1, H[a_idx + 1]
    handle_start = None
    t = a_idx + 2
    t_limit = min(a_idx + 1 + V3_SEARCH_MAX_BARS, n)

    while t < t_limit:
        if L[t] < b_price:
            b_idx, b_price = t, L[t]
            c_idx, c_price = t, H[t]
            handle_start = None
        elif H[t] > c_price:
            if handle_start is not None:
                handle_positions = np.arange(handle_start, t)
                outcome, pattern = _validate_v3_handle(
                    a_idx, a_price, b_idx, b_price, c_idx, c_price, handle_positions, t,
                    H, L, C, O, V, atr, ma20, idx, low_is_high, low_pos,
                    rim_range, handle_depth_max, min_handle_bars,
                    bottom_zone_frac, min_bottom_bars, ma20_support,
                    ma20_support_atr_frac, ma20_slope_lookback,
                    cup_min_atr, min_ab_bars, min_ma20_close_below_bars,
                    handle_min_frac, handle_min_red_bars, handle_max_single_drop,
                    handle_max_frac, cup_max_bars, cup_max_atr,
                    handle_max_bars, quiet_before_breakout, quiet_frac,
                    handle_converge, handle_low_early)
                if outcome == "OK":
                    return pattern
                if outcome == "FAIL":
                    return None
                # outcome == "RETRY": C moves up to this bar, keep scanning
            c_idx, c_price = t, H[t]
            handle_start = None
        else:
            if handle_start is None:
                handle_start = t
        t += 1
    return None


def _validate_v3_handle(a_idx, a_price, b_idx, b_price, c_idx, c_price, handle_positions, e_idx,
                         H, L, C, O, V, atr, ma20, idx, low_is_high, low_pos,
                         rim_range, handle_depth_max, min_handle_bars,
                         bottom_zone_frac, min_bottom_bars, ma20_support,
                         ma20_support_atr_frac, ma20_slope_lookback,
                         cup_min_atr, min_ab_bars, min_ma20_close_below_bars,
                         handle_min_frac, handle_min_red_bars, handle_max_single_drop,
                         handle_max_frac, cup_max_bars, cup_max_atr,
                         handle_max_bars, quiet_before_breakout, quiet_frac,
                         handle_converge, handle_low_early):
    # V3 FIX 3 - A MUST BE THE TRUE PEAK: if any bar strictly between A and B has a higher
    # high than A, the decline actually starts there - that bar IS the real A. Checked first,
    # before every other rule, so rim match/cup length/cup depth below are all measured from
    # the corrected A (not the original zigzag-swing A). Applied once per (a_idx, b_idx) pair -
    # cheap to recompute on every retry that shares the same B (same cost family as the other
    # per-candidate checks here), and B is fixed for the whole span being checked (a_idx is a
    # local parameter, so reassigning it here does not affect the caller's own a_idx).
    if b_idx > a_idx + 1:
        span = H[a_idx + 1:b_idx]
        max_rel = int(np.argmax(span))
        if span[max_rel] > a_price:
            a_idx = a_idx + 1 + max_rel
            a_price = float(span[max_rel])

    cup_depth = a_price - b_price
    if cup_depth <= 0:
        return "RETRY", None

    # V3 FIX 2 - CUP TOO WIDE/DEEP, now checked post-A-correction (FIX 3) so a CORRECTED,
    # later/higher A - which only ever shrinks cup_duration and only ever GROWS cup_depth
    # relative to the original A - is what's being measured, per the user's explicit
    # instruction. Still hard FAIL: for this (now-fixed) A and this B, duration/depth can only
    # grow as the scan continues (same monotonic-irrecoverable reasoning as before).
    cup_duration_check = c_idx - a_idx
    if cup_max_bars is not None and cup_duration_check > cup_max_bars:
        return "FAIL", None
    if cup_max_atr is not None:
        atr_at_a_now = atr[a_idx]
        if np.isfinite(atr_at_a_now) and atr_at_a_now > 0 and cup_depth > cup_max_atr * atr_at_a_now:
            return "FAIL", None

    # V3 FIX - MEANINGFUL SIZE (not a 1-2 bar wiggle): depth measured in ATR-at-A (same
    # convention as cup_depth_atr below), width in bars A->B. See module docstring.
    if b_idx - a_idx < min_ab_bars:
        return "RETRY", None
    atr_at_a_check = atr[a_idx]
    if not (np.isfinite(atr_at_a_check) and atr_at_a_check > 0) or cup_depth < cup_min_atr * atr_at_a_check:
        return "RETRY", None

    cup_duration = c_idx - a_idx
    handle_bars = len(handle_positions)
    if handle_bars < min_handle_bars or handle_bars > cup_duration:
        return "RETRY", None

    # V3 FIX 2 - HANDLE NOT TOO SHORT RELATIVE TO THE CUP (a longer handle later for the same
    # A/cup could still satisfy this, so RETRY - same category as the plain bar-count check above).
    if cup_duration > 0 and (handle_bars / cup_duration) < handle_min_frac:
        return "RETRY", None
    # V3 FIX 3 - HANDLE NOT TOO LONG RELATIVE TO THE CUP (patterns too big overall) - same
    # RETRY category as the min-fraction check above (a later C can change cup_duration enough
    # to flip this either way, so it's not irrecoverable like the hard-FAIL checks below).
    if handle_max_frac is not None and cup_duration > 0 and (handle_bars / cup_duration) > handle_max_frac:
        return "RETRY", None

    rim_match = (c_price - a_price) / cup_depth
    if not (rim_range[0] <= rim_match <= rim_range[1]):
        return "RETRY", None

    # V3 FIX - REAL DECLINE THROUGH THE MA / RECOVERY ABOVE IT (not noise around a flat
    # SMA20 during a steady uptrend): B must sit below SMA20[B], C must sit above SMA20[C],
    # and at least min_ma20_close_below_bars closes in the full A..C span must be below
    # SMA20 at that same bar. A NaN SMA20 (warmup) can't confirm the rule, so it fails it.
    ma20_at_b = ma20[b_idx]
    if not (np.isfinite(ma20_at_b) and b_price < ma20_at_b):
        return "RETRY", None
    ma20_at_c = ma20[c_idx]
    if not (np.isfinite(ma20_at_c) and c_price > ma20_at_c):
        return "RETRY", None
    closes_ac = C[a_idx:c_idx + 1]
    sma_ac = ma20[a_idx:c_idx + 1]
    below_ma_count = int((closes_ac < sma_ac).sum())  # NaN comparisons are False - safe
    if below_ma_count < min_ma20_close_below_bars:
        return "RETRY", None

    bottom_zone_thresh = b_price + bottom_zone_frac * cup_depth
    cup_lows = L[a_idx:c_idx + 1]
    bottom_bar_count = int((cup_lows <= bottom_zone_thresh).sum())
    if bottom_bar_count < min_bottom_bars:
        return "RETRY", None

    handle_l = L[handle_positions]
    d_rel = int(np.argmin(handle_l))
    d_price = float(handle_l[d_rel])
    d_idx = int(handle_positions[d_rel])
    if d_price <= b_price:
        return "FAIL", None

    # V3 FIX 2 - THE DROP CAN'T BE ONE GIANT CANDLE: a count (not a magnitude) of red bars in
    # the handle turned out to be what actually separated the user's GOOD/BAD marked examples -
    # a plain "biggest single bar's drop as % of handle depth" cap rejected a GOOD example too
    # (research/cup_handle_v3_step1_measurements.csv), so that magnitude check
    # (handle_max_single_drop) is kept but held OFF (None) by default - a future A/handle could
    # still gain more red bars, so RETRY; the magnitude check, when enabled, is a handle-SHAPE
    # check like D<=B above, so it hard-FAILs instead.
    handle_o = O[handle_positions]
    handle_c = C[handle_positions]
    red_count = int((handle_c < handle_o).sum())
    if red_count < handle_min_red_bars:
        return "RETRY", None

    if handle_max_single_drop is not None:
        handle_depth_price = c_price - d_price
        if handle_depth_price > 0:
            biggest_drop = 0.0
            prev_low = L[c_idx]
            for pos in handle_positions:
                if C[pos] < O[pos]:
                    drop = O[pos] - C[pos]
                else:
                    drop = max(0.0, prev_low - L[pos])
                if drop > biggest_drop:
                    biggest_drop = drop
                prev_low = L[pos]
            if biggest_drop > handle_max_single_drop * handle_depth_price:
                return "FAIL", None

    # V3 FIX 4 - HANDLE_MAX_BARS: wide/choppy/long handles are not the pattern. None = off,
    # same convention as CUP_MAX_BARS/CUP_MAX_ATR. RETRY (not FAIL): a different, shorter
    # handle for a later C could still pass.
    if handle_max_bars is not None and handle_bars > handle_max_bars:
        return "RETRY", None

    # V3 FIX 4 - QUIET_BEFORE_BREAKOUT: the last min(2, handle_bars) handle bars must each have
    # a range (High-Low) <= quiet_frac x the cup's own average bar range (A..C inclusive) - "it
    # stabilizes, then a green bar breaks above C." RETRY: a later, quieter approach to a
    # different breakout bar could still satisfy this.
    if quiet_before_breakout:
        cup_ranges = H[a_idx:c_idx + 1] - L[a_idx:c_idx + 1]
        avg_cup_range = float(cup_ranges.mean()) if len(cup_ranges) else 0.0
        if avg_cup_range <= 0:
            return "RETRY", None
        last_k = handle_positions[-min(2, handle_bars):]
        last_ranges = H[last_k] - L[last_k]
        if bool((last_ranges > quiet_frac * avg_cup_range).any()):
            return "RETRY", None

    # V3 FIX 4 - HANDLE_CONVERGE: the handle's second half must not be choppier than its first
    # half (avg bar range). Split convention for an odd handle length: the FIRST half gets the
    # extra bar (e.g. a 3-bar handle = 2 bars first half, 1 bar second half; a 2-bar handle =
    # 1 and 1). RETRY: a later, converging handle for a different breakout could still pass.
    if handle_converge and handle_bars >= 2:
        half = handle_bars // 2
        first_half = handle_positions[:handle_bars - half]
        second_half = handle_positions[handle_bars - half:]
        avg_first = float((H[first_half] - L[first_half]).mean())
        avg_second = float((H[second_half] - L[second_half]).mean())
        if avg_first > 0 and avg_second > avg_first:
            return "RETRY", None

    # V3 FIX 4 - HANDLE_LOW_EARLY (default OFF - some GOOD examples have D late in the
    # handle): D's 1-indexed position must fall within the first ceil(2/3 x handle_bars) bars.
    if handle_low_early:
        d_pos_1indexed = d_rel + 1
        if d_pos_1indexed > -(-2 * handle_bars // 3):  # ceil(2*handle_bars/3) via floor-div trick
            return "RETRY", None

    rise = c_price - b_price
    if rise <= 0:
        return "FAIL", None
    handle_depth = (c_price - d_price) / rise
    if handle_depth > handle_depth_max:
        return "FAIL", None

    atr_at_d = atr[d_idx]
    ma20_at_d = ma20[d_idx]
    d_dist_from_sma20_atr = ((d_price - ma20_at_d) / atr_at_d
                              if (np.isfinite(ma20_at_d) and np.isfinite(atr_at_d) and atr_at_d > 0)
                              else np.nan)
    ma20_at_e = ma20[e_idx]
    ma20_at_e_lag = ma20[e_idx - ma20_slope_lookback] if e_idx - ma20_slope_lookback >= 0 else np.nan
    sma20_slope_at_breakout = (ma20_at_e - ma20_at_e_lag
                                if (np.isfinite(ma20_at_e) and np.isfinite(ma20_at_e_lag)) else np.nan)

    if ma20_support:
        if not np.isfinite(d_dist_from_sma20_atr) or not np.isfinite(sma20_slope_at_breakout):
            return "FAIL", None
        if d_dist_from_sma20_atr < -ma20_support_atr_frac:
            return "FAIL", None
        if sma20_slope_at_breakout < 0:
            return "FAIL", None

    # bottoms in the cup (confirmed zigzag swing lows strictly between A and C)
    bottom_mask = (~low_is_high) & (low_pos > a_idx) & (low_pos < c_idx)
    bottom_prices_list = low_pos[bottom_mask]
    num_bottoms = max(1, int(bottom_mask.sum()))
    later_bottoms_higher = np.nan
    if int(bottom_mask.sum()) >= 2:
        prices_at_bottoms = [float(L[p]) for p in bottom_prices_list]
        later_bottoms_higher = bool(all(prices_at_bottoms[i] >= prices_at_bottoms[i - 1]
                                         for i in range(1, len(prices_at_bottoms))))

    rise_speed_bars = c_idx - b_idx
    decline_ranges = H[a_idx:b_idx] - L[a_idx:b_idx]
    rise_ranges = H[b_idx + 1:c_idx + 1] - L[b_idx + 1:c_idx + 1]
    avg_decline_range = float(decline_ranges.mean()) if len(decline_ranges) else np.nan
    avg_rise_range = float(rise_ranges.mean()) if len(rise_ranges) else np.nan
    rise_vs_decline_candle_ratio = (avg_rise_range / avg_decline_range
                                      if (np.isfinite(avg_decline_range) and avg_decline_range > 0) else np.nan)

    cup_top = max(a_price, c_price)
    bottom_third_thresh = b_price + (cup_top - b_price) / 3.0
    roundness_pct = float((cup_lows_for_round(L, a_idx, c_idx) <= bottom_third_thresh).mean() * 100.0)

    prior_start = a_idx - cup_duration
    if prior_start >= 0 and C[prior_start] != 0:
        prior_trend_pct = float((C[a_idx] - C[prior_start]) / C[prior_start] * 100.0)
    else:
        prior_trend_pct = np.nan

    atr_at_a = atr[a_idx]
    cup_depth_atr = cup_depth / atr_at_a if (np.isfinite(atr_at_a) and atr_at_a > 0) else np.nan

    pattern = dict(
        a_idx=int(a_idx), a_time=idx[a_idx], a_price=float(a_price),
        b_idx=int(b_idx), b_time=idx[b_idx], b_price=float(b_price),
        c_idx=int(c_idx), c_time=idx[c_idx], c_price=float(c_price),
        d_idx=int(d_idx), d_time=idx[d_idx], d_price=float(d_price),
        e_idx=int(e_idx), e_time=idx[e_idx], e_price=float(C[e_idx]),
        handle_high=float(c_price),
        cup_depth_points=float(cup_depth), cup_depth_pct=float(cup_depth / a_price * 100.0),
        cup_depth_atr=float(cup_depth_atr) if np.isfinite(cup_depth_atr) else np.nan,
        rim_match=float(rim_match), cup_bottom_bars=bottom_bar_count,
        cup_duration_bars=int(cup_duration), handle_duration_bars=int(handle_bars),
        duration_ratio=float(handle_bars / cup_duration) if cup_duration > 0 else np.nan,
        roundness_pct=roundness_pct, prior_trend_pct=prior_trend_pct,
        atr_at_a=float(atr_at_a) if np.isfinite(atr_at_a) else np.nan,
        handle_depth=float(handle_depth),
        d_dist_from_sma20_atr=float(d_dist_from_sma20_atr) if np.isfinite(d_dist_from_sma20_atr) else np.nan,
        sma20_slope_at_breakout=float(sma20_slope_at_breakout) if np.isfinite(sma20_slope_at_breakout) else np.nan,
        num_bottoms=int(num_bottoms), later_bottoms_higher=later_bottoms_higher,
        rise_speed_bars=int(rise_speed_bars),
        rise_vs_decline_candle_ratio=(float(rise_vs_decline_candle_ratio)
                                       if np.isfinite(rise_vs_decline_candle_ratio) else np.nan),
    )
    return "OK", pattern


def cup_lows_for_round(L, a_idx, c_idx):
    return L[a_idx:c_idx + 1]


def _detect_cup_handle_v3(df: pd.DataFrame, *, k: float = K_DEFAULT, atr_length: int = ATR_LENGTH_DEFAULT,
                           rim_range: tuple = RIM_RANGE_V3_DEFAULT,
                           handle_depth_max: float = HANDLE_DEPTH_MAX_V3_DEFAULT,
                           min_handle_bars: int = MIN_HANDLE_BARS_V3,
                           bottom_zone_frac: float = BOTTOM_ZONE_FRAC_V3,
                           min_bottom_bars: int = MIN_BOTTOM_BARS_V3,
                           ma20_support: bool = MA20_SUPPORT_DEFAULT,
                           ma20_support_atr_frac: float = MA20_SUPPORT_ATR_FRAC_DEFAULT,
                           ma20_slope_lookback: int = MA20_SLOPE_LOOKBACK_DEFAULT,
                           cup_min_atr: float = CUP_MIN_ATR_V3_DEFAULT,
                           min_ab_bars: int = MIN_AB_BARS_V3_DEFAULT,
                           min_ma20_close_below_bars: int = MIN_MA20_CLOSE_BELOW_BARS_V3_DEFAULT,
                           cup_max_bars: float | None = CUP_MAX_BARS_V3_DEFAULT,
                           cup_max_atr: float | None = CUP_MAX_ATR_V3_DEFAULT,
                           handle_min_frac: float = HANDLE_MIN_FRAC_V3_DEFAULT,
                           handle_min_red_bars: int = HANDLE_MIN_RED_BARS_V3_DEFAULT,
                           handle_max_single_drop: float | None = HANDLE_MAX_SINGLE_DROP_V3_DEFAULT,
                           handle_max_frac: float | None = HANDLE_MAX_FRAC_V3_DEFAULT,
                           handle_max_bars: float | None = HANDLE_MAX_BARS_V3_DEFAULT,
                           quiet_before_breakout: bool = QUIET_BEFORE_BREAKOUT_DEFAULT,
                           quiet_frac: float = QUIET_FRAC_V3_DEFAULT,
                           handle_converge: bool = HANDLE_CONVERGE_DEFAULT,
                           handle_low_early: bool = HANDLE_LOW_EARLY_DEFAULT) -> list[dict]:
    """V3: ראו תיעוד המודול להסבר המלא. לכל A (swing high מאושר של ה-zigzag) מריצה
    _find_v3_pattern_for_a בנפרד - אין שיתוף מצב בין מועמדי-A שונים בזמן האיתור עצמו.

    צימצום סופי (V3 FIX, שני מעברים, אחרי שכל המועמדים כבר נמצאו):
    1. "ONE PATTERN PER BREAKOUT" - כמה A שונים יכולים לרדת לאותו B ולהתאושש לאותו C/D/E
       בדיוק (המשך-המחיר אחרי כל A קובע את זה, לא ה-A עצמו) - מקבצים לפי e_idx ושומרים
       את המועמד עם ה-a_idx **הגדול ביותר** (ה-swing high האחרון לפני הירידה, הכי קרוב
       ל-B) - בכוונה ההפך מ-v2-style "קודם המנצח", לפי הדרישה המפורשת.
    2. "NO NESTING / NO OVERLAP" - אחרי השלב הקודם עדיין יכולות להישאר תבניות שונות
       (e_idx שונה) שחופפות בברים (A-ים, B-ים משותפים בין שתי תבניות שונות למשל). ממיינים
       לפי e_idx עולה ובוחרים בחמדנות (greedy interval scheduling, אופטימלי): תבנית
       נבחרת רק אם ה-a_idx שלה >= ה-e_idx של התבנית האחרונה שנבחרה; אחרת היא חופפת
       לתבנית-מוקדמת-יותר שכבר נבחרה ונפסלת - זה בדיוק "אם חופפים, שומרים את זו עם
       ה-E המוקדם יותר" (המיון לפי e_idx עולה מבטיח שהתבנית-המוקדמת כבר נבחרה קודם)."""
    if df.empty or len(df) < atr_length + 5:
        return []

    O = df["Open"].to_numpy(dtype=float)
    H = df["High"].to_numpy(dtype=float)
    L = df["Low"].to_numpy(dtype=float)
    C = df["Close"].to_numpy(dtype=float)
    V = df["Volume"].to_numpy(dtype=float) if "Volume" in df.columns else np.zeros(len(df))
    idx = df.index
    n = len(df)

    atr = atr_wilder(df, atr_length).to_numpy(dtype=float)
    ma20 = sma(df["Close"], MA20_LENGTH).to_numpy(dtype=float)
    pos, price, is_high = _detect_swings(H, L, atr, k)
    low_is_high = is_high
    low_pos = pos

    patterns = []
    for li in np.where(is_high)[0]:
        a_idx, a_price = int(pos[li]), float(price[li])
        pattern = _find_v3_pattern_for_a(
            a_idx, a_price, H, L, C, O, V, atr, ma20, idx, n, low_is_high, low_pos,
            rim_range, handle_depth_max, min_handle_bars, bottom_zone_frac, min_bottom_bars,
            ma20_support, ma20_support_atr_frac, ma20_slope_lookback,
            cup_min_atr, min_ab_bars, min_ma20_close_below_bars,
            cup_max_bars, cup_max_atr, handle_min_frac, handle_min_red_bars,
            handle_max_single_drop, handle_max_frac,
            handle_max_bars, quiet_before_breakout, quiet_frac,
            handle_converge, handle_low_early)
        if pattern is not None:
            patterns.append(pattern)

    if not patterns:
        return []

    # Pass 1: same-breakout dedup - keep the A closest to B (largest a_idx).
    by_e = {}
    for cand in patterns:
        e = cand["e_idx"]
        if e not in by_e or cand["a_idx"] > by_e[e]["a_idx"]:
            by_e[e] = cand
    reduced = list(by_e.values())

    # Pass 2: greedy non-overlap selection, earliest breakout wins on any conflict.
    reduced.sort(key=lambda p: (p["e_idx"], p["a_idx"]))
    selected = []
    last_e = -1
    for cand in reduced:
        if cand["a_idx"] >= last_e:
            selected.append(cand)
            last_e = cand["e_idx"]
    return sorted(selected, key=lambda p: p["a_idx"])


def _detect_cup_handle_v2(df: pd.DataFrame, *, k: float = K_DEFAULT, atr_length: int = ATR_LENGTH_DEFAULT,
                       min_cup_depth_atr: float = MIN_CUP_DEPTH_ATR,
                       rim_match_range: tuple = RIM_MATCH_RANGE,
                       handle_depth_range: tuple = HANDLE_DEPTH_RANGE,
                       bottom_zone_frac: float = CUP_BOTTOM_ZONE_FRAC_DEFAULT,
                       min_bottom_bars: int = CUP_MIN_BOTTOM_BARS_DEFAULT,
                       min_left_bars: int = CUP_MIN_LEFT_BARS_DEFAULT,
                       min_right_bars: int = CUP_MIN_RIGHT_BARS_DEFAULT,
                       handle_max_duration_frac: float = HANDLE_MAX_DURATION_FRAC_DEFAULT,
                       single_bar_mode: str = HANDLE_SINGLE_BAR_MODE_DEFAULT,
                       contraction_max: float = HANDLE_CONTRACTION_MAX_DEFAULT,
                       lows_hold_max: int = HANDLE_LOWS_HOLD_MAX_DEFAULT,
                       handle_weakness_mode: bool = HANDLE_WEAKNESS_MODE_DEFAULT,
                       weak_min_bars: int = WEAK_MIN_BARS_DEFAULT,
                       weak_range_frac: float = WEAK_RANGE_FRAC_DEFAULT) -> list[dict]:
    """מזהה תבניות Cup & Handle (LONG בלבד) ב-df (Open/High/Low/Close/Volume, בלי NaN).
    מחזיר רשימת dict-ים, אחד לכל תבנית ששרדה את הסינונים, לפי סדר A כרונולוגי.
    רק "מחברת" את _find_cup_candidates + _evaluate_handle (ראו שם) - לא לוגיקה חדשה.
    זהו V2 - נשאר קפוא בדיוק כפי שהיה, נגיש דרך detect_cup_handle(detection_version="v2")."""
    if df.empty or len(df) < atr_length + 5:
        return []

    O = df["Open"].to_numpy(dtype=float)
    H = df["High"].to_numpy(dtype=float)
    L = df["Low"].to_numpy(dtype=float)
    C = df["Close"].to_numpy(dtype=float)
    V = df["Volume"].to_numpy(dtype=float) if "Volume" in df.columns else np.zeros(len(df))
    idx = df.index
    n = len(df)

    atr = atr_wilder(df, atr_length).to_numpy(dtype=float)
    pos, price, is_high = _detect_swings(H, L, atr, k)

    cup_candidates = _find_cup_candidates(
        H, L, C, atr, pos, price, is_high, idx,
        min_cup_depth_atr=min_cup_depth_atr, rim_match_range=rim_match_range,
        bottom_zone_frac=bottom_zone_frac, min_bottom_bars=min_bottom_bars,
        min_left_bars=min_left_bars, min_right_bars=min_right_bars)

    patterns = []
    for cand in cup_candidates:
        pattern, _reason = _evaluate_handle(
            cand, H, L, C, O, V, n, idx,
            handle_depth_range=handle_depth_range,
            handle_max_duration_frac=handle_max_duration_frac,
            single_bar_mode=single_bar_mode, contraction_max=contraction_max,
            lows_hold_max=lows_hold_max, handle_weakness_mode=handle_weakness_mode,
            weak_min_bars=weak_min_bars, weak_range_frac=weak_range_frac)
        if pattern is not None:
            patterns.append(pattern)

    if not patterns:
        return []

    by_e = {}
    for cand in patterns:
        e = cand["e_idx"]
        if e not in by_e or cand["a_idx"] < by_e[e]["a_idx"]:
            by_e[e] = cand
    out = sorted(by_e.values(), key=lambda p: p["a_idx"])
    return out


V2_ONLY_KEYS = {
    "min_cup_depth_atr", "rim_match_range", "handle_depth_range",
    "bottom_zone_frac", "min_bottom_bars", "min_left_bars", "min_right_bars",
    "handle_max_duration_frac", "single_bar_mode", "contraction_max", "lows_hold_max",
    "handle_weakness_mode", "weak_min_bars", "weak_range_frac",
}
V3_ONLY_KEYS = {
    "rim_range", "handle_depth_max", "min_handle_bars", "bottom_zone_frac",
    "min_bottom_bars", "ma20_support", "ma20_support_atr_frac", "ma20_slope_lookback",
    "cup_min_atr", "min_ab_bars", "min_ma20_close_below_bars",
    "cup_max_bars", "cup_max_atr", "handle_min_frac", "handle_min_red_bars",
    "handle_max_single_drop", "handle_max_frac",
    "handle_max_bars", "quiet_before_breakout", "quiet_frac",
    "handle_converge", "handle_low_early",
}


def detect_cup_handle(df: pd.DataFrame, *, detection_version: str = DETECTION_VERSION_DEFAULT,
                       k: float = K_DEFAULT, atr_length: int = ATR_LENGTH_DEFAULT, **kwargs) -> list[dict]:
    """נקודת הכניסה היחידה למודול. detection_version="v3" (ברירת מחדל) מריץ את האלגוריתם
    החדש; detection_version="v2" מריץ את האלגוריתם הקודם, קפוא לגמרי וללא שינוי
    (_detect_cup_handle_v2). kwargs מסוננים לפי הגרסה כדי שאפשר להעביר אותם עם אותו ה-dict
    משני המקומות הקוראים (dashboard/app.py, research/cup_handle_detect.py) בלי שגיאת
    "unexpected keyword argument"."""
    if detection_version == "v2":
        v2_kwargs = {key: val for key, val in kwargs.items() if key in V2_ONLY_KEYS}
        return _detect_cup_handle_v2(df, k=k, atr_length=atr_length, **v2_kwargs)
    if detection_version == "v3":
        v3_kwargs = {key: val for key, val in kwargs.items() if key in V3_ONLY_KEYS}
        return _detect_cup_handle_v3(df, k=k, atr_length=atr_length, **v3_kwargs)
    raise ValueError(f"Unknown detection_version: {detection_version!r} (expected 'v2' or 'v3')")
