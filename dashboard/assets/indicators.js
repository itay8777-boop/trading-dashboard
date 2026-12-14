/* תפריט "Indicators" (סרגל עליון, ליד כפתורי הטיים-פריים) - לגמרי בצד לקוח,
   בלי שום סבב לשרת: קורא ישירות מ-window.__tv.candleSeries/volumeSeries.data()
   (מה שכבר מצויר על הגרף הראשי, ראו chart.js), מחשב את האינדיקטור ומצייר
   אותו כ-series נוסף על אותו chart. לכל אינדיקטור מותר עותק אחד בלבד -
   הכפתור "Add" הופך ל-"✕" (הסרה) כל עוד הוא פעיל, בדיוק כמו שהתבקש.

   מזהה שינויי-דאטה ב-polling (לא hook לתוך chart.js) בכוונה: chart.js הוא
   קובץ גדול ומורכב עם הרבה לוגיקת LOD/לייב עדינה - polling על
   candleSeries.data() (שכבר משקף את כל עדכון, מכל מקור: LOD/לייב/החלפת
   סימבול) נותן את אותה תוצאה בלי לגעת שם בכלל.
*/
(function () {
    var POLL_MS = 400;

    // עיצוב פאנל ה-RSI - תואם למראה המדויק שהתבקש (בהתבסס על צילום מסך אמיתי
    // של TradingView): קו RSI סגול, קו סיגנל (SMA של ה-RSI עצמו) זהב, ורצועה
    // עליונה של 18% מגובה הגרף שמוקדשת לפאנל (אותה טכניקה בדיוק כמו הוולום -
    // priceScaleId ייעודי עם scaleMargins, לא multi-pane אמיתי שלא קיים ב-LWC 4.x).
    var RSI_COLOR = "#7B68EE";
    var RSI_SIGNAL_COLOR = "#FFC107";
    var RSI_SIGNAL_LENGTH = 14;
    var RSI_TOP_MARGIN = 0.82;
    var RSI_OB = 70, RSI_MID = 50, RSI_OS = 30;
    // ברירת-המחדל של רצועת הוולום (dashboard/chart.py: VOLUME_SCALE_MARGINS) -
    // חופפת בדיוק לרצועה שה-RSI תופס (שתיהן "תחתית הגרף"). כל עוד RSI פעיל
    // דוחקים את הוולום לרצועה צרה מעליו (RSI_VOLUME_MARGINS_WITH_RSI), ומחזירים
    // להגדרת ברירת-המחדל בהסרה - כדי ש"נקי ונפרד מהוולום" (דרישה מפורשת) יתקיים
    // רק כשה-RSI באמת מוצג, ולא יגזול מקום מהגרף כל הזמן.
    var VOLUME_MARGINS_DEFAULT = {top: 0.85, bottom: 0.0};
    var VOLUME_MARGINS_WITH_RSI = {top: 0.62, bottom: 0.2};

    // "Overnight VA Levels" - צבעים נבדלים מכל אינדיקטור אחר כאן, POC בולט יותר
    // (קו עבה יותר) מ-VAH/VAL (אותו צבע לשניהם - הם שתי קצוות של אותו טווח).
    var OVERNIGHT_POC_COLOR = "#FFA726";
    var OVERNIGHT_VA_COLOR = "#64B5F6";

    // "Cup & Handle" - צבע נבדל מכל אינדיקטור אחר כאן (לא כתום/כחול/ירוק/זית).
    var CUP_HANDLE_COLOR = "#AB47BC";
    var CUP_HANDLE_LABEL_COLOR = "#7B1FA2";
    var WEAKNESS_COLOR = "#FF7043";  // distinct from the purple handle shade - orange/red

    // "VWAP" - רפליקה של האינדיקטור המובנה של TradingView (Pine v6). הגדרות
    // ברירת-המחדל (inputs + style) בדיוק כמו שהתבקש: רצועה 1 ירוקה, רצועה 2
    // זית (olive), רצועה 3 (כבויה כברירת מחדל) טורקיז (teal), VWAP עצמו כחול.
    // VWAP_DEFAULTS הוא snapshot קבוע (לכפתור "Defaults" בדיאלוג-ההגדרות) -
    // vwapSettings עצמו הוא המצב החי (נטען מ-localStorage אם יש, נשמר אליו
    // בכל OK) - שני אובייקטים נפרדים לגמרי, לא אותה הפניה.
    var VWAP_COLOR_DEFAULT = "#2962FF";
    var VWAP_BAND_COLORS_DEFAULT = ["#2E7D32", "#808000", "#008080"];  // green / olive / teal
    var VWAP_DEFAULTS = {
        hideOnDailyPlus: false,
        anchor: "Session",
        source: "hlc3",
        offset: 0,
        bandMode: "Standard Deviation",
        vwapTimeframe: "chart",
        vwapColor: VWAP_COLOR_DEFAULT, vwapWidth: 1, vwapShow: true,
        labelsOnScale: true, valuesInStatusLine: true, bandsAffectScale: true,
        bands: [
            {on: true, mult: 1.0, color: VWAP_BAND_COLORS_DEFAULT[0], width: 1, fillOn: true, fillColor: VWAP_BAND_COLORS_DEFAULT[0]},
            {on: true, mult: 2.0, color: VWAP_BAND_COLORS_DEFAULT[1], width: 1, fillOn: true, fillColor: VWAP_BAND_COLORS_DEFAULT[1]},
            {on: false, mult: 3.0, color: VWAP_BAND_COLORS_DEFAULT[2], width: 1, fillOn: true, fillColor: VWAP_BAND_COLORS_DEFAULT[2]},
        ],
    };
    var VWAP_STORAGE_KEY = "vwapSettings.v1";
    // האם ה-indicator עצמו (לא רק ההגדרות שלו) פעיל - נפרד מ-VWAP_STORAGE_KEY
    // כי זו שאלה אחרת: "האם להציג VWAP בכלל כרגע" מול "באילו הגדרות כשמציגים".
    var VWAP_ACTIVE_KEY = "vwapActive.v1";

    function cloneVwapSettings(s) {
        return {
            hideOnDailyPlus: s.hideOnDailyPlus, anchor: s.anchor, source: s.source, offset: s.offset,
            bandMode: s.bandMode, vwapTimeframe: s.vwapTimeframe, vwapColor: s.vwapColor,
            vwapWidth: s.vwapWidth, vwapShow: s.vwapShow, labelsOnScale: s.labelsOnScale,
            valuesInStatusLine: s.valuesInStatusLine, bandsAffectScale: s.bandsAffectScale,
            bands: s.bands.map(function (b) {
                return {on: b.on, mult: b.mult, color: b.color, width: b.width,
                        fillOn: b.fillOn, fillColor: b.fillColor};
            }),
        };
    }

    function loadVwapSettings() {
        try {
            var raw = localStorage.getItem(VWAP_STORAGE_KEY);
            if (!raw) return cloneVwapSettings(VWAP_DEFAULTS);
            var parsed = JSON.parse(raw);
            // מיזוג זהיר מעל ברירת-המחדל (לא אמון עיוור ב-localStorage) - שדה
            // חסר/לא-תקין (גרסה ישנה יותר, או משהו נגע ידנית) נופל חזרה לברירת
            // המחדל שלו בלבד, לא זורק את כל ה-localStorage.
            var merged = cloneVwapSettings(VWAP_DEFAULTS);
            Object.keys(merged).forEach(function (k) {
                if (k === "bands") return;
                if (parsed[k] !== undefined) merged[k] = parsed[k];
            });
            if (Array.isArray(parsed.bands)) {
                merged.bands = merged.bands.map(function (b, i) {
                    var pb = parsed.bands[i];
                    if (!pb) return b;
                    return {
                        on: pb.on !== undefined ? pb.on : b.on,
                        mult: pb.mult !== undefined ? pb.mult : b.mult,
                        color: pb.color || b.color, width: pb.width !== undefined ? pb.width : b.width,
                        fillOn: pb.fillOn !== undefined ? pb.fillOn : b.fillOn,
                        fillColor: pb.fillColor || b.fillColor,
                    };
                });
            }
            return merged;
        } catch (e) {
            return cloneVwapSettings(VWAP_DEFAULTS);
        }
    }

    function saveVwapSettings(s) {
        try { localStorage.setItem(VWAP_STORAGE_KEY, JSON.stringify(s)); } catch (e) { /* פרטי/חסום - מתעלמים */ }
    }

    var vwapSettings = loadVwapSettings();

    // "Cup & Handle" settings (DETECTION_VERSION, MA20_SUPPORT, HANDLE_DEPTH max,
    // RIM range) - אותה מוסכמה בדיוק כמו vwapSettings למעלה: CUP_HANDLE_DEFAULTS
    // קבוע (לכפתור "Defaults"), cupHandleSettings הוא המצב החי (localStorage).
    // ערכים זהים לברירות-המחדל של dashboard/cup_handle.py (RIM_RANGE_V3_DEFAULT,
    // HANDLE_DEPTH_MAX_V3_DEFAULT, MA20_SUPPORT_DEFAULT, CUP_MIN_ATR_V3_DEFAULT).
    // cupMaxBars/cupMaxAtr/handleMaxSingleDrop: null = כבוי (שדה ריק בדיאלוג), בדיוק כמו
    // cup_handle.py's CUP_MAX_BARS_V3_DEFAULT=None וכו' - ראו applyCupHandleSettings/
    // requestCupHandleWindow למטה לאיך null הופך ל-"" ב-query string.
    var CUP_HANDLE_DEFAULTS = {
        detectionVersion: "v3", ma20Support: false, handleDepthMax: 0.60, rimMin: -0.40, rimMax: 0.60,
        cupMinAtr: 3.0, cupMaxBars: 40, cupMaxAtr: null,
        handleMinFrac: 0.20, handleMinRedBars: 2, handleMaxSingleDrop: null, handleMaxFrac: 0.60,
        // V3 FIX 5: QUIET_BEFORE_BREAKOUT/HANDLE_CONVERGE measured as not separating the user's
        // GOOD/BAD examples (rejected 9 and 5 of 15 GOOD) - OFF by default, still in the gear.
        handleMaxBars: 12, quietBeforeBreakout: false, quietFrac: 0.8,
        handleConverge: false, handleLowEarly: false,
    };
    var CUP_HANDLE_STORAGE_KEY = "cupHandleSettings.v1";

    function cloneCupHandleSettings(s) {
        return {detectionVersion: s.detectionVersion, ma20Support: s.ma20Support,
                handleDepthMax: s.handleDepthMax, rimMin: s.rimMin, rimMax: s.rimMax,
                cupMinAtr: s.cupMinAtr, cupMaxBars: s.cupMaxBars, cupMaxAtr: s.cupMaxAtr,
                handleMinFrac: s.handleMinFrac, handleMinRedBars: s.handleMinRedBars,
                handleMaxFrac: s.handleMaxFrac,
                handleMaxSingleDrop: s.handleMaxSingleDrop,
                handleMaxBars: s.handleMaxBars, quietBeforeBreakout: s.quietBeforeBreakout,
                quietFrac: s.quietFrac, handleConverge: s.handleConverge,
                handleLowEarly: s.handleLowEarly};
    }

    function loadCupHandleSettings() {
        try {
            var raw = localStorage.getItem(CUP_HANDLE_STORAGE_KEY);
            if (!raw) return cloneCupHandleSettings(CUP_HANDLE_DEFAULTS);
            var parsed = JSON.parse(raw);
            var merged = cloneCupHandleSettings(CUP_HANDLE_DEFAULTS);
            Object.keys(merged).forEach(function (k) {
                if (parsed[k] !== undefined) merged[k] = parsed[k];
            });
            return merged;
        } catch (e) {
            return cloneCupHandleSettings(CUP_HANDLE_DEFAULTS);
        }
    }

    function saveCupHandleSettings(s) {
        try { localStorage.setItem(CUP_HANDLE_STORAGE_KEY, JSON.stringify(s)); } catch (e) { /* ignore */ }
    }

    var cupHandleSettings = loadCupHandleSettings();

    // "BB RSI Reversal" (תצוגה בלבד, 1m בלבד) - אותה מוסכמה כמו cupHandleSettings:
    // BBR_DEFAULTS קבוע (כפתור "Defaults"), bbrSettings המצב החי (localStorage).
    // ערכים זהים לברירות-המחדל של dashboard/bbr.py (NEAR_ATR 0.5, BODY_FRAC 0.75, RSI < 30
    // על בר-ההיפוך או על 3 הברים שלפניו; rsiBarOnly=true -> על בר-ההיפוך בלבד).
    // dropOn=false (כבוי כברירת מחדל) = PRIOR_DROP לא מופעל; dropBars/dropAtr הם הערכים כשמדליקים.
    var BBR_DEFAULTS = {nearAtr: 0.5, nearLookback: 2, bodyFrac: 0.75, rsiLevel: 30, rsiBarOnly: false,
                        dropOn: false, dropBars: 20, dropAtr: 6};
    var BBR_STORAGE_KEY = "bbrSettings.v1";
    var BBR_SMA_COLOR = "#FF9800", BBR_UPPER_COLOR = "#7E57C2", BBR_LOWER_COLOR = "#EC407A";
    var BBR_MARKER_COLOR = "#FFEB3B";

    function cloneBbrSettings(s) {
        return {nearAtr: s.nearAtr, nearLookback: s.nearLookback, bodyFrac: s.bodyFrac, rsiLevel: s.rsiLevel, rsiBarOnly: s.rsiBarOnly,
                dropOn: s.dropOn, dropBars: s.dropBars, dropAtr: s.dropAtr};
    }
    function loadBbrSettings() {
        try {
            var raw = localStorage.getItem(BBR_STORAGE_KEY);
            if (!raw) return cloneBbrSettings(BBR_DEFAULTS);
            var parsed = JSON.parse(raw), merged = cloneBbrSettings(BBR_DEFAULTS);
            Object.keys(merged).forEach(function (k) { if (parsed[k] !== undefined) merged[k] = parsed[k]; });
            return merged;
        } catch (e) {
            return cloneBbrSettings(BBR_DEFAULTS);
        }
    }
    function saveBbrSettings(s) {
        try { localStorage.setItem(BBR_STORAGE_KEY, JSON.stringify(s)); } catch (e) { /* ignore */ }
    }
    var bbrSettings = loadBbrSettings();

    // הגדרת כל אינדיקטור: איך לבנות/להסיר את ה-series שלו, ואיך לחשב אותו
    // מתוך מערך הנרות (candles - בדיוק הפורמט של candleSeries.data():
    // {time, open, high, low, close}) והוולום (volumes: {time, value}).
    var DEFS = {
        sma: {
            multi: false,
            create: function (chart, p) {
                return addLine(chart, {
                    color: "#2962FF", lineWidth: 2, priceLineVisible: false,
                    lastValueVisible: true, crosshairMarkerVisible: false,
                    title: "SMA " + p.length,
                });
            },
            compute: function (candles, _volumes, p) {
                return smaPoints(candles.map(closeOf), candles, p.length);
            },
        },
        ema: {
            multi: false,
            create: function (chart, p) {
                return addLine(chart, {
                    color: "#AB47BC", lineWidth: 2, priceLineVisible: false,
                    lastValueVisible: true, crosshairMarkerVisible: false,
                    title: "EMA " + p.length,
                });
            },
            compute: function (candles, _volumes, p) {
                return emaPoints(candles.map(closeOf), candles, p.length);
            },
        },
        // "VWAP" - רפליקה של האינדיקטור המובנה של TradingView (ראו vwapSettings
        // למעלה ו-dashboard/vwap.py). תצוגה בלבד, מחושב בשרת (כמו overnightva) -
        // לא client-side כמו שהיה קודם, כדי שהעוגן (גם Week/.../Century) יהיה
        // נכון גם כשחלק מהעוגן עוד לא נטען בדפדפן (go to date/גלילה-אחורה
        // לתקופה ישנה).
        vwap: {
            multi: false,
            create: function () {
                var primitive = createVwapPrimitive();
                if (window.__tv && window.__tv.candleSeries
                    && typeof window.__tv.candleSeries.attachPrimitive === "function") {
                    window.__tv.candleSeries.attachPrimitive(primitive);
                }
                var label = document.createElement("div");
                label.className = "vwap-status-label";
                var container = document.getElementById("chart-container");
                if (container) container.appendChild(label);
                resetVwapCoverage();
                return {primitive: primitive, label: label};
            },
            remove: function (chart, series) {
                if (window.__tv && window.__tv.candleSeries
                    && typeof window.__tv.candleSeries.detachPrimitive === "function") {
                    window.__tv.candleSeries.detachPrimitive(series.primitive);
                }
                if (series.label && series.label.parentNode) series.label.parentNode.removeChild(series.label);
                resetVwapCoverage();
            },
            setData: function (series, payload, merge) {
                series.primitive.setData(payload.points, payload.mults, vwapSettings, merge);
                // תווית הסטטוס/הברים-האחרונים תמיד לפי ה-points *המלא* אחרי
                // המיזוג (לא payload.points, שבבקשת-merge הוא רק הדלתא שהתווספה -
                // ייתכן שאינו כולל בכלל את הבר האחרון/הכי-עדכני).
                var full = series.primitive.getPoints ? series.primitive.getPoints() : payload.points;
                var mults = series.primitive.getMults ? series.primitive.getMults() : payload.mults;
                updateVwapStatusLabel(series.label, full, mults, vwapSettings);
            },
            fetchAndSet: function (series, symbol) {
                // "Hide VWAP on 1D or Above" - לא שולחים בקשה בכלל, ומנקים כל
                // מה שכבר מצויר (בדיוק כמו המרת symbol - ראו /api/markers לוגיקה
                // דומה), אם הטיים-פריים הנוכחי גס מספיק.
                var tf = (window.__tv && window.__tv.debugState && window.__tv.debugState().currentTimeframe) || "";
                if (vwapSettings.hideOnDailyPlus && (tf === "1d" || tf === "1w")) {
                    series.primitive.setData([], [], vwapSettings, false);
                    updateVwapStatusLabel(series.label, [], [], vwapSettings);
                    resetVwapCoverage();
                    return;
                }
                // מכאן ואילך: מבקשים VWAP בדיוק על טווח-הנרות-הטעונים (לא
                // window.__currentVisibleRange - הטווח-הנראה-על-המסך-בלבד,
                // שבדיוק זו הייתה הבעיה: candles נטענים עם buffer רחב יותר
                // מהנראה, וגם __currentVisibleRange עצמו יכול "להיתקע" בדיוק
                // כש-pan נתקל בקצה הדאטה הטעונה - ראו ההסבר שניתן למשתמש).
                var candles = getCandles();
                if (!candles.length) return;
                var candleFrom = candles[0].time, candleTo = candles[candles.length - 1].time;
                var tier = (window.__tv && window.__tv.getViewTier) ? window.__tv.getViewTier() : null;

                // איפוס מלא (לא merge) כש: אין עדיין כיסוי, symbol/timeframe/tier
                // השתנו (ברים בגודל אחר - אסור לערבב עם מה שהיה, לפי בקשת
                // המשתמש), או שהטווח המבוקש מנותק לגמרי מהכיסוי הקיים (למשל
                // Go to date רחוק - אין מה "למזג", הישן כבר לא רלוונטי).
                var needFullReset = (
                    vwapCoveredFrom === null ||
                    symbol !== vwapCoveredSymbol ||
                    tf !== vwapCoveredTf ||
                    tier !== vwapCoveredTier ||
                    candleFrom > vwapCoveredTo ||
                    candleTo < vwapCoveredFrom
                );

                if (needFullReset) {
                    vwapCoveredSymbol = symbol;
                    vwapCoveredTf = tf;
                    vwapCoveredTier = tier;
                    requestVwapWindow(symbol, candleFrom, candleTo, false);
                    return;
                }
                // הרחבה אחורה (גלילה ישנה יותר נטענה) ו/או קדימה (בר-לייב חדש/
                // Go to date קרוב) - רק מה שבאמת חסר, וממוזג (לא מחליף) עם מה
                // שכבר מצויר. שתי הבקשות יכולות לקרות יחד (נדיר) אם שתי
                // הקצוות התרחבו בו-זמנית.
                if (candleFrom < vwapCoveredFrom) {
                    requestVwapWindow(symbol, candleFrom, vwapCoveredFrom, true);
                }
                if (candleTo > vwapCoveredTo) {
                    requestVwapWindow(symbol, vwapCoveredTo, candleTo, true);
                }
            },
        },
        rsi: {
            multi: true,
            create: function (chart, p) {
                var scaleId = "indicator-rsi";
                // priceScaleId ייעודי, דחוף לרצועה עליונה של הפאנל (scaleMargins) -
                // אותה טכניקה בדיוק כמו הוולום (ראו chart.js: addHistogram +
                // priceScaleId:"volume"), כדי לדמות "sub-panel" בלי תמיכת
                // multi-pane אמיתית ב-LWC 4.x. lastValueVisible:true על שני
                // הקווים - כך LWC מצייר לבד את התגית הצבעונית עם הערך האחרון
                // על ציר ה-Y הימני (סגול/זהב, בדיוק כמו בצילום המסך), בלי
                // שנצטרך לצייר את זה ידנית.
                var main = addLine(chart, {
                    color: RSI_COLOR, lineWidth: 2, priceScaleId: scaleId,
                    priceLineVisible: false, lastValueVisible: true,
                    crosshairMarkerVisible: true, title: "",
                });
                var signal = addLine(chart, {
                    color: RSI_SIGNAL_COLOR, lineWidth: 1.5, priceScaleId: scaleId,
                    priceLineVisible: false, lastValueVisible: true,
                    crosshairMarkerVisible: false, title: "",
                });
                chart.priceScale(scaleId).applyOptions({
                    scaleMargins: {top: RSI_TOP_MARGIN, bottom: 0},
                    borderVisible: true,
                    borderColor: "#2A2E37",
                });
                // דוחקים את הוולום לרצועה צרה מעל ה-RSI - בלי זה שניהם חופפים
                // לאותה רצועה תחתונה (VOLUME_MARGINS_DEFAULT) ומצטיירים זה על
                // זה. מוחזר ל-remove() למטה.
                if (typeof chart.priceScale === "function") {
                    try { chart.priceScale("volume").applyOptions({scaleMargins: VOLUME_MARGINS_WITH_RSI}); }
                    catch (e) {}
                }
                // קווי-רף אופקיים (70/50/30), מקווקוים ועדינים - ה-API המובנה
                // (createPriceLine) מספיק כאן: הם קבועים ולא תלויי-דאטה, אין
                // סיבה לצייר אותם ידנית על ה-canvas בכל פריים כמו את המילויים.
                var lineStyle = (window.LightweightCharts && LightweightCharts.LineStyle
                    && LightweightCharts.LineStyle.Dashed) || 2;
                var priceLines = [
                    {price: RSI_OB, color: "rgba(150,153,164,0.55)"},
                    {price: RSI_MID, color: "rgba(150,153,164,0.28)"},
                    {price: RSI_OS, color: "rgba(150,153,164,0.55)"},
                ].map(function (l) {
                    return main.createPriceLine({
                        price: l.price, color: l.color, lineWidth: 1,
                        lineStyle: lineStyle, axisLabelVisible: true, title: "",
                    });
                });
                // רקע עדין (גוון סגלגל) + מילוי ירוק/אדום מעל 70 / מתחת ל-30 -
                // primitive מצויר על ה-canvas (בדיוק כמו createTradeMarkers
                // ב-chart.js), כי ל-LWC 4.x אין "מילוי בין שני ערכי-סף" מובנה.
                var fillPrimitive = createRsiFillPrimitive(RSI_TOP_MARGIN, RSI_OB, RSI_OS);
                if (typeof main.attachPrimitive === "function") main.attachPrimitive(fillPrimitive);

                var label = document.createElement("div");
                label.className = "rsi-panel-label";
                var container = document.getElementById("chart-container");
                if (container) container.appendChild(label);

                return {main: main, signal: signal, priceLines: priceLines,
                        fillPrimitive: fillPrimitive, label: label};
            },
            remove: function (chart, series) {
                (series.priceLines || []).forEach(function (pl) {
                    try { series.main.removePriceLine(pl); } catch (e) {}
                });
                chart.removeSeries(series.main);
                chart.removeSeries(series.signal);
                if (series.label && series.label.parentNode) series.label.parentNode.removeChild(series.label);
                // מאפסים את המרווח - בלי זה נשאר "חור" ריק בתחתית הגרף הראשי
                // גם אחרי הסרת ה-RSI, כי ל-LWC 4.x אין דרך למחוק price scale.
                chart.priceScale("indicator-rsi").applyOptions({scaleMargins: {top: 0, bottom: 0}});
                // מחזירים לוולום את הרצועה המלאה שהיה לו לפני שה-RSI דחק אותו.
                try { chart.priceScale("volume").applyOptions({scaleMargins: VOLUME_MARGINS_DEFAULT}); }
                catch (e) {}
            },
            setData: function (series, data) {
                series.main.setData(data.main);
                series.signal.setData(data.signal);
                if (series.fillPrimitive) series.fillPrimitive.setPoints(data.main);
                updateRsiLabel(series.label, data);
            },
            compute: function (candles, _volumes, p) {
                var main = rsiPoints(candles.map(closeOf), candles, p.length);
                var signal = smaOfSeries(main, RSI_SIGNAL_LENGTH);
                return {main: main, signal: signal, length: p.length};
            },
        },
        bb: {
            multi: true,
            create: function (chart, p) {
                var mid = addLine(chart, {
                    color: "#2962FF", lineWidth: 1, priceLineVisible: false,
                    lastValueVisible: false, crosshairMarkerVisible: false,
                    title: "BB " + p.length,
                });
                var opts = {
                    color: "rgba(41,98,255,0.55)", lineWidth: 1, priceLineVisible: false,
                    lastValueVisible: false, crosshairMarkerVisible: false,
                };
                var upper = addLine(chart, opts);
                var lower = addLine(chart, opts);
                return {upper: upper, middle: mid, lower: lower};
            },
            remove: function (chart, series) {
                chart.removeSeries(series.upper);
                chart.removeSeries(series.middle);
                chart.removeSeries(series.lower);
            },
            setData: function (series, data) {
                series.upper.setData(data.upper);
                series.middle.setData(data.middle);
                series.lower.setData(data.lower);
            },
            compute: function (candles, _volumes, p) {
                return bollingerPoints(candles.map(closeOf), candles, p.length, p.std);
            },
        },
        // "Overnight VA Levels" - שונה משאר האינדיקטורים כאן: אין compute() מקומי,
        // המספרים (POC/VAH/VAL של חלון-הלילה, לכל יום) מגיעים מהשרת
        // (/api/overnight_levels, ראו app.py) במקום להיות מחושבים מתוך הנרות
        // שכבר על הגרף - כי גבולות ה-RTH (09:30/16:00 ET) הם מושג בשעון ניו-יורק,
        // ואילו candle.time כאן הוא "UTC מזויף" של שעון ישראל (data.py:
        // DISPLAY_TZ) - שחזור הגבולות האלה מתוך epoch-התצוגה היה דורש להפוך שתי
        // המרות-אזור-זמן תלויות-שעון-קיץ נפרדות (ישראל/ארה"ב) בצד הלקוח. ראו
        // fetchAndSet למטה ו-computeAndSet (ניהול-מצב) שמזהה את ה-fetchAndSet
        // הזה ומפנה אליו במקום ל-compute() הרגיל - תוספת מינימלית, לא נוגעת
        // בנתיב הקיים של שאר האינדיקטורים.
        // "Overnight VA Levels" - שלא כמו שאר האינדיקטורים כאן, לא מצויר כ-
        // LineSeries רגיל אלא כ-primitive על ה-canvas (אותה טכניקה בדיוק כמו
        // createRsiFillPrimitive למטה), כדי לצייר כל יום בדיוק בטווח-הפיקסלים
        // של ה-RTH שלו בלבד, עם הפסקה אמיתית מחוץ לכך - דבר ש-LineSeries לא
        // מאפשר (נבדק אמפירית: נקודת-רווח/whitespace לא יוצרת הפסקה חזותית
        // ב-LWC 4.2.3, מחברת קו ישר דרכה בכל זאת). attachPrimitive/
        // detachPrimitive הן נקודת-הרחבה ציבורית ומתועדת של LWC - לא נוגעות
        // בציור הנרות עצמו בשום צורה.
        overnightva: {
            multi: true,
            create: function () {
                var primitive = createOvernightLevelsPrimitive();
                if (window.__tv && window.__tv.candleSeries
                    && typeof window.__tv.candleSeries.attachPrimitive === "function") {
                    window.__tv.candleSeries.attachPrimitive(primitive);
                }
                return {primitive: primitive};
            },
            remove: function (chart, series) {
                if (window.__tv && window.__tv.candleSeries
                    && typeof window.__tv.candleSeries.detachPrimitive === "function") {
                    window.__tv.candleSeries.detachPrimitive(series.primitive);
                }
            },
            setData: function (series, levels) {
                series.primitive.setLevels(levels);
            },
            // תצוגה בלבד: קורא GET על /api/overnight_levels ומצייר את התשובה -
            // לא שולח/יכול לשלוח שום הזמנה, ולא נוגע בשום אסטרטגיה. מטמון
            // פשוט (overnightLevelsCache, למטה) כדי לא לבקש מהשרת מחדש בכל
            // tick של ה-polling (כל ~400ms) - רק כש-הסימבול באמת מתחלף.
            fetchAndSet: function (series, symbol) {
                if (overnightLevelsCache.symbol === symbol && overnightLevelsCache.data) {
                    this.setData(series, overnightLevelsCache.data);
                    return;
                }
                if (overnightLevelsCache.fetching === symbol) return;  // כבר בבקשה פעילה
                overnightLevelsCache.fetching = symbol;
                fetch("/api/overnight_levels?symbol=" + encodeURIComponent(symbol))
                    .then(function (r) { return r.json(); })
                    .then(function (payload) {
                        if (overnightLevelsCache.fetching === symbol) overnightLevelsCache.fetching = null;
                        if (!payload || payload.symbol !== symbol) return;  // תשובה מיושנת
                        var levels = payload.levels || [];
                        overnightLevelsCache = {symbol: symbol, data: levels, fetching: null};
                        var active = ACTIVE.overnightva;
                        if (active) DEFS.overnightva.setData(active.series, levels);
                    })
                    .catch(function () { overnightLevelsCache.fetching = null; });
            },
        },
        // "Cup & Handle" - תצוגה בלבד, תבניות מחושבות בשרת (dashboard/cup_handle.py,
        // דרך /api/cup_handle) - בניגוד ל-overnightva, כאן התבניות תלויות ב-timeframe
        // (לכל טיים-פריים swings/תבניות נפרדות משלו), אז מעקב-הכיסוי (למטה,
        // cupHandleCovered*) כולל גם tf - אותה טכניקה בדיוק כמו vwapCoveredTf.
        cuphandle: {
            multi: true,
            create: function () {
                var primitive = createCupHandlePrimitive();
                if (window.__tv && window.__tv.candleSeries
                    && typeof window.__tv.candleSeries.attachPrimitive === "function") {
                    window.__tv.candleSeries.attachPrimitive(primitive);
                }
                resetCupHandleCoverage();
                return {primitive: primitive};
            },
            remove: function (chart, series) {
                if (window.__tv && window.__tv.candleSeries
                    && typeof window.__tv.candleSeries.detachPrimitive === "function") {
                    window.__tv.candleSeries.detachPrimitive(series.primitive);
                }
                resetCupHandleCoverage();
            },
            setData: function (series, patterns, merge) {
                var full = merge ? mergeCupHandlePatterns(series.primitive.getPatterns(), patterns) : patterns;
                series.primitive.setPatterns(full);
            },
            fetchAndSet: function (series, symbol) {
                var tf = (window.__tv && window.__tv.debugState && window.__tv.debugState().currentTimeframe) || "";
                var candles = getCandles();
                if (!candles.length || !tf) return;
                var candleFrom = candles[0].time, candleTo = candles[candles.length - 1].time;

                var needFullReset = (
                    cupHandleCoveredFrom === null ||
                    symbol !== cupHandleCoveredSymbol ||
                    tf !== cupHandleCoveredTf ||
                    candleFrom > cupHandleCoveredTo ||
                    candleTo < cupHandleCoveredFrom
                );
                if (needFullReset) {
                    cupHandleCoveredSymbol = symbol;
                    cupHandleCoveredTf = tf;
                    requestCupHandleWindow(symbol, tf, candleFrom, candleTo, false);
                    return;
                }
                if (candleFrom < cupHandleCoveredFrom) {
                    requestCupHandleWindow(symbol, tf, candleFrom, cupHandleCoveredFrom, true);
                }
                if (candleTo > cupHandleCoveredTo) {
                    requestCupHandleWindow(symbol, tf, cupHandleCoveredTo, candleTo, true);
                }
            },
        },
        // "BB RSI Reversal" - תצוגה בלבד (בולינגר 3-סיגמא + SMA(21) + סימון "BBR" מתחת לכל בר-היפוך
        // שעובר את הסיגנל). החישוב כולו בשרת (/api/bbr -> dashboard/bbr.py, אותו מודול של המחקר).
        // 1m בלבד: כשהטיים-פריים או ה-tier של הנרות על המסך אינו 1m - לא מצייר כלום.
        // הסימונים על candleSeries.setMarkers (סימוני העסקאות מצוירים ב-canvas primitive נפרד,
        // chart.js: createTradeMarkers, אז אין התנגשות).
        bbr: {
            multi: true,
            create: function (chart) {
                var opts = function (color, title) {
                    return {color: color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false,
                            crosshairMarkerVisible: false, title: title};
                };
                var mid = addLine(chart, opts(BBR_SMA_COLOR, "SMA 21"));
                var upper = addLine(chart, opts(BBR_UPPER_COLOR, "BB 3σ"));
                var lower = addLine(chart, opts(BBR_LOWER_COLOR, "BB 3σ"));
                resetBbrCoverage();
                return {middle: mid, upper: upper, lower: lower, rows: {}, signals: {}};
            },
            remove: function (chart, series) {
                chart.removeSeries(series.upper);
                chart.removeSeries(series.middle);
                chart.removeSeries(series.lower);
                if (window.__tv && window.__tv.candleSeries && typeof window.__tv.candleSeries.setMarkers === "function") {
                    window.__tv.candleSeries.setMarkers([]);
                }
                resetBbrCoverage();
            },
            // merge=true: מוסיף/מחליף לפי זמן (בקשות ימין/שמאל חלקיות); false: מחליף הכול.
            setData: function (series, payload, merge) {
                if (!merge) { series.rows = {}; series.signals = {}; }
                (payload.lines || []).forEach(function (r) { series.rows[r[0]] = r; });
                (payload.signals || []).forEach(function (t) { series.signals[t] = true; });
                var times = Object.keys(series.rows).map(Number).sort(function (a, b) { return a - b; });
                series.middle.setData(times.map(function (t) { return {time: t, value: series.rows[t][1]}; }));
                series.upper.setData(times.map(function (t) { return {time: t, value: series.rows[t][2]}; }));
                series.lower.setData(times.map(function (t) { return {time: t, value: series.rows[t][3]}; }));
                var sigTimes = Object.keys(series.signals).map(Number).sort(function (a, b) { return a - b; });
                if (window.__tv && window.__tv.candleSeries && typeof window.__tv.candleSeries.setMarkers === "function") {
                    window.__tv.candleSeries.setMarkers(sigTimes.map(function (t) {
                        return {time: t, position: "belowBar", color: BBR_MARKER_COLOR, shape: "arrowUp", text: "BBR"};
                    }));
                }
            },
            fetchAndSet: function (series, symbol) {
                var st = (window.__tv && window.__tv.debugState && window.__tv.debugState()) || {};
                var tf = st.currentTimeframe || "";
                var tier = (window.__tv && window.__tv.getViewTier) ? window.__tv.getViewTier() : null;
                if (tf !== "1m" || (tier && tier !== "1m")) {
                    // לא 1m (או נרות מצטברים בזום-אאוט): מנקים ולא מציירים.
                    if (bbrCoveredFrom !== null || Object.keys(series.rows).length) {
                        resetBbrCoverage();
                        DEFS.bbr.setData(series, {lines: [], signals: []}, false);
                    }
                    return;
                }
                var candles = getCandles();
                if (!candles.length) return;
                var candleFrom = candles[0].time, candleTo = candles[candles.length - 1].time;
                var needFullReset = (
                    bbrCoveredFrom === null || symbol !== bbrCoveredSymbol || tf !== bbrCoveredTf ||
                    candleFrom > bbrCoveredTo || candleTo < bbrCoveredFrom
                );
                if (needFullReset) {
                    bbrCoveredSymbol = symbol;
                    bbrCoveredTf = tf;
                    requestBbrWindow(symbol, candleFrom, candleTo, false);
                    return;
                }
                if (candleFrom < bbrCoveredFrom) requestBbrWindow(symbol, candleFrom, bbrCoveredFrom, true);
                // חפיפה של 10 דקות אחורה: הברים האחרונים שכוסו (ושרק נסגרו) מתחדשים/מוחלפים לפי זמן.
                if (candleTo > bbrCoveredTo) requestBbrWindow(symbol, bbrCoveredTo - 600, candleTo, true);
            },
        },
    };

    var ACTIVE = {};  // key -> {series, params}

    // מטמון בקשת "Overnight VA Levels" האחרונה - ראו DEFS.overnightva.fetchAndSet.
    var overnightLevelsCache = {symbol: null, data: null, fetching: null};

    function closeOf(c) { return c.close; }

    // תואם ל-4.x וגם ל-5.x של Lightweight Charts, אותה מוסכמה בדיוק כמו
    // ה-addLine הפרטי בתוך chart.js (לא נגיש מכאן - כפילות קטנה, לא שינוי
    // בקובץ הקיים).
    function addLine(chart, opts) {
        return typeof chart.addLineSeries === "function"
            ? chart.addLineSeries(opts)
            : chart.addSeries(LightweightCharts.LineSeries, opts);
    }

    // ---------- מתמטיקת האינדיקטורים ----------
    // כולן מחזירות מערך {time, value} מיושר לפי candles - נקודות שאין להן
    // עדיין ערך (למשל SMA לפני שהצטברו length ברים) פשוט מדולגות, לא 0/NaN -
    // כך LWC פשוט לא מצייר שם, בדיוק כמו שהיה עם ה-MA20 הקבועה הקיימת.
    function smaPoints(closes, candles, length) {
        length = Math.max(1, Math.floor(length) || 1);
        var out = [], sum = 0;
        for (var i = 0; i < closes.length; i++) {
            sum += closes[i];
            if (i >= length) sum -= closes[i - length];
            if (i >= length - 1) out.push({time: candles[i].time, value: sum / length});
        }
        return out;
    }

    function emaPoints(closes, candles, length) {
        length = Math.max(1, Math.floor(length) || 1);
        var out = [], k = 2 / (length + 1), prev = null;
        for (var i = 0; i < closes.length; i++) {
            if (i < length - 1) continue;
            if (prev === null) {
                // זריעה: ממוצע פשוט על ה-length הראשונים, בדיוק כמו ההגדרה הרגילה.
                var sum = 0;
                for (var j = i - length + 1; j <= i; j++) sum += closes[j];
                prev = sum / length;
            } else {
                prev = closes[i] * k + prev * (1 - k);
            }
            out.push({time: candles[i].time, value: prev});
        }
        return out;
    }

    function rsiPoints(closes, candles, length) {
        length = Math.max(1, Math.floor(length) || 1);
        var out = [];
        if (closes.length < length + 1) return out;
        var gain = 0, loss = 0;
        for (var i = 1; i <= length; i++) {
            var diff = closes[i] - closes[i - 1];
            if (diff > 0) gain += diff; else loss -= diff;
        }
        var avgGain = gain / length, avgLoss = loss / length;
        out.push(rsiPoint(candles[length].time, avgGain, avgLoss));
        for (var k = length + 1; k < closes.length; k++) {
            var d = closes[k] - closes[k - 1];
            var g = d > 0 ? d : 0, l = d < 0 ? -d : 0;
            avgGain = (avgGain * (length - 1) + g) / length;
            avgLoss = (avgLoss * (length - 1) + l) / length;
            out.push(rsiPoint(candles[k].time, avgGain, avgLoss));
        }
        return out;
    }
    function rsiPoint(time, avgGain, avgLoss) {
        var rs = avgLoss === 0 ? Infinity : avgGain / avgLoss;
        var value = avgLoss === 0 ? 100 : 100 - 100 / (1 + rs);
        return {time: time, value: value};
    }

    // "קו הסיגנל" של RSI - ממוצע-נע פשוט על ה-RSI *עצמו* (לא על המחיר), אותה
    // הגדרת ברירת-מחדל בדיוק כמו "RSI-based MA" של TradingView.
    function smaOfSeries(points, length) {
        length = Math.max(1, Math.floor(length) || 1);
        var out = [], sum = 0;
        for (var i = 0; i < points.length; i++) {
            sum += points[i].value;
            if (i >= length) sum -= points[i - length].value;
            if (i >= length - 1) out.push({time: points[i].time, value: sum / length});
        }
        return out;
    }

    // primitive על ה-canvas של קו ה-RSI (main): רקע עדין לכל פאנל ה-RSI (מבדיל
    // אותו חזותית מהגרף הראשי/הוולום), ומילוי ירוק כשה-RSI מעל obLevel / אדום
    // כשמתחתיו ל-osLevel. הטריק למילוי בין קו לסף בלי API ייעודי ב-LWC 4.x:
    // "הצמדת" (clamp) גובה-הפיקסל של כל נקודה לגובה-הסף כשהיא בצד ה"לא רלוונטי"
    // - כך הפוליגון היחיד שמצטייר מתאפס מעצמו (גובה 0) בדיוק היכן שאין חצייה,
    // בלי לחשב נקודות-חיתוך בין קטעים בעצמנו.
    function createRsiFillPrimitive(topMarginFraction, obLevel, osLevel) {
        var points = [], chartRef = null, seriesRef = null, requestUpdate = null;

        function fillZone(ctx, ts, thresholdY, mode, color) {
            var pts = [];
            for (var i = 0; i < points.length; i++) {
                var x = ts.timeToCoordinate(points[i].time);
                if (x === null) continue;
                var y = seriesRef.priceToCoordinate(points[i].value);
                if (y === null) continue;
                var clamped = mode === "above" ? Math.min(y, thresholdY) : Math.max(y, thresholdY);
                pts.push({x: x, y: clamped});
            }
            if (pts.length < 2) return;
            ctx.beginPath();
            ctx.moveTo(pts[0].x, thresholdY);
            for (var j = 0; j < pts.length; j++) ctx.lineTo(pts[j].x, pts[j].y);
            ctx.lineTo(pts[pts.length - 1].x, thresholdY);
            ctx.closePath();
            ctx.fillStyle = color;
            ctx.fill();
        }

        var renderer = {
            draw: function (target) {
                target.useMediaCoordinateSpace(function (scope) {
                    if (!chartRef || !seriesRef) return;
                    var ctx = scope.context;
                    var panelTop = scope.mediaSize.height * topMarginFraction;

                    ctx.save();
                    ctx.fillStyle = "rgba(90,70,160,0.06)";
                    ctx.fillRect(0, panelTop, scope.mediaSize.width, scope.mediaSize.height - panelTop);

                    if (points.length) {
                        var ts = chartRef.timeScale();
                        var yOB = seriesRef.priceToCoordinate(obLevel);
                        var yOS = seriesRef.priceToCoordinate(osLevel);
                        if (yOB !== null) fillZone(ctx, ts, yOB, "above", "rgba(38,90,50,0.6)");
                        if (yOS !== null) fillZone(ctx, ts, yOS, "below", "rgba(120,30,30,0.6)");
                    }
                    ctx.restore();
                });
            },
        };

        var paneView = {
            renderer: function () { return renderer; },
            zOrder: function () { return "bottom"; },  // מתחת לקו ה-RSI/הסיגנל/הקווים המקווקוים
        };

        return {
            attached: function (param) {
                chartRef = param.chart; seriesRef = param.series; requestUpdate = param.requestUpdate;
            },
            detached: function () { chartRef = null; seriesRef = null; requestUpdate = null; },
            paneViews: function () { return [paneView]; },
            updateAllViews: function () {},
            setPoints: function (pts) { points = pts || []; if (requestUpdate) requestUpdate(); },
        };
    }

    // primitive ל"Overnight VA Levels" - אותה טכניקה בדיוק כמו
    // createRsiFillPrimitive למעלה (attached/detached/paneViews/renderer.draw
    // על ה-canvas), אבל כאן כל יום מצויר בדיוק בטווח-הפיקסלים של ה-RTH שלו
    // בלבד (timeToCoordinate על rth_open_epoch/rth_close_epoch של אותו יום) -
    // אין שום ציור מחוץ לטווח הזה, כך שיש הפסקה אמיתית בין יום ליום, לא עוד
    // "פלטו שנמשך" כמו בגרסת ה-LineSeries הקודמת.
    function createOvernightLevelsPrimitive() {
        var levels = [], chartRef = null, seriesRef = null, requestUpdate = null;

        function drawDay(ctx, ts, day) {
            var x0 = ts.timeToCoordinate(day.rth_open_epoch);
            var x1 = ts.timeToCoordinate(day.rth_close_epoch);
            if (x0 === null || x1 === null) return;  // היום הזה כרגע מחוץ לטווח הנראה

            var yPoc = seriesRef.priceToCoordinate(day.poc);
            var yVah = seriesRef.priceToCoordinate(day.vah);
            var yVal = seriesRef.priceToCoordinate(day.val);

            ctx.lineWidth = 1;
            ctx.strokeStyle = OVERNIGHT_VA_COLOR;
            if (yVah !== null) {
                ctx.beginPath();
                ctx.moveTo(x0, yVah);
                ctx.lineTo(x1, yVah);
                ctx.stroke();
            }
            if (yVal !== null) {
                ctx.beginPath();
                ctx.moveTo(x0, yVal);
                ctx.lineTo(x1, yVal);
                ctx.stroke();
            }
            if (yPoc !== null) {
                ctx.lineWidth = 2;
                ctx.strokeStyle = OVERNIGHT_POC_COLOR;
                ctx.beginPath();
                ctx.moveTo(x0, yPoc);
                ctx.lineTo(x1, yPoc);
                ctx.stroke();
            }
        }

        var renderer = {
            draw: function (target) {
                target.useMediaCoordinateSpace(function (scope) {
                    if (!chartRef || !seriesRef || !levels.length) return;
                    var ctx = scope.context;
                    var ts = chartRef.timeScale();
                    ctx.save();
                    for (var i = 0; i < levels.length; i++) drawDay(ctx, ts, levels[i]);
                    ctx.restore();
                });
            },
        };

        var paneView = {
            renderer: function () { return renderer; },
            zOrder: function () { return "top"; },  // מעל הנרות, כדי שהרמות יהיו ברורות
        };

        return {
            attached: function (param) {
                chartRef = param.chart; seriesRef = param.series; requestUpdate = param.requestUpdate;
            },
            detached: function () { chartRef = null; seriesRef = null; requestUpdate = null; },
            paneViews: function () { return [paneView]; },
            updateAllViews: function () {},
            setLevels: function (newLevels) { levels = newLevels || []; if (requestUpdate) requestUpdate(); },
        };
    }

    // "Cup & Handle" - primitive מצויר-יד (canvas), אותה טכניקה בדיוק כמו
    // createOvernightLevelsPrimitive למעלה: כל תבנית (A->B->C->D->E, מ-/api/cup_handle,
    // dashboard/cup_handle.py) מצוירת כ-polyline בת 4 קטעים + תגית-טקסט קטנה
    // בכל נקודה. ציור-רק-מה-שנראה הוא *אוטומטי* כאן, לא לוגיקה נפרדת: כל קריאה
    // ל-timeToCoordinate/priceToCoordinate מחזירה null לנקודה שמחוץ לטווח הנראה,
    // וקטע עם קצה null פשוט לא מצויר (בדיוק אותו מנגנון כמו ב-VWAP/Overnight VA
    // Levels למעלה) - כך שגם 1m עם הרבה תבניות נשאר מהיר (רק הקטעים/תגיות
    // שבאמת על המסך נוגעים ב-canvas).
    function createCupHandlePrimitive() {
        var patterns = [], chartRef = null, seriesRef = null, requestUpdate = null;
        var ORDER = ["a", "b", "c", "d", "e"];

        function drawLabel(ctx, x, y, text) {
            ctx.font = "10px sans-serif";
            var textW = ctx.measureText(text).width;
            var padX = 3, h = 13;
            var lx = x - textW / 2 - padX, ly = y - h - 4;
            ctx.fillStyle = CUP_HANDLE_LABEL_COLOR;
            ctx.fillRect(lx, ly, textW + padX * 2, h);
            ctx.fillStyle = "#fff";
            ctx.fillText(text, lx + padX, ly + h - 3);
        }

        // צל קל על ה-handle (C->E אופקית, D->handle_high אנכית) - כדי שיהיה ברור
        // אילו ברים הבוט מתייחס אליהם כ-handle. מצויר *לפני* הקווים/תוויות (ctx
        // לא נוקה ביניהם, אז סדר הציור בתוך drawPattern הוא סדר-השכבות). אם רק
        // צד אחד מהחלון (C או E) נראה כרגע, מהדקים לקצה ה-canvas (0/width) כדי
        // שהצל ימשיך חלקית במקום להיעלם כליל - אותו רעיון כמו תאריכי-עוגן ב-VWAP.
        function drawHandleShade(ctx, ts, mediaWidth, pattern) {
            var cPt = pattern.points.c, ePt = pattern.points.e, dPt = pattern.points.d;
            if (pattern.handle_high == null || dPt == null) return;
            var x0 = ts.timeToCoordinate(cPt.t);
            var x1 = ts.timeToCoordinate(ePt.t);
            if (x0 === null && x1 === null) return;
            if (x0 === null) x0 = 0;
            if (x1 === null) x1 = mediaWidth;
            var yTop = seriesRef.priceToCoordinate(pattern.handle_high);
            var yBot = seriesRef.priceToCoordinate(dPt.p);
            if (yTop === null || yBot === null) return;
            ctx.fillStyle = CUP_HANDLE_COLOR;
            var prevAlpha = ctx.globalAlpha;
            ctx.globalAlpha = 0.12;
            ctx.fillRect(Math.min(x0, x1), Math.min(yTop, yBot), Math.abs(x1 - x0), Math.abs(yBot - yTop));
            ctx.globalAlpha = prevAlpha;

            // שכבה שנייה, צבע נבדל, על גבי צל ה-handle - רק טווח-הזמן של רצף-החולשה
            // (dashboard/cup_handle.py: weakness_start_time/weakness_end_time) - אותו
            // טווח-אנכי כמו צל ה-handle (D עד handle_high), כדי שהמשתמש יראה בדיוק אילו
            // ברים הבוט מזהה כ"רצף חולשה" בתוך ה-handle השלם.
            if (pattern.weakness) {
                var wx0 = ts.timeToCoordinate(pattern.weakness.start_t);
                var wx1 = ts.timeToCoordinate(pattern.weakness.end_t);
                if (wx0 !== null || wx1 !== null) {
                    if (wx0 === null) wx0 = 0;
                    if (wx1 === null) wx1 = mediaWidth;
                    ctx.fillStyle = WEAKNESS_COLOR;
                    ctx.globalAlpha = 0.28;
                    ctx.fillRect(Math.min(wx0, wx1), Math.min(yTop, yBot),
                                 Math.abs(wx1 - wx0), Math.abs(yBot - yTop));
                    ctx.globalAlpha = prevAlpha;
                }
            }
        }

        function drawPattern(ctx, ts, mediaWidth, pattern) {
            var coords = {}, anyVisible = false;
            for (var i = 0; i < ORDER.length; i++) {
                var label = ORDER[i], pt = pattern.points[label];
                var x = ts.timeToCoordinate(pt.t);
                var y = x === null ? null : seriesRef.priceToCoordinate(pt.p);
                coords[label] = (x === null || y === null) ? null : {x: x, y: y};
                if (coords[label]) anyVisible = true;
            }
            if (!anyVisible) return;

            drawHandleShade(ctx, ts, mediaWidth, pattern);

            ctx.lineWidth = 1.5;
            ctx.strokeStyle = CUP_HANDLE_COLOR;
            for (var j = 0; j < ORDER.length - 1; j++) {
                var p0 = coords[ORDER[j]], p1 = coords[ORDER[j + 1]];
                if (!p0 || !p1) continue;
                ctx.beginPath();
                ctx.moveTo(p0.x, p0.y);
                ctx.lineTo(p1.x, p1.y);
                ctx.stroke();
            }
            for (var k = 0; k < ORDER.length; k++) {
                var c = coords[ORDER[k]];
                if (!c) continue;
                ctx.fillStyle = CUP_HANDLE_COLOR;
                ctx.beginPath();
                ctx.arc(c.x, c.y, 2.5, 0, Math.PI * 2);
                ctx.fill();
                drawLabel(ctx, c.x, c.y, ORDER[k].toUpperCase());
            }
        }

        var renderer = {
            draw: function (target) {
                target.useMediaCoordinateSpace(function (scope) {
                    if (!chartRef || !seriesRef || !patterns.length) return;
                    var ctx = scope.context;
                    var ts = chartRef.timeScale();
                    ctx.save();
                    for (var i = 0; i < patterns.length; i++) drawPattern(ctx, ts, scope.mediaSize.width, patterns[i]);
                    ctx.restore();
                });
            },
        };

        var paneView = {
            renderer: function () { return renderer; },
            zOrder: function () { return "top"; },
        };

        return {
            attached: function (param) {
                chartRef = param.chart; seriesRef = param.series; requestUpdate = param.requestUpdate;
            },
            detached: function () { chartRef = null; seriesRef = null; requestUpdate = null; },
            paneViews: function () { return [paneView]; },
            updateAllViews: function () {},
            setPatterns: function (newPatterns) { patterns = newPatterns || []; if (requestUpdate) requestUpdate(); },
            getPatterns: function () { return patterns; },
        };
    }

    function hexToRgbStr(hex) {
        var m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex || "");
        return m ? (parseInt(m[1], 16) + "," + parseInt(m[2], 16) + "," + parseInt(m[3], 16)) : "41,98,255";
    }

    // "VWAP" - primitive מצויר-יד (canvas), אותה טכניקה בדיוק כמו
    // createOvernightLevelsPrimitive למעלה: ב-LWC
    // 4.2.3 הזה whitespace לא שובר קו (נבדק אמפירית, ראו שם), אז שבירת-הקו בכל
    // איפוס-עוגן (דרישה מפורשת) דורשת ציור-יד מפולח לפי points[i].g (מפתח-
    // העוגן שמגיע מ-/api/vwap: dashboard/vwap.py) - כל פלח מצויר כ-polyline
    // נפרד, בלי קו מחבר בין הפלחים. מצייר גם קו VWAP עצמו, עד 3 רצועות (קו+
    // מילוי שקוף-95%-אחוז = alpha 0.05), ותגית-ערך בקצה הימני לכל קו פעיל
    // (מחליפה את תווית-ציר-המחיר המובנית - אין כזו ל-primitive מצויר-יד).
    function createVwapPrimitive() {
        var points = [], mults = [], settings = null;
        var chartRef = null, seriesRef = null, requestUpdate = null;

        function segments() {
            var segs = [], cur = [], lastGroup = null;
            for (var i = 0; i < points.length; i++) {
                var p = points[i];
                if (p.g !== lastGroup && cur.length) { segs.push(cur); cur = []; }
                cur.push(p);
                lastGroup = p.g;
            }
            if (cur.length) segs.push(cur);
            return segs;
        }

        function drawLine(ctx, ts, segs, key, color, width) {
            ctx.lineWidth = width;
            ctx.strokeStyle = color;
            for (var s = 0; s < segs.length; s++) {
                var seg = segs[s];
                ctx.beginPath();
                var started = false;
                for (var i = 0; i < seg.length; i++) {
                    var v = seg[i][key];
                    if (v === null || v === undefined) continue;
                    var x = ts.timeToCoordinate(seg[i].t);
                    var y = seriesRef.priceToCoordinate(v);
                    if (x === null || y === null) continue;
                    if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
                }
                if (started) ctx.stroke();
            }
        }

        function drawFill(ctx, ts, segs, upKey, loKey, color) {
            ctx.fillStyle = color;
            for (var s = 0; s < segs.length; s++) {
                var seg = segs[s], pts = [];
                for (var i = 0; i < seg.length; i++) {
                    var u = seg[i][upKey];
                    if (u === null || u === undefined) continue;
                    var x = ts.timeToCoordinate(seg[i].t);
                    var y = seriesRef.priceToCoordinate(u);
                    if (x === null || y === null) continue;
                    pts.push({x: x, y: y});
                }
                if (pts.length < 2) continue;
                ctx.beginPath();
                ctx.moveTo(pts[0].x, pts[0].y);
                for (var j = 1; j < pts.length; j++) ctx.lineTo(pts[j].x, pts[j].y);
                for (var k = seg.length - 1; k >= 0; k--) {
                    var l = seg[k][loKey];
                    if (l === null || l === undefined) continue;
                    var x2 = ts.timeToCoordinate(seg[k].t);
                    var y2 = seriesRef.priceToCoordinate(l);
                    if (x2 === null || y2 === null) continue;
                    ctx.lineTo(x2, y2);
                }
                ctx.closePath();
                ctx.fill();
            }
        }

        function drawLabel(ctx, scope, value, color) {
            if (value === null || value === undefined || isNaN(value)) return;
            var y = seriesRef.priceToCoordinate(value);
            if (y === null) return;
            var text = value.toFixed(2);
            ctx.font = "11px sans-serif";
            var textW = ctx.measureText(text).width;
            var padX = 4, h = 16;
            var x = scope.mediaSize.width - textW - padX * 2 - 2;
            ctx.fillStyle = color;
            ctx.fillRect(x, y - h / 2, textW + padX * 2, h);
            ctx.fillStyle = "#fff";
            ctx.fillText(text, x + padX, y + 4);
        }

        var renderer = {
            draw: function (target) {
                target.useMediaCoordinateSpace(function (scope) {
                    if (!chartRef || !seriesRef || !points.length || !settings) return;
                    var ctx = scope.context;
                    var ts = chartRef.timeScale();
                    var segs = segments();
                    ctx.save();

                    settings.bands.forEach(function (b, idx) {
                        if (!b.on || !b.fillOn) return;
                        if (mults[idx] === undefined) return;
                        drawFill(ctx, ts, segs, "u" + idx, "l" + idx, "rgba(" + hexToRgbStr(b.fillColor || b.color) + ",0.05)");
                    });
                    settings.bands.forEach(function (b, idx) {
                        if (!b.on) return;
                        if (mults[idx] === undefined) return;
                        drawLine(ctx, ts, segs, "u" + idx, b.color, b.width);
                        drawLine(ctx, ts, segs, "l" + idx, b.color, b.width);
                    });
                    if (settings.vwapShow) drawLine(ctx, ts, segs, "v", settings.vwapColor, settings.vwapWidth);

                    if (settings.labelsOnScale && points.length) {
                        var last = points[points.length - 1];
                        if (settings.vwapShow) drawLabel(ctx, scope, last.v, settings.vwapColor);
                        settings.bands.forEach(function (b, idx) {
                            if (!b.on) return;
                            if (mults[idx] === undefined) return;
                            drawLabel(ctx, scope, last["u" + idx], b.color);
                            drawLabel(ctx, scope, last["l" + idx], b.color);
                        });
                    }
                    ctx.restore();
                });
            },
        };

        var paneView = {
            renderer: function () { return renderer; },
            zOrder: function () { return "top"; },
        };

        // מוצא את האינדקס הראשון ב-points (ממוין לפי t - ראו mergeVwapPoints)
        // שבו t >= target, בינארי - points יכול להכיל עכשיו הרבה ימים (אחרי
        // תיקון-הכיסוי שממזג עם כל טווח-הנרות-הטעון, לא רק הנראה), אז סריקה
        // ליניארית על כל הנקודות בכל קריאת autoscaleInfo (שקורה כמעט בכל פריים
        // תוך כדי גלילה/זום) הייתה הופכת יקרה.
        function lowerBoundByT(arr, target) {
            var lo = 0, hi = arr.length;
            while (lo < hi) {
                var mid = (lo + hi) >> 1;
                if (arr[mid].t < target) lo = mid + 1; else hi = mid;
            }
            return lo;
        }

        // autoscaleInfo: ה-hook הרשמי של LWC 4.x ל-primitive להשפיע על autoScale
        // של ה-series שהוא מחובר אליו (ISeriesPrimitive) - בלעדיו ה-autoscale
        // של ציר-המחיר הימני מחושב רק לפי הנרות עצמם, אז רצועות VWAP שרחוקות
        // מהמחיר הנוכחי (או אפילו ה-VWAP עצמו בתקופות תנודתיות) נחתכות מעל/
        // מתחת לטווח הנראה. חשוב: מחזיר min/max רק מתוך הנקודות שבאמת *נראות
        // כרגע על המסך* (לפי chartRef.timeScale().getVisibleRange()) - לא מכל
        // points הטעונים (שיכול להיות הרבה ימים אחרי תיקון-הכיסוי) - אחרת
        // הסקייל נמתח לפי מינימום/מקסימום רחוקים-בזמן שאפילו לא רואים, בדיוק
        // כמו ש-TradingView לא עושה. settings.bandsAffectScale=false מוציא את
        // הרצועות מהחישוב לגמרי (נחתכות בשקט בקצה הגרף) - שומר רק VWAP עצמו.
        function computeAutoscaleRange() {
            if (!points.length || !settings || !chartRef) return null;
            var visible = chartRef.timeScale().getVisibleRange();
            if (!visible || visible.from == null || visible.to == null) return null;
            var startIdx = lowerBoundByT(points, visible.from);
            var min = Infinity, max = -Infinity;
            var includeBands = settings.bandsAffectScale !== false;
            for (var i = startIdx; i < points.length && points[i].t <= visible.to; i++) {
                var p = points[i];
                if (settings.vwapShow && p.v != null) {
                    if (p.v < min) min = p.v;
                    if (p.v > max) max = p.v;
                }
                if (!includeBands) continue;
                for (var idx = 0; idx < settings.bands.length; idx++) {
                    var b = settings.bands[idx];
                    if (!b.on) continue;
                    if (mults[idx] === undefined) continue;
                    var u = p["u" + idx], l = p["l" + idx];
                    if (u != null) { if (u < min) min = u; if (u > max) max = u; }
                    if (l != null) { if (l < min) min = l; if (l > max) max = l; }
                }
            }
            if (!isFinite(min) || !isFinite(max)) return null;
            return {priceRange: {minValue: min, maxValue: max}};
        }

        return {
            attached: function (param) {
                chartRef = param.chart; seriesRef = param.series; requestUpdate = param.requestUpdate;
            },
            detached: function () { chartRef = null; seriesRef = null; requestUpdate = null; },
            paneViews: function () { return [paneView]; },
            updateAllViews: function () {},
            autoscaleInfo: function () { return computeAutoscaleRange(); },
            // merge=true ממזג עם מה שכבר יש (de-dup לפי t, "אחרון מנצח" - ראו
            // mergeVwapPoints) במקום להחליף הכל - ראו requestVwapWindow/
            // fetchAndSet: כל בקשה מכסה רק את מה שבאמת חסר מול הנרות הטעונים,
            // לא את כל הטווח-הנראה-כרגע מחדש.
            setData: function (newPoints, newMults, newSettings, merge) {
                points = merge ? mergeVwapPoints(points, newPoints || []) : (newPoints || []);
                mults = newMults || mults || [];
                if (newSettings) settings = newSettings;
                if (requestUpdate) requestUpdate();
            },
            getPoints: function () { return points; },
            getMults: function () { return mults; },
        };
    }

    // ממזגת שתי מערכי-points לפי t (unix epoch, מוסכמת display-epoch כמו בכל
    // מקום אחר כאן) - בהתנגשות (אותו t בשני המערכים) incoming מנצח: זה בדיוק
    // הבר-החי-כרגע, שה-VWAP שלו משתנה בכל טיק, אז התשובה החדשה חייבת לדרוס את
    // הישנה ולא להישמר ממנה (לפי בקשת המשתמש). התוצאה תמיד ממוינת לפי t - אחרת
    // segments()/drawLine למעלה (שמניחים סדר עולה) היו נשברים.
    function mergeVwapPoints(existing, incoming) {
        if (!incoming.length) return existing;
        if (!existing.length) return incoming.slice().sort(function (a, b) { return a.t - b.t; });
        var map = {};
        for (var i = 0; i < existing.length; i++) map[existing[i].t] = existing[i];
        for (var j = 0; j < incoming.length; j++) map[incoming[j].t] = incoming[j];
        var merged = [];
        for (var k in map) merged.push(map[k]);
        merged.sort(function (a, b) { return a.t - b.t; });
        return merged;
    }

    // תווית status-line של VWAP (פינה שמאלית-עליונה) - אותה טכניקה בדיוק כמו
    // updateRsiLabel למטה (DOM, לא canvas, כדי לערבב צבעים בקלות בתוך שורה).
    function updateVwapStatusLabel(label, pointsArr, multsArr, settings) {
        if (!label) return;
        if (!settings.valuesInStatusLine || !pointsArr || !pointsArr.length) {
            label.style.display = "none";
            return;
        }
        label.style.display = "block";
        var last = pointsArr[pointsArr.length - 1];
        var html = '<span class="vwap-label-title">VWAP</span>';
        if (settings.vwapShow && last.v != null) {
            html += '<span style="color:' + settings.vwapColor + '">' + last.v.toFixed(2) + '</span>';
        }
        settings.bands.forEach(function (b, idx) {
            if (!b.on) return;
            if (multsArr[idx] === undefined) return;
            var u = last["u" + idx];
            if (u != null) html += '<span style="color:' + b.color + '">' + u.toFixed(2) + '</span>';
        });
        label.innerHTML = html;
    }

    // טווח ה-VWAP שכבר "מכוסה" (בפועל מצויר) כרגע - בניגוד ל-window.__currentVisibleRange
    // (הטווח הנראה-על-המסך בלבד), זה עוקב אחרי מה שבאמת ביקשנו+קיבלנו, כדי
    // ש-fetchAndSet למטה ידע לבקש רק את מה שחסר (ולמזג) במקום להחליף הכל בכל
    // פעם. מתאפס (null) כש"מה שכבר צויר" כבר לא רלוונטי: symbol/timeframe/tier/
    // הגדרות-VWAP שהשתנו, או VWAP שהוסר - ראו resetVwapCoverage.
    var vwapCoveredFrom = null, vwapCoveredTo = null;
    var vwapCoveredSymbol = null, vwapCoveredTf = null, vwapCoveredTier = null;

    function resetVwapCoverage() {
        vwapCoveredFrom = null;
        vwapCoveredTo = null;
        vwapCoveredSymbol = null;
        vwapCoveredTf = null;
        vwapCoveredTier = null;
    }

    var vwapRequestSeq = 0;
    // merge=false: מחליפה הכל (איפוס מלא - symbol/timeframe/tier/הגדרות חדשים,
    // או טווח-מנותק לגמרי מהכיסוי הקיים) - staleness-guard רגיל לפי seq, כמו
    // קודם, כדי שתשובה ישנה שמגיעה באיחור לא תדרוס תשובה חדשה יותר.
    // merge=true: ממזגת רק את מה שחסר (הרחבה אחורה/קדימה מעל מה שכבר מכוסה) -
    // בלי staleness-guard: כל תשובת-merge תקפה ושימושית בפני עצמה (מכסה טווח
    // שעוד לא היה מכוסה) בלי קשר לסדר-ההגעה שלה מול בקשות merge אחרות.
    function requestVwapWindow(symbol, from, to, merge) {
        var active = ACTIVE.vwap;
        if (!active || !symbol || from == null || to == null) return;
        var allMults = vwapSettings.bands.map(function (b) { return b.mult; });
        var mySeq = ++vwapRequestSeq;
        var url = "/api/vwap?symbol=" + encodeURIComponent(symbol) +
            "&from=" + Math.round(from) + "&to=" + Math.round(to) +
            "&anchor=" + encodeURIComponent(vwapSettings.anchor) +
            "&source=" + encodeURIComponent(vwapSettings.source) +
            "&band_mode=" + encodeURIComponent(vwapSettings.bandMode) +
            "&vwap_tf=" + encodeURIComponent(vwapSettings.vwapTimeframe) +
            "&mults=" + allMults.join(",") +
            "&seq=" + mySeq;
        fetch(url).then(function (r) { return r.json(); }).then(function (payload) {
            if (!payload || payload.symbol !== symbol) return;
            if (!merge && mySeq !== vwapRequestSeq) return;
            var cur = ACTIVE.vwap;
            if (!cur) return;
            DEFS.vwap.setData(cur.series, payload, !!merge);
            if (merge) {
                if (vwapCoveredFrom === null || from < vwapCoveredFrom) vwapCoveredFrom = from;
                if (vwapCoveredTo === null || to > vwapCoveredTo) vwapCoveredTo = to;
            } else {
                vwapCoveredFrom = from;
                vwapCoveredTo = to;
            }
        }).catch(function () {});
    }

    // טווח "Cup & Handle" שכבר מכוסה - אותה טכניקה בדיוק כמו vwapCoveredFrom/To
    // למעלה (symbol+timeframe, לא tier - תבנית לא תלויה ב-LOD tier). מפתח-הדדופ
    // במיזוג הוא e.t (epoch הבר-השובר) - ייחודי מעצם ה-dedup ב-dashboard/cup_handle.py.
    var cupHandleCoveredFrom = null, cupHandleCoveredTo = null;
    var cupHandleCoveredSymbol = null, cupHandleCoveredTf = null;

    // "BB RSI Reversal" - אותה טכניקת-כיסוי כמו VWAP/Cup & Handle (symbol+tf; לא tier, כי
    // ב-fetchAndSet כבר מנקים כשה-tier אינו 1m). requestBbrWindow מבקש [from,to] עם warm-up בשרת.
    var bbrCoveredFrom = null, bbrCoveredTo = null, bbrCoveredSymbol = null, bbrCoveredTf = null;
    function resetBbrCoverage() {
        bbrCoveredFrom = null; bbrCoveredTo = null; bbrCoveredSymbol = null; bbrCoveredTf = null;
    }
    var bbrRequestSeq = 0;
    function requestBbrWindow(symbol, from, to, merge) {
        var active = ACTIVE.bbr;
        if (!active || !symbol || from == null || to == null) return;
        var mySeq = ++bbrRequestSeq;
        var url = "/api/bbr?symbol=" + encodeURIComponent(symbol) + "&timeframe=1m" +
            "&from=" + Math.round(from) + "&to=" + Math.round(to) +
            "&near_atr=" + bbrSettings.nearAtr + "&near_lookback=" + bbrSettings.nearLookback + "&body_frac=" + bbrSettings.bodyFrac +
            "&rsi_level=" + bbrSettings.rsiLevel + "&rsi_bar_only=" + (bbrSettings.rsiBarOnly ? "1" : "0") +
            "&drop_on=" + (bbrSettings.dropOn ? "1" : "0") + "&drop_bars=" + bbrSettings.dropBars +
            "&drop_atr=" + bbrSettings.dropAtr +
            "&seq=" + mySeq;
        fetch(url).then(function (r) { return r.json(); }).then(function (payload) {
            if (!payload || payload.symbol !== symbol) return;
            if (!merge && mySeq !== bbrRequestSeq) return;
            var cur = ACTIVE.bbr;
            if (!cur) return;
            DEFS.bbr.setData(cur.series, payload, !!merge);
            if (merge) {
                if (bbrCoveredFrom === null || from < bbrCoveredFrom) bbrCoveredFrom = from;
                if (bbrCoveredTo === null || to > bbrCoveredTo) bbrCoveredTo = to;
            } else {
                bbrCoveredFrom = from;
                bbrCoveredTo = to;
            }
        }).catch(function () {});
    }

    function resetCupHandleCoverage() {
        cupHandleCoveredFrom = null;
        cupHandleCoveredTo = null;
        cupHandleCoveredSymbol = null;
        cupHandleCoveredTf = null;
    }

    function mergeCupHandlePatterns(existing, incoming) {
        if (!incoming.length) return existing;
        if (!existing.length) return incoming;
        var map = {};
        for (var i = 0; i < existing.length; i++) map[existing[i].points.e.t] = existing[i];
        for (var j = 0; j < incoming.length; j++) map[incoming[j].points.e.t] = incoming[j];
        var merged = [];
        for (var k in map) merged.push(map[k]);
        merged.sort(function (a, b) { return a.points.a.t - b.points.a.t; });
        return merged;
    }

    var cupHandleRequestSeq = 0;
    function requestCupHandleWindow(symbol, timeframe, from, to, merge) {
        var active = ACTIVE.cuphandle;
        if (!active || !symbol || !timeframe || from == null || to == null) return;
        var mySeq = ++cupHandleRequestSeq;
        function opt(v) { return v === null || v === undefined ? "" : v; }  // null -> "" (= off server-side)
        var url = "/api/cup_handle?symbol=" + encodeURIComponent(symbol) +
            "&timeframe=" + encodeURIComponent(timeframe) +
            "&from=" + Math.round(from) + "&to=" + Math.round(to) +
            "&detection_version=" + encodeURIComponent(cupHandleSettings.detectionVersion) +
            "&ma20_support=" + (cupHandleSettings.ma20Support ? "1" : "0") +
            "&handle_depth_max=" + cupHandleSettings.handleDepthMax +
            "&rim_min=" + cupHandleSettings.rimMin + "&rim_max=" + cupHandleSettings.rimMax +
            "&cup_min_atr=" + cupHandleSettings.cupMinAtr +
            "&cup_max_bars=" + opt(cupHandleSettings.cupMaxBars) +
            "&cup_max_atr=" + opt(cupHandleSettings.cupMaxAtr) +
            "&handle_min_frac=" + cupHandleSettings.handleMinFrac +
            "&handle_min_red_bars=" + cupHandleSettings.handleMinRedBars +
            "&handle_max_single_drop=" + opt(cupHandleSettings.handleMaxSingleDrop) +
            "&handle_max_frac=" + cupHandleSettings.handleMaxFrac +
            "&handle_max_bars=" + opt(cupHandleSettings.handleMaxBars) +
            "&quiet_before_breakout=" + (cupHandleSettings.quietBeforeBreakout ? "1" : "0") +
            "&quiet_frac=" + cupHandleSettings.quietFrac +
            "&handle_converge=" + (cupHandleSettings.handleConverge ? "1" : "0") +
            "&handle_low_early=" + (cupHandleSettings.handleLowEarly ? "1" : "0") +
            "&seq=" + mySeq;
        fetch(url).then(function (r) { return r.json(); }).then(function (payload) {
            if (!payload || payload.symbol !== symbol || payload.timeframe !== timeframe) return;
            if (!merge && mySeq !== cupHandleRequestSeq) return;
            var cur = ACTIVE.cuphandle;
            if (!cur) return;
            DEFS.cuphandle.setData(cur.series, payload.patterns || [], !!merge);
            if (merge) {
                if (cupHandleCoveredFrom === null || from < cupHandleCoveredFrom) cupHandleCoveredFrom = from;
                if (cupHandleCoveredTo === null || to > cupHandleCoveredTo) cupHandleCoveredTo = to;
            } else {
                cupHandleCoveredFrom = from;
                cupHandleCoveredTo = to;
            }
        }).catch(function () {});
    }

    // מעדכן את תווית "RSI 14 close" בפינה השמאלית-עליונה של הפאנל - טקסט
    // ה-DOM (לא canvas) כדי לערבב בקלות שני צבעים בתוך שורה אחת.
    function updateRsiLabel(label, data) {
        if (!label) return;
        var container = document.getElementById("chart-container");
        if (container) label.style.top = (container.clientHeight * RSI_TOP_MARGIN + 6) + "px";
        var lastMain = data.main.length ? data.main[data.main.length - 1].value : null;
        var lastSignal = data.signal.length ? data.signal[data.signal.length - 1].value : null;
        label.innerHTML =
            '<span class="rsi-label-title">RSI ' + data.length + ' close</span>' +
            '<span class="rsi-label-main">' + (lastMain === null ? "—" : lastMain.toFixed(2)) + '</span>' +
            '<span class="rsi-label-signal">' + (lastSignal === null ? "—" : lastSignal.toFixed(2)) + '</span>';
    }

    function bollingerPoints(closes, candles, length, stdMult) {
        length = Math.max(1, Math.floor(length) || 1);
        stdMult = stdMult || 2;
        var upper = [], middle = [], lower = [];
        for (var i = length - 1; i < closes.length; i++) {
            var sum = 0;
            for (var j = i - length + 1; j <= i; j++) sum += closes[j];
            var mean = sum / length;
            var variance = 0;
            for (var k = i - length + 1; k <= i; k++) variance += Math.pow(closes[k] - mean, 2);
            var sd = Math.sqrt(variance / length);
            var t = candles[i].time;
            middle.push({time: t, value: mean});
            upper.push({time: t, value: mean + stdMult * sd});
            lower.push({time: t, value: mean - stdMult * sd});
        }
        return {upper: upper, middle: middle, lower: lower};
    }

    // ---------- ניהול מצב: הוספה/הסרה/רענון ----------
    function getCandles() {
        return (window.__tv && window.__tv.candleSeries) ? window.__tv.candleSeries.data() : [];
    }
    function getVolumes() {
        return (window.__tv && window.__tv.volumeSeries) ? window.__tv.volumeSeries.data() : [];
    }

    function paramsFor(key) {
        // querySelectorAll('.indicator-param-input') לא עובד - Dash עוטף
        // dcc.Input(type="number") ב-div (עם כפתורי +/- stepper) שנושא את
        // ה-className שנתנו, לא ה-<input> עצמו. שאילתה ישירה לפי תחילית ה-id
        // (ייחודי לכל אינדיקטור+פרמטר) עוקפת את זה, בלי תלות במבנה-העטיפה.
        var params = {};
        document.querySelectorAll('input[id^="ind-' + key + '-"]').forEach(function (inp) {
            var pname = inp.id.slice(("ind-" + key + "-").length);
            params[pname] = parseFloat(inp.value);
        });
        return params;
    }

    function computeAndSet(key) {
        var def = ACTIVE[key];
        if (!def || !window.__tv || !window.__tv.chart) return;
        // "Overnight VA Levels" הוא היחיד כאן בלי compute() מקומי - המספרים
        // מגיעים מהשרת (ראו DEFS.overnightva.fetchAndSet). ענף נוסף, לא נוגע
        // בנתיב הקיים: לכל אינדיקטור אחר (ש-fetchAndSet לא קיים אצלו)
        // ה-if הזה פשוט False, והקוד ממשיך בדיוק כמו קודם.
        if (DEFS[key].fetchAndSet) {
            var symbol = (window.__tv.debugState && window.__tv.debugState().currentSymbol) || "";
            if (symbol) DEFS[key].fetchAndSet(def.series, symbol);
            return;
        }
        var candles = getCandles();
        if (!candles.length) return;
        var data = DEFS[key].compute(candles, getVolumes(), def.params);
        if (DEFS[key].setData) DEFS[key].setData(def.series, data);
        else def.series.setData(data);
    }

    function refreshAll() {
        Object.keys(ACTIVE).forEach(computeAndSet);
    }

    function setRowState(key, active) {
        var addBtn = document.getElementById("ind-" + key + "-add");
        var removeBtn = document.getElementById("ind-" + key + "-remove");
        if (addBtn) addBtn.style.display = active ? "none" : "";
        if (removeBtn) removeBtn.style.display = active ? "" : "none";
    }

    function addIndicator(key) {
        if (ACTIVE[key]) return;  // מותר עותק אחד בלבד
        if (!window.__tv || !window.__tv.chart) return;
        var def = DEFS[key];
        var params = paramsFor(key);
        var series = def.create(window.__tv.chart, params);
        ACTIVE[key] = {series: series, params: params};
        computeAndSet(key);
        setRowState(key, true);
        if (key === "vwap") { try { localStorage.setItem(VWAP_ACTIVE_KEY, "1"); } catch (e) {} }
    }

    function removeIndicator(key) {
        var active = ACTIVE[key];
        if (!active) return;
        var def = DEFS[key];
        if (def.remove) def.remove(window.__tv.chart, active.series);
        else window.__tv.chart.removeSeries(active.series);
        delete ACTIVE[key];
        setRowState(key, false);
        if (key === "vwap") { try { localStorage.setItem(VWAP_ACTIVE_KEY, "0"); } catch (e) {} }
    }

    // ---------- תפריט: פתיחה/סגירה + כפתורי Add/Remove ----------
    function toggleMenu(force) {
        var menu = document.getElementById("indicators-menu");
        if (!menu) return;
        var show = force !== undefined ? force : menu.style.display === "none";
        menu.style.display = show ? "block" : "none";
    }

    // ---------- דיאלוג הגדרות VWAP (vwap-settings-overlay, app.py) ----------
    // כל השדות html.* גולמיים (לא dcc.*) - ראו ההערה הארוכה ב-app.py מעל
    // vwap-pane-inputs. populateVwapSettingsForm/readVwapSettingsFromForm הם
    // ה-DOM<->vwapSettings bridge היחיד - שום State של Dash לא מעורב.
    function vwapFillFormFrom(s) {
        function setChecked(id, v) { var el = document.getElementById(id); if (el) el.checked = !!v; }
        function setVal(id, v) { var el = document.getElementById(id); if (el) el.value = v; }
        setChecked("vwap-in-hide1d", s.hideOnDailyPlus);
        setVal("vwap-in-anchor", s.anchor);
        setVal("vwap-in-source", s.source);
        setVal("vwap-in-offset", s.offset);
        setVal("vwap-in-bandmode", s.bandMode);
        setVal("vwap-in-timeframe", s.vwapTimeframe);
        setChecked("vwap-style-vwap-show", s.vwapShow);
        setVal("vwap-style-vwap-color", s.vwapColor);
        setVal("vwap-style-vwap-width", s.vwapWidth);
        setChecked("vwap-style-labels-on-scale", s.labelsOnScale);
        setChecked("vwap-style-values-in-status", s.valuesInStatusLine);
        setChecked("vwap-style-bands-affect-scale", s.bandsAffectScale);
        s.bands.forEach(function (b, i) {
            var n = i + 1;
            setChecked("vwap-in-band" + n + "-on", b.on);
            setVal("vwap-in-band" + n + "-mult", b.mult);
            setChecked("vwap-style-band" + n + "-on", b.on);
            setVal("vwap-style-band" + n + "-color", b.color);
            setVal("vwap-style-band" + n + "-width", b.width);
            setChecked("vwap-style-band" + n + "-fill-on", b.fillOn);
            setVal("vwap-style-band" + n + "-fill-color", b.fillColor);
        });
    }

    function readVwapSettingsFromForm() {
        function num(id, dflt) {
            var el = document.getElementById(id);
            if (!el) return dflt;
            var v = parseFloat(el.value);
            return isNaN(v) ? dflt : v;
        }
        function str(id, dflt) { var el = document.getElementById(id); return el ? el.value : dflt; }
        function chk(id) { var el = document.getElementById(id); return !!(el && el.checked); }
        var s = {
            hideOnDailyPlus: chk("vwap-in-hide1d"),
            anchor: str("vwap-in-anchor", "Session"),
            source: str("vwap-in-source", "hlc3"),
            offset: num("vwap-in-offset", 0),
            bandMode: str("vwap-in-bandmode", "Standard Deviation"),
            vwapTimeframe: str("vwap-in-timeframe", "chart"),
            vwapShow: chk("vwap-style-vwap-show"),
            vwapColor: str("vwap-style-vwap-color", VWAP_COLOR_DEFAULT),
            vwapWidth: num("vwap-style-vwap-width", 1),
            labelsOnScale: chk("vwap-style-labels-on-scale"),
            valuesInStatusLine: chk("vwap-style-values-in-status"),
            bandsAffectScale: chk("vwap-style-bands-affect-scale"),
            bands: [],
        };
        for (var i = 1; i <= 3; i++) {
            // Band on/off מופיע גם ב-Inputs וגם ב-Style (בדיוק כמו ב-TradingView
            // האמיתי) - שני התיבות מסונכרנות על change (ראו למטה), אז קריאת אחת
            // מהן כאן מספיקה; Inputs היא "המקור" הרשמי כי שם המכפיל יושב.
            s.bands.push({
                on: chk("vwap-in-band" + i + "-on"),
                mult: num("vwap-in-band" + i + "-mult", i),
                color: str("vwap-style-band" + i + "-color", VWAP_BAND_COLORS_DEFAULT[i - 1]),
                width: num("vwap-style-band" + i + "-width", 1),
                fillOn: chk("vwap-style-band" + i + "-fill-on"),
                fillColor: str("vwap-style-band" + i + "-fill-color", VWAP_BAND_COLORS_DEFAULT[i - 1]),
            });
        }
        return s;
    }

    function applyVwapSettings(newSettings) {
        vwapSettings = newSettings;
        saveVwapSettings(vwapSettings);
        // הגדרות חדשות (anchor/source/band_mode/mults/vwap_tf) => הנקודות הישנות
        // מחושבות לפי נוסחה/טווח-ברים אחר - אסור למזג אותן עם מה שיבוא עכשיו,
        // איפוס מלא מכריח fetchAndSet (למעלה) לבקש-ולהחליף מחדש.
        resetVwapCoverage();
        if (ACTIVE.vwap) computeAndSet("vwap");
    }

    // ---------- דיאלוג הגדרות Cup & Handle (cuphandle-settings-overlay, app.py) ----------
    function cupHandleFillFormFrom(s) {
        function setChecked(id, v) { var el = document.getElementById(id); if (el) el.checked = !!v; }
        function setVal(id, v) { var el = document.getElementById(id); if (el) el.value = (v === null || v === undefined) ? "" : v; }
        setVal("ch-in-version", s.detectionVersion);
        setChecked("ch-in-ma20", s.ma20Support);
        setVal("ch-in-handledepth", s.handleDepthMax);
        setVal("ch-in-rimmin", s.rimMin);
        setVal("ch-in-rimmax", s.rimMax);
        setVal("ch-in-cupminatr", s.cupMinAtr);
        setVal("ch-in-cupmaxbars", s.cupMaxBars);
        setVal("ch-in-cupmaxatr", s.cupMaxAtr);
        setVal("ch-in-handleminfrac", s.handleMinFrac);
        setVal("ch-in-handlemaxfrac", s.handleMaxFrac);
        setVal("ch-in-handleminredbars", s.handleMinRedBars);
        setVal("ch-in-handlemaxsingledrop", s.handleMaxSingleDrop);
        setVal("ch-in-handlemaxbars", s.handleMaxBars);
        setChecked("ch-in-quietbreakout", s.quietBeforeBreakout);
        setVal("ch-in-quietfrac", s.quietFrac);
        setChecked("ch-in-handleconverge", s.handleConverge);
        setChecked("ch-in-handlelowearly", s.handleLowEarly);
    }

    function readCupHandleSettingsFromForm() {
        function num(id, dflt) {
            var el = document.getElementById(id);
            if (!el) return dflt;
            var v = parseFloat(el.value);
            return isNaN(v) ? dflt : v;
        }
        // שדות "blank = off" (Cup Max Bars/ATR, Handle Max Single Drop) - שדה ריק או לא-מספרי
        // => null (כבוי), לא נופל לברירת-מחדל קודמת - "ריק" הוא ערך תקף בכוונה כאן.
        function numOrNull(id) {
            var el = document.getElementById(id);
            if (!el || el.value === "") return null;
            var v = parseFloat(el.value);
            return isNaN(v) ? null : v;
        }
        function str(id, dflt) { var el = document.getElementById(id); return el ? el.value : dflt; }
        function chk(id) { var el = document.getElementById(id); return !!(el && el.checked); }
        return {
            detectionVersion: str("ch-in-version", CUP_HANDLE_DEFAULTS.detectionVersion),
            ma20Support: chk("ch-in-ma20"),
            handleDepthMax: num("ch-in-handledepth", CUP_HANDLE_DEFAULTS.handleDepthMax),
            rimMin: num("ch-in-rimmin", CUP_HANDLE_DEFAULTS.rimMin),
            rimMax: num("ch-in-rimmax", CUP_HANDLE_DEFAULTS.rimMax),
            cupMinAtr: num("ch-in-cupminatr", CUP_HANDLE_DEFAULTS.cupMinAtr),
            cupMaxBars: numOrNull("ch-in-cupmaxbars"),
            cupMaxAtr: numOrNull("ch-in-cupmaxatr"),
            handleMinFrac: num("ch-in-handleminfrac", CUP_HANDLE_DEFAULTS.handleMinFrac),
            handleMaxFrac: num("ch-in-handlemaxfrac", CUP_HANDLE_DEFAULTS.handleMaxFrac),
            handleMinRedBars: num("ch-in-handleminredbars", CUP_HANDLE_DEFAULTS.handleMinRedBars),
            handleMaxSingleDrop: numOrNull("ch-in-handlemaxsingledrop"),
            handleMaxBars: numOrNull("ch-in-handlemaxbars"),
            quietBeforeBreakout: chk("ch-in-quietbreakout"),
            quietFrac: num("ch-in-quietfrac", CUP_HANDLE_DEFAULTS.quietFrac),
            handleConverge: chk("ch-in-handleconverge"),
            handleLowEarly: chk("ch-in-handlelowearly"),
        };
    }

    function applyCupHandleSettings(newSettings) {
        cupHandleSettings = newSettings;
        saveCupHandleSettings(cupHandleSettings);
        // כל השדות האלה משנים את ההגדרה עצמה בשרת (detection_version/ma20_support/
        // handle_depth_max/rim range) => התבניות הישנות לא תקפות יותר - איפוס מלא
        // מכריח fetchAndSet (DEFS.cuphandle) לבקש-ולהחליף מחדש, "משתנה -> נצבע
        // מיידית" בדיוק כמו שהתבקש.
        resetCupHandleCoverage();
        if (ACTIVE.cuphandle) computeAndSet("cuphandle");
    }

    var cupHandleInputsMaterialized = false;
    function materializeCupHandleInputs() {
        if (cupHandleInputsMaterialized) return;
        cupHandleInputsMaterialized = true;
        var slots = document.querySelectorAll(".ch-input-slot");
        slots.forEach(function (slot) {
            var d = slot.dataset;
            var inp = document.createElement("input");
            inp.type = d.chType;
            inp.id = d.chId;
            if (d.chClass) inp.className = d.chClass;
            if (d.chStep !== undefined) inp.step = d.chStep;
            if (d.chMin !== undefined) inp.min = d.chMin;
            if (d.chMax !== undefined) inp.max = d.chMax;
            if (d.chValue !== undefined) inp.value = d.chValue;
            slot.replaceWith(inp);
        });
    }

    function openCupHandleSettingsModal() {
        materializeCupHandleInputs();
        cupHandleFillFormFrom(cupHandleSettings);
        var overlay = document.getElementById("cuphandle-settings-overlay");
        if (overlay) overlay.classList.add("open");
    }
    function closeCupHandleSettingsModal() {
        var overlay = document.getElementById("cuphandle-settings-overlay");
        if (overlay) overlay.classList.remove("open");
    }

    // ---------- דיאלוג הגדרות BB RSI Reversal (bbr-settings-overlay, app.py) ----------
    var bbrInputsMaterialized = false;
    function materializeBbrInputs() {
        if (bbrInputsMaterialized) return;
        bbrInputsMaterialized = true;
        document.querySelectorAll(".bbr-input-slot").forEach(function (slot) {
            var d = slot.dataset;
            var inp = document.createElement("input");
            inp.type = d.bbrType;
            inp.id = d.bbrId;
            if (d.bbrClass) inp.className = d.bbrClass;
            if (d.bbrStep !== undefined) inp.step = d.bbrStep;
            if (d.bbrMin !== undefined) inp.min = d.bbrMin;
            if (d.bbrMax !== undefined) inp.max = d.bbrMax;
            if (d.bbrValue !== undefined) inp.value = d.bbrValue;
            slot.replaceWith(inp);
        });
    }
    function bbrFillFormFrom(s) {
        var set = function (id, v) { var el = document.getElementById(id); if (el) el.value = v; };
        set("bbr-in-nearatr", s.nearAtr);
        set("bbr-in-nearlookback", s.nearLookback);
        set("bbr-in-bodyfrac", s.bodyFrac);
        set("bbr-in-rsilevel", s.rsiLevel);
        var chk = document.getElementById("bbr-in-rsibaronly"); if (chk) chk.checked = !!s.rsiBarOnly;
        var dchk = document.getElementById("bbr-in-dropon"); if (dchk) dchk.checked = !!s.dropOn;
        set("bbr-in-dropbars", s.dropBars);
        set("bbr-in-dropatr", s.dropAtr);
    }
    function readBbrSettingsFromForm() {
        var num = function (id, dflt) {
            var el = document.getElementById(id), v = el ? parseFloat(el.value) : NaN;
            return isNaN(v) ? dflt : v;
        };
        var chk = document.getElementById("bbr-in-rsibaronly");
        return {
            nearAtr: Math.max(0, num("bbr-in-nearatr", BBR_DEFAULTS.nearAtr)),
            nearLookback: Math.max(1, Math.min(21, Math.round(num("bbr-in-nearlookback", BBR_DEFAULTS.nearLookback)))),
            bodyFrac: Math.max(0.01, num("bbr-in-bodyfrac", BBR_DEFAULTS.bodyFrac)),
            rsiLevel: num("bbr-in-rsilevel", BBR_DEFAULTS.rsiLevel),
            rsiBarOnly: !!(chk && chk.checked),
            dropOn: !!(document.getElementById("bbr-in-dropon") || {}).checked,
            dropBars: Math.max(2, Math.min(20, Math.round(num("bbr-in-dropbars", BBR_DEFAULTS.dropBars)))),
            dropAtr: Math.max(0.5, num("bbr-in-dropatr", BBR_DEFAULTS.dropAtr)),
        };
    }
    function applyBbrSettings(newSettings) {
        bbrSettings = newSettings;
        saveBbrSettings(bbrSettings);
        // כל שדה משנה את הסיגנל עצמו בשרת => איפוס מלא כדי לבקש-ולהחליף מחדש.
        resetBbrCoverage();
        if (ACTIVE.bbr) computeAndSet("bbr");
    }
    function openBbrSettingsModal() {
        materializeBbrInputs();
        bbrFillFormFrom(bbrSettings);
        var overlay = document.getElementById("bbr-settings-overlay");
        if (overlay) overlay.classList.add("open");
    }
    function closeBbrSettingsModal() {
        var overlay = document.getElementById("bbr-settings-overlay");
        if (overlay) overlay.classList.remove("open");
    }

    // html.Input לא קיים ב-dash.html 4.4.1 (השם שמור ל-dcc.Input) - app.py
    // (_vwap_input) מרנדר placeholder <span class="vwap-input-slot" data-vwap-*>
    // במקום כל checkbox/number/color; מחליפים כאן ל-<input> DOM אמיתי, בלי
    // שכבת-עטיפה, לפני המילוי הראשון של הטופס. פעם אחת בלבד (רץ כשהדיאלוג
    // נפתח לראשונה - בטוח שה-DOM של Dash כבר mounted באותו רגע).
    var vwapInputsMaterialized = false;
    function materializeVwapInputs() {
        if (vwapInputsMaterialized) return;
        vwapInputsMaterialized = true;
        var slots = document.querySelectorAll(".vwap-input-slot");
        slots.forEach(function (slot) {
            var d = slot.dataset;
            var inp = document.createElement("input");
            inp.type = d.vwapType;
            inp.id = d.vwapId;
            if (d.vwapClass) inp.className = d.vwapClass;
            if (d.vwapStep !== undefined) inp.step = d.vwapStep;
            if (d.vwapMin !== undefined) inp.min = d.vwapMin;
            if (d.vwapMax !== undefined) inp.max = d.vwapMax;
            if (d.vwapValue !== undefined) inp.value = d.vwapValue;
            slot.replaceWith(inp);
        });
    }

    function openVwapSettingsModal() {
        materializeVwapInputs();
        vwapFillFormFrom(vwapSettings);
        var overlay = document.getElementById("vwap-settings-overlay");
        if (overlay) overlay.classList.add("open");
    }
    function closeVwapSettingsModal() {
        var overlay = document.getElementById("vwap-settings-overlay");
        if (overlay) overlay.classList.remove("open");
    }
    function switchVwapTab(tab) {
        var isInputs = tab === "inputs";
        var tIn = document.getElementById("vwap-tab-inputs"), tSt = document.getElementById("vwap-tab-style");
        var pIn = document.getElementById("vwap-pane-inputs"), pSt = document.getElementById("vwap-pane-style");
        if (tIn) tIn.classList.toggle("goto-tab-active", isInputs);
        if (tSt) tSt.classList.toggle("goto-tab-active", !isInputs);
        if (pIn) pIn.style.display = isInputs ? "flex" : "none";
        if (pSt) pSt.style.display = isInputs ? "none" : "flex";
    }
    // Band on/off מסונכרן בין Inputs ל-Style (אותו boolean, שתי תיבות - ראו
    // readVwapSettingsFromForm). שינוי בכל אחת מעדכן את השנייה מיד.
    document.addEventListener("change", function (e) {
        var m = e.target && e.target.id && e.target.id.match(/^vwap-(in|style)-band([123])-on$/);
        if (!m) return;
        var other = m[1] === "in" ? "vwap-style-band" + m[2] + "-on" : "vwap-in-band" + m[2] + "-on";
        var el = document.getElementById(other);
        if (el) el.checked = e.target.checked;
    });

    document.addEventListener("click", function (e) {
        if (e.target.closest(".indicator-settings-btn")) {
            var row = e.target.closest(".indicator-row");
            if (row && row.getAttribute("data-key") === "vwap") openVwapSettingsModal();
            if (row && row.getAttribute("data-key") === "cuphandle") openCupHandleSettingsModal();
            if (row && row.getAttribute("data-key") === "bbr") openBbrSettingsModal();
            return;
        }
        if (e.target.closest("#bbr-settings-close") || e.target.closest("#bbr-settings-cancel")) {
            closeBbrSettingsModal();
            return;
        }
        if (e.target.id === "bbr-settings-overlay") { closeBbrSettingsModal(); return; }
        if (e.target.closest("#bbr-settings-defaults")) {
            bbrFillFormFrom(BBR_DEFAULTS);  // רק ממלא את הטופס - לא מיושם עד OK
            return;
        }
        if (e.target.closest("#bbr-settings-ok")) {
            applyBbrSettings(readBbrSettingsFromForm());
            closeBbrSettingsModal();
            return;
        }
        if (e.target.closest("#vwap-settings-close") || e.target.closest("#vwap-settings-cancel")) {
            closeVwapSettingsModal();
            return;
        }
        if (e.target.id === "vwap-settings-overlay") { closeVwapSettingsModal(); return; }
        if (e.target.closest("#vwap-tab-inputs")) { switchVwapTab("inputs"); return; }
        if (e.target.closest("#vwap-tab-style")) { switchVwapTab("style"); return; }
        if (e.target.closest("#vwap-settings-defaults")) {
            vwapFillFormFrom(VWAP_DEFAULTS);  // רק ממלא את הטופס - עדיין לא מיושם/נשמר עד OK
            return;
        }
        if (e.target.closest("#vwap-settings-ok")) {
            applyVwapSettings(readVwapSettingsFromForm());
            closeVwapSettingsModal();
            return;
        }
        if (e.target.closest("#cuphandle-settings-close") || e.target.closest("#cuphandle-settings-cancel")) {
            closeCupHandleSettingsModal();
            return;
        }
        if (e.target.id === "cuphandle-settings-overlay") { closeCupHandleSettingsModal(); return; }
        if (e.target.closest("#cuphandle-settings-defaults")) {
            cupHandleFillFormFrom(CUP_HANDLE_DEFAULTS);  // רק ממלא את הטופס - לא מיושם עד OK
            return;
        }
        if (e.target.closest("#cuphandle-settings-ok")) {
            applyCupHandleSettings(readCupHandleSettingsFromForm());
            closeCupHandleSettingsModal();
            return;
        }
        if (e.target.closest("#indicators-btn")) { toggleMenu(); return; }
        var addBtn = e.target.closest(".indicator-add-btn");
        if (addBtn) {
            var row = addBtn.closest(".indicator-row");
            if (row) addIndicator(row.getAttribute("data-key"));
            return;
        }
        var removeBtn = e.target.closest(".indicator-remove-btn");
        if (removeBtn) {
            var row2 = removeBtn.closest(".indicator-row");
            if (row2) removeIndicator(row2.getAttribute("data-key"));
            return;
        }
        if (!e.target.closest("#indicators-menu") && !e.target.closest("#indicators-btn")) {
            toggleMenu(false);
        }
    });
    document.addEventListener("keydown", function (e) {
        if (e.key === "Escape") { toggleMenu(false); closeVwapSettingsModal(); closeCupHandleSettingsModal(); closeBbrSettingsModal(); }
    });

    // משחזר את מצב ה-VWAP (פעיל/כבוי) אחרי רענון דף - אותה מוסכמה כמו
    // vwapSettings (localStorage), אבל לשאלה הנפרדת "האם להדליק בכלל", לא
    // "באילו הגדרות". addIndicator("vwap") דורש window.__tv.chart מוכן - הוא
    // לא קיים עדיין ברגע שהסקריפט הזה רץ (ה-layout של Dash עוד לא mounted),
    // אז poll קצר (לא event, כמו שאר הקובץ) עד שהוא מופיע, פעם אחת בלבד.
    (function restoreVwapActiveOnLoad() {
        var alreadyActive = false;  // "VWAP" כבר "Add"-ed פעם אחת מתוך הבדיקה הזו
        var tries = 0, MAX_TRIES = 100;  // ~20s (200ms * 100) - אם לא נטען עד אז, מוותרים
        var iv = setInterval(function () {
            tries++;
            if (alreadyActive || tries > MAX_TRIES) { clearInterval(iv); return; }
            var wantActive;
            try { wantActive = localStorage.getItem(VWAP_ACTIVE_KEY) === "1"; } catch (e) { wantActive = false; }
            if (!wantActive) { clearInterval(iv); return; }
            if (!window.__tv || !window.__tv.chart || !window.__tv.candleSeries) return;
            if (!getCandles().length) return;  // נרות עדיין לא נטענו - VWAP בלי candles לא אומר כלום
            alreadyActive = true;
            clearInterval(iv);
            addIndicator("vwap");
        }, 200);
    })();

    // ---------- זיהוי שינוי-דאטה (LOD/לייב/סימבול חדש) ----------
    var lastSig = "";
    // VWAP כבר לא תלוי כאן ב-window.__currentVisibleRange (הטווח-הנראה-בלבד) -
    // fetchAndSet שלו (למעלה) מבוסס על getCandles() (טווח-הנרות-הטעונים
    // בפועל), אז sig (candles.length/last.time/last.close, ממש למטה) כבר
    // מספיק: הוא משתנה בדיוק כש-candles.length גדל (גלילה/זום/Go to date שטענו
    // דאטה חדש) או כש-last.close משתנה (טיק-לייב) - שני המקרים היחידים
    // שבאמת דורשים בקשת-VWAP חדשה. זום-בלבד (בלי טעינת דאטה חדש) לא משנה את
    // sig בכלל, ונכון שלא - אין צורך לבקש VWAP מחדש על דאטה שכבר מכוסה.
    setInterval(function () {
        if (!Object.keys(ACTIVE).length) return;
        var candles = getCandles();
        if (!candles.length) return;
        var last = candles[candles.length - 1];
        var sig = candles.length + "|" + last.time + "|" + last.close;
        if (sig !== lastSig) { lastSig = sig; refreshAll(); }
    }, POLL_MS);
})();
