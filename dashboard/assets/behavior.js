/* חוזה ההתנהגות: הודעות אישור, הרצה אוטומטית עם השהיה, הרצה מחדש בשינוי טיים-פריים,
   סימון פרמטרים ששונו מהערך שנטען + איפוס, והרצה ממתינה אחרי "טען והרץ". */
(function () {
    // ---------- הודעות (toast) ----------
    var box = null;
    function toast(msg, kind) {
        if (!box) { box = document.createElement("div"); box.id = "toast-box"; document.body.appendChild(box); }
        var t = document.createElement("div"); t.className = "toast " + (kind || "info"); t.textContent = msg; box.appendChild(t);
        setTimeout(function () { t.classList.add("show"); }, 10);
        setTimeout(function () { t.classList.remove("show"); setTimeout(function () { t.remove(); }, 300); }, kind === "error" ? 6000 : 2600);
    }
    window.__toast = toast;
    function watchText(id, fn) {
        var last = null;
        setInterval(function () {
            var el = document.getElementById(id); if (!el) return;
            var txt = (el.textContent || "").trim();
            if (txt !== last) { var prev = last; last = txt; if (prev !== null && txt) fn(txt, el); }
        }, 400);
    }
    watchText("run-label", function (txt) { var m = txt.match(/^(ריצה #\d+)/); toast((m ? m[1] + " הסתיימה · " : "הריצה הסתיימה · ") + ((document.getElementById("lab-head-result") || {}).textContent || "").trim(), "ok"); });
    watchText("ver-msg", function (txt) { toast(txt, /נמחק/.test(txt) ? "warn" : "ok"); });
    watchText("tester-error", function (txt, el) { if (!el.hidden) toast(txt, "error"); });

    // ---------- הרצה ----------
    function runBtn() { return document.getElementById("tester-run-btn"); }
    function runNow() {
        var a = document.activeElement; if (a && a.blur) a.blur();
        setTimeout(function () { var b = runBtn(); if (b && !b.disabled) b.click(); }, 150);
    }
    function activeTf() { var b = document.querySelector(".tf-btn.active"); return b ? b.textContent.trim() : ""; }
    function autoRunOn() { var c = document.querySelector("#auto-run input[type=checkbox]"); return !!(c && c.checked); }
    function hasResult() { return /עסקאות/.test((document.getElementById("lab-head-result") || {}).textContent || ""); }
    function flashRun(msg) { var b = runBtn(); if (!b) return; b.classList.add("attention"); b.title = msg || ""; setTimeout(function () { b.classList.remove("attention"); }, 4000); }
    var debounce = null;
    function staleNow() {
        var b = document.getElementById("stale-badge"); if (!b) return;
        if (!/עסקאות/.test((document.getElementById("lab-head-result") || {}).textContent || "")) return;
        b.textContent = "ערכים שונו, טרם הורץ"; b.classList.add("on");
    }
    document.addEventListener("input", function (e) {
        var f = e.target && e.target.closest && e.target.closest(".param-field"); if (!f) return;
        markChanged(f); staleNow();
        clearTimeout(debounce);
        if (!autoRunOn()) return;
        if (activeTf() === "1m") { flashRun("ריצה אוטומטית כבויה בנרות דקה (ריצה ארוכה). לחץ להרצה."); return; }
        debounce = setTimeout(runNow, 1000);
    }, true);
    document.addEventListener("change", function (e) {
        var f = e.target && e.target.closest && e.target.closest(".param-field"); if (!f) return;
        markChanged(f); staleNow();
        if (e.target.type === "checkbox" && autoRunOn() && activeTf() !== "1m") { clearTimeout(debounce); debounce = setTimeout(runNow, 400); }
    }, true);
    // שינוי טיים-פריים -> הרצה מחדש של התוצאה הקיימת
    var lastTf = null;
    setInterval(function () {
        var tf = activeTf(); if (!tf) return;
        if (lastTf !== null && tf !== lastTf && hasResult()) { toast("הטיים-פריים השתנה ל-" + tf + ", מריץ מחדש", "info"); setTimeout(runNow, 1500); }
        lastTf = tf;
    }, 500);
    // ריצה ממתינה (מ"טען והרץ" בכרטיס): app.py כותב ל-pending-run, כאן מחכים שהגרף יתחלף
    window.__pendingRun = function () { setTimeout(runNow, 1600); };

    // ---------- פרמטרים: סימון שינוי מהערך שנטען + איפוס ----------
    function fieldValue(f) {
        var cb = f.querySelector("input[type=checkbox]"); if (cb) return cb.checked ? "true" : "false";
        var inp = f.querySelector("input"); return inp ? String(inp.value) : "";
    }
    function same(a, b) { if (a === b) return true; var x = parseFloat(a), y = parseFloat(b); return !isNaN(x) && !isNaN(y) && Math.abs(x - y) < 1e-9; }
    function markChanged(f) {
        var orig = f.getAttribute("data-orig"); if (orig === null) return;
        var cur = fieldValue(f); var changed = !same(cur, orig);
        if (f.classList.contains("changed") !== changed) f.classList.toggle("changed", changed);
        var hint = f.querySelector(".orig-hint");
        var want = "נטען: " + (orig === "true" ? "דלוק" : orig === "false" ? "כבוי" : orig);
        if (changed) {
            if (!hint) { hint = document.createElement("span"); hint.className = "orig-hint"; hint.textContent = want; f.appendChild(hint); }
            else if (hint.textContent !== want) hint.textContent = want;        // כותבים רק כשבאמת השתנה - אחרת לולאת mutation
        } else if (hint) hint.remove();
    }
    // כותב ערך לשדה כך שגם React/Dash יקבל אותו: setter מקורי + input, ואז focusout/blur
    // אמיתיים - dcc.Input עם debounce משדר לשרת רק ביציאה מהשדה (או אחרי הפסקת הקלדה),
    // ו-blur() על שדה שלא היה בפוקוס לא עושה כלום (ה-QA מצא ש"חזרה" הציגה 15 אבל הריצה המשיכה עם 60).
    function setNative(inp, v) {
        var setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
        try { inp.focus(); } catch (err) {}
        setter.call(inp, v);
        inp.dispatchEvent(new Event("input", {bubbles: true}));
        inp.dispatchEvent(new Event("change", {bubbles: true}));
        inp.dispatchEvent(new FocusEvent("focusout", {bubbles: true}));
        inp.dispatchEvent(new FocusEvent("blur"));
        try { inp.blur(); } catch (err) {}
    }
    document.addEventListener("click", function (e) {
        var r = e.target && e.target.closest && e.target.closest(".param-reset");
        if (r) {
            var f = r.closest(".param-field"); var orig = f.getAttribute("data-orig");
            var cb = f.querySelector("input[type=checkbox]");
            if (cb) { if ((cb.checked ? "true" : "false") !== orig) cb.click(); }
            else { var inp = f.querySelector("input"); if (inp) setNative(inp, orig); }
            setTimeout(function () { markChanged(f); }, 50);
            return;
        }
        if (e.target.closest && e.target.closest("#revert-btn")) {
            document.querySelectorAll(".param-field.changed .param-reset").forEach(function (b) { b.click(); });
            toast("הערכים חזרו למה שנטען", "ok");
        }
    }, true);
    // רק כשנוספים כרטיסי פרמטרים חדשים (טעינת אסטרטגיה), לא על כל שינוי ב-DOM
    var pending = null;
    new MutationObserver(function (muts) {
        var relevant = muts.some(function (m) {
            return [].some.call(m.addedNodes, function (n) { return n.nodeType === 1 && (n.classList.contains("param-field") || (n.querySelector && n.querySelector(".param-field"))); });
        });
        if (!relevant) return;
        clearTimeout(pending); pending = setTimeout(function () { document.querySelectorAll(".param-field").forEach(markChanged); }, 50);
    }).observe(document.documentElement, {childList: true, subtree: true});
})();
