/* מצב בהיר / כהה: data-theme על <html>, נשמר ב-localStorage, ומעדכן גם את צבעי הגרף */
(function () {
    var KEY = "sl_theme";
    function chartColors(light) {
        return light ? {bg: "#FFFFFF", text: "#374151", grid: "rgba(17,24,39,0.08)", border: "#D1D5DB"}
                     : {bg: "#000000", text: "#C8CDD6", grid: "rgba(240,243,250,0.09)", border: "#363C4A"};
    }
    function applyChart(light) {
        var c = chartColors(light);
        try {
            if (window.__tv && window.__tv.chart) {
                window.__tv.chart.applyOptions({layout: {background: {type: "solid", color: c.bg}, textColor: c.text},
                                                grid: {vertLines: {color: c.grid}, horzLines: {color: c.grid}},
                                                rightPriceScale: {borderColor: c.border}, timeScale: {borderColor: c.border}});
            }
            if (window.__lab && window.__lab.equityChart) {
                window.__lab.equityChart.applyOptions({layout: {textColor: light ? "#4B5563" : "#8B90A0"}});
            }
        } catch (e) {}
    }
    function apply(theme) {
        var light = theme === "light";
        document.documentElement.setAttribute("data-theme", light ? "light" : "dark");
        var btn = document.getElementById("theme-toggle"); if (btn) btn.textContent = light ? "\u2600" : "\u263E";
        applyChart(light);
    }
    var saved = null; try { saved = localStorage.getItem(KEY); } catch (e) {}
    apply(saved || "dark");
    // הכפתור נוצר ע"י Dash אחרי הסקריפט: מסנכרנים את הסמל כשהוא מופיע (QA: סמל שגוי אחרי רענון במצב בהיר)
    var armIcon = setInterval(function () {
        var btn = document.getElementById("theme-toggle"); if (!btn) return;
        clearInterval(armIcon); btn.textContent = document.documentElement.getAttribute("data-theme") === "light" ? "\u2600" : "\u263E";
    }, 300);
    document.addEventListener("click", function (e) {
        if (!e.target.closest || !e.target.closest("#theme-toggle")) return;
        var next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
        try { localStorage.setItem(KEY, next); } catch (err) {}
        apply(next);
    });
    // הגרף נוצר אחרי הטעינה - מחילים שוב כשהוא מופיע
    var tries = 0, t = setInterval(function () { tries++; if (window.__tv && window.__tv.chart) { applyChart(document.documentElement.getAttribute("data-theme") === "light"); clearInterval(t); } if (tries > 60) clearInterval(t); }, 500);
})();
