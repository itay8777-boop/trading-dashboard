/* מזהה דפדפן (עוגייה sl_sid): השרת שומר תוצאות לכל דפדפן בנפרד (app.py: _R()) */
(function () {
    if (!/(?:^|; )sl_sid=/.test(document.cookie)) {
        var id = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2);
        document.cookie = "sl_sid=" + id + "; path=/; max-age=31536000; SameSite=Lax";
    }
})();
