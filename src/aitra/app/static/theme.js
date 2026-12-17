"use strict";
// Loaded at the top of <head>, before anything is drawn: puts the theme chosen in "Cài đặt" on <html>
// (data-theme="light" | "dark"), so a dark page never flashes white. "auto" (Theo máy, the default)
// follows the phone's setting, also when it changes while the page is open. The choice is kept on this
// device under its own key; a missing or unknown value means "auto".
(function () {
  var KEY = "aitra-theme-v1";
  var CHOICES = ["auto", "light", "dark"];
  var BAR = { light: "#f3f3f3", dark: "#202020" }; // the browser's top bar, same as the page background
  var media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  function choice() {
    var v = null;
    try { v = window.localStorage.getItem(KEY); } catch (e) { /* storage off: follow the phone */ }
    return CHOICES.indexOf(v) >= 0 ? v : "auto";
  }
  function apply() {
    var c = choice();
    var theme = c === "auto" ? (media && media.matches ? "dark" : "light") : c;
    var root = document.documentElement;
    root.setAttribute("data-theme", theme);
    root.setAttribute("data-theme-choice", c);
    var bars = document.querySelectorAll('meta[name="theme-color"]');
    for (var i = 0; i < bars.length; i++) bars[i].setAttribute("content", BAR[theme]);
    return theme;
  }
  function set(c) {
    if (CHOICES.indexOf(c) < 0) c = "auto";
    try { window.localStorage.setItem(KEY, c); } catch (e) { /* kept for this visit only */ }
    return apply();
  }
  apply();
  if (media) {
    if (media.addEventListener) media.addEventListener("change", apply);
    else if (media.addListener) media.addListener(apply);
  }
  window.aitraTheme = { KEY: KEY, choice: choice, set: set, apply: apply };
})();
