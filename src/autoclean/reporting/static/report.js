/* Hover/focus tooltips for chart marks. Text is inserted with textContent only. */
(function () {
  "use strict";
  var tip = null;

  function ensureTip() {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "viz-tip";
      tip.setAttribute("role", "tooltip");
      tip.hidden = true;
      document.body.appendChild(tip);
    }
    return tip;
  }

  function show(el, x, y) {
    var box = ensureTip();
    box.textContent = el.getAttribute("data-tip") || "";
    box.hidden = false;
    box.style.left = Math.round(x) + "px";
    box.style.top = Math.round(y) + "px";
  }

  function hide() {
    if (tip) tip.hidden = true;
  }

  // One tab stop per chart; arrow keys move between its marks (roving tabindex).
  function enableKeyboard(svg) {
    if (svg.getAttribute("data-keys")) return;
    var marks = Array.prototype.slice.call(svg.querySelectorAll("[data-tip]"));
    if (!marks.length) return;
    svg.setAttribute("data-keys", "1");
    marks.forEach(function (mark, i) { mark.setAttribute("tabindex", i === 0 ? "0" : "-1"); });
    svg.addEventListener("keydown", function (event) {
      var index = marks.indexOf(document.activeElement);
      if (index < 0) return;
      var next = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
      if (event.key === "Home") next = -index;
      if (event.key === "End") next = marks.length - 1 - index;
      if (next === undefined) return;
      event.preventDefault();
      var target = marks[Math.max(0, Math.min(marks.length - 1, index + next))];
      marks[index].setAttribute("tabindex", "-1");
      target.setAttribute("tabindex", "0");
      target.focus();
    });
  }

  function enhance(root) {
    (root || document).querySelectorAll("svg.viz").forEach(enableKeyboard);
    (root || document).querySelectorAll(".viz [data-tip]").forEach(function (el) {
      if (el.getAttribute("data-enhanced")) return;
      el.setAttribute("data-enhanced", "1");
      var title = el.querySelector("title");
      if (title) {
        el.setAttribute("aria-label", title.textContent);
        title.remove();
      }
      el.addEventListener("pointermove", function (e) { show(el, e.clientX, e.clientY); });
      el.addEventListener("pointerleave", hide);
      el.addEventListener("focus", function () {
        var r = el.getBoundingClientRect();
        show(el, r.left + r.width / 2, r.top);
      });
      el.addEventListener("blur", hide);
    });
  }

  window.AutoCleanViz = { enhance: enhance };
  document.addEventListener("scroll", hide, { passive: true });
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () { enhance(document); });
  } else {
    enhance(document);
  }
})();
