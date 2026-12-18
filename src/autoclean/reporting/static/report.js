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

  function enhance(root) {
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
