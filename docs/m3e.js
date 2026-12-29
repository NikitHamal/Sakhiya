/* Behavior for the M3 Expressive parts in m3e.css. The same file is in the Sakhiya and Shrota repos.
   Plain script, no dependencies. Pages keep working without it. */
(function () {
  "use strict";
  var still = matchMedia("(prefers-reduced-motion: reduce)");
  var NS = "http://www.w3.org/2000/svg";
  var clock = function (s) { s = Math.max(0, Math.floor(+s || 0)); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };

  /* Wavy progress. value and buffer run 0 to 1; the wave is flat unless playing. */
  class Wave extends HTMLElement {
    constructor() { super(); this._v = 0; this._b = 0; this._amp = 0; this._on = false; this._ind = false; this._t = 0; this._phase = 0; }
    connectedCallback() {
      if (!this._svg) {
        this._svg = document.createElementNS(NS, "svg"); this._svg.setAttribute("aria-hidden", "true");
        ["t", "b", "a"].forEach(k => { var p = document.createElementNS(NS, "path"); p.setAttribute("class", k); this._svg.append(p); this["_" + k + "p"] = p; });
        this._dot = document.createElementNS(NS, "circle"); this._dot.setAttribute("class", "s"); this._dot.setAttribute("r", "2"); this._svg.append(this._dot);
        this.append(this._svg);
      }
      if (this.hasAttribute("indeterminate")) this._ind = true;
      this._ro = new ResizeObserver(() => { this._w = this.clientWidth; this.draw(); this.run(); }); this._ro.observe(this);
    }
    disconnectedCallback() { this._ro.disconnect(); cancelAnimationFrame(this._raf); this._raf = 0; }
    get value() { return this._v; }
    set value(v) { this._v = Math.max(0, Math.min(1, +v || 0)); this._ind = false; this.draw(); }
    get buffer() { return this._b; }
    set buffer(v) { this._b = Math.max(0, Math.min(1, +v || 0)); this.draw(); }
    get playing() { return this._on; }
    set playing(v) { if (this._on !== !!v) { this._on = !!v; this.run(); } }
    get indeterminate() { return this._ind; }
    set indeterminate(v) { this._ind = !!v; this.run(); }
    run() {
      if (this._raf || !this._w) return;
      this._t = performance.now();
      var step = now => {
        var dt = Math.min(.05, (now - this._t) / 1000), goal = (this._on || this._ind) && !still.matches ? 1 : 0; this._t = now;
        this._amp += (goal - this._amp) * Math.min(1, dt * 9); if (Math.abs(goal - this._amp) < .01) this._amp = goal;
        if (goal) this._phase = (this._phase + dt) % 1000;
        this.draw();
        this._raf = this.isConnected && this._w && (goal || this._amp) ? requestAnimationFrame(step) : 0;
      };
      this._raf = requestAnimationFrame(step);
    }
    line(x0, x1, A) {
      if (x1 - x0 < .5) return "M" + x0.toFixed(1) + " 8h.1";
      if (A < .05) return "M" + x0.toFixed(1) + " 8H" + x1.toFixed(1);
      var d = "", L = 32, x = x0;
      for (;; x = Math.min(x1, x + 3)) { d += (d ? "L" : "M") + x.toFixed(1) + " " + (8 + A * Math.sin((x / L - this._phase) * 2 * Math.PI)).toFixed(2); if (x >= x1) break; }
      return d;
    }
    draw() {
      var w = this._w; if (!w || !this._svg) return;
      var a = 2, b = w - 2;
      if (this._ind) {
        var u = still.matches ? .35 : (this._phase * .7) % 1.4, s = Math.max(0, u - .4) * w, e = Math.min(1, u) * w;
        this._tp.setAttribute("d", this.line(a, b, 0)); this._bp.setAttribute("d", ""); this._dot.style.display = "none";
        this._ap.setAttribute("d", e - s > 6 && s < b ? this.line(Math.max(a, s), Math.min(b, e), 3 * this._amp) : ""); return;
      }
      var x = a + this._v * (b - a), seek = this.hasAttribute("seek"), g = seek ? 8 : 8, y = Math.max(x, a + this._b * (b - a));
      this._ap.setAttribute("d", x - a > (seek ? g : .5) ? this.line(a, seek ? x - g : x, 3 * this._amp) : seek ? "" : this.line(a, a + .5, 0));
      this._bp.setAttribute("d", y - x > g + 1 ? this.line(x + g, y, 0) : "");
      var from = y - x > g + 1 ? y : x + g;
      this._tp.setAttribute("d", b - from > 1 ? this.line(from, b, 0) : "");
      this._dot.setAttribute("cy", 8); this._dot.setAttribute("cx", b); this._dot.style.display = b - x > g ? "" : "none";
    }
  }
  customElements.define("m3-wave", Wave);

  /* <m3-audio src dur label>: play, seek, time. One plays at a time. */
  var current = null;
  class Player extends HTMLElement {
    static get observedAttributes() { return ["src", "dur", "label"]; }
    connectedCallback() {
      if (this._btn) return;
      this._btn = document.createElement("button"); this._btn.type = "button"; this._btn.className = "icon-btn tonal"; this._btn.innerHTML = '<span class="ms i-play_arrow" aria-hidden="true"></span>';
      var box = document.createElement("div"); box.className = "seek";
      this._wave = document.createElement("m3-wave"); this._wave.setAttribute("seek", "");
      this._in = document.createElement("input"); this._in.type = "range"; this._in.min = 0; this._in.max = 1000; this._in.step = 50; this._in.value = 0; this._in.setAttribute("aria-label", "Audio position");
      box.append(this._wave, this._in);
      this._time = document.createElement("span"); this._time.className = "time";
      this.append(this._btn, box, this._time);
      this._btn.onclick = () => this.toggle();
      this._in.oninput = () => {
        this._drag = true;
        var f = this._in.value / 1000, d = this.length_, t = f * d;
        this._wave.value = f;
        this._time.textContent = clock(t) + " / " + clock(d);
        this._in.setAttribute("aria-valuetext", clock(t) + " of " + clock(d));
      };
      this._in.onchange = () => { this._drag = false; this.seek(this._in.value / 1000); };
      this.sync();
    }
    disconnectedCallback() { if (!this.isConnected) this.pause(); }
    attributeChangedCallback(n) { if (n === "src") this.reset(); this.sync(); }
    get src() { return this.getAttribute("src") || ""; }
    set src(v) { this.setAttribute("src", v); }
    get length_() { var d = this._a && this._a.duration; return isFinite(d) && d > 0 ? d : +this.getAttribute("dur") || 0; }
    reset() { if (this._a) { this._a.pause(); this._a.removeAttribute("src"); this._a = null; } }
    audio() {
      if (!this._a) {
        var a = this._a = new Audio(this.src);
        ["play", "pause", "timeupdate", "loadedmetadata", "ended"].forEach(e => a.addEventListener(e, () => { if (this._a === a) this.sync(); }));
      }
      return this._a;
    }
    toggle() { var a = this.audio(); if (a.paused) { if (current && current !== this) current.pause(); current = this; a.play().catch(() => this.sync()); } else a.pause(); }
    pause() { if (this._a) this._a.pause(); }
    seek(f) { var a = this.audio(), go = () => { a.currentTime = f * this.length_; this.sync(); }; if (a.readyState > 0) go(); else { a.addEventListener("loadedmetadata", go, { once: true }); a.load(); } }
    sync() {
      if (!this._btn) return;
      var a = this._a, on = !!a && !a.paused && !a.ended, d = this.length_, t = a ? (a.ended ? 0 : a.currentTime) : 0;
      var lbl = (this.getAttribute("label") || "").trim();
      var step = d > 0 ? Math.min(1000, Math.max(50, Math.ceil(1000 / d))) : 50;
      this._btn.firstElementChild.className = "ms " + (on ? "i-pause" : "i-play_arrow"); this._btn.classList.toggle("on", on);
      this._btn.setAttribute("aria-label", (on ? "Pause " : "Play ") + (lbl || "audio"));
      this._in.setAttribute("aria-label", lbl ? lbl + " audio position" : "Audio position");
      this._in.step = String(step);
      this._wave.playing = on;
      var curT = this._drag ? (this._in.value / 1000) * d : t;
      if (!this._drag) { this._wave.value = d ? t / d : 0; this._in.value = d ? Math.round(t / d * 1000) : 0; }
      this._in.setAttribute("aria-valuetext", clock(curT) + " of " + clock(d));
      this._time.textContent = on || curT ? clock(curT) + " / " + clock(d) : clock(d);
    }
  }
  customElements.define("m3-audio", Player);

  /* Sliders: keep the painted track in step, also when a script sets the value. */
  var proto = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
  function slider(input) {
    if (input._m3) return; input._m3 = true;
    var paint = function () { var lo = +input.min || 0, hi = +input.max || 100; input.parentElement.style.setProperty("--p", ((proto.get.call(input) - lo) / (hi - lo)).toFixed(4)); };
    Object.defineProperty(input, "value", { configurable: true, get: function () { return proto.get.call(input); }, set: function (v) { proto.set.call(input, v); paint(); } });
    input.addEventListener("input", paint); paint();
  }
  var scan = function (root) { root.querySelectorAll(".m3-slider>input").forEach(slider); };
  new MutationObserver(function (list) { list.forEach(function (m) { m.addedNodes.forEach(function (n) { if (n.nodeType === 1) { if (n.matches(".m3-slider>input")) slider(n); scan(n); } }); }); }).observe(document.documentElement, { childList: true, subtree: true });
  scan(document);

  /* Menus: open focuses the checked or first option; arrows/Home/End navigate; Enter/Space/click selects and closes;
     mobile bottom sheets trap Tab; desktop popovers close on focusout; Escape restores focus to summary. */
  var sheet = matchMedia("(max-width:599px)");
  var openMenus = function () { return document.querySelectorAll("details.menu[open]"); };
  var menuOpts = function (d) {
    var pop = d.querySelector(":scope > .pop");
    if (!pop) return [];
    return Array.prototype.slice.call(pop.querySelectorAll(".opt")).filter(function (o) {
      return !o.disabled && !o.hidden && o.getAttribute("aria-disabled") !== "true";
    });
  };
  var FOCUSABLE_SEL = 'button:not([disabled]),[href],input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])';
  var visibleFocusables = function (root) {
    return Array.prototype.slice.call(root.querySelectorAll(FOCUSABLE_SEL)).filter(function (el) {
      return !el.hidden && el.getAttribute("aria-disabled") !== "true";
    });
  };
  var menuFocusables = function (d) {
    var pop = d.querySelector(":scope > .pop");
    if (!pop) return [];
    return visibleFocusables(pop);
  };
  var focusableInCol = function (row, col) {
    var cells = Array.prototype.slice.call(row.querySelectorAll('[role="gridcell"]'));
    if (cells.length) {
      var cell = cells[Math.min(col, cells.length - 1)];
      var inCell = cell ? visibleFocusables(cell) : [];
      if (inCell.length) return inCell[0];
      return null;
    }
    var ctrls = visibleFocusables(row);
    return ctrls[col] || null;
  };
  var closeMenu = function (d, restoreFocus) {
    if (!d.open) return;
    var hadFocus = d.contains(document.activeElement);
    d.open = false;
    if (restoreFocus && hadFocus) {
      var s = d.querySelector("summary");
      if (s) s.focus();
    }
  };
  document.addEventListener("toggle", function (e) {
    var d = e.target;
    if (!d || !d.matches || !d.matches("details.menu") || !d.open) return;
    var opts = menuOpts(d);
    if (!opts.length) return;
    var target = opts.find(function (o) {
      return o.getAttribute("aria-checked") === "true" || o.getAttribute("aria-current") === "true";
    }) || opts[0];
    if (target) target.focus();
  }, true);
  document.addEventListener("click", function (e) {
    var opt = e.target && e.target.closest && e.target.closest(".opt");
    var activeOpt = opt && !opt.disabled && opt.getAttribute("aria-disabled") !== "true" ? opt : null;
    var path = typeof e.composedPath === "function" ? e.composedPath() : null;
    openMenus().forEach(function (d) {
      var inside = d.contains(e.target) || (path && path.indexOf(d) !== -1);
      if (!inside) closeMenu(d, false);
      else if (activeOpt && (d.contains(activeOpt) || (path && path.indexOf(d) !== -1))) closeMenu(d, true);
    });
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      var menus = openMenus();
      if (!menus.length) return;
      e.preventDefault();
      menus.forEach(function (d) {
        d.open = false;
        var s = d.querySelector("summary");
        if (s) s.focus();
      });
      return;
    }
    if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Home" || e.key === "End" || e.key === "ArrowLeft" || e.key === "ArrowRight") {
      var pop = e.target && e.target.closest && e.target.closest("details.menu[open] > .pop");
      if (!pop) return;
      var tag = String((e.target && e.target.tagName) || "").toUpperCase();
      if ((e.key === "Home" || e.key === "End") && (tag === "INPUT" || tag === "TEXTAREA")) return;
      var rows = Array.prototype.slice.call(pop.querySelectorAll('[role="row"]')).filter(function (r) {
        return !r.hidden && visibleFocusables(r).length > 0;
      });
      if (rows.length) {
        var curRow = e.target.closest('[role="row"]');
        var rowIdx = rows.indexOf(curRow);
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          if (!curRow) return;
          var rowControls = visibleFocusables(curRow);
          if (!rowControls.length) return;
          e.preventDefault();
          var curCtrl = e.target.closest ? e.target.closest(FOCUSABLE_SEL) : e.target;
          var ctrlIdx = rowControls.indexOf(curCtrl);
          var nextCtrlIdx;
          if (ctrlIdx < 0) nextCtrlIdx = 0;
          else if (e.key === "ArrowRight") nextCtrlIdx = Math.min(ctrlIdx + 1, rowControls.length - 1);
          else nextCtrlIdx = Math.max(ctrlIdx - 1, 0);
          if (rowControls[nextCtrlIdx]) rowControls[nextCtrlIdx].focus();
          return;
        }
        e.preventDefault();
        var colIdx = 0;
        if (curRow) {
          var cells = Array.prototype.slice.call(curRow.querySelectorAll('[role="gridcell"]'));
          if (cells.length) {
            var curCell = e.target.closest('[role="gridcell"]');
            var foundCell = curCell ? cells.indexOf(curCell) : -1;
            colIdx = foundCell >= 0 ? foundCell : 0;
          } else {
            var ctrls = visibleFocusables(curRow);
            var foundCtrl = ctrls.indexOf(e.target.closest ? e.target.closest(FOCUSABLE_SEL) : e.target);
            colIdx = foundCtrl >= 0 ? foundCtrl : 0;
          }
        }
        var nextRowIdx;
        if (e.key === "Home") nextRowIdx = 0;
        else if (e.key === "End") nextRowIdx = rows.length - 1;
        else if (e.key === "ArrowDown") nextRowIdx = rowIdx < 0 ? 0 : (rowIdx + 1) % rows.length;
        else nextRowIdx = rowIdx < 0 ? rows.length - 1 : (rowIdx - 1 + rows.length) % rows.length;
        var nextRow = rows[nextRowIdx];
        var nextTarget = focusableInCol(nextRow, colIdx) || visibleFocusables(nextRow)[0];
        if (nextTarget) nextTarget.focus();
        return;
      }
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") return;
      var opts = menuOpts(pop.parentElement);
      if (!opts.length) return;
      e.preventDefault();
      var cur = e.target.closest(".opt");
      var idx = opts.indexOf(cur);
      var next;
      if (e.key === "Home") next = opts[0];
      else if (e.key === "End") next = opts[opts.length - 1];
      else if (e.key === "ArrowDown") next = opts[idx < 0 ? 0 : (idx + 1) % opts.length];
      else next = opts[idx < 0 ? opts.length - 1 : (idx - 1 + opts.length) % opts.length];
      if (next) next.focus();
      return;
    }
    if (e.key === "Tab" && sheet.matches) {
      var d = (e.target && e.target.closest && e.target.closest("details.menu[open]")) || openMenus()[0];
      if (!d) return;
      var items = menuFocusables(d);
      if (!items.length) { e.preventDefault(); return; }
      var i = items.indexOf(document.activeElement);
      if (e.shiftKey) {
        if (i <= 0) { e.preventDefault(); items[items.length - 1].focus(); }
      } else if (i < 0 || i === items.length - 1) {
        e.preventDefault(); items[0].focus();
      }
    }
  });
  document.addEventListener("focusout", function (e) {
    if (sheet.matches) return;
    var d = e.target && e.target.closest && e.target.closest("details.menu[open]");
    if (!d) return;
    if (!e.relatedTarget || d.contains(e.relatedTarget)) return;
    d.open = false;
  });

  /* Ripple from the point of the press. */
  document.addEventListener("pointerdown", function (e) {
    var b = e.target.closest && e.target.closest(".btn,.icon-btn,.chip,.seg>button,.state,.opt");
    if (!b || b.disabled || b.getAttribute("aria-disabled") === "true" || still.matches || e.button) return;
    var r = b.getBoundingClientRect(), box = document.createElement("span"), dot = document.createElement("i");
    box.className = "rip"; box.setAttribute("aria-hidden", "true"); dot.style.left = e.clientX - r.left + "px"; dot.style.top = e.clientY - r.top + "px";
    dot.style.setProperty("--rs", (Math.hypot(r.width, r.height) / 8).toFixed(1)); box.append(dot); b.prepend(box);
    var end = function () { box.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 200, fill: "forwards" }).onfinish = function () { box.remove(); }; removeEventListener("pointerup", end); removeEventListener("pointercancel", end); };
    addEventListener("pointerup", end); addEventListener("pointercancel", end);
  }, { passive: true });
})();
