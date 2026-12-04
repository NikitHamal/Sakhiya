/* Compare: pick any two Sakhiya builds and hear them on the same sentences.
   Data: compare/manifest.json (models, prompts, durations, level-match gains) + v2b/manifest.json (live v2b / Micro v2b packs). */
(function () {
  "use strict";
  var $ = function (s) { return document.querySelector(s); };
  var esc = function (s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
  var GROUPS = [["targeted", "Hard cases"], ["news", "News"], ["bulletin", "Full bulletin"], ["bench", "Words & phrases"], ["voices", "Voices"], ["sanskrit", "Sanskrit"]];
  var S = { man: null, v2b: {}, tiers: {}, a: "sakhiya_new_v2", b: "sakhiya_new_v2b", group: "targeted", loaded: false };

  function json(u) { return fetch(u, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); }); }
  function model(id) { return S.man.models.filter(function (m) { return m.id === id; })[0]; }
  function clipSet(m) {   // id -> seconds, from the freshest source
    if (m.src === "v2b") { var p = S.v2b[m.id]; if (p) { var o = {}; p.items.forEach(function (x) { o[x.id] = x.sec; }); return o; } }
    return (S.man.clips || {})[m.id] || {};
  }
  function url(m, id) { return (m.src === "v2b" ? "v2b/" + m.id + "/" : "compare/" + m.id + "/") + id + ".mp3"; }
  function gain(m, id) { var g = (S.man.gains || {})[m.id]; return g && g[id] != null ? g[id] : 1; }
  function fmtSec(s) { return s >= 60 ? Math.floor(s / 60) + ":" + String(Math.round(s % 60)).padStart(2, "0") : s.toFixed(1) + " s"; }

  function info(m, role) {
    var t = S.tiers[m.id] || {};
    var bits = [];
    if (t.mb) bits.push(t.mb.toFixed(1) + " MB");
    if (t.rtf) bits.push("RTF " + t.rtf.toFixed(3));
    return '<div class="cmp-info"><span class="cmp-role">' + role + '</span><div><b>' + esc(m.label) + '</b><small>' + esc(m.desc) + (bits.length ? " · " + bits.join(" · ") : "") + '</small></div></div>';
  }

  function render() {
    var mount = $("#cmp"); if (!mount || !S.man) return;
    var A = model(S.a), B = model(S.b), ca = clipSet(A), cb = clipSet(B);
    var opts = function (cur) { return S.man.models.map(function (m) { return '<option value="' + m.id + '"' + (m.id === cur ? " selected" : "") + ">" + esc(m.label) + "</option>"; }).join(""); };
    var has = function (g) { return S.man.prompts.some(function (p) { return p.group === g && (ca[p.id] || cb[p.id]); }); };
    var groups = GROUPS.filter(function (g) { return has(g[0]); });
    if (!groups.some(function (g) { return g[0] === S.group; }) && groups.length) S.group = groups[0][0];
    var rows = S.man.prompts.filter(function (p) { return p.group === S.group; }).map(function (p, i) {
      var cell = function (m, set, tag) {
        if (!set[p.id]) return '<div class="cmp-cell off"><small>' + tag + ' · not available for this model</small></div>';
        return '<div class="cmp-cell"><small>' + tag + " · " + esc(m.label) + " · " + fmtSec(set[p.id]) + '</small><audio controls preload="none" data-g="' + gain(m, p.id) + '" src="' + url(m, p.id) + '"></audio></div>';
      };
      var short = p.text.length < 46;
      return '<div class="card sm cmp-row' + (short ? " compact" : "") + '"><div class="cmp-text" lang="' + (p.lang === "sa" ? "sa" : "ne") + '">' + esc(p.text.replace(/\n\n/g, "  ¶  ")) + '</div><div class="cmp-cols">' + cell(A, ca, "A") + cell(B, cb, "B") + '</div>' +
        (ca[p.id] && cb[p.id] && p.text.length >= 46 ? '<button class="btn text cmp-seq" type="button"><span class="ms">play_circle</span>Play A then B</button>' : "") + "</div>";
    }).join("");
    mount.innerHTML =
      '<div class="cmp-bar"><label><span class="cmp-role">A</span><select id="cmpA" aria-label="Model A">' + opts(S.a) + '</select></label>' +
      '<button class="icon-btn" id="cmpSwap" type="button" aria-label="Swap A and B"><span class="ms">swap_horiz</span></button>' +
      '<label><span class="cmp-role b">B</span><select id="cmpB" aria-label="Model B">' + opts(S.b) + '</select></label></div>' +
      '<div class="cmp-infos">' + info(A, "A") + info(B, "B") + '</div>' +
      '<div class="chips scroll" id="cmpGroups" role="tablist" aria-label="Sentence groups">' + groups.map(function (g) { return '<button class="chip' + (g[0] === S.group ? " on" : "") + '" type="button" data-g="' + g[0] + '">' + g[1] + "</button>"; }).join("") + "</div>" +
      '<div class="cmp-list">' + (rows || '<p class="muted">Nothing to compare for these two models yet.</p>') + "</div>";
    $("#cmpA").onchange = function (e) { S.a = e.target.value; render(); };
    $("#cmpB").onchange = function (e) { S.b = e.target.value; render(); };
    $("#cmpSwap").onclick = function () { var t = S.a; S.a = S.b; S.b = t; render(); };
    [].forEach.call(mount.querySelectorAll("#cmpGroups .chip"), function (b) { b.onclick = function () { S.group = b.dataset.g; render(); }; });
    [].forEach.call(mount.querySelectorAll("audio"), function (a) { a.volume = Math.max(0, Math.min(1, Number(a.dataset.g) || 1)); });
    [].forEach.call(mount.querySelectorAll(".cmp-seq"), function (b) {
      b.onclick = function () {
        var au = b.closest(".cmp-row").querySelectorAll("audio"); if (au.length < 2) return;
        [].forEach.call(document.querySelectorAll("audio"), function (x) { x.pause(); });
        au[0].currentTime = 0; au[1].currentTime = 0; au[0].onended = function () { au[0].onended = null; au[1].play().catch(function () {}); }; au[0].play().catch(function () {});
      };
    });
    var g = $("#cmpGen"); if (g) g.lastElementChild.textContent = "Level-matched · " + S.man.generated.slice(0, 10);
  }

  function load() {
    if (S.loaded) return; S.loaded = true;
    Promise.all([json("compare/manifest.json"), json("v2b/manifest.json").catch(function () { return {}; }), json("tiers.json").catch(function () { return { tiers: [] }; })]).then(function (r) {
      S.man = r[0]; S.v2b = r[1] || {}; (r[2].tiers || []).forEach(function (t) { S.tiers[t.id] = t; });
      if (!model(S.a)) S.a = S.man.models[0].id; if (!model(S.b)) S.b = S.man.models[S.man.models.length - 1].id;
      render();
    }).catch(function () { S.loaded = false; var m = $("#cmp"); if (m) m.innerHTML = '<p class="muted">Compare clips could not be loaded. Please retry in a moment.</p>'; });
  }
  document.addEventListener("play", function (e) { [].forEach.call(document.querySelectorAll("audio"), function (a) { if (a !== e.target && !a.paused) a.pause(); }); }, true);
  document.addEventListener("sknav", function (e) { if (e.detail === "compare") load(); });
  if (location.hash === "#compare") load();
  document.addEventListener("DOMContentLoaded", function () { if (location.hash === "#compare") load(); });
})();
