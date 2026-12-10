/* Sakhiya Adaptive Compare Room — instant prebuilt audio comparison + A/B Blind Duel */
(function () {
  "use strict";
  const $ = s => document.querySelector(s);
  const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h !== undefined) e.innerHTML = h; return e; };

  /* BEGIN GENERATED MANIFEST METADATA (tools/manifest_v1.py sync) */
  const DEFAULT_MODEL = "v3";
  const MODELS = [
    { id: "v3", label: "Sakhiya v3", badge: "Flagship", badgeCls: "top", size: "14.8 MB", params: "9.3M", featured: true, note: "Newest and most natural. Clean, warm studio-quality voice distilled from Sakhiya's large studio model, with fixed pronunciation." },
    { id: "v2b", label: "Sakhiya v2b", badge: "Previous", badgeCls: "", size: "10.5 MB", params: "9.7M", note: "Previous flagship. Natural pacing, pauses and emphasis. Recommended for news and long text." },
    { id: "micro-am2", label: "Sakhiya Micro AM2", badge: "1M tiny", badgeCls: "", size: "1.6 MB", params: "998K", note: "1M parameters. Good quality at a fraction of the size." },
    { id: "nano", label: "Sakhiya Nano", badge: "242 KB", badgeCls: "", size: "242 KB", params: "152K", note: "250 KB. Loads instantly on slow connections." },
    { id: "femto", label: "Sakhiya Femto", badge: "93 KB", badgeCls: "", size: "93 KB", params: "38K", note: "100 KB. The smallest Nepali voice we ship." },
  ];
  /* END GENERATED MANIFEST METADATA */

  let MANIFEST = null;
  const st = {
    mode: "all",
    sentIdx: 0,
    loop: false,
    seqPlaying: false,
    activeKey: null,
    sideA: DEFAULT_MODEL,
    sideB: (MODELS[1] && MODELS[1].id) || DEFAULT_MODEL,
    blind: false,
    swapped: false,
    votes: {},
  };

  const audio = new Audio();
  audio.preload = "auto";
  const cache = new Map();
  let rafId = 0;

  function fmtTime(sec) {
    if (!isFinite(sec) || sec < 0) return "0:00";
    const s = Math.floor(sec), m = Math.floor(s / 60), r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }

  function clipFor(modelId, sentId) {
    if (!MANIFEST || !MANIFEST.clips[modelId]) return null;
    const m = MANIFEST.clips[modelId];
    const v = Object.keys(m)[0];
    return (m[v] && m[v][sentId]) ? m[v][sentId] : null;
  }

  const AUDIO_V = "93";
  const audioUrl = c => "compare/" + c.file + "?v=" + AUDIO_V;

  function preloadSentence(sentId) {
    MODELS.forEach(m => {
      const c = clipFor(m.id, sentId);
      if (c && !cache.has(c.file)) {
        const a = new Audio(); a.preload = "auto"; a.src = audioUrl(c);
        cache.set(c.file, a);
      }
    });
  }

  function stopAudio() {
    st.seqPlaying = false;
    updateSeqBtn();
    audio.pause();
    audio.currentTime = 0;
    st.activeKey = null;
    cancelAnimationFrame(rafId);
    syncPlayUI();
  }

  function playKey(key, url) {
    if (st.activeKey === key && !audio.paused) {
      audio.pause();
      cancelAnimationFrame(rafId);
      syncPlayUI();
      return;
    }
    if (st.activeKey === key && audio.paused && audio.src.endsWith(url)) {
      audio.play().catch(() => {});
      tick();
      syncPlayUI();
      return;
    }
    st.activeKey = key;
    audio.loop = st.loop && !st.seqPlaying;
    audio.src = url;
    audio.currentTime = 0;
    audio.play().catch(() => {});
    tick();
    syncPlayUI();
  }

  function tick() {
    cancelAnimationFrame(rafId);
    if (!st.activeKey || audio.paused) return;
    const pct = audio.duration > 0 ? Math.min(100, (audio.currentTime / audio.duration) * 100) : 0;
    document.querySelectorAll("[data-key]").forEach(card => {
      const isMe = card.dataset.key === st.activeKey;
      const fill = card.querySelector(".track-fill");
      const cur = card.querySelector(".t-cur");
      if (fill) fill.style.width = isMe ? pct + "%" : "0%";
      if (cur) cur.textContent = isMe ? fmtTime(audio.currentTime) : "0:00";
    });
    rafId = requestAnimationFrame(tick);
  }

  function syncPlayUI() {
    document.querySelectorAll("[data-key]").forEach(card => {
      const isMe = card.dataset.key === st.activeKey;
      const isPlaying = isMe && !audio.paused;
      card.classList.toggle("playing", isPlaying);
      const ic = card.querySelector(".play-btn .ms");
      if (ic) ic.textContent = isPlaying ? "pause" : "play_arrow";
      if (!isMe) {
        const fill = card.querySelector(".track-fill");
        const cur = card.querySelector(".t-cur");
        if (fill) fill.style.width = "0%";
        if (cur) cur.textContent = "0:00";
      }
    });
  }

  audio.addEventListener("ended", () => {
    if (st.seqPlaying) {
      const cards = [...document.querySelectorAll("#grid .mcard[data-key]")];
      const idx = cards.findIndex(c => c.dataset.key === st.activeKey);
      if (idx >= 0 && idx + 1 < cards.length) {
        const next = cards[idx + 1];
        setTimeout(() => { if (st.seqPlaying) playKey(next.dataset.key, next.dataset.url); }, 320);
        return;
      }
      st.seqPlaying = false;
      updateSeqBtn();
    }
    st.activeKey = null;
    syncPlayUI();
  });

  function updateSeqBtn() {
    const b = $("#playSeq"); if (!b) return;
    b.classList.toggle("on", st.seqPlaying);
    b.querySelector(".ms").textContent = st.seqPlaying ? "stop" : "playlist_play";
    b.lastElementChild.textContent = st.seqPlaying ? "Stop All" : "Play All";
  }

  function renderCats() {
    const box = $("#cats"); box.innerHTML = "";
    MANIFEST.sentences.forEach((s, i) => {
      const b = el("button", "cat-chip" + (i === st.sentIdx ? " on" : ""), s.cat);
      b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(i === st.sentIdx));
      b.onclick = () => { st.sentIdx = i; stopAudio(); renderAll(); };
      box.appendChild(b);
    });
    $("#sentCounter").textContent = `Sentence ${st.sentIdx + 1} of ${MANIFEST.sentences.length}`;
  }

  function bindTrack(card, key, url) {
    card.querySelector(".play-btn").onclick = () => { st.seqPlaying = false; updateSeqBtn(); playKey(key, url); };
    const tr = card.querySelector(".track");
    tr.onclick = (ev) => {
      const r = tr.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, ((ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left) / r.width));
      if (st.activeKey !== key) playKey(key, url);
      if (isFinite(audio.duration) && audio.duration > 0) audio.currentTime = frac * audio.duration;
      const fill = card.querySelector(".track-fill");
      if (fill) fill.style.width = (frac * 100) + "%";
    };
  }

  function renderGrid() {
    const sent = MANIFEST.sentences[st.sentIdx];
    $("#sentText").textContent = sent.text;
    const grid = $("#grid"); grid.innerHTML = "";
    MODELS.forEach((m, idx) => {
      const c = clipFor(m.id, sent.id);
      const url = c ? audioUrl(c) : "";
      const key = `${m.id}:${sent.id}`;
      const card = el("div", "mcard" + (m.featured ? " featured" : ""));
      card.dataset.key = key; card.dataset.url = url;
      card.innerHTML = `
        <div class="mcard-h">
          <div class="mcard-title">
            <span class="kbd-tag">${idx + 1}</span>
            <h3>${m.label}</h3>
            <span class="badge ${m.badgeCls}">${m.badge}</span>
          </div>
          <span class="badge">${m.size}</span>
        </div>
        <div class="mcard-meta">
          <span>${m.params} params</span>
          <span>·</span>
          <span>24 kHz</span>
          ${c ? `<span>·</span><span>${c.dur.toFixed(1)}s</span>` : ""}
        </div>
        <div class="player">
          <button class="play-btn" type="button" aria-label="Play ${m.label}"><span class="ms">play_arrow</span></button>
          <div class="track-wrap">
            <div class="track"><div class="track-fill"></div></div>
            <div class="track-time"><span class="t-cur">0:00</span><span>${c ? fmtTime(c.dur) : "—"}</span></div>
          </div>
        </div>
        <div class="hint">${m.note}</div>
      `;
      if (c) bindTrack(card, key, url);
      grid.appendChild(card);
    });
    preloadSentence(sent.id);
    syncPlayUI();
  }

  function labelFor(id) {
    const m = MODELS.find(x => x.id === id);
    return m ? `${m.label} (${m.size})` : id;
  }

  function populatePickers() {
    ["pickA", "pickB"].forEach((id, i) => {
      const sel = $("#" + id); sel.innerHTML = "";
      MODELS.forEach(m => {
        const op = document.createElement("option");
        op.value = m.id; op.textContent = `${m.label} (${m.size})`;
        if ((i === 0 && m.id === st.sideA) || (i === 1 && m.id === st.sideB)) op.selected = true;
        sel.appendChild(op);
      });
    });
  }

  function renderDuel() {
    const sent = MANIFEST.sentences[st.sentIdx];
    $("#sentText").textContent = sent.text;
    const leftId = st.swapped ? st.sideB : st.sideA;
    const rightId = st.swapped ? st.sideA : st.sideB;
    const box = $("#duelCards"); box.innerHTML = "";
    const curVote = st.votes[sent.id];

    [{ slot: "A", id: leftId }, { slot: "B", id: rightId }].forEach(({ slot, id }) => {
      const c = clipFor(id, sent.id);
      const url = c ? audioUrl(c) : "";
      const key = `duel:${slot}:${id}:${sent.id}`;
      const title = st.blind ? `Candidate ${slot}` : `${slot} · ${labelFor(id)}`;
      const card = el("div", "duel-card" + (curVote && curVote.winner === id ? " picked" : ""));
      card.dataset.key = key; card.dataset.url = url;
      card.innerHTML = `
        <div class="mcard-h">
          <div class="mcard-title">
            <span class="kbd-tag">${slot}</span>
            <h3>${title}</h3>
          </div>
          ${curVote && curVote.winner === id ? '<span class="badge top">Picked</span>' : ""}
        </div>
        <div class="player">
          <button class="play-btn" type="button" aria-label="Play ${title}"><span class="ms">play_arrow</span></button>
          <div class="track-wrap">
            <div class="track"><div class="track-fill"></div></div>
            <div class="track-time"><span class="t-cur">0:00</span><span>${c ? fmtTime(c.dur) : "—"}</span></div>
          </div>
        </div>
      `;
      if (c) bindTrack(card, key, url);
      box.appendChild(card);
    });

    $("#voteA").textContent = st.blind ? "Prefer Candidate A" : "Prefer A";
    $("#voteB").textContent = st.blind ? "Prefer Candidate B" : "Prefer B";
    renderScore();
    syncPlayUI();
  }

  function vote(slot) {
    const sent = MANIFEST.sentences[st.sentIdx];
    const leftId = st.swapped ? st.sideB : st.sideA;
    const rightId = st.swapped ? st.sideA : st.sideB;
    const winner = slot === "A" ? leftId : (slot === "B" ? rightId : "tie");
    st.votes[sent.id] = { winner, a: st.sideA, b: st.sideB };
    renderDuel();
  }

  function renderScore() {
    const box = $("#scoreBox");
    const entries = Object.values(st.votes);
    if (!entries.length) { box.hidden = true; return; }
    let wA = 0, wB = 0, ties = 0;
    entries.forEach(v => { if (v.winner === st.sideA) wA++; else if (v.winner === st.sideB) wB++; else ties++; });
    box.hidden = false;
    if (st.blind) {
      box.innerHTML = `<div><b>${entries.length}</b> sentence${entries.length > 1 ? "s" : ""} rated in Blind Mode.</div>
        <button class="btn filled" type="button" id="revealBtn"><span class="ms">visibility</span>Reveal Results</button>`;
      box.querySelector("#revealBtn").onclick = () => { st.blind = false; updateBlindBtn(); renderDuel(); };
    } else {
      box.innerHTML = `<div><b>Score (${entries.length} rated):</b> ${labelFor(st.sideA)}: <b>${wA}</b> · ${labelFor(st.sideB)}: <b>${wB}</b> · Tie: <b>${ties}</b></div>
        <button class="btn text" type="button" id="clearVotes">Reset</button>`;
      box.querySelector("#clearVotes").onclick = () => { st.votes = {}; renderDuel(); };
    }
  }

  function updateBlindBtn() {
    const b = $("#blindBtn");
    b.classList.toggle("on", st.blind);
    b.setAttribute("aria-pressed", String(st.blind));
    b.querySelector(".ms").textContent = st.blind ? "visibility" : "visibility_off";
    b.lastElementChild.textContent = st.blind ? "Reveal Names" : "Blind Test";
    $("#pickA").disabled = st.blind;
    $("#pickB").disabled = st.blind;
  }

  function renderAll() {
    renderCats();
    $("#viewAll").hidden = st.mode !== "all";
    $("#viewDuel").hidden = st.mode !== "duel";
    if (st.mode === "all") renderGrid(); else renderDuel();
  }

  function wire() {
    $("#theme").onclick = () => {
      const n = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = n;
      try { localStorage.setItem("theme", n); } catch (e) {}
    };
    $("#modeAll").onclick = () => { st.mode = "all"; $("#modeAll").classList.add("on"); $("#modeDuel").classList.remove("on"); stopAudio(); renderAll(); };
    $("#modeDuel").onclick = () => { st.mode = "duel"; $("#modeDuel").classList.add("on"); $("#modeAll").classList.remove("on"); stopAudio(); renderAll(); };
    $("#prevSent").onclick = () => { st.sentIdx = (st.sentIdx - 1 + MANIFEST.sentences.length) % MANIFEST.sentences.length; stopAudio(); renderAll(); };
    $("#nextSent").onclick = () => { st.sentIdx = (st.sentIdx + 1) % MANIFEST.sentences.length; stopAudio(); renderAll(); };
    $("#loopBtn").onclick = () => {
      st.loop = !st.loop;
      audio.loop = st.loop && !st.seqPlaying;
      $("#loopBtn").classList.toggle("on", st.loop);
      $("#loopBtn").setAttribute("aria-pressed", String(st.loop));
    };
    $("#playSeq").onclick = () => {
      if (st.seqPlaying) { stopAudio(); return; }
      if (st.mode !== "all") { st.mode = "all"; $("#modeAll").classList.add("on"); $("#modeDuel").classList.remove("on"); renderAll(); }
      const first = document.querySelector("#grid .mcard[data-key]");
      if (!first) return;
      st.seqPlaying = true;
      updateSeqBtn();
      playKey(first.dataset.key, first.dataset.url);
    };
    $("#pickA").onchange = e => { st.sideA = e.target.value; st.votes = {}; stopAudio(); renderDuel(); };
    $("#pickB").onchange = e => { st.sideB = e.target.value; st.votes = {}; stopAudio(); renderDuel(); };
    $("#blindBtn").onclick = () => { st.blind = !st.blind; if (st.blind) st.swapped = Math.random() < 0.5; updateBlindBtn(); renderDuel(); };
    $("#shuffleBtn").onclick = () => { st.swapped = !st.swapped; stopAudio(); renderDuel(); };
    $("#voteA").onclick = () => vote("A");
    $("#voteB").onclick = () => vote("B");
    $("#voteTie").onclick = () => vote("tie");

    document.addEventListener("keydown", e => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
      if (e.code === "Space") {
        e.preventDefault();
        if (st.activeKey) {
          if (audio.paused) { audio.play().catch(() => {}); tick(); syncPlayUI(); }
          else { audio.pause(); syncPlayUI(); }
        } else {
          const first = document.querySelector((st.mode === "all" ? "#grid .mcard" : "#duelCards .duel-card") + "[data-key]");
          if (first) playKey(first.dataset.key, first.dataset.url);
        }
      } else if (e.key === "ArrowRight") {
        $("#nextSent").click();
      } else if (e.key === "ArrowLeft") {
        $("#prevSent").click();
      } else if (/^[1-9]$/.test(e.key) && st.mode === "all") {
        const cards = document.querySelectorAll("#grid .mcard[data-key]");
        const idx = Number(e.key) - 1;
        if (idx < cards.length) {
          const c = cards[idx];
          st.seqPlaying = false; updateSeqBtn(); playKey(c.dataset.key, c.dataset.url);
        }
      }
    });
  }

  fetch("compare/manifest.json", { cache: "no-cache" })
    .then(r => r.json())
    .then(j => {
      MANIFEST = j;
      const kbdMax = $("#kbdMax");
      if (kbdMax) kbdMax.textContent = String(Math.min(9, MODELS.length));
      populatePickers();
      wire();
      renderAll();
    })
    .catch(err => {
      $("#sentText").textContent = "Could not load compare manifest: " + err.message;
    });
})();
