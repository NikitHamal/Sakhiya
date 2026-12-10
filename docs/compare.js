/* Sakhiya Adaptive Compare Room — instant prebuilt audio comparison + A/B Blind Duel */
(function () {
  "use strict";
  const $ = s => document.querySelector(s);
  const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h !== undefined) e.innerHTML = h; return e; };

  const MODELS = [
    { id: "v3", label: "Sakhiya v3", badge: "Flagship", badgeCls: "top", size: "12.7 MB", params: "9.3M", featured: true, note: "Newest. Clean, warm voice distilled from the large studio model, with fixed pronunciation." },
    { id: "v2b", label: "Sakhiya v2b", badge: "Previous", badgeCls: "", size: "10.5 MB", params: "9.7M", note: "Natural pacing, pauses, and emphasis." },
    { id: "micro-am2", label: "Sakhiya Micro AM2", badge: "1M tiny", badgeCls: "", size: "1.6 MB", params: "1.0M", note: "1M parameters. Good quality at a fraction of the size." },
    { id: "nano", label: "Sakhiya Nano", badge: "250 KB", badgeCls: "", size: "242 KB", params: "152K", note: "Loads instantly on slow connections." },
    { id: "femto", label: "Sakhiya Femto", badge: "100 KB", badgeCls: "", size: "93 KB", params: "38K", note: "Smallest Nepali voice we ship." },
  ];

  let MANIFEST = null;
  const st = {
    mode: "all",
    sentIdx: 0,
    loop: false,
    seqPlaying: false,
    activeKey: null,
    sideA: "v3",
    sideB: "v2b",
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
    const box = $("#cats");
    const existing = [...box.querySelectorAll(".cat-chip")];
    if (existing.length === MANIFEST.sentences.length) {
      existing.forEach((b, i) => {
        b.classList.toggle("on", i === st.sentIdx);
        b.setAttribute("aria-selected", String(i === st.sentIdx));
      });
    } else {
      box.textContent = "";
      MANIFEST.sentences.forEach((s, i) => {
        const b = el("button", "cat-chip" + (i === st.sentIdx ? " on" : ""), s.cat);
        b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(i === st.sentIdx));
        b.onclick = () => { st.sentIdx = i; stopAudio(); renderAll(); };
        box.appendChild(b);
      });
    }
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
    const grid = $("#grid");
    const existing = [...grid.querySelectorAll(".mcard")];
    if (existing.length === MODELS.length) {
      MODELS.forEach((m, idx) => {
        const c = clipFor(m.id, sent.id);
        const url = c ? audioUrl(c) : "";
        const key = `${m.id}:${sent.id}`;
        const card = existing[idx];
        card.dataset.key = key; card.dataset.url = url;
        const durEl = card.querySelector(".mcard-dur");
        if (durEl) durEl.textContent = c ? `· ${c.dur.toFixed(1)}s` : "";
        const totalEl = card.querySelector(".t-tot");
        if (totalEl) totalEl.textContent = c ? fmtTime(c.dur) : "—";
        if (c) bindTrack(card, key, url);
      });
    } else {
      grid.textContent = "";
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
              <h2>${m.label}</h2>
              <span class="badge ${m.badgeCls}">${m.badge}</span>
            </div>
            <span class="badge">${m.size}</span>
          </div>
          <div class="mcard-meta">
            <span>${m.params} params</span>
            <span>·</span>
            <span>24 kHz</span>
            <span class="mcard-dur">${c ? `· ${c.dur.toFixed(1)}s` : ""}</span>
          </div>
          <div class="player">
            <button class="play-btn" type="button" aria-label="Play ${m.label}"><span class="ms">play_arrow</span></button>
            <div class="track-wrap">
              <div class="track"><div class="track-fill"></div></div>
              <div class="track-time"><span class="t-cur">0:00</span><span class="t-tot">${c ? fmtTime(c.dur) : "—"}</span></div>
            </div>
          </div>
          <div class="hint">${m.note}</div>
        `;
        if (c) bindTrack(card, key, url);
        grid.appendChild(card);
      });
    }
    preloadSentence(sent.id);
    syncPlayUI();
  }

  function labelFor(id) {
    const m = MODELS.find(x => x.id === id);
    return m ? `${m.label} (${m.size})` : id;
  }

  function populatePickers() {
    ["pickA", "pickB"].forEach((id, i) => {
      const sel = $("#" + id);
      const targetVal = i === 0 ? st.sideA : st.sideB;
      if (sel.options.length === MODELS.length) {
        sel.value = targetVal;
        return;
      }
      sel.textContent = "";
      MODELS.forEach(m => {
        const op = document.createElement("option");
        op.value = m.id; op.textContent = `${m.label} (${m.size})`;
        if (m.id === targetVal) op.selected = true;
        sel.appendChild(op);
      });
    });
  }

  function renderDuel() {
    const sent = MANIFEST.sentences[st.sentIdx];
    $("#sentText").textContent = sent.text;
    const leftId = st.swapped ? st.sideB : st.sideA;
    const rightId = st.swapped ? st.sideA : st.sideB;
    const box = $("#duelCards");
    const curVote = st.votes[sent.id];
    const slots = [{ slot: "A", id: leftId }, { slot: "B", id: rightId }];
    const existing = [...box.querySelectorAll(".duel-card")];

    if (existing.length === 2) {
      slots.forEach(({ slot, id }, idx) => {
        const c = clipFor(id, sent.id);
        const url = c ? audioUrl(c) : "";
        const key = `duel:${slot}:${id}:${sent.id}`;
        const title = st.blind ? `Candidate ${slot}` : `${slot} · ${labelFor(id)}`;
        const picked = Boolean(curVote && curVote.winner === id);
        const card = existing[idx];
        card.classList.toggle("picked", picked);
        card.dataset.key = key; card.dataset.url = url;
        card.querySelector("h2").textContent = title;
        const badge = card.querySelector(".picked-badge");
        if (badge) badge.hidden = !picked;
        card.querySelector(".play-btn").setAttribute("aria-label", `Play ${title}`);
        const totalEl = card.querySelector(".t-tot");
        if (totalEl) totalEl.textContent = c ? fmtTime(c.dur) : "—";
        if (c) bindTrack(card, key, url);
      });
    } else {
      box.textContent = "";
      slots.forEach(({ slot, id }) => {
        const c = clipFor(id, sent.id);
        const url = c ? audioUrl(c) : "";
        const key = `duel:${slot}:${id}:${sent.id}`;
        const title = st.blind ? `Candidate ${slot}` : `${slot} · ${labelFor(id)}`;
        const picked = Boolean(curVote && curVote.winner === id);
        const card = el("div", "duel-card" + (picked ? " picked" : ""));
        card.dataset.key = key; card.dataset.url = url;
        card.innerHTML = `
          <div class="mcard-h">
            <div class="mcard-title">
              <span class="kbd-tag">${slot}</span>
              <h2>${title}</h2>
            </div>
            <span class="badge top picked-badge"${picked ? "" : " hidden"}>Picked</span>
          </div>
          <div class="player">
            <button class="play-btn" type="button" aria-label="Play ${title}"><span class="ms">play_arrow</span></button>
            <div class="track-wrap">
              <div class="track"><div class="track-fill"></div></div>
              <div class="track-time"><span class="t-cur">0:00</span><span class="t-tot">${c ? fmtTime(c.dur) : "—"}</span></div>
            </div>
          </div>
        `;
        if (c) bindTrack(card, key, url);
        box.appendChild(card);
      });
    }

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
    const wasInScore = box.contains(document.activeElement);
    const entries = Object.values(st.votes);
    if (!entries.length) {
      box.hidden = true;
      if (wasInScore) $("#voteA").focus();
      return;
    }
    let wA = 0, wB = 0, ties = 0;
    entries.forEach(v => { if (v.winner === st.sideA) wA++; else if (v.winner === st.sideB) wB++; else ties++; });
    box.hidden = false;
    if (st.blind) {
      box.innerHTML = `<div><b>${entries.length}</b> sentence${entries.length > 1 ? "s" : ""} rated in Blind Mode.</div>
        <button class="btn filled" type="button" id="revealBtn"><span class="ms">visibility</span>Reveal Results</button>`;
      box.querySelector("#revealBtn").onclick = () => { st.blind = false; updateBlindBtn(); renderDuel(); $("#blindBtn").focus(); };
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
    $("#modeAll").onclick = () => { st.mode = "all"; $("#modeAll").classList.add("on"); $("#modeDuel").classList.remove("on"); $("#modeAll").setAttribute("aria-selected", "true"); $("#modeDuel").setAttribute("aria-selected", "false"); stopAudio(); renderAll(); };
    $("#modeDuel").onclick = () => { st.mode = "duel"; $("#modeDuel").classList.add("on"); $("#modeAll").classList.remove("on"); $("#modeDuel").setAttribute("aria-selected", "true"); $("#modeAll").setAttribute("aria-selected", "false"); stopAudio(); renderAll(); };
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
      } else if (/^[1-4]$/.test(e.key) && st.mode === "all") {
        const cards = document.querySelectorAll("#grid .mcard[data-key]");
        const c = cards[Number(e.key) - 1];
        if (c) { st.seqPlaying = false; updateSeqBtn(); playKey(c.dataset.key, c.dataset.url); }
      }
    });
  }

  fetch("compare/manifest.json", { cache: "no-cache" })
    .then(r => r.json())
    .then(j => {
      MANIFEST = j;
      populatePickers();
      wire();
      renderAll();
    })
    .catch(err => {
      $("#sentText").textContent = "Could not load compare manifest: " + err.message;
    });
})();
