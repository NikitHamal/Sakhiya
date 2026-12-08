/* Sakhiya Adaptive Compare Room — instant prebuilt audio comparison + A/B Blind Duel */
(function () {
  "use strict";
  const $ = s => document.querySelector(s);
  const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h !== undefined) e.innerHTML = h; return e; };

  const CLIP_KEY_BY_TIER = {
    "sakhiya-laya": "sakhiya-laya",
    "sakhiya-laya-v2": "sakhiya-laya-v2",
    "sakhiya-laya-en": "sakhiya-laya-en",
    "sakhiya-laya-bi": "sakhiya-laya-bi",
    "sakhiya-2": "v2b",
    "sakhiya-2-lite": "micro-am2",
    "sakhiya-2-lite-bi": "sakhiya-2-lite-bi",
    "sakhiya-2-nano": "nano",
    "sakhiya-2-femto": "femto",
  };
  const fmtSize = b => b < 1e6 ? Math.round(b / 1000) + " KB" : (b / 1e6).toFixed(b < 1e8 ? 1 : 0) + " MB";
  const fmtParams = n => n >= 995e3 ? (n / 1e6).toFixed(1) + "M" : Math.round(n / 1e3) + "K";

  let MODELS = [
    { id: "sakhiya-laya", tierId: "sakhiya-laya", lang: "ne", label: "Sakhiya Laya", badge: "Default", badgeCls: "top", size: "4.7 MB", params: "4.5M", featured: true, note: "Default. Clean, natural and expressive 4.5M source-filter voice (4.7 MB)." },
    { id: "sakhiya-laya-v2", tierId: "sakhiya-laya-v2", lang: "ne", label: "Sakhiya Laya v2", badge: "4.8 MB", badgeCls: "", size: "4.8 MB", params: "4.5M", note: "Updated 4.5M Nepali source-filter voice with smoother phrasing and cleaner pronunciation (4.8 MB)." },
    { id: "sakhiya-laya-en", tierId: "sakhiya-laya-en", lang: "en", label: "Sakhiya Laya EN", badge: "4.8 MB", badgeCls: "", size: "4.8 MB", params: "4.5M", note: "Compact English voice. 4.54M source-filter TTS running entirely in the browser (4.8 MB)." },
    { id: "sakhiya-laya-bi", tierId: "sakhiya-laya-bi", lang: "ne-en", label: "Sakhiya Laya Bilingual", badge: "4.8 MB", badgeCls: "", size: "4.8 MB", params: "4.5M", note: "One voice for Nepali and English, with code switching inside a sentence (4.8 MB)." },
    { id: "micro-am2", tierId: "sakhiya-2-lite", lang: "ne", label: "Sakhiya 2 Lite", badge: "1.1 MB", badgeCls: "", size: "1.1 MB", params: "991K", note: "1M parameters. Clean Laya source-filter voice (1.1 MB)." },
    { id: "sakhiya-2-lite-bi", tierId: "sakhiya-2-lite-bi", lang: "ne-en", label: "Sakhiya 2 Lite Bilingual", badge: "1.1 MB", badgeCls: "", size: "1.1 MB", params: "1.0M", note: "Compact 1M bilingual Nepali and English voice with code switching (1.1 MB)." },
    { id: "v2b", tierId: "sakhiya-2", lang: "ne", label: "Sakhiya 2", badge: "10.5 MB", badgeCls: "", size: "10.5 MB", params: "9.7M", note: "Larger 9.7M voice from the earlier generation (10.5 MB)." },
    { id: "nano", tierId: "sakhiya-2-nano", lang: "ne", label: "Sakhiya 2 Nano", badge: "211 KB", badgeCls: "", size: "211 KB", params: "178K", note: "Compact 178K source-filter voice for slow connections (211 KB)." },
    { id: "femto", tierId: "sakhiya-2-femto", lang: "ne", label: "Sakhiya 2 Femto", badge: "55 KB", badgeCls: "", size: "55 KB", params: "36K", note: "The smallest Nepali voice we ship (55 KB)." },
  ];

  function modelsFromTiers(doc, manifest) {
    const canonical = doc && doc.manifest_v1 && Array.isArray(doc.manifest_v1.models) ? doc.manifest_v1.models : null;
    const raw = canonical || (doc && Array.isArray(doc.tiers) ? doc.tiers : null);
    if (!raw || !raw.length) return MODELS;
    const defaultId = (doc.manifest_v1 && doc.manifest_v1.default_model) || raw[0].id;
    const clips = manifest && manifest.clips ? manifest.clips : null;
    const filtered = clips ? raw.filter(m => Boolean(clips[CLIP_KEY_BY_TIER[m.id] || m.id])) : raw;
    if (!filtered.length) return MODELS;
    return filtered.map(m => {
      const clipId = CLIP_KEY_BY_TIER[m.id] || m.id;
      const bytes = (m.size && (m.size.bytes ?? m.size.int8_bytes)) ?? m.gguf_bytes ?? m.int8_bytes ?? 0;
      const paramsNum = (m.artifacts && m.artifacts.params) ?? m.params ?? 0;
      const size = bytes ? fmtSize(bytes) : "";
      const params = paramsNum ? fmtParams(paramsNum) : "";
      const isDefault = m.id === defaultId;
      const badge = isDefault ? "Default" : size;
      const lang = m.lang || (Array.isArray(m.voices) && m.voices[0] && m.voices[0].language) || "ne";
      return {
        id: clipId,
        tierId: m.id,
        lang,
        label: m.label || m.id,
        badge,
        badgeCls: isDefault ? "top" : "",
        size,
        params,
        featured: isDefault,
        note: m.desc || "",
      };
    });
  }

  let MANIFEST = null;
  const st = {
    lang: "ne",
    mode: "all",
    sentIdx: 0,
    loop: false,
    seqPlaying: false,
    activeKey: null,
    sideA: "sakhiya-laya",
    sideB: "sakhiya-laya-v2",
    blind: false,
    swapped: false,
    votes: {},
  };

  const DEVA_RE = /[\u0900-\u097F]/;
  const EN_TOKEN_RE = /[A-Za-z0-9]/;

  function htmlLangFor(lang, text = "") {
    if (lang === "en") return "en";
    if (lang === "ne") return "ne";
    const s = String(text || "");
    if (DEVA_RE.test(s)) return "ne";
    if (EN_TOKEN_RE.test(s)) return "en";
    return "ne";
  }

  function modelsForLang(lang) {
    const list = MODELS.filter(m => {
      const ml = m.lang || "ne";
      if (lang === "ne-en") return ml === "ne-en";
      return ml === lang || ml.split("-").includes(lang); // "ne-en" reads both
    });
    return list.length ? list : MODELS;
  }

  function sentencesForLang(lang) {
    if (!MANIFEST || !Array.isArray(MANIFEST.sentences)) return [];
    const list = MANIFEST.sentences.filter(s => (s.lang || "ne") === lang);
    return list.length ? list : MANIFEST.sentences;
  }

  const audio = new Audio();
  audio.preload = "auto";
  let rafId = 0;
  let pendingSeek = null;

  function clearPendingSeek() {
    if (pendingSeek) {
      audio.removeEventListener("loadedmetadata", pendingSeek);
      pendingSeek = null;
    }
  }

  function rollBlindSwap() {
    if (st.blind) st.swapped = Math.random() < 0.5;
  }

  function activeCards() {
    return [...document.querySelectorAll(st.mode === "duel" ? "#duelCards .duel-card[data-key]" : "#grid .mcard[data-key]")];
  }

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

  const AUDIO_V = "96";

  function announce(msg) {
    const status = $("#compareStatus");
    if (!status || !msg) return;
    status.textContent = status.textContent === msg ? msg + "\u00A0" : msg;
  }

  function manifestVersion(manifest) {
    if (!manifest) return AUDIO_V;
    if (manifest.version != null && manifest.version !== "") {
      return `${AUDIO_V}-${manifest.version}`;
    }
    let sum = 0;
    let count = 0;
    if (manifest.clips) {
      Object.values(manifest.clips).forEach(voices => {
        if (!voices || typeof voices !== "object") return;
        Object.values(voices).forEach(sents => {
          if (!sents || typeof sents !== "object") return;
          Object.values(sents).forEach(clip => {
            if (clip && typeof clip.dur === "number" && isFinite(clip.dur)) {
              sum += Math.round(clip.dur * 1000);
              count++;
            }
          });
        });
      });
    }
    return count ? `${AUDIO_V}-${count}-${sum}` : AUDIO_V;
  }

  function clipVersion(c) {
    const meta = (c && c.v != null && c.v !== "")
      ? c.v
      : (MANIFEST && MANIFEST.version != null && MANIFEST.version !== ""
        ? MANIFEST.version
        : (c && c.dur != null ? c.dur : ""));
    return meta !== "" ? `${AUDIO_V}-${meta}` : AUDIO_V;
  }

  const audioUrl = c => "compare/" + c.file + "?v=" + encodeURIComponent(clipVersion(c));

  function stopAudio() {
    clearPendingSeek();
    st.seqPlaying = false;
    updateSeqBtn();
    audio.pause();
    audio.currentTime = 0;
    st.activeKey = null;
    cancelAnimationFrame(rafId);
    syncPlayUI();
  }

  function playKey(key, url, seekFrac) {
    clearPendingSeek();
    const hasSeek = typeof seekFrac === "number" && isFinite(seekFrac);
    if (st.activeKey === key && !audio.paused && !hasSeek) {
      audio.pause();
      cancelAnimationFrame(rafId);
      syncPlayUI();
      return;
    }
    if (st.activeKey === key && audio.paused && audio.src.endsWith(url) && !hasSeek) {
      audio.play().catch(() => {});
      tick();
      syncPlayUI();
      return;
    }
    st.activeKey = key;
    audio.loop = st.loop && !st.seqPlaying;
    audio.src = url;
    if (hasSeek) {
      if (isFinite(audio.duration) && audio.duration > 0) {
        audio.currentTime = seekFrac * audio.duration;
      } else {
        const onMeta = () => {
          pendingSeek = null;
          if (st.activeKey === key && isFinite(audio.duration) && audio.duration > 0) {
            audio.currentTime = seekFrac * audio.duration;
            syncPlayUI();
          }
        };
        pendingSeek = onMeta;
        audio.addEventListener("loadedmetadata", onMeta, { once: true });
      }
    } else {
      audio.currentTime = 0;
    }
    audio.play().catch(() => {});
    tick();
    syncPlayUI();
  }

  function setTrackAria(card, frac, curSec, durSec) {
    const tr = card.querySelector(".track");
    if (!tr || tr.getAttribute("role") !== "slider") return;
    const f = Math.max(0, Math.min(1, isFinite(frac) ? frac : 0));
    const dur = isFinite(durSec) && durSec > 0 ? durSec : (Number(tr.dataset.dur) || 0);
    const cur = isFinite(curSec) && curSec >= 0 ? (dur > 0 ? Math.min(curSec, dur) : curSec) : f * dur;
    tr.setAttribute("aria-valuenow", String(Math.round(f * 1000)));
    tr.setAttribute("aria-valuetext", `${fmtTime(cur)} of ${fmtTime(dur)}`);
  }

  function tick() {
    cancelAnimationFrame(rafId);
    if (!st.activeKey || audio.paused) return;
    const ready = isFinite(audio.duration) && audio.duration > 0;
    const frac = ready ? Math.max(0, Math.min(1, audio.currentTime / audio.duration)) : 0;
    const pct = frac * 100;
    document.querySelectorAll("[data-key]").forEach(card => {
      const isMe = card.dataset.key === st.activeKey;
      const fill = card.querySelector(".track-fill");
      const cur = card.querySelector(".t-cur");
      if (isMe && pendingSeek && !ready) return;
      if (fill) fill.style.width = isMe ? pct + "%" : "0%";
      if (cur) cur.textContent = isMe ? fmtTime(audio.currentTime) : "0:00";
      setTrackAria(card, isMe ? frac : 0, isMe ? (ready ? audio.currentTime : 0) : 0, isMe && ready ? audio.duration : undefined);
    });
    rafId = requestAnimationFrame(tick);
  }

  function syncPlayUI() {
    const ready = isFinite(audio.duration) && audio.duration > 0;
    document.querySelectorAll("[data-key]").forEach(card => {
      const isMe = card.dataset.key === st.activeKey;
      const isPlaying = isMe && !audio.paused;
      card.classList.toggle("playing", isPlaying);
      const ic = card.querySelector(".play-btn .ms");
      if (ic) {
        ic.className = isPlaying ? 'ms i-pause' : 'ms i-play_arrow';
        const button = ic.parentElement;
        button.setAttribute('aria-label', button.getAttribute('aria-label').replace(/^(Play|Pause)/, isPlaying ? 'Pause' : 'Play'));
      }
      if (!isMe) {
        const fill = card.querySelector(".track-fill");
        const cur = card.querySelector(".t-cur");
        if (fill) fill.style.width = "0%";
        if (cur) cur.textContent = "0:00";
        setTrackAria(card, 0, 0);
      } else if (ready && !pendingSeek) {
        const frac = Math.max(0, Math.min(1, audio.currentTime / audio.duration));
        const fill = card.querySelector(".track-fill");
        const cur = card.querySelector(".t-cur");
        if (fill) fill.style.width = (frac * 100) + "%";
        if (cur) cur.textContent = fmtTime(audio.currentTime);
        setTrackAria(card, frac, audio.currentTime, audio.duration);
      }
    });
  }

  audio.addEventListener("ended", () => {
    if (st.seqPlaying) {
      const cards = activeCards();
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
    b.querySelector(".ms").className = st.seqPlaying ? "ms i-stop" : "ms i-playlist_play";
    const isDuel = st.mode === "duel";
    b.lastElementChild.textContent = st.seqPlaying
      ? (isDuel ? "Stop A and B" : "Stop all")
      : (isDuel ? "Play A and B" : "Play all");
  }

  function renderCats() {
    const sents = sentencesForLang(st.lang);
    if (st.sentIdx >= sents.length) st.sentIdx = 0;
    const box = $("#cats");
    let btns = [...box.querySelectorAll('button[role="tab"]')];
    const needsRebuild = box.dataset.lang !== st.lang || btns.length !== sents.length;
    if (needsRebuild) {
      box.innerHTML = "";
      box.dataset.lang = st.lang;
      btns = sents.map((s, i) => {
        const b = el("button", "chip", s.cat);
        b.type = "button";
        b.setAttribute("role", "tab");
        b.dataset.sentId = s.id;
        b.onclick = () => {
          st.sentIdx = i;
          rollBlindSwap();
          stopAudio();
          renderAll();
          const cur = sentencesForLang(st.lang);
          const sent = cur[st.sentIdx];
          if (sent) announce(`Sentence ${st.sentIdx + 1} of ${cur.length}: ${sent.cat}.`);
        };
        box.appendChild(b);
        return b;
      });
    }
    btns.forEach((b, i) => {
      const isSelected = i === st.sentIdx;
      b.classList.toggle("on", isSelected);
      b.setAttribute("aria-selected", String(isSelected));
      b.tabIndex = isSelected ? 0 : -1;
    });
    const active = btns[st.sentIdx];
    if (active) box.scrollLeft = active.offsetLeft - box.offsetLeft - (box.clientWidth - active.clientWidth) / 2;
    $("#sentCounter").textContent = `Sentence ${st.sentIdx + 1} of ${sents.length}`;
  }

  // Precomputed from each MP3. A plain seek bar still works if peaks are unavailable.
  let peaksPromise = null;
  function getPeaks() {
    if (!peaksPromise) {
      const v = manifestVersion(MANIFEST);
      peaksPromise = fetch(`compare/peaks.json?v=${encodeURIComponent(v)}`).then(r => r.json()).catch(() => ({}));
    }
    return peaksPromise;
  }
  async function drawTrack(track, file) {
    const samples = (await getPeaks())[file];
    if (!samples || !track.isConnected) return;
    const bars = samples.map((v, i) => {
      const amplitude = Math.max(2, v / 2);
      return `M${i * 4 + 2} ${50 - amplitude}v${2 * amplitude}`;
    }).join('');
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 100" preserveAspectRatio="none"><path stroke="black" stroke-width="2.6" stroke-linecap="round" d="${bars}"/></svg>`;
    const target = track.querySelector('.track-bar') || track;
    target.style.mask = `url("data:image/svg+xml,${encodeURIComponent(svg)}") center / 100% 100%`;
    track.classList.add('waveform');
  }
  function bindTrack(card, key, url, file, label, dur) {
    card.querySelector(".play-btn").onclick = () => { st.seqPlaying = false; updateSeqBtn(); playKey(key, url); };
    const tr = card.querySelector(".track");
    const clipDur = isFinite(dur) && dur > 0 ? dur : 0;
    tr.dataset.dur = String(clipDur);
    tr.setAttribute("role", "slider");
    tr.setAttribute("tabindex", "0");
    tr.setAttribute("aria-label", label ? `${label} audio position` : "Audio position");
    tr.setAttribute("aria-valuemin", "0");
    tr.setAttribute("aria-valuemax", "1000");
    setTrackAria(card, 0, 0, clipDur);
    drawTrack(tr, file);

    const activeDuration = () => (st.activeKey === key && isFinite(audio.duration) && audio.duration > 0 ? audio.duration : clipDur);
    const seekTo = (rawFrac) => {
      const frac = Math.max(0, Math.min(1, isFinite(rawFrac) ? rawFrac : 0));
      st.seqPlaying = false;
      updateSeqBtn();
      if (st.activeKey !== key) {
        playKey(key, url, frac);
      } else if (isFinite(audio.duration) && audio.duration > 0) {
        clearPendingSeek();
        audio.currentTime = frac * audio.duration;
      } else {
        clearPendingSeek();
        const onMeta = () => {
          pendingSeek = null;
          if (st.activeKey === key && isFinite(audio.duration) && audio.duration > 0) {
            audio.currentTime = frac * audio.duration;
            syncPlayUI();
          }
        };
        pendingSeek = onMeta;
        audio.addEventListener("loadedmetadata", onMeta, { once: true });
      }
      const d = activeDuration();
      const fill = card.querySelector(".track-fill");
      if (fill) fill.style.width = (frac * 100) + "%";
      const cur = card.querySelector(".t-cur");
      if (cur && d > 0) cur.textContent = fmtTime(frac * d);
      setTrackAria(card, frac, frac * d, d);
    };

    tr.onclick = (ev) => {
      const r = tr.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, ((ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left) / r.width));
      seekTo(frac);
    };

    tr.onkeydown = (ev) => {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const d = activeDuration();
      const small = d > 0 ? Math.min(1, Math.max(1 / d, 0.05)) : 0.05;
      const large = d > 0 ? Math.min(1, Math.max(5 / d, 0.2)) : 0.2;
      const curFrac = (st.activeKey === key && isFinite(audio.duration) && audio.duration > 0 && !pendingSeek)
        ? Math.max(0, Math.min(1, audio.currentTime / audio.duration))
        : (Number(tr.getAttribute("aria-valuenow")) || 0) / 1000;
      let nextFrac = null;
      if (ev.key === "ArrowRight" || ev.key === "ArrowUp") nextFrac = Math.min(1, curFrac + small);
      else if (ev.key === "ArrowLeft" || ev.key === "ArrowDown") nextFrac = Math.max(0, curFrac - small);
      else if (ev.key === "PageUp") nextFrac = Math.min(1, curFrac + large);
      else if (ev.key === "PageDown") nextFrac = Math.max(0, curFrac - large);
      else if (ev.key === "Home") nextFrac = 0;
      else if (ev.key === "End") nextFrac = 1;
      if (nextFrac === null) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      if (typeof ev.stopPropagation === "function") ev.stopPropagation();
      seekTo(nextFrac);
    };
  }

  function renderGrid() {
    const sents = sentencesForLang(st.lang);
    const sent = sents[st.sentIdx] || sents[0];
    if (!sent) return;
    const sentEl = $("#sentText");
    sentEl.lang = htmlLangFor(sent.lang || st.lang || "ne", sent.text);
    sentEl.textContent = sent.text;
    const models = modelsForLang(st.lang);
    const grid = $("#grid"); grid.innerHTML = "";
    models.forEach((m, idx) => {
      const c = clipFor(m.id, sent.id);
      const url = c ? audioUrl(c) : "";
      const key = `${m.id}:${sent.id}`;
      const card = el("div", "mcard" + (m.featured ? " featured" : ""));
      card.dataset.key = key; card.dataset.url = url;
      card.innerHTML = `
        <button class="play-btn" type="button" aria-label="Play ${m.label}"><span class="ms i-play_arrow" aria-hidden="true"></span></button>
        <div class="mcard-b">
          <div class="mcard-h"><span class="tag kbd-tag">${idx + 1}</span><h2>${m.label}</h2>${m.badgeCls ? `<span class="tag">${m.badge}</span>` : ""}<span class="small muted meta">${m.size}</span></div>
          <div class="track"><div class="track-bar"><div class="track-fill"></div></div></div>
          <div class="track-time small muted"><span class="t-cur">0:00</span><span>${m.params} parameters</span><span>${c ? fmtTime(c.dur) : "No clip"}</span></div>
        </div>
      `;
      if (c) bindTrack(card, key, url, c.file, m.label, c.dur);
      grid.appendChild(card);
    });
    syncPlayUI();
  }

  function labelFor(id) {
    const m = MODELS.find(x => x.id === id);
    return m ? `${m.label} (${m.size})` : id;
  }

  const nameFor = id => (MODELS.find(x => x.id === id) || { label: id }).label;

  function populatePickers() {
    const models = modelsForLang(st.lang);
    if (models.length >= 2) {
      if (!models.some(m => m.id === st.sideA)) st.sideA = models[0].id;
      if (!models.some(m => m.id === st.sideB) || st.sideB === st.sideA) {
        st.sideB = (models.find(m => m.id !== st.sideA) || models[1]).id;
      }
    }
    ["pickA", "pickB"].forEach((id, i) => {
      const sel = $("#" + id); sel.innerHTML = "";
      models.forEach(m => {
        const op = document.createElement("option");
        op.value = m.id; op.textContent = m.label;
        if ((i === 0 && m.id === st.sideA) || (i === 1 && m.id === st.sideB)) op.selected = true;
        sel.appendChild(op);
      });
    });
  }

  function renderDuel() {
    const sents = sentencesForLang(st.lang);
    const sent = sents[st.sentIdx] || sents[0];
    if (!sent) return;
    const sentEl = $("#sentText");
    sentEl.lang = htmlLangFor(sent.lang || st.lang || "ne", sent.text);
    sentEl.textContent = sent.text;
    const leftId = st.swapped ? st.sideB : st.sideA;
    const rightId = st.swapped ? st.sideA : st.sideB;
    $('#pickA').value = leftId;
    $('#pickB').value = rightId;
    const box = $("#duelCards"); box.innerHTML = "";
    const curVote = st.votes[sent.id];

    [{ slot: "A", id: leftId }, { slot: "B", id: rightId }].forEach(({ slot, id }) => {
      const c = clipFor(id, sent.id);
      const url = c ? audioUrl(c) : "";
      const key = `duel:${slot}:${id}:${sent.id}`;
      const title = st.blind ? `Candidate ${slot}` : labelFor(id);
      const card = el("div", "duel-card" + (curVote && curVote.winner === id ? " picked" : ""));
      card.dataset.key = key; card.dataset.url = url;
      card.innerHTML = `
        <button class="play-btn" type="button" aria-label="Play ${title}"><span class="ms i-play_arrow" aria-hidden="true"></span></button>
        <div class="mcard-b">
          <div class="mcard-h"><span class="tag">${slot}</span><h2>${title}</h2>${curVote && curVote.winner === id ? '<span class="tag best">Picked</span>' : ""}</div>
          <div class="track"><div class="track-bar"><div class="track-fill"></div></div></div>
          <div class="track-time small muted"><span class="t-cur">0:00</span><span>${c ? fmtTime(c.dur) : "No clip"}</span></div>
        </div>
      `;
      if (c) bindTrack(card, key, url, c.file, title, c.dur);
      box.appendChild(card);
    });

    const picked = !curVote ? "" : curVote.winner === leftId ? "#voteA" : curVote.winner === rightId ? "#voteB" : "#voteTie";
    ["#voteA", "#voteTie", "#voteB"].forEach(q => $(q).setAttribute("aria-pressed", String(q === picked)));
    renderScore();
    syncPlayUI();
  }

  function vote(slot) {
    const sents = sentencesForLang(st.lang);
    const sent = sents[st.sentIdx];
    if (!sent) return;
    const leftId = st.swapped ? st.sideB : st.sideA;
    const rightId = st.swapped ? st.sideA : st.sideB;
    const winner = slot === "A" ? leftId : (slot === "B" ? rightId : "tie");
    st.votes[sent.id] = { winner, a: st.sideA, b: st.sideB };
    renderDuel();
    if (slot === "tie") {
      announce(`Recorded tie for ${sent.cat}.`);
    } else if (st.blind) {
      announce(`Recorded vote for Candidate ${slot}.`);
    } else {
      announce(`Recorded vote for ${labelFor(winner)}.`);
    }
  }

  function renderScore() {
    const box = $("#scoreBox");
    const entries = Object.values(st.votes);
    if (!entries.length) {
      if (box.contains(document.activeElement)) {
        const fallback = $("#voteA") || $("#blindBtn");
        if (fallback) fallback.focus();
      }
      box.hidden = true;
      return;
    }
    let wA = 0, wB = 0, ties = 0;
    entries.forEach(v => { if (v.winner === st.sideA) wA++; else if (v.winner === st.sideB) wB++; else ties++; });
    box.hidden = false;
    if (st.blind) {
      box.innerHTML = `<div><b>${entries.length}</b> sentence${entries.length > 1 ? "s" : ""} rated blind</div>
        <button class="btn xs filled" type="button" id="revealBtn"><span class="ms i-visibility" aria-hidden="true"></span>Reveal results</button>`;
      box.querySelector("#revealBtn").onclick = () => {
        st.blind = false;
        updateBlindBtn();
        renderDuel();
        const clearBtn = $("#clearVotes");
        if (clearBtn) {
          clearBtn.focus();
        } else {
          box.tabIndex = -1;
          box.focus();
        }
        announce(`Results revealed. ${labelFor(st.sideA)}: ${wA}, ${labelFor(st.sideB)}: ${wB}, Tie: ${ties}.`);
      };
    } else {
      box.innerHTML = `<div class="score"><span>${nameFor(st.sideA)} <b>${wA}</b></span><span>${nameFor(st.sideB)} <b>${wB}</b></span><span>Tie <b>${ties}</b></span></div>
        <button class="btn xs" type="button" id="clearVotes">Reset</button>`;
      box.querySelector("#clearVotes").onclick = () => {
        const fallback = $("#voteA") || $("#blindBtn");
        if (fallback) fallback.focus();
        st.votes = {};
        renderDuel();
        announce("Votes reset.");
      };
    }
  }

  function updateBlindBtn() {
    const b = $("#blindBtn");
    b.classList.toggle("on", st.blind);
    b.setAttribute("aria-pressed", String(st.blind));
    b.querySelector(".ms").className = st.blind ? "ms i-visibility" : "ms i-visibility_off";
    b.lastElementChild.textContent = st.blind ? "Show names" : "Blind test";
    $("#pickA").disabled = st.blind;
    $("#pickB").disabled = st.blind;
    const pg = $("#pickerGroup"); if (pg) pg.hidden = st.blind;
    const bb = $("#blindBanner"); if (bb) bb.hidden = !st.blind;
    const sb = $("#shuffleBtn"); if (sb) sb.hidden = st.blind;
  }

  function renderAll() {
    const models = modelsForLang(st.lang);
    const canDuel = models.length >= 2;
    if (!canDuel && st.mode === "duel") st.mode = "all";
    const modeDuelBtn = $("#modeDuel");
    if (modeDuelBtn) {
      modeDuelBtn.hidden = !canDuel;
      modeDuelBtn.disabled = !canDuel;
    }
    $("#modeAll").classList.toggle("on", st.mode === "all");
    $("#modeAll").setAttribute("aria-selected", String(st.mode === "all"));
    $("#modeAll").tabIndex = st.mode === "all" ? 0 : -1;
    if (modeDuelBtn) {
      modeDuelBtn.classList.toggle("on", st.mode === "duel");
      modeDuelBtn.setAttribute("aria-selected", String(st.mode === "duel"));
      modeDuelBtn.tabIndex = st.mode === "duel" ? 0 : -1;
    }
    const langNeBtn = $("#langNe"), langEnBtn = $("#langEn"), langBiBtn = $("#langBi");
    if (langNeBtn) {
      langNeBtn.classList.toggle("on", st.lang === "ne");
      langNeBtn.setAttribute("aria-selected", String(st.lang === "ne"));
      langNeBtn.tabIndex = st.lang === "ne" ? 0 : -1;
    }
    if (langEnBtn) {
      langEnBtn.classList.toggle("on", st.lang === "en");
      langEnBtn.setAttribute("aria-selected", String(st.lang === "en"));
      langEnBtn.tabIndex = st.lang === "en" ? 0 : -1;
    }
    if (langBiBtn) {
      langBiBtn.classList.toggle("on", st.lang === "ne-en");
      langBiBtn.setAttribute("aria-selected", String(st.lang === "ne-en"));
      langBiBtn.tabIndex = st.lang === "ne-en" ? 0 : -1;
    }
    renderCats();
    $("#viewAll").hidden = st.mode !== "all";
    $("#viewDuel").hidden = st.mode !== "duel";
    const kbdPlay = $("#kbdPlayHint");
    if (kbdPlay) {
      kbdPlay.innerHTML = st.mode === "duel"
        ? "<kbd>A</kbd> <kbd>B</kbd> Play candidate"
        : (models.length === 1 ? "<kbd>1</kbd> Play model" : `<kbd>1</kbd> to <kbd>${models.length}</kbd> Play model`);
    }
    updateSeqBtn();
    if (st.mode === "all") renderGrid(); else renderDuel();
  }

  function setLang(lang) {
    if (st.lang === lang) return;
    st.lang = lang;
    st.sentIdx = 0;
    st.votes = {};
    st.swapped = false;
    if (modelsForLang(lang).length < 2) st.mode = "all";
    populatePickers();
    stopAudio();
    renderAll();
    const sents = sentencesForLang(st.lang);
    const sent = sents[st.sentIdx];
    const langLabel = lang === "en" ? "English" : lang === "ne-en" ? "Bilingual" : "Nepali";
    announce(sent
      ? `Language changed to ${langLabel}. Sentence 1 of ${sents.length}: ${sent.cat}.`
      : `Language changed to ${langLabel}.`);
  }

  function wireTablists() {
    document.querySelectorAll('[role="tablist"]').forEach(tablist => {
      tablist.addEventListener("keydown", e => {
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        const tab = e.target.closest('[role="tab"]');
        if (!tab || !tablist.contains(tab)) return;
        const tabs = [...tablist.querySelectorAll('[role="tab"]')].filter(t => !t.hidden && !t.disabled);
        if (!tabs.length) return;
        const idx = tabs.indexOf(tab);
        if (idx < 0) return;
        let nextIdx = -1;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        else return;
        e.preventDefault();
        e.stopPropagation();
        tabs.forEach((t, i) => { t.tabIndex = i === nextIdx ? 0 : -1; });
        tabs[nextIdx].focus();
      });
    });
  }

  function wire() {
    wireTablists();
    const langNeBtn = $("#langNe"), langEnBtn = $("#langEn"), langBiBtn = $("#langBi");
    if (langNeBtn) langNeBtn.onclick = () => setLang("ne");
    if (langEnBtn) langEnBtn.onclick = () => setLang("en");
    if (langBiBtn) langBiBtn.onclick = () => setLang("ne-en");
    $("#modeAll").onclick = () => {
      const changed = st.mode !== "all";
      st.mode = "all";
      stopAudio(); renderAll();
      if (changed) announce("Switched to All models mode.");
    };
    $("#modeDuel").onclick = () => {
      if (modelsForLang(st.lang).length < 2) return;
      const changed = st.mode !== "duel";
      st.mode = "duel";
      stopAudio(); renderAll();
      if (changed) announce("Switched to A/B test mode.");
    };
    $("#prevSent").onclick = () => {
      const sents = sentencesForLang(st.lang);
      const n = Math.max(1, sents.length);
      st.sentIdx = (st.sentIdx - 1 + n) % n;
      rollBlindSwap(); stopAudio(); renderAll();
      const sent = sents[st.sentIdx];
      if (sent) announce(`Sentence ${st.sentIdx + 1} of ${sents.length}: ${sent.cat}.`);
    };
    $("#nextSent").onclick = () => {
      const sents = sentencesForLang(st.lang);
      const n = Math.max(1, sents.length);
      st.sentIdx = (st.sentIdx + 1) % n;
      rollBlindSwap(); stopAudio(); renderAll();
      const sent = sents[st.sentIdx];
      if (sent) announce(`Sentence ${st.sentIdx + 1} of ${sents.length}: ${sent.cat}.`);
    };
    $("#loopBtn").onclick = () => {
      st.loop = !st.loop;
      audio.loop = st.loop && !st.seqPlaying;
      $("#loopBtn").classList.toggle("on", st.loop);
      $("#loopBtn").setAttribute("aria-pressed", String(st.loop));
    };
    $("#playSeq").onclick = () => {
      if (st.seqPlaying) { stopAudio(); return; }
      const first = activeCards()[0];
      if (!first) return;
      st.seqPlaying = true;
      updateSeqBtn();
      playKey(first.dataset.key, first.dataset.url);
    };
    $('#pickA').onchange = $('#pickB').onchange = e => {
      const a = $('#pickA'), b = $('#pickB');
      if (a.value === b.value) {
        const other = e.target === a ? b : a;
        other.value = a.value === st.sideA ? st.sideB : st.sideA;
      }
      st.sideA = a.value;
      st.sideB = b.value;
      st.swapped = false;
      st.votes = {};
      stopAudio();
      renderDuel();
    };
    $("#blindBtn").onclick = () => {
      st.blind = !st.blind;
      rollBlindSwap();
      updateBlindBtn();
      renderDuel();
      announce(st.blind
        ? "Blind Test enabled. Model identities hidden and randomized."
        : "Blind Test disabled. Model identities revealed.");
    };
    $("#shuffleBtn").onclick = () => {
      st.swapped = !st.swapped;
      stopAudio();
      renderDuel();
      announce("Sides swapped.");
    };
    $("#voteA").onclick = () => vote("A");
    $("#voteB").onclick = () => vote("B");
    $("#voteTie").onclick = () => vote("tie");

    document.addEventListener("keydown", e => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const active = document.activeElement;
      if (active && ["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName)) return;
      if (e.code === "Space" && e.target.closest("button,summary")) return;
      const inTablist = Boolean(active && active.closest('[role="tablist"]'));
      const inSlider = Boolean(active && active.closest('[role="slider"]'));
      if (e.code === "Space") {
        e.preventDefault();
        if (st.activeKey) {
          if (audio.paused) { audio.play().catch(() => {}); tick(); syncPlayUI(); }
          else { audio.pause(); syncPlayUI(); }
        } else {
          const first = activeCards()[0];
          if (first) playKey(first.dataset.key, first.dataset.url);
        }
      } else if (e.key === "ArrowRight" && !inTablist && !inSlider) {
        $("#nextSent").click();
      } else if (e.key === "ArrowLeft" && !inTablist && !inSlider) {
        $("#prevSent").click();
      } else if (/^[1-9]$/.test(e.key) && Number(e.key) <= modelsForLang(st.lang).length && st.mode === "all") {
        const cards = document.querySelectorAll("#grid .mcard[data-key]");
        const c = cards[Number(e.key) - 1];
        if (c) { st.seqPlaying = false; updateSeqBtn(); playKey(c.dataset.key, c.dataset.url); }
      } else if (/^[ab]$/i.test(e.key) && st.mode === "duel") {
        const cards = document.querySelectorAll("#duelCards .duel-card[data-key]");
        const c = cards[e.key.toLowerCase() === "a" ? 0 : 1];
        if (c) { st.seqPlaying = false; updateSeqBtn(); playKey(c.dataset.key, c.dataset.url); }
      }
    });
  }

  Promise.all([
    fetch("compare/manifest.json", { cache: "no-cache" }).then(r => r.json()),
    fetch("tiers.json", { cache: "no-cache" }).then(r => r.json()).catch(() => null),
  ])
    .then(([manifestDoc, tiersDoc]) => {
      MANIFEST = manifestDoc;
      getPeaks();
      if (tiersDoc) MODELS = modelsFromTiers(tiersDoc, manifestDoc);
      populatePickers();
      wire();
      renderAll();
    })
    .catch(err => {
      $("#sentText").textContent = "Could not load compare manifest: " + err.message;
    });
})();
