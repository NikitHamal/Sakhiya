// Studio integration for the shared app.js. Keep the published ONNX manifest
// intact and adapt only the view data used by the shared size labels.
(() => {
  const render = renderTiers;
  renderTiers = () => {
    TIERS = TIERS.map(t => ({ ...t, int8_bytes: Sakhiya.models[t.id]?.bytes ?? t.int8_bytes }));
    render();
  };
  if (TIERS.length) renderTiers();

  const go = $('#go'), dl = $('#dl');
  const preview = $('#devaPreview'), previewText = $('#devaPreviewText');
  const previewLabel = $('#devaPreviewLabel') || (preview && preview.querySelector('.deva-preview-lbl'));
  const player = $('#player'), toggleBtn = $('#playerToggle'), replayBtn = $('#playerReplay');
  const scrub = $('#playerScrub'), timeEl = $('#playerTime'), metaEl = $('#playerMeta');
  const tabSettings = $('#tabSettings'), tabHistory = $('#tabHistory');
  const settingsPanel = $('#settingsPanel'), historyPanel = $('#historyPanel');
  const historyCount = $('#historyCount'), historyNotice = $('#historyNotice');
  const historyList = $('#historyList'), historyUsage = $('#historyUsage'), clearHistoryBtn = $('#clearHistory');
  const H = window.SakhiyaHistory || null;

  let url, activePb = null, rafId = 0, scrubbing = false, wavReady = false;
  let historyItems = [];
  let historyAudio = null;
  let playingTakeId = null;
  const takeUrls = new Map();

  const fmtClock = sec => {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
  };
  const fmtTimestamp = ts => {
    const d = new Date(Number(ts) || Date.now());
    if (!Number.isFinite(d.getTime())) return '';
    const now = new Date();
    const sameDay = d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
    const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    if (sameDay) return time;
    const day = d.toLocaleDateString([], { month: 'short', day: 'numeric' });
    return `${day}, ${time}`;
  };
  const fmtStorage = bytes => (H && typeof H.formatBytes === 'function' ? H.formatBytes(bytes) : fmtBytes(bytes));
  const buildFilename = (modelId, ts) => {
    if (H && typeof H.makeFilename === 'function') return H.makeFilename(modelId, ts);
    if (typeof makeWavFilename === 'function') return makeWavFilename(modelId, ts);
    return 'sakhiya-voice.wav';
  };
  const setScrubPct = pct => {
    const clamped = Math.max(0, Math.min(100, pct));
    scrub.style.setProperty('--pct', clamped.toFixed(2) + '%');
  };
  const stopTick = () => {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  };
  const syncGoButton = playing => {
    setBusy(false, playing ? 'Stop' : 'Speak');
    $('#go .ms').className = playing ? 'ms i-stop' : 'ms i-play_arrow';
  };
  const revokeTakeUrl = id => {
    const u = takeUrls.get(id);
    if (u) {
      URL.revokeObjectURL(u);
      takeUrls.delete(id);
    }
  };
  const revokeAllTakeUrls = () => {
    for (const u of takeUrls.values()) URL.revokeObjectURL(u);
    takeUrls.clear();
  };
  const getTakeUrl = take => {
    if (!take || !take.blob) return null;
    if (takeUrls.has(take.id)) return takeUrls.get(take.id);
    const blob = take.blob instanceof Blob ? take.blob : new Blob([take.blob], { type: 'audio/wav' });
    const u = URL.createObjectURL(blob);
    takeUrls.set(take.id, u);
    return u;
  };
  const stopStudioPlayback = () => {
    if (activePb) {
      activePb.stop();
      stopTick();
    }
    if (playback) stopPlayback();
  };
  const stopHistoryPlayback = () => {
    if (historyAudio) {
      try {
        historyAudio.pause();
        historyAudio.currentTime = 0;
      } catch (_) {}
      historyAudio = null;
    }
    if (playingTakeId !== null) {
      playingTakeId = null;
      syncHistoryPlayStates();
    }
  };
  const syncHistoryPlayStates = () => {
    if (!historyList) return;
    historyList.querySelectorAll('.history-item').forEach(card => {
      const id = card.dataset.id;
      const isPlaying = id === playingTakeId && historyAudio && !historyAudio.paused;
      card.classList.toggle('is-playing', isPlaying);
      const btn = card.querySelector('[data-action="play"]');
      if (btn) {
        const snippet = card.dataset.snippet || 'take';
        btn.setAttribute('aria-pressed', String(isPlaying));
        btn.setAttribute('aria-label', isPlaying ? `Pause take: ${snippet}` : `Play take: ${snippet}`);
        btn.title = isPlaying ? 'Pause' : 'Play';
        const icon = btn.querySelector('.ms');
        if (icon) icon.className = isPlaying ? 'ms i-pause' : 'ms i-play_arrow';
        const lbl = btn.querySelector('.act-lbl');
        if (lbl) lbl.textContent = isPlaying ? 'Pause' : 'Play';
      }
    });
  };
  const setSidebarTab = (tabName, focusTab = false) => {
    if (!tabSettings || !tabHistory || !settingsPanel || !historyPanel) return;
    const isHistory = tabName === 'history';
    tabSettings.classList.toggle('on', !isHistory);
    tabSettings.setAttribute('aria-selected', String(!isHistory));
    tabSettings.tabIndex = isHistory ? -1 : 0;
    tabHistory.classList.toggle('on', isHistory);
    tabHistory.setAttribute('aria-selected', String(isHistory));
    tabHistory.tabIndex = isHistory ? 0 : -1;
    settingsPanel.hidden = isHistory;
    historyPanel.hidden = !isHistory;
    if (focusTab) (isHistory ? tabHistory : tabSettings).focus();
  };
  if (tabSettings && tabHistory) {
    tabSettings.onclick = () => setSidebarTab('settings');
    tabHistory.onclick = () => setSidebarTab('history');
    const tablist = tabSettings.closest('[role="tablist"]');
    if (tablist) {
      tablist.onkeydown = e => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault();
          const next = tabSettings.getAttribute('aria-selected') === 'true' ? 'history' : 'settings';
          setSidebarTab(next, true);
        } else if (e.key === 'Home') {
          e.preventDefault();
          setSidebarTab('settings', true);
        } else if (e.key === 'End') {
          e.preventDefault();
          setSidebarTab('history', true);
        }
      };
    }
  }

  const updateHistoryNotice = modeInfo => {
    if (!historyNotice) return;
    const info = modeInfo || (H && typeof H.getMode === 'function' ? H.getMode() : null);
    if (info && info.mode === 'memory' && info.fallbackReason) {
      historyNotice.textContent = info.fallbackReason;
      historyNotice.hidden = false;
    } else {
      historyNotice.textContent = '';
      historyNotice.hidden = true;
    }
  };

  const restoreTake = take => {
    if (!take) return;
    stopHistoryPlayback();
    const ta = $('#text');
    if (ta) {
      ta.value = take.text || '';
      ta.dispatchEvent(new Event('input'));
    }
    const targetTier = TIERS.find(t => t.id === take.modelId);
    if (targetTier) {
      selectTier(targetTier.id, { preserveText: true });
    }
    resetSliders();
    const supported = supportedControls();
    const saved = take.settings && typeof take.settings === 'object' ? take.settings : {};
    SLIDERS.forEach(([k, , lo, hi, , , u]) => {
      if (!supported.has(k)) return;
      const val = saved[k];
      if (typeof val !== 'number' || !Number.isFinite(val)) return;
      const clamped = Math.max(lo, Math.min(hi, val));
      const r = $('#r_' + k), v = $('#v_' + k);
      if (r) r.value = String(clamped);
      if (v) v.textContent = clamped.toFixed(2) + u;
    });
    syncControlCapabilities();
    updateLangNotice();
    setSidebarTab('settings');
    const msg = $('#msg');
    if (msg) msg.textContent = `Restored text and settings from ${take.modelLabel || take.modelId}.`;
  };

  const togglePlayTake = take => {
    if (!take) return;
    if (playingTakeId === take.id && historyAudio) {
      if (!historyAudio.paused) {
        historyAudio.pause();
        syncHistoryPlayStates();
      } else {
        stopStudioPlayback();
        historyAudio.play().then(syncHistoryPlayStates).catch(() => {});
      }
      return;
    }
    stopStudioPlayback();
    stopHistoryPlayback();
    const u = getTakeUrl(take);
    if (!u) return;
    const audio = new Audio(u);
    historyAudio = audio;
    playingTakeId = take.id;
    audio.onended = () => {
      if (historyAudio === audio) {
        historyAudio = null;
        playingTakeId = null;
        syncHistoryPlayStates();
      }
    };
    audio.onpause = () => {
      if (historyAudio === audio) syncHistoryPlayStates();
    };
    audio.onplay = () => {
      if (historyAudio === audio) syncHistoryPlayStates();
    };
    audio.onerror = () => {
      if (historyAudio === audio) {
        historyAudio = null;
        playingTakeId = null;
        syncHistoryPlayStates();
      }
    };
    syncHistoryPlayStates();
    audio.play().catch(() => {
      if (historyAudio === audio) {
        historyAudio = null;
        playingTakeId = null;
        syncHistoryPlayStates();
      }
    });
  };

  const downloadTake = take => {
    if (!take) return;
    const u = getTakeUrl(take);
    if (!u) return;
    const a = document.createElement('a');
    a.href = u;
    a.download = take.filename || buildFilename(take.modelId, take.createdAt);
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  const renderHistory = (items, modeInfo) => {
    historyItems = Array.isArray(items) ? items : [];
    const totalBytes = historyItems.reduce((sum, t) => sum + (Number(t.bytes) || 0), 0);
    const count = historyItems.length;

    if (historyCount) {
      historyCount.textContent = String(count);
      historyCount.hidden = count === 0;
    }
    if (historyUsage) {
      historyUsage.textContent = `${count} ${count === 1 ? 'take' : 'takes'} · ${fmtStorage(totalBytes)}`;
    }
    if (clearHistoryBtn) {
      clearHistoryBtn.hidden = count === 0;
    }
    updateHistoryNotice(modeInfo);

    if (!historyList) return;
    historyList.innerHTML = '';
    if (!count) {
      const empty = el('p', 'history-empty', 'No takes saved yet. Click Speak to generate audio — completed takes stay on this device.');
      historyList.appendChild(empty);
      return;
    }

    for (const take of historyItems) {
      const isPlaying = take.id === playingTakeId && historyAudio && !historyAudio.paused;
      const card = el('article', 'history-item' + (isPlaying ? ' is-playing' : ''));
      card.dataset.id = take.id;
      const snippet = take.snippet || (H ? H.makeSnippet(take.text) : String(take.text || '').trim());
      card.dataset.snippet = snippet;

      const head = el('div', 'history-head');
      const modelEl = el('span', 'history-model');
      modelEl.textContent = take.modelLabel || take.modelId;
      const meta = el('span', 'history-meta');
      const metaParts = [fmtClock(take.duration), fmtStorage(take.bytes), fmtTimestamp(take.createdAt)].filter(Boolean);
      meta.textContent = metaParts.join(' · ');
      head.append(modelEl, meta);

      const snipEl = el('p', 'history-snippet');
      snipEl.textContent = snippet || '(empty text)';
      snipEl.title = take.text || snippet;
      if (take.lang) snipEl.lang = take.lang;

      const actions = el('div', 'history-actions');

      const playBtn = el('button', 'history-act primary');
      playBtn.type = 'button';
      playBtn.dataset.action = 'play';
      playBtn.setAttribute('aria-pressed', String(isPlaying));
      playBtn.setAttribute('aria-label', isPlaying ? `Pause take: ${snippet}` : `Play take: ${snippet}`);
      playBtn.title = isPlaying ? 'Pause' : 'Play';
      playBtn.innerHTML = `<span class="ms ${isPlaying ? 'i-pause' : 'i-play_arrow'}" aria-hidden="true"></span><span class="act-lbl">${isPlaying ? 'Pause' : 'Play'}</span>`;
      playBtn.onclick = () => togglePlayTake(take);

      const restoreBtn = el('button', 'history-act');
      restoreBtn.type = 'button';
      restoreBtn.dataset.action = 'restore';
      restoreBtn.setAttribute('aria-label', `Restore text and settings from ${take.modelLabel || take.modelId} take`);
      restoreBtn.title = 'Restore text, voice model, and settings';
      restoreBtn.innerHTML = '<span class="ms i-restart_alt" aria-hidden="true"></span><span>Restore</span>';
      restoreBtn.onclick = () => restoreTake(take);

      const dlBtn = el('button', 'history-act icon-only');
      dlBtn.type = 'button';
      dlBtn.dataset.action = 'download';
      const fname = take.filename || buildFilename(take.modelId, take.createdAt);
      dlBtn.setAttribute('aria-label', `Download WAV ${fname}`);
      dlBtn.title = `Download ${fname}`;
      dlBtn.innerHTML = '<span class="ms i-download" aria-hidden="true"></span>';
      dlBtn.onclick = () => downloadTake(take);

      const delBtn = el('button', 'history-act icon-only danger');
      delBtn.type = 'button';
      delBtn.dataset.action = 'delete';
      delBtn.setAttribute('aria-label', `Delete take: ${snippet}`);
      delBtn.title = 'Delete take';
      delBtn.innerHTML = '<span class="ms i-delete" aria-hidden="true"></span>';
      delBtn.onclick = async () => {
        if (playingTakeId === take.id) stopHistoryPlayback();
        revokeTakeUrl(take.id);
        if (H) {
          const res = await H.remove(take.id);
          renderHistory(res.items, res);
        } else {
          renderHistory(historyItems.filter(x => x.id !== take.id));
        }
      };

      actions.append(playBtn, restoreBtn, dlBtn, delBtn);
      card.append(head, snipEl, actions);
      historyList.appendChild(card);
    }
  };

  if (clearHistoryBtn) {
    clearHistoryBtn.onclick = async () => {
      stopHistoryPlayback();
      revokeAllTakeUrls();
      if (H) {
        const res = await H.clear();
        renderHistory(res.items, res);
      } else {
        renderHistory([]);
      }
    };
  }

  window.addEventListener('pagehide', () => {
    stopHistoryPlayback();
    revokeAllTakeUrls();
    if (url) { URL.revokeObjectURL(url); url = null; }
  });

  if (H) {
    H.init().then(info => H.list().then(items => renderHistory(items, info))).catch(() => {
      renderHistory([]);
    });
  } else {
    renderHistory([]);
  }

  const renderPlayer = () => {
    if (!activePb) return;
    const playing = activePb.playing;
    const dur = activePb.duration || 0;
    const cur = scrubbing ? (Number(scrub.value) / 1000) * dur : activePb.currentTime;
    const pct = dur > 0 ? (cur / dur) * 100 : 0;
    if (!scrubbing) scrub.value = dur > 0 ? String(Math.round((cur / dur) * 1000)) : '0';
    setScrubPct(pct);
    timeEl.textContent = `${fmtClock(cur)} / ${fmtClock(dur)}`;
    toggleBtn.querySelector('.ms').className = playing ? 'ms i-pause' : 'ms i-play_arrow';
    toggleBtn.setAttribute('aria-label', playing ? 'Pause' : (activePb.paused ? 'Resume' : 'Play'));
    const total = activePb.totalChunks || 1;
    const sent = Math.min(total, (activePb.currentChunkIndex || 0) + 1);
    const suffix = wavReady ? 'Buffered for instant WAV' : `Buffering (${activePb.bufferedChunks}/${total})…`;
    metaEl.textContent = total > 1 ? `Sentence ${sent} of ${total} · ${suffix}` : suffix;
  };
  const startTick = () => {
    stopTick();
    const tick = () => {
      renderPlayer();
      if (activePb && activePb.playing) rafId = requestAnimationFrame(tick);
      else rafId = 0;
    };
    rafId = requestAnimationFrame(tick);
  };

  toggleBtn.onclick = () => {
    if (!activePb) return;
    if (activePb.playing) activePb.pause();
    else {
      stopHistoryPlayback();
      if (activePb.paused) activePb.resume();
      else activePb.replay();
    }
  };
  replayBtn.onclick = () => {
    if (activePb) {
      stopHistoryPlayback();
      activePb.replay();
    }
  };
  scrub.oninput = () => {
    if (!activePb) return;
    scrubbing = true;
    renderPlayer();
  };
  scrub.onchange = () => {
    if (!activePb) return;
    const dur = activePb.duration || 0;
    const target = (Number(scrub.value) / 1000) * dur;
    scrubbing = false;
    activePb.seek(target);
    renderPlayer();
  };

  dl.onclick = null;
  dl.download = buildFilename(st.tier);
  dl.title = 'Download the last complete preview';
  go.onclick = async () => {
    stopHistoryPlayback();
    // Stop must work even after the user has emptied the text area.
    if (playback && playback.playing) { stopPlayback(); return; }
    if (go.classList.contains('busy')) return;
    if (activePb) { activePb.stop(); activePb = null; stopTick(); }
    if (url) { URL.revokeObjectURL(url); url = null; }
    wavReady = false;
    dl.hidden = true;
    dl.removeAttribute('href');
    if (preview) { preview.hidden = true; previewText.textContent = ''; previewText.removeAttribute('title'); }
    if (player) player.hidden = true;
    const currentTier = tier();
    const activeLang = (currentTier && currentTier.lang) || 'ne';
    const rawText = $('#text')?.value || '';
    const rawInput = rawText.trim().replace(/\s+/g, ' ');
    const genSnap = {
      text: rawText,
      modelId: (currentTier && currentTier.id) || st.tier,
      modelLabel: (currentTier && currentTier.label) || Sakhiya.models[st.tier]?.label || st.tier,
      lang: activeLang,
      settings: { ...sliderValues() }
    };
    if (previewLabel) previewLabel.textContent = activeLang === 'en' ? 'Normalized text' : 'Devanagari preview';
    if (previewText) previewText.lang = activeLang;
    await speak();
    const pb = playback;
    if (!pb) return;
    activePb = pb;
    // Encode each scheduled buffer once. Blob parts retain PCM16, not live
    // Web Audio nodes, and include the exact pauses heard in the preview.
    const parts = [], norms = [];
    let count = 0;
    pb.on('start', () => {
      if (activePb !== pb) return;
      dl.hidden = !wavReady;
      if (player) player.hidden = false;
      renderPlayer();
      startTick();
    });
    pb.on('chunk', ({ index, total, norm, buffer }) => {
      if (activePb !== pb) return;
      if (norm && preview && previewText) {
        norms[index] = String(norm).trim();
        const joined = norms.filter(Boolean).join(' ');
        const normalizedJoined = joined.replace(/\s+/g, ' ').trim();
        const hideUnchangedEn = activeLang === 'en' && normalizedJoined === rawInput;
        if (joined && !hideUnchangedEn) {
          previewText.textContent = joined;
          previewText.title = joined;
          preview.hidden = false;
        } else if (hideUnchangedEn) {
          preview.hidden = true;
        }
      }
      const pcm = buffer.getChannelData(0);
      parts.push(Sakhiya.wavBlob(pcm, buffer.sampleRate).slice(44));
      count += pcm.length;
      if (index + 1 === total) {
        wavReady = true;
        const wavBlob = Sakhiya.wavFromParts(parts, count, buffer.sampleRate);
        const createdAt = Date.now();
        const filename = buildFilename(genSnap.modelId, createdAt);
        url = URL.createObjectURL(wavBlob);
        dl.href = url;
        dl.download = filename;
        dl.hidden = false;
        const duration = buffer.sampleRate > 0 ? count / buffer.sampleRate : (pb.duration || 0);
        if (H) {
          H.add({
            blob: wavBlob,
            bytes: wavBlob.size,
            text: genSnap.text,
            snippet: H.makeSnippet(genSnap.text),
            modelId: genSnap.modelId,
            modelLabel: genSnap.modelLabel,
            lang: genSnap.lang,
            settings: genSnap.settings,
            duration,
            createdAt,
            filename
          }).then(res => {
            if (Array.isArray(res.evictedIds)) {
              for (const id of res.evictedIds) {
                if (playingTakeId === id) stopHistoryPlayback();
                revokeTakeUrl(id);
              }
            }
            renderHistory(res.items, res);
          }).catch(() => {});
        }
      }
      if (player && player.hidden) player.hidden = false;
      const msg = $('#msg');
      if (msg) msg.textContent = '';
      renderPlayer();
    });
    pb.on('state', ({ state }) => {
      if (activePb !== pb) return;
      if (state === 'playing') {
        playback = pb;
        syncGoButton(true);
        startTick();
      } else {
        if (playback === pb) playback = null;
        syncGoButton(false);
        stopTick();
      }
      renderPlayer();
    });
    pb.on('error', () => {
      if (activePb === pb) { stopTick(); activePb = null; }
    });
  };
})();