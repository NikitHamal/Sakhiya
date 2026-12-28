// Studio integration for the shared app.js. Keep the published ONNX manifest
// intact and adapt only the view data used by the shared size labels.
(() => {
  const render = renderTiers;
  renderTiers = () => {
    TIERS = TIERS.map(t => ({ ...t, int8_bytes: Sakhiya.models[t.id]?.bytes ?? t.int8_bytes }));
    render();
  };
  if (TIERS.length) renderTiers();

  const go = $('#go'), dl = $('#dl'), dlLbl = $('#dlLbl') || (dl && dl.lastElementChild);
  const exportSplit = $('#exportSplit'), exportFmt = $('#exportFmt');
  const preview = $('#devaPreview'), previewText = $('#devaPreviewText');
  const previewLabel = $('#devaPreviewLabel') || (preview && preview.querySelector('.deva-preview-lbl'));
  const player = $('#player'), toggleBtn = $('#playerToggle'), replayBtn = $('#playerReplay');
  const wave = $('#playerWave'), scrub = $('#playerScrub'), timeEl = $('#playerTime'), metaEl = $('#playerMeta');
  const exportUrls = new Map();
  const tabSettings = $('#tabSettings'), tabDictionary = $('#tabDictionary'), tabHistory = $('#tabHistory');
  const settingsPanel = $('#settingsPanel'), dictionaryPanel = $('#dictionaryPanel'), historyPanel = $('#historyPanel');
  const dictCount = $('#dictCount'), dictNotice = $('#dictNotice'), dictStatus = $('#dictStatus');
  const dictImportBtn = $('#dictImportBtn'), dictImportInput = $('#dictImportInput');
  const dictExportMenu = $('#dictExportMenu'), dictExportJsonBtn = $('#dictExportJson'), dictExportTxtBtn = $('#dictExportTxt');
  const dictForm = $('#dictForm'), dictFrom = $('#dictFrom'), dictTo = $('#dictTo');
  const dictLang = $('#dictLang'), dictWholeWord = $('#dictWholeWord'), dictCaseSensitive = $('#dictCaseSensitive');
  const dictSaveBtn = $('#dictSaveBtn'), dictCancelBtn = $('#dictCancelBtn');
  const dictList = $('#dictList'), dictUsage = $('#dictUsage'), clearDictBtn = $('#clearDict');
  const clearDictConfirm = $('#clearDictConfirm'), clearDictPrompt = $('#clearDictPrompt');
  const confirmClearDictBtn = $('#confirmClearDict'), cancelClearDictBtn = $('#cancelClearDict');
  const historyCount = $('#historyCount'), historyNotice = $('#historyNotice'), historyStatus = $('#historyStatus');
  const historyList = $('#historyList'), historyUsage = $('#historyUsage'), clearHistoryBtn = $('#clearHistory');
  const clearHistoryConfirm = $('#clearHistoryConfirm'), clearHistoryPrompt = $('#clearHistoryPrompt');
  const confirmClearHistoryBtn = $('#confirmClearHistory'), cancelClearHistoryBtn = $('#cancelClearHistory');
  const H = window.SakhiyaHistory || null;
  const D = window.SakhiyaDictionary || null;

  let activePb = null, activeTakeMeta = null, rafId = 0, scrubbing = false;
  let exportState = 'idle'; // 'idle' | 'buffering' | 'ready' | 'encoding' | 'cancelled_partial'
  let takeGen = 0;
  let encodingFmt = null;
  let editingRuleId = null;
  let dictRules = [];
  let confirmingClearDict = false;
  let dictPreviewGen = 0;
  let dictPreviewRuleId = null;
  let dictPreviewState = 'idle'; // 'idle' | 'loading' | 'playing'
  let dictPreviewAudio = null;
  let dictPreviewUrl = null;
  const MAX_DICT_IMPORT_BYTES = (D && D.MAX_IMPORT_BYTES) || (1024 * 1024);
  const DICT_IMPORT_EXT_RE = /\.(json|txt)$/i;
  let historyItems = [];
  let historyAudio = null;
  let playingTakeId = null;
  let confirmingClear = false;
  const takeUrls = new Map();

  const fmtLabel = fmt => String(fmt || 'wav').toUpperCase();
  const selectedFormat = () => (exportFmt && exportFmt.value ? exportFmt.value : 'wav').toLowerCase();
  const setExportUrl = (key, url) => {
    const prev = exportUrls.get(key);
    if (prev && prev !== url) URL.revokeObjectURL(prev);
    exportUrls.set(key, url);
  };
  const clearExportUrls = () => {
    for (const u of exportUrls.values()) URL.revokeObjectURL(u);
    exportUrls.clear();
  };

  // Mark Opus option if WebCodecs AudioEncoder is unavailable (still falls back to WAV if chosen).
  if (exportFmt && window.Sakhiya && typeof Sakhiya.supportedExportFormats === 'function') {
    const sup = Sakhiya.supportedExportFormats();
    const opusOpt = exportFmt.querySelector('option[value="opus"]');
    if (opusOpt && !sup.opus) opusOpt.textContent = 'Opus (saves WAV here)';
  }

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
  const buildFilename = (modelId, ts, ext = 'wav') => {
    let base;
    if (H && typeof H.makeFilename === 'function') base = H.makeFilename(modelId, ts);
    else if (typeof makeWavFilename === 'function') base = makeWavFilename(modelId, ts);
    else base = 'sakhiya-voice.wav';
    const cleanExt = String(ext || 'wav').toLowerCase().replace(/[^a-z0-9]/g, '') || 'wav';
    return cleanExt === 'wav' ? base : base.replace(/\.wav$/i, '.' + cleanExt);
  };
  const setScrubTracks = (playPct, bufPct) => {
    const p = Math.max(0, Math.min(100, playPct));
    const b = Math.max(p, Math.min(100, bufPct));
    if (wave) { wave.value = p / 100; wave.buffer = b / 100; }
  };
  const stopTick = () => {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  };
  const syncGoButton = playing => {
    const idleLabel = typeof idleSpeakLabel === 'function' ? idleSpeakLabel() : 'Speak';
    setBusy(false, playing ? 'Stop' : idleLabel);
    const goIcon = $('#go .ms');
    if (goIcon) goIcon.className = playing ? 'ms i-stop' : 'ms i-play_arrow';
  };
  const syncExportControl = () => {
    if (!dl || !exportSplit) return;
    if (!activePb || exportState === 'idle') {
      exportSplit.hidden = true;
      dl.hidden = true;
      dl.disabled = true;
      dl.classList.remove('is-buffering');
      dl.removeAttribute('aria-busy');
      dl.removeAttribute('title');
      return;
    }
    exportSplit.hidden = false;
    dl.hidden = false;
    const fmt = selectedFormat();
    const label = fmtLabel(fmt);
    const total = activePb.totalChunks || 0;
    const done = activePb.bufferedChunks || 0;
    if (exportState === 'encoding') {
      const encLabel = fmtLabel(encodingFmt || fmt);
      dl.disabled = true;
      dl.classList.add('is-buffering');
      dl.setAttribute('aria-busy', 'true');
      if (dlLbl) dlLbl.textContent = `Encoding ${encLabel}…`;
      dl.title = `Encoding audio as ${encLabel}…`;
      return;
    }
    if (exportState === 'buffering') {
      if (activePb.synthesizing) {
        dl.disabled = true;
        dl.classList.add('is-buffering');
        dl.setAttribute('aria-busy', 'true');
        if (dlLbl) dlLbl.textContent = total > 1 ? `Buffering ${done}/${total}…` : 'Buffering…';
        dl.title = total > 1 ? `Buffering audio (${done} of ${total} sentences)…` : 'Buffering audio…';
        return;
      }
      exportState = activePb.bufferingComplete ? 'ready' : 'cancelled_partial';
    }
    dl.classList.remove('is-buffering');
    dl.removeAttribute('aria-busy');
    if (exportState === 'cancelled_partial') {
      if (done > 0) {
        dl.disabled = false;
        if (dlLbl) dlLbl.textContent = `Save partial ${label}`;
        const fname = buildFilename(activeTakeMeta ? activeTakeMeta.modelId : st.tier, activeTakeMeta ? activeTakeMeta.createdAt : Date.now(), fmt);
        dl.title = `Download partial audio (${done} of ${total || done} buffered sentences) as ${label} (${fname})`;
      } else {
        dl.disabled = true;
        if (dlLbl) dlLbl.textContent = 'Export unavailable';
        dl.title = 'Synthesis was cancelled before any audio was buffered';
      }
      return;
    }
    dl.disabled = false;
    if (dlLbl) dlLbl.textContent = `Save ${label}`;
    const fname = buildFilename(activeTakeMeta ? activeTakeMeta.modelId : st.tier, activeTakeMeta ? activeTakeMeta.createdAt : Date.now(), fmt);
    dl.title = activeTakeMeta && activeTakeMeta.isSelection
      ? `Download selection audio as ${label} (${fname})`
      : `Download full audio as ${label} (${fname})`;
  };
  const triggerDownload = (href, filename) => {
    const a = document.createElement('a');
    a.href = href;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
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
  const stopPreviewPlayback = () => {
    if (window.SakhiyaVoicePreview && typeof window.SakhiyaVoicePreview.stop === 'function') {
      window.SakhiyaVoicePreview.stop();
    } else if (typeof stopVoicePreview === 'function') {
      stopVoicePreview();
    }
  };
  if (window.SakhiyaVoicePreview && typeof window.SakhiyaVoicePreview.registerStopOtherAudio === 'function') {
    window.SakhiyaVoicePreview.registerStopOtherAudio(() => {
      stopDictPreview();
      stopStudioPlayback();
      stopHistoryPlayback();
    });
  }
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
  const announceHistoryStatus = message => {
    if (!historyStatus || !message) return;
    historyStatus.textContent = message;
  };
  const resetActivePlayer = () => {
    if (activePb) {
      if (typeof activePb.cancel === 'function') activePb.cancel();
      else activePb.stop();
      activePb = null;
      stopTick();
    }
    if (playback) stopPlayback();
    clearExportUrls();
    activeTakeMeta = null;
    takeGen++;
    exportState = 'idle';
    encodingFmt = null;
    syncExportControl();
    if (dl) dl.removeAttribute('href');
    if (preview) {
      preview.hidden = true;
      if (previewText) {
        previewText.textContent = '';
        previewText.removeAttribute('title');
      }
    }
    if (player) player.hidden = true;
    syncGoButton(false);
  };
  const openClearConfirm = () => {
    if (!clearHistoryConfirm || !historyItems.length) return;
    confirmingClear = true;
    const count = historyItems.length;
    if (clearHistoryPrompt) {
      clearHistoryPrompt.textContent = `Clear ${count} ${count === 1 ? 'take' : 'takes'}?`;
    }
    if (historyUsage) historyUsage.hidden = true;
    if (clearHistoryBtn) clearHistoryBtn.hidden = true;
    clearHistoryConfirm.hidden = false;
    if (cancelClearHistoryBtn) cancelClearHistoryBtn.focus();
  };
  const cancelClearConfirm = (restoreFocus = false) => {
    const wasOpen = confirmingClear;
    confirmingClear = false;
    if (clearHistoryConfirm) clearHistoryConfirm.hidden = true;
    if (historyUsage) historyUsage.hidden = false;
    if (clearHistoryBtn) clearHistoryBtn.hidden = historyItems.length === 0;
    if (restoreFocus && wasOpen && clearHistoryBtn && !clearHistoryBtn.hidden) {
      clearHistoryBtn.focus();
    }
  };
  const focusAfterDelete = deletedIndex => {
    if (historyList) {
      const cards = [...historyList.querySelectorAll('.history-item')];
      if (cards.length > 0) {
        const targetIdx = Math.min(Math.max(0, deletedIndex), cards.length - 1);
        const nextDel = cards[targetIdx].querySelector('[data-action="delete"]');
        if (nextDel) {
          nextDel.focus();
          return;
        }
      }
    }
    if (tabHistory) tabHistory.focus();
  };
  const sidebarTabs = [
    { name: 'settings', btn: tabSettings, panel: settingsPanel },
    { name: 'dictionary', btn: tabDictionary, panel: dictionaryPanel },
    { name: 'history', btn: tabHistory, panel: historyPanel },
  ].filter(t => t.btn && t.panel);

  const setSidebarTab = (tabName, focusTab = false) => {
    if (!sidebarTabs.length) return;
    const active = sidebarTabs.find(t => t.name === tabName) || sidebarTabs[0];
    if (active.name !== 'history' && confirmingClear) cancelClearConfirm(false);
    if (active.name !== 'dictionary' && confirmingClearDict) cancelClearDictConfirm(false);
    for (const t of sidebarTabs) {
      const selected = t.name === active.name;
      t.btn.classList.toggle('on', selected);
      t.btn.setAttribute('aria-selected', String(selected));
      t.btn.tabIndex = selected ? 0 : -1;
      t.panel.hidden = !selected;
    }
    if (focusTab) active.btn.focus();
  };
  if (sidebarTabs.length) {
    for (const t of sidebarTabs) {
      t.btn.onclick = () => setSidebarTab(t.name);
    }
    const tablist = sidebarTabs[0].btn.closest('[role="tablist"]');
    if (tablist) {
      tablist.onkeydown = e => {
        const curIdx = sidebarTabs.findIndex(t => t.btn.getAttribute('aria-selected') === 'true');
        const idx = curIdx >= 0 ? curIdx : 0;
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          setSidebarTab(sidebarTabs[(idx + 1) % sidebarTabs.length].name, true);
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          setSidebarTab(sidebarTabs[(idx - 1 + sidebarTabs.length) % sidebarTabs.length].name, true);
        } else if (e.key === 'Home') {
          e.preventDefault();
          setSidebarTab(sidebarTabs[0].name, true);
        } else if (e.key === 'End') {
          e.preventDefault();
          setSidebarTab(sidebarTabs[sidebarTabs.length - 1].name, true);
        }
      };
    }
    setSidebarTab('settings');
  }

  const DICT_SCOPE_LABELS = { all: 'All', ne: 'Nepali', en: 'English', 'ne-en': 'Bilingual' };
  const announceDictStatus = message => {
    if (!dictStatus || !message) return;
    dictStatus.textContent = message;
  };
  const openClearDictConfirm = () => {
    if (!clearDictConfirm || !dictRules.length) return;
    confirmingClearDict = true;
    const count = dictRules.length;
    if (clearDictPrompt) {
      clearDictPrompt.textContent = `Clear ${count} ${count === 1 ? 'rule' : 'rules'}?`;
    }
    if (dictUsage) dictUsage.hidden = true;
    if (clearDictBtn) clearDictBtn.hidden = true;
    clearDictConfirm.hidden = false;
    if (cancelClearDictBtn) cancelClearDictBtn.focus();
  };
  const cancelClearDictConfirm = (restoreFocus = false) => {
    const wasOpen = confirmingClearDict;
    confirmingClearDict = false;
    if (clearDictConfirm) clearDictConfirm.hidden = true;
    if (dictUsage) dictUsage.hidden = false;
    if (clearDictBtn) clearDictBtn.hidden = dictRules.length === 0;
    if (restoreFocus && wasOpen && clearDictBtn && !clearDictBtn.hidden) {
      clearDictBtn.focus();
    }
  };
  const focusDictToggle = ruleId => {
    if (!dictList || !ruleId) return;
    const card = [...dictList.querySelectorAll('.dict-item')].find(c => c.dataset.id === ruleId);
    const btn = card && card.querySelector('.dict-toggle');
    if (btn) btn.focus();
  };
  const focusAfterDictDelete = deletedIndex => {
    if (dictList) {
      const cards = [...dictList.querySelectorAll('.dict-item')];
      if (cards.length > 0) {
        const targetIdx = Math.min(Math.max(0, deletedIndex), cards.length - 1);
        const nextDel = cards[targetIdx].querySelector('[data-action="delete"]');
        if (nextDel) {
          nextDel.focus();
          return;
        }
      }
    }
    if (dictFrom) dictFrom.focus();
    else if (tabDictionary) tabDictionary.focus();
  };
  const syncVoicePronunciations = () => {
    if (typeof voice !== 'undefined' && voice && !voice._disposed && typeof voice.setPronunciations === 'function' && D) {
      voice.setPronunciations(D.getActiveRules());
    }
  };
  const syncDictPreviewStates = () => {
    if (!dictList) return;
    dictList.querySelectorAll('.dict-item').forEach(card => {
      const id = card.dataset.id;
      const isActive = id === dictPreviewRuleId && dictPreviewState !== 'idle';
      const isLoading = isActive && dictPreviewState === 'loading';
      const isPlaying = isActive && dictPreviewState === 'playing';
      card.classList.toggle('is-previewing', isActive);
      const btn = card.querySelector('[data-action="preview"]');
      if (btn) {
        const from = card.dataset.from || 'rule';
        btn.classList.toggle('is-loading', isLoading);
        btn.classList.toggle('is-playing', isPlaying);
        btn.setAttribute('aria-pressed', String(isActive));
        btn.setAttribute('aria-label', isActive ? `Stop preview for ${from}` : `Preview pronunciation for ${from}`);
        btn.title = isPlaying ? 'Stop preview' : (isLoading ? 'Synthesizing preview…' : 'Preview pronunciation');
        const icon = btn.querySelector('.ms');
        if (icon) icon.className = isActive ? 'ms i-stop' : 'ms i-play_arrow';
        const lbl = btn.querySelector('.act-lbl');
        if (lbl) lbl.textContent = isActive ? 'Stop' : 'Preview';
      }
    });
  };
  const stopDictPreview = () => {
    dictPreviewGen++;
    if (dictPreviewAudio) {
      const a = dictPreviewAudio;
      dictPreviewAudio = null;
      a.onended = null;
      a.onerror = null;
      a.onpause = null;
      try {
        a.pause();
        a.currentTime = 0;
      } catch (_) {}
    }
    if (dictPreviewUrl) {
      try { URL.revokeObjectURL(dictPreviewUrl); } catch (_) {}
      dictPreviewUrl = null;
    }
    const hadActive = dictPreviewRuleId !== null || dictPreviewState !== 'idle';
    dictPreviewRuleId = null;
    dictPreviewState = 'idle';
    if (hadActive) syncDictPreviewStates();
  };
  const toggleDictRulePreview = async rule => {
    if (!rule) return;
    if (dictPreviewRuleId === rule.id && dictPreviewState !== 'idle') {
      stopDictPreview();
      announceDictStatus(`Stopped preview for ${rule.from}.`);
      return;
    }
    stopDictPreview();
    stopPreviewPlayback();
    stopStudioPlayback();
    stopHistoryPlayback();
    const gen = ++dictPreviewGen;
    dictPreviewRuleId = rule.id;
    dictPreviewState = 'loading';
    syncDictPreviewStates();
    try {
      const v = await getVoice();
      if (!playback || !playback.playing) syncGoButton(false);
      if (gen !== dictPreviewGen) return;
      const activeLang = (typeof tier === 'function' && tier() && tier().lang) || 'ne';
      const previewRule = {
        from: rule.from,
        to: rule.to,
        caseSensitive: !!rule.caseSensitive,
        wholeWord: rule.wholeWord !== false,
        lang: rule.lang || 'all',
        enabled: true,
      };
      const speakOpts = Object.assign(
        { lang: activeLang, pronunciations: [previewRule] },
        typeof sliderValues === 'function' ? sliderValues() : {}
      );
      const res = await v.speak(rule.from, speakOpts);
      if (gen !== dictPreviewGen) return;
      const url = res && typeof res.blob === 'function'
        ? URL.createObjectURL(res.blob())
        : (res && typeof res.url === 'function' ? res.url() : null);
      if (!url) throw new Error('No audio generated for preview.');
      dictPreviewUrl = url;
      const audio = new Audio(url);
      dictPreviewAudio = audio;
      dictPreviewState = 'playing';
      const onDone = () => {
        if (dictPreviewAudio === audio) stopDictPreview();
      };
      audio.onended = onDone;
      audio.onerror = onDone;
      audio.onpause = onDone;
      syncDictPreviewStates();
      announceDictStatus(`Previewing alias ${rule.from}.`);
      const playPromise = audio.play();
      if (playPromise && typeof playPromise.then === 'function') await playPromise;
    } catch (err) {
      if (!playback || !playback.playing) syncGoButton(false);
      if (gen === dictPreviewGen) {
        stopDictPreview();
        const errText = 'Preview failed: ' + ((err && err.message) || err);
        updateDictNotice(null, errText, true);
        announceDictStatus(errText);
      }
    }
  };
  const updateDictNotice = (modeInfo, noticeMsg = '', isError = true) => {
    if (!dictNotice) return;
    if (noticeMsg) {
      dictNotice.textContent = noticeMsg;
      dictNotice.classList.toggle('is-error', !!isError);
      dictNotice.hidden = false;
      return;
    }
    dictNotice.classList.remove('is-error');
    const info = modeInfo || (D && typeof D.getMode === 'function' ? D.getMode() : null);
    if (info && info.mode === 'memory' && info.fallbackReason) {
      dictNotice.textContent = info.fallbackReason;
      dictNotice.hidden = false;
    } else {
      dictNotice.textContent = '';
      dictNotice.hidden = true;
    }
  };
  const resetDictForm = () => {
    editingRuleId = null;
    if (dictFrom) dictFrom.value = '';
    if (dictTo) dictTo.value = '';
    if (dictLang) dictLang.value = 'all';
    if (dictWholeWord) dictWholeWord.checked = true;
    if (dictCaseSensitive) dictCaseSensitive.checked = false;
    if (dictSaveBtn) dictSaveBtn.textContent = 'Add rule';
    if (dictCancelBtn) dictCancelBtn.hidden = true;
  };
  const startEditRule = rule => {
    if (!rule) return;
    if (dictPreviewRuleId === rule.id) stopDictPreview();
    editingRuleId = rule.id;
    if (dictFrom) dictFrom.value = rule.from;
    if (dictTo) dictTo.value = rule.to;
    if (dictLang) dictLang.value = rule.lang || 'all';
    if (dictWholeWord) dictWholeWord.checked = rule.wholeWord !== false;
    if (dictCaseSensitive) dictCaseSensitive.checked = !!rule.caseSensitive;
    if (dictSaveBtn) dictSaveBtn.textContent = 'Save rule';
    if (dictCancelBtn) dictCancelBtn.hidden = false;
    renderDictionary(dictRules);
    if (dictFrom) dictFrom.focus();
  };
  const renderDictionary = (rules, modeInfo, noticeMsg = '', noticeIsError = true) => {
    dictRules = Array.isArray(rules) ? rules : [];
    const totalCount = dictRules.length;
    const activeCount = dictRules.filter(r => r.enabled !== false).length;

    if (dictCount) {
      dictCount.textContent = String(activeCount);
      dictCount.hidden = activeCount === 0;
    }
    if (dictUsage) {
      dictUsage.textContent = totalCount === activeCount
        ? `${activeCount} ${activeCount === 1 ? 'active rule' : 'active rules'}`
        : `${activeCount} of ${totalCount} active`;
    }
    if (dictExportJsonBtn) dictExportJsonBtn.disabled = totalCount === 0;
    if (dictExportTxtBtn) dictExportTxtBtn.disabled = totalCount === 0;
    if (totalCount === 0 && confirmingClearDict) {
      cancelClearDictConfirm(false);
    } else if (confirmingClearDict) {
      if (clearDictPrompt) clearDictPrompt.textContent = `Clear ${totalCount} ${totalCount === 1 ? 'rule' : 'rules'}?`;
      if (clearDictBtn) clearDictBtn.hidden = true;
      if (dictUsage) dictUsage.hidden = true;
    } else if (clearDictBtn) {
      clearDictBtn.hidden = totalCount === 0;
    }
    updateDictNotice(modeInfo, noticeMsg, noticeIsError);

    if (!dictList) return;
    dictList.innerHTML = '';
    if (!totalCount) {
      const empty = el('p', 'dict-empty', 'Add custom pronunciations for brand names, acronyms, and loanwords. Saved on this device.');
      dictList.appendChild(empty);
      return;
    }

    for (const rule of dictRules) {
      const enabled = rule.enabled !== false;
      const isEditing = rule.id === editingRuleId;
      const isPreviewing = rule.id === dictPreviewRuleId && dictPreviewState !== 'idle';
      const isPreviewLoading = isPreviewing && dictPreviewState === 'loading';
      const isPreviewPlaying = isPreviewing && dictPreviewState === 'playing';
      const card = el(
        'article',
        'dict-item'
          + (!enabled ? ' is-disabled' : '')
          + (isEditing ? ' is-editing' : '')
          + (isPreviewing ? ' is-previewing' : '')
      );
      card.dataset.id = rule.id;
      card.dataset.from = rule.from;

      const head = el('div', 'dict-head');
      const pair = el('div', 'dict-pair');
      const fromEl = el('span', 'dict-from');
      fromEl.textContent = rule.from;
      const arrowEl = el('span', 'dict-arrow');
      arrowEl.textContent = '→';
      arrowEl.setAttribute('aria-hidden', 'true');
      const toEl = el('span', 'dict-to');
      toEl.textContent = rule.to;
      pair.append(fromEl, arrowEl, toEl);

      const toggleBtn = el('button', 'switch dict-toggle');
      toggleBtn.type = 'button';
      toggleBtn.setAttribute('role', 'switch');
      toggleBtn.setAttribute('aria-checked', String(enabled));
      toggleBtn.setAttribute('aria-label', `${enabled ? 'Disable' : 'Enable'} alias ${rule.from}`);
      toggleBtn.title = enabled ? 'Disable rule' : 'Enable rule';
      toggleBtn.onclick = () => {
        if (!D) return;
        const res = D.toggle(rule.id);
        cancelBackgroundSynth();
        syncVoicePronunciations();
        renderDictionary(res.rules, res);
        focusDictToggle(rule.id);
        if (res.ok && res.rule) {
          announceDictStatus(`${res.rule.enabled ? 'Enabled' : 'Disabled'} alias ${res.rule.from}.`);
        }
      };
      head.append(pair, toggleBtn);

      const actions = el('div', 'dict-actions');
      const meta = el('div', 'dict-meta');
      if (rule.lang && rule.lang !== 'all') {
        const langTag = el('span', 'dict-tag');
        langTag.textContent = DICT_SCOPE_LABELS[rule.lang] || rule.lang;
        meta.appendChild(langTag);
      }
      const boundaryTag = el('span', 'dict-tag');
      boundaryTag.textContent = rule.wholeWord !== false ? 'Whole word' : 'Substring';
      meta.appendChild(boundaryTag);
      if (rule.caseSensitive) {
        const caseTag = el('span', 'dict-tag');
        caseTag.textContent = 'Case';
        meta.appendChild(caseTag);
      }

      const previewBtn = el(
        'button',
        'btn xs quiet dict-preview-btn'
          + (isPreviewLoading ? ' is-loading' : '')
          + (isPreviewPlaying ? ' is-playing' : '')
      );
      previewBtn.type = 'button';
      previewBtn.dataset.action = 'preview';
      previewBtn.setAttribute('aria-pressed', String(isPreviewing));
      previewBtn.setAttribute('aria-label', isPreviewing ? `Stop preview for ${rule.from}` : `Preview pronunciation for ${rule.from}`);
      previewBtn.title = isPreviewPlaying ? 'Stop preview' : (isPreviewLoading ? 'Synthesizing preview…' : 'Preview pronunciation');
      previewBtn.innerHTML = `<span class="ms ${isPreviewing ? 'i-stop' : 'i-play_arrow'}" aria-hidden="true"></span><span class="act-lbl">${isPreviewing ? 'Stop' : 'Preview'}</span>`;
      previewBtn.onclick = () => toggleDictRulePreview(rule);

      const editBtn = el('button', 'btn xs');
      editBtn.type = 'button';
      editBtn.dataset.action = 'edit';
      editBtn.textContent = 'Edit';
      editBtn.setAttribute('aria-label', `Edit alias ${rule.from}`);
      editBtn.onclick = () => startEditRule(rule);

      const delBtn = el('button', 'icon-btn xs');
      delBtn.type = 'button';
      delBtn.dataset.action = 'delete';
      delBtn.setAttribute('aria-label', `Delete alias ${rule.from}`);
      delBtn.title = 'Delete rule';
      delBtn.innerHTML = '<span class="ms i-delete" aria-hidden="true"></span>';
      delBtn.onclick = () => {
        if (!D) return;
        const deletedIndex = dictRules.findIndex(x => x.id === rule.id);
        cancelClearDictConfirm(false);
        if (dictPreviewRuleId === rule.id) stopDictPreview();
        if (editingRuleId === rule.id) resetDictForm();
        const res = D.remove(rule.id);
        cancelBackgroundSynth();
        syncVoicePronunciations();
        renderDictionary(res.rules, res);
        focusAfterDictDelete(deletedIndex);
        const rem = dictRules.length;
        announceDictStatus(
          rem === 0
            ? `Deleted alias ${rule.from}. Dictionary is now empty.`
            : `Deleted alias ${rule.from}. ${rem} ${rem === 1 ? 'rule' : 'rules'} remaining.`
        );
      };

      actions.append(meta, previewBtn, editBtn, delBtn);
      card.append(head, actions);
      dictList.appendChild(card);
    }
  };

  const readDictImportFile = async file => {
    const formatHint = 'Choose a UTF-8 .json or .txt dictionary file up to 1 MB.';
    if (!file || typeof file !== 'object') {
      return { ok: false, error: formatHint };
    }
    const name = typeof file.name === 'string' ? file.name.trim() : '';
    const extMatch = name.match(DICT_IMPORT_EXT_RE);
    if (!extMatch) {
      return { ok: false, error: 'Unsupported file type. ' + formatHint };
    }
    const format = extMatch[1].toLowerCase();
    if (typeof file.size === 'number') {
      if (file.size === 0) return { ok: false, error: 'The selected dictionary file is empty.' };
      if (file.size > MAX_DICT_IMPORT_BYTES) return { ok: false, error: 'Dictionary file exceeds the 1 MB limit.' };
    }
    let raw = '';
    try {
      if (typeof file.arrayBuffer === 'function' && typeof TextDecoder === 'function') {
        const buf = await file.arrayBuffer();
        const bytes = new Uint8Array(buf);
        if (bytes.byteLength === 0) return { ok: false, error: 'The selected dictionary file is empty.' };
        if (bytes.byteLength > MAX_DICT_IMPORT_BYTES) return { ok: false, error: 'Dictionary file exceeds the 1 MB limit.' };
        if (bytes.includes(0)) return { ok: false, error: 'Binary files are not supported. ' + formatHint };
        raw = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
      } else if (typeof file.text === 'function') {
        raw = await file.text();
      } else if (typeof FileReader === 'function') {
        raw = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ''));
          reader.onerror = () => reject(reader.error || new Error('Could not read file.'));
          reader.readAsText(file, 'utf-8');
        });
      } else {
        return { ok: false, error: 'Could not read the selected file.' };
      }
    } catch (_) {
      return { ok: false, error: 'Could not read file as UTF-8 text. ' + formatHint };
    }
    if (raw.includes('\0')) {
      return { ok: false, error: 'Binary files are not supported. ' + formatHint };
    }
    return { ok: true, name, format, text: raw };
  };

  const handleDictImportFile = async file => {
    if (!D) return;
    const readRes = await readDictImportFile(file);
    if (!readRes.ok) {
      updateDictNotice(null, readRes.error, true);
      announceDictStatus(readRes.error);
      return;
    }
    const res = D.importRules(readRes.text, readRes.format);
    if (!res.ok) {
      updateDictNotice(res, res.error || 'Could not import dictionary file.', true);
      announceDictStatus(res.error || 'Could not import dictionary file.');
      return;
    }
    stopDictPreview();
    cancelClearDictConfirm(false);
    cancelBackgroundSynth();
    syncVoicePronunciations();
    const parts = [`${res.added} added`, `${res.updated} updated`];
    if (res.skipped > 0) parts.push(`${res.skipped} skipped`);
    const summary = `Imported ${readRes.name}: ${parts.join(', ')}.`;
    renderDictionary(res.rules, res, summary, false);
    announceDictStatus(summary);
  };

  const exportDictionary = format => {
    if (dictExportMenu) dictExportMenu.open = false;
    if (!D || !dictRules.length) {
      const msg = 'Add at least one rule before exporting.';
      updateDictNotice(null, msg, false);
      announceDictStatus(msg);
      return;
    }
    const isJson = format === 'json';
    const content = isJson ? D.exportJson() : D.exportTxt();
    const filename = isJson ? 'sakhiya-dictionary.json' : 'sakhiya-dictionary.txt';
    const mime = isJson ? 'application/json;charset=utf-8' : 'text/plain;charset=utf-8';
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    triggerDownload(url, filename);
    setTimeout(() => {
      try { URL.revokeObjectURL(url); } catch (_) {}
    }, 20000);
    const count = dictRules.length;
    const msg = `Exported ${count} ${count === 1 ? 'rule' : 'rules'} to ${filename}.`;
    updateDictNotice(D.getMode(), msg, false);
    announceDictStatus(msg);
  };

  if (dictImportBtn && dictImportInput && D) {
    dictImportBtn.onclick = () => dictImportInput.click();
    dictImportInput.addEventListener('change', async () => {
      const file = dictImportInput.files && dictImportInput.files[0];
      dictImportInput.value = '';
      if (!file) return;
      await handleDictImportFile(file);
    });
  }
  if (dictExportJsonBtn) {
    dictExportJsonBtn.onclick = () => exportDictionary('json');
  }
  if (dictExportTxtBtn) {
    dictExportTxtBtn.onclick = () => exportDictionary('txt');
  }
  if (dictExportMenu) {
    document.addEventListener('click', e => {
      if (!dictExportMenu.contains(e.target)) dictExportMenu.open = false;
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && dictExportMenu.open) {
        dictExportMenu.open = false;
        const summary = dictExportMenu.querySelector('summary');
        if (summary) summary.focus();
      }
    });
  }

  if (dictForm && D) {
    dictForm.onsubmit = e => {
      e.preventDefault();
      const wasEditing = !!editingRuleId;
      const existing = editingRuleId ? dictRules.find(r => r.id === editingRuleId) : null;
      if (wasEditing && existing && dictPreviewRuleId === existing.id) stopDictPreview();
      const res = D.save({
        id: editingRuleId || undefined,
        from: dictFrom ? dictFrom.value : '',
        to: dictTo ? dictTo.value : '',
        lang: dictLang ? dictLang.value : 'all',
        wholeWord: dictWholeWord ? dictWholeWord.checked : true,
        caseSensitive: dictCaseSensitive ? dictCaseSensitive.checked : false,
        enabled: existing ? existing.enabled : true,
      });
      if (!res.ok) {
        renderDictionary(res.rules, res, res.error || 'Invalid alias rule.');
        return;
      }
      resetDictForm();
      cancelBackgroundSynth();
      syncVoicePronunciations();
      renderDictionary(res.rules, res);
      if (res.rule) {
        announceDictStatus(wasEditing ? `Updated alias ${res.rule.from}.` : `Added alias ${res.rule.from}.`);
      }
    };
  }
  if (dictCancelBtn) {
    dictCancelBtn.onclick = () => {
      resetDictForm();
      renderDictionary(dictRules);
      if (dictFrom) dictFrom.focus();
    };
  }
  if (clearDictBtn && D) {
    clearDictBtn.onclick = () => openClearDictConfirm();
  }
  if (cancelClearDictBtn) {
    cancelClearDictBtn.onclick = () => cancelClearDictConfirm(true);
  }
  if (confirmClearDictBtn && D) {
    confirmClearDictBtn.onclick = () => {
      const clearedCount = dictRules.length;
      stopDictPreview();
      cancelClearDictConfirm(false);
      resetDictForm();
      const res = D.clear();
      cancelBackgroundSynth();
      syncVoicePronunciations();
      renderDictionary(res.rules, res);
      if (dictFrom) dictFrom.focus();
      else if (tabDictionary) tabDictionary.focus();
      announceDictStatus(`Cleared ${clearedCount} ${clearedCount === 1 ? 'rule' : 'rules'} from dictionary.`);
    };
  }
  if (dictionaryPanel) {
    dictionaryPanel.addEventListener('keydown', e => {
      if (e.key === 'Escape' && confirmingClearDict) {
        e.preventDefault();
        cancelClearDictConfirm(true);
      }
    });
  }
  if (D) {
    renderDictionary(D.list(), D.getMode());
  } else {
    renderDictionary([]);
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
    cancelClearConfirm(false);
    stopHistoryPlayback();
    resetActivePlayer();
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
    if (typeof flushDraftSave === 'function') flushDraftSave();
    setSidebarTab('settings');
    if (ta) ta.focus();
    announceHistoryStatus(`Restored text and settings from ${take.modelLabel || take.modelId}.`);
  };

  const togglePlayTake = take => {
    if (!take) return;
    if (playingTakeId === take.id && historyAudio) {
      if (!historyAudio.paused) {
        historyAudio.pause();
        syncHistoryPlayStates();
      } else {
        stopDictPreview();
        stopPreviewPlayback();
        stopStudioPlayback();
        historyAudio.play().then(syncHistoryPlayStates).catch(() => {});
      }
      return;
    }
    stopDictPreview();
    stopPreviewPlayback();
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
    triggerDownload(u, take.filename || buildFilename(take.modelId, take.createdAt));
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
      historyUsage.textContent = `${count} ${count === 1 ? 'take' : 'takes'}, ${fmtStorage(totalBytes)}`;
    }
    if (count === 0 && confirmingClear) {
      cancelClearConfirm(false);
    } else if (confirmingClear) {
      if (clearHistoryPrompt) clearHistoryPrompt.textContent = `Clear ${count} ${count === 1 ? 'take' : 'takes'}?`;
      if (clearHistoryBtn) clearHistoryBtn.hidden = true;
      if (historyUsage) historyUsage.hidden = true;
    } else if (clearHistoryBtn) {
      clearHistoryBtn.hidden = count === 0;
    }
    updateHistoryNotice(modeInfo);

    if (!historyList) return;
    historyList.innerHTML = '';
    if (!count) {
      const empty = el('p', 'history-empty', 'Finished takes show up here and stay on this device.');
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
      meta.textContent = metaParts.join(', ');
      head.append(modelEl, meta);

      const snipEl = el('p', 'history-snippet');
      snipEl.textContent = snippet || '(empty text)';
      snipEl.title = take.text || snippet;
      if (take.lang) snipEl.lang = take.lang;

      const actions = el('div', 'history-actions');

      const playBtn = el('button', 'icon-btn xs tonal');
      playBtn.type = 'button';
      playBtn.dataset.action = 'play';
      playBtn.setAttribute('aria-pressed', String(isPlaying));
      playBtn.setAttribute('aria-label', isPlaying ? `Pause take: ${snippet}` : `Play take: ${snippet}`);
      playBtn.title = isPlaying ? 'Pause' : 'Play';
      playBtn.innerHTML = `<span class="ms ${isPlaying ? 'i-pause' : 'i-play_arrow'}" aria-hidden="true"></span>`;
      playBtn.onclick = () => togglePlayTake(take);

      const restoreBtn = el('button', 'btn xs');
      restoreBtn.type = 'button';
      restoreBtn.dataset.action = 'restore';
      restoreBtn.setAttribute('aria-label', `Restore text and settings from ${take.modelLabel || take.modelId} take`);
      restoreBtn.title = 'Restore text, voice model, and settings';
      restoreBtn.innerHTML = '<span class="ms i-undo" aria-hidden="true"></span><span>Restore</span>';
      restoreBtn.onclick = () => restoreTake(take);

      const dlBtn = el('button', 'icon-btn xs');
      dlBtn.type = 'button';
      dlBtn.dataset.action = 'download';
      const fname = take.filename || buildFilename(take.modelId, take.createdAt);
      dlBtn.setAttribute('aria-label', `Download WAV ${fname}`);
      dlBtn.title = `Download ${fname}`;
      dlBtn.innerHTML = '<span class="ms i-download" aria-hidden="true"></span>';
      dlBtn.onclick = () => downloadTake(take);

      const delBtn = el('button', 'icon-btn xs');
      delBtn.type = 'button';
      delBtn.dataset.action = 'delete';
      delBtn.setAttribute('aria-label', `Delete take: ${snippet}`);
      delBtn.title = 'Delete take';
      delBtn.innerHTML = '<span class="ms i-delete" aria-hidden="true"></span>';
      delBtn.onclick = async () => {
        const deletedIndex = historyItems.findIndex(x => x.id === take.id);
        cancelClearConfirm(false);
        if (playingTakeId === take.id) stopHistoryPlayback();
        revokeTakeUrl(take.id);
        if (H) {
          const res = await H.remove(take.id);
          renderHistory(res.items, res);
        } else {
          renderHistory(historyItems.filter(x => x.id !== take.id));
        }
        focusAfterDelete(deletedIndex);
        const rem = historyItems.length;
        announceHistoryStatus(rem === 0 ? 'Take deleted. History is now empty.' : `Take deleted. ${rem} ${rem === 1 ? 'take' : 'takes'} remaining.`);
      };

      actions.append(playBtn, restoreBtn, dlBtn, delBtn);
      card.append(head, snipEl, actions);
      historyList.appendChild(card);
    }
  };

  if (clearHistoryBtn) {
    clearHistoryBtn.onclick = () => openClearConfirm();
  }
  if (cancelClearHistoryBtn) {
    cancelClearHistoryBtn.onclick = () => cancelClearConfirm(true);
  }
  if (confirmClearHistoryBtn) {
    confirmClearHistoryBtn.onclick = async () => {
      const clearedCount = historyItems.length;
      cancelClearConfirm(false);
      stopHistoryPlayback();
      revokeAllTakeUrls();
      if (H) {
        const res = await H.clear();
        renderHistory(res.items, res);
      } else {
        renderHistory([]);
      }
      if (tabHistory) tabHistory.focus();
      announceHistoryStatus(`Cleared ${clearedCount} ${clearedCount === 1 ? 'take' : 'takes'} from history.`);
    };
  }
  if (historyPanel) {
    historyPanel.addEventListener('keydown', e => {
      if (e.key === 'Escape' && confirmingClear) {
        e.preventDefault();
        cancelClearConfirm(true);
      }
    });
  }

  window.addEventListener('pagehide', () => {
    stopDictPreview();
    stopPreviewPlayback();
    stopHistoryPlayback();
    revokeAllTakeUrls();
    clearExportUrls();
  });

  if (H) {
    H.init().then(info => H.list().then(items => renderHistory(items, info))).catch(() => {
      renderHistory([]);
    });
  } else {
    renderHistory([]);
  }

  const computeScrubStep = (dur) => (isFinite(dur) && dur > 0 ? Math.min(1000, Math.max(50, Math.ceil(1000 / dur))) : 50);

  const renderPlayer = () => {
    if (!activePb) return;
    const playing = activePb.playing;
    if (wave) wave.playing = playing;
    toggleBtn.classList.toggle('on', playing);
    const bufDur = activePb.bufferedDuration || activePb.duration || 0;
    const estDur = activePb.estimatedDuration || bufDur;
    const cur = scrubbing ? (Number(scrub.value) / 1000) * estDur : activePb.currentTime;
    const playPct = estDur > 0 ? (cur / estDur) * 100 : 0;
    const bufPct = estDur > 0 ? (bufDur / estDur) * 100 : 0;
    scrub.step = String(computeScrubStep(estDur));
    if (!scrubbing) scrub.value = estDur > 0 ? String(Math.round((cur / estDur) * 1000)) : '0';
    setScrubTracks(playPct, bufPct);
    const totalDur = bufDur || estDur;
    timeEl.textContent = `${fmtClock(cur)} / ${fmtClock(bufDur)}`;
    scrub.setAttribute('aria-valuetext', `${fmtClock(cur)} of ${fmtClock(totalDur)}`);
    toggleBtn.querySelector('.ms').className = playing ? 'ms i-pause' : 'ms i-play_arrow';
    toggleBtn.setAttribute('aria-label', playing ? 'Pause' : (activePb.paused ? 'Resume' : 'Play'));
    const total = activePb.totalChunks || 1;
    const sent = Math.min(total, (activePb.currentChunkIndex || 0) + 1);
    let suffix;
    if (activePb.bufferingComplete || exportState === 'ready') suffix = 'Ready to save';
    else if (activePb.synthesizing) suffix = `Buffering (${activePb.bufferedChunks}/${total})…`;
    else suffix = `Buffered (${activePb.bufferedChunks}/${total})`;
    const baseMeta = total > 1 ? `Sentence ${sent} of ${total}. ${suffix}` : suffix;
    metaEl.textContent = activeTakeMeta && activeTakeMeta.isSelection ? `Selection: ${baseMeta}` : baseMeta;
    syncExportControl();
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
  const cancelBackgroundSynth = () => {
    if (activePb && activePb.synthesizing && typeof activePb.cancel === 'function') {
      activePb.cancel();
      if (exportState === 'buffering' && !activePb.synthesizing && !activePb.bufferingComplete) {
        exportState = 'cancelled_partial';
      }
      renderPlayer();
    }
  };

  toggleBtn.onclick = () => {
    if (!activePb) return;
    if (activePb.playing) activePb.pause();
    else {
      stopDictPreview();
      stopPreviewPlayback();
      stopHistoryPlayback();
      if (activePb.paused) activePb.resume();
      else activePb.replay();
    }
  };
  replayBtn.onclick = () => {
    if (activePb) {
      stopDictPreview();
      stopPreviewPlayback();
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
    const estDur = activePb.estimatedDuration || activePb.bufferedDuration || activePb.duration || 0;
    const target = (Number(scrub.value) / 1000) * estDur;
    scrubbing = false;
    activePb.seek(target);
    renderPlayer();
  };

  if (exportFmt) {
    exportFmt.onchange = () => syncExportControl();
  }
  dl.onclick = async () => {
    const pb = activePb;
    const gen = takeGen;
    const meta = activeTakeMeta;
    const canExport = exportState === 'ready' || (exportState === 'cancelled_partial' && pb && (pb.bufferedChunks || 0) > 0);
    if (!pb || !canExport) return;
    const fmt = selectedFormat();
    const modelId = meta ? meta.modelId : st.tier;
    const createdAt = meta ? meta.createdAt : Date.now();
    if (exportUrls.has(fmt)) {
      triggerDownload(exportUrls.get(fmt), buildFilename(modelId, createdAt, fmt));
      return;
    }
    if (fmt === 'wav' && typeof pb.wavBlob === 'function') {
      const wb = pb.wavBlob();
      if (wb) {
        const u = URL.createObjectURL(wb);
        setExportUrl('wav', u);
        triggerDownload(u, buildFilename(modelId, createdAt, 'wav'));
        return;
      }
    }
    exportState = 'encoding';
    encodingFmt = fmt;
    syncExportControl();
    try {
      const res = await pb.exportAudio(fmt);
      const u = res && res.blob ? URL.createObjectURL(res.blob) : null;
      if (gen !== takeGen || activePb !== pb) {
        if (u) URL.revokeObjectURL(u);
        return;
      }
      if (!u) return;
      const outKey = res.format || fmt;
      const outExt = res.ext || outKey || 'wav';
      setExportUrl(outKey, u);
      if (res.fallback) {
        const msg = $('#msg');
        if (msg) msg.textContent = `${fmtLabel(fmt)} encoding is unavailable in this browser — saved WAV instead.`;
      }
      triggerDownload(u, buildFilename(modelId, createdAt, outExt));
    } catch (err) {
      if (gen !== takeGen || activePb !== pb) return;
      const msg = $('#msg');
      if (msg) msg.textContent = 'Export error: ' + ((err && err.message) || err);
    } finally {
      if (gen === takeGen && activePb === pb && exportState === 'encoding') {
        encodingFmt = null;
        exportState = pb.bufferingComplete ? 'ready' : 'cancelled_partial';
        syncExportControl();
      }
    }
  };

  // Cancel any stale background synthesis when the user edits text, clears,
  // picks a preset, or switches voice models.
  const ta = $('#text');
  if (ta) ta.addEventListener('input', cancelBackgroundSynth);
  const tiersEl = $('#tiers');
  if (tiersEl) tiersEl.addEventListener('click', e => {
    if (e && e.target && typeof e.target.closest === 'function' && e.target.closest('[data-preview]')) return;
    cancelBackgroundSynth();
  });
  const clearBtn = $('#clearText');
  if (clearBtn) clearBtn.addEventListener('click', cancelBackgroundSynth);
  const presetsEl = $('#presets');
  if (presetsEl) presetsEl.addEventListener('click', cancelBackgroundSynth);

  const insertBreakBtn = $('#insertBreak');
  const breakMenu = $('#breakMenu');
  const breakPresets = $('#breakPresets');
  const stripParsedBreaks = s => typeof stripBreakTags === 'function'
    ? stripBreakTags(s)
    : String(s || '').replace(/<break\s+time\s*=\s*(?:"\s*(?:\d+(?:\.\d+)?|\.\d+)\s*(?:ms|s)\s*"|'\s*(?:\d+(?:\.\d+)?|\.\d+)\s*(?:ms|s)\s*')\s*\/>/gi, '');
  const insertBreakTag = (dur = '1.0s') => {
    if (!ta) return;
    const tag = `<break time="${dur}" />`;
    const start = typeof ta.selectionStart === 'number' ? ta.selectionStart : ta.value.length;
    const end = typeof ta.selectionEnd === 'number' ? ta.selectionEnd : start;
    const before = ta.value.slice(0, start);
    const after = ta.value.slice(end);
    const leadSpace = before.length > 0 && !/\s$/.test(before) ? ' ' : '';
    const trailSpace = after.length > 0 && !/^\s/.test(after) ? ' ' : '';
    const insertion = leadSpace + tag + trailSpace;
    ta.focus();
    if (typeof ta.setRangeText === 'function') {
      ta.setRangeText(insertion, start, end, 'end');
    } else {
      ta.value = before + insertion + after;
      const pos = start + insertion.length;
      if (typeof ta.setSelectionRange === 'function') ta.setSelectionRange(pos, pos);
    }
    ta.dispatchEvent(new Event('input'));
    if (breakMenu) breakMenu.open = false;
    ta.focus();
  };
  if (insertBreakBtn) {
    insertBreakBtn.onclick = () => insertBreakTag('1.0s');
  }
  if (breakPresets) {
    breakPresets.addEventListener('click', e => {
      const btn = e.target.closest('[data-break]');
      if (!btn) return;
      insertBreakTag(btn.dataset.break || '1.0s');
    });
  }
  if (breakMenu) {
    document.addEventListener('click', e => {
      if (!breakMenu.contains(e.target)) breakMenu.open = false;
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && breakMenu.open) {
        breakMenu.open = false;
        const summary = breakMenu.querySelector('summary');
        if (summary) summary.focus();
      }
    });
  }

  go.onclick = async () => {
    const forceFull = typeof consumeForceFull === 'function' ? consumeForceFull() : false;
    stopDictPreview();
    stopPreviewPlayback();
    stopHistoryPlayback();
    // Stop silences playback immediately while letting background synthesis finish.
    if (playback && playback.playing) {
      if (typeof clearGoSelectionSnapshot === 'function') clearGoSelectionSnapshot();
      stopPlayback();
      return;
    }
    if (go.classList.contains('busy')) {
      if (typeof clearGoSelectionSnapshot === 'function') clearGoSelectionSnapshot();
      return;
    }
    const sel = typeof resolveActiveSelection === 'function'
      ? resolveActiveSelection({ forceFull, consumeSnapshot: true })
      : null;
    const isSelection = !!sel;
    takeGen++;
    const gen = takeGen;
    if (activePb) {
      if (typeof activePb.cancel === 'function') activePb.cancel();
      else activePb.stop();
      activePb = null;
      stopTick();
    }
    clearExportUrls();
    activeTakeMeta = null;
    encodingFmt = null;
    exportState = 'idle';
    syncExportControl();
    if (preview) { preview.hidden = true; previewText.textContent = ''; previewText.removeAttribute('title'); }
    if (player) player.hidden = true;
    const currentTier = tier();
    const activeLang = (currentTier && currentTier.lang) || 'ne';
    const rawText = isSelection ? sel.text : ($('#text')?.value || '');
    const rawInput = stripParsedBreaks(rawText).trim().replace(/\s+/g, ' ');
    const genSnap = {
      text: rawText,
      isSelection,
      modelId: (currentTier && currentTier.id) || st.tier,
      modelLabel: (currentTier && currentTier.label) || Sakhiya.models[st.tier]?.label || st.tier,
      lang: activeLang,
      settings: { ...sliderValues() }
    };
    if (previewLabel) previewLabel.textContent = (activeLang === 'en' || activeLang === 'ne-en') ? 'Normalized text' : 'Devanagari preview';
    if (previewText) previewText.lang = typeof htmlLangFor === 'function' ? htmlLangFor(activeLang, rawText) : (activeLang === 'en' ? 'en' : 'ne');
    syncVoicePronunciations();
    await speak({ text: rawText, isSelection });
    if (gen !== takeGen) return;
    const pb = playback;
    if (!pb) return;
    activePb = pb;
    activeTakeMeta = { modelId: genSnap.modelId, createdAt: Date.now(), isSelection: genSnap.isSelection };
    exportState = pb.bufferingComplete ? 'ready' : (pb.synthesizing ? 'buffering' : 'cancelled_partial');
    syncExportControl();
    const norms = [];
    let savedToHistory = false;
    const onBufferingFinished = () => {
      if (gen !== takeGen || activePb !== pb) return;
      if (exportState !== 'encoding') exportState = 'ready';
      if (!savedToHistory) {
        savedToHistory = true;
        const createdAt = Date.now();
        activeTakeMeta = { modelId: genSnap.modelId, createdAt, isSelection: genSnap.isSelection };
        const wavBlob = typeof pb.wavBlob === 'function' ? pb.wavBlob() : null;
        if (wavBlob) {
          const filename = buildFilename(genSnap.modelId, createdAt, 'wav');
          if (!exportUrls.has('wav')) setExportUrl('wav', URL.createObjectURL(wavBlob));
          const duration = pb.bufferedDuration || pb.duration || 0;
          if (H && !genSnap.isSelection) {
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
              const savedCount = res.items.length;
              announceHistoryStatus(`Saved take to history. ${savedCount} ${savedCount === 1 ? 'take' : 'takes'} saved.`);
            }).catch(() => {});
          }
        }
      }
    };
    pb.on('start', () => {
      if (gen !== takeGen || activePb !== pb) return;
      if (player) player.hidden = false;
      renderPlayer();
      startTick();
    });
    pb.on('chunk', ({ index, total, norm, bufferingComplete }) => {
      if (gen !== takeGen || activePb !== pb) return;
      if (norm && preview && previewText) {
        norms[index] = String(norm).trim();
        const joined = norms.filter(Boolean).join(' ');
        const normalizedJoined = joined.replace(/\s+/g, ' ').trim();
        const hideUnchanged = normalizedJoined === rawInput;   // nothing was changed, so nothing to show
        if (joined && !hideUnchanged) {
          previewText.lang = typeof htmlLangFor === 'function' ? htmlLangFor(activeLang, joined) : (activeLang === 'en' ? 'en' : 'ne');
          previewText.textContent = joined;
          previewText.title = joined;
          preview.hidden = false;
        } else if (hideUnchanged) {
          preview.hidden = true;
        }
      }
      if (bufferingComplete || index + 1 === total) {
        onBufferingFinished();
      }
      if (player && player.hidden) player.hidden = false;
      const msg = $('#msg');
      if (msg) msg.textContent = '';
      renderPlayer();
    });
    pb.on('state', ({ state, bufferingComplete }) => {
      if (gen !== takeGen || activePb !== pb) return;
      if (bufferingComplete) onBufferingFinished();
      else if (exportState === 'buffering' && !pb.synthesizing) exportState = 'cancelled_partial';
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
      if (gen === takeGen && activePb === pb) {
        stopTick();
        activePb = null;
        activeTakeMeta = null;
        encodingFmt = null;
        clearExportUrls();
        exportState = 'idle';
        syncExportControl();
      }
    });
  };
})();
