// Studio integration for the shared app.js. Keep the published ONNX manifest
// intact and adapt only the view data used by the shared size labels.
(() => {
  const render = renderTiers;
  let renderSpeakerPresets = () => {};
  let refreshHistoryVoiceLabels = () => {};
  renderTiers = () => {
    TIERS = TIERS.map(t => ({ ...t, int8_bytes: Sakhiya.models[t.id]?.bytes ?? t.int8_bytes }));
    render();
    renderSpeakerPresets();
    refreshHistoryVoiceLabels();
  };
  if (TIERS.length) renderTiers();

  const go = $('#go'), dl = $('#dl'), dlLbl = $('#dlLbl') || (dl && dl.lastElementChild);
  const exportSplit = $('#exportSplit'), exportFmt = $('#exportFmt');
  const exportBitrate = $('#exportBitrate'), exportBitrateWrap = $('#exportBitrateWrap');
  const exportNormalize = $('#exportNormalize'), exportNormalizeWrap = $('#exportNormalizeWrap');
  const preview = $('#devaPreview'), previewText = $('#devaPreviewText');
  const previewLabel = $('#devaPreviewLabel') || (preview && preview.querySelector('.deva-preview-lbl'));
  const player = $('#player'), toggleBtn = $('#playerToggle'), replayBtn = $('#playerReplay');
  const skipBackBtn = $('#playerSkipBack'), skipFwdBtn = $('#playerSkipFwd');
  const shortcutHelpBtn = $('#shortcutHelpBtn'), shortcutHelp = $('#shortcutHelp'), shortcutHelpClose = $('#shortcutHelpClose');
  const wave = $('#playerWave'), scrub = $('#playerScrub'), timeEl = $('#playerTime'), metaEl = $('#playerMeta');
  const transcriptEl = $('#transcript'), transcriptCount = $('#transcriptCount'), transcriptList = $('#transcriptList');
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
  const historyFilters = $('#historyFilters'), historySearch = $('#historySearch'), historyVoiceFilterEl = $('#historyVoiceFilter');
  const historyToolbar = $('#historyToolbar'), historyExportFmt = $('#historyExportFmt');
  const historyExportBitrate = $('#historyExportBitrate'), historyExportBitrateWrap = $('#historyExportBitrateWrap');
  const historyExportNormalize = $('#historyExportNormalize'), historyExportNormalizeWrap = $('#historyExportNormalizeWrap');
  const downloadHistoryZipBtn = $('#downloadHistoryZip'), downloadHistoryZipLbl = $('#downloadHistoryZipLbl');
  const historyList = $('#historyList'), historyUsage = $('#historyUsage'), clearHistoryBtn = $('#clearHistory');
  const clearHistoryConfirm = $('#clearHistoryConfirm'), clearHistoryPrompt = $('#clearHistoryPrompt');
  const confirmClearHistoryBtn = $('#confirmClearHistory'), cancelClearHistoryBtn = $('#cancelClearHistory');
  const H = window.SakhiyaHistory || null;
  const D = window.SakhiyaDictionary || null;

  let activePb = null, activeTakeMeta = null, rafId = 0, scrubbing = false;
  let transcriptPb = null;
  let transcriptRenderedCount = 0, transcriptSpokenCount = 0, transcriptActiveChunk = -1;
  let transcriptActiveBtn = null;
  const transcriptButtons = new Map();
  const transcriptRows = new Map();
  const transcriptRegenerating = new Set();
  let transcriptEditingChunk = -1;
  let transcriptDirty = false;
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
  let historyQuery = '';
  let historyVoiceFilter = 'all';
  let historyAudio = null;
  let playingTakeId = null;
  let confirmingClear = false;
  let historyGen = 0;
  let historyExportNotice = '';
  let zipExporting = false;
  let zipProgressText = '';
  const takeUrls = new Map();
  const takeEncodedUrls = new Map();
  const transientExportUrls = new Set();
  const selectedTakeIds = new Set();
  const encodingTakeIds = new Set();

  const CAPTION_FORMATS = new Set(['srt', 'vtt', 'json']);
  const AUDIO_FORMATS = new Set(['wav', 'mp3', 'opus']);
  const EXPORT_PREFS_STORAGE_KEY = 'sakhiya-export-prefs-v1';
  const BITRATE_PRESETS = {
    mp3: [64000, 128000, 192000, 256000],
    opus: [32000, 64000, 96000, 128000]
  };
  const DEFAULT_BITRATES = {
    mp3: 128000,
    opus: 64000
  };
  const isCaptionFormat = fmt => CAPTION_FORMATS.has(String(fmt || '').toLowerCase());
  const isAudioFormat = fmt => AUDIO_FORMATS.has(String(fmt || '').toLowerCase());
  const isExportFormat = fmt => isAudioFormat(fmt) || isCaptionFormat(fmt);
  const fmtLabel = fmt => String(fmt || 'wav').toUpperCase();
  const clampCodecBitrate = (codec, value) => {
    const presets = BITRATE_PRESETS[codec];
    if (!presets) return 0;
    const num = Number(value);
    if (!Number.isFinite(num) || num <= 0) return DEFAULT_BITRATES[codec];
    if (presets.includes(num)) return num;
    let best = presets[0];
    let bestDist = Math.abs(num - best);
    for (let i = 1; i < presets.length; i++) {
      const d = Math.abs(num - presets[i]);
      if (d < bestDist) {
        best = presets[i];
        bestDist = d;
      }
    }
    return best;
  };
  const loadExportPrefs = () => {
    const fallback = {
      format: null,
      audioFormat: null,
      bitrates: { mp3: DEFAULT_BITRATES.mp3, opus: DEFAULT_BITRATES.opus },
      normalize: false
    };
    try {
      if (typeof localStorage === 'undefined' || !localStorage) return fallback;
      const raw = localStorage.getItem(EXPORT_PREFS_STORAGE_KEY);
      if (!raw) return fallback;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') return fallback;
      const fmt = String(parsed.format || '').toLowerCase();
      const audioFmt = String(parsed.audioFormat || '').toLowerCase();
      const bitrates = parsed.bitrates && typeof parsed.bitrates === 'object' ? parsed.bitrates : {};
      return {
        format: isExportFormat(fmt) ? fmt : null,
        audioFormat: isAudioFormat(audioFmt) ? audioFmt : (isAudioFormat(fmt) ? fmt : null),
        bitrates: {
          mp3: clampCodecBitrate('mp3', bitrates.mp3),
          opus: clampCodecBitrate('opus', bitrates.opus)
        },
        normalize: Boolean(parsed.normalize)
      };
    } catch (_) {
      return fallback;
    }
  };
  const exportPrefs = loadExportPrefs();
  const saveExportPrefs = () => {
    try {
      if (typeof localStorage === 'undefined' || !localStorage) return;
      const payload = {
        format: selectedFormat(),
        audioFormat: selectedAudioFormat(),
        bitrates: {
          mp3: clampCodecBitrate('mp3', exportPrefs.bitrates.mp3),
          opus: clampCodecBitrate('opus', exportPrefs.bitrates.opus)
        },
        normalize: Boolean(exportPrefs.normalize)
      };
      localStorage.setItem(EXPORT_PREFS_STORAGE_KEY, JSON.stringify(payload));
    } catch (_) {}
  };
  if (exportPrefs.format && exportFmt) exportFmt.value = exportPrefs.format;
  if (exportPrefs.audioFormat && historyExportFmt) historyExportFmt.value = exportPrefs.audioFormat;
  const selectedFormat = () => ((exportFmt && exportFmt.value) || (historyExportFmt && historyExportFmt.value) || 'wav').toLowerCase();
  const selectedAudioFormat = () => {
    const histFmt = historyExportFmt && String(historyExportFmt.value || '').toLowerCase();
    if (isAudioFormat(histFmt)) return histFmt;
    const expFmt = exportFmt && String(exportFmt.value || '').toLowerCase();
    if (isAudioFormat(expFmt)) return expFmt;
    return 'wav';
  };
  const bitrateForFormat = fmt => {
    const f = String(fmt || 'wav').toLowerCase();
    if (f === 'mp3') return clampCodecBitrate('mp3', exportPrefs.bitrates.mp3);
    if (f === 'opus') return clampCodecBitrate('opus', exportPrefs.bitrates.opus);
    return 0;
  };
  const exportCacheKey = (fmt, bitrate, normalize) => {
    const f = String(fmt || 'wav').toLowerCase();
    if (isCaptionFormat(f)) return f;
    const br = (f === 'mp3' || f === 'opus') ? clampCodecBitrate(f, bitrate) : 0;
    return `${f}:${br}:${normalize ? 1 : 0}`;
  };
  const syncBitrateSelect = (selectEl, wrapEl, codec, visible, disabled) => {
    const presets = BITRATE_PRESETS[codec];
    const show = Boolean(visible && presets);
    if (wrapEl) wrapEl.hidden = !show;
    if (!selectEl) return;
    if (presets) {
      const currentCodec = selectEl.dataset ? selectEl.dataset.codec : '';
      if (currentCodec !== codec) {
        if (typeof selectEl.appendChild === 'function' && typeof document !== 'undefined' && typeof document.createElement === 'function') {
          selectEl.innerHTML = '';
          for (const bps of presets) {
            const opt = document.createElement('option');
            opt.value = String(bps);
            opt.textContent = `${Math.round(bps / 1000)} kbps`;
            selectEl.appendChild(opt);
          }
        }
        if (selectEl.dataset) selectEl.dataset.codec = codec;
      }
      const target = String(bitrateForFormat(codec));
      if (selectEl.value !== target) selectEl.value = target;
    }
    selectEl.disabled = Boolean(disabled);
  };
  const syncNormalizeControl = (inputEl, wrapEl, visible, disabled) => {
    if (wrapEl) wrapEl.hidden = !visible;
    if (!inputEl) return;
    const checked = Boolean(exportPrefs.normalize);
    if (inputEl.checked !== checked) inputEl.checked = checked;
    inputEl.disabled = Boolean(disabled);
  };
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
  if (window.Sakhiya && typeof Sakhiya.supportedExportFormats === 'function') {
    const sup = Sakhiya.supportedExportFormats();
    for (const sel of [exportFmt, historyExportFmt]) {
      const opusOpt = sel && typeof sel.querySelector === 'function' ? sel.querySelector('option[value="opus"]') : null;
      if (opusOpt && !sup.opus) opusOpt.textContent = 'Opus (saves WAV here)';
    }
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
    const cleanExt = String(ext || 'wav').toLowerCase().replace(/^\.+/, '').replace(/[^a-z0-9]/g, '') || 'wav';
    if (H && typeof H.makeFilename === 'function') return H.makeFilename(modelId, ts, cleanExt);
    let base;
    if (typeof makeWavFilename === 'function') base = makeWavFilename(modelId, ts);
    else base = 'sakhiya-voice.wav';
    return cleanExt === 'wav' ? base : base.replace(/\.wav$/i, '.' + cleanExt);
  };
  const takeFilename = (take, ext = 'wav') => {
    const cleanExt = String(ext || 'wav').toLowerCase().replace(/^\.+/, '').replace(/[^a-z0-9]/g, '') || 'wav';
    if (take && take.filename) {
      return cleanExt === 'wav'
        ? take.filename
        : (/\.[^./]+$/.test(take.filename) ? take.filename.replace(/\.[^./]+$/, '.' + cleanExt) : take.filename + '.' + cleanExt);
    }
    return buildFilename(take && take.modelId, take && take.createdAt, cleanExt);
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
      const idleFmt = selectedFormat();
      syncBitrateSelect(exportBitrate, exportBitrateWrap, idleFmt, false, true);
      syncNormalizeControl(exportNormalize, exportNormalizeWrap, false, true);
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
    const hasBitrate = Boolean(BITRATE_PRESETS[fmt]);
    const hasNormalize = isAudioFormat(fmt);
    const isEncoding = exportState === 'encoding';
    syncBitrateSelect(exportBitrate, exportBitrateWrap, fmt, hasBitrate, isEncoding);
    syncNormalizeControl(exportNormalize, exportNormalizeWrap, hasNormalize, isEncoding);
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
        const kind = isCaptionFormat(fmt) ? 'captions' : 'audio';
        dl.title = `Download partial ${kind} (${done} of ${total || done} buffered sentences) as ${label} (${fname})`;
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
    const kind = isCaptionFormat(fmt) ? 'captions' : 'audio';
    dl.title = activeTakeMeta && activeTakeMeta.isSelection
      ? `Download selection ${kind} as ${label} (${fname})`
      : `Download full ${kind} as ${label} (${fname})`;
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
    const encMap = takeEncodedUrls.get(id);
    if (encMap) {
      for (const entry of encMap.values()) {
        if (entry && entry.url) URL.revokeObjectURL(entry.url);
      }
      takeEncodedUrls.delete(id);
    }
  };
  const revokeAllTakeUrls = () => {
    for (const u of takeUrls.values()) URL.revokeObjectURL(u);
    takeUrls.clear();
    for (const encMap of takeEncodedUrls.values()) {
      for (const entry of encMap.values()) {
        if (entry && entry.url) URL.revokeObjectURL(entry.url);
      }
    }
    takeEncodedUrls.clear();
    for (const u of transientExportUrls) URL.revokeObjectURL(u);
    transientExportUrls.clear();
  };
  const getTakeBlob = take => {
    if (!take || !take.blob) return null;
    return take.blob instanceof Blob ? take.blob : new Blob([take.blob], { type: 'audio/wav' });
  };
  const getTakeUrl = take => {
    const blob = getTakeBlob(take);
    if (!blob) return null;
    if (takeUrls.has(take.id)) return takeUrls.get(take.id);
    const u = URL.createObjectURL(blob);
    takeUrls.set(take.id, u);
    return u;
  };
  const getCachedEncodedTake = (takeId, fmt) => {
    const encMap = takeEncodedUrls.get(takeId);
    return encMap ? encMap.get(fmt) || null : null;
  };
  const setCachedEncodedTake = (takeId, fmt, entry) => {
    let encMap = takeEncodedUrls.get(takeId);
    if (!encMap) {
      encMap = new Map();
      takeEncodedUrls.set(takeId, encMap);
    }
    const prev = encMap.get(fmt);
    if (prev && prev.url && prev.url !== entry.url) URL.revokeObjectURL(prev.url);
    encMap.set(fmt, entry);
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
  const resolveSegmentLang = (text, modelId) => {
    let segLang = null;
    if (modelId) {
      const t = Array.isArray(TIERS) ? TIERS.find(x => x.id === modelId) : null;
      if (t) segLang = t.lang || 'ne';
      else if (window.Sakhiya && Sakhiya.models && Sakhiya.models[modelId]) segLang = Sakhiya.models[modelId].lang || 'ne';
    }
    const activeLang = segLang || (activeTakeMeta && activeTakeMeta.lang) || (typeof tier === 'function' && tier() && tier().lang) || 'ne';
    if (typeof htmlLangFor === 'function') return htmlLangFor(activeLang, text);
    if (activeLang === 'en') return 'en';
    if (activeLang === 'ne') return 'ne';
    if (/[\u0900-\u097F]/.test(String(text || ''))) return 'ne';
    if (/[A-Za-z0-9]/.test(String(text || ''))) return 'en';
    return 'ne';
  };
  let transcriptShowSpeakerBadge = false;
  const resetTranscript = () => {
    transcriptPb = null;
    transcriptRenderedCount = 0;
    transcriptSpokenCount = 0;
    transcriptShowSpeakerBadge = false;
    transcriptActiveChunk = -1;
    transcriptActiveBtn = null;
    transcriptEditingChunk = -1;
    transcriptDirty = false;
    transcriptButtons.clear();
    transcriptRows.clear();
    transcriptRegenerating.clear();
    if (transcriptCount) transcriptCount.textContent = '';
    if (transcriptList) transcriptList.textContent = '';
    if (transcriptEl) transcriptEl.hidden = true;
  };
  const setRowRegenerating = (chunkIndex, busy) => {
    if (busy) transcriptRegenerating.add(chunkIndex);
    else transcriptRegenerating.delete(chunkIndex);
    const row = transcriptRows.get(chunkIndex);
    if (!row) return;
    row.item.classList.toggle('is-regenerating', !!busy);
    if (row.regenBtn) {
      row.regenBtn.disabled = !!busy;
      if (busy) row.regenBtn.setAttribute('aria-busy', 'true');
      else row.regenBtn.removeAttribute('aria-busy');
    }
    if (row.editBtn) row.editBtn.disabled = !!busy;
    if (row.editInput) row.editInput.disabled = !!busy;
    if (row.editSaveBtn) row.editSaveBtn.disabled = !!busy;
  };
  const closeTranscriptEdit = (restoreFocus = false) => {
    if (transcriptEditingChunk < 0) return;
    const row = transcriptRows.get(transcriptEditingChunk);
    transcriptEditingChunk = -1;
    if (!row) return;
    if (row.editForm) row.editForm.hidden = true;
    row.item.classList.remove('is-editing');
    if (row.editBtn) {
      row.editBtn.setAttribute('aria-expanded', 'false');
      if (restoreFocus && typeof row.editBtn.focus === 'function') row.editBtn.focus();
    }
  };
  const openTranscriptEdit = chunkIndex => {
    if (transcriptRegenerating.has(chunkIndex)) return;
    if (transcriptEditingChunk >= 0 && transcriptEditingChunk !== chunkIndex) {
      closeTranscriptEdit(false);
    }
    const row = transcriptRows.get(chunkIndex);
    if (!row || !row.editForm || !row.editInput) return;
    transcriptEditingChunk = chunkIndex;
    const currentText = (row.seg && typeof row.seg.text === 'string') ? row.seg.text.trim() : '';
    row.editInput.value = currentText;
    row.editInput.lang = resolveSegmentLang(currentText, row.seg && row.seg.model);
    row.editForm.hidden = false;
    row.item.classList.add('is-editing');
    if (row.editBtn) row.editBtn.setAttribute('aria-expanded', 'true');
    if (typeof row.editInput.focus === 'function') row.editInput.focus();
  };
  const regenerateTranscriptChunk = async (chunkIndex, textOverride) => {
    const pb = activePb;
    if (!pb || typeof pb.regenerateChunk !== 'function') return;
    if (transcriptRegenerating.has(chunkIndex)) return;
    const hasTextOverride = textOverride !== undefined;
    const trimmedText = hasTextOverride ? String(textOverride).trim() : undefined;
    if (hasTextOverride && !trimmedText) {
      const msg = $('#msg');
      if (msg) msg.textContent = 'Sentence text cannot be empty.';
      return;
    }
    const gen = takeGen;
    setRowRegenerating(chunkIndex, true);
    syncVoicePronunciations();
    const overrides = typeof sliderValues === 'function' ? Object.assign({}, sliderValues()) : {};
    if (hasTextOverride) overrides.text = trimmedText;
    try {
      const updatedSeg = await pb.regenerateChunk(chunkIndex, overrides);
      if (gen !== takeGen || activePb !== pb) return;
      if (transcriptEditingChunk === chunkIndex) closeTranscriptEdit(false);
      clearExportUrls();
      transcriptDirty = true;
      const msg = $('#msg');
      if (msg) msg.textContent = '';
      const targetStart = updatedSeg && typeof updatedSeg.startTime === 'number'
        ? updatedSeg.startTime
        : (transcriptRows.get(chunkIndex)?.seg?.startTime ?? null);
      if (targetStart !== null) {
        stopDictPreview();
        stopPreviewPlayback();
        stopHistoryPlayback();
        pb.seek(targetStart);
        if (!pb.playing && typeof pb.resume === 'function') pb.resume();
      }
      renderPlayer();
    } catch (err) {
      if (gen === takeGen && activePb === pb) {
        const msg = $('#msg');
        if (msg) msg.textContent = 'Regenerate failed: ' + ((err && err.message) || err);
      }
    } finally {
      setRowRegenerating(chunkIndex, false);
    }
  };
  const scrollTranscriptItemIntoView = btn => {
    if (!btn || !transcriptList || (transcriptEl && transcriptEl.open === false)) return;
    if (transcriptList.scrollHeight > transcriptList.clientHeight && transcriptList.clientHeight > 0 && typeof btn.offsetTop === 'number') {
      const top = btn.offsetTop;
      const bottom = top + (btn.offsetHeight || 0);
      const viewTop = transcriptList.scrollTop || 0;
      const viewBottom = viewTop + transcriptList.clientHeight;
      if (top < viewTop) {
        transcriptList.scrollTop = Math.max(0, top - 6);
      } else if (bottom > viewBottom) {
        transcriptList.scrollTop = bottom - transcriptList.clientHeight + 6;
      }
      return;
    }
    if (typeof btn.scrollIntoView === 'function') {
      btn.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
  };
  const syncTranscript = (pb, currentChunkIndex) => {
    if (!transcriptEl || !transcriptList) return;
    if (!pb || !('segments' in pb)) {
      resetTranscript();
      return;
    }
    const hasBufferedCount = typeof pb.bufferedChunks === 'number';
    if (pb !== transcriptPb || (hasBufferedCount && pb.bufferedChunks < transcriptRenderedCount)) {
      resetTranscript();
      transcriptPb = pb;
    }
    let segs = null;
    if (hasBufferedCount) {
      if (pb.bufferedChunks !== transcriptRenderedCount || transcriptDirty) {
        segs = pb.segments;
      }
    } else {
      segs = pb.segments;
    }
    transcriptDirty = false;
    if (segs !== null) {
      if (!Array.isArray(segs)) {
        resetTranscript();
        return;
      }
      const distinctSpeakers = new Set();
      for (const seg of segs) {
        if (!seg || typeof seg.text !== 'string' || !seg.text.trim().length) continue;
        const key = seg.model || seg.speaker;
        if (key) distinctSpeakers.add(key);
      }
      const showSpeakerBadge = distinctSpeakers.size >= 2;
      if (segs.length < transcriptRenderedCount || (showSpeakerBadge !== transcriptShowSpeakerBadge && transcriptRenderedCount > 0)) {
        resetTranscript();
        transcriptPb = pb;
      }
      transcriptShowSpeakerBadge = showSpeakerBadge;
      for (let i = 0; i < Math.min(transcriptRenderedCount, segs.length); i++) {
        const seg = segs[i];
        if (!seg) continue;
        const row = transcriptRows.get(seg.index);
        if (!row) continue;
        row.seg = seg;
        row.btn.dataset.startTime = String(seg.startTime);
        if (seg.model) row.btn.dataset.model = seg.model;
        else delete row.btn.dataset.model;
        row.btn.lang = resolveSegmentLang(seg.text, seg.model);
        row.tsEl.textContent = fmtClock(seg.startTime);
        row.textSpan.textContent = seg.text.trim();
        if (row.spkEl) {
          row.spkEl.textContent = seg.speaker || (Sakhiya.models && Sakhiya.models[seg.model] && Sakhiya.models[seg.model].label) || seg.model || '';
        }
      }
      if (segs.length > transcriptRenderedCount) {
        const frag = typeof document !== 'undefined' && typeof document.createDocumentFragment === 'function'
          ? document.createDocumentFragment()
          : null;
        let addedSpoken = 0;
        for (let i = transcriptRenderedCount; i < segs.length; i++) {
          const seg = segs[i];
          if (!seg || typeof seg.text !== 'string' || !seg.text.trim().length) continue;
          const item = el('div', 'transcript-item');
          item.setAttribute('role', 'listitem');
          const btn = el('button', 'transcript-seg');
          btn.type = 'button';
          btn.dataset.chunkIndex = String(seg.index);
          btn.dataset.startTime = String(seg.startTime);
          if (seg.model) btn.dataset.model = seg.model;
          btn.lang = resolveSegmentLang(seg.text, seg.model);
          const tsEl = el('span', 'transcript-time');
          tsEl.textContent = fmtClock(seg.startTime);
          const textSpan = el('span', 'transcript-text');
          textSpan.textContent = seg.text.trim();
          let spkEl = null;
          if (showSpeakerBadge && (seg.speaker || seg.model)) {
            spkEl = el('span', 'transcript-speaker');
            spkEl.textContent = seg.speaker || (Sakhiya.models && Sakhiya.models[seg.model] && Sakhiya.models[seg.model].label) || seg.model;
            btn.append(tsEl, spkEl, textSpan);
          } else {
            btn.append(tsEl, textSpan);
          }
          const actions = el('div', 'transcript-actions');
          const editBtn = el('button', 'icon-btn xs transcript-action transcript-edit-btn');
          editBtn.type = 'button';
          editBtn.dataset.action = 'edit';
          editBtn.dataset.chunkIndex = String(seg.index);
          editBtn.setAttribute('aria-label', 'Edit sentence');
          editBtn.setAttribute('aria-expanded', 'false');
          editBtn.title = 'Edit sentence';
          const editIcon = el('span', 'ms i-edit');
          editIcon.setAttribute('aria-hidden', 'true');
          editBtn.appendChild(editIcon);

          const regenBtn = el('button', 'icon-btn xs transcript-action transcript-regen-btn');
          regenBtn.type = 'button';
          regenBtn.dataset.action = 'regenerate';
          regenBtn.dataset.chunkIndex = String(seg.index);
          regenBtn.setAttribute('aria-label', 'Regenerate sentence');
          regenBtn.title = 'Regenerate sentence';
          const regenIcon = el('span', 'ms i-restart_alt');
          regenIcon.setAttribute('aria-hidden', 'true');
          regenBtn.appendChild(regenIcon);
          actions.append(editBtn, regenBtn);

          const editForm = el('div', 'transcript-edit-form');
          editForm.hidden = true;
          const editInput = el('input', 'transcript-edit-input');
          editInput.type = 'text';
          editInput.setAttribute('aria-label', 'Edit sentence text');
          const editSaveBtn = el('button', 'btn xs filled transcript-edit-save', 'Regenerate');
          editSaveBtn.type = 'button';
          const editCancelBtn = el('button', 'btn xs quiet transcript-edit-cancel', 'Cancel');
          editCancelBtn.type = 'button';
          editForm.append(editInput, editSaveBtn, editCancelBtn);

          const rowRecord = {
            item,
            btn,
            tsEl,
            spkEl,
            textSpan,
            editBtn,
            regenBtn,
            editForm,
            editInput,
            editSaveBtn,
            editCancelBtn,
            seg
          };
          btn.onclick = () => {
            if (!activePb) return;
            activePb.seek(rowRecord.seg.startTime);
            renderPlayer();
          };
          editBtn.onclick = () => {
            if (transcriptEditingChunk === seg.index) closeTranscriptEdit(true);
            else openTranscriptEdit(seg.index);
          };
          regenBtn.onclick = () => regenerateTranscriptChunk(seg.index);
          editSaveBtn.onclick = () => regenerateTranscriptChunk(seg.index, editInput.value);
          editCancelBtn.onclick = () => {
            closeTranscriptEdit(true);
          };
          editInput.onkeydown = e => {
            if (!e) return;
            if (e.key === 'Enter') {
              if (typeof e.preventDefault === 'function') e.preventDefault();
              regenerateTranscriptChunk(seg.index, editInput.value);
            } else if (e.key === 'Escape') {
              if (typeof e.preventDefault === 'function') e.preventDefault();
              closeTranscriptEdit(true);
            }
          };

          item.append(btn, actions, editForm);
          if (frag) frag.appendChild(item);
          else transcriptList.appendChild(item);
          transcriptButtons.set(seg.index, btn);
          transcriptRows.set(seg.index, rowRecord);
          if (transcriptRegenerating.has(seg.index)) setRowRegenerating(seg.index, true);
          addedSpoken++;
        }
        transcriptRenderedCount = segs.length;
        if (addedSpoken > 0) {
          if (frag) transcriptList.appendChild(frag);
          transcriptSpokenCount += addedSpoken;
          if (transcriptCount) {
            transcriptCount.textContent = `${transcriptSpokenCount} ${transcriptSpokenCount === 1 ? 'sentence' : 'sentences'}`;
          }
          transcriptEl.hidden = false;
        } else if (transcriptSpokenCount === 0) {
          if (transcriptCount) transcriptCount.textContent = '';
          transcriptEl.hidden = true;
        }
      } else if (transcriptSpokenCount === 0) {
        if (transcriptCount) transcriptCount.textContent = '';
        transcriptEl.hidden = true;
      }
    }
    if (transcriptEl.hidden) return;
    const activeIdx = currentChunkIndex !== undefined ? currentChunkIndex : pb.currentChunkIndex;
    const nextBtn = transcriptButtons.get(activeIdx) || null;
    if (activeIdx !== transcriptActiveChunk || (transcriptActiveBtn === null && nextBtn !== null)) {
      transcriptActiveChunk = activeIdx;
      if (transcriptActiveBtn && transcriptActiveBtn !== nextBtn) {
        transcriptActiveBtn.classList.toggle('is-active', false);
        transcriptActiveBtn.removeAttribute('aria-current');
      }
      transcriptActiveBtn = nextBtn;
      if (nextBtn) {
        nextBtn.classList.toggle('is-active', true);
        nextBtn.setAttribute('aria-current', 'true');
        scrollTranscriptItemIntoView(nextBtn);
      }
    }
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
    resetTranscript();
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
    syncSkipButtons();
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
    const parts = [];
    if (info && info.mode === 'memory' && info.fallbackReason) {
      parts.push(info.fallbackReason);
    }
    if (historyExportNotice) {
      parts.push(historyExportNotice);
    }
    if (parts.length) {
      historyNotice.textContent = parts.join(' ');
      historyNotice.hidden = false;
    } else {
      historyNotice.textContent = '';
      historyNotice.hidden = true;
    }
  };
  const setHistoryExportNotice = message => {
    historyExportNotice = String(message || '').trim();
    updateHistoryNotice();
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

  const syncHistoryExportUi = () => {
    const fmt = selectedAudioFormat();
    const label = fmtLabel(fmt);
    if (historyToolbar) {
      historyToolbar.hidden = historyItems.length === 0;
    }
    if (historyExportFmt) {
      if (historyExportFmt.value !== fmt) historyExportFmt.value = fmt;
      historyExportFmt.disabled = zipExporting;
    }
    syncBitrateSelect(historyExportBitrate, historyExportBitrateWrap, fmt, Boolean(BITRATE_PRESETS[fmt]), zipExporting);
    syncNormalizeControl(historyExportNormalize, historyExportNormalizeWrap, true, zipExporting);
    const visibleItems = getFilteredHistoryItems(historyItems);
    let selectedCount = 0;
    for (const take of visibleItems) {
      if (selectedTakeIds.has(take.id)) selectedCount++;
    }
    if (downloadHistoryZipBtn) {
      downloadHistoryZipBtn.disabled = zipExporting || selectedCount === 0;
      if (zipExporting) {
        downloadHistoryZipBtn.setAttribute('aria-busy', 'true');
        if (downloadHistoryZipLbl) downloadHistoryZipLbl.textContent = zipProgressText || 'Exporting…';
        downloadHistoryZipBtn.title = zipProgressText || `Exporting selected takes as ${label} ZIP…`;
      } else {
        downloadHistoryZipBtn.removeAttribute('aria-busy');
        if (downloadHistoryZipLbl) {
          downloadHistoryZipLbl.textContent = selectedCount > 0 ? `Download ZIP (${selectedCount})` : 'Download ZIP';
        }
        downloadHistoryZipBtn.title = selectedCount > 0
          ? `Download ${selectedCount} selected ${selectedCount === 1 ? 'take' : 'takes'} as ${label} ZIP`
          : 'Select takes to download as a ZIP archive';
      }
    }
    if (historyList && typeof historyList.querySelectorAll === 'function') {
      historyList.querySelectorAll('.history-item').forEach(card => {
        const id = card.dataset.id;
        const take = historyItems.find(x => x.id === id);
        if (!take) return;
        const isSelected = selectedTakeIds.has(id);
        card.classList.toggle('is-selected', isSelected);
        const check = typeof card.querySelector === 'function' ? card.querySelector('.history-check') : null;
        if (check) {
          check.checked = isSelected;
          check.disabled = zipExporting;
        }
        const dlBtn = typeof card.querySelector === 'function' ? card.querySelector('[data-action="download"]') : null;
        if (dlBtn) {
          const isEncodingTake = encodingTakeIds.has(id);
          const fname = takeFilename(take, fmt);
          dlBtn.disabled = isEncodingTake || zipExporting;
          if (isEncodingTake) {
            dlBtn.setAttribute('aria-busy', 'true');
            dlBtn.setAttribute('aria-label', `Encoding ${label} ${fname}`);
            dlBtn.title = `Encoding ${label}…`;
          } else {
            dlBtn.removeAttribute('aria-busy');
            dlBtn.setAttribute('aria-label', `Download ${label} ${fname}`);
            dlBtn.title = `Download ${label} (${fname})`;
          }
        }
      });
    }
  };

  const encodeTakeBlob = async (take, fmt, opts) => {
    fmt = isAudioFormat(fmt) ? String(fmt).toLowerCase() : 'wav';
    const bitrate = (opts && opts.bitrate !== undefined) ? clampCodecBitrate(fmt, opts.bitrate) : bitrateForFormat(fmt);
    const normalize = (opts && opts.normalize !== undefined) ? Boolean(opts.normalize) : Boolean(exportPrefs.normalize);
    const cacheKey = exportCacheKey(fmt, bitrate, normalize);
    const rawBlob = getTakeBlob(take);
    if (!rawBlob) return null;
    if (fmt === 'wav' && !normalize) {
      return { blob: rawBlob, format: 'wav', ext: 'wav', fallback: false, fallbackReason: null };
    }
    const cached = getCachedEncodedTake(take.id, cacheKey);
    if (cached && cached.blob) {
      return { blob: cached.blob, format: cached.format || fmt, ext: cached.ext || fmt, fallback: false, fallbackReason: null, cached: true };
    }
    if (!H || typeof H.parseWavPcm16 !== 'function' || !window.Sakhiya || typeof Sakhiya.encodeAudio !== 'function') {
      return { blob: rawBlob, format: 'wav', ext: 'wav', fallback: true, fallbackReason: `${fmtLabel(fmt)} encoding is unavailable in this browser.` };
    }
    let parsed;
    try {
      parsed = await H.parseWavPcm16(rawBlob);
    } catch (err) {
      return { blob: rawBlob, format: 'wav', ext: 'wav', fallback: true, fallbackReason: 'Take audio could not be decoded for transcoding.', parseError: true };
    }
    try {
      const encodeOpts = { normalize };
      if (bitrate > 0) encodeOpts.bitrate = bitrate;
      const res = await Sakhiya.encodeAudio(parsed.pcm16, parsed.sampleRate, fmt, encodeOpts);
      if (!res || !res.blob || res.fallback) {
        return {
          blob: rawBlob,
          format: 'wav',
          ext: 'wav',
          fallback: true,
          fallbackReason: (res && res.fallbackReason) || `${fmtLabel(fmt)} encoding is unavailable in this browser.`
        };
      }
      return {
        blob: res.blob,
        format: res.format || fmt,
        ext: res.ext || fmt,
        fallback: false,
        fallbackReason: null
      };
    } catch (err) {
      return {
        blob: rawBlob,
        format: 'wav',
        ext: 'wav',
        fallback: true,
        fallbackReason: String((err && err.message) || err)
      };
    }
  };

  const downloadTake = async take => {
    if (!take || encodingTakeIds.has(take.id) || zipExporting) return;
    const fmt = selectedAudioFormat();
    const bitrate = bitrateForFormat(fmt);
    const normalize = Boolean(exportPrefs.normalize);
    const cacheKey = exportCacheKey(fmt, bitrate, normalize);
    const label = fmtLabel(fmt);
    if (fmt === 'wav' && !normalize) {
      const u = getTakeUrl(take);
      if (!u) return;
      setHistoryExportNotice('');
      const fname = takeFilename(take, 'wav');
      triggerDownload(u, fname);
      announceHistoryStatus(`Downloaded ${fname}.`);
      return;
    }
    const cached = getCachedEncodedTake(take.id, cacheKey);
    if (cached && cached.url) {
      setHistoryExportNotice('');
      const fname = takeFilename(take, cached.ext || fmt);
      triggerDownload(cached.url, fname);
      announceHistoryStatus(`Downloaded ${fname}.`);
      return;
    }
    const gen = historyGen;
    encodingTakeIds.add(take.id);
    syncHistoryExportUi();
    announceHistoryStatus(`Encoding ${label}…`);
    try {
      const res = await encodeTakeBlob(take, fmt, { bitrate, normalize });
      if (gen !== historyGen || !historyItems.some(t => t.id === take.id)) return;
      if (!res || !res.blob) return;
      if (res.fallback) {
        const notice = res.parseError
          ? `Could not transcode take audio as ${label} — saved WAV instead.`
          : `${label} encoding is unavailable in this browser — saved WAV instead.`;
        setHistoryExportNotice(notice);
        announceHistoryStatus(notice);
        const u = getTakeUrl(take);
        if (u) triggerDownload(u, takeFilename(take, 'wav'));
        return;
      }
      const u = URL.createObjectURL(res.blob);
      if (gen !== historyGen || !historyItems.some(t => t.id === take.id)) {
        URL.revokeObjectURL(u);
        return;
      }
      setCachedEncodedTake(take.id, cacheKey, { url: u, blob: res.blob, format: res.format, ext: res.ext });
      setHistoryExportNotice('');
      const fname = takeFilename(take, res.ext || fmt);
      triggerDownload(u, fname);
      announceHistoryStatus(`Downloaded ${fname}.`);
    } finally {
      encodingTakeIds.delete(take.id);
      syncHistoryExportUi();
    }
  };

  const uniqueZipName = (baseName, usedNames) => {
    const key = baseName.toLowerCase();
    if (!usedNames.has(key)) {
      usedNames.add(key);
      return baseName;
    }
    const dot = baseName.lastIndexOf('.');
    const stem = dot > 0 ? baseName.slice(0, dot) : baseName;
    const ext = dot > 0 ? baseName.slice(dot) : '';
    let n = 2;
    let candidate = `${stem}-${n}${ext}`;
    while (usedNames.has(candidate.toLowerCase())) {
      n++;
      candidate = `${stem}-${n}${ext}`;
    }
    usedNames.add(candidate.toLowerCase());
    return candidate;
  };

  const downloadHistoryZip = async () => {
    if (zipExporting || !H || typeof H.buildZipBlob !== 'function') return;
    const targets = getFilteredHistoryItems(historyItems).filter(t => selectedTakeIds.has(t.id));
    if (!targets.length) return;
    const fmt = selectedAudioFormat();
    const bitrate = bitrateForFormat(fmt);
    const normalize = Boolean(exportPrefs.normalize);
    const cacheKey = exportCacheKey(fmt, bitrate, normalize);
    const label = fmtLabel(fmt);
    const gen = historyGen;
    zipExporting = true;
    zipProgressText = `Packing 1/${targets.length}…`;
    setHistoryExportNotice('');
    syncHistoryExportUi();
    announceHistoryStatus(`Preparing ${targets.length} ${targets.length === 1 ? 'take' : 'takes'} as ${label} ZIP…`);
    try {
      const entries = [];
      const usedNames = new Set();
      let fallbackCount = 0;
      for (let i = 0; i < targets.length; i++) {
        const take = targets[i];
        if (gen !== historyGen) return;
        if (!historyItems.some(t => t.id === take.id)) continue;
        if (fmt !== 'wav' || normalize) {
          zipProgressText = `Encoding ${i + 1}/${targets.length}…`;
          syncHistoryExportUi();
        }
        const res = await encodeTakeBlob(take, fmt, { bitrate, normalize });
        if (gen !== historyGen) return;
        if (!historyItems.some(t => t.id === take.id)) continue;
        if (!res || !res.blob) continue;
        if (!res.fallback && (fmt !== 'wav' || normalize) && !res.cached) {
          const cachedUrl = URL.createObjectURL(res.blob);
          if (gen !== historyGen || !historyItems.some(t => t.id === take.id)) {
            URL.revokeObjectURL(cachedUrl);
            if (gen !== historyGen) return;
            continue;
          }
          setCachedEncodedTake(take.id, cacheKey, { url: cachedUrl, blob: res.blob, format: res.format, ext: res.ext });
        }
        if (res.fallback) fallbackCount++;
        const name = uniqueZipName(takeFilename(take, res.ext || fmt), usedNames);
        entries.push({ name, data: res.blob, lastModified: take.createdAt });
      }
      if (gen !== historyGen || !entries.length) return;
      zipProgressText = `Packing 1/${entries.length}…`;
      syncHistoryExportUi();
      const zipBlob = await H.buildZipBlob(entries, {
        onProgress: progress => {
          if (gen !== historyGen) return;
          const total = (progress && progress.total) || entries.length;
          const completed = (progress && progress.completed) || 0;
          const current = Math.min(total, completed + 1);
          zipProgressText = `Packing ${current}/${total}…`;
          syncHistoryExportUi();
        }
      });
      if (gen !== historyGen) return;
      const zipName = buildFilename('history', Date.now(), 'zip');
      const zipUrl = URL.createObjectURL(zipBlob);
      transientExportUrls.add(zipUrl);
      triggerDownload(zipUrl, zipName);
      setTimeout(() => {
        if (transientExportUrls.delete(zipUrl)) URL.revokeObjectURL(zipUrl);
      }, 10000);
      if (fallbackCount > 0) {
        const msg = `${label} encoding was unavailable for ${fallbackCount} ${fallbackCount === 1 ? 'take' : 'takes'} — saved WAV inside ${zipName}.`;
        setHistoryExportNotice(msg);
        announceHistoryStatus(msg);
      } else {
        setHistoryExportNotice('');
        announceHistoryStatus(`Downloaded ${entries.length} ${entries.length === 1 ? 'take' : 'takes'} in ${zipName}.`);
      }
    } finally {
      zipExporting = false;
      zipProgressText = '';
      syncHistoryExportUi();
    }
  };

  const hasActiveHistoryFilters = () =>
    String(historyQuery || '').trim().length > 0 || (historyVoiceFilter && historyVoiceFilter !== 'all');

  const getHistoryVoiceLabels = () => {
    const labels = {};
    if (window.Sakhiya && Sakhiya.models && typeof Sakhiya.models === 'object') {
      for (const [id, info] of Object.entries(Sakhiya.models)) {
        if (id && info && info.label) labels[id] = String(info.label);
      }
    }
    if (Array.isArray(TIERS)) {
      for (const t of TIERS) {
        if (t && t.id && t.label) labels[t.id] = String(t.label);
      }
    }
    return labels;
  };

  const getFilteredHistoryItems = (items) => {
    const list = Array.isArray(items) ? items : [];
    const voiceLabels = getHistoryVoiceLabels();
    if (H && typeof H.filterTakes === 'function') {
      return H.filterTakes(list, { query: historyQuery, modelId: historyVoiceFilter, voiceLabels });
    }
    const q = String(historyQuery || '').trim().toLowerCase();
    const voice = String(historyVoiceFilter || 'all').trim();
    return list.filter(item => {
      if (!item || typeof item !== 'object') return false;
      if (voice && voice !== 'all' && String(item.modelId || '').trim() !== voice) return false;
      if (!q) return true;
      return [item.text, item.snippet, item.modelLabel, item.modelId].some(v => String(v || '').toLowerCase().includes(q));
    });
  };

  const syncHistoryVoiceOptions = (items) => {
    const voiceLabels = getHistoryVoiceLabels();
    const voices = H && typeof H.listVoices === 'function'
      ? H.listVoices(items, voiceLabels)
      : [...new Map((items || []).filter(t => t && t.modelId).map(t => [t.modelId, { modelId: t.modelId, modelLabel: t.modelLabel || t.modelId }])).values()]
          .sort((a, b) => a.modelLabel.localeCompare(b.modelLabel));
    if (historyVoiceFilter !== 'all' && !voices.some(v => v.modelId === historyVoiceFilter)) {
      historyVoiceFilter = 'all';
    }
    if (!historyVoiceFilterEl) return;
    const expected = [{ modelId: 'all', modelLabel: 'All voices' }, ...voices];
    const currentOpts = historyVoiceFilterEl.options ? [...historyVoiceFilterEl.options] : [];
    const same =
      currentOpts.length === expected.length &&
      currentOpts.every((opt, idx) => opt.value === expected[idx].modelId && opt.textContent === expected[idx].modelLabel);
    if (!same) {
      historyVoiceFilterEl.innerHTML = '';
      for (const v of expected) {
        const opt = document.createElement('option');
        opt.value = v.modelId;
        opt.textContent = v.modelLabel;
        historyVoiceFilterEl.appendChild(opt);
      }
    }
    if (historyVoiceFilterEl.value !== historyVoiceFilter) {
      historyVoiceFilterEl.value = historyVoiceFilter;
    }
  };
  refreshHistoryVoiceLabels = () => {
    if (historyItems.length) syncHistoryVoiceOptions(historyItems);
  };

  const resetHistoryFilters = (announce = true, focusSearch = false) => {
    historyQuery = '';
    historyVoiceFilter = 'all';
    if (historySearch && historySearch.value !== '') historySearch.value = '';
    if (historyVoiceFilterEl && historyVoiceFilterEl.value !== 'all') historyVoiceFilterEl.value = 'all';
    renderHistory(historyItems);
    if (focusSearch && historySearch && !historyFilters?.hidden) {
      historySearch.focus();
    }
    if (announce) {
      announceHistoryStatus('History filters cleared.');
    }
  };

  const renderHistory = (items, modeInfo) => {
    historyItems = Array.isArray(items) ? items : [];
    const validIds = new Set(historyItems.map(t => t.id));
    for (const id of [...selectedTakeIds]) {
      if (!validIds.has(id)) selectedTakeIds.delete(id);
    }
    const totalBytes = historyItems.reduce((sum, t) => sum + (Number(t.bytes) || 0), 0);
    const count = historyItems.length;

    if (historyFilters) {
      historyFilters.hidden = count === 0;
    }
    syncHistoryVoiceOptions(historyItems);
    const visibleItems = count > 0 ? getFilteredHistoryItems(historyItems) : [];
    const filtersActive = hasActiveHistoryFilters();

    if (historyCount) {
      historyCount.textContent = String(count);
      historyCount.hidden = count === 0;
    }
    if (historyUsage) {
      const sizeStr = fmtStorage(totalBytes);
      historyUsage.textContent =
        filtersActive && count > 0
          ? `${visibleItems.length} of ${count} ${count === 1 ? 'take' : 'takes'}, ${sizeStr}`
          : `${count} ${count === 1 ? 'take' : 'takes'}, ${sizeStr}`;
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

    if (!historyList) {
      syncHistoryExportUi();
      return;
    }
    historyList.innerHTML = '';
    if (!count) {
      const empty = el('p', 'history-empty', 'Finished takes show up here and stay on this device.');
      historyList.appendChild(empty);
      syncHistoryExportUi();
      return;
    }
    if (!visibleItems.length) {
      const empty = el('div', 'history-empty is-filtered');
      const msg = el('p', '', 'No takes match your search or voice filter.');
      const resetBtn = el('button', 'btn xs tonal', 'Clear filters');
      resetBtn.type = 'button';
      resetBtn.id = 'resetHistoryFilters';
      resetBtn.onclick = () => resetHistoryFilters(true, true);
      empty.append(msg, resetBtn);
      historyList.appendChild(empty);
      syncHistoryExportUi();
      return;
    }

    const fmt = selectedAudioFormat();
    const label = fmtLabel(fmt);

    for (const take of visibleItems) {
      const isPlaying = take.id === playingTakeId && historyAudio && !historyAudio.paused;
      const isSelected = selectedTakeIds.has(take.id);
      const card = el('article', 'history-item' + (isPlaying ? ' is-playing' : '') + (isSelected ? ' is-selected' : ''));
      card.dataset.id = take.id;
      const snippet = take.snippet || (H ? H.makeSnippet(take.text) : String(take.text || '').trim());
      card.dataset.snippet = snippet;

      const head = el('div', 'history-head');
      const headMain = el('label', 'history-head-main');
      const selectCheck = el('input', 'history-check');
      selectCheck.type = 'checkbox';
      selectCheck.checked = isSelected;
      selectCheck.disabled = zipExporting;
      selectCheck.setAttribute('aria-label', `Select take: ${snippet || (take.modelLabel || take.modelId)}`);
      selectCheck.onchange = () => {
        if (selectCheck.checked) selectedTakeIds.add(take.id);
        else selectedTakeIds.delete(take.id);
        card.classList.toggle('is-selected', selectCheck.checked);
        syncHistoryExportUi();
      };
      const modelEl = el('span', 'history-model');
      modelEl.textContent = take.modelLabel || take.modelId;
      headMain.append(selectCheck, modelEl);
      const meta = el('span', 'history-meta');
      const metaParts = [fmtClock(take.duration), fmtStorage(take.bytes), fmtTimestamp(take.createdAt)].filter(Boolean);
      meta.textContent = metaParts.join(', ');
      head.append(headMain, meta);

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
      const fname = takeFilename(take, fmt);
      const isEncodingTake = encodingTakeIds.has(take.id);
      dlBtn.disabled = isEncodingTake || zipExporting;
      if (isEncodingTake) {
        dlBtn.setAttribute('aria-busy', 'true');
        dlBtn.setAttribute('aria-label', `Encoding ${label} ${fname}`);
        dlBtn.title = `Encoding ${label}…`;
      } else {
        dlBtn.setAttribute('aria-label', `Download ${label} ${fname}`);
        dlBtn.title = `Download ${label} (${fname})`;
      }
      dlBtn.innerHTML = '<span class="ms i-download" aria-hidden="true"></span>';
      dlBtn.onclick = () => downloadTake(take);

      const delBtn = el('button', 'icon-btn xs');
      delBtn.type = 'button';
      delBtn.dataset.action = 'delete';
      delBtn.setAttribute('aria-label', `Delete take: ${snippet}`);
      delBtn.title = 'Delete take';
      delBtn.innerHTML = '<span class="ms i-delete" aria-hidden="true"></span>';
      delBtn.onclick = async () => {
        const deletedIndex = visibleItems.findIndex(x => x.id === take.id);
        cancelClearConfirm(false);
        if (playingTakeId === take.id) stopHistoryPlayback();
        selectedTakeIds.delete(take.id);
        encodingTakeIds.delete(take.id);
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
    syncHistoryExportUi();
  };

  if (historySearch) {
    historySearch.oninput = () => {
      historyQuery = historySearch.value;
      renderHistory(historyItems);
    };
    historySearch.addEventListener('keydown', e => {
      if (e.key === 'Escape' && historySearch.value) {
        e.preventDefault();
        e.stopPropagation();
        historySearch.value = '';
        historyQuery = '';
        renderHistory(historyItems);
        announceHistoryStatus('Search cleared.');
      }
    });
  }
  if (historyVoiceFilterEl) {
    historyVoiceFilterEl.onchange = () => {
      historyVoiceFilter = historyVoiceFilterEl.value || 'all';
      renderHistory(historyItems);
    };
  }
  if (historyExportFmt) {
    historyExportFmt.onchange = () => {
      if (exportFmt && isAudioFormat(historyExportFmt.value) && exportFmt.value !== historyExportFmt.value) {
        exportFmt.value = historyExportFmt.value;
      }
      saveExportPrefs();
      syncExportControl();
      syncHistoryExportUi();
    };
  }
  if (historyExportBitrate) {
    historyExportBitrate.onchange = () => {
      const codec = selectedAudioFormat();
      if (BITRATE_PRESETS[codec]) {
        exportPrefs.bitrates[codec] = clampCodecBitrate(codec, historyExportBitrate.value);
      }
      saveExportPrefs();
      syncExportControl();
      syncHistoryExportUi();
    };
  }
  if (historyExportNormalize) {
    historyExportNormalize.onchange = () => {
      exportPrefs.normalize = Boolean(historyExportNormalize.checked);
      saveExportPrefs();
      syncExportControl();
      syncHistoryExportUi();
    };
  }
  if (downloadHistoryZipBtn) {
    downloadHistoryZipBtn.onclick = () => downloadHistoryZip();
  }

  if (clearHistoryBtn) {
    clearHistoryBtn.onclick = () => openClearConfirm();
  }
  if (cancelClearHistoryBtn) {
    cancelClearHistoryBtn.onclick = () => cancelClearConfirm(true);
  }
  if (confirmClearHistoryBtn) {
    confirmClearHistoryBtn.onclick = async () => {
      const clearedCount = historyItems.length;
      historyGen++;
      historyQuery = '';
      historyVoiceFilter = 'all';
      if (historySearch) historySearch.value = '';
      if (historyVoiceFilterEl) historyVoiceFilterEl.value = 'all';
      selectedTakeIds.clear();
      encodingTakeIds.clear();
      historyExportNotice = '';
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

  const syncSkipButtons = () => {
    const disabled = !activePb;
    if (skipBackBtn) skipBackBtn.disabled = disabled;
    if (skipFwdBtn) skipFwdBtn.disabled = disabled;
  };
  syncSkipButtons();

  const renderPlayer = () => {
    syncSkipButtons();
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
    const currentChunkIndex = activePb.currentChunkIndex || 0;
    const sent = Math.min(total, currentChunkIndex + 1);
    let suffix;
    if (activePb.bufferingComplete || exportState === 'ready') suffix = 'Ready to save';
    else if (activePb.synthesizing) suffix = `Buffering (${activePb.bufferedChunks}/${total})…`;
    else suffix = `Buffered (${activePb.bufferedChunks}/${total})`;
    const baseMeta = total > 1 ? `Sentence ${sent} of ${total}. ${suffix}` : suffix;
    metaEl.textContent = activeTakeMeta && activeTakeMeta.isSelection ? `Selection: ${baseMeta}` : baseMeta;
    syncTranscript(activePb, currentChunkIndex);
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

  const skipPlayback = (deltaSec) => {
    if (!activePb || typeof activePb.seek !== 'function') return;
    const bufDur = activePb.bufferedDuration || activePb.duration || 0;
    const estDur = activePb.estimatedDuration || bufDur;
    const baseTime = scrubbing
      ? (Number(scrub.value) / 1000) * estDur
      : (Number(activePb.currentTime) || 0);
    const target = Math.max(0, Math.min(bufDur, baseTime + (Number(deltaSec) || 0)));
    scrubbing = false;
    activePb.seek(target);
    renderPlayer();
  };

  const setShortcutHelpOpen = (open, restoreFocus = false) => {
    if (!shortcutHelp) return;
    const next = Boolean(open);
    const wasOpen = !shortcutHelp.hidden;
    shortcutHelp.hidden = !next;
    if (shortcutHelpBtn) shortcutHelpBtn.setAttribute('aria-expanded', next ? 'true' : 'false');
    if (next && !wasOpen) {
      if (shortcutHelpClose && typeof shortcutHelpClose.focus === 'function') shortcutHelpClose.focus();
      else if (typeof shortcutHelp.focus === 'function') shortcutHelp.focus();
    } else if (!next && wasOpen && restoreFocus) {
      if (shortcutHelpBtn && typeof shortcutHelpBtn.focus === 'function') shortcutHelpBtn.focus();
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
  if (skipBackBtn) skipBackBtn.onclick = () => skipPlayback(-5);
  if (skipFwdBtn) skipFwdBtn.onclick = () => skipPlayback(5);
  if (shortcutHelpBtn) {
    shortcutHelpBtn.onclick = () => setShortcutHelpOpen(shortcutHelp ? shortcutHelp.hidden : false);
  }
  if (shortcutHelpClose) {
    shortcutHelpClose.onclick = () => setShortcutHelpOpen(false, true);
  }
  if (shortcutHelp && typeof shortcutHelp.addEventListener === 'function') {
    shortcutHelp.addEventListener('click', e => {
      if (e.target === shortcutHelp) setShortcutHelpOpen(false, true);
    });
  }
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
    exportFmt.onchange = () => {
      if (historyExportFmt && isAudioFormat(exportFmt.value) && historyExportFmt.value !== exportFmt.value) {
        historyExportFmt.value = exportFmt.value;
      }
      saveExportPrefs();
      syncExportControl();
      syncHistoryExportUi();
    };
  }
  if (exportBitrate) {
    exportBitrate.onchange = () => {
      const codec = selectedFormat();
      if (BITRATE_PRESETS[codec]) {
        exportPrefs.bitrates[codec] = clampCodecBitrate(codec, exportBitrate.value);
      }
      saveExportPrefs();
      syncExportControl();
      syncHistoryExportUi();
    };
  }
  if (exportNormalize) {
    exportNormalize.onchange = () => {
      exportPrefs.normalize = Boolean(exportNormalize.checked);
      saveExportPrefs();
      syncExportControl();
      syncHistoryExportUi();
    };
  }
  syncExportControl();
  syncHistoryExportUi();
  dl.onclick = async () => {
    const pb = activePb;
    const gen = takeGen;
    const meta = activeTakeMeta;
    const canExport = exportState === 'ready' || (exportState === 'cancelled_partial' && pb && (pb.bufferedChunks || 0) > 0);
    if (!pb || !canExport) return;
    const fmt = selectedFormat();
    const bitrate = bitrateForFormat(fmt);
    const normalize = isAudioFormat(fmt) ? Boolean(exportPrefs.normalize) : false;
    const cacheKey = exportCacheKey(fmt, bitrate, normalize);
    const modelId = meta ? meta.modelId : st.tier;
    const createdAt = meta ? meta.createdAt : Date.now();
    if (exportUrls.has(cacheKey)) {
      triggerDownload(exportUrls.get(cacheKey), buildFilename(modelId, createdAt, fmt));
      return;
    }
    if (isCaptionFormat(fmt)) {
      try {
        let res = null;
        if (typeof pb.exportCaptions === 'function') {
          res = pb.exportCaptions(fmt);
        } else if (window.Sakhiya && typeof Sakhiya.formatCaptions === 'function') {
          const captionText = Sakhiya.formatCaptions(Array.isArray(pb.segments) ? pb.segments : [], fmt);
          const mime = fmt === 'srt' ? 'application/x-subrip;charset=utf-8' : fmt === 'json' ? 'application/json;charset=utf-8' : 'text/vtt;charset=utf-8';
          res = { blob: new Blob([captionText], { type: mime }), text: captionText, format: fmt, mimeType: mime, ext: fmt };
        }
        if (res && res.blob) {
          const u = URL.createObjectURL(res.blob);
          const outKey = res.format || fmt;
          const outExt = res.ext || outKey || fmt;
          setExportUrl(outKey, u);
          triggerDownload(u, buildFilename(modelId, createdAt, outExt));
        }
      } catch (err) {
        const msg = $('#msg');
        if (msg) msg.textContent = 'Export error: ' + ((err && err.message) || err);
      }
      return;
    }
    if (fmt === 'wav' && !normalize && typeof pb.wavBlob === 'function') {
      const wb = pb.wavBlob();
      if (wb) {
        const u = URL.createObjectURL(wb);
        setExportUrl(cacheKey, u);
        triggerDownload(u, buildFilename(modelId, createdAt, 'wav'));
        return;
      }
    }
    exportState = 'encoding';
    encodingFmt = fmt;
    syncExportControl();
    try {
      const exportOpts = { normalize };
      if (bitrate > 0) exportOpts.bitrate = bitrate;
      const res = await pb.exportAudio(fmt, exportOpts);
      const u = res && res.blob ? URL.createObjectURL(res.blob) : null;
      if (gen !== takeGen || activePb !== pb) {
        if (u) URL.revokeObjectURL(u);
        return;
      }
      if (!u) return;
      const outFmt = res.format || fmt;
      const outExt = res.ext || outFmt || 'wav';
      const outKey = exportCacheKey(outFmt, outFmt === 'wav' ? 0 : bitrate, normalize);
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
    const tgt = e && e.target;
    if (tgt && typeof tgt.closest === 'function' && (tgt.closest('[data-preview]') || tgt.closest('[data-fav]') || tgt.closest('[data-reset-voice-filters]'))) return;
    cancelBackgroundSynth();
  });
  const clearBtn = $('#clearText');
  if (clearBtn) clearBtn.addEventListener('click', cancelBackgroundSynth);
  const presetsEl = $('#presets');
  if (presetsEl) presetsEl.addEventListener('click', cancelBackgroundSynth);

  const insertBreakBtn = $('#insertBreak');
  const breakMenu = $('#breakMenu');
  const breakPresets = $('#breakPresets');
  const insertSpeakerBtn = $('#insertSpeaker');
  const speakerMenu = $('#speakerMenu');
  const speakerPresets = $('#speakerPresets');
  let lastInsertedSpeaker = null;
  const stripParsedBreaks = s => typeof stripBreakTags === 'function'
    ? stripBreakTags(s)
    : String(s || '')
      .replace(/<break\s+time\s*=\s*(?:"\s*(?:\d+(?:\.\d+)?|\.\d+)\s*(?:ms|s)\s*"|'\s*(?:\d+(?:\.\d+)?|\.\d+)\s*(?:ms|s)\s*')\s*\/>/gi, '')
      .replace(/\[voice\s*:\s*[^\]]+\]/gi, '');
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
  const insertSpeakerTag = modelId => {
    if (!ta) return;
    const targetId = String(modelId || lastInsertedSpeaker || st.tier || 'sakhiya-laya').trim();
    if (!targetId) return;
    lastInsertedSpeaker = targetId;
    const tag = `[voice:${targetId}]`;
    const start = typeof ta.selectionStart === 'number' ? ta.selectionStart : ta.value.length;
    const end = typeof ta.selectionEnd === 'number' ? ta.selectionEnd : start;
    const before = ta.value.slice(0, start);
    const after = ta.value.slice(end);
    const lead = before.length > 0 && !/\n$/.test(before) ? '\n' : '';
    const trail = after.length > 0 && /^\s/.test(after) ? '' : ' ';
    const insertion = lead + tag + trail;
    ta.focus();
    if (typeof ta.setRangeText === 'function') {
      ta.setRangeText(insertion, start, end, 'end');
    } else {
      ta.value = before + insertion + after;
      const pos = start + insertion.length;
      if (typeof ta.setSelectionRange === 'function') ta.setSelectionRange(pos, pos);
    }
    ta.dispatchEvent(new Event('input'));
    if (speakerMenu) speakerMenu.open = false;
    ta.focus();
  };
  renderSpeakerPresets = () => {
    if (!speakerPresets) return;
    speakerPresets.innerHTML = '';
    const list = Array.isArray(TIERS) && TIERS.length
      ? TIERS
      : Object.keys((window.Sakhiya && Sakhiya.models) || {})
        .filter(id => !['v2b', 'micro-am2', 'nano', 'femto'].includes(id))
        .map(id => ({ id, label: Sakhiya.models[id].label || id, lang: Sakhiya.models[id].lang }));
    for (const t of list) {
      const btn = el('button', 'opt');
      btn.type = 'button';
      btn.setAttribute('role', 'menuitem');
      btn.dataset.voice = t.id;
      const metaLang = typeof langName === 'function' ? langName(t.lang) : (t.lang === 'en' ? 'English' : t.lang === 'ne-en' ? 'Nepali and English' : 'Nepali');
      btn.innerHTML = `<span>${t.label}</span><small>${metaLang}</small>`;
      speakerPresets.appendChild(btn);
    }
  };
  renderSpeakerPresets();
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
  if (insertSpeakerBtn) {
    insertSpeakerBtn.onclick = () => insertSpeakerTag(lastInsertedSpeaker || st.tier);
  }
  if (speakerPresets) {
    speakerPresets.addEventListener('click', e => {
      const btn = e.target && typeof e.target.closest === 'function' ? e.target.closest('[data-voice]') : null;
      if (!btn) return;
      insertSpeakerTag(btn.dataset.voice || st.tier);
    });
  }
  if (speakerMenu) {
    document.addEventListener('click', e => {
      if (!speakerMenu.contains(e.target)) speakerMenu.open = false;
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && speakerMenu.open) {
        speakerMenu.open = false;
        const summary = speakerMenu.querySelector('summary');
        if (summary) summary.focus();
      }
    });
  }

  if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
  document.addEventListener('keydown', e => {
    const studioEl = $('#studio');
    if (!studioEl || !studioEl.classList.contains('on')) return;
    if (e.key === 'Escape' && shortcutHelp && !shortcutHelp.hidden) {
      e.preventDefault();
      setShortcutHelpOpen(false, true);
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const active = document.activeElement;
    const target = e.target || active;
    const isEditable = (el) => {
      if (!el) return false;
      const tag = String(el.tagName || '').toUpperCase();
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
      if (el.isContentEditable) return true;
      if (typeof el.getAttribute === 'function') {
        const ce = el.getAttribute('contenteditable');
        if (ce !== null && ce !== 'false') return true;
      }
      if (typeof el.closest === 'function' && el.closest('[contenteditable]:not([contenteditable="false"])')) return true;
      return false;
    };
    if (isEditable(active) || isEditable(target)) return;
    const matchesClosest = (el, sel) => Boolean(el && typeof el.closest === 'function' && el.closest(sel));
    const inTablist = matchesClosest(active, '[role="tablist"]') || matchesClosest(target, '[role="tablist"]');
    const inSlider = matchesClosest(active, '[role="slider"]') || matchesClosest(target, '[role="slider"]');
    const isSpace = e.code === 'Space' || e.key === ' ';
    if (isSpace) {
      const inBtnOrSummary = matchesClosest(active, 'button,summary')
        || matchesClosest(target, 'button,summary')
        || ['BUTTON', 'SUMMARY'].includes(String(active?.tagName || '').toUpperCase())
        || ['BUTTON', 'SUMMARY'].includes(String(target?.tagName || '').toUpperCase());
      if (inBtnOrSummary || inTablist || inSlider) return;
      if (!activePb || !player || player.hidden) return;
      if (shortcutHelp && !shortcutHelp.hidden) return;
      e.preventDefault();
      toggleBtn.click();
      return;
    }
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      if (inTablist || inSlider) return;
      if (!activePb || !player || player.hidden) return;
      if (shortcutHelp && !shortcutHelp.hidden) return;
      e.preventDefault();
      skipPlayback(e.key === 'ArrowLeft' ? -5 : 5);
      return;
    }
    if (e.key === '?') {
      if (inTablist || inSlider) return;
      if (!shortcutHelp) return;
      e.preventDefault();
      setShortcutHelpOpen(shortcutHelp.hidden, !shortcutHelp.hidden);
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
    resetTranscript();
    activeTakeMeta = null;
    encodingFmt = null;
    exportState = 'idle';
    syncExportControl();
    if (preview) { preview.hidden = true; previewText.textContent = ''; previewText.removeAttribute('title'); }
    if (player) player.hidden = true;
    syncSkipButtons();
    const currentTier = tier();
    const activeLang = (currentTier && currentTier.lang) || 'ne';
    const rawText = isSelection ? sel.text : ($('#text')?.value || '');
    const speakText = isSelection ? (sel.speakText || sel.text) : rawText;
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
    await speak({ text: speakText, isSelection });
    if (gen !== takeGen) return;
    const pb = playback;
    if (!pb) return;
    activePb = pb;
    activeTakeMeta = { modelId: genSnap.modelId, createdAt: Date.now(), isSelection: genSnap.isSelection, lang: genSnap.lang };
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
        activeTakeMeta = { modelId: genSnap.modelId, createdAt, isSelection: genSnap.isSelection, lang: genSnap.lang };
        const wavBlob = typeof pb.wavBlob === 'function' ? pb.wavBlob() : null;
        if (wavBlob) {
          const filename = buildFilename(genSnap.modelId, createdAt, 'wav');
          const rawWavKey = exportCacheKey('wav', 0, false);
          if (!exportUrls.has(rawWavKey)) setExportUrl(rawWavKey, URL.createObjectURL(wavBlob));
          const duration = pb.bufferedDuration || pb.duration || 0;
          if (H && !genSnap.isSelection) {
            const takeVoices = [];
            const takeVoiceSeen = new Set();
            if (Array.isArray(pb.segments)) {
              for (const seg of pb.segments) {
                if (seg && seg.text && seg.text.trim() && seg.model && !takeVoiceSeen.has(seg.model)) {
                  takeVoiceSeen.add(seg.model);
                  takeVoices.push(seg.model);
                }
              }
            }
            const isMultiVoice = takeVoices.length >= 2;
            const historyModelLabel = isMultiVoice ? `Multi-voice (${takeVoices.length})` : genSnap.modelLabel;
            const snippetSource = isMultiVoice ? stripParsedBreaks(genSnap.text) : genSnap.text;
            const historyEntry = {
              blob: wavBlob,
              bytes: wavBlob.size,
              text: genSnap.text,
              snippet: H.makeSnippet(snippetSource),
              modelId: genSnap.modelId,
              modelLabel: historyModelLabel,
              lang: isMultiVoice ? 'ne-en' : genSnap.lang,
              settings: genSnap.settings,
              duration,
              createdAt,
              filename
            };
            if (isMultiVoice) historyEntry.voices = takeVoices;
            H.add(historyEntry).then(res => {
              if (Array.isArray(res.evictedIds)) {
                for (const id of res.evictedIds) {
                  if (playingTakeId === id) stopHistoryPlayback();
                  selectedTakeIds.delete(id);
                  encodingTakeIds.delete(id);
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
    const updateDevaPreview = (index, normVal) => {
      if (!preview || !previewText) return;
      if (normVal !== undefined && normVal !== null) {
        norms[index] = String(normVal).trim();
      }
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
    };
    pb.on('chunk', ({ index, total, norm, bufferingComplete }) => {
      if (gen !== takeGen || activePb !== pb) return;
      if (norm) updateDevaPreview(index, norm);
      if (bufferingComplete || index + 1 === total) {
        onBufferingFinished();
      }
      if (player && player.hidden) player.hidden = false;
      const msg = $('#msg');
      if (msg) msg.textContent = '';
      renderPlayer();
    });
    pb.on('chunkUpdated', ({ index, norm, text }) => {
      if (gen !== takeGen || activePb !== pb) return;
      clearExportUrls();
      updateDevaPreview(index, norm || text || '');
      transcriptDirty = true;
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
        resetTranscript();
        exportState = 'idle';
        syncSkipButtons();
        syncExportControl();
      }
    });
  };
})();
