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
  const scrub = $('#playerScrub'), timeEl = $('#playerTime'), metaEl = $('#playerMeta');
  const exportUrls = new Map();
  let activePb = null, rafId = 0, scrubbing = false, exportReady = false, encoding = false;

  const fmtLabel = fmt => String(fmt || 'wav').toUpperCase();
  const selectedFormat = () => (exportFmt && exportFmt.value ? exportFmt.value : 'wav').toLowerCase();
  const clearExportUrls = () => {
    for (const u of exportUrls.values()) URL.revokeObjectURL(u);
    exportUrls.clear();
  };

  // Mark Opus option if WebCodecs AudioEncoder is unavailable (still falls back to WAV if chosen).
  if (exportFmt && window.Sakhiya && typeof Sakhiya.supportedExportFormats === 'function') {
    const sup = Sakhiya.supportedExportFormats();
    const opusOpt = exportFmt.querySelector('option[value="opus"]');
    if (opusOpt && !sup.opus) opusOpt.textContent = 'Opus (WAV fallback)';
  }

  const fmtClock = sec => {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
  };
  const setScrubTracks = (playPct, bufPct) => {
    const p = Math.max(0, Math.min(100, playPct));
    const b = Math.max(p, Math.min(100, bufPct));
    scrub.style.setProperty('--pct', p.toFixed(2) + '%');
    scrub.style.setProperty('--buf', b.toFixed(2) + '%');
  };
  const stopTick = () => {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  };
  const syncGoButton = playing => {
    setBusy(false, playing ? 'Stop' : 'Speak');
    $('#go .ms').className = playing ? 'ms i-stop' : 'ms i-play_arrow';
  };
  const syncExportControl = () => {
    if (!dl || !exportSplit) return;
    if (!activePb) {
      exportSplit.hidden = true;
      dl.hidden = true;
      return;
    }
    exportSplit.hidden = false;
    dl.hidden = false;
    const fmt = selectedFormat();
    const label = fmtLabel(fmt);
    if (encoding) {
      dl.classList.add('is-buffering');
      dl.setAttribute('aria-disabled', 'true');
      if (dlLbl) dlLbl.textContent = `Encoding ${label}…`;
      return;
    }
    if (!exportReady) {
      dl.classList.add('is-buffering');
      dl.setAttribute('aria-disabled', 'true');
      dl.removeAttribute('href');
      const total = activePb.totalChunks || 0;
      const done = activePb.bufferedChunks || 0;
      if (dlLbl) dlLbl.textContent = total > 1 ? `Buffering ${done}/${total}…` : 'Buffering…';
      return;
    }
    dl.classList.remove('is-buffering');
    dl.setAttribute('aria-disabled', 'false');
    if (dlLbl) dlLbl.textContent = `Save ${label}`;
    dl.download = `sakhiya.${fmt}`;
    dl.title = `Download full audio as ${label}`;
    if (fmt === 'wav') {
      if (!exportUrls.has('wav') && typeof activePb.wavBlob === 'function') {
        exportUrls.set('wav', URL.createObjectURL(activePb.wavBlob()));
      }
      if (exportUrls.has('wav')) dl.href = exportUrls.get('wav');
    } else if (exportUrls.has(fmt)) {
      dl.href = exportUrls.get(fmt);
    } else {
      dl.removeAttribute('href');
    }
  };
  const triggerDownload = (href, filename) => {
    const a = document.createElement('a');
    a.href = href;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };
  const renderPlayer = () => {
    if (!activePb) return;
    const playing = activePb.playing;
    const bufDur = activePb.bufferedDuration || activePb.duration || 0;
    const estDur = activePb.estimatedDuration || bufDur;
    const cur = scrubbing ? (Number(scrub.value) / 1000) * estDur : activePb.currentTime;
    const playPct = estDur > 0 ? (cur / estDur) * 100 : 0;
    const bufPct = estDur > 0 ? (bufDur / estDur) * 100 : 0;
    if (!scrubbing) scrub.value = estDur > 0 ? String(Math.round((cur / estDur) * 1000)) : '0';
    setScrubTracks(playPct, bufPct);
    timeEl.textContent = `${fmtClock(cur)} / ${fmtClock(bufDur)}`;
    toggleBtn.querySelector('.ms').className = playing ? 'ms i-pause' : 'ms i-play_arrow';
    toggleBtn.setAttribute('aria-label', playing ? 'Pause' : (activePb.paused ? 'Resume' : 'Play'));
    const total = activePb.totalChunks || 1;
    const sent = Math.min(total, (activePb.currentChunkIndex || 0) + 1);
    let suffix;
    if (exportReady) suffix = 'Ready to export';
    else if (activePb.synthesizing) suffix = `Buffering (${activePb.bufferedChunks}/${total})…`;
    else suffix = `Buffered (${activePb.bufferedChunks}/${total})`;
    metaEl.textContent = total > 1 ? `Sentence ${sent} of ${total} · ${suffix}` : suffix;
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
      renderPlayer();
    }
  };

  toggleBtn.onclick = () => {
    if (!activePb) return;
    if (activePb.playing) activePb.pause();
    else if (activePb.paused) activePb.resume();
    else activePb.replay();
  };
  replayBtn.onclick = () => {
    if (activePb) activePb.replay();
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
  dl.onclick = async e => {
    if (!activePb || !exportReady || encoding) {
      e.preventDefault();
      return;
    }
    const fmt = selectedFormat();
    if (fmt === 'wav' && dl.getAttribute('href')) return; // Native instant anchor download.
    e.preventDefault();
    if (exportUrls.has(fmt)) {
      triggerDownload(exportUrls.get(fmt), `sakhiya.${fmt}`);
      return;
    }
    encoding = true;
    syncExportControl();
    try {
      const res = await activePb.exportAudio(fmt);
      const u = URL.createObjectURL(res.blob);
      const outExt = res.ext || res.format || 'wav';
      exportUrls.set(res.format || fmt, u);
      if (res.fallback) {
        const msg = $('#msg');
        if (msg) msg.textContent = `${fmtLabel(fmt)} encoding is unavailable in this browser — saved WAV instead.`;
      }
      triggerDownload(u, `sakhiya.${outExt}`);
    } catch (err) {
      const msg = $('#msg');
      if (msg) msg.textContent = 'Export error: ' + ((err && err.message) || err);
    } finally {
      encoding = false;
      syncExportControl();
    }
  };

  // Cancel any stale background synthesis when the user edits text, clears,
  // picks a preset, or switches voice models.
  const ta = $('#text');
  if (ta) ta.addEventListener('input', cancelBackgroundSynth);
  const tiersEl = $('#tiers');
  if (tiersEl) tiersEl.addEventListener('click', cancelBackgroundSynth);
  const clearBtn = $('#clearText');
  if (clearBtn) clearBtn.addEventListener('click', cancelBackgroundSynth);
  const presetsEl = $('#presets');
  if (presetsEl) presetsEl.addEventListener('click', cancelBackgroundSynth);

  go.onclick = async () => {
    // Stop silences playback immediately while letting background synthesis finish.
    if (playback && playback.playing) { stopPlayback(); return; }
    if (go.classList.contains('busy')) return;
    if (activePb) {
      if (typeof activePb.cancel === 'function') activePb.cancel();
      else activePb.stop();
      activePb = null;
      stopTick();
    }
    clearExportUrls();
    exportReady = false;
    encoding = false;
    if (exportSplit) exportSplit.hidden = true;
    dl.hidden = true;
    dl.removeAttribute('href');
    if (preview) { preview.hidden = true; previewText.textContent = ''; previewText.removeAttribute('title'); }
    if (player) player.hidden = true;
    const activeLang = (tier() && tier().lang) || 'ne';
    const rawInput = ($('#text')?.value || '').trim().replace(/\s+/g, ' ');
    if (previewLabel) previewLabel.textContent = activeLang === 'en' ? 'Normalized text' : 'Devanagari preview';
    if (previewText) previewText.lang = activeLang;
    await speak();
    const pb = playback;
    if (!pb) return;
    activePb = pb;
    syncExportControl();
    const norms = [];
    pb.on('start', () => {
      if (activePb !== pb) return;
      if (player) player.hidden = false;
      renderPlayer();
      startTick();
    });
    pb.on('chunk', ({ index, total, norm, bufferingComplete }) => {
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
      if (bufferingComplete || index + 1 === total) {
        exportReady = true;
      }
      if (player && player.hidden) player.hidden = false;
      const msg = $('#msg');
      if (msg) msg.textContent = '';
      renderPlayer();
    });
    pb.on('state', ({ state, bufferingComplete }) => {
      if (activePb !== pb) return;
      if (bufferingComplete) exportReady = true;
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
      if (activePb === pb) {
        stopTick();
        activePb = null;
        exportReady = false;
        syncExportControl();
      }
    });
  };
})();
