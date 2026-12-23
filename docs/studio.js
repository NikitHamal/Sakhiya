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
  let url, activePb = null, rafId = 0, scrubbing = false, wavReady = false;

  const fmtClock = sec => {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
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
    const dur = activePb.duration || 0;
    const target = (Number(scrub.value) / 1000) * dur;
    scrubbing = false;
    activePb.seek(target);
    renderPlayer();
  };

  dl.onclick = null;
  dl.download = 'sakhiya.wav';
  dl.title = 'Download the last complete preview';
  go.onclick = async () => {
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
    const activeLang = (tier() && tier().lang) || 'ne';
    const rawInput = ($('#text')?.value || '').trim().replace(/\s+/g, ' ');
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
      dl.hidden = !wavReady;
      if (player) player.hidden = false;
      renderPlayer();
      startTick();
    });
    pb.on('chunk', ({ index, total, norm, buffer }) => {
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
        url = URL.createObjectURL(Sakhiya.wavFromParts(parts, count, buffer.sampleRate));
        dl.href = url;
        dl.hidden = false;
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