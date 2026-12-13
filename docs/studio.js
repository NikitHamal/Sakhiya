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
  let url;
  dl.onclick = null;
  dl.download = 'sakhiya.wav';
  dl.title = 'Download the last complete preview';
  go.onclick = async () => {
    // Stop must work even after the user has emptied the text area.
    if (playback) { stopPlayback(); return; }
    if (go.classList.contains('busy')) return;
    if (url) URL.revokeObjectURL(url);
    dl.hidden = true;
    dl.removeAttribute('href');
    await speak();
    const pb = playback;
    if (!pb) return;
    // Encode each scheduled buffer once. Blob parts retain PCM16, not live
    // Web Audio nodes, and include the exact pauses heard in the preview.
    const parts = [];
    let count = 0;
    pb.on('start', () => { dl.hidden = true; });
    pb.on('chunk', ({ index, total, buffer }) => {
      const pcm = buffer.getChannelData(0);
      parts.push(Sakhiya.wavBlob(pcm, buffer.sampleRate).slice(44));
      count += pcm.length;
      if (index + 1 === total) {
        url = URL.createObjectURL(Sakhiya.wavFromParts(parts, count, buffer.sampleRate));
        dl.href = url;
        dl.hidden = false;
      }
    });
  };
})();