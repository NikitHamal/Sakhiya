// NEBians News engine v2 — deterministic frames + REAL MEDIA (stills, lazily-loaded video frame sequences).
// render(T) is synchronous; `await prefetch(T)` must be called first (the renderer does) so every frame needed at T is decoded.
const WIPE_SHAPES = ['cookie12', 'flower', 'sunny', 'clover', 'burst', 'cookie9', 'pebble', 'penta'], ORIGIN = [[.5, .5], [.3, .62], [.72, .4], [.5, .55]], WD = .88;
const vstart = (sc, i) => i === 0 || sc.cut ? sc.t0 : sc.t0 - Math.min(.5, sc.pre ?? .5);
const _palCache = {};
function palOf(sc) { const h = sc.hue ?? 220; return _palCache[h] || (_palCache[h] = tonal(h)); }
function drawScene(c, i, T) { const sc = TL.scenes[i], p = palOf(sc); window.CUR_P = p; c.save(); SCENES[sc.kind](c, T - sc.t0, sc, T, p); c.restore(); }
function sceneAt(T) { const S = TL.scenes; let i = 0; for (let k = 0; k < S.length; k++) if (T >= vstart(S[k], k)) i = k; return i; }

// ---------- media: stills in IMG, video frame sequences in VID (lazy, LRU) ----------
const VID = {}, FRC = new Map(); window.VID = VID;
const pad5 = n => String(n).padStart(5, '0');
function vidIndex(key, T) { const v = VID[key], n = v.n, per = 2 * (n - 1); if (n < 2) return 0; const f = Math.floor(T * v.fps) % per; return f < n ? f : per - f; } // ping-pong: no loop jump
function loadFrame(key, i) {
  const id = key + '#' + i; if (FRC.has(id)) return FRC.get(id).p;
  const im = new Image(); im.src = VID[key].seq.replace('%05d', pad5(i + 1)); const p = im.decode().catch(() => {}); FRC.set(id, { im, p });
  if (FRC.size > 420) { let k = 0; for (const key2 of FRC.keys()) { FRC.delete(key2); if (++k > 120) break; } } return p;
}
const hasMedia = k => !!(k && (IMG[k] || VID[k]));
const pick = m => { if (!m) return null; const a = Array.isArray(m) ? m : [m]; return a.find(hasMedia) || null; };
function mediaImg(key, T) { if (!key) return null; if (VID[key]) { const e = FRC.get(key + '#' + vidIndex(key, T)); return e && e.im.complete ? e.im : null; } return IMG[key]; }
function keysAt(sc, T) {
  const ks = new Set(); const ls = sc.items.filter(i => i.t === 'line'); let k = -1; ls.forEach((it, j) => { if (it.t0 - .3 <= T) k = j; });
  for (let j = Math.max(0, k - 1); j <= Math.min(ls.length - 1, k + 1); j++) { const m = pick(ls[j].media); if (m) ks.add(m); }
  (sc.tiles || []).forEach(m => { const q = pick(m); if (q) ks.add(q); }); return [...ks];
}
window.prefetch = async T => {
  const i = sceneAt(T), jobs = []; const S = TL.scenes; const seen = [i]; if (i > 0) seen.push(i - 1); if (i + 1 < S.length) seen.push(i + 1);
  for (const si of seen) for (const k of keysAt(S[si], T)) if (VID[k]) jobs.push(loadFrame(k, vidIndex(k, T)));
  await Promise.all(jobs);
};

window.render = T => {
  const c = window.ctx, S = TL.scenes; const i = sceneAt(T);
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H); const sc = S[i], dt = T - vstart(sc, i), p = palOf(sc);
  if (i > 0 && !sc.cut && dt < WD) {
    drawScene(c, i - 1, T); const q = eio(dt / WD), o = ORIGIN[i % 4], sh = WIPE_SHAPES[i % WIPE_SHAPES.length];
    c.save(); shapePath(c, W * o[0], H * o[1], 60 + q * 1900, sh, 'circle', 0, q * 1.3); c.clip(); drawScene(c, i, T); c.restore();
    shapeLine(c, mixc(p.pri, p.ter, q), 14 * (1 - q), W * o[0], H * o[1], 60 + q * 1900, sh, 'circle', 0, q * 1.3);
  } else drawScene(c, i, T);
  window.CUR_P = p;
  if (window.CHROME) window.CHROME(c, T, i, sc, p); if (!sc.nosub) caption(c, T);
  const fo = P(T, TL.total - 1.2, TL.total - .1); if (fo > 0) { c.fillStyle = C(BR.bg, fo); c.fillRect(0, 0, W, H); } return i;
};
