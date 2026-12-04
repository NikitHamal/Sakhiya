// Sakhiya Studio — shared parts: crisp broadcast visuals, waveform, auto-fit bilingual captions, avatar, chips
Object.assign(ICON, {
  cloud: 'M7 18a4 4 0 0 1-.5-8 5.5 5.5 0 0 1 10.6-1A4.5 4.5 0 0 1 17 18z', server: 'M4 4h16v6H4z M4 14h16v6H4z M8 7h.01 M8 17h.01',
  dollar: 'M12 3v18 M16 7.5c0-1.7-1.8-3-4-3s-4 1.3-4 3 1.8 2.8 4 3.5 4 1.8 4 3.5-1.8 3-4 3-4-1.3-4-3', music: 'M9 18V5l11-2v13 M9 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0z M20 16a3 3 0 1 1-6 0 3 3 0 0 1 6 0z',
  photo: 'M3 5h18v14H3z M3 16l5-5 4 4 3-3 6 6 M15 9h.01', film: 'M4 4h16v16H4z M4 9h16 M4 15h16 M8 4v16 M16 4v16',
  wifi: 'M2 9c6-5 14-5 20 0 M5 12.5c4-3.5 10-3.5 14 0 M8.5 16c2-1.6 5-1.6 7 0 M12 19.5h.01', signal: 'M4 20v-4 M9 20v-8 M14 20v-12 M19 20V4',
  plane: 'M21 16v-2l-8-5V3.5a1.5 1.5 0 0 0-3 0V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5z', eye: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
  code: 'M8 7l-5 5 5 5 M16 7l5 5-5 5 M14 4l-4 16', book: 'M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z M4 21V5', bolt: 'M13 2L4 14h7l-1 8 9-12h-7z', arrow: 'M5 12h14 M13 6l6 6-6 6',
  lock: 'M6 11h12v9H6z M8 11V8a4 4 0 0 1 8 0v3', mail: 'M3 6h18v12H3z M3 7l9 6 9-6'
});
for (const k in ICON) if (!ICP[k]) ICP[k] = new Path2D(ICON[k]);
const IMG = {}; window.IMG = IMG;
const lerpc = (a, b, t) => mixc(a, b, t);
const dimmer = (c, a, col = BR.bg) => { c.fillStyle = C(col, a); c.fillRect(0, 0, W, H); };

function cover(c, im, x, y, w, h, o = {}) {
  if (!im) return;
  const iw = im.width || im.naturalWidth, ih = im.height || im.naturalHeight;
  const s = Math.max(w / iw, h / ih) * (o.z || 1), dw = iw * s, dh = ih * s;
  c.save();
  if (o.r) { rr(c, x, y, w, h, o.r); c.clip(); } else { c.beginPath(); c.rect(x, y, w, h); c.clip(); }
  c.globalAlpha *= o.a ?? 1;
  c.drawImage(im, x + (w - dw) / 2 + (o.px || 0) * (dw - w) / 2, y + (h - dh) / 2 + (o.py || 0) * (dh - h) / 2, dw, dh);
  if (o.dim) { c.fillStyle = C(o.dimCol || BR.bg, o.dim); c.fillRect(x, y, w, h); }
  c.restore();
}

// ---- subtle studio background: clean tonal depth, NO jarring cartoon shapes ----
function bg(c, T, o = {}) {
  const p = o.p || window.CUR_P || PALX, a = o.a ?? 1;
  c.fillStyle = C(p.bg); c.fillRect(0, 0, W, H);
  // Subtle broadcast studio ambient glows (soft radial gradients, zero distraction)
  const g1 = c.createRadialGradient(1620, 180, 20, 1620, 180, 760);
  g1.addColorStop(0, C(p.priC, 0.42 * a)); g1.addColorStop(1, C(p.bg, 0));
  c.fillStyle = g1; c.fillRect(0, 0, W, H);
  const g2 = c.createRadialGradient(260, 920, 20, 260, 920, 680);
  g2.addColorStop(0, C(p.secC, 0.30 * a)); g2.addColorStop(1, C(p.bg, 0));
  c.fillStyle = g2; c.fillRect(0, 0, W, H);
}

// ---- REAL waveform ----
function peakAt(T) { const a = TL.peaks, i = Math.round(T * TL.pk_hz); return i >= 0 && i < a.length ? a[i] / 255 : 0; }
function wave(c, T, x0, x1, yc, hmax, col, o = {}) {
  const win = o.win || 1.6, n = o.n || Math.floor((x1 - x0) / (o.bw || 12)), bw = (x1 - x0) / n, gap = o.gap ?? .4, a = o.a ?? 1, K = TL.peaks, hz = TL.pk_hz;
  const c2 = o.col2 || null, c3 = o.col3 || null;
  for (let i = 0; i < n; i++) {
    const u = (i + .5) / n, t = T - win / 2 + win * u, k0 = Math.round((t - .5 * win / n) * hz), k1 = Math.max(k0, Math.round((t + .5 * win / n) * hz)); let v = 0;
    for (let k = k0; k <= k1; k++) if (K[k] > v) v = K[k];
    v /= 255; const env = o.taper ? Math.pow(Math.sin(Math.PI * u), .6) : 1, hh = Math.max(o.minH ?? 4, v * hmax * env * (o.gain || 1));
    let barCol = col;
    if (c2 && c3) barCol = u < .5 ? mixc(c2, col, u * 2) : mixc(col, c3, (u - .5) * 2);
    else if (c2) barCol = mixc(col, c2, clamp(v * 1.25));
    c.fillStyle = C(barCol, a);
    rr(c, x0 + i * bw + bw * gap / 2, yc - hh / 2, bw * (1 - gap), hh, Math.min(bw * (1 - gap) / 2, hh / 2)); c.fill();
  }
}
const ampAt = T => { let m = 0; for (let k = -2; k <= 2; k++) m = Math.max(m, peakAt(T + k / 120)); return clamp(m * 1.1); };
let _LINES = null; const lines = () => _LINES || (_LINES = TL.scenes.flatMap((s, si) => s.items.filter(i => i.t === 'line').map(i => Object.assign({ si }, i))));
const itemOf = (sc, id) => sc.items.find(i => i.id === id || i.key === id);

function avatar(c, x, y, R, T, amp, o = {}) {
  const p = o.p || window.CUR_P || PALX;
  c.save(); c.translate(x, y + Math.sin(T * 1.3) * R * .02); c.rotate(Math.sin(T * .7) * .04);
  if (o.ring) {
    const n = 48, r1 = R * 1.14;
    for (let i = 0; i < n; i++) {
      const ang = i / n * TAU - Math.PI / 2, waveV = clamp(peakAt(T - 0.35 + (i / n) * 0.7) * 1.15), len = R * .04 + waveV * R * .26;
      c.beginPath(); c.moveTo(Math.cos(ang) * r1, Math.sin(ang) * r1); c.lineTo(Math.cos(ang) * (r1 + len), Math.sin(ang) * (r1 + len));
      c.strokeStyle = C(i % 2 ? (o.ring2 || p.sec) : o.ring, .42 + .52 * waveV); c.lineWidth = Math.max(2, R * .034); c.lineCap = 'round'; c.stroke();
    }
  }
  shape(c, o.body || p.pri, 0, 0, R, 'cookie12', 'cookie9', .5 + .5 * Math.sin(T * .8), T * .12);
  const ink = o.ink || p.onPri, bl = (T % 3.6) > 3.48 ? .12 : 1; c.fillStyle = C(ink);
  for (const s of [-1, 1]) { c.beginPath(); c.ellipse(s * R * .27, -R * .08, R * .075, R * .12 * bl, 0, 0, TAU); c.fill(); }
  c.fillStyle = C(o.cheek || p.ter, .55);
  for (const s of [-1, 1]) { c.beginPath(); c.arc(s * R * .44, R * .13, R * .072, 0, TAU); c.fill(); }
  c.fillStyle = C(ink);
  c.beginPath(); c.ellipse(0, R * .24, R * (.15 + .06 * amp), R * (.035 + .17 * amp), 0, 0, TAU); c.fill(); c.restore();
}

function chip(c, x, y, label, o = {}) {
  const p = o.p || window.CUR_P || PALX;
  const h = o.h || 46, sz = o.sz || 21, pad = o.pad || 20, iw = o.icon ? h * .48 + 10 : 0;
  const w = tw(c, label, sz, o.w || 600) + (o.ls || 0) * label.length + pad * 2 + iw, a = o.a ?? 1, s = o.s ?? 1;
  if (a <= .01) return w;
  c.save(); c.globalAlpha *= a; c.translate(x + w / 2, y + h / 2); c.scale(s, s); c.translate(-(x + w / 2), -(y + h / 2));
  box(c, x, y, w, h, h / 2, o.fill, o.stroke, 1.5);
  if (o.icon) icon(c, o.icon, x + pad + h * .24, y + h / 2, h * .46, o.ink || p.ink, 2);
  txt(c, label, x + pad + iw, y + h / 2 + sz * .35, { sz, w: o.w || 600, col: o.ink || p.ink, ls: o.ls || 0 });
  c.restore(); return w;
}

// ---- auto-fitted bilingual caption dock (zero overflow, crisp typography) ----
const _pg = {};
function splitClause(s, maxLen = 78) {
  if (s.length <= maxLen) return [s];
  const m = s.length / 2; let best = -1;
  for (let i = 0; i < s.length; i++) if (s[i] === ',' || s[i] === ' ') {
    const sc = Math.abs(i - m) - (s[i] === ',' ? 18 : 0);
    if (best < 0 || sc < Math.abs(best - m) - (s[best] === ',' ? 18 : 0)) best = i;
  }
  return best > 10 ? [s.slice(0, best + 1).trim(), s.slice(best + 1).trim()] : [s];
}
function pagesOf(l) {
  if (_pg[l.id]) return _pg[l.id];
  const ns = l.ne.split(/(?<=[।?!])\s*/).filter(Boolean), es = l.en.split(/(?<=[.!?])\s+/).filter(Boolean);
  const ne = [], en = [], cuts = [];
  const cs = l.cuts && l.cuts.length === ns.length ? l.cuts : ns.map((_, i) => (i + 1) / ns.length); let prev = 0;
  ns.forEach((s, i) => {
    const ps = splitClause(s), es_i = es.length === ns.length ? es[i] : l.en;
    const eps = ps.length > 1 ? splitClause(es_i, 92) : [es_i];
    const tot = ps.reduce((a, q) => a + q.length + 1, 0); let cum = 0;
    ps.forEach((q, pi) => {
      cum += q.length + 1; ne.push(q);
      en.push(eps.length === ps.length ? eps[pi] : es_i);
      cuts.push(prev + (cs[i] - prev) * cum / tot);
    });
    prev = cs[i];
  });
  return _pg[l.id] = { ne, en, cuts };
}

function fitLineSz(c, s, maxW, maxSz, w, minSz) {
  let sz = maxSz;
  while (sz > minSz && tw(c, s, sz, w) > maxW) sz -= 1;
  return sz;
}

function caption(c, T) {
  const L = lines(); let k = -1; for (let i = 0; i < L.length; i++) if (T >= L[i].t0 - .08) k = i;
  if (k < 0) return; const l = L[k]; if (T > l.t0 + l.d + .4 || TL.scenes[l.si].nosub) return;
  const p = window.CUR_P || PALX;
  const nx = L[k + 1], pe = L[k - 1];
  const inn = pe && l.t0 - (pe.t0 + pe.d) < 1 ? 1 : eo3(P(T, l.t0 - .08, l.t0 + .18));
  const out = nx && nx.t0 - (l.t0 + l.d) < 1 ? 1 : 1 - eo3(P(T, l.t0 + l.d + .1, l.t0 + l.d + .4));
  const a = inn * out; if (a <= .01) return;

  const pg = pagesOf(l), fr = clamp((T - l.t0) / l.d);
  let j = pg.cuts.findIndex(x => fr < x); if (j < 0) j = pg.ne.length - 1;
  const ne = pg.ne[j], en = pg.en[Math.min(j, pg.en.length - 1)];

  const maxBoxW = 1660, padR = 44, leftPad = 104;
  const maxTextW = maxBoxW - leftPad - padR;
  const szNe = fitLineSz(c, ne, maxTextW, 33, 600, 24);
  const szEn = fitLineSz(c, en, maxTextW, 22, 500, 17);
  const w = Math.min(maxBoxW, Math.max(620, Math.max(tw(c, ne, szNe, 600), tw(c, en, szEn, 500)) + leftPad + padR));
  const h = 102, x0 = W / 2 - w / 2, y0 = 922, lift = (1 - a) * 12;

  c.save(); c.globalAlpha *= a;
  box(c, x0, y0 + lift, w, h, 26, C(p.surf, .96), C(p.line, .95), 1.5);
  avatar(c, x0 + 54, y0 + lift + h / 2, 28, T, ampAt(T), { p, body: p.pri, ink: p.onPri, cheek: p.ter });
  const tx = x0 + leftPad + (w - leftPad - padR) / 2;
  txt(c, ne, tx, y0 + lift + 43, { sz: szNe, w: 600, col: p.ink, al: 'center' });
  txt(c, en, tx, y0 + lift + 78, { sz: szEn, w: 500, col: p.sec, al: 'center' });
  c.restore();
}
