// NEBians News Ep.2 — Broadcast Editorial M3 Expressive layouts (real logos & real photos, zero clutter)
const SCENES = {};
const LS = sc => sc.items.filter(i => i.t === 'line');
const lineK = (sc, T) => { const L = LS(sc); let k = -1; L.forEach((l, j) => { if (l.t0 - .05 <= T) k = j; }); return k; };
const credit = key => (window.ASSETS && ASSETS[key] && ASSETS[key].credit) || '';

// ---- crisp media drawer: high-contrast studio plates for official logos, smooth Ken-Burns for real photos ----
function drawMedia(c, key, x, y, w, h, T, o = {}) {
  const im = mediaImg(key, T);
  if (!im) { box(c, x, y, w, h, o.r ?? 28, BR.cont); return false; }
  const a = ASSETS[key] || {}, u = o.u ?? 0, p = o.p || window.CUR_P || PALX;
  c.save(); rr(c, x, y, w, h, o.r ?? 28); c.clip(); c.globalAlpha *= o.a ?? 1;
  if (a.logo) {
    // Clean pure-white studio plate so both transparent SVGs and white-bg brand avatars blend seamlessly
    c.fillStyle = '#FFFFFF';
    c.fillRect(x, y, w, h);
    // Subtle top tonal accent bar
    c.fillStyle = C(p.pri, 0.85);
    c.fillRect(x, y, w, 6);
    const iw = im.naturalWidth || im.width, ih = im.naturalHeight || im.height;
    const zLogo = 1.0 + 0.03 * Math.sin(clamp(u) * Math.PI * .5);
    const s = Math.min((w * .72) / iw, (h * .56) / ih) * zLogo;
    c.drawImage(im, x + (w - iw * s) / 2, y + (h - ih * s) / 2 + 3, iw * s, ih * s);
  } else {
    const z = 1.04 + .06 * clamp(u), px = Math.sin(u * 1.4 + (a.seed || 0)) * .45, py = Math.cos(u * 1.1 + (a.seed || 0)) * .30;
    cover(c, im, x, y, w, h, { z, px, py });
  }
  c.restore(); return true;
}

// ---- top broadcast header bar ----
function chromeBar(c, p, sc, a = 1) {
  c.save(); c.globalAlpha *= a;
  c.fillStyle = C(p.surf, .80); c.fillRect(0, 0, W, 86);
  c.fillStyle = C(p.line, .55); c.fillRect(0, 85, W, 1.5);
  // NEB mark + title
  box(c, 64, 16, 54, 54, 16, p.cont, p.line, 1.5);
  const L = IMG.neb; if (L) c.drawImage(L, 73, 25, 36, 36);
  txt(c, 'NEBians News', 134, 53, { sz: 27, w: 700, col: p.ink });
  const nx = 134 + tw(c, 'NEBians News', 27, 700) + 18;
  box(c, nx, 25, 196, 36, 18, p.priC, null);
  txt(c, 'EP 02 · 4 DEC 2026', nx + 98, 49, { sz: 16, w: 700, col: p.onPriC, al: 'center', ls: .8 });

  // Right side story chips when in story/numbers scene
  if (sc && sc.kind === 'story') {
    let rx = W - 64;
    if (sc.dates) {
      const dw = chip(c, 0, -200, sc.dates, { sz: 17, h: 38, pad: 16, icon: 'cal', a: 0 });
      rx -= dw; chip(c, rx, 24, sc.dates, { h: 38, sz: 17, pad: 16, stroke: p.line, ink: p.mute, icon: 'cal' }); rx -= 12;
    }
    const tw0 = chip(c, 0, -200, sc.tag, { sz: 17, h: 38, pad: 16, icon: sc.icon || 'spark', a: 0 });
    rx -= tw0; chip(c, rx, 24, sc.tag, { h: 38, sz: 17, pad: 16, fill: p.priC, ink: p.onPriC, icon: sc.icon || 'spark' }); rx -= 12;
    const stLbl = 'STORY ' + String(sc.no).padStart(2, '0') + ' / ' + String(sc.total).padStart(2, '0');
    const sw0 = chip(c, 0, -200, stLbl, { sz: 17, h: 38, pad: 16, ls: .8, a: 0 });
    rx -= sw0; chip(c, rx, 24, stLbl, { h: 38, sz: 17, pad: 16, fill: p.pri, ink: p.onPri, ls: .8 });
  } else if (sc && sc.kind === 'numbers') {
    const lbl = 'THE WEEK IN NUMBERS';
    const w0 = chip(c, 0, -200, lbl, { sz: 17, h: 38, pad: 18, icon: 'trend', a: 0 });
    chip(c, W - 64 - w0, 24, lbl, { h: 38, sz: 17, pad: 18, fill: p.pri, ink: p.onPri, icon: 'trend', ls: 1 });
  }
  c.restore();
}

// ------------------------------------------------------------------ hello
SCENES.hello = (c, t, sc, T, p) => {
  bg(c, T, { p }); chromeBar(c, p, sc, sp(t, .0, .5));
  const L = LS(sc), amp = ampAt(T), ent = sp(t, -.1, .85);
  // Left anchor spotlight card
  const lx = 64, ly = 122, lw = 760, lh = 758;
  box(c, lx, ly, lw, lh, 32, C(p.surf, .88), C(p.line, .8), 1.5);
  const cx = lx + lw / 2, cy = ly + 258, R = 158;
  // Soft concentric halo behind Sakhiya
  c.save();
  c.strokeStyle = C(p.pri, .22); c.lineWidth = 2; c.beginPath(); c.arc(cx, cy, R * 1.48 * ent, 0, TAU); c.stroke();
  c.strokeStyle = C(p.sec, .16); c.lineWidth = 1.5; c.beginPath(); c.arc(cx, cy, R * 1.72 * ent, 0, TAU); c.stroke();
  c.restore();
  avatar(c, cx, cy, R * ent + amp * 8, T, amp, { p, ring: p.pri, ring2: p.sec, body: p.pri, ink: p.onPri, cheek: p.ter });

  chip(c, lx + 48, ly + 496, 'WEEKLY RECAP · SAT 28 NOV – FRI 4 DEC', { fill: p.priC, ink: p.onPriC, h: 40, sz: 17, pad: 18, ls: .8, a: sp(t, .2, .5), icon: 'news' });
  kinetic(c, "Namaste, I'm Sakhiya", lx + 48, ly + 602, t - .15, { sz: 54, w: 700, col: p.ink, maxW: lw - 96 });
  txt(c, 'AI, Chips, Security, Space & Nepal Briefing', lx + 48, ly + 654, { sz: 25, w: 500, col: p.mute, a: clamp(sp(t, .45, .6)) });
  // Live voice waveform strip inside anchor card
  wave(c, T, lx + 48, lx + lw - 48, ly + 712, 34, p.pri, { col2: p.sec, minH: 4, bw: 10, gap: .38, taper: true, a: .9 });

  // Right 2x2 showcase of the 4 lead entities/logos
  const tiles = sc.tiles || [], t0 = .4, t1 = Math.max(4, (L[L.length - 1]?.d || 6) * .85), n = tiles.length;
  const pos = [[856, 122, 488, 366], [1368, 122, 488, 366], [856, 514, 488, 366], [1368, 514, 488, 366]];
  tiles.slice(0, 4).forEach((k, i) => {
    const a0 = t0 + (t1 - t0) * (i / Math.max(1, n)) * .7, e = sp(t, a0, .75); if (e <= .01) return;
    const [x, y, w, h] = pos[i], m = pick(k); if (!m) return;
    c.save(); c.globalAlpha *= clamp(e * 1.6);
    c.translate(x + w / 2, y + h / 2); c.scale(.9 + .1 * e, .9 + .1 * e); c.translate(-(x + w / 2), -(y + h / 2));
    drawMedia(c, m, x, y, w, h, T, { r: 28, u: (t - a0) / 8, p });
    box(c, x, y, w, h, 28, null, C(p.line, .9), 1.5);
    const lab = sc.tileLabels && sc.tileLabels[i];
    if (lab) {
      c.save(); rr(c, x, y, w, h, 28); c.clip();
      const g = c.createLinearGradient(0, y + h - 105, 0, y + h);
      g.addColorStop(0, 'rgba(9,12,18,0)'); g.addColorStop(1, 'rgba(9,12,18,0.86)');
      c.fillStyle = g; c.fillRect(x, y + h - 105, w, 105); c.restore();
      txt(c, lab, x + 24, y + h - 24, { sz: 24, w: 700, col: [248, 250, 252] });
    }
    c.restore();
  });
};

// ------------------------------------------------------------------ story (alternating editorial left/right + clean showcase stage)
SCENES.story = (c, t, sc, T, p) => {
  bg(c, T, { p }); chromeBar(c, p, sc, sp(t, .0, .45));
  const b = .18, L = LS(sc), k = Math.max(0, lineK(sc, T)), n = L.length;
  const flip = (sc.no % 2 === 0);
  const edX = flip ? 1056 : 64, edW = 800;
  const mdX = flip ? 64 : 896, mdW = 960, mdY = 118, mdH = 736;

  // ---- Editorial column ----
  const sz = wrap(c, sc.h, 54, 700, edW).length > 2 ? 46 : 52;
  const hd = kinetic(c, sc.h, edX, 174, t - b, { sz, w: 700, maxW: edW, col: p.ink, lh: sz * 1.15 });
  const na = sp(t, b + .3, .5), nl = wrap(c, sc.hn, 29, 500, edW);
  nl.forEach((s, i) => txt(c, s, edX, hd.last + 48 + i * 40 + (1 - na) * 14, { sz: 29, w: 500, col: p.sec, a: clamp(na) }));
  const yAfterSub = hd.last + 48 + (nl.length - 1) * 40;

  // Active key-stat spotlight card (placed cleanly inside editorial column, NOT blocking media!)
  const l = L[k] || L[0];
  let yTrack = yAfterSub + 34;
  if (l && l.big) {
    const e2 = sp(T, l.t0 - .05, .5);
    const ch = 84;
    c.save(); c.globalAlpha *= clamp(e2 * 1.5);
    box(c, edX, yTrack, edW, ch, 22, p.priC, C(p.pri, .55), 1.5);
    box(c, edX + 14, yTrack + 16, 8, ch - 32, 4, p.pri, null);
    const f = fitText(c, l.big, edW - 220, 38, 700, 26);
    txt(c, f.lines[0], edX + 38, yTrack + 52, { sz: f.sz, w: 700, col: p.onPriC });
    txt(c, 'KEY HIGHLIGHT', edX + edW - 26, yTrack + 48, { sz: 15, w: 700, col: p.pri, al: 'right', ls: 1.4 });
    c.restore();
    yTrack += ch + 22;
  }

  // Sleek vertical beat tracker
  const availH = 838 - yTrack;
  const rh = Math.min(62, Math.max(46, availH / Math.max(n, 1)));
  L.forEach((pt, j) => {
    const e = sp(t, pt.t0 - sc.t0 - .05, .55); if (e <= .001) return;
    const act = j === k ? 1 : 0, yy = yTrack + j * rh + (1 - e) * 14, hh = rh - 8;
    c.save(); c.globalAlpha *= clamp(e * 1.4);
    box(c, edX, yy, edW, hh, 16, act ? C(p.high, .95) : C(p.surf, .6), act ? C(p.pri, .7) : null, 1.5);
    const dotX = edX + 26, dotY = yy + hh / 2;
    c.fillStyle = C(act ? p.pri : (j < k ? p.sec : p.dim));
    c.beginPath(); c.arc(dotX, dotY, act ? 10 : 7, 0, TAU); c.fill();
    txt(c, pt.label || '', edX + 52, yy + hh / 2 + 8, { sz: 23, w: act ? 700 : 500, col: act ? p.ink : p.mute });
    c.restore();
  });

  if (sc.src) txt(c, 'Sources: ' + sc.src, edX, 882, { sz: 19, w: 500, col: p.dim, a: clamp(sp(t, b + .6, .5)) });

  // ---- Clean Showcase Media Frame ----
  const ent = sp(t, b, .75);
  c.save(); c.globalAlpha *= clamp(ent * 1.5);
  c.translate(mdX + mdW / 2, mdY + mdH / 2); c.scale(.95 + .05 * ent, .95 + .05 * ent); c.translate(-(mdX + mdW / 2), -(mdY + mdH / 2));
  box(c, mdX, mdY, mdW, mdH, 28, p.surf, C(p.line, .9), 2);
  const prev = k > 0 ? pick(L[k - 1].media) : null;
  const cur = pick(l.media) || pick(sc.media);
  const tL = T - l.t0, xf = k > 0 ? ss(T, l.t0 - .22, .45) : 1;
  if (prev && prev !== cur && xf < 1) drawMedia(c, prev, mdX, mdY, mdW, mdH, T, { r: 28, u: (T - L[k - 1].t0) / 8, p });
  drawMedia(c, cur, mdX, mdY, mdW, mdH, T, { r: 28, u: tL / 8, a: prev && prev !== cur ? xf : 1, p });

  // Clean subtle credit badge at bottom-right inside frame
  const cr = credit(cur || '');
  if (cr) {
    const s = cr.length > 62 ? cr.slice(0, 60) + '…' : cr, cw = tw(c, s, 17, 500) + 28;
    box(c, mdX + mdW - cw - 18, mdY + mdH - 50, cw, 34, 17, 'rgba(11,13,18,0.78)', C(p.line, .5), 1);
    txt(c, s, mdX + mdW - cw - 4, mdY + mdH - 27, { sz: 17, w: 500, col: [226, 232, 240] });
  }
  c.restore();

  // Episode progress bar at very bottom
  const fr = clamp(sc.no / sc.total);
  box(c, 64, 1066, W - 128, 5, 2.5, p.high, null);
  box(c, 64, 1066, (W - 128) * fr, 5, 2.5, p.pri, null);
};

// ------------------------------------------------------------------ numbers of the week
SCENES.numbers = (c, t, sc, T, p) => {
  bg(c, T, { p }); chromeBar(c, p, sc, sp(t, .0, .45));
  kinetic(c, sc.h, 64, 178, t - .15, { sz: 54, w: 700, maxW: 1500, col: p.ink });
  const L = LS(sc), stats = [];
  L.forEach(l => (l.stats || []).forEach((s, i) => stats.push(Object.assign({ at: l.t0 + (l.d / 3.2) * i - sc.t0 }, s))));
  const cols = 3, tw_ = 576, th = 290, gx = 32, gy = 28, x0 = 64, y0 = 236;
  stats.forEach((s, i) => {
    const e = sp(t, s.at, .65); if (e <= .01) return;
    const cx = x0 + (i % cols) * (tw_ + gx), cy = y0 + Math.floor(i / cols) * (th + gy);
    const act = clamp(1 - Math.abs(t - (s.at + 1.4)) / 2.2);
    c.save(); c.globalAlpha *= clamp(e * 1.5);
    c.translate(cx + tw_ / 2, cy + th / 2); c.scale(.9 + .1 * e, .9 + .1 * e); c.translate(-(cx + tw_ / 2), -(cy + th / 2));
    box(c, cx, cy, tw_, th, 28, mixc(p.surf, p.priC, act * .75), act > .2 ? p.pri : p.line, act > .2 ? 2 : 1.5);
    box(c, cx + 32, cy + 32, 54, 6, 3, mixc(p.line, p.pri, act), null);
    const f = fitText(c, s.n, tw_ - 64, 84, 700, 48);
    txt(c, f.lines[0], cx + 32, cy + 148, { sz: f.sz, w: 700, col: mixc(p.ink, p.onPriC, act * .5) });
    txt(c, s.l, cx + 32, cy + 214, { sz: 27, w: 600, col: p.ink });
    txt(c, s.s || '', cx + 32, cy + 252, { sz: 20, w: 500, col: p.mute });
    c.restore();
  });
  box(c, 64, 1066, W - 128, 5, 2.5, p.high, null);
  box(c, 64, 1066, W - 128, 5, 2.5, p.pri, null);
};

// ------------------------------------------------------------------ outro
SCENES.outro = (c, t, sc, T, p) => {
  bg(c, T, { p }); chromeBar(c, p, sc, 1);
  const amp = ampAt(T), ent = sp(t, 0, .8), cx = 420, cy = 480, R = 190;
  c.save();
  c.strokeStyle = C(p.pri, .22); c.lineWidth = 2; c.beginPath(); c.arc(cx, cy, R * 1.48 * ent, 0, TAU); c.stroke();
  c.restore();
  avatar(c, cx, cy, R * ent + amp * 9, T, amp, { p, ring: p.pri, ring2: p.sec, body: p.pri, ink: p.onPri, cheek: p.ter });

  kinetic(c, 'See you next Friday', 780, 260, t - .15, { sz: 78, w: 700, maxW: 1050, col: p.ink });
  chip(c, 780, 326, 'EPISODE 03 · FRIDAY 11 DEC 2026', { fill: p.pri, ink: p.onPri, h: 52, sz: 22, pad: 22, ls: 1, icon: 'cal', a: sp(t, .4, .5) });
  txt(c, 'Tech · AI · Security · Space · Nepal & Education — every Friday', 780, 424, { sz: 27, w: 500, col: p.mute, a: clamp(sp(t, .6, .5)) });

  const cr = (window.TL && TL.credits) || [], a = sp(t, .8, .6);
  if (cr.length) {
    box(c, 780, 476, 1076, 396, 24, C(p.surf, .85), C(p.line, .7), 1.5);
    txt(c, 'MEDIA & LOGO CREDITS', 814, 518, { sz: 18, w: 700, col: p.pri, a, ls: 1.8 });
    let yy = 556;
    for (const s of cr) {
      for (const ln of wrap(c, s, 18, 500, 1000).slice(0, 4)) {
        if (yy > 844) break;
        txt(c, ln, 814, yy, { sz: 18, w: 500, col: p.mute, a }); yy += 26;
      }
      yy += 6;
    }
  }
};
