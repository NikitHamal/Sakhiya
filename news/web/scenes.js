// NEBians News Ep.2 — Clean Material 3 Expressive layouts (Ep.1 craft + real logos & real photos, Poppins only on visual canvas)
const SCENES = {};
const credit = key => (window.ASSETS && ASSETS[key] && ASSETS[key].credit) || '';

// ---- clean media drawer: studio white M3 plate for logos, smooth Ken-Burns for real photos ----
function drawMedia(c, key, x, y, w, h, T, o = {}) {
  const im = mediaImg(key, T);
  const p = o.p || window.CUR_P || PALX;
  if (!im) { box(c, x, y, w, h, o.r ?? 40, p.cont); return false; }
  const a = ASSETS[key] || {}, u = o.u ?? 0;
  c.save(); rr(c, x, y, w, h, o.r ?? 40); c.clip(); c.globalAlpha *= o.a ?? 1;
  if (a.logo || key === 'ph_ntc') {
    c.fillStyle = key === 'ph_ntc' ? '#043A78' : (key === 'logo_tesla' ? '#000000' : '#FFFFFF'); c.fillRect(x, y, w, h);
    const iw = im.naturalWidth || im.width, ih = im.naturalHeight || im.height;
    const zLogo = 1.0 + 0.025 * Math.sin(clamp(u) * Math.PI * .5);
    const padF = key === 'logo_tesla' ? .86 : .74;
    const s = Math.min((w * padF) / iw, (h * (key === 'logo_tesla' ? .82 : .64)) / ih) * zLogo;
    c.drawImage(im, x + (w - iw * s) / 2, y + (h - ih * s) / 2, iw * s, ih * s);
  } else {
    const faceY = (key === 'ph_balen' || key === 'ph_jensen') ? 0.88 : Math.cos(u * 1.1 + (a.seed || 0)) * .28;
    const z = 1.04 + .05 * clamp(u), px = Math.sin(u * 1.4 + (a.seed || 0)) * .35, py = faceY;
    cover(c, im, x, y, w, h, { z, px, py });
  }
  c.restore(); return true;
}

// ------------------------------------------------------------------ hello (Ep.1 iconic hero + Sakhiya + 4 floating entity medallions)
SCENES.hello = (c, t, sc, T, p) => {
  bg(c, T, { p });
  const cx = 1380, cy = 426, R = 210, ent = sp(t, .45, .9), L = LS(sc);
  for (let i = 0; i < 3; i++) {
    const q = P(t, .55 + i * .32, 2.5);
    if (q > 0 && q < 1) shapeLine(c, p.pri, 5 * (1 - q) + 1, cx, cy, R + eio(q) * 480, 'cookie12', 'circle', q, T * .28 + i);
  }

  nebLogo(c, 120, 108, 136, T, sp(t, .05, .7));
  kinetic(c, 'NEBians', 120, 424, t - .15, { sz: 168, w: 700, maxW: 900, col: p.ink, st: .07 });
  kinetic(c, 'News', 120, 586, t - .35, { sz: 168, w: 700, maxW: 900, col: p.pri, st: .07 });

  const a1 = sp(t, .65, .6), a2 = sp(t, .8, .6);
  let x = 124;
  x += chip(c, x, 666, 'EPISODE 2', { h: 54, sz: 23, fill: p.pri, ink: p.onPri, a: a1, s: .84 + .16 * a1, ls: 1.4 }) + 14;
  chip(c, x, 666, 'WEEKLY RECAP', { h: 54, sz: 23, stroke: p.line, ink: p.mute, icon: 'cal', a: a2, s: .84 + .16 * a2 });
  txt(c, 'Friday, 4 Dec 2026  ·  AI, Chips, Space & Nepal', 124, 782, { sz: 27, w: 500, col: p.mute, a: clamp(sp(t, .95, .6)) });

  // Sakhiya pulsing in the center of the right M3 stage
  c.save(); c.translate(cx, cy); c.scale(ent, ent); c.translate(-cx, -cy);
  avatar(c, cx, cy, R, T, ampAt(T), { p, ring: p.priC, cheek: p.ter });
  c.restore();

  // Four clean floating squircle topic medallions around Sakhiya
  const tiles = sc.tiles || [], medPos = [[1000, 146], [1624, 146], [1000, 558], [1624, 558]], ms = 132;
  tiles.slice(0, 4).forEach((k, i) => {
    const e = sp(t, .55 + i * .35, .75); if (e <= .01) return;
    const m = pick(k); if (!m) return;
    const [mx, my] = medPos[i], bob = Math.sin(T * 1.4 + i * 1.5) * 6;
    c.save(); c.globalAlpha *= clamp(e * 1.5);
    c.translate(mx + ms / 2, my + ms / 2 + bob); c.scale(.82 + .18 * e, .82 + .18 * e); c.translate(-(mx + ms / 2), -(my + ms / 2));
    drawMedia(c, m, mx, my, ms, ms, T, { r: 34, u: (t - .55) / 6, p });
    box(c, mx, my, ms, ms, 34, null, C(p.line, .95), 2);
    c.restore();
  });

  // Animated episode badge below Sakhiya
  swap(sc, t, (l, al, dy) => {
    const f = fitText(c, l.big, 480, 50, 700, 32), w = tw(c, f.lines[0], f.sz, 700) + 72, y = cy + R + 58 + dy;
    box(c, cx - w / 2, y, w, 78, 39, C(p.priC, al), null);
    txt(c, f.lines[0], cx, y + 39 + f.sz * .35, { sz: f.sz, w: 700, col: p.onPriC, al: 'center', a: al });
  });
};

// ------------------------------------------------------------------ story (Ep.1 exact editorial left + M3-framed photo/logo stage right)
SCENES.story = (c, t, sc, T, p) => {
  bg(c, T, { p });
  const b = .22, L = LS(sc), k = Math.max(0, lineK(sc, T)), n = L.length;

  // Header M3 chips
  let hx = 120; const hy = 136;
  const s1 = sp(t, b, .5), s2 = sp(t, b + .08, .5), s3 = sp(t, b + .16, .5);
  hx += chip(c, hx, hy, 'STORY ' + String(sc.no).padStart(2, '0'), { h: 48, sz: 21, fill: p.pri, ink: p.onPri, a: s1, s: .82 + .18 * s1, ls: 1 }) + 12;
  hx += chip(c, hx, hy, sc.tag, { h: 48, sz: 21, fill: p.priC, ink: p.onPriC, icon: sc.icon || 'spark', a: s2, s: .82 + .18 * s2 }) + 12;
  if (sc.dates) chip(c, hx, hy, sc.dates, { h: 48, sz: 21, stroke: p.line, ink: p.mute, icon: 'cal', a: s3, s: .82 + .18 * s3 });

  // Clean English Poppins headline + subhead (ZERO Nepali outside subtitles!)
  const edW = 790;
  const sz = wrap(c, sc.h, 64, 700, edW).length > 3 ? 52 : (wrap(c, sc.h, 64, 700, edW).length > 2 ? 56 : 64);
  const hd = kinetic(c, sc.h, 120, 266, t - b - .08, { sz, w: 700, maxW: edW, col: p.ink, lh: sz * 1.13 });
  const sub = sc.sub || sc.src || '';
  const sa = sp(t, b + .35, .55), sl = wrap(c, sub, 27, 500, edW);
  sl.forEach((s, i) => txt(c, s, 120, hd.last + 48 + i * 38 + (1 - sa) * 16, { sz: 27, w: 500, col: p.mute, a: clamp(sa) }));
  const yAfterSub = hd.last + 48 + Math.max(0, sl.length - 1) * 38;

  // Ep.1 Tonal Pill Recap Rail (no cramped box-inside-box highlight card!)
  const ry = Math.max(yAfterSub + 46, 512);
  L.forEach((pt, j) => {
    const e = sp(t, pt.t0 - sc.t0 + .05, .6); if (e <= .001) return;
    const act = j === k ? 1 : 0, yy = ry + j * 68 + (1 - e) * 26, rw = 768;
    c.save(); c.globalAlpha *= clamp(e * 1.4);
    box(c, 120, yy, rw, 58, 29, act ? p.priC : p.cont, null);
    shape(c, act ? p.pri : p.high, 152, yy + 29, 19, SHAPES6[j % 6], 'circle', 0, T * .35 * act);
    if (j < k) icon(c, 'check', 152, yy + 29, 21, p.pri, 2.7);
    else txt(c, String(j + 1), 152, yy + 37, { sz: 21, w: 700, col: act ? p.onPri : p.ink, al: 'center' });
    txt(c, pt.label || '', 188, yy + 37, { sz: 25, w: act ? 700 : 500, col: act ? p.onPriC : p.mute });
    c.restore();
  });

  if (sc.src) txt(c, 'Sources: ' + sc.src, 120, 888, { sz: 19, w: 500, col: p.dim, a: clamp(sp(t, b + .55, .5)) });

  // Right visual stage: Ep.1 morphing backdrop shapes + generous M3 squircle photo/logo frame + floating swap pill
  const mdX = 972, mdY = 148, mdW = 828, mdH = 588, cx = mdX + mdW / 2, cy = mdY + mdH / 2;
  const ent = sp(t, b, .8), A = STAGE[(k + 5) % 6], B = STAGE[k % 6], m = k ? ss(t, L[k].t0 - sc.t0, .75) : 1;

  c.save(); c.globalAlpha *= clamp(ent * 1.5);
  // Subtle morphing M3 tonal geometric accents anchoring the showcase
  shape(c, p.secC, mdX + mdW - 36, mdY + 48, 126 * ent, B, A, 1 - m, -T * .16 + 1);
  shape(c, p.priC, mdX + 34, mdY + mdH - 34, 114 * ent, B, A, 1 - m, T * .2);
  for (let i = 0; i < 3; i++) {
    const a = T * (.34 - i * .07) + i * 2.1;
    shape(c, [p.pri, p.ter, p.sec][i], cx + Math.cos(a) * (mdW * .54), cy + Math.sin(a) * (mdH * .56), [22, 15, 10][i] * ent, ['circle', 'cookie9', 'flower'][i], 'circle', 0, T);
  }

  // Main M3 squircle photo / logo stage
  c.save();
  c.translate(cx, cy); c.scale(.92 + .08 * ent, .92 + .08 * ent); c.translate(-cx, -cy);
  const l = L[k] || L[0];
  const prev = k > 0 ? pick(L[k - 1].media) : null;
  const cur = pick(l.media) || pick(sc.media);
  const partner = Array.isArray(l.media) ? l.media.slice(1).find(k2 => hasMedia(k2) && k2 !== cur) : null;
  const tL = T - l.t0, xf = k > 0 ? ss(T, l.t0 - .22, .45) : 1;

  box(c, mdX, mdY, mdW, mdH, 44, p.surf, null);
  if (prev && prev !== cur && xf < 1) drawMedia(c, prev, mdX, mdY, mdW, mdH, T, { r: 44, u: (T - L[k - 1].t0) / 8, p });
  drawMedia(c, cur, mdX, mdY, mdW, mdH, T, { r: 44, u: tL / 8, a: prev && prev !== cur ? xf : 1, p });
  box(c, mdX, mdY, mdW, mdH, 44, null, C(p.line, .9), 2);

  // Clean docked partner logo badge when photo/primary pairs with a secondary company/entity
  if (partner) {
    const bs = 104, bx = mdX + mdW - bs - 22, by = mdY + 22;
    drawMedia(c, partner, bx, by, bs, bs, T, { r: 28, u: tL / 8, p });
    box(c, bx, by, bs, bs, 28, null, C(p.line, .95), 2);
  }
  c.restore(); c.restore();

  // Ep.1 spring-swapping key stat pill + subtle photo credit beneath the showcase stage
  swap(sc, t, (ln, a, dy) => {
    const lab = ln.big || ln.label || '';
    const f = 32, pw = Math.min(mdW - 40, tw(c, lab, f, 700) + 64), py = mdY + mdH + 34 + dy * .45;
    box(c, cx - pw / 2, py, pw, 62, 31, C(p.pri, a), null);
    txt(c, lab, cx, py + 42, { sz: f, w: 700, col: p.onPri, al: 'center', a });
  });
  const cr = credit(cur || '');
  if (cr) {
    const s = cr.length > 68 ? cr.slice(0, 66) + '…' : cr;
    txt(c, s, cx, mdY + mdH + 124, { sz: 17, w: 500, col: p.dim, al: 'center', a: clamp(ent * .9) });
  }
};

// ------------------------------------------------------------------ numbers (Ep.1 exact SC.fast 3x2 M3E tonal cards)
SCENES.numbers = (c, t, sc, T, p) => {
  bg(c, T, { p });
  const b = .25, L = LS(sc);
  let hx = 120;
  hx += chip(c, hx, 136, 'QUICK ROUNDUP', { h: 48, sz: 21, fill: p.pri, ink: p.onPri, a: sp(t, b, .5), s: .84 + .16 * sp(t, b, .5), ls: 1 }) + 12;
  chip(c, hx, 136, 'SAT 28 NOV - FRI 4 DEC', { h: 48, sz: 21, stroke: p.line, ink: p.mute, icon: 'cal', a: sp(t, b + .1, .5) });

  kinetic(c, 'The week in six numbers', 120, 266, t - b - .08, { sz: 74, w: 700, maxW: 1500, col: p.ink });
  txt(c, 'Key metrics across AI, space, markets & Nepal', 124, 326, { sz: 28, w: 500, col: p.mute, a: clamp(sp(t, b + .35, .55)) });

  const stats = [];
  L.forEach(l => (l.stats || []).forEach((s, i) => stats.push(Object.assign({ at: l.t0 + (l.d / 3.2) * i - sc.t0, span: l.d / 3.0 }, s))));
  const cw = 540, ch = 224, gx = 30, gy = 28, x0 = 120, y0 = 376;
  stats.forEach((s, i) => {
    const e = sp(t, s.at - .1, .65); if (e <= .005) return;
    const rawAct = clamp(1 - Math.abs(t - (s.at + s.span * .5)) / (s.span * .65));
    const act = eo3(P(rawAct, .15, .65));
    const hot = act >= .45;
    const cxp = x0 + (i % 3) * (cw + gx), cyp = y0 + Math.floor(i / 3) * (ch + gy) + (1 - e) * 44, sc_ = 1 + .022 * act;
    c.save(); c.globalAlpha *= clamp(e * 1.4);
    c.translate(cxp + cw / 2, cyp + ch / 2); c.scale(sc_, sc_); c.translate(-(cxp + cw / 2), -(cyp + ch / 2));
    box(c, cxp, cyp, cw, ch, 40, hot ? p.pri : mixc(p.cont, p.priC, act), act > .1 ? C(p.pri, .45 + .55 * act) : null, 2);
    shape(c, hot ? C(p.onPri, .22) : p.priC, cxp + 66, cyp + 74, 34, SHAPES6[i % 6], SHAPES6[(i + 1) % 6], act, T * .3 + i);
    txt(c, String(i + 1), cxp + 66, cyp + 86, { sz: 30, w: 700, col: hot ? p.onPri : p.onPriC, al: 'center' });
    const f = fitText(c, s.n, cw - 150, 56, 700, 34);
    txt(c, f.lines.join(' '), cxp + 122, cyp + 92, { sz: Math.min(f.sz, 56), w: 700, col: hot ? p.onPri : p.ink });
    txt(c, s.l, cxp + 44, cyp + 158, { sz: 25, w: 600, col: hot ? p.onPri : p.ink });
    txt(c, s.s, cxp + 44, cyp + 194, { sz: 19, w: 500, col: hot ? C(p.onPri, .88) : p.mute });
    c.restore();
  });
};

// ------------------------------------------------------------------ outro (Ep.1 iconic closing)
SCENES.outro = (c, t, sc, T, p) => {
  bg(c, T, { p });
  const cx = 1390, cy = 444, R = 240, ent = sp(t, .25, .9), b = .2;
  nebLogo(c, 120, 108, 124, T, sp(t, .05, .7));
  kinetic(c, 'See you', 120, 394, t - b, { sz: 154, w: 700, maxW: 960, col: p.ink });
  kinetic(c, 'next Friday', 120, 554, t - b - .22, { sz: 154, w: 700, maxW: 1020, col: p.pri });

  const a = sp(t, .75, .6); let x = 124;
  x += chip(c, x, 644, 'FRI 11 DEC 2026', { h: 54, sz: 23, fill: p.pri, ink: p.onPri, icon: 'cal', a, s: .84 + .16 * a, ls: 1 }) + 14;
  chip(c, x, 644, 'TECH · AI · SPACE · NEPAL', { h: 54, sz: 23, stroke: p.line, ink: p.mute, a: sp(t, .88, .6), s: .84 + .16 * sp(t, .88, .6), ls: 1 });
  txt(c, 'NEBians News  ·  Weekly Recap  ·  Episode 2', 124, 762, { sz: 27, w: 500, col: p.mute, a: clamp(sp(t, 1.05, .6)) });

  c.save(); c.translate(cx, cy); c.scale(ent, ent); c.translate(-cx, -cy);
  avatar(c, cx, cy, R, T, ampAt(T), { p, ring: p.priC, cheek: p.ter }); c.restore();

  swap(sc, t, (l, al, dy) => {
    const msg = 'See you next week', f = fitText(c, msg, 520, 46, 700, 32), w = tw(c, f.lines[0], f.sz, 700) + 72, y = cy + R + 58 + dy;
    box(c, cx - w / 2, y, w, 78, 39, C(p.priC, al), null);
    txt(c, f.lines[0], cx, y + 39 + f.sz * .35, { sz: f.sz, w: 700, col: p.onPriC, al: 'center', a: al });
  });
};
