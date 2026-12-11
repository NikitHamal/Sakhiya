import assert from 'node:assert/strict';
import { Transliterator, JOIN_DEFAULT } from '../docs/translit/tlm.js';

/** Reference baseline: Sakhiya uncached full-document _ctx() before sentence-scoped caching */
async function baselineCtx(t, segs, ranked) {
  const P = t.P, V = t.cx.vocab;
  for (const i of [...ranked.keys()].sort((a, b) => a - b)) {
    const cands = ranked.get(i);
    if (cands.length < 2 || ['ma', 'k', 'baba', 'paani', 'sir'].includes(segs[i].src.toLowerCase()) || t.JOIN.has(cands[0][0])) continue;
    { const dl = t.direct.get(segs[i].src.toLowerCase()); if (dl && t.definitive.has(segs[i].src.toLowerCase()) && cands[0][0] === dl[0]) continue; }
    const top = cands[0][1], cs = cands.filter(([c, s]) => top - s <= P.ctx_margin && !t.JOIN.has(c)).slice(0, 5);
    if (cs.length < 2) continue;
    const clone = segs.map((g) => ({ ...g, alts: g.alts ? [...g.alts] : g.alts }));
    t._agree(clone); const { res, where, head } = t._join(clone, true), k = where.get(i);
    if (head.get(k) !== i) continue;
    const own = clone[i].out, suffix = res[k].out.startsWith(own) ? res[k].out.slice(own.length) : '';
    const { ids, sid, pos } = t._ctxSeq(res);
    if (!pos.has(k)) continue;
    const p = pos.get(k), win = [];
    for (let o = -5; o <= 5; o++) { const q = p + o; win.push(o === 0 ? 2 : (q >= 0 && q < ids.length && sid[q] === sid[p] ? ids[q] : 0)); }
    const cid = cs.map(([c]) => (V.has(c + suffix) ? V.get(c + suffix) : 1)), known = cid.map((x, j) => (x !== 1 ? j : -1)).filter((j) => j >= 0);
    if (!known.length) continue;
    const lg = await t.cx.score(win, cid), mx = Math.max(...known.map((j) => lg[j])), z = mx + Math.log(known.reduce((a, j) => a + Math.exp(lg[j] - mx), 0));
    const lp = cid.map((x, j) => (x !== 1 ? lg[j] - z : null)), floor = Math.max(...lp.filter((x) => x !== null)) - P.ctx_unk;
    const sc = cs.map(([, s], j) => s + P.ctx_beta * (lp[j] !== null ? lp[j] : floor));
    let b = 0; for (let j = 1; j < cs.length; j++) if (sc[j] > sc[b]) b = j;
    const g = segs[i]; g.out = cs[b][0]; g.alts = [g.out, ...cands.map((x) => x[0]).filter((a) => a !== g.out)]; g.low = !t.lex.ne.freq.has(g.out);
  }
}

function makeHarness(scoreFn) {
  const words = [
    '<pad>', '<unk>', '<mask>', '<bos>', '<num>', '<lat>',
    '।', '?', '!', ',', ';', ':',
    'म', 'मा', 'घर', 'घार', 'घरमा', 'जान्छु', 'जान्छ', 'राम्रो', 'राम्रा',
    'मान्छे', 'मन्छे', 'किताब', 'किताबहरू', 'पढ्छु', 'पढ्छ', 'पढ्छौं', 'पढ्छौ',
    'हामी', 'तिमी', 'र', 'बाबा', 'बुबा', 'खाना', 'खान', 'पर', 'पारा', 'पारामा',
    'पनि', 'पानी', 'यहाँ', 'छ', 'छैन', 'कि', 'की', 'भन्यो', 'भने',
    'शिक्षक', 'पठाउँछ', 'पढाउँछ', 'आज', 'धेरै', 'खुसी', 'खुशी', 'छु', 'बजार', 'बजारमा',
  ];
  const vocab = new Map(words.map((w, idx) => [w, idx]));
  const freq = new Map(words.map((w) => [w, 100]));
  const t = Object.create(Transliterator.prototype);
  t.P = { ctx_margin: 3.0, ctx_unk: 2.0, ctx_beta: 1.0 };
  t.JOIN = new Set(JOIN_DEFAULT);
  t.direct = new Map();
  t.definitive = new Set();
  t.lex = { ne: { freq } };
  const calls = [];
  t.cx = {
    vocab,
    async score(win, cid) {
      calls.push({ win: [...win], cid: [...cid] });
      return scoreFn(win, cid);
    },
  };
  return { t, calls };
}

function makeSegs(tokens) {
  const segs = [];
  const ranked = new Map();
  for (const tok of tokens) {
    if (typeof tok === 'string') {
      segs.push({ src: tok, out: tok, word: false });
    } else {
      const [src, cands] = tok;
      const idx = segs.length;
      const out = cands[0][0];
      segs.push({ src, out, word: true, alts: cands.map((c) => c[0]), low: false });
      ranked.set(idx, cands);
    }
  }
  return { segs, ranked };
}

function cloneSegs(segs) {
  return segs.map((g) => (g.alts ? { ...g, alts: [...g.alts] } : { ...g }));
}

function cloneRanked(ranked) {
  return new Map([...ranked.entries()].map(([k, v]) => [k, v.map((c) => [...c])]));
}

function deterministicScore(win, cid) {
  const ctxHash = win.reduce((acc, v, idx) => acc + v * (idx + 1), 0);
  return cid.map((id, idx) => (((ctxHash + id * 7 + idx * 13) % 19) - 9) * 0.6);
}

async function assertDifferential(name, tokens) {
  const { segs: sBase, ranked: rBase } = makeSegs(tokens);
  const sOpt = cloneSegs(sBase);
  const rOpt = cloneRanked(rBase);

  const hBase = makeHarness(deterministicScore);
  const hOpt = makeHarness(deterministicScore);

  await baselineCtx(hBase.t, sBase, rBase);
  await hOpt.t._ctx(sOpt, rOpt);

  assert.deepEqual(hOpt.calls, hBase.calls, `${name}: cx.score() calls diverged`);
  assert.deepEqual(sOpt, sBase, `${name}: segs after _ctx() diverged`);

  hBase.t._agree(sBase);
  hOpt.t._agree(sOpt);
  assert.deepEqual(hOpt.t._join(sOpt, false).res, hBase.t._join(sBase, false).res, `${name}: final joined output diverged`);
}

await assertDifferential('multi-sentence + agreement rules', [
  ['ma', [['मा', 0], ['म', -0.2]]], ' ',
  ['ghar', [['घर', 0], ['घार', -0.3]]], ' ',
  ['ma', [['म', 0], ['मा', -0.2]]], ' ',
  ['ramro', [['राम्रो', 0], ['राम्रा', -0.3]]], ' ',
  ['kitab', [['किताब', 0], ['किताबहरू', -0.3]]], ' ',
  ['padhchhu', [['पढ्छु', 0], ['पढ्छ', -0.4]]], '।', ' ',
  ['hami', [['हामी', 0]]], ' ',
  ['khana', [['खाना', 0], ['खान', -0.2]]], ' ',
  ['jana', [['जान्छु', 0], ['पढ्छौ', -0.3]]], '?', ' ',
  ['timi', [['तिमी', 0]]], ' ',
  ['ra', [['र', 0]]], ' ',
  ['baba', [['बाबा', 0], ['बुबा', -0.2]]], ' ',
  ['yaha', [['यहाँ', 0]]], ' ',
  ['pani', [['पनि', 0], ['पानी', -0.2]]], ' ',
  ['chha', [['छ', 0], ['छैन', -0.3]]], '!', ' ',
  ['shikshak', [['शिक्षक', 0]]], ' ',
  ['pathaunu', [['पठाउँछ', 0], ['पढाउँछ', -0.4]]], ' ',
  ['bhanyo', [['भन्यो', 0]]], ' ',
  ['ki', [['की', 0], ['कि', -0.2]]], ' ',
  ['para', [['पर', 0], ['पारा', -0.2]]], ' ',
  ['ma', [['म', 0], ['मा', -0.2]]], '।',
]);

await assertDifferential('newline lookahead and join interactions', [
  ['ma', [['मा', 0], ['म', -0.2]]], ' ',
  ['ghar', [['घर', 0], ['घार', -0.3]]], '\n',
  ['ma', [['म', 0], ['मा', -0.2]]], ' ',
  ['khana', [['खाना', 0], ['खान', -0.2]]], '\n',
  ['jana', [['जान्छु', 0], ['जान्छ', -0.3]]], ' ',
  ['para', [['पर', 0], ['पारा', -0.2]]], '\n',
  ['ma', [['म', 0], ['मा', -0.2]]], ' ',
  ['yaha', [['यहाँ', 0]]], '\n',
  ['pani', [['पनि', 0], ['पानी', -0.2]]], '\n',
  ['chha', [['छ', 0], ['छैन', -0.3]]], '।', '\n',
  ['ki', [['की', 0], ['कि', -0.2]]], ' ',
  ['ma', [['मा', 0], ['म', -0.2]]], ' ',
  ['khusi', [['खुसी', 0], ['खुशी', -0.3]]], ' ',
  ['chhu', [['छु', 0], ['छ', -0.3]]],
]);

await assertDifferential('punctuation-free paragraph', [
  ['ma', [['मा', 0], ['म', -0.2]]], ' ',
  ['ghar', [['घर', 0], ['घार', -0.3]]], ' ',
  ['ramro', [['राम्रो', 0], ['राम्रा', -0.3]]], ' ',
  ['kitab', [['किताब', 0], ['किताबहरू', -0.3]]], ' ',
  ['padhchhu', [['पढ्छु', 0], ['पढ्छ', -0.3]]],
]);

{
  const { t } = makeHarness((_win, cid) => cid.map((_, idx) => (idx === 1 ? 5.0 : 0.0)));
  const origAgree = t._agree.bind(t);
  let agreeCalls = 0, agreeSegsScanned = 0;
  t._agree = (s) => { agreeCalls++; agreeSegsScanned += s.length; return origAgree(s); };

  const sentWords = [
    ['ma', [['म', 0]]],
    ['ghar', [['घर', 0], ['घार', -0.3]]],
    ['ramro', [['राम्रो', 0], ['राम्रा', -0.3]]],
    ['manchhe', [['मान्छे', 0], ['मन्छे', -0.3]]],
    ['kitab', [['किताब', 0], ['किताबहरू', -0.3]]],
    ['padhchhu', [['पढ्छु', 0], ['पढ्छ', -0.3]]],
    ['aaja', [['आज', 0], ['धेरै', -0.3]]],
    ['khusi', [['खुसी', 0], ['खुशी', -0.3]]],
    ['chhu', [['छु', 0], ['छ', -0.3]]],
    ['bajar', [['बजार', 0], ['बजारमा', -0.3]]],
  ];
  const tokens = [];
  for (let s = 0; s < 100; s++) {
    for (let j = 0; j < 10; j++) {
      if (j > 0) tokens.push(' ');
      tokens.push(sentWords[j]);
    }
    tokens.push('।');
    if (s < 99) tokens.push(' ');
  }
  const { segs, ranked } = makeSegs(tokens);
  await t._ctx(segs, ranked);

  assert.ok(agreeCalls > 0, 'Expected _agree() to be called');
  assert.ok(
    agreeSegsScanned < 50_000,
    `Regression: _agree() scanned ${agreeSegsScanned} segments on 1,000 words (expected < 50,000, O(N*L))`
  );
  console.log(`PASS Sakhiya: differential tests + scaling regression (1000 words: ${agreeCalls} _agree calls, ${agreeSegsScanned} segs scanned)`);
}
