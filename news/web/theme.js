// Sakhiya Studio — Material 3 Expressive brand & tonal palette tokens (shared across every episode, video, and film).
// Dark studio cinema canvas (#0B0D12 base), crisp white/tonal type, signature electric blue (#004BD4) + full M3 tonal roles (pri, sec, ter).
// Poppins + Noto Sans Devanagari only. Zero drop shadows, zero CSS gradients, zero emojis.
const BR = {
  bg: [11, 13, 18], surf: [17, 20, 28], cont: [23, 27, 37], high: [33, 38, 51], line: [45, 52, 69],
  ink: [243, 245, 249], mute: [154, 163, 181], dim: [98, 106, 124],
  pri: [0, 75, 212], priC: [14, 42, 108], onPri: [255, 255, 255], onPriC: [222, 235, 255],
  sec: [78, 205, 196], secC: [18, 62, 66], onSec: [8, 30, 32], onSecC: [208, 248, 244],
  ter: [255, 178, 102], terC: [82, 46, 16], onTer: [36, 18, 4], onTerC: [255, 232, 208],
  blue: [0, 75, 212], hot: [0, 75, 212]
};

if (MONO) { // monochrome edition: every brand token collapses to neutral grey (hsl() already drops saturation)
  const g = a => { const v = Math.round(0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2]); return [v, v, v]; };
  for (const k in BR) BR[k] = g(BR[k]);
  BR.pri = [236, 236, 236]; BR.blue = BR.hot = BR.pri; BR.onPri = [12, 12, 12];
}

function tonal(h = 220) {
  const s2 = (h + 42) % 360, t3 = (h + 148) % 360;
  return {
    dark: true, hue: h,
    bg: mixc([11, 13, 18], hsl(h, 38, 8), 0.45),
    surf: mixc([17, 20, 28], hsl(h, 34, 13), 0.65),
    cont: mixc([23, 27, 37], hsl(h, 32, 18), 0.72),
    high: mixc([33, 38, 51], hsl(h, 30, 24), 0.75),
    line: mixc([45, 52, 69], hsl(h, 24, 33), 0.72),
    ink: hsl(h, 24, 96),
    mute: hsl(h, 16, 74),
    dim: hsl(h, 12, 52),
    pri: hsl(h, 88, 72),
    onPri: hsl(h, 82, 12),
    priC: hsl(h, 58, 26),
    onPriC: hsl(h, 92, 92),
    sec: hsl(s2, 74, 74),
    onSec: hsl(s2, 78, 12),
    secC: hsl(s2, 48, 24),
    onSecC: hsl(s2, 88, 91),
    ter: hsl(t3, 82, 74),
    onTer: hsl(t3, 80, 13),
    terC: hsl(t3, 52, 24),
    onTerC: hsl(t3, 90, 91),
    blue: [0, 75, 212]
  };
}

const PALX = tonal(220);
