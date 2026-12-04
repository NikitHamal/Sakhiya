// Sakhiya Studio — Material 3 Expressive tonal palette tokens (clean light editorial M3X + dark cosmic accent)
// Poppins for all visuals + Noto Sans Devanagari reserved strictly for bilingual bottom subtitles.
const BR = {
  bg: [243, 246, 253], surf: [236, 240, 250], cont: [226, 232, 246], high: [212, 221, 241], line: [188, 199, 224],
  ink: [20, 26, 40], mute: [76, 86, 108], dim: [112, 122, 144],
  pri: [0, 75, 212], priC: [214, 227, 255], onPri: [255, 255, 255], onPriC: [12, 32, 82],
  sec: [32, 118, 112], secC: [206, 238, 235], onSec: [255, 255, 255], onSecC: [12, 54, 52],
  ter: [164, 92, 24], terC: [252, 226, 198], onTer: [255, 255, 255], onTerC: [68, 36, 8],
  blue: [0, 75, 212], hot: [0, 75, 212]
};

if (MONO) {
  const g = a => { const v = Math.round(0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2]); return [v, v, v]; };
  for (const k in BR) BR[k] = g(BR[k]);
  BR.pri = [36, 36, 36]; BR.blue = BR.hot = BR.pri; BR.onPri = [255, 255, 255];
}

function tonal(h = 220, dark = false) {
  return palette(h, dark);
}

const PALX = tonal(226, false);
