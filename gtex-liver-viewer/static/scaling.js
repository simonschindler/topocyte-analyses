// Value-encoded field layers (gtex-liver-topo-gnn/field_layers.py): a PNG holds each grid bin's value as a 16-bit
// code split over red (high byte) and green (low byte), alpha 0 where the bin has none. Here the page decodes the
// values, picks the colour range (percentiles of the cohort's reference, or of this slide) and colours them.
// Pure functions, no DOM, so that they can be checked outside a browser; scale_range in field_layers.py is the twin
// of scaleRange and both must give the same numbers.

const QMAX = 65534;

// Nine evenly spaced stops of each colour map (matplotlib 3.11.2), interpolated linearly in sRGB between them.
export const STOPS = {
  viridis: ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"],
  magma: ["#000004", "#1d1147", "#51127c", "#832681", "#b73779", "#e75263", "#fc8961", "#fec488", "#fcfdbf"],
  RdBu_r: ["#053061", "#2a71b2", "#6bacd1", "#c2ddec", "#f7f6f6", "#fbccb4", "#e48066", "#ba2832", "#67001f"],
};

// The colour map a layer opens with: RdBu_r for a diverging layer, else its own (viridis if the page lacks it).
export function defaultCmap(spec) {
  if (spec.diverging) return "RdBu_r";
  return spec.cmap in STOPS ? spec.cmap : "viridis";
}

// imageData: {data: RGBA bytes, width, height}, as getImageData gives. Values lo + (hi - lo) q / 65534; NaN where
// alpha is 0.
export function decodeLayer(imageData, lo, hi) {
  const { data } = imageData;
  const values = new Float32Array(data.length / 4);
  const step = (hi - lo) / QMAX;
  for (let i = 0; i < values.length; i++) {
    const j = 4 * i;
    values[i] = data[j + 3] === 0 ? NaN : lo + step * ((data[j] << 8) | data[j + 1]);
  }
  return values;
}

// numpy.percentile's default ("linear") of sorted values, p in 0..100.
function percentile(sorted, p) {
  const at = (p / 100) * (sorted.length - 1);
  const below = Math.floor(at);
  const above = Math.min(below + 1, sorted.length - 1);
  return sorted[below] + (sorted[above] - sorted[below]) * (at - below);
}

// The colour range [lo, hi]. cohort: the reference's integer percentiles from and to (refPct holds percentiles
// 0..100); slide: those percentiles of this slide's finite values, [0, 1] if it has none. diverging widens the range
// to [-m, m], m the larger magnitude of its ends, so that 0 sits in the map's middle.
export function scaleRange(values, mode, refPct, from, to, diverging) {
  let a;
  let b;
  if (mode === "cohort") {
    a = refPct[Math.trunc(from)];
    b = refPct[Math.trunc(to)];
  } else if (mode === "slide") {
    const finite = Float64Array.from(values).filter(Number.isFinite).sort();
    if (finite.length === 0) return [0, 1];
    a = percentile(finite, from);
    b = percentile(finite, to);
  } else {
    throw new Error(`unknown mode ${mode}`);
  }
  if (diverging) {
    const m = Math.max(Math.abs(a), Math.abs(b));
    return [-m, m];
  }
  return [a, b];
}

// The two percentile inputs as integers 0..100 with from < to, else null.
export function percentilePair(from, to) {
  if (String(from).trim() === "" || String(to).trim() === "") return null;
  const f = Number(from);
  const t = Number(to);
  if (!Number.isInteger(f) || !Number.isInteger(t) || f < 0 || t > 100 || f >= t) return null;
  return [f, t];
}

function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// RGBA bytes of the values coloured over [lo, hi] (values beyond take the end colours, NaN is transparent).
export function colourRGBA(values, lo, hi, cmapStops) {
  const stops = cmapStops.map(rgb);
  const last = stops.length - 1;
  const out = new Uint8ClampedArray(values.length * 4);
  const span = hi - lo;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (Number.isNaN(v)) continue; // stays (0, 0, 0, 0)
    const t = span > 0 ? Math.min(1, Math.max(0, (v - lo) / span)) : 0.5;
    const at = t * last;
    const k = Math.min(Math.floor(at), last - 1);
    const f = at - k;
    const [c0, c1] = [stops[k], stops[k + 1]];
    const j = 4 * i;
    out[j] = c0[0] + (c1[0] - c0[0]) * f;
    out[j + 1] = c0[1] + (c1[1] - c0[1]) * f;
    out[j + 2] = c0[2] + (c1[2] - c0[2]) * f;
    out[j + 3] = 255;
  }
  return out;
}

// colourRGBA as an ImageData of the layer's width (the browser's, or a worker's, ImageData).
export function colourise(values, lo, hi, cmapStops, width) {
  return new ImageData(colourRGBA(values, lo, hi, cmapStops), width, values.length / width);
}
