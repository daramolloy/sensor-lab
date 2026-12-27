// Grey images for the feature trackers. Coordinates use pixel centres at i + 0.5, as the
// rest of the pipeline (src/pipeline/distortion.ts), so scaling a point is a multiplication.

export interface Gray { w: number; h: number; data: Float32Array }

/** Luma (Rec. 601 weights, as OpenCV's grey conversion) from interleaved RGBA, divided by `scale`. */
export function grayFromRgba(rgba: ArrayLike<number>, w: number, h: number, scale = 1): Gray {
  const data = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) data[i] = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / scale;
  return { w, h, data };
}

/** A w x h window at (x0, y0), edge pixels repeated outside the image. */
export function crop(g: Gray, x0: number, y0: number, w: number, h: number): Gray {
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const sy = Math.min(Math.max(y + y0, 0), g.h - 1);
    for (let x = 0; x < w; x++) data[y * w + x] = g.data[sy * g.w + Math.min(Math.max(x + x0, 0), g.w - 1)];
  }
  return { w, h, data };
}

export function at(g: Gray, x: number, y: number): number {
  return g.data[Math.min(Math.max(y, 0), g.h - 1) * g.w + Math.min(Math.max(x, 0), g.w - 1)];
}

/** Bilinear sample at continuous pixel-centre coordinates (x, y). */
export function sample(g: Gray, x: number, y: number): number {
  const fx = x - 0.5, fy = y - 0.5;
  const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
  if (x0 >= 0 && y0 >= 0 && x0 + 1 < g.w && y0 + 1 < g.h) {
    const i = y0 * g.w + x0, d = g.data;
    return (d[i] * (1 - tx) + d[i + 1] * tx) * (1 - ty) + (d[i + g.w] * (1 - tx) + d[i + g.w + 1] * tx) * ty;
  }
  return (at(g, x0, y0) * (1 - tx) + at(g, x0 + 1, y0) * tx) * (1 - ty) + (at(g, x0, y0 + 1) * (1 - tx) + at(g, x0 + 1, y0 + 1) * tx) * ty;
}

/** Separable Gaussian blur. */
export function blur(g: Gray, sigma: number): Gray {
  if (sigma <= 0) return g;
  const r = Math.max(1, Math.ceil(3 * sigma));
  const k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const { w, h } = g;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let i = -r; i <= r; i++) a += k[i + r] * g.data[y * w + Math.min(Math.max(x + i, 0), w - 1)];
    tmp[y * w + x] = a;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let i = -r; i <= r; i++) a += k[i + r] * tmp[Math.min(Math.max(y + i, 0), h - 1) * w + x];
    out[y * w + x] = a;
  }
  return { w, h, data: out };
}

/** Resize to w x h: anti-alias blur for downscaling, then bilinear sampling (pixel centres aligned). */
export function resize(g: Gray, w: number, h: number): Gray {
  if (w === g.w && h === g.h) return g;
  const s = g.w / w;
  const src = s > 1 ? blur(g, 0.5 * Math.sqrt(s * s - 1)) : g;
  const data = new Float32Array(w * h);
  const sy = g.h / h;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = sample(src, (x + 0.5) * s, (y + 0.5) * sy);
  return { w, h, data };
}

/** Half-size pyramid level: [1 4 6 4 1] / 16 blur, then every second pixel. */
export function half(g: Gray): Gray {
  const b = blur(g, 1);
  const w = Math.max(1, g.w >> 1), h = Math.max(1, g.h >> 1);
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    // pixel-centre aligned: output centre (x + 0.5) * 2 lies between input pixels 2x and 2x + 1
    const i = (2 * y) * g.w + 2 * x;
    data[y * w + x] = 0.25 * (b.data[i] + b.data[Math.min(i + 1, b.data.length - 1)] + b.data[Math.min(i + g.w, b.data.length - 1)] + b.data[Math.min(i + g.w + 1, b.data.length - 1)]);
  }
  return { w, h, data };
}
