// ORB (Rublee et al. 2011): oriented FAST keypoints on a scale pyramid, ranked by the Harris
// response, and rotated BRIEF descriptors, matched by Hamming distance with Lowe's ratio test.
// The 256 test pairs are drawn once from a seeded isotropic Gaussian (BRIEF's G II pattern),
// not OpenCV's learned pattern, so the descriptors are ORB-style but not bit-compatible with OpenCV.
import { mulberry32 } from '../pipeline/math';
import type { Keypoint, TrackResult } from './estimate';
import { type Gray, resize } from './image';

export interface OrbOptions { features?: number; levels?: number; scale?: number; fast?: number; ratio?: number }

const PATCH = 15; // half size of the orientation patch and the descriptor patch (31 x 31)
const BORDER = 20;

// Bresenham circle of radius 3 used by FAST-9
const CIRCLE: [number, number][] = [[0, -3], [1, -3], [2, -2], [3, -1], [3, 0], [3, 1], [2, 2], [1, 3], [0, 3], [-1, 3], [-2, 2], [-3, 1], [-3, 0], [-3, -1], [-2, -2], [-1, -3]];

/** 256 point pairs inside the patch, Gaussian with sigma = patch / 5, clipped to radius 13 so they stay inside when rotated. */
const PAIRS: Int8Array = (() => {
  const rnd = mulberry32(31337);
  const g = () => { const u = Math.max(rnd(), 1e-12), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * (31 / 5); };
  const out = new Int8Array(256 * 4);
  for (let i = 0; i < 256 * 4; i++) {
    let v: number;
    do { v = Math.round(g()); } while (Math.abs(v) > 13);
    out[i] = v;
  }
  return out;
})();

// circular patch extent per row for the intensity centroid
const UMAX = Array.from({ length: PATCH + 1 }, (_, v) => Math.floor(Math.sqrt(PATCH * PATCH - v * v)));

/** FAST-9 corners with a cheap score (sum of the circle's absolute differences beyond the threshold). */
function fast9(g: Gray, t: number): { x: number; y: number; f: number }[] {
  const { w, h, data } = g;
  const off = CIRCLE.map(([dx, dy]) => dy * w + dx);
  const out: { x: number; y: number; f: number }[] = [];
  for (let y = BORDER; y < h - BORDER; y++) for (let x = BORDER; x < w - BORDER; x++) {
    const i = y * w + x, c = data[i], hi = c + t, lo = c - t;
    // quick rejection with the four compass points: at least 3 of 4 must be out for a 9-arc
    const a = data[i + off[0]], b = data[i + off[4]], cc = data[i + off[8]], d = data[i + off[12]];
    let nb = 0, nd = 0;
    for (const v of [a, b, cc, d]) { if (v > hi) nb++; else if (v < lo) nd++; }
    if (nb < 2 && nd < 2) continue;
    let run = 0, best = 0, dir = 0;
    for (let k = 0; k < 25; k++) {
      const v = data[i + off[k % 16]];
      const s = v > hi ? 1 : v < lo ? -1 : 0;
      if (s !== 0 && s === dir) run++; else { dir = s; run = s ? 1 : 0; }
      if (run > best) best = run;
      if (best >= 9) break;
    }
    if (best >= 9) {
      let f = 0;
      for (let k = 0; k < 16; k++) f += Math.max(Math.abs(data[i + off[k]] - c) - t, 0);
      out.push({ x, y, f });
    }
  }
  return out;
}

/** Harris corner response (k = 0.04) over a 7 x 7 window of Sobel gradients. */
function harris(g: Gray, x: number, y: number): number {
  const { w, data } = g;
  let a = 0, b = 0, c = 0;
  for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
    const i = (y + dy) * w + x + dx;
    const ix = (data[i - w + 1] + 2 * data[i + 1] + data[i + w + 1]) - (data[i - w - 1] + 2 * data[i - 1] + data[i + w - 1]);
    const iy = (data[i + w - 1] + 2 * data[i + w] + data[i + w + 1]) - (data[i - w - 1] + 2 * data[i - w] + data[i - w + 1]);
    a += ix * ix; b += iy * iy; c += ix * iy;
  }
  return a * b - c * c - 0.04 * (a + b) * (a + b);
}

function orientation(g: Gray, x: number, y: number): number {
  const { w, data } = g;
  let m01 = 0, m10 = 0;
  for (let u = -PATCH; u <= PATCH; u++) m10 += u * data[y * w + x + u];
  for (let v = 1; v <= PATCH; v++) {
    let vsum = 0;
    const d = UMAX[v];
    for (let u = -d; u <= d; u++) {
      const p = data[(y + v) * w + x + u], m = data[(y - v) * w + x + u];
      vsum += p - m; m10 += u * (p + m);
    }
    m01 += v * vsum;
  }
  return Math.atan2(m01, m10);
}

export interface OrbFeatures { kps: (Keypoint & { angle: number; level: number })[]; desc: Uint32Array }

export function orbDetect(img: Gray, o: OrbOptions = {}): OrbFeatures {
  const nf = o.features ?? 1000, L = o.levels ?? 6, sf = o.scale ?? 1.2, t = o.fast ?? 0.06;
  // features per level in proportion to the level's area
  const f = 1 / (sf * sf);
  const quota = Array.from({ length: L }, (_, l) => Math.round((nf * (1 - f) * Math.pow(f, l)) / (1 - Math.pow(f, L))));
  const kps: OrbFeatures['kps'] = [];
  const descs: Uint32Array[] = [];
  let g = img;
  for (let l = 0; l < L; l++) {
    const s = Math.pow(sf, l);
    // each level from the previous one (a small anti-alias blur each time)
    if (l > 0) g = resize(g, Math.round(img.w / s), Math.round(img.h / s));
    if (g.w < 2 * BORDER + 8 || g.h < 2 * BORDER + 8) break;
    const sx = img.w / g.w, sy = img.h / g.h;
    // corners: 3 x 3 non-maximum suppression on the FAST score, then the best ranked by the Harris response
    const fc = fast9(g, t);
    const score = new Float32Array(g.w * g.h);
    for (const c of fc) score[c.y * g.w + c.x] = c.f;
    const nms = fc.filter((c) => {
      const i = c.y * g.w + c.x;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const r = score[i + dy * g.w + dx];
        if (r > c.f || (r === c.f && r > 0 && (dy < 0 || (dy === 0 && dx < 0)))) return false;
      }
      return true;
    }).sort((a, b) => b.f - a.f).slice(0, 3 * quota[l]);
    const kept = nms.map((p) => ({ ...p, r: harris(g, p.x, p.y) })).sort((a, b) => b.r - a.r).slice(0, quota[l]);
    // BRIEF tests on 5 x 5 box means (an integral image), the smoothing ORB applies before its tests
    const W1 = g.w + 1;
    const ii = new Float64Array(W1 * (g.h + 1));
    for (let y = 0; y < g.h; y++) {
      let row = 0;
      for (let x = 0; x < g.w; x++) { row += g.data[y * g.w + x]; ii[(y + 1) * W1 + x + 1] = ii[y * W1 + x + 1] + row; }
    }
    const box = (x: number, y: number) => ii[(y + 3) * W1 + x + 3] - ii[(y - 2) * W1 + x + 3] - ii[(y + 3) * W1 + x - 2] + ii[(y - 2) * W1 + x - 2];
    for (const c of kept) {
      const ang = orientation(g, c.x, c.y);
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const d = new Uint32Array(8);
      for (let b = 0; b < 256; b++) {
        const x1 = PAIRS[b * 4], y1 = PAIRS[b * 4 + 1], x2 = PAIRS[b * 4 + 2], y2 = PAIRS[b * 4 + 3];
        const p = box(c.x + Math.round(ca * x1 - sa * y1), c.y + Math.round(sa * x1 + ca * y1));
        const q = box(c.x + Math.round(ca * x2 - sa * y2), c.y + Math.round(sa * x2 + ca * y2));
        if (p < q) d[b >> 5] |= 1 << (b & 31);
      }
      kps.push({ x: (c.x + 0.5) * sx, y: (c.y + 0.5) * sy, score: c.r, angle: ang, level: l });
      descs.push(d);
    }
  }
  const desc = new Uint32Array(kps.length * 8);
  descs.forEach((d, i) => desc.set(d, i * 8));
  return { kps, desc };
}

function popcount(v: number): number {
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** Brute-force Hamming matching, best of the two nearest kept only when best < ratio x second. */
export function matchHamming(a: Uint32Array, b: Uint32Array, ratio = 0.8): [number, number][] {
  const na = a.length / 8, nb = b.length / 8;
  const out: [number, number][] = [];
  for (let i = 0; i < na; i++) {
    let d1 = 1e9, d2 = 1e9, j1 = -1;
    for (let j = 0; j < nb; j++) {
      let d = 0;
      for (let k = 0; k < 8; k++) d += popcount(a[i * 8 + k] ^ b[j * 8 + k]);
      if (d < d1) { d2 = d1; d1 = d; j1 = j; } else if (d < d2) d2 = d;
    }
    if (j1 >= 0 && d1 < ratio * d2 && d1 <= 80) out.push([i, j1]);
  }
  return out;
}

export function orbTrack(a: Gray, b: Gray, o: OrbOptions = {}): TrackResult {
  const t0 = performance.now();
  const fa = orbDetect(a, o), fb = orbDetect(b, o);
  const matches = matchHamming(fa.desc, fb.desc, o.ratio ?? 0.8);
  return { name: 'ORB', kp1: fa.kps, kp2: fb.kps, matches, ms: performance.now() - t0 };
}
