// Homography estimation: normalised DLT (Hartley) with h33 = 1, inside RANSAC, then a
// least-squares refit on the inliers. H is row-major [h11 h12 h13 h21 h22 h23 h31 h32 h33].
import { mulberry32 } from '../pipeline/math';

export type Pt = [number, number];

export function applyH(H: ArrayLike<number>, x: number, y: number): Pt {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}

/** Solve A x = b (n x n, row-major) by Gaussian elimination with partial pivoting; null if singular. */
export function solve(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const M = Float64Array.from(A), v = Float64Array.from(b);
  for (let c = 0; c < n; c++) {
    let p = c, best = Math.abs(M[c * n + c]);
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r * n + c]) > best) { best = Math.abs(M[r * n + c]); p = r; }
    if (best < 1e-12) return null;
    if (p !== c) {
      for (let k = 0; k < n; k++) { const t = M[c * n + k]; M[c * n + k] = M[p * n + k]; M[p * n + k] = t; }
      const t = v[c]; v[c] = v[p]; v[p] = t;
    }
    for (let r = c + 1; r < n; r++) {
      const f = M[r * n + c] / M[c * n + c];
      if (f === 0) continue;
      for (let k = c; k < n; k++) M[r * n + k] -= f * M[c * n + k];
      v[r] -= f * v[c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = v[r];
    for (let k = r + 1; k < n; k++) s -= M[r * n + k] * x[k];
    x[r] = s / M[r * n + r];
  }
  return x;
}

/** Similarity transform that moves the points' centroid to 0 and their mean distance to sqrt(2). */
function normaliser(p: Pt[], idx: number[]): [number, number, number] {
  let mx = 0, my = 0;
  for (const i of idx) { mx += p[i][0]; my += p[i][1]; }
  mx /= idx.length; my /= idx.length;
  let d = 0;
  for (const i of idx) d += Math.hypot(p[i][0] - mx, p[i][1] - my);
  d /= idx.length;
  return [d > 1e-12 ? Math.SQRT2 / d : 1, mx, my];
}

/** Least-squares homography from the given correspondences (4 or more). */
export function fitHomography(p1: Pt[], p2: Pt[], idx: number[]): number[] | null {
  if (idx.length < 4) return null;
  const [s1, x1, y1] = normaliser(p1, idx), [s2, x2, y2] = normaliser(p2, idx);
  // normal equations of the 2N x 8 system with h33 = 1
  const A = new Float64Array(64), b = new Float64Array(8);
  const row = new Float64Array(8);
  const add = (r: Float64Array, t: number) => {
    for (let i = 0; i < 8; i++) { b[i] += r[i] * t; for (let j = 0; j < 8; j++) A[i * 8 + j] += r[i] * r[j]; }
  };
  for (const i of idx) {
    const x = (p1[i][0] - x1) * s1, y = (p1[i][1] - y1) * s1;
    const u = (p2[i][0] - x2) * s2, v = (p2[i][1] - y2) * s2;
    row.set([x, y, 1, 0, 0, 0, -u * x, -u * y]); add(row, u);
    row.set([0, 0, 0, x, y, 1, -v * x, -v * y]); add(row, v);
  }
  const h = solve(A, b, 8);
  if (!h) return null;
  const Hn = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
  // H = T2^-1 Hn T1
  const T1 = [s1, 0, -s1 * x1, 0, s1, -s1 * y1, 0, 0, 1];
  const T2i = [1 / s2, 0, x2, 0, 1 / s2, y2, 0, 0, 1];
  const H = mul(T2i, mul(Hn, T1));
  if (!H.every(Number.isFinite) || Math.abs(H[8]) < 1e-12) return null;
  return H.map((v) => v / H[8]);
}

function mul(a: number[], b: number[]): number[] {
  const o = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
  return o;
}

function cross(o: Pt, a: Pt, b: Pt) { return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }

/** Three of four points nearly collinear: no stable homography. */
function degenerate(p: Pt[], s: number[]): boolean {
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) for (let k = j + 1; k < 4; k++) {
    const a = p[s[i]], b = p[s[j]], c = p[s[k]];
    const area = Math.abs(cross(a, b, c));
    const len = Math.max(Math.hypot(b[0] - a[0], b[1] - a[1]), Math.hypot(c[0] - a[0], c[1] - a[1]), 1);
    if (area < 1e-3 * len * len) return true;
  }
  return false;
}

export interface RansacOptions { threshold?: number; iterations?: number; confidence?: number; seed?: number }
export interface RansacResult { H: number[] | null; inliers: boolean[] }

/** RANSAC homography: random 4-point samples, inliers by forward reprojection error, refit on the best set. */
export function ransacHomography(p1: Pt[], p2: Pt[], o: RansacOptions = {}): RansacResult {
  const n = p1.length;
  const thr = o.threshold ?? 3, maxIt = o.iterations ?? 2000, conf = o.confidence ?? 0.999;
  const none = { H: null, inliers: new Array(n).fill(false) };
  if (n < 4) return none;
  const rnd = mulberry32(o.seed ?? 1);
  const t2 = thr * thr;
  const count = (H: number[], mask?: boolean[]) => {
    let c = 0;
    for (let i = 0; i < n; i++) {
      const [u, v] = applyH(H, p1[i][0], p1[i][1]);
      const ok = (u - p2[i][0]) ** 2 + (v - p2[i][1]) ** 2 < t2;
      if (mask) mask[i] = ok;
      if (ok) c++;
    }
    return c;
  };
  let best: number[] | null = null, bestN = 0, need = maxIt;
  for (let it = 0; it < need && it < maxIt; it++) {
    const s: number[] = [];
    while (s.length < 4) { const k = Math.floor(rnd() * n); if (!s.includes(k)) s.push(k); }
    if (degenerate(p1, s) || degenerate(p2, s)) continue;
    const H = fitHomography(p1, p2, s);
    if (!H) continue;
    const c = count(H);
    if (c > bestN) {
      bestN = c; best = H;
      const w = c / n;
      const denom = Math.log(1 - Math.pow(w, 4));
      if (denom < 0) need = Math.min(maxIt, Math.ceil(Math.log(1 - conf) / denom));
    }
  }
  if (!best || bestN < 4) return none;
  const mask = new Array(n).fill(false);
  count(best, mask);
  for (let r = 0; r < 2; r++) {
    const idx = mask.flatMap((m, i) => (m ? [i] : []));
    const H = fitHomography(p1, p2, idx);
    if (!H) break;
    const m2 = new Array(n).fill(false);
    if (count(H, m2) < idx.length) break;
    best = H; mask.splice(0, n, ...m2);
  }
  return { H: best, inliers: mask };
}
