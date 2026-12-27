// KLT: Shi-Tomasi corners (Shi and Tomasi 1994) tracked by pyramidal Lucas-Kanade
// (Bouguet's formulation): per level, Newton steps on the window's intensity difference with
// the reference gradients, the motion doubled from one level to the next. A forward-backward
// check (track back and compare) marks unreliable tracks.
import type { Keypoint, TrackResult } from './estimate';
import { type Gray, blur, half, sample } from './image';

export interface KltOptions { corners?: number; quality?: number; minDistance?: number; levels?: number; window?: number; iterations?: number; fbMax?: number }

/** Shi-Tomasi corners: minimum eigenvalue of the 7 x 7 structure tensor, local maxima, spaced by minDistance. */
export function goodFeatures(img: Gray, o: KltOptions = {}): [number, number][] {
  const max = o.corners ?? 400, quality = o.quality ?? 0.01, minD = o.minDistance ?? 8;
  const g = blur(img, 1);
  const { w, h, data } = g;
  const B = 12;
  const lam = new Float32Array(w * h);
  // gradients
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    gx[i] = 0.5 * (data[i + 1] - data[i - 1]);
    gy[i] = 0.5 * (data[i + w] - data[i - w]);
  }
  let peak = 0;
  for (let y = B; y < h - B; y++) for (let x = B; x < w - B; x++) {
    let a = 0, b = 0, c = 0;
    for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
      const i = (y + dy) * w + x + dx;
      a += gx[i] * gx[i]; b += gx[i] * gy[i]; c += gy[i] * gy[i];
    }
    const l = (a + c) / 2 - Math.sqrt(((a - c) / 2) ** 2 + b * b);
    lam[y * w + x] = l;
    if (l > peak) peak = l;
  }
  const cand: [number, number, number][] = [];
  for (let y = B; y < h - B; y++) for (let x = B; x < w - B; x++) {
    const l = lam[y * w + x];
    if (l < quality * peak || l <= 0) continue;
    let isMax = true;
    for (let dy = -1; dy <= 1 && isMax; dy++) for (let dx = -1; dx <= 1; dx++) if ((dx || dy) && lam[(y + dy) * w + x + dx] > l) { isMax = false; break; }
    if (isMax) cand.push([x, y, l]);
  }
  cand.sort((p, q) => q[2] - p[2]);
  const cell = Math.max(1, minD), gw = Math.ceil(w / cell), gh = Math.ceil(h / cell);
  const grid: [number, number][][] = Array.from({ length: gw * gh }, () => []);
  const out: [number, number][] = [];
  for (const [x, y] of cand) {
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    let ok = true;
    for (let j = Math.max(0, cy - 1); j <= Math.min(gh - 1, cy + 1) && ok; j++) for (let i = Math.max(0, cx - 1); i <= Math.min(gw - 1, cx + 1) && ok; i++) {
      for (const [px, py] of grid[j * gw + i]) if ((px - x) ** 2 + (py - y) ** 2 < minD * minD) { ok = false; break; }
    }
    if (!ok) continue;
    grid[cy * gw + cx].push([x, y]);
    out.push([x + 0.5, y + 0.5]);
    if (out.length >= max) break;
  }
  return out;
}

/** Central-difference gradients of one pyramid level. */
function gradients(g: Gray): [Gray, Gray] {
  const { w, h, data } = g;
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    gx[i] = 0.5 * (data[y * w + Math.min(x + 1, w - 1)] - data[y * w + Math.max(x - 1, 0)]);
    gy[i] = 0.5 * (data[Math.min(y + 1, h - 1) * w + x] - data[Math.max(y - 1, 0) * w + x]);
  }
  return [{ w, h, data: gx }, { w, h, data: gy }];
}

function pyramid(g: Gray, levels: number): Gray[] {
  const p = [g];
  for (let l = 1; l < levels; l++) p.push(half(p[l - 1]));
  return p;
}

export interface LkResult { points: [number, number][]; status: boolean[] }

/** Pyramidal Lucas-Kanade: where each point of `a` went in `b`. */
export function lkTrack(a: Gray, b: Gray, pts: [number, number][], o: KltOptions = {}, pyrs?: [Gray[], Gray[]]): LkResult {
  const L = o.levels ?? 4, r = o.window ?? 7, iters = o.iterations ?? 20;
  const [pa, pb] = pyrs ?? [pyramid(a, L), pyramid(b, L)];
  const grads = pa.map(gradients);
  const n = (2 * r + 1) ** 2;
  const T = new Float32Array(n), Ix = new Float32Array(n), Iy = new Float32Array(n);
  const points: [number, number][] = [], status: boolean[] = [];
  for (const [px, py] of pts) {
    let gx = 0, gy = 0, ok = true;
    let dx = 0, dy = 0;
    for (let l = pa.length - 1; l >= 0; l--) {
      const A = pa[l], Bm = pb[l], s = Math.pow(2, l);
      const ux = px / s, uy = py / s;
      // template and its gradients (central differences of the bilinear image)
      let gxx = 0, gxy = 0, gyy = 0, k = 0;
      for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++, k++) {
        const x = ux + i, y = uy + j;
        T[k] = sample(A, x, y);
        Ix[k] = sample(grads[l][0], x, y);
        Iy[k] = sample(grads[l][1], x, y);
        gxx += Ix[k] * Ix[k]; gxy += Ix[k] * Iy[k]; gyy += Iy[k] * Iy[k];
      }
      const det = gxx * gyy - gxy * gxy;
      const minEig = (gxx + gyy) / 2 - Math.sqrt(((gxx - gyy) / 2) ** 2 + gxy * gxy);
      if (det < 1e-12 || minEig / n < 1e-7) { ok = false; break; }
      dx = 0; dy = 0;
      for (let it = 0; it < iters; it++) {
        let bx = 0, by = 0;
        k = 0;
        for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++, k++) {
          const e = T[k] - sample(Bm, ux + gx + dx + i, uy + gy + dy + j);
          bx += e * Ix[k]; by += e * Iy[k];
        }
        const ex = (gyy * bx - gxy * by) / det, ey = (gxx * by - gxy * bx) / det;
        dx += ex; dy += ey;
        if (ex * ex + ey * ey < 1e-4) break; // 0.01 px
      }
      if (l > 0) { gx = 2 * (gx + dx); gy = 2 * (gy + dy); }
    }
    const qx = px + gx + dx, qy = py + gy + dy;
    if (!ok || !Number.isFinite(qx) || qx < 0 || qy < 0 || qx > b.w || qy > b.h) { points.push([px, py]); status.push(false); continue; }
    points.push([qx, qy]); status.push(true);
  }
  return { points, status };
}

export function kltTrack(a: Gray, b: Gray, o: KltOptions = {}): TrackResult {
  const t0 = performance.now();
  const L = o.levels ?? 4;
  const pyrs: [Gray[], Gray[]] = [pyramid(a, L), pyramid(b, L)];
  const pts = goodFeatures(a, o);
  const fwd = lkTrack(a, b, pts, o, pyrs);
  const back = lkTrack(b, a, fwd.points, o, [pyrs[1], pyrs[0]]);
  const fb = o.fbMax ?? 1;
  const kp1: Keypoint[] = pts.map(([x, y]) => ({ x, y }));
  const kp2: Keypoint[] = fwd.points.map(([x, y]) => ({ x, y }));
  const matches: [number, number][] = [];
  for (let i = 0; i < pts.length; i++) {
    if (!fwd.status[i] || !back.status[i]) continue;
    if (Math.hypot(back.points[i][0] - pts[i][0], back.points[i][1] - pts[i][1]) > fb) continue;
    matches.push([i, i]);
  }
  return { name: 'KLT', kp1, kp2, matches, ms: performance.now() - t0 };
}
