// Lens intrinsics and geometric distortion: the optics stage before the PSF.
//
// The scene photo is treated as an ideal pinhole image with a horizontal field of view
// `sceneFov` (an assumption: a JPEG does not record it). The simulated camera has its own
// focal length (from `fov`), principal point and distortion:
//   pinhole: Brown-Conrady, x_d = x (1 + k1 r^2 + k2 r^4 + k3 r^6) + 2 p1 x y + p2 (r^2 + 2 x^2), same for y
//   fisheye: equidistant, r_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6) (Kannala-Brandt; theta = atan r)
// with (x, y) the ideal normalised ray X/Z, Y/Z and pixel = principal point + f x_d.
// All maps use pixel-centre coordinates: pixel i covers [i, i + 1), centre i + 0.5.
// The GPU gets the maps as textures (rg = source pixel, b = 1 inside, 0 outside), so this file
// is the only implementation of the geometry.

export type LensModel = 'pinhole' | 'fisheye';
export type Undistort = 'off' | 'crop' | 'full';

export interface Intrinsics {
  model: LensModel;
  fov: number; // horizontal field of view of the simulated camera, degrees (ideal, before distortion)
  sceneFov: number; // assumed horizontal field of view of the photo, degrees
  fit: boolean; // choose the focal length so that the image has no black corners
  ppx: number; // principal point offset, % of the width
  ppy: number; // principal point offset, % of the height
  k1: number; k2: number; k3: number;
  p1: number; p2: number;
}

export const DEFAULT_INTRINSICS: Intrinsics = { model: 'pinhole', fov: 70, sceneFov: 70, fit: false, ppx: 0, ppy: 0, k1: 0, k2: 0, k3: 0, p1: 0, p2: 0 };

export interface Lens {
  model: LensModel;
  f: number; cx: number; cy: number;
  k1: number; k2: number; k3: number; p1: number; p2: number;
  /** Largest radius (pinhole: normalised r; fisheye: theta) where the radial mapping is still increasing. */
  rMax: number;
  /** Distorted radius reached at rMax. */
  dMax: number;
}

const deg = Math.PI / 180;

export function isIdentity(c: Intrinsics): boolean {
  return c.model === 'pinhole' && !c.fit && c.fov === c.sceneFov && !c.ppx && !c.ppy && !c.k1 && !c.k2 && !c.k3 && !c.p1 && !c.p2;
}

/** Focal length in pixels of the photo, from its assumed horizontal field of view. */
export function sceneFocal(sceneFov: number, w: number): number {
  return w / 2 / Math.tan((sceneFov * deg) / 2);
}

const radial = (l: Lens, t: number) => { const t2 = t * t; return t * (1 + t2 * (l.k1 + t2 * (l.k2 + t2 * l.k3))); };
const radialD = (l: Lens, t: number) => { const t2 = t * t; return 1 + t2 * (3 * l.k1 + t2 * (5 * l.k2 + t2 * 7 * l.k3)); };

function monotonicLimit(l: Lens): void {
  const lim = l.model === 'fisheye' ? Math.PI / 2 - 1e-3 : 12; // r = 12 is 85 degrees off axis
  let r = lim;
  const n = 4000;
  for (let i = 1; i <= n; i++) {
    const t = (lim * i) / n;
    if (radialD(l, t) <= 1e-6) { r = (lim * (i - 1)) / n; break; }
  }
  l.rMax = r;
  l.dMax = radial(l, r);
}

function makeLens(model: LensModel, f: number, cx: number, cy: number, c: { k1: number; k2: number; k3: number; p1: number; p2: number }): Lens {
  const l: Lens = { model, f, cx, cy, k1: c.k1, k2: c.k2, k3: c.k3, p1: model === 'pinhole' ? c.p1 : 0, p2: model === 'pinhole' ? c.p2 : 0, rMax: 0, dMax: 0 };
  monotonicLimit(l);
  return l;
}

/** Focal length (px) for a horizontal field of view under the model, ignoring the distortion terms. */
export function focalForFov(model: LensModel, fov: number, w: number): number {
  return model === 'fisheye' ? w / 2 / ((fov * deg) / 2) : w / 2 / Math.tan((fov * deg) / 2);
}

/** The simulated camera for an image of w x h pixels. */
export function lensFor(c: Intrinsics, w: number, h: number): Lens {
  // the fit search is expensive and callers ask for the same lens many times: keep the last few
  const key = [c.model, c.fov, c.sceneFov, c.fit, c.ppx, c.ppy, c.k1, c.k2, c.k3, c.p1, c.p2, w, h].join();
  const hit = lensCache.get(key);
  if (hit) return hit;
  const lens = lensUncached(c, w, h);
  if (lensCache.size > 16) lensCache.delete(lensCache.keys().next().value!);
  lensCache.set(key, lens);
  return lens;
}
const lensCache = new Map<string, Lens>();

function lensUncached(c: Intrinsics, w: number, h: number): Lens {
  const cx = w / 2 + (c.ppx / 100) * w, cy = h / 2 + (c.ppy / 100) * h;
  const lens = makeLens(c.model, focalForFov(c.model, c.fov, w), cx, cy, c);
  if (c.fit) lens.f = fitFocal(lens, c.sceneFov, w, h);
  return lens;
}

/** Ideal normalised ray -> distorted normalised coordinates. */
export function distortNorm(x: number, y: number, l: Lens): [number, number] {
  if (l.model === 'fisheye') {
    const r = Math.hypot(x, y);
    if (r < 1e-12) return [x, y];
    const s = radial(l, Math.atan(r)) / r;
    return [x * s, y * s];
  }
  const r2 = x * x + y * y;
  const g = 1 + r2 * (l.k1 + r2 * (l.k2 + r2 * l.k3));
  return [x * g + 2 * l.p1 * x * y + l.p2 * (r2 + 2 * x * x), y * g + l.p1 * (r2 + 2 * y * y) + 2 * l.p2 * x * y];
}

/** Whether the ray lies inside the part of the lens where the mapping is one-to-one. */
function inDomain(x: number, y: number, l: Lens): boolean {
  const r = Math.hypot(x, y);
  return (l.model === 'fisheye' ? Math.atan(r) : r) <= l.rMax + 1e-9;
}

/** Solve radial(t) = d for t in [0, rMax] (Newton with a bisection guard). */
function invRadial(l: Lens, d: number): number | null {
  if (d > l.dMax + 1e-12) return null;
  let lo = 0, hi = l.rMax, t = Math.min(d, hi);
  for (let i = 0; i < 60; i++) {
    const e = radial(l, t) - d;
    if (Math.abs(e) < 1e-14) break;
    if (e > 0) hi = t; else lo = t;
    const dt = e / radialD(l, t);
    let tn = t - dt;
    if (!(tn > lo && tn < hi)) tn = 0.5 * (lo + hi);
    t = tn;
  }
  return t;
}

/** Distorted normalised coordinates -> ideal normalised ray; null outside the lens's one-to-one region. */
export function undistortNorm(xd: number, yd: number, l: Lens): [number, number] | null {
  const rd = Math.hypot(xd, yd);
  if (rd < 1e-14) return [0, 0];
  if (l.model === 'fisheye') {
    const th = invRadial(l, rd);
    if (th === null || th >= Math.PI / 2 - 1e-6) return null;
    const s = Math.tan(th) / rd;
    return [xd * s, yd * s];
  }
  // radial solution first, then Newton on the full model (tangential terms)
  const r = invRadial(l, rd);
  if (r === null) return null;
  let x = (xd * r) / rd, y = (yd * r) / rd;
  if (l.p1 !== 0 || l.p2 !== 0) {
    for (let i = 0; i < 20; i++) {
      const [fx, fy] = distortNorm(x, y, l);
      const ex = fx - xd, ey = fy - yd;
      if (Math.abs(ex) + Math.abs(ey) < 1e-14) break;
      const r2 = x * x + y * y;
      const g = 1 + r2 * (l.k1 + r2 * (l.k2 + r2 * l.k3));
      const dg = 2 * (l.k1 + r2 * (2 * l.k2 + 3 * r2 * l.k3)); // dg/d(r2) * 2
      const a = g + x * dg * x + 2 * l.p1 * y + 6 * l.p2 * x;
      const b = x * dg * y + 2 * l.p1 * x + 2 * l.p2 * y;
      const cc = y * dg * x + 2 * l.p1 * x + 2 * l.p2 * y;
      const d = g + y * dg * y + 6 * l.p1 * y + 2 * l.p2 * x;
      const det = a * d - b * cc;
      if (Math.abs(det) < 1e-12) return null;
      x -= (d * ex - b * ey) / det;
      y -= (a * ey - cc * ex) / det;
    }
    const [fx, fy] = distortNorm(x, y, l);
    if (Math.abs(fx - xd) + Math.abs(fy - yd) > 1e-9) return null;
  }
  return inDomain(x, y, l) ? [x, y] : null;
}

/** Scene (photo) pixel -> simulated camera pixel; null where the lens cannot image it one-to-one. */
export function forwardPoint(sx: number, sy: number, c: Intrinsics, w: number, h: number, lens = lensFor(c, w, h)): [number, number] | null {
  const fs = sceneFocal(c.sceneFov, w);
  const x = (sx - w / 2) / fs, y = (sy - h / 2) / fs;
  if (!inDomain(x, y, lens)) return null;
  const [xd, yd] = distortNorm(x, y, lens);
  return [lens.cx + lens.f * xd, lens.cy + lens.f * yd];
}

/** Simulated camera pixel -> scene pixel (may lie outside the photo); null outside the lens's domain. */
export function inversePoint(u: number, v: number, c: Intrinsics, w: number, h: number, lens = lensFor(c, w, h)): [number, number] | null {
  const r = undistortNorm((u - lens.cx) / lens.f, (v - lens.cy) / lens.f, lens);
  if (!r) return null;
  const fs = sceneFocal(c.sceneFov, w);
  return [w / 2 + fs * r[0], h / 2 + fs * r[1]];
}

function borderPoints(w: number, h: number, step = 2): [number, number][] {
  const pts: [number, number][] = [];
  for (let x = 0; x <= w; x += step) pts.push([x, 0], [x, h]);
  for (let y = 0; y <= h; y += step) pts.push([0, y], [w, y]);
  pts.push([w, h]);
  return pts;
}

/** Smallest focal length for which every border pixel of the camera image sees the photo. */
function fitFocal(lens: Lens, sceneFov: number, w: number, h: number): number {
  const fs = sceneFocal(sceneFov, w);
  const pts = borderPoints(w, h);
  const ok = (f: number) => pts.every(([u, v]) => {
    const r = undistortNorm((u - lens.cx) / f, (v - lens.cy) / f, lens);
    if (!r) return false;
    const sx = w / 2 + fs * r[0], sy = h / 2 + fs * r[1];
    return sx >= -1e-6 && sy >= -1e-6 && sx <= w + 1e-6 && sy <= h + 1e-6;
  });
  let lo = 1, hi = 50 * w;
  for (let i = 0; i < 60; i++) {
    const m = Math.sqrt(lo * hi);
    if (ok(m)) hi = m; else lo = m;
  }
  return hi;
}

/** Remap texture for the camera image: per pixel the photo pixel it sees (rg) and 1 if inside the photo (b). */
export function buildDistortMap(c: Intrinsics, w: number, h: number): Float32Array {
  const map = new Float32Array(w * h * 4);
  const lens = lensFor(c, w, h);
  const fs = sceneFocal(c.sceneFov, w);
  const ident = isIdentity(c);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    if (ident) { map[i] = x + 0.5; map[i + 1] = y + 0.5; map[i + 2] = 1; continue; }
    const r = undistortNorm((x + 0.5 - lens.cx) / lens.f, (y + 0.5 - lens.cy) / lens.f, lens);
    if (!r) continue;
    const sx = w / 2 + fs * r[0], sy = h / 2 + fs * r[1];
    map[i] = sx; map[i + 1] = sy;
    map[i + 2] = sx >= 0 && sy >= 0 && sx <= w && sy <= h ? 1 : 0;
  }
  return map;
}

/** The pinhole camera that undistortion produces. crop: no black border; full: every camera pixel kept. */
export function rectifiedLens(c: Intrinsics, mode: 'crop' | 'full', w: number, h: number, lens = lensFor(c, w, h)): Lens {
  const cx = lens.cx, cy = lens.cy;
  const inside = (u: number, v: number) => u >= -1e-6 && v >= -1e-6 && u <= w + 1e-6 && v <= h + 1e-6;
  const pts = borderPoints(w, h);
  let f: number;
  if (mode === 'crop') {
    // smallest focal whose border rays all land inside the camera image
    const ok = (fr: number) => pts.every(([u, v]) => {
      const x = (u - cx) / fr, y = (v - cy) / fr;
      if (!inDomain(x, y, lens)) return false;
      const [xd, yd] = distortNorm(x, y, lens);
      return inside(lens.cx + lens.f * xd, lens.cy + lens.f * yd);
    });
    let lo = 1, hi = 50 * w;
    for (let i = 0; i < 60; i++) { const m = Math.sqrt(lo * hi); if (ok(m)) hi = m; else lo = m; }
    f = hi;
  } else {
    // largest focal that still shows the ray of every camera border pixel
    f = Infinity;
    for (const [u, v] of pts) {
      const r = undistortNorm((u - lens.cx) / lens.f, (v - lens.cy) / lens.f, lens);
      if (!r) continue;
      if (r[0] > 1e-9) f = Math.min(f, (w - cx) / r[0]);
      if (r[0] < -1e-9) f = Math.min(f, -cx / r[0]);
      if (r[1] > 1e-9) f = Math.min(f, (h - cy) / r[1]);
      if (r[1] < -1e-9) f = Math.min(f, -cy / r[1]);
    }
    if (!isFinite(f)) f = lens.f;
  }
  return makeLens('pinhole', f, cx, cy, { k1: 0, k2: 0, k3: 0, p1: 0, p2: 0 });
}

/** Remap texture for undistortion: per rectified pixel the camera pixel to read (rg) and 1 if inside (b). */
export function buildRectifyMap(c: Intrinsics, mode: 'crop' | 'full', w: number, h: number): Float32Array {
  const lens = lensFor(c, w, h);
  const rl = rectifiedLens(c, mode, w, h, lens);
  const map = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    const rx = (x + 0.5 - rl.cx) / rl.f, ry = (y + 0.5 - rl.cy) / rl.f;
    if (!inDomain(rx, ry, lens)) continue;
    const [xd, yd] = distortNorm(rx, ry, lens);
    const u = lens.cx + lens.f * xd, v = lens.cy + lens.f * yd;
    map[i] = u; map[i + 1] = v;
    map[i + 2] = u >= 0 && v >= 0 && u <= w && v <= h ? 1 : 0;
  }
  return map;
}

/** Bilinear lookup in an RGBA float image at pixel-centre coordinates (as the GPU B0/B1 helpers). */
export function sampleMap(img: Float32Array, w: number, h: number, qx: number, qy: number): [number, number, number, number] {
  const fx = qx - 0.5, fy = qy - 0.5;
  const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
  const at = (x: number, y: number, k: number) => img[((Math.min(Math.max(y, 0), h - 1)) * w + Math.min(Math.max(x, 0), w - 1)) * 4 + k];
  const out: [number, number, number, number] = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const a = at(x0, y0, k) * (1 - tx) + at(x0 + 1, y0, k) * tx;
    const b = at(x0, y0 + 1, k) * (1 - tx) + at(x0 + 1, y0 + 1, k) * tx;
    out[k] = a * (1 - ty) + b * ty;
  }
  return out;
}

/** CPU reference of the GPU remap pass: out = bilinear(img at map.rg) x map.b. */
export function remapImage(img: Float32Array, w: number, h: number, map: Float32Array, sw = w, sh = h): Float32Array {
  const out = new Float32Array((map.length / 4) * 4);
  for (let i = 0; i < map.length; i += 4) {
    if (map[i + 2] <= 0) { out[i + 3] = 1; continue; }
    const s = sampleMap(img, sw, sh, map[i], map[i + 1]);
    out[i] = s[0] * map[i + 2]; out[i + 1] = s[1] * map[i + 2]; out[i + 2] = s[2] * map[i + 2]; out[i + 3] = 1;
  }
  return out;
}

/** Horizontal field of view the simulated camera actually sees, through the principal point row, degrees. */
export function actualFov(c: Intrinsics, w: number, h: number): number {
  const lens = lensFor(c, w, h);
  const a = undistortNorm((0 - lens.cx) / lens.f, 0, lens), b = undistortNorm((w - lens.cx) / lens.f, 0, lens);
  if (!a || !b) return NaN;
  return (Math.atan(-a[0]) + Math.atan(b[0])) / deg;
}

/**
 * Where a scene point appears in the final image: through the lens, and through the
 * rectified pinhole when undistortion is on. Null where the lens cannot image it.
 */
export function imagePoint(sx: number, sy: number, c: Intrinsics, und: Undistort, w: number, h: number, lens = lensFor(c, w, h), rl?: Lens): [number, number] | null {
  if (und === 'off' || isIdentity(c)) return isIdentity(c) ? [sx, sy] : forwardPoint(sx, sy, c, w, h, lens);
  const r = rl ?? rectifiedLens(c, und, w, h, lens);
  const fs = sceneFocal(c.sceneFov, w);
  const x = (sx - w / 2) / fs, y = (sy - h / 2) / fs;
  if (!inDomain(x, y, lens)) return null;
  return [r.cx + r.f * x, r.cy + r.f * y];
}

/** A scene box mapped to the final image: bounding box of its sampled outline, clipped; null if it leaves the frame. */
export function mapBox<B extends { x: number; y: number; w: number; h: number }>(b: B, c: Intrinsics, und: Undistort, w: number, h: number, lens = lensFor(c, w, h), rl?: Lens): B | null {
  if (isIdentity(c)) return b;
  const r = und === 'off' ? undefined : rl ?? rectifiedLens(c, und, w, h, lens);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, n = 0;
  const N = 8;
  for (let i = 0; i <= N; i++) {
    for (const [sx, sy] of [[b.x + (b.w * i) / N, b.y], [b.x + (b.w * i) / N, b.y + b.h], [b.x, b.y + (b.h * i) / N], [b.x + b.w, b.y + (b.h * i) / N]]) {
      const p = imagePoint(sx, sy, c, und, w, h, lens, r);
      if (!p) continue;
      x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]); n++;
    }
  }
  if (n < 4) return null;
  const cx0 = Math.max(0, x0), cy0 = Math.max(0, y0), cx1 = Math.min(w, x1), cy1 = Math.min(h, y1);
  if (cx1 - cx0 < 2 || cy1 - cy0 < 2) return null;
  // keep the box only if most of it is still in the frame
  if ((cx1 - cx0) * (cy1 - cy0) < 0.5 * (x1 - x0) * (y1 - y0)) return null;
  return { ...b, x: cx0, y: cy0, w: cx1 - cx0, h: cy1 - cy0 };
}

/** Inverse of imagePoint: final image pixel -> scene (photo) pixel; null outside the lens's domain. */
export function scenePoint(u: number, v: number, c: Intrinsics, und: Undistort, w: number, h: number, lens = lensFor(c, w, h), rl?: Lens): [number, number] | null {
  if (isIdentity(c)) return [u, v];
  if (und === 'off') return inversePoint(u, v, c, w, h, lens);
  const r = rl ?? rectifiedLens(c, und, w, h, lens);
  const x = (u - r.cx) / r.f, y = (v - r.cy) / r.f;
  if (!inDomain(x, y, lens)) return null;
  const fs = sceneFocal(c.sceneFov, w);
  return [w / 2 + fs * x, h / 2 + fs * y];
}
