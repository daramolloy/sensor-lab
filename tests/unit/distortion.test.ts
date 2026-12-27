import { describe, expect, it } from 'vitest';
import {
  DEFAULT_INTRINSICS, type Intrinsics, buildDistortMap, buildRectifyMap, distortNorm, forwardPoint, inversePoint,
  isIdentity, lensFor, rectifiedLens, remapImage, sampleMap, sceneFocal, undistortNorm,
} from '../../src/pipeline/distortion';
import { PRESETS } from '../../src/pipeline/params';

const W = 640, H = 480;
const intr = (d: Partial<Intrinsics>): Intrinsics => ({ ...DEFAULT_INTRINSICS, ...d });

const CASES: [string, Intrinsics][] = [
  ['barrel', intr({ k1: -0.3, k2: 0.08, k3: -0.01, sceneFov: 100, fov: 100 })],
  ['pincushion + tangential + offset', intr({ k1: 0.15, k2: -0.02, p1: 0.01, p2: -0.008, ppx: 3, ppy: -2 })],
  ['fisheye', intr({ model: 'fisheye', fov: 150, sceneFov: 110 })],
  ['fisheye with k', intr({ model: 'fisheye', fov: 140, sceneFov: 100, k1: -0.05, k2: 0.01 })],
  ['fit barrel', intr({ k1: -0.25, k2: 0.05, fit: true, sceneFov: 100 })],
];

describe('lens intrinsics and distortion', () => {
  it('zero coefficients are the identity', () => {
    expect(isIdentity(DEFAULT_INTRINSICS)).toBe(true);
    const map = buildDistortMap(DEFAULT_INTRINSICS, W, H);
    let max = 0, invalid = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      max = Math.max(max, Math.abs(map[i] - (x + 0.5)), Math.abs(map[i + 1] - (y + 0.5)));
      if (map[i + 2] !== 1) invalid++;
    }
    expect(invalid).toBe(0);
    expect(max).toBeLessThan(1e-3); // float32 storage
    const [u, v] = forwardPoint(123.4, 321.9, DEFAULT_INTRINSICS, W, H)!;
    expect(u).toBeCloseTo(123.4, 9);
    expect(v).toBeCloseTo(321.9, 9);
    // zero coefficients with a different focal length are a pure zoom about the centre, not the identity
    expect(isIdentity(intr({ fov: 60 }))).toBe(false);
    expect(isIdentity(intr({ model: 'fisheye' }))).toBe(false);
  });

  for (const [name, c] of CASES) {
    it(`distort then undistort round trip under 0.05 px over the image: ${name}`, () => {
      let max = 0, n = 0;
      for (let y = 0.5; y < H; y += 4) for (let x = 0.5; x < W; x += 4) {
        const s = inversePoint(x, y, c, W, H); // output (distorted) pixel -> scene pixel
        if (!s) continue;
        const back = forwardPoint(s[0], s[1], c, W, H)!; // scene pixel -> distorted pixel
        max = Math.max(max, Math.hypot(back[0] - x, back[1] - y));
        n++;
      }
      expect(n).toBeGreaterThan(0.5 * (W / 4) * (H / 4));
      expect(max).toBeLessThan(0.05);
      // and the other way round, from scene points that land inside the distorted image
      let max2 = 0;
      for (let y = 0.5; y < H; y += 8) for (let x = 0.5; x < W; x += 8) {
        const d = forwardPoint(x, y, c, W, H);
        if (!d || d[0] < 0 || d[1] < 0 || d[0] > W || d[1] > H) continue;
        const s = inversePoint(d[0], d[1], c, W, H);
        if (!s) continue;
        max2 = Math.max(max2, Math.hypot(s[0] - x, s[1] - y));
      }
      expect(max2).toBeLessThan(0.05);
    });
  }

  it('the GPU remap map is the same function (bilinear lookup of the map within 0.05 px)', () => {
    const c = CASES[0][1];
    const map = buildDistortMap(c, W, H);
    let max = 0;
    for (let y = 1.3; y < H - 1; y += 7.7) for (let x = 1.1; x < W - 1; x += 9.1) {
      const s = inversePoint(x, y, c, W, H);
      const m = sampleMap(map, W, H, x, y);
      if (!s || m[2] < 1) continue;
      max = Math.max(max, Math.hypot(m[0] - s[0], m[1] - s[1]));
    }
    expect(max).toBeLessThan(0.05);
  });

  it('fisheye maps match the equidistant formula r = f theta', () => {
    const c = intr({ model: 'fisheye', fov: 160, sceneFov: 120 });
    const lens = lensFor(c, W, H);
    // focal length from the horizontal field of view: half width = f x half angle
    expect(lens.f).toBeCloseTo((W / 2) / ((160 / 2) * Math.PI / 180), 9);
    const fs = sceneFocal(c.sceneFov, W);
    for (const theta of [0.05, 0.3, 0.6, 0.9, 1.2]) {
      for (const phi of [0, 0.7, 2.2, 4]) {
        const r = fs * Math.tan(theta); // a scene point at field angle theta
        const sx = W / 2 + r * Math.cos(phi), sy = H / 2 + r * Math.sin(phi);
        const [u, v] = forwardPoint(sx, sy, c, W, H)!;
        const rd = Math.hypot(u - lens.cx, v - lens.cy);
        expect(rd).toBeCloseTo(lens.f * theta, 6);
        expect(Math.atan2(v - lens.cy, u - lens.cx)).toBeCloseTo(Math.atan2(Math.sin(phi), Math.cos(phi)), 9);
      }
    }
    // normalised form: distorted radius equals the angle
    const [xd, yd] = distortNorm(Math.tan(0.8), 0, lens);
    expect(xd).toBeCloseTo(0.8, 12);
    expect(yd).toBe(0);
    const [x] = undistortNorm(0.8, 0, lens)!;
    expect(x).toBeCloseTo(Math.tan(0.8), 9);
  });

  it('fit leaves no black corners; without it a wide barrel lens sees past the photo', () => {
    const fit = buildDistortMap(intr({ k1: -0.3, k2: 0.05, fit: true, sceneFov: 100, fov: 100 }), W, H);
    const nofit = buildDistortMap(intr({ k1: -0.3, k2: 0.05, sceneFov: 100, fov: 100 }), W, H);
    const blackFrac = (m: Float32Array) => { let b = 0; for (let i = 2; i < m.length; i += 4) b += m[i] < 1 ? 1 : 0; return b / (W * H); };
    expect(blackFrac(fit)).toBe(0);
    expect(blackFrac(nofit)).toBeGreaterThan(0.01);
  });

  it('undistort: crop has no black border, full view keeps every pixel but adds black borders; both straighten lines', () => {
    for (const c of [CASES[0][1], CASES[2][1]]) {
      const dmap = buildDistortMap(c, W, H);
      for (const mode of ['crop', 'full'] as const) {
        const rl = rectifiedLens(c, mode, W, H);
        const rmap = buildRectifyMap(c, mode, W, H);
        let black = 0, max = 0;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const i = (y * W + x) * 4;
          if (rmap[i + 2] < 1) { black++; continue; }
          if (x % 5 || y % 5) continue;
          // composite: rectified pixel -> distorted pixel -> scene pixel; a pinhole with focal rl.f about the centre
          const s = sampleMap(dmap, W, H, rmap[i], rmap[i + 1]);
          if (s[2] < 1) continue;
          const ex = W / 2 + sceneFocal(c.sceneFov, W) * (x + 0.5 - rl.cx) / rl.f;
          const ey = H / 2 + sceneFocal(c.sceneFov, W) * (y + 0.5 - rl.cy) / rl.f;
          max = Math.max(max, Math.hypot(s[0] - ex, s[1] - ey));
        }
        expect(max).toBeLessThan(0.05);
        if (mode === 'crop') expect(black).toBe(0);
        else expect(black / (W * H)).toBeGreaterThan(0.02);
      }
    }
  });

  it('remapImage moves a dot to where forwardPoint says', () => {
    const c = CASES[0][1];
    const img = new Float32Array(W * H * 4);
    const sx = 520, sy = 400;
    for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) img.set([1, 1, 1, 1], ((sy + y) * W + sx + x) * 4);
    const out = remapImage(img, W, H, buildDistortMap(c, W, H));
    let sw = 0, mx = 0, my = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const v = out[(y * W + x) * 4]; sw += v; mx += v * (x + 0.5); my += v * (y + 0.5); }
    const [u, v] = forwardPoint(sx + 0.5, sy + 0.5, c, W, H)!;
    expect(Math.hypot(mx / sw - u, my / sw - v)).toBeLessThan(0.5);
  });

  it('presets: cheap wide-angle and fisheye drone camera exist and distort', () => {
    for (const id of ['wide-angle', 'fisheye-drone']) {
      const p = PRESETS.find((x) => x.id === id);
      expect(p, id).toBeTruthy();
      expect(isIdentity(p!.params.optics)).toBe(false);
    }
    expect(PRESETS.find((x) => x.id === 'fisheye-drone')!.params.optics.model).toBe('fisheye');
  });
});
