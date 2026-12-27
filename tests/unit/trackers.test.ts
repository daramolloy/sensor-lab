import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import jpeg from 'jpeg-js';
import * as ort from 'onnxruntime-web/wasm';
import { type Gray, crop, grayFromRgba } from '../../src/track/image';
import { applyH, ransacHomography } from '../../src/track/homography';
import { orbTrack } from '../../src/track/orb';
import { kltTrack, lkTrack } from '../../src/track/klt';
import { type XfeatRun, xfeatTrack } from '../../src/track/xfeat';
import { evaluate, type TrackResult } from '../../src/track/estimate';
import { mulberry32 } from '../../src/pipeline/math';

const root = join(import.meta.dirname, '../..');

function sample(id = 'b2e0d37fac6ecbc4'): Gray {
  const j = jpeg.decode(readFileSync(join(root, `public/samples/${id}.jpg`)), { useTArray: true });
  return grayFromRgba(j.data, j.width, j.height, 255);
}

/** Two crops of the same photo: b(x, y) = a(x - dx, y - dy) exactly, with no empty border. */
function shiftedPair(g: Gray, dx: number, dy: number, w = 480, h = 360): [Gray, Gray] {
  const ox = 40, oy = 40;
  return [crop(g, ox, oy, w, h), crop(g, ox - dx, oy - dy, w, h)];
}

let xfeatRun: XfeatRun | null = null;
async function xfeat(): Promise<XfeatRun> {
  if (xfeatRun) return xfeatRun;
  ort.env.wasm.numThreads = 1;
  const s = await ort.InferenceSession.create(readFileSync(join(root, 'public/models/xfeat.onnx')), { executionProviders: ['wasm'] });
  xfeatRun = async (data, h, w) => {
    const out = await s.run({ image: new ort.Tensor('float32', data, [1, 1, h, w]) });
    return { feats: out.feats.data as Float32Array, kpts: out.kpts.data as Float32Array, rel: out.rel.data as Float32Array };
  };
  return xfeatRun;
}

const TRACKERS: [string, (a: Gray, b: Gray) => Promise<TrackResult>][] = [
  ['ORB', async (a, b) => orbTrack(a, b)],
  ['XFeat', async (a, b) => xfeatTrack(await xfeat(), a, b)],
  ['KLT', async (a, b) => kltTrack(a, b)],
];

describe('homography', () => {
  it('RANSAC recovers a known homography from noisy matches with 30 % outliers', () => {
    const H = [1.05, 0.04, 12, -0.03, 0.98, -7, 1e-5, -2e-5, 1];
    const rnd = mulberry32(2);
    const p1: [number, number][] = [], p2: [number, number][] = [];
    for (let i = 0; i < 300; i++) {
      const x = rnd() * 640, y = rnd() * 480;
      p1.push([x, y]);
      const [u, v] = applyH(H, x, y);
      p2.push(i % 10 < 3 ? [rnd() * 640, rnd() * 480] : [u + (rnd() - 0.5) * 0.6, v + (rnd() - 0.5) * 0.6]);
    }
    const r = ransacHomography(p1, p2, { threshold: 2 });
    expect(r.H).not.toBeNull();
    const nIn = r.inliers.filter(Boolean).length;
    expect(nIn).toBeGreaterThan(200);
    let max = 0;
    for (let y = 0; y <= 480; y += 60) for (let x = 0; x <= 640; x += 80) {
      const a = applyH(H, x, y), b = applyH(r.H!, x, y);
      max = Math.max(max, Math.hypot(a[0] - b[0], a[1] - b[1]));
    }
    expect(max).toBeLessThan(0.5);
  });
});

describe('trackers on a clean sample with a known pure shift', () => {
  const dx = 17, dy = -9;
  for (const [name, run] of TRACKERS) {
    it(`${name} recovers the shift within 1 px`, async () => {
      const g = sample();
      const [a, b] = shiftedPair(g, dx, dy);
      const res = await run(a, b);
      const e = evaluate(res, a.w, a.h, (x, y) => [x + dx, y + dy]);
      console.log(`${name}: ${res.kp1.length} / ${res.kp2.length} keypoints, ${e.matches} matches, ${e.inliers} inliers, error ${e.error.toFixed(3)} px, ${res.ms.toFixed(0)} ms`);
      expect(e.H).not.toBeNull();
      expect(e.inliers).toBeGreaterThanOrEqual(20);
      const [cx, cy] = applyH(e.H!, a.w / 2, a.h / 2);
      expect(Math.hypot(cx - a.w / 2 - dx, cy - a.h / 2 - dy)).toBeLessThan(1);
      expect(e.error).toBeLessThan(1); // mean over a grid of the image
    }, 60_000);
  }

  it('ORB is rotation invariant: 15 degrees still matches', () => {
    const g = sample();
    const a = crop(g, 80, 60, 400, 300);
    // rotate the photo about the crop centre by bilinear resampling
    const th = (15 * Math.PI) / 180, c = Math.cos(th), s = Math.sin(th);
    const b: Gray = { w: a.w, h: a.h, data: new Float32Array(a.w * a.h) };
    const cx = 80 + a.w / 2, cy = 60 + a.h / 2;
    const at = (x: number, y: number) => {
      const x0 = Math.floor(x), y0 = Math.floor(y), tx = x - x0, ty = y - y0;
      const p = (xx: number, yy: number) => g.data[Math.min(Math.max(yy, 0), g.h - 1) * g.w + Math.min(Math.max(xx, 0), g.w - 1)];
      return (p(x0, y0) * (1 - tx) + p(x0 + 1, y0) * tx) * (1 - ty) + (p(x0, y0 + 1) * (1 - tx) + p(x0 + 1, y0 + 1) * tx) * ty;
    };
    for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++) {
      const u = x + 80 - cx, v = y + 60 - cy;
      b.data[y * a.w + x] = at(cx + c * u + s * v, cy - s * u + c * v);
    }
    const truth = (x: number, y: number): [number, number] => {
      const u = x - a.w / 2, v = y - a.h / 2;
      return [a.w / 2 + c * u - s * v, a.h / 2 + s * u + c * v];
    };
    const e = evaluate(orbTrack(a, b), a.w, a.h, truth);
    console.log(`ORB 15 deg: ${e.matches} matches, ${e.inliers} inliers, error ${e.error.toFixed(2)} px`);
    expect(e.inliers).toBeGreaterThanOrEqual(15);
    expect(e.error).toBeLessThan(2);
  });
});

describe('KLT', () => {
  it('converges on a synthetic shifted Gaussian blob (subpixel)', () => {
    const w = 96, h = 96, sig = 6;
    const blob = (cx: number, cy: number): Gray => {
      const d = new Float32Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d[y * w + x] = 0.1 + 0.8 * Math.exp(-((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2) / (2 * sig * sig));
      return { w, h, data: d };
    };
    const a = blob(48, 48), b = blob(48 + 3.3, 48 - 2.6);
    const r = lkTrack(a, b, [[48, 48], [45, 50]]);
    for (let i = 0; i < 2; i++) {
      expect(r.status[i]).toBe(true);
      expect(Math.abs(r.points[i][0] - (i ? 45 : 48) - 3.3)).toBeLessThan(0.05);
      expect(Math.abs(r.points[i][1] - (i ? 50 : 48) + 2.6)).toBeLessThan(0.05);
    }
  });
});
