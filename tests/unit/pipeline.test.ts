import { describe, expect, it } from 'vitest';
import {
  DEFAULT_SENSOR, DEFAULT_UNPROCESS, demosaicBilinear, demosaicMHC, electrons, gaussPair, gaussianMtf, makePsf,
  mat3Inverse, mat3Mul, mosaic, mtfFromKernel, mulberry32, processPixel, psfKernel, sensorPixel, srgbToLinear,
  linearToSrgb, invSmoothstepTone, smoothstepTone, CAM_TO_SRGB, type Vec3,
} from '../../src/pipeline/math';

describe('colour maths', () => {
  it('sRGB transfer function round-trips', () => {
    for (let v = 0; v <= 1; v += 0.01) expect(linearToSrgb(srgbToLinear(v))).toBeCloseTo(v, 10);
  });
  it('tone curve inverse is exact on [0,1]', () => {
    for (let v = 0; v <= 1; v += 0.01) expect(smoothstepTone(invSmoothstepTone(v))).toBeCloseTo(v, 10);
  });
  it('CCM inverse times CCM is identity', () => {
    const I = mat3Mul(CAM_TO_SRGB, mat3Inverse(CAM_TO_SRGB));
    I.forEach((v, i) => expect(v).toBeCloseTo(i % 4 === 0 ? 1 : 0, 12));
  });
  it('unprocess then process round-trips sRGB pixels (Brooks et al. 2019)', async () => {
    const { unprocessPixel } = await import('../../src/pipeline/math');
    const rnd = mulberry32(3);
    let max = 0;
    for (let i = 0; i < 20000; i++) {
      const c: Vec3 = [rnd(), rnd(), rnd()];
      const back = processPixel(unprocessPixel(c, DEFAULT_UNPROCESS), DEFAULT_UNPROCESS);
      for (let k = 0; k < 3; k++) max = Math.max(max, Math.abs(back[k] - c[k]));
    }
    expect(max).toBeLessThan(1e-6);
  });
});

describe('noise model', () => {
  const N = 200_000;
  function stats(f: (i: number) => number) {
    let s = 0, s2 = 0;
    for (let i = 0; i < N; i++) { const v = f(i); s += v; s2 += v * v; }
    const m = s / N;
    return { mean: m, var: s2 / N - m * m };
  }
  it('hash Gaussian is standard normal', () => {
    const a = stats((i) => gaussPair(i % 1000, (i / 1000) | 0, 9)[0]);
    const b = stats((i) => gaussPair(i % 1000, (i / 1000) | 0, 9)[1]);
    for (const s of [a, b]) { expect(Math.abs(s.mean)).toBeLessThan(0.01); expect(s.var).toBeGreaterThan(0.98); expect(s.var).toBeLessThan(1.02); }
  });
  it('shot noise variance equals the mean signal in electrons, read noise adds in quadrature', () => {
    const p = { ...DEFAULT_SENSOR, bits: 16, blackLevel: 0.25, gain: 1 };
    for (const v of [0.02, 0.1, 0.4]) {
      const e = electrons(v, p);
      const toE = (dn: number) => ((dn - p.blackLevel) / (1 - p.blackLevel)) * p.fullWell;
      const shot = stats((i) => toE(sensorPixel(v, i % 1000, (i / 1000) | 0, 5, { ...p, read: false })));
      expect(Math.abs(shot.mean - e) / e).toBeLessThan(0.01);
      expect(Math.abs(shot.var - e) / e).toBeLessThan(0.03);
      const both = stats((i) => toE(sensorPixel(v, i % 1000, (i / 1000) | 0, 5, p)));
      const expected = e + p.readNoise ** 2;
      expect(Math.abs(both.var - expected) / expected).toBeLessThan(0.03);
    }
  });
  it('read noise alone has the configured rms in the dark', () => {
    const p = { ...DEFAULT_SENSOR, bits: 16, blackLevel: 0.25, readNoise: 8 };
    const s = stats((i) => ((sensorPixel(0, i % 1000, (i / 1000) | 0, 1, p) - p.blackLevel) / (1 - p.blackLevel)) * p.fullWell);
    expect(Math.abs(Math.sqrt(s.var) - 8) / 8).toBeLessThan(0.02);
  });
  it('quantises to the bit depth', () => {
    const p = { ...DEFAULT_SENSOR, bits: 8, shot: false, read: false };
    const v = sensorPixel(0.3, 1, 2, 3, p) * 255;
    expect(Math.abs(v - Math.round(v))).toBeLessThan(1e-9);
  });
});

describe('demosaic', () => {
  const w = 64, h = 48;
  function image(f: (x: number, y: number, c: number) => number) {
    const a = new Float32Array(w * h * 3);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) a[(y * w + x) * 3 + c] = f(x, y, c);
    return a;
  }
  function err(a: Float32Array, b: Float32Array) {
    let s = 0, n = 0;
    for (let y = 3; y < h - 3; y++) for (let x = 3; x < w - 3; x++) for (let c = 0; c < 3; c++) { const i = (y * w + x) * 3 + c; s += (a[i] - b[i]) ** 2; n++; }
    return Math.sqrt(s / n);
  }
  it('bilinear reproduces a flat colour exactly', () => {
    const img = image((_x, _y, c) => [0.2, 0.5, 0.7][c]);
    expect(err(demosaicBilinear(mosaic(img, w, h), w, h), img)).toBeLessThan(1e-6);
  });
  it('MHC reproduces a flat colour and beats bilinear on a smooth colourful image', () => {
    const flat = image((_x, _y, c) => [0.2, 0.5, 0.7][c]);
    expect(err(demosaicMHC(mosaic(flat, w, h), w, h), flat)).toBeLessThan(1e-6);
    // natural images have strongly correlated colour channels, which MHC exploits
    const img = image((x, y, c) => [0.9, 0.7, 0.5][c] * (0.5 + 0.4 * Math.sin(x * 0.7) * Math.cos(y * 0.6)) + 0.05 * c);
    const raw = mosaic(img, w, h);
    const eB = err(demosaicBilinear(raw, w, h), img), eM = err(demosaicMHC(raw, w, h), img);
    expect(eM).toBeLessThan(eB);
  });
});

describe('optics: PSF and MTF', () => {
  it('PSF kernels are normalised', () => {
    const psf = makePsf({ defocus: 3, sigma: 0.7, chromaLong: 1, chromaLat: 0 });
    for (const ch of psf.channels) expect(ch.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
  });
  for (const sigma of [0.8, 1.5, 2.5]) {
    it(`MTF of a Gaussian PSF (sigma ${sigma}) matches exp(-2 pi^2 sigma^2 f^2) within 2%`, () => {
      const r = Math.ceil(5 * sigma);
      const k = psfKernel(0, sigma, r);
      const mtf = mtfFromKernel(k, 2 * r + 1, 256);
      let worst = 0;
      for (let i = 0; i < mtf.freq.length; i++) worst = Math.max(worst, Math.abs(mtf.value[i] - gaussianMtf(mtf.freq[i], sigma)));
      expect(worst).toBeLessThan(0.02);
      // analytic MTF50: f = sqrt(ln 2 / (2 pi^2 sigma^2))
      const f50 = Math.sqrt(Math.LN2 / (2 * Math.PI ** 2 * sigma ** 2));
      if (f50 < 0.5) expect(Math.abs(mtf.mtf50 - f50) / f50).toBeLessThan(0.02);
    });
  }
  it('a sharp lens has MTF 1 at all frequencies', () => {
    const mtf = mtfFromKernel(psfKernel(0, 0, 0), 1, 64);
    for (const v of mtf.value) expect(v).toBeCloseTo(1, 9);
  });
  it('defocus disc MTF has its first zero near 3.8317 / (2 pi R)', () => {
    const R = 6;
    const k = psfKernel(R, 0, R + 1);
    const mtf = mtfFromKernel(k, 2 * R + 3, 512);
    const f0 = 3.8317 / (2 * Math.PI * R);
    let fmin = 0, vmin = 1;
    for (let i = 0; i < mtf.freq.length; i++) if (mtf.freq[i] < 0.15 && mtf.value[i] < vmin) { vmin = mtf.value[i]; fmin = mtf.freq[i]; }
    expect(Math.abs(fmin - f0) / f0).toBeLessThan(0.05);
  });
});
