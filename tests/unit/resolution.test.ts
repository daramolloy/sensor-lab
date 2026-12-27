import { describe, expect, it } from 'vitest';
import {
  RES_FACTORS, binImage, nyquist, readoutSensor, readoutPixelMtf, sensorSize, skipImage,
} from '../../src/pipeline/resolution';
import { sinc } from '../../src/pipeline/camera';
import { DEFAULT_SENSOR, electrons, inputReadNoise, mulberry32 } from '../../src/pipeline/math';
import { DEFAULTS } from '../../src/pipeline/params';

/** A horizontal cosine of frequency f (cycles/px) already integrated over each full pixel, as a camera records it. */
function pattern(w: number, h: number, f: number, phase = 0.3): Float32Array {
  const img = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = 0.5 + 0.4 * sinc(f) * Math.cos(2 * Math.PI * f * (x + 0.5) + phase);
    img.set([v, v, v, 1], (y * w + x) * 4);
  }
  return img;
}

/** Amplitude of the cosine at frequency f (cycles per output sample) on row 0, by least squares. */
function amplitude(img: Float32Array, w: number, f: number, x0: (x: number) => number): number {
  let cc = 0, ss = 0, cs = 0, vc = 0, vs = 0, m = 0;
  for (let x = 0; x < w; x++) m += img[x * 4];
  m /= w;
  for (let x = 0; x < w; x++) {
    const t = 2 * Math.PI * f * x0(x), c = Math.cos(t), s = Math.sin(t), v = img[x * 4] - m;
    cc += c * c; ss += s * s; cs += c * s; vc += v * c; vs += v * s;
  }
  const det = cc * ss - cs * cs;
  const a = (vc * ss - vs * cs) / det, b = (vs * cc - vc * cs) / det;
  return Math.hypot(a, b) / 0.4;
}

describe('sensor resolution: binned and skipped readout', () => {
  it('sizes and pitch follow 1x, 1/2, 1/4, 1/8 and stay even for the Bayer pattern', () => {
    expect(RES_FACTORS).toEqual([1, 2, 4, 8]);
    for (const k of RES_FACTORS) {
      const [w, h] = sensorSize(640, 426, k);
      expect(w % 2).toBe(0); expect(h % 2).toBe(0);
      expect(Math.abs(w - 640 / k)).toBeLessThan(2);
      expect(nyquist(k)).toBeCloseTo(0.5 / k, 12);
    }
  });

  it('pixel MTF matches the analytic sinc within 2 % (binned k x k pixels measured on a pixel-integrated cosine)', () => {
    for (const k of [1, 2, 4, 8]) {
      const W = 1024;
      for (const fs of [0.05, 0.15, 0.25, 0.35, 0.45]) {
        const f = fs / k; // cycles per full-resolution pixel, below the binned Nyquist 0.5/k
        // whole periods across the row so the fit is clean
        const fr = Math.round(f * W) / W;
        const img = pattern(W, 2 * k, fr);
        const [bw] = sensorSize(W, 2 * k, k);
        const bin = binImage(img, W, 2 * k, k);
        // total aperture: one full pixel (already in the pattern) times the k-pixel bin = a box of k pixels
        const measured = amplitude(bin, bw, fr, (x) => x * k + k / 2);
        const analytic = Math.abs(sinc(fr * k));
        expect(Math.abs(measured - analytic), `k ${k} f ${fr.toFixed(4)}`).toBeLessThan(0.02 * Math.max(analytic, 0.05) + 1e-3);
        expect(readoutPixelMtf(fr, k, 'binned', 1)).toBeCloseTo(analytic, 10);
      }
    }
    // with a fill factor, k pixels of width fill: sinc(f fill) x the k-tap comb
    const f = 0.1, k = 4, fill = 0.6;
    const comb = Math.sin(Math.PI * f * k) / (k * Math.sin(Math.PI * f));
    expect(readoutPixelMtf(f, k, 'binned', fill)).toBeCloseTo(Math.abs(sinc(f * fill) * comb), 12);
    expect(readoutPixelMtf(f, k, 'skipped', fill)).toBeCloseTo(Math.abs(sinc(f * fill)), 12);
  });

  it('binning preserves mean intensity', () => {
    const rnd = mulberry32(5);
    const w = 128, h = 96;
    const img = new Float32Array(w * h * 4).map(() => rnd());
    for (const k of RES_FACTORS) {
      const [bw, bh] = sensorSize(w, h, k);
      const b = binImage(img, w, h, k);
      expect(b.length).toBe(bw * bh * 4);
      for (let c = 0; c < 3; c++) {
        let m0 = 0, m1 = 0;
        for (let i = c; i < img.length; i += 4) m0 += img[i];
        for (let i = c; i < b.length; i += 4) m1 += b[i];
        expect(m1 / (bw * bh)).toBeCloseTo(m0 / (w * h), 6);
      }
    }
  });

  it('skipping aliases a test pattern above Nyquist; binning suppresses it', () => {
    const W = 1024, k = 2, f = 0.375; // above the new Nyquist 0.25 cycles per full pixel
    const img = pattern(W, 2, Math.round(f * W) / W);
    const [bw] = sensorSize(W, 2, k);
    const skip = skipImage(img, W, 2, k), bin = binImage(img, W, 2, k);
    const alias = Math.abs(0.5 / k * 2 - f); // folds to 1/k - f = 0.125 cycles per full pixel
    const xs = (x: number) => x * k + k / 2;
    const aSkip = amplitude(skip, bw, alias, xs), aBin = amplitude(bin, bw, alias, xs);
    console.log(`alias at ${alias} cy/px: skipped ${aSkip.toFixed(3)}, binned ${aBin.toFixed(3)}`);
    // the skipped image shows a strong false pattern at the alias frequency, as strong as the original
    // (the pattern's own modulation is sinc(f) = 0.78 after the full-pixel aperture; skipping keeps all of it)
    expect(Math.abs(aSkip - Math.abs(sinc(f)))).toBeLessThan(0.01);
    expect(aSkip).toBeGreaterThan(0.75);
    // binning keeps only sinc(f) x cos(pi f) = 0.30 of it
    expect(aBin).toBeLessThan(0.35);
  });

  it('a binned pixel collects k^2 the light (SNR x k); a skipped one does not', () => {
    const s = { ...DEFAULT_SENSOR, light: 0.05 };
    const snr = (p: typeof s) => { const e = electrons(0.5, p); return e / Math.sqrt(e + inputReadNoise(p) ** 2); };
    const base = snr(s);
    const b4 = readoutSensor(s, 4, 'binned'), s4 = readoutSensor(s, 4, 'skipped');
    expect(b4.fullWell).toBe(s.fullWell * 16);
    expect(snr(b4) / base).toBeGreaterThan(3.5);
    expect(snr(s4)).toBeCloseTo(base, 9);
    expect(DEFAULTS.sensor.res).toBe(1);
    expect(DEFAULTS.sensor.readout).toBe('binned');
  });
});
