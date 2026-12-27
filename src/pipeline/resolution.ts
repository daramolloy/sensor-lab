// Sensor resolution: the same sensor area read out with 1/k of the pixels per axis.
//   binned:  each output pixel is the mean of a k x k block of the optical image (a pixel k times
//            larger: k^2 the light and full well, one read). Its aperture is k pixels wide, so its
//            MTF is sinc(f k) and it removes most detail above the new Nyquist frequency.
//   skipped: every k-th pixel is read and the rest are dropped. The aperture stays one small pixel
//            (MTF sinc(f)), so detail above the new Nyquist folds back as aliasing and jagged edges.
// CPU reference of the GPU 'resample' pass; f is in cycles per full-resolution pixel throughout.
import { sinc } from './camera';
import type { SensorParams } from './math';

export type Readout = 'binned' | 'skipped';
export const RES_FACTORS = [1, 2, 4, 8] as const;

/** Output size for factor k: floor(w / k), rounded down to even so the Bayer pattern stays whole. */
export function sensorSize(w: number, h: number, k: number): [number, number] {
  const e = (v: number) => Math.max(2, Math.floor(v / k / 2) * 2);
  return k === 1 ? [w, h] : [e(w), e(h)];
}

/** Nyquist frequency of the read-out grid, cycles per full-resolution pixel. */
export function nyquist(k: number): number {
  return 0.5 / k;
}

/** Index of the full-resolution pixel a skipped readout keeps for output pixel i. */
export const skipIndex = (i: number, k: number) => i * k + (k >> 1);

export function binImage(img: Float32Array, w: number, h: number, k: number): Float32Array {
  const [bw, bh] = sensorSize(w, h, k);
  const out = new Float32Array(bw * bh * 4);
  const n = k * k;
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    const o = (y * bw + x) * 4;
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) {
      const s = ((y * k + j) * w + x * k + i) * 4;
      out[o] += img[s]; out[o + 1] += img[s + 1]; out[o + 2] += img[s + 2];
    }
    out[o] /= n; out[o + 1] /= n; out[o + 2] /= n; out[o + 3] = 1;
  }
  return out;
}

export function skipImage(img: Float32Array, w: number, h: number, k: number): Float32Array {
  const [bw, bh] = sensorSize(w, h, k);
  const out = new Float32Array(bw * bh * 4);
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    const s = (Math.min(skipIndex(y, k), h - 1) * w + Math.min(skipIndex(x, k), w - 1)) * 4;
    out.set([img[s], img[s + 1], img[s + 2], 1], (y * bw + x) * 4);
  }
  return out;
}

/**
 * Pixel-aperture MTF of the readout. Binned: k neighbouring apertures of width `fill`
 * summed, sinc(f fill) x sin(pi f k) / (k sin(pi f)), which is sinc(f k) at fill 1.
 * Skipped: one aperture, sinc(f fill).
 */
export function readoutPixelMtf(f: number, k: number, readout: Readout, fill: number): number {
  const one = sinc(f * fill);
  if (k === 1 || readout === 'skipped') return Math.abs(one);
  const s = Math.sin(Math.PI * f);
  const comb = Math.abs(s) < 1e-12 ? 1 : Math.sin(Math.PI * f * k) / (k * s);
  return Math.abs(one * comb);
}

/** Sensor model for the read-out pixel: binning sums k^2 photosites' charge (light and full well x k^2, one read). */
export function readoutSensor(p: SensorParams, k: number, readout: Readout): SensorParams {
  if (k === 1 || readout === 'skipped') return p;
  return { ...p, light: p.light * k * k, fullWell: p.fullWell * k * k };
}
