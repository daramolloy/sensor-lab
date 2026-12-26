// Regression tests for the user review of 26 Dec: scene light, exposure time and
// analogue gain, and highlight clipping through white balance.
import { describe, expect, it } from 'vitest';
import {
  AS_SHOT_WB, CAM_TO_SRGB, T_REF_MS, type SensorParams, type Vec3, demosaicMHC, electrons, inputReadNoise, mosaic,
  processPixel, sensorPixel, unprocessPixel, whiteBalanceRaw,
} from '../../src/pipeline/math';
import { DEFAULTS, PRESETS, clone, digitalGain, exposureInfo, sensorModel, wbGains } from '../../src/pipeline/params';

const N = 100_000;
function rawStats(v: number, p: SensorParams) {
  let s = 0, s2 = 0;
  for (let i = 0; i < N; i++) {
    const x = ((sensorPixel(v, i % 1000, (i / 1000) | 0, 3, p) - p.blackLevel) / (1 - p.blackLevel));
    s += x; s2 += x * x;
  }
  const mean = s / N;
  return { mean, sd: Math.sqrt(Math.max(s2 / N - mean * mean, 0)) };
}
const sensor = (o: Partial<typeof DEFAULTS.sensor>) => ({ ...clone(DEFAULTS).sensor, bits: 16, ...o });

describe('review 1: scene light scales the photon signal', () => {
  it('a darker scene with fixed exposure time and gain gives a darker raw image with more relative noise', () => {
    let prev = { mean: Infinity, cv: 0 };
    for (const light of [0, -0.5, -1, -1.5, -2]) {
      const st = rawStats(0.3, sensorModel(sensor({ light })));
      const cv = st.sd / st.mean;
      expect(st.mean).toBeLessThan(prev.mean);
      expect(cv).toBeGreaterThan(prev.cv);
      if (prev.mean !== Infinity) expect(Math.abs(st.mean / prev.mean - Math.pow(10, -0.5))).toBeLessThan(0.03);
      prev = { mean: st.mean, cv };
    }
  });

  it('no hidden normalisation: ISP digital gain ignores scene light, exposure time and gain when AE is off', () => {
    expect(DEFAULTS.sensor.ae).toBe(false);
    for (const light of [0, -1, -2]) for (const exposureMs of [1, 4, 30]) for (const gain of [1, 4, 16]) {
      const p = clone(DEFAULTS);
      Object.assign(p.sensor, { light, exposureMs, gain });
      expect(digitalGain(p)).toBe(1);
      p.isp.gainEv = 1;
      expect(digitalGain(p)).toBe(2);
    }
  });

  it('no preset hides an auto exposure', () => {
    for (const p of PRESETS) expect(p.params.sensor.ae, p.id).toBe(false);
  });

  it('auto exposure, when switched on, lengthens the exposure first, then adds gain, to hit the reference', () => {
    const bright = exposureInfo(sensor({ light: -0.5, ae: true }));
    expect(bright.gain).toBe(1);
    expect(Math.abs(bright.exposureMs - T_REF_MS * Math.pow(10, 0.5))).toBeLessThan(1e-6);
    expect(Math.abs(bright.ev)).toBeLessThan(1e-6);
    const night = exposureInfo(sensor({ light: -1.85, ae: true }));
    expect(night.exposureMs).toBeLessThanOrEqual(33.4);
    expect(night.gain).toBeGreaterThan(1);
    expect(Math.abs(night.ev)).toBeLessThan(1e-6);
    // the slider values are ignored only while AE is on
    const manual = exposureInfo(sensor({ light: -1.85, ae: false, exposureMs: 4, gain: 1 }));
    expect(manual.exposureMs).toBe(4);
    expect(manual.ev).toBeLessThan(-6);
  });
});

describe('review 2: exposure time and analogue gain', () => {
  it('signal electrons scale with scene light x exposure time and not with gain', () => {
    const e0 = electrons(0.5, sensorModel(sensor({})));
    expect(electrons(0.5, sensorModel(sensor({ exposureMs: 2 * T_REF_MS })))).toBeCloseTo(2 * e0, 6);
    expect(electrons(0.5, sensorModel(sensor({ light: -1 })))).toBeCloseTo(0.1 * e0, 6);
    expect(electrons(0.5, sensorModel(sensor({ gain: 4 })))).toBeCloseTo(e0, 6);
  });

  it('analogue gain amplifies the signal and its shot noise in DN', () => {
    const p1 = sensorModel(sensor({ light: -1, read: false }));
    const p4 = sensorModel(sensor({ light: -1, read: false, gain: 4 }));
    const a = rawStats(0.1, p1), b = rawStats(0.1, p4);
    expect(Math.abs(b.mean / a.mean - 4)).toBeLessThan(0.02);
    expect(Math.abs(b.sd / a.sd - 4)).toBeLessThan(0.05);
  });

  it('higher gain lowers the input-referred read noise (gain comes before the ADC noise)', () => {
    const rn = DEFAULTS.sensor.readNoise;
    expect(inputReadNoise(sensorModel(sensor({ gain: 1 })))).toBeCloseTo(rn, 9);
    let prev = Infinity;
    for (const gain of [1, 2, 4, 8, 16]) {
      const p = sensorModel(sensor({ gain, shot: false }));
      const st = rawStats(0, { ...p, blackLevel: 0.25 });
      const eRms = (st.sd * p.fullWell) / gain; // back to electrons
      expect(Math.abs(eRms - inputReadNoise(p)) / inputReadNoise(p)).toBeLessThan(0.03);
      expect(eRms).toBeLessThan(prev);
      prev = eRms;
    }
    expect(inputReadNoise(sensorModel(sensor({ gain: 16 })))).toBeLessThan(0.7 * rn);
  });

  it('higher gain clips earlier, at full well / gain electrons', () => {
    const fw = DEFAULTS.sensor.fullWell;
    const v = 0.5; // half of full well at the reference exposure
    const g1 = sensorModel(sensor({ shot: false, read: false }));
    const g4 = sensorModel(sensor({ shot: false, read: false, gain: 4 }));
    expect(electrons(v, g1)).toBeCloseTo(0.5 * fw, 6);
    expect(rawStats(v, g1).mean).toBeCloseTo(0.5, 3);
    expect(rawStats(v, g4).mean).toBeCloseTo(1, 6);
    expect(exposureInfo(sensor({ gain: 4 })).clipElectrons).toBeCloseTo(fw / 4, 6);
  });

  it('a pixel cannot hold more than the full well, whatever the exposure', () => {
    const p = sensorModel(sensor({ exposureMs: 100, read: false }));
    expect(rawStats(0.8, p).mean).toBe(1);
  });

  it('effective exposure value is log2(light x time / t_ref x gain)', () => {
    const info = exposureInfo(sensor({ light: -1, exposureMs: 2 * T_REF_MS, gain: 2 }));
    expect(info.ev).toBeCloseTo(Math.log2(0.1 * 2 * 2), 9);
    expect(exposureInfo(sensor({})).ev).toBe(0);
  });

  it('a bigger full well with the same light gives a darker raw at unity gain (it only adds headroom)', () => {
    const small = rawStats(0.3, sensorModel(sensor({ fullWell: 8000, read: false, shot: false })));
    const big = rawStats(0.3, sensorModel(sensor({ fullWell: 24000, read: false, shot: false })));
    expect(big.mean).toBeLessThan(small.mean);
    expect(big.mean / small.mean).toBeCloseTo(8000 / 24000, 3);
  });
});

describe('review 3: blown highlights go white, never pink', () => {
  const W = 16, H = 16;
  function flatField(rgb: Vec3, over: number, o: Partial<typeof DEFAULTS.sensor>, wb: Vec3, clip = true) {
    const cam = unprocessPixel(rgb).map((c) => c * over) as Vec3;
    const img = new Float32Array(W * H * 3);
    for (let i = 0; i < W * H; i++) img.set(cam, i * 3);
    const sp = sensorModel(sensor({ bits: 12, ...o }));
    const m = mosaic(img, W, H);
    const raw = m.map((v, i) => sensorPixel(v, i % W, (i / W) | 0, 11, sp));
    const wbd = whiteBalanceRaw(raw, W, H, wb, sp.blackLevel, clip);
    const dm = demosaicMHC(wbd, W, H);
    const c = 8 * W + 8;
    return processPixel([dm[c * 3], dm[c * 3 + 1], dm[c * 3 + 2]], { ccm: CAM_TO_SRGB, wb: [1, 1, 1], tone: true });
  }

  it('a saturated flat field ends up neutral white for any WB shift and gain', () => {
    for (const shift of [-1, 0, 1]) for (const gain of [1, 4, 16]) for (const rgb of [[1, 1, 1], [0.9, 0.85, 0.8], [0.6, 0.9, 0.95]] as Vec3[]) {
      const p = clone(DEFAULTS);
      p.isp.wbShift = shift;
      const out = flatField(rgb, 32, { gain }, wbGains(p));
      const spread = Math.max(...out) - Math.min(...out);
      expect(spread, `shift ${shift} gain ${gain} rgb ${rgb}: ${out}`).toBeLessThan(1e-6);
      expect(Math.min(...out)).toBeGreaterThan(0.999);
    }
  });

  it('without the white-point clip the same field turns magenta (the bug the clip fixes)', () => {
    const out = flatField([1, 1, 1], 8, {}, AS_SHOT_WB, false);
    expect(out[0] - out[1]).toBeGreaterThan(0.1);
    expect(out[2] - out[1]).toBeGreaterThan(0.1);
  });

  it('the clip leaves unsaturated colours alone', () => {
    const rgb: Vec3 = [0.7, 0.3, 0.2];
    const a = flatField(rgb, 1, { shot: false, read: false, bits: 16 }, AS_SHOT_WB, true);
    const b = flatField(rgb, 1, { shot: false, read: false, bits: 16 }, AS_SHOT_WB, false);
    for (let k = 0; k < 3; k++) expect(a[k]).toBeCloseTo(b[k], 9);
    for (let k = 0; k < 3; k++) expect(Math.abs(a[k] - rgb[k])).toBeLessThan(0.01);
  });
});
