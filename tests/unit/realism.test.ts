// Realism pass (26 Dec): thin-lens camera, diffraction, pixel aperture, field-dependent PSF,
// lens droplets as refracting caps, rain streaks and the far-rain veil.
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CAMERA, WAVELENGTH_NM, airyCutoff, airyKernel, airyMtf, blurCirclePx, capSlope, dropSampleOffsetPx,
  fallSpeed, fieldSigmas, pixelMtf, rainExtinction, rainLayers, rainVeil, refractDeviation, streakLengthPx,
  systemMtf, vignetting, type Camera,
} from '../../src/pipeline/camera';
import { makePsf, mtfFromKernel, psfKernel, type OpticsParams } from '../../src/pipeline/math';

/** 10-90 % rise distance (px) of the edge spread function of a square kernel along x. */
function edgeWidth(kernel: Float32Array | Float64Array, size: number): number {
  const lsf = new Float64Array(size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) lsf[x] += kernel[y * size + x];
  let acc = 0;
  const esf = Array.from(lsf, (v) => (acc += v));
  const at = (t: number) => {
    for (let i = 0; i < size; i++) if (esf[i] >= t) {
      const prev = i ? esf[i - 1] : 0;
      return i - 1 + (t - prev) / (esf[i] - prev);
    }
    return size;
  };
  return at(0.9) - at(0.1);
}

describe('thin-lens camera', () => {
  it('blur circle is zero at the focus distance and grows towards the lens', () => {
    const c = DEFAULT_CAMERA;
    expect(blurCirclePx(c, c.focusM)).toBeCloseTo(0, 9);
    expect(blurCirclePx(c, 0.5)).toBeGreaterThan(blurCirclePx(c, 1));
    // closing the aperture shrinks it in proportion to 1/N
    const f8: Camera = { ...c, fNumber: c.fNumber * 4 };
    expect(blurCirclePx(f8, 0.005) / blurCirclePx(c, 0.005)).toBeCloseTo(0.25, 6);
  });
});

describe('diffraction and pixel aperture', () => {
  for (const ln of [3, 4.5]) {
    it(`Airy kernel MTF matches the analytic circular-aperture MTF within 2 % (lambda N = ${ln} px)`, () => {
      const cut = 1 / ln; // cycles per pixel
      const r = 64;
      const k = airyKernel(cut, r);
      const mtf = mtfFromKernel(k, 2 * r + 1, 512);
      let worst = 0;
      for (let i = 0; i < mtf.freq.length; i++) worst = Math.max(worst, Math.abs(mtf.value[i] - airyMtf(mtf.freq[i], cut)));
      expect(worst).toBeLessThan(0.02);
    });
  }
  it('analytic Airy MTF: 1 at 0, 0 at the cutoff 1/(lambda N), known midpoint', () => {
    expect(airyMtf(0, 1)).toBeCloseTo(1, 12);
    expect(airyMtf(1, 1)).toBeCloseTo(0, 12);
    expect(airyMtf(0.5, 1)).toBeCloseTo((2 / Math.PI) * (Math.acos(0.5) - 0.5 * Math.sqrt(0.75)), 12);
  });
  it('cutoff in cycles/px follows wavelength, f-number and pixel pitch', () => {
    const c = DEFAULT_CAMERA;
    expect(airyCutoff(c, 540)).toBeCloseTo((c.pixelUm * 1e-3) / (540e-6 * c.fNumber), 9);
    expect(airyCutoff(c, WAVELENGTH_NM[0])).toBeLessThan(airyCutoff(c, WAVELENGTH_NM[2])); // red blurs more
  });
  it('pixel-aperture MTF matches sinc(f x fill) from a supersampled box', () => {
    for (const fill of [1, 0.7]) {
      const S = 16; // sub-samples per pixel
      const n = 512, width = Math.round(fill * S), size = width % 2 ? width : width + 1;
      const k = new Float64Array(size * size);
      const off = (size - width) / 2;
      for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
        const wx = x >= off && x < off + width ? 1 : 0, wy = y >= off && y < off + width ? 1 : 0;
        k[y * size + x] = wx * wy;
      }
      // compare along the axis (the 2D sinc is separable, not radial)
      const m = mtfFromKernel(k, size, n);
      for (const fpx of [0.1, 0.25, 0.4]) {
        const bin = Math.round((fpx / S) * n);
        const f = (bin / n) * S;
        const a = pixelMtf(f, width / S);
        // radial average over a ring mixes directions; check the 1D slice instead
        const lsf = new Float64Array(n);
        for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) lsf[x] += k[y * size + x];
        let re = 0, im = 0, dc = 0;
        for (let x = 0; x < size; x++) { re += lsf[x] * Math.cos((2 * Math.PI * bin * (x - (size - 1) / 2)) / n); im += lsf[x] * Math.sin((2 * Math.PI * bin * (x - (size - 1) / 2)) / n); dc += lsf[x]; }
        expect(Math.abs(Math.hypot(re, im) / dc - a)).toBeLessThan(0.01);
      }
      expect(m.value[0]).toBeCloseTo(1, 9);
    }
  });
  it('system MTF is the product of lens, diffraction and pixel factors', () => {
    const o: OpticsParams = { defocus: 1, sigma: 0.7, chromaLong: 0, chromaLat: 0 };
    const s = systemMtf(o, DEFAULT_CAMERA, { field: false, corner: 0, astig: 0 }, 'centre');
    for (let i = 0; i < s.freq.length; i += 7)
      expect(s.system[i]).toBeCloseTo(s.lens[i] * s.diffraction[i] * s.pixel[i], 9);
    expect(s.mtf50).toBeGreaterThan(0);
    expect(s.mtf50Lpmm).toBeCloseTo(s.mtf50 / (DEFAULT_CAMERA.pixelUm * 1e-3), 6);
  });
});

describe('field-dependent PSF', () => {
  it('the centre zone has no extra blur, so the centre PSF equals the old one when field effects are off', () => {
    expect(fieldSigmas(0, 2, 1)).toEqual([0, 0]);
    const o: OpticsParams = { defocus: 2, sigma: 0.9, chromaLong: 0.5, chromaLat: 0 };
    const a = makePsf(o), b = makePsf(o, { camera: DEFAULT_CAMERA, diffraction: false });
    expect(b.size).toBe(a.size);
    for (let c = 0; c < 3; c++) for (let i = 0; i < a.channels[c].length; i++) expect(b.channels[c][i]).toBe(a.channels[c][i]);
    // and the legacy kernel itself is unchanged
    const k = psfKernel(2, 0.9, a.radius);
    for (let i = 0; i < k.length; i++) expect(a.channels[1][i]).toBe(k[i]);
  });
  it('corner blur grows with field radius; astigmatism makes tangential and sagittal differ', () => {
    const [s0, t0] = fieldSigmas(0.5, 2, 1), [s1, t1] = fieldSigmas(1, 2, 1);
    expect(s1).toBeGreaterThan(s0);
    expect(t1).toBeGreaterThan(s1);
    expect(t0).toBeGreaterThan(s0);
    const [a, b] = fieldSigmas(1, 2, 0);
    expect(a).toBeCloseTo(b, 12);
  });
  it('cos^4 vignetting: 1 on axis, falls with field angle', () => {
    const c = DEFAULT_CAMERA;
    expect(vignetting(0, c)).toBe(1);
    const rpx = 300, th = Math.atan((rpx * c.pixelUm * 1e-3) / c.focalMm);
    expect(vignetting(rpx, c)).toBeCloseTo(Math.cos(th) ** 4, 12);
  });
  it('diffraction makes the PSF wider than the geometric one', () => {
    const o: OpticsParams = { defocus: 0, sigma: 0.7, chromaLong: 0, chromaLat: 0 };
    const geo = makePsf(o), dif = makePsf(o, { camera: { ...DEFAULT_CAMERA, fNumber: 8 }, diffraction: true });
    expect(edgeWidth(dif.channels[0], dif.size)).toBeGreaterThan(edgeWidth(geo.channels[0], geo.size));
    // red (610 nm) spreads more than blue (460 nm)
    expect(edgeWidth(dif.channels[0], dif.size)).toBeGreaterThan(edgeWidth(dif.channels[2], dif.size));
  });
});

describe('lens droplets', () => {
  it('with the default camera a drop edge is much softer than a scene edge', () => {
    const c = DEFAULT_CAMERA;
    const rb = blurCirclePx(c, c.glassMm * 1e-3) / 2; // disc radius of the drop defocus
    // a step blurred by a disc of radius R rises 10-90 % over about 1.3 R
    const r = Math.ceil(rb) + 1;
    const disc = psfKernel(rb, 0, r);
    const drop = edgeWidth(disc, 2 * r + 1);
    const lens = makePsf({ defocus: 0, sigma: 0.7, chromaLong: 0, chromaLat: 0 }, { camera: c, diffraction: true });
    const scene = edgeWidth(lens.channels[1], lens.size);
    console.log(`drop blur radius ${rb.toFixed(1)} px, drop edge ${drop.toFixed(1)} px vs scene edge ${scene.toFixed(2)} px`);
    expect(drop).toBeGreaterThan(10 * scene);
    // a small aperture brings drops closer to focus
    expect(blurCirclePx({ ...c, fNumber: 16 }, c.glassMm * 1e-3)).toBeLessThan(blurCirclePx(c, c.glassMm * 1e-3) / 5);
    // and so does a wide-angle (shorter) lens
    expect(blurCirclePx({ ...c, focalMm: c.focalMm / 2 }, c.glassMm * 1e-3)).toBeLessThan(blurCirclePx(c, c.glassMm * 1e-3));
  });
  it('contact angle 0 gives a flat film: no slope, no deviation, no distortion', () => {
    for (const rho of [0, 0.3, 0.7, 0.99]) {
      expect(capSlope(rho, 0)).toBe(0);
      expect(dropSampleOffsetPx(capSlope(rho, 0), DEFAULT_CAMERA)).toBe(0);
    }
  });
  it('a spherical cap refracts more towards its rim and totally reflects past the critical angle', () => {
    const c = DEFAULT_CAMERA;
    const o = [0.2, 0.5, 0.8].map((r) => dropSampleOffsetPx(capSlope(r, 40), c));
    expect(o[0]).toBeLessThan(o[1]);
    expect(o[1]).toBeLessThan(o[2]);
    // Snell at the water-air surface: sin(gamma) = 1.33 sin(alpha), deviation gamma - alpha
    const a = Math.atan(capSlope(0.5, 40));
    expect(refractDeviation(Math.tan(a))).toBeCloseTo(Math.asin(1.33 * Math.sin(a)) - a, 12);
    expect(Number.isNaN(refractDeviation(Math.tan((60 * Math.PI) / 180)))).toBe(true); // 1.33 sin 60 > 1
    // the rim slope equals tan(contact angle)
    expect(capSlope(1, 40)).toBeCloseTo(Math.tan((40 * Math.PI) / 180), 9);
  });
});

describe('rain', () => {
  it('fall speed is about 4-9 m/s over the drop sizes of rain', () => {
    expect(fallSpeed(1)).toBeGreaterThan(3.5);
    expect(fallSpeed(1)).toBeLessThan(4.5);
    expect(fallSpeed(4)).toBeGreaterThan(8.5);
    expect(fallSpeed(5)).toBeLessThan(9.65);
  });
  it('streak length is proportional to exposure time (and to 1/depth)', () => {
    const c = DEFAULT_CAMERA;
    const l4 = streakLengthPx(2, 1, c, 4), l16 = streakLengthPx(2, 1, c, 16);
    expect(l16 / l4).toBeCloseTo(4, 9);
    expect(streakLengthPx(2, 2, c, 16) / l16).toBeCloseTo(0.5, 9);
  });
  it('zero rain: no streaks and no veil; more rain: more streaks and more veil', () => {
    const c = DEFAULT_CAMERA;
    expect(rainExtinction(0)).toBe(0);
    expect(rainVeil(0)).toBe(1);
    expect(rainLayers(0, c, 12, 640, 480).every((l) => l.count === 0)).toBe(true);
    let prevT = 1, prevN = 0;
    for (const R of [2, 10, 25, 50, 100]) {
      const T = rainVeil(R), N = rainLayers(R, c, 12, 640, 480).reduce((a, l) => a + l.count, 0);
      expect(T).toBeLessThan(prevT);
      expect(N).toBeGreaterThan(prevN);
      prevT = T; prevN = N;
    }
    // Marshall-Palmer extinction at 25 mm/h is a few per km (visibility of order a km)
    expect(rainExtinction(25) * 1000).toBeGreaterThan(1);
    expect(rainExtinction(25) * 1000).toBeLessThan(6);
  });
  it('streaks conserve energy: a longer exposure spreads the same light over a longer, fainter streak', () => {
    const c = DEFAULT_CAMERA;
    const a = rainLayers(25, c, 4, 640, 480), b = rainLayers(25, c, 16, 640, 480);
    for (let i = 0; i < a.length; i++) {
      expect(b[i].lengthPx).toBeCloseTo(4 * a[i].lengthPx, 6);
      expect(b[i].energy).toBeCloseTo(a[i].energy, 6); // per drop: peak x width x length
    }
  });
});
