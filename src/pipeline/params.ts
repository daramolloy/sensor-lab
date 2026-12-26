// All user-facing parameters, their defaults, and the story presets.
import {
  AS_SHOT_WB, T_REF_MS, type SensorParams, type Vec3, autoExposure, electrons, exposureEv, inputReadNoise,
} from './math';

export type Demosaic = 'none' | 'bilinear' | 'mhc';

export interface Params {
  weather: {
    rain: number; // 0..1 streak density
    angle: number; // degrees from vertical
    haze: number; // 0..1 veiling glare / scattering
    drops: number; // droplets on the lens
    dropSize: number; // mean radius, % of image width
  };
  optics: {
    defocus: number; // disc radius, px
    sigma: number; // Gaussian aberration sigma, px
    chromaLong: number; // longitudinal CA, px of extra defocus on R/B
    chromaLat: number; // lateral CA, 1e-3 magnification difference R vs B
  };
  sensor: {
    light: number; // log10 of scene light relative to daylight (0 = day, -2 = night)
    exposureMs: number; // exposure time
    gain: number; // analogue gain (ISO-like), before read noise and the ADC
    ae: boolean; // auto exposure: sets exposure time, then gain, from the scene light
    fullWell: number;
    readNoise: number;
    blackLevel: number; // DN at 10-bit scale, rescaled for the bit depth
    bits: number;
    shot: boolean;
    read: boolean;
  };
  isp: {
    black: boolean;
    demosaic: Demosaic;
    wb: boolean;
    wbShift: number; // -1..1, cool to warm
    gainEv: number; // digital gain, stops
    ccm: boolean;
    ccmStrength: number;
    denoise: boolean;
    denoiseStrength: number;
    denoiseRange: number;
    sharpen: boolean;
    sharpenAmount: number;
    sharpenRadius: number;
    tone: boolean;
    gamma: boolean;
    contrast: number;
    saturation: number;
  };
}

export const DEFAULTS: Params = {
  weather: { rain: 0, angle: 12, haze: 0, drops: 0, dropSize: 4 },
  optics: { defocus: 0, sigma: 0.7, chromaLong: 0, chromaLat: 0 }, // 0.7 px also stands in for the optical low-pass filter
  sensor: { light: 0, exposureMs: T_REF_MS, gain: 1, ae: false, fullWell: 12000, readNoise: 2.5, blackLevel: 64, bits: 12, shot: true, read: true },
  isp: {
    black: true, demosaic: 'mhc', wb: true, wbShift: 0, gainEv: 0, ccm: true, ccmStrength: 1,
    denoise: false, denoiseStrength: 0.6, denoiseRange: 0.06, sharpen: true, sharpenAmount: 0.4, sharpenRadius: 1,
    tone: true, gamma: true, contrast: 1, saturation: 1,
  },
};

export function clone(p: Params): Params {
  return JSON.parse(JSON.stringify(p));
}

type DeepPartial<T> = { [K in keyof T]?: T[K] extends object ? DeepPartial<T[K]> : T[K] };

function merge(base: Params, d: DeepPartial<Params>): Params {
  const out = clone(base);
  for (const k of Object.keys(d) as (keyof Params)[]) Object.assign(out[k], d[k]);
  return out;
}

export interface Preset {
  id: string;
  name: string;
  story: string;
  params: Params;
}

// 0.25 % of daylight: the longest video exposure and x16 gain still leave it 1.6 EV under;
// an explicit +1.5 EV ISP digital gain brightens it without adding photons
const LOW_LIGHT: DeepPartial<Params> = {
  sensor: { light: -2.6, exposureMs: 33, gain: 16, readNoise: 5, bits: 10 },
};
const NIGHT_GAIN = 1.5;

export const PRESETS: Preset[] = [
  {
    id: 'clean', name: 'Clean',
    story: 'A good lens in daylight with a sensible ISP. This is the reference: everything else is compared with it.',
    params: clone(DEFAULTS),
  },
  {
    id: 'cheap-lens', name: 'Cheap lens',
    story: 'Defocus, softness and colour fringing from a low-cost lens. Watch MTF50 drop and small, distant objects disappear first.',
    params: merge(DEFAULTS, { optics: { defocus: 2.2, sigma: 1.1, chromaLong: 0.8, chromaLat: 4 } }),
  },
  {
    id: 'night', name: 'Night',
    story: 'About 0.25% of daylight. A 33 ms exposure and x16 analogue gain still leave the image 1.6 stops dark, so the ISP adds +1.5 EV of digital gain. That brings back the brightness, not the photons: shot noise rises and confidence falls.',
    params: merge(DEFAULTS, { ...LOW_LIGHT, isp: { denoise: true, denoiseStrength: 0.5, gainEv: NIGHT_GAIN } }),
  },
  {
    id: 'rain', name: 'Rain',
    story: 'Rain streaks, scattering haze and droplets on the lens. Droplets act as tiny inverted lenses and hide whatever is behind them.',
    params: merge(DEFAULTS, { weather: { rain: 0.75, haze: 0.18, drops: 12, dropSize: 4.5 }, optics: { sigma: 0.8 }, sensor: { light: -0.5, exposureMs: 12.6 } }),
  },
  {
    id: 'over-sharpened', name: 'Over-sharpened',
    story: 'Heavy unsharp masking, extra contrast and saturation. Crisp to the eye, with halos and amplified noise that the detector never saw in training.',
    params: merge(DEFAULTS, { isp: { sharpenAmount: 3, sharpenRadius: 1.6, contrast: 1.35, saturation: 1.5 }, sensor: { light: -0.8, exposureMs: 12.6, gain: 2 } }),
  },
  {
    id: 'for-humans', name: 'Tuned for humans',
    story: 'Low light, tuned to look pleasing: strong denoise that smooths texture into a painting, then sharpening and punchy colour to win the detail back.',
    params: merge(DEFAULTS, {
      ...LOW_LIGHT,
      isp: { gainEv: NIGHT_GAIN, denoise: true, denoiseStrength: 1, denoiseRange: 0.16, sharpenAmount: 1.6, sharpenRadius: 1.2, contrast: 1.2, saturation: 1.35 },
    }),
  },
  {
    id: 'for-ai', name: 'Tuned for AI',
    story: 'Same capture, tuned for the detector: light denoise, no sharpening halos, neutral contrast and colour. Noisier to the eye, closer to the training data in the ways that matter.',
    params: merge(DEFAULTS, {
      ...LOW_LIGHT,
      isp: { gainEv: NIGHT_GAIN, denoise: true, denoiseStrength: 0.35, denoiseRange: 0.05, sharpen: false, contrast: 1, saturation: 1 },
    }),
  },
];

/** The sensor model parameters for these settings, with auto exposure applied when it is on. */
export function sensorModel(s: Params['sensor']): SensorParams {
  const light = Math.pow(10, s.light);
  const { exposureMs, gain } = s.ae ? autoExposure(light) : { exposureMs: s.exposureMs, gain: s.gain };
  return {
    light, exposureMs, gain, fullWell: s.fullWell, readNoise: s.readNoise, blackLevel: s.blackLevel / 1023,
    bits: s.bits, shot: s.shot, read: s.read,
  };
}

/** What the sensor is doing: effective exposure time, gain, EV vs the reference, white and clip levels in electrons. */
export function exposureInfo(s: Params['sensor']) {
  const m = sensorModel(s);
  return {
    exposureMs: m.exposureMs,
    gain: m.gain,
    ev: exposureEv(m),
    whiteElectrons: electrons(1, m),
    clipElectrons: m.fullWell / m.gain,
    readNoiseE: inputReadNoise(m),
  };
}

/** ISP digital gain. Only the explicit control: nothing here undoes the scene light. */
export function digitalGain(p: Params): number {
  return Math.pow(2, p.isp.gainEv);
}

/** White-balance gains on the raw (R, G, B), including the cool-to-warm shift. */
export function wbGains(p: Params): Vec3 {
  if (!p.isp.wb) return [1, 1, 1];
  const k = Math.pow(2, p.isp.wbShift * 0.6);
  return [AS_SHOT_WB[0] * k, AS_SHOT_WB[1], AS_SHOT_WB[2] / k];
}
