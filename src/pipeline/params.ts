// All user-facing parameters, their defaults, and the story presets.
import { type Camera, DEFAULT_CAMERA } from './camera';
import type { Readout } from './resolution';
import { DEFAULT_INTRINSICS, type Intrinsics, type Undistort } from './distortion';
import {
  AS_SHOT_WB, T_REF_MS, type SensorParams, type Vec3, autoExposure, electrons, exposureEv, inputReadNoise,
} from './math';

export type Demosaic = 'none' | 'bilinear' | 'mhc';

export interface Params {
  weather: {
    rain: number; // rain rate, mm/h: drives the near streaks and the far-rain veil
    angle: number; // degrees from vertical
    haze: number; // 0..1 extra mist, on top of the rain veil
    drops: number; // droplets on the cover glass
    dropSize: number; // mean apparent radius, % of image width
    contact: number; // contact angle of the drops on the glass, degrees (0 = flat film)
    glare: boolean; // veiling glare: light scattered by the drops
  };
  optics: Intrinsics & {
    defocus: number; // disc radius, px
    sigma: number; // Gaussian aberration sigma, px
    chromaLong: number; // longitudinal CA, px of extra defocus on R/B
    chromaLat: number; // lateral CA, 1e-3 magnification difference R vs B
    focalMm: number; // camera: focal length
    fNumber: number; // f-number
    focusM: number; // focus distance
    pixelUm: number; // pixel pitch
    fill: number; // pixel aperture fill factor (linear), for the pixel MTF
    glassMm: number; // cover glass distance in front of the lens
    diffraction: boolean; // Airy PSF per channel from f-number, wavelength and pitch
    field: boolean; // field-dependent blur: corner softening and astigmatism
    corner: number; // extra blur sigma in the corner, px
    astig: number; // extra tangential sigma in the corner, px
    vignette: boolean; // natural cos^4 vignetting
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
    res: number; // resolution factor k: 1/k of the pixels per axis, pitch x k (1, 2, 4, 8)
    readout: Readout; // binned (k x k mean) or skipped (every k-th pixel)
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
    gammaExp: number; // gamma exponent (0.45 = sRGB-like, the ISP study's default; range 0.1-2.0)
    undistort: Undistort; // rectify the lens distortion: off, crop (no black border) or full view
    contrast: number;
    saturation: number;
  };
}

function cameraOptics(c: Camera) {
  return { focalMm: c.focalMm, fNumber: c.fNumber, focusM: c.focusM, pixelUm: c.pixelUm, fill: c.fill, glassMm: c.glassMm };
}

/** The physical camera described by the lens settings. */
export function cameraOf(p: Params): Camera {
  const o = p.optics;
  return { focalMm: o.focalMm, fNumber: o.fNumber, focusM: o.focusM, pixelUm: o.pixelUm, fill: o.fill, glassMm: o.glassMm };
}

export const DEFAULTS: Params = {
  weather: { rain: 0, angle: 12, haze: 0, drops: 0, dropSize: 4, contact: 60, glare: true },
  optics: {
    defocus: 0, sigma: 0.7, chromaLong: 0, chromaLat: 0, // 0.7 px also stands in for the optical low-pass filter
    ...cameraOptics(DEFAULT_CAMERA), diffraction: true, field: false, corner: 1.5, astig: 1, vignette: false,
    ...DEFAULT_INTRINSICS,
  },
  sensor: { light: 0, exposureMs: T_REF_MS, gain: 1, ae: false, fullWell: 12000, readNoise: 2.5, blackLevel: 64, bits: 12, shot: true, read: true, res: 1, readout: 'binned' },
  isp: {
    black: true, demosaic: 'mhc', wb: true, wbShift: 0, gainEv: 0, ccm: true, ccmStrength: 1,
    denoise: false, denoiseStrength: 0.6, denoiseRange: 0.06, sharpen: true, sharpenAmount: 0.4, sharpenRadius: 1,
    tone: true, gamma: true, gammaExp: 0.45, undistort: 'off', contrast: 1, saturation: 1,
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
    story: 'A low-cost lens: slightly out of focus, soft, with colour fringing, and much worse towards the corners, where field curvature and astigmatism smear points along the radius and natural vignetting darkens the image. Watch MTF50 drop, centre and corner, and small or off-centre objects disappear first.',
    params: merge(DEFAULTS, { optics: { defocus: 2.2, sigma: 1.1, chromaLong: 0.8, chromaLat: 4, field: true, corner: 2.5, astig: 1.5, vignette: true } }),
  },
  {
    id: 'night', name: 'Night',
    story: 'About 0.25% of daylight. A 33 ms exposure and x16 analogue gain still leave the image 1.6 stops dark, so the ISP adds +1.5 EV of digital gain. That brings back the brightness, not the photons: shot noise rises, so watch the recall, not just the boxes. This model has no motion blur, so a longer exposure looks free; on a moving road it is not, which is why a roadside dataset (G-MIND) raised the gain instead. (The papers behind this tool were recorded in daylight; low light is the demo\'s extrapolation.)',
    params: merge(DEFAULTS, { ...LOW_LIGHT, isp: { denoise: true, denoiseStrength: 0.5, gainEv: NIGHT_GAIN } }),
  },
  {
    id: 'rain', name: 'Rain',
    story: 'Heavy rain, 25 mm/h, under an overcast sky. Rain near the camera draws streaks whose length is fall speed times exposure time; rain further away is too small to resolve and adds up to a veil that lowers contrast. Drops on the cover glass, a few millimetres in front of the lens, are far out of focus: soft blobs, each an inverted wide-angle view, that also scatter light over the image.',
    params: merge(DEFAULTS, { weather: { rain: 25, haze: 0.08, drops: 10, dropSize: 18 }, optics: { sigma: 0.8 }, sensor: { light: -0.5, exposureMs: 12.6 } }),
  },
  {
    id: 'over-sharpened', name: 'Over-sharpened',
    story: 'Heavy unsharp masking and extra contrast. Crisp to the eye, with halos and amplified noise that the detector never saw in training. A published ISP study ranked heavy sharpening and contrast boosts among the worst settings for detection; a mild boost can help.',
    params: merge(DEFAULTS, { isp: { sharpenAmount: 3, sharpenRadius: 1.6, contrast: 1.35, saturation: 1.2 }, sensor: { light: -0.8, exposureMs: 12.6, gain: 2 } }),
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
    story: 'Same capture, tuned for the detector: light denoise, only mild sharpening, neutral contrast and colour. Noisier to the eye, closer to the training data in the ways that matter. A published roadside-camera study found that moderate sharpening can help a detector, so a little is kept. Neither ISP study tested low light, so this preset is an extrapolation.',
    params: merge(DEFAULTS, {
      ...LOW_LIGHT,
      isp: { gainEv: NIGHT_GAIN, denoise: true, denoiseStrength: 0.35, denoiseRange: 0.05, sharpen: true, sharpenAmount: 0.4, sharpenRadius: 1, contrast: 1, saturation: 1 },
    }),
  },
  // The lens ladder: MTF50 at the image centre (system MTF: lens, diffraction and pixel) set to the values
  // measured in the lens-blur paper (Molloy et al. 2024): a good lens (the model's maximum, 0.22 cy/px),
  // nominal focus 0.121, +0.5 lambda defocus 0.084 and +1.5 lambda 0.041. Radii from the app's own MTF.
  ...([
    ['ladder-good', 'Lens 0.22', 0.57, 'a good lens, about the best the paper\'s three-element lens model reaches'],
    ['ladder-nominal', 'Lens 0.12', 2.39, 'the paper\'s lens at nominal focus'],
    ['ladder-defocused', 'Lens 0.084', 3.8, 'the same lens half a wavelength out of focus'],
    ['ladder-bad', 'Lens 0.041', 8.17, 'one and a half wavelengths out of focus, the worst case in the paper'],
  ] as const).map(([id, name, defocus, what]): Preset => ({
    id, name,
    story: `Lens ladder: centre MTF50 ${name.slice(5)} cycles/pixel, ${what}. These are MTF50 values measured in the lens-blur paper: at these levels, small distant objects go first. The paper blurred real raw images with a simulated lens and used other detectors, so expect the trend, not its numbers.`,
    params: merge(DEFAULTS, { optics: { defocus } }),
  })),
  {
    id: 'wide-angle', name: 'Cheap wide-angle',
    story: 'A low-cost wide-angle lens with strong barrel distortion: straight lines bow outwards and objects near the edges are squeezed. The detector reads this distorted image. Turn on Undistort in the ISP to see what rectification recovers, and what it costs: stretched, softer edges (crop) or black borders (full view). Show the grid to see the geometry.',
    params: merge(DEFAULTS, { optics: { sceneFov: 100, fov: 100, k1: -0.32, k2: 0.09, k3: -0.01, p1: 0.002, p2: -0.001, fit: true, sigma: 0.9 } }),
  },
  {
    id: 'fisheye-drone', name: 'Fisheye drone camera',
    story: 'An equidistant fisheye, as on many drones and action cameras: image radius proportional to the angle off axis, so a very wide view fits on the sensor, and everything away from the centre shrinks and bends. Objects near the edge become small and curved. Undistort to a pinhole view and see how much of the frame it can keep.',
    params: merge(DEFAULTS, { optics: { model: 'fisheye', sceneFov: 110, fov: 150, k1: -0.02, fit: true, focalMm: 1.6, sigma: 0.8 } }),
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
