// Physical camera model for the realism pass: thin-lens geometry, diffraction,
// pixel aperture, field-dependent blur, droplets on the cover glass and rain.
// CPU reference for the GPU passes; the unit tests in tests/unit/realism.test.ts check it.
import { fft, mtf50 as findMtf50, mtfFromKernel, psfKernel, type OpticsParams } from './math';

export interface Camera {
  focalMm: number; // focal length
  fNumber: number; // N = f / aperture diameter
  focusM: number; // focus distance
  pixelUm: number; // pixel pitch
  fill: number; // pixel aperture width as a fraction of the pitch (1 = gapless microlenses)
  glassMm: number; // cover glass (where droplets sit) in front of the lens
}

/**
 * A small fixed-focus drone/automotive camera: 2.2 mm f/2 lens focused at 2 m
 * (everything from about 0.5 m to infinity is acceptably sharp), 3 um pixels,
 * cover glass 5 mm in front. At 640 px wide that is a 1.9 mm sensor and a 47 degree field of view.
 */
export const DEFAULT_CAMERA: Camera = { focalMm: 2.2, fNumber: 2, focusM: 2, pixelUm: 3, fill: 1, glassMm: 5 };

/** Wavelength used for each colour channel's diffraction (R, G, B), nm. */
export const WAVELENGTH_NM: [number, number, number] = [610, 540, 460];

/** Refractive index of water. */
export const N_WATER = 1.33;

const mm = (c: Camera) => c.pixelUm * 1e-3; // pitch in mm

// ---------- thin lens ----------

/**
 * Diameter of the blur circle on the sensor (px) for a point at distance dM,
 * lens focused at c.focusM: c = A f |s - d| / (d (s - f)), A = f/N.
 */
export function blurCirclePx(c: Camera, dM: number): number {
  const f = c.focalMm, A = f / c.fNumber, s = c.focusM * 1000, d = dM * 1000;
  return (A * f * Math.abs(s - d)) / (d * (s - f)) / mm(c);
}

/** Horizontal field of view (degrees) of a sensor w px wide. */
export function fieldOfViewDeg(c: Camera, w: number): number {
  return (2 * Math.atan((w * mm(c)) / 2 / c.focalMm) * 180) / Math.PI;
}

// ---------- diffraction ----------

/** Diffraction cutoff 1/(lambda N) in cycles per pixel. */
export function airyCutoff(c: Camera, lambdaNm: number): number {
  return mm(c) / (lambdaNm * 1e-6 * c.fNumber);
}

/** Diffraction-limited MTF of a circular aperture, nu and cutoff in the same units. */
export function airyMtf(nu: number, cutoff: number): number {
  const s = Math.abs(nu) / cutoff;
  if (s >= 1) return 0;
  return (2 / Math.PI) * (Math.acos(s) - s * Math.sqrt(1 - s * s));
}

/**
 * Airy PSF sampled on the pixel grid, as the inverse DFT of the analytic OTF
 * (band-limited to the pixel Nyquist frequency, so it is right also when the
 * Airy disc is smaller than a pixel). Truncated to the given radius, normalised.
 */
export function airyKernel(cutoff: number, radius: number): Float64Array {
  const size = 2 * radius + 1;
  let n = 64;
  while (n < 4 * size) n *= 2;
  const re = new Float64Array(n * n), im = new Float64Array(n * n);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const fx = (x <= n / 2 ? x : x - n) / n, fy = (y <= n / 2 ? y : y - n) / n;
      re[y * n + x] = airyMtf(Math.hypot(fx, fy), cutoff);
    }
  // the OTF is real and even, so the forward DFT equals the inverse up to 1/n^2
  const rr = new Float64Array(n), ri = new Float64Array(n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) { rr[x] = re[y * n + x]; ri[x] = im[y * n + x]; }
    fft(rr, ri);
    for (let x = 0; x < n; x++) { re[y * n + x] = rr[x]; im[y * n + x] = ri[x]; }
  }
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) { rr[y] = re[y * n + x]; ri[y] = im[y * n + x]; }
    fft(rr, ri);
    for (let y = 0; y < n; y++) re[y * n + x] = rr[y];
  }
  const k = new Float64Array(size * size);
  let sum = 0;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const v = re[((y - radius + n) % n) * n + ((x - radius + n) % n)];
      k[y * size + x] = v; sum += v;
    }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return k;
}

/** Kernel radius used for the Airy pattern in the GPU PSF: about 3 rings, at least 2 px. */
export function airyRadius(cutoff: number): number {
  return Math.min(12, Math.max(2, Math.ceil(3.2 / cutoff)));
}

// ---------- pixel aperture ----------

export function sinc(x: number): number {
  if (Math.abs(x) < 1e-12) return 1;
  return Math.sin(Math.PI * x) / (Math.PI * x);
}

/**
 * MTF of the pixel aperture (a square of width fill x pitch), f in cycles/px.
 * The sample photos were already area-integrated by the camera that took them,
 * so the image does not get this blur a second time; it is part of the system MTF chart.
 */
export function pixelMtf(f: number, fill: number): number {
  return Math.abs(sinc(f * fill));
}

// ---------- field-dependent blur and vignetting ----------

/** Radial zones (fraction of the half diagonal) at which the field blur is specified, blended linearly between. */
export const FIELD_ZONES = [0, 0.4, 0.7, 1];

/**
 * Extra Gaussian blur [sagittal, tangential] (px sigma) at normalised field
 * radius r. Field curvature softens the image as r^2 (corner = value at r = 1);
 * astigmatism adds to the tangential direction only. Zones are blended linearly.
 */
export function fieldSigmas(r: number, corner: number, astig: number): [number, number] {
  const z = FIELD_ZONES;
  const at = (zr: number): [number, number] => [corner * zr * zr, (corner + astig) * zr * zr];
  const rc = Math.min(Math.max(r, 0), 1);
  let i = 0;
  while (i < z.length - 2 && rc > z[i + 1]) i++;
  const t = (rc - z[i]) / (z[i + 1] - z[i]);
  const a = at(z[i]), b = at(z[i + 1]);
  return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
}

/** Natural vignetting (cos^4 of the field angle) at rPx from the optical centre. */
export function vignetting(rPx: number, c: Camera): number {
  if (rPx === 0) return 1;
  return Math.cos(Math.atan((rPx * mm(c)) / c.focalMm)) ** 4;
}

// ---------- system MTF ----------

export interface FieldParams { field: boolean; corner: number; astig: number }

export interface SystemMtf {
  freq: Float64Array; // cycles/px
  lens: Float64Array; // geometric (defocus + aberration), plus field blur at the corner
  diffraction: Float64Array; // green, 540 nm
  pixel: Float64Array;
  system: Float64Array;
  mtf50: number; // cycles/px
  mtf50Lpmm: number;
}

/** System MTF = lens geometric x diffraction x pixel aperture, at the image centre or the corner. */
export function systemMtf(o: OpticsParams, c: Camera, fp: FieldParams, where: 'centre' | 'corner', diffraction = true): SystemMtf {
  const r = Math.min(20, Math.ceil(Math.abs(o.defocus) + 3 * o.sigma));
  const geo = mtfFromKernel(psfKernel(Math.abs(o.defocus), o.sigma, r), 2 * r + 1, 128);
  const n = geo.freq.length;
  const lens = Float64Array.from(geo.value);
  if (where === 'corner' && fp.field) {
    const [ss, st] = fieldSigmas(1, fp.corner, fp.astig);
    for (let i = 0; i < n; i++) {
      // average over directions of the elliptical Gaussian's MTF
      let a = 0;
      const K = 16;
      for (let k = 0; k < K; k++) {
        const ph = (Math.PI * k) / K, f = geo.freq[i];
        a += Math.exp(-2 * Math.PI * Math.PI * f * f * (ss * ss * Math.cos(ph) ** 2 + st * st * Math.sin(ph) ** 2));
      }
      lens[i] *= a / K;
    }
  }
  const cut = airyCutoff(c, WAVELENGTH_NM[1]);
  const dif = Float64Array.from(geo.freq, (f) => (diffraction ? airyMtf(f, cut) : 1));
  const pix = Float64Array.from(geo.freq, (f) => pixelMtf(f, c.fill));
  const sys = Float64Array.from(lens, (v, i) => v * dif[i] * pix[i]);
  const m50 = findMtf50(geo.freq, sys);
  return { freq: geo.freq, lens, diffraction: dif, pixel: pix, system: sys, mtf50: m50, mtf50Lpmm: m50 / mm(c) };
}

// ---------- droplets on the cover glass ----------

/**
 * Surface slope tan(alpha) of a spherical-cap drop at normalised radius rho
 * (0 centre, 1 contact line) for a contact angle in degrees. Sphere radius
 * R = a / sin(theta), so sin(alpha) = rho sin(theta).
 */
export function capSlope(rho: number, contactDeg: number): number {
  const s = Math.sin((contactDeg * Math.PI) / 180) * Math.min(Math.max(rho, 0), 1);
  return s / Math.sqrt(1 - s * s);
}

/**
 * Deviation (radians, towards the drop centre) of a ray leaving the water
 * through a surface tilted by alpha: sin(gamma) = n sin(alpha), delta = gamma - alpha.
 * NaN past the critical angle (total internal reflection).
 */
export function refractDeviation(tanAlpha: number, n = N_WATER): number {
  const a = Math.atan(tanAlpha);
  const s = n * Math.sin(a);
  if (s >= 1) return NaN;
  return Math.asin(s) - a;
}

/**
 * How far (px on the sensor) the view through a drop is displaced: the camera
 * sees the scene in the deviated direction, f tan(delta) away. The drop acts as
 * a strong positive lens, so its content is an inverted wide-field view.
 */
export function dropSampleOffsetPx(tanAlpha: number, c: Camera): number {
  const d = refractDeviation(tanAlpha);
  if (Number.isNaN(d)) return NaN;
  return (Math.tan(d) * c.focalMm) / mm(c);
}

// ---------- rain ----------

/** Marshall-Palmer (1948) drop size distribution N(D) = N0 exp(-Lambda D), N0 in m^-3 mm^-1. */
export const MP_N0 = 8000;
export const mpLambda = (rateMmH: number) => 4.1 * Math.pow(rateMmH, -0.21); // per mm
/** Smallest drop drawn as a streak (mm); smaller drops only scatter (they are in the veil). */
export const STREAK_DMIN = 0.5;
/** Depth slices of the near rain drawn as streaks (m). Beyond the last edge rain is a uniform veil. */
export const RAIN_EDGES = [0.25, 0.5, 1, 2];
/** Path length through the rain veil: from the last streak layer to a typical scene distance (m). */
export const RAIN_SCENE_M = 60;

/** Terminal fall speed of a raindrop (m/s), Atlas et al. (1973): 9.65 - 10.3 exp(-0.6 D). */
export function fallSpeed(dMm: number): number {
  return 9.65 - 10.3 * Math.exp(-0.6 * dMm);
}

/** Length (px) of the streak a drop of diameter D at depth z draws during the exposure. */
export function streakLengthPx(dMm: number, zM: number, c: Camera, exposureMs: number): number {
  const travel = fallSpeed(dMm) * exposureMs * 1e-3; // m
  return ((travel / zM) * c.focalMm) / mm(c);
}

/**
 * Extinction coefficient of rain (per m) from the Marshall-Palmer distribution
 * with the geometric-optics extinction efficiency Q = 2:
 * beta = integral of 2 (pi D^2 / 4) N(D) dD = pi N0 / Lambda^3 (D in mm, so x 1e-6).
 */
export function rainExtinction(rateMmH: number): number {
  if (rateMmH <= 0) return 0;
  return (Math.PI * MP_N0) / Math.pow(mpLambda(rateMmH), 3) * 1e-6;
}

/** Transmission of the far-rain veil, applied uniformly over the image: exp(-beta x path). */
export function rainVeil(rateMmH: number): number {
  return Math.exp(-rainExtinction(rateMmH) * (RAIN_SCENE_M - RAIN_EDGES[RAIN_EDGES.length - 1]));
}

/** Drops larger than STREAK_DMIN per cubic metre. */
export function streakDropDensity(rateMmH: number): number {
  if (rateMmH <= 0) return 0;
  const L = mpLambda(rateMmH);
  return (MP_N0 / L) * Math.exp(-L * STREAK_DMIN);
}

export interface RainLayer {
  z: number; // representative depth, m
  count: number; // expected streaks in view
  dRef: number; // mean streak drop diameter, mm
  lengthPx: number; // streak length of the mean drop
  dPx: number; // projected drop diameter, px
  blurPx: number; // defocus blur circle at this depth, px
  widthPx: number; // streak width: drop, defocus and one pixel in quadrature
  peak: number; // fraction of the exposure a pixel on the streak sees the drop
  energy: number; // peak x width x (length + drop): conserved, = dPx^2
  pxPerMs: number; // px of streak per (m/s) of fall speed, for the shader
  pxPerMm: number; // px per mm of drop diameter
}

/** The near-rain streak layers for a rain rate, camera and exposure, on a w x h sensor. */
export function rainLayers(rateMmH: number, c: Camera, exposureMs: number, w: number, h: number): RainLayer[] {
  const n = streakDropDensity(rateMmH);
  const L = rateMmH > 0 ? mpLambda(rateMmH) : 1;
  const dRef = STREAK_DMIN + 1 / L;
  const fw = (w * mm(c)) / c.focalMm, fh = (h * mm(c)) / c.focalMm; // frustum width/height per metre of depth
  const out: RainLayer[] = [];
  for (let i = 0; i < RAIN_EDGES.length - 1; i++) {
    const e1 = RAIN_EDGES[i], e2 = RAIN_EDGES[i + 1];
    const z = Math.sqrt(e1 * e2);
    const volume = (fw * fh * (e2 ** 3 - e1 ** 3)) / 3;
    const pxPerMm = c.focalMm / (z * 1000) / mm(c);
    const dPx = dRef * pxPerMm;
    const lengthPx = streakLengthPx(dRef, z, c, exposureMs);
    const blurPx = blurCirclePx(c, z);
    const widthPx = Math.sqrt(dPx * dPx + blurPx * blurPx + 1);
    const peak = (dPx / (lengthPx + dPx)) * (dPx / widthPx);
    out.push({
      z, count: n * volume, dRef, lengthPx, dPx, blurPx, widthPx, peak, energy: peak * widthPx * (lengthPx + dPx),
      pxPerMs: ((exposureMs * 1e-3) / z) * c.focalMm / mm(c), pxPerMm,
    });
  }
  return out;
}
