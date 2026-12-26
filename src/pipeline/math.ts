// CPU reference maths for the Sensor Lab pipeline.
// The GPU shaders in src/gpu/shaders.ts mirror these functions; the unit tests
// check the maths here, and the e2e test checks the GPU path against it.

import { type Camera, WAVELENGTH_NM, airyCutoff, airyKernel, airyRadius } from './camera';

export type Mat3 = [number, number, number, number, number, number, number, number, number];
export type Vec3 = [number, number, number];

// ---------- colour ----------

/** sRGB EOTF: display-encoded value to linear light. */
export function srgbToLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

/** Inverse sRGB EOTF: linear light to display-encoded value. Negative input is mirrored. */
export function linearToSrgb(v: number): number {
  const s = Math.sign(v);
  const a = Math.abs(v);
  return s * (a <= 0.0031308 ? a * 12.92 : 1.055 * Math.pow(a, 1 / 2.4) - 0.055);
}

/** Global tone curve used by Brooks et al. 2019 (smoothstep). */
export function smoothstepTone(x: number): number {
  const c = Math.min(Math.max(x, 0), 1);
  return 3 * c * c - 2 * c * c * c;
}

/** Inverse of smoothstepTone on [0,1]. */
export function invSmoothstepTone(y: number): number {
  const c = Math.min(Math.max(y, 0), 1);
  return 0.5 - Math.sin(Math.asin(1 - 2 * c) / 3);
}

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
  const r = new Array(9).fill(0) as Mat3;
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      for (let k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
  return r;
}

export function mat3Vec(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

export function mat3Inverse(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) throw new Error('singular matrix');
  const s = 1 / det;
  return [
    A * s, -(b * i - c * h) * s, (b * f - c * e) * s,
    B * s, (a * i - c * g) * s, -(a * f - c * d) * s,
    C * s, -(a * h - b * g) * s, (a * e - b * d) * s,
  ];
}

export const IDENTITY3: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

/**
 * Camera RGB to linear sRGB matrix of the simulated camera. Rows sum to 1 so
 * that white balanced grey stays grey. Typical of a small CMOS colour sensor.
 */
export const CAM_TO_SRGB: Mat3 = [
  1.8, -0.65, -0.15,
  -0.25, 1.55, -0.3,
  0.05, -0.55, 1.5,
];

/** As-shot white balance gains (R, G, B) of the simulated camera in daylight. */
export const AS_SHOT_WB: Vec3 = [2.0, 1.0, 1.6];

/** CCM blended with identity by strength s (0 = no colour correction, 1 = full). */
export function ccmWithStrength(m: Mat3, s: number): Mat3 {
  return m.map((v, i) => (i % 4 === 0 ? 1 - s + s * v : s * v)) as Mat3;
}

export interface UnprocessOptions {
  ccm: Mat3; // camera -> sRGB
  wb: Vec3; // as-shot gains
  tone: boolean; // invert the smoothstep tone curve
}

export const DEFAULT_UNPROCESS: UnprocessOptions = { ccm: CAM_TO_SRGB, wb: AS_SHOT_WB, tone: true };

/** Brooks et al. 2019 unprocessing of one sRGB pixel into linear camera RGB. */
export function unprocessPixel(rgb: Vec3, o: UnprocessOptions = DEFAULT_UNPROCESS): Vec3 {
  let lin = rgb.map(srgbToLinear) as Vec3;
  if (o.tone) lin = lin.map(invSmoothstepTone) as Vec3;
  const cam = mat3Vec(mat3Inverse(o.ccm), lin);
  return [cam[0] / o.wb[0], cam[1] / o.wb[1], cam[2] / o.wb[2]];
}

export interface ProcessOptions {
  ccm: Mat3;
  wb: Vec3;
  tone: boolean;
}

/** Forward ISP colour path for one demosaicked linear camera pixel. */
export function processPixel(cam: Vec3, o: ProcessOptions = DEFAULT_UNPROCESS): Vec3 {
  const wb: Vec3 = [cam[0] * o.wb[0], cam[1] * o.wb[1], cam[2] * o.wb[2]];
  let lin = mat3Vec(o.ccm, wb);
  if (o.tone) lin = lin.map(smoothstepTone) as Vec3;
  return lin.map((v) => linearToSrgb(Math.min(Math.max(v, 0), 1))) as Vec3;
}

// ---------- random numbers (mirrors the shader hash) ----------

/** PCG-style 3D integer hash, identical to the GLSL/WGSL version. Returns 3 uint32. */
export function pcg3d(x: number, y: number, z: number): [number, number, number] {
  let vx = x >>> 0, vy = y >>> 0, vz = z >>> 0;
  vx = (Math.imul(vx, 1664525) + 1013904223) >>> 0;
  vy = (Math.imul(vy, 1664525) + 1013904223) >>> 0;
  vz = (Math.imul(vz, 1664525) + 1013904223) >>> 0;
  vx = (vx + Math.imul(vy, vz)) >>> 0;
  vy = (vy + Math.imul(vz, vx)) >>> 0;
  vz = (vz + Math.imul(vx, vy)) >>> 0;
  vx ^= vx >>> 16; vy ^= vy >>> 16; vz ^= vz >>> 16;
  vx = (vx + Math.imul(vy, vz)) >>> 0;
  vy = (vy + Math.imul(vz, vx)) >>> 0;
  vz = (vz + Math.imul(vx, vy)) >>> 0;
  return [vx, vy, vz];
}

/** Two independent standard normals per pixel via Box-Muller on the hash. */
export function gaussPair(x: number, y: number, seed: number): [number, number] {
  const h = pcg3d(x, y, seed);
  const u1 = (h[0] + 1) / 4294967297; // (0,1)
  const u2 = h[1] / 4294967296;
  const r = Math.sqrt(-2 * Math.log(u1));
  return [r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2)];
}

// ---------- sensor ----------

/** Reference exposure time: white in daylight reaches SIGNAL_REF electrons. */
export const T_REF_MS = 4;
/** Electrons collected from a white surface in daylight at T_REF_MS (pixel area x QE x aperture). */
export const SIGNAL_REF = 12000;
/** Read noise split at unity gain: pre-gain (pixel source follower) and post-gain (ADC) parts; squares sum to 1. */
export const READ_PRE = 0.6;
export const READ_POST = 0.8;
export const GAIN_MAX = 16;
/** Longest exposure auto exposure will use before it adds gain (30 fps video). */
export const AE_MAX_MS = 33.3;

export interface SensorParams {
  light: number; // scene illumination relative to daylight (linear)
  exposureMs: number; // exposure time
  gain: number; // analogue gain, applied before the ADC
  fullWell: number; // pixel capacity in electrons; at gain 1 it maps to the ADC full scale
  readNoise: number; // electrons rms at gain 1 (pre- and post-gain parts combined)
  blackLevel: number; // fraction of full scale
  bits: number; // ADC bit depth
  shot: boolean;
  read: boolean;
}

export const DEFAULT_SENSOR: SensorParams = {
  light: 1, exposureMs: T_REF_MS, gain: 1, fullWell: 12000, readNoise: 2.5,
  blackLevel: 64 / 1023, bits: 12, shot: true, read: true,
};

/** Bayer colour index for RGGB: 0 = R, 1 = G, 2 = B. */
export function bayerChannel(x: number, y: number): 0 | 1 | 2 {
  const xo = x & 1, yo = y & 1;
  if (yo === 0) return xo === 0 ? 0 : 1;
  return xo === 0 ? 1 : 2;
}

/** Mean photo-electrons for a linear camera value: scene light x exposure time. Gain does not add photons. */
export function electrons(v: number, p: SensorParams): number {
  return Math.max(v, 0) * p.light * (p.exposureMs / T_REF_MS) * SIGNAL_REF;
}

/**
 * Read noise referred to the input, in electrons. The post-gain (ADC) part is
 * divided by the gain, so higher gain lowers the relative read noise.
 */
export function inputReadNoise(p: SensorParams): number {
  return p.readNoise * Math.hypot(READ_PRE, READ_POST / p.gain);
}

/** Exposure value of the capture relative to the reference: log2(light x time / t_ref x gain). */
export function exposureEv(p: SensorParams): number {
  return Math.log2(p.light * (p.exposureMs / T_REF_MS) * p.gain);
}

/** Auto exposure: lengthen the exposure up to AE_MAX_MS, then add gain, to reach the reference exposure. */
export function autoExposure(light: number): { exposureMs: number; gain: number } {
  const exposureMs = Math.min(T_REF_MS / light, AE_MAX_MS);
  const gain = Math.min(Math.max(T_REF_MS / (light * exposureMs), 1), GAIN_MAX);
  return { exposureMs, gain };
}

/**
 * Sensor model for one photosite: returns the quantised raw value in [0,1]
 * (black level included). Photons -> electrons (shot noise) + read noise ->
 * full-well clip -> analogue gain -> ADC clip and quantisation.
 */
export function sensorPixel(v: number, x: number, y: number, seed: number, p: SensorParams): number {
  const e = electrons(v, p);
  const [n1, n2] = gaussPair(x, y, seed);
  let ne = e;
  if (p.shot) ne += Math.sqrt(e) * n1;
  if (p.read) ne += inputReadNoise(p) * n2;
  ne = Math.min(ne, p.fullWell);
  const norm = (ne * p.gain) / p.fullWell;
  let dn = norm * (1 - p.blackLevel) + p.blackLevel;
  dn = Math.min(Math.max(dn, 0), 1);
  const q = Math.pow(2, p.bits) - 1;
  return Math.round(dn * q) / q;
}

/**
 * Black level subtraction and white balance on the raw mosaic, as the GPU
 * demosaic pass does it. After the gains, every sample is clipped to the white
 * point min(wb): a clipped photosite times its WB gain would otherwise overshoot
 * and blown highlights would turn magenta.
 */
export function whiteBalanceRaw(raw: Float32Array, w: number, h: number, wb: Vec3, black: number, clip = true): Float32Array {
  const white = Math.min(wb[0], wb[1], wb[2]);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const v = ((raw[i] - black) / (1 - black)) * wb[bayerChannel(x, y)];
      out[i] = clip ? Math.min(v, white) : v;
    }
  return out;
}

/** Mosaic an RGB image (Float32 interleaved RGB, w*h*3) into RGGB raw (w*h). */
export function mosaic(rgb: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) out[y * w + x] = rgb[(y * w + x) * 3 + bayerChannel(x, y)];
  return out;
}

function rawAt(raw: Float32Array, w: number, h: number, x: number, y: number): number {
  // mirror at the borders, keeping the Bayer phase (reflect by 2)
  if (x < 0) x = -x; if (y < 0) y = -y;
  if (x >= w) x = 2 * (w - 1) - x; if (y >= h) y = 2 * (h - 1) - y;
  return raw[y * w + x];
}

/** Bilinear demosaic of RGGB raw. */
export function demosaicBilinear(raw: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h * 3);
  const P = (x: number, y: number) => rawAt(raw, w, h, x, y);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const c = bayerChannel(x, y);
      const cross = (P(x - 1, y) + P(x + 1, y) + P(x, y - 1) + P(x, y + 1)) / 4;
      const diag = (P(x - 1, y - 1) + P(x + 1, y - 1) + P(x - 1, y + 1) + P(x + 1, y + 1)) / 4;
      const hor = (P(x - 1, y) + P(x + 1, y)) / 2;
      const ver = (P(x, y - 1) + P(x, y + 1)) / 2;
      let r: number, g: number, b: number;
      const v = P(x, y);
      if (c === 0) { r = v; g = cross; b = diag; }
      else if (c === 2) { b = v; g = cross; r = diag; }
      else if ((y & 1) === 0) { g = v; r = hor; b = ver; } // G on red row
      else { g = v; b = hor; r = ver; } // G on blue row
      const i = (y * w + x) * 3;
      out[i] = r; out[i + 1] = g; out[i + 2] = b;
    }
  return out;
}

/** Malvar-He-Cutler (2004) gradient-corrected linear demosaic of RGGB raw. */
export function demosaicMHC(raw: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h * 3);
  const P = (x: number, y: number) => rawAt(raw, w, h, x, y);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const c = bayerChannel(x, y);
      const v = P(x, y);
      const cross = P(x - 1, y) + P(x + 1, y) + P(x, y - 1) + P(x, y + 1);
      const diag = P(x - 1, y - 1) + P(x + 1, y - 1) + P(x - 1, y + 1) + P(x + 1, y + 1);
      const ax = P(x - 2, y) + P(x + 2, y); // axial, horizontal
      const ay = P(x, y - 2) + P(x, y + 2); // axial, vertical
      const hor = P(x - 1, y) + P(x + 1, y);
      const ver = P(x, y - 1) + P(x, y + 1);
      // G at R/B: [ 4v + 2*cross - (ax+ay) ] / 8
      const gAtRB = (4 * v + 2 * cross - ax - ay) / 8;
      // R/B at B/R: [ 6v + 2*diag - 1.5*(ax+ay) ] / 8
      const rbAtBR = (6 * v + 2 * diag - 1.5 * (ax + ay)) / 8;
      // R at G in R row (colour neighbours horizontal): [5v + 4*hor - diag - ax + 0.5*ay] / 8
      const hAtG = (5 * v + 4 * hor - diag - ax + 0.5 * ay) / 8;
      // colour neighbours vertical: [5v + 4*ver - diag - ay + 0.5*ax] / 8
      const vAtG = (5 * v + 4 * ver - diag - ay + 0.5 * ax) / 8;
      let r: number, g: number, b: number;
      if (c === 0) { r = v; g = gAtRB; b = rbAtBR; }
      else if (c === 2) { b = v; g = gAtRB; r = rbAtBR; }
      else if ((y & 1) === 0) { g = v; r = hAtG; b = vAtG; }
      else { g = v; b = hAtG; r = vAtG; }
      const i = (y * w + x) * 3;
      out[i] = r; out[i + 1] = g; out[i + 2] = b;
    }
  return out;
}

// ---------- optics ----------

export interface OpticsParams {
  defocus: number; // disc radius in pixels
  sigma: number; // Gaussian aberration sigma in pixels
  chromaLong: number; // extra defocus radius for R (+) and B (-) in pixels
  chromaLat: number; // lateral colour: relative magnification of R (+) and B (-), in 1e-3
}

export const DEFAULT_OPTICS: OpticsParams = { defocus: 0, sigma: 0, chromaLong: 0, chromaLat: 0 };

export const MAX_PSF_RADIUS = 20;

/** Kernel radius needed for the given optics. */
export function psfRadius(p: OpticsParams): number {
  const r = Math.abs(p.defocus) + Math.abs(p.chromaLong) + 3 * p.sigma;
  return Math.min(MAX_PSF_RADIUS, Math.ceil(r));
}

/** One normalised PSF: anti-aliased pillbox of radius rd convolved with a Gaussian of sigma s. */
export function psfKernel(rd: number, s: number, radius: number): Float32Array {
  const k = 2 * radius + 1;
  const disc = new Float32Array(k * k);
  const ss = 8; // supersampling per axis for the pillbox edge
  rd = Math.max(rd, 0);
  for (let y = 0; y < k; y++)
    for (let x = 0; x < k; x++) {
      if (rd < 0.5) { disc[y * k + x] = x === radius && y === radius ? 1 : 0; continue; }
      let acc = 0;
      for (let j = 0; j < ss; j++)
        for (let i = 0; i < ss; i++) {
          const dx = x - radius - 0.5 + (i + 0.5) / ss;
          const dy = y - radius - 0.5 + (j + 0.5) / ss;
          if (dx * dx + dy * dy <= rd * rd) acc++;
        }
      disc[y * k + x] = acc;
    }
  let out = disc;
  if (s > 1e-3) {
    // separable Gaussian, sampled at pixel centres
    const g = new Float32Array(k);
    for (let i = 0; i < k; i++) g[i] = Math.exp(-((i - radius) ** 2) / (2 * s * s));
    const tmp = new Float32Array(k * k);
    out = new Float32Array(k * k);
    for (let y = 0; y < k; y++)
      for (let x = 0; x < k; x++) {
        let a = 0;
        for (let i = 0; i < k; i++) { const xx = x + i - radius; if (xx >= 0 && xx < k) a += disc[y * k + xx] * g[i]; }
        tmp[y * k + x] = a;
      }
    for (let y = 0; y < k; y++)
      for (let x = 0; x < k; x++) {
        let a = 0;
        for (let i = 0; i < k; i++) { const yy = y + i - radius; if (yy >= 0 && yy < k) a += tmp[yy * k + x] * g[i]; }
        out[y * k + x] = a;
      }
  }
  let sum = 0;
  for (const v of out) sum += v;
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export interface Psf {
  radius: number;
  size: number;
  /** interleaved RGBA, alpha unused, size*size*4 */
  rgba: Float32Array;
  channels: [Float32Array, Float32Array, Float32Array];
}

export interface PsfOptions {
  camera: Camera;
  /** convolve each channel with the Airy pattern of its wavelength (R 610, G 540, B 460 nm) */
  diffraction: boolean;
}

/** 2D convolution of square kernels a (radius ra) and b (radius rb); the result has radius ra + rb. */
function convolveKernels(a: ArrayLike<number>, ra: number, b: ArrayLike<number>, rb: number): Float32Array {
  const sa = 2 * ra + 1, sb = 2 * rb + 1, s = 2 * (ra + rb) + 1;
  const out = new Float32Array(s * s);
  for (let ay = 0; ay < sa; ay++)
    for (let ax = 0; ax < sa; ax++) {
      const va = a[ay * sa + ax];
      if (va === 0) continue;
      for (let by = 0; by < sb; by++)
        for (let bx = 0; bx < sb; bx++) out[(ay + by) * s + ax + bx] += va * b[by * sb + bx];
    }
  return out;
}

export function makePsf(p: OpticsParams, opt?: PsfOptions): Psf {
  let radius = psfRadius(p);
  const rd = [p.defocus + p.chromaLong, p.defocus, p.defocus - p.chromaLong].map((v) => Math.abs(v));
  let channels = rd.map((r) => psfKernel(r, p.sigma, radius)) as [Float32Array, Float32Array, Float32Array];
  if (opt?.diffraction) {
    const cuts = WAVELENGTH_NM.map((l) => airyCutoff(opt.camera, l));
    const ra = airyRadius(Math.min(...cuts));
    channels = channels.map((k, c) => convolveKernels(k, radius, airyKernel(cuts[c], ra), ra)) as typeof channels;
    radius += ra;
    // trim to the smallest square that keeps 99.8 % of every channel's energy (the GPU cost is (2r+1)^2)
    const full = 2 * radius + 1;
    let keep = radius;
    while (keep > 0) {
      const r = keep - 1;
      const ok = channels.every((k) => {
        let s = 0;
        for (let y = radius - r; y <= radius + r; y++) for (let x = radius - r; x <= radius + r; x++) s += k[y * full + x];
        return s >= 0.998;
      });
      if (!ok) break;
      keep = r;
    }
    if (keep < radius) {
      const s = 2 * keep + 1, o = radius - keep;
      channels = channels.map((k) => {
        const t = new Float32Array(s * s);
        let sum = 0;
        for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) { t[y * s + x] = k[(y + o) * full + x + o]; sum += t[y * s + x]; }
        for (let i = 0; i < t.length; i++) t[i] /= sum;
        return t;
      }) as typeof channels;
      radius = keep;
    }
  }
  const size = 2 * radius + 1;
  const rgba = new Float32Array(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    rgba[i * 4] = channels[0][i]; rgba[i * 4 + 1] = channels[1][i]; rgba[i * 4 + 2] = channels[2][i]; rgba[i * 4 + 3] = 1;
  }
  return { radius, size, rgba, channels };
}

// ---------- FFT and MTF ----------

/** In-place iterative radix-2 complex FFT. */
export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  if ((n & (n - 1)) !== 0) throw new Error('fft size must be a power of two');
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
        const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}

/** 2D FFT of an n x n real array (row-major), returns magnitude. */
export function fft2Magnitude(data: Float64Array, n: number): Float64Array {
  const re = Float64Array.from(data), im = new Float64Array(n * n);
  const rr = new Float64Array(n), ri = new Float64Array(n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) { rr[x] = re[y * n + x]; ri[x] = im[y * n + x]; }
    fft(rr, ri);
    for (let x = 0; x < n; x++) { re[y * n + x] = rr[x]; im[y * n + x] = ri[x]; }
  }
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) { rr[y] = re[y * n + x]; ri[y] = im[y * n + x]; }
    fft(rr, ri);
    for (let y = 0; y < n; y++) { re[y * n + x] = rr[y]; im[y * n + x] = ri[y]; }
  }
  const mag = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) mag[i] = Math.hypot(re[i], im[i]);
  return mag;
}

export interface Mtf {
  freq: Float64Array; // cycles per pixel, 0 .. 0.5
  value: Float64Array; // normalised modulation
  mtf50: number; // cycles per pixel where MTF first drops to 0.5 (0.5 if never)
}

/**
 * MTF of a square PSF kernel, from the 2D FFT (zero padded to n). Returns the
 * radially averaged curve from 0 to Nyquist (0.5 cycles/pixel).
 */
export function mtfFromKernel(kernel: Float32Array | Float64Array, size: number, n = 256): Mtf {
  const pad = new Float64Array(n * n);
  const r = (size - 1) / 2;
  // centre the kernel at the origin (wrap around) so the phase is flat
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const xx = (x - r + n) % n, yy = (y - r + n) % n;
      pad[yy * n + xx] = kernel[y * size + x];
    }
  const mag = fft2Magnitude(pad, n);
  const bins = n / 2 + 1;
  const sum = new Float64Array(bins), cnt = new Float64Array(bins);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const fx = x <= n / 2 ? x : x - n, fy = y <= n / 2 ? y : y - n;
      const b = Math.round(Math.hypot(fx, fy));
      if (b < bins) { sum[b] += mag[y * n + x]; cnt[b]++; }
    }
  const freq = new Float64Array(bins), value = new Float64Array(bins);
  const dc = sum[0] / cnt[0];
  for (let b = 0; b < bins; b++) { freq[b] = b / n; value[b] = sum[b] / cnt[b] / dc; }
  return { freq, value, mtf50: mtf50(freq, value) };
}

export function mtf50(freq: ArrayLike<number>, value: ArrayLike<number>): number {
  for (let i = 1; i < value.length; i++) {
    if (value[i] <= 0.5) {
      const t = (value[i - 1] - 0.5) / (value[i - 1] - value[i]);
      return freq[i - 1] + t * (freq[i] - freq[i - 1]);
    }
  }
  return freq[freq.length - 1];
}

/** Analytic MTF of a Gaussian PSF with standard deviation sigma (pixels). */
export function gaussianMtf(f: number, sigma: number): number {
  return Math.exp(-2 * Math.PI * Math.PI * sigma * sigma * f * f);
}

// ---------- seeded RNG for scene effects ----------

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
