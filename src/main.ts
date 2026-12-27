import '@fontsource-variable/inter';
import '@fontsource/jetbrains-mono/400.css';
import './style.css';
import { createGpu, type Gpu } from './gpu/backend';
import { Pipeline, type Stage } from './pipeline/render';
import { DEFAULTS, PRESETS, type Params, cameraOf, clone, exposureInfo } from './pipeline/params';
import { makePsf } from './pipeline/math';
import { type SystemMtf, blurCirclePx, fieldOfViewDeg, systemMtf } from './pipeline/camera';
import { createDetector, type Detector } from './detect/yolox';
import { type Box, match, meanScore } from './detect/metrics';
import { drawHistory, drawPsf, drawSweep, drawSystemMtf, cssVar } from './ui/charts';
import { RES_FACTORS, nyquist, readoutPixelMtf, sensorSize } from './pipeline/resolution';
import { mtf50 } from './pipeline/math';
import { info as ortInfo } from './ort';
import { createTracker } from './track/mode';
import { actualFov, buildDistortMap, imagePoint, remapImage, isIdentity, lensFor, mapBox, rectifiedLens, type Intrinsics, type Undistort } from './pipeline/distortion';
import samples from './data/samples.json';

interface Sample { id: string; title: string; alt: string; file: string; width: number; height: number; gt: { cls: string; box: number[] }[] }
const SAMPLES = samples as Sample[];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const params: Params = clone(DEFAULTS);
const BASE = import.meta.env.BASE_URL;
const query = new URLSearchParams(location.search);

let gpu: Gpu;
let pipe: Pipeline | null = null;
let detector: Detector | null = null;
let current: { sample: Sample | null; w: number; h: number; scale: number; clean: Box[] | null; gt: Box[] } | null = null;
let lastBoxes: Box[] = [];
const history: { conf: number; recall: number | null; agree: number; count: number }[] = [];
let renderQueued = false;
let detectQueued = false;
let detecting = false;
let pipeMs = 0;
let detMs = 0;
let activePreset = 'clean';

// ---------- controls ----------

type Ctl =
  | { kind: 'range'; path: string; label: string; min: number; max: number; step: number; unit?: string; fmt?: (v: number) => string; help?: string; log?: boolean }
  | { kind: 'check'; path: string; label: string; help?: string }
  | { kind: 'select'; path: string; label: string; options: [string, string][] };

interface Section { id: keyof Params; key?: string; title: string; stage: Stage; controls: Ctl[]; extra?: string; open?: boolean }

const SECTIONS: Section[] = [
  {
    id: 'weather', title: 'Weather', stage: 'scene', controls: [
      { kind: 'range', path: 'rain', label: 'Rain rate (streaks near, veil far)', min: 0, max: 100, step: 0.5, fmt: (v) => `${v.toFixed(v < 10 ? 1 : 0)} mm/h` },
      { kind: 'range', path: 'angle', label: 'Wind angle', min: -40, max: 40, step: 1, unit: '°' },
      { kind: 'range', path: 'haze', label: 'Extra mist', min: 0, max: 0.6, step: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { kind: 'range', path: 'drops', label: 'Drops on the cover glass', min: 0, max: 40, step: 1 },
      { kind: 'range', path: 'dropSize', label: 'Drop size (radius)', min: 1, max: 40, step: 0.5, fmt: (v) => `${v}% width ≈ ${((v / 100) * (current?.w ?? 640) * params.optics.pixelUm * 1e-3 * params.optics.glassMm / params.optics.focalMm).toFixed(2)} mm` },
      { kind: 'range', path: 'contact', label: 'Drop contact angle', min: 0, max: 90, step: 1, unit: '°' },
      { kind: 'check', path: 'glare', label: 'Veiling glare from the drops' },
    ],
  },
  {
    id: 'optics', title: 'Lens', stage: 'scene', open: true, extra: 'optics', controls: [
      { kind: 'range', path: 'defocus', label: 'Defocus (disc radius)', min: 0, max: 10, step: 0.1, unit: ' px' },
      { kind: 'range', path: 'sigma', label: 'Aberration (Gaussian σ)', min: 0, max: 4, step: 0.05, unit: ' px' },
      { kind: 'range', path: 'chromaLong', label: 'Axial colour (R/B defocus)', min: 0, max: 3, step: 0.1, unit: ' px' },
      { kind: 'range', path: 'chromaLat', label: 'Lateral colour (R/B scale)', min: -8, max: 8, step: 0.5, fmt: (v) => `${v.toFixed(1)}‰` },
      { kind: 'range', path: 'fNumber', label: 'Aperture', min: 0, max: 1.35, step: 0.01, log: true, fmt: (v) => `f/${v.toFixed(v < 10 ? 1 : 0)}` },
      { kind: 'range', path: 'focalMm', label: 'Focal length', min: 1, max: 8, step: 0.1, unit: ' mm' },
      { kind: 'range', path: 'focusM', label: 'Focus distance', min: -0.5, max: 2, step: 0.01, log: true, fmt: (v) => `${v < 10 ? v.toFixed(1) : v.toFixed(0)} m` },
      { kind: 'range', path: 'pixelUm', label: 'Pixel pitch', min: 0.8, max: 6, step: 0.1, unit: ' µm' },
      { kind: 'range', path: 'fill', label: 'Pixel fill factor', min: 0.3, max: 1, step: 0.01, fmt: (v) => v.toFixed(2) },
      { kind: 'range', path: 'glassMm', label: 'Cover glass distance', min: 2, max: 30, step: 0.5, unit: ' mm' },
      { kind: 'check', path: 'diffraction', label: 'Diffraction (Airy, per colour)' },
      { kind: 'check', path: 'field', label: 'Field-dependent blur (corners)' },
      { kind: 'range', path: 'corner', label: 'Corner softening (σ)', min: 0, max: 5, step: 0.05, unit: ' px' },
      { kind: 'range', path: 'astig', label: 'Astigmatism (tangential σ)', min: 0, max: 4, step: 0.05, unit: ' px' },
      { kind: 'check', path: 'vignette', label: 'Natural vignetting (cos⁴)' },
    ],
  },
  {
    id: 'optics', title: 'Lens geometry', stage: 'scene', key: 'geometry', extra: 'geometry', controls: [
      { kind: 'select', path: 'model', label: 'Projection', options: [['pinhole', 'Rectilinear (Brown-Conrady)'], ['fisheye', 'Fisheye (equidistant)']] },
      { kind: 'range', path: 'fov', label: 'Field of view (sets the focal length)', min: 30, max: 175, step: 1, unit: '°' },
      { kind: 'check', path: 'fit', label: 'Fit the photo (focal length with no black corners)' },
      { kind: 'range', path: 'sceneFov', label: 'Field of view of the photo (assumed)', min: 40, max: 120, step: 1, unit: '°' },
      { kind: 'range', path: 'ppx', label: 'Principal point x', min: -10, max: 10, step: 0.1, unit: '%' },
      { kind: 'range', path: 'ppy', label: 'Principal point y', min: -10, max: 10, step: 0.1, unit: '%' },
      { kind: 'range', path: 'k1', label: 'Radial k1 (− barrel, + pincushion)', min: -0.6, max: 0.6, step: 0.005, fmt: (v) => v.toFixed(3) },
      { kind: 'range', path: 'k2', label: 'Radial k2', min: -0.3, max: 0.3, step: 0.005, fmt: (v) => v.toFixed(3) },
      { kind: 'range', path: 'k3', label: 'Radial k3', min: -0.1, max: 0.1, step: 0.002, fmt: (v) => v.toFixed(3) },
      { kind: 'range', path: 'p1', label: 'Tangential p1 (rectilinear only)', min: -0.03, max: 0.03, step: 0.0005, fmt: (v) => v.toFixed(4) },
      { kind: 'range', path: 'p2', label: 'Tangential p2 (rectilinear only)', min: -0.03, max: 0.03, step: 0.0005, fmt: (v) => v.toFixed(4) },
    ],
  },
  {
    id: 'sensor', title: 'Sensor', stage: 'sensor', controls: [
      { kind: 'range', path: 'light', label: 'Scene light', min: -2.5, max: 0, step: 0.05, fmt: (v) => { const p = Math.pow(10, v) * 100; return `${p >= 10 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p.toFixed(2)}% daylight`; } },
      { kind: 'check', path: 'ae', label: 'Auto exposure (time first, then gain)' },
      { kind: 'range', path: 'exposureMs', label: 'Exposure time', min: -0.6, max: 2, step: 0.01, log: true, fmt: fmtMs },
      { kind: 'range', path: 'gain', label: 'Analogue gain', min: 1, max: 16, step: 0.25, fmt: (v) => `×${v} (ISO ${Math.round(100 * v)})` },
      { kind: 'range', path: 'fullWell', label: 'Full well', min: 2000, max: 40000, step: 500, unit: ' e⁻' },
      { kind: 'range', path: 'readNoise', label: 'Read noise', min: 0, max: 20, step: 0.1, unit: ' e⁻' },
      { kind: 'range', path: 'blackLevel', label: 'Black level', min: 0, max: 256, step: 1, unit: ' DN₁₀' },
      { kind: 'range', path: 'bits', label: 'Bit depth', min: 6, max: 14, step: 1, unit: ' bit' },
      { kind: 'check', path: 'shot', label: 'Shot noise (photon statistics)' },
      { kind: 'check', path: 'read', label: 'Read noise (electronics)' },
      { kind: 'select', path: 'res', label: 'Resolution (same sensor, bigger pixels)', options: [['1', 'Full: 1× pixels'], ['2', '1/2 per axis, pitch ×2'], ['4', '1/4 per axis, pitch ×4'], ['8', '1/8 per axis, pitch ×8']] },
      { kind: 'select', path: 'readout', label: 'Readout at lower resolution', options: [['binned', 'Binned (k×k mean)'], ['skipped', 'Skipped (every k-th pixel)']] },
    ],
  },
  {
    id: 'isp', title: 'ISP', stage: 'isp', open: true, controls: [
      { kind: 'check', path: 'black', label: 'Black level subtraction' },
      { kind: 'select', path: 'demosaic', label: 'Demosaic', options: [['none', 'Off (raw mosaic)'], ['bilinear', 'Bilinear'], ['mhc', 'Malvar-He-Cutler']] },
      { kind: 'check', path: 'wb', label: 'White balance' },
      { kind: 'range', path: 'wbShift', label: 'WB shift (cool to warm)', min: -1, max: 1, step: 0.02, fmt: (v) => v.toFixed(2) },
      { kind: 'range', path: 'gainEv', label: 'Digital gain', min: -2, max: 2, step: 0.1, unit: ' EV' },
      { kind: 'check', path: 'ccm', label: 'Colour correction matrix' },
      { kind: 'range', path: 'ccmStrength', label: 'CCM strength', min: 0, max: 1.5, step: 0.05, fmt: (v) => v.toFixed(2) },
      { kind: 'check', path: 'denoise', label: 'Denoise (bilateral)' },
      { kind: 'range', path: 'denoiseStrength', label: 'Denoise strength', min: 0, max: 1, step: 0.05, fmt: (v) => v.toFixed(2) },
      { kind: 'range', path: 'denoiseRange', label: 'Edge threshold', min: 0.01, max: 0.3, step: 0.005, fmt: (v) => v.toFixed(3) },
      { kind: 'check', path: 'sharpen', label: 'Sharpen (unsharp mask)' },
      { kind: 'range', path: 'sharpenAmount', label: 'Sharpen amount', min: 0, max: 4, step: 0.05, fmt: (v) => v.toFixed(2) },
      { kind: 'range', path: 'sharpenRadius', label: 'Sharpen radius', min: 0.5, max: 3, step: 0.1, unit: ' px' },
      { kind: 'check', path: 'tone', label: 'Tone curve' },
      { kind: 'check', path: 'gamma', label: 'sRGB gamma' },
      { kind: 'range', path: 'gammaExp', label: 'Gamma exponent (0.45 ≈ sRGB; 4th of 8 ISP blocks for harm)', min: 0.1, max: 2, step: 0.01, fmt: (v) => v.toFixed(2) },
      { kind: 'select', path: 'undistort', label: 'Undistort (rectify the lens)', options: [['off', 'Off'], ['crop', 'Crop: no black border'], ['full', 'Full view: keep every pixel']] },
      { kind: 'range', path: 'contrast', label: 'Contrast', min: 0.5, max: 2, step: 0.01, fmt: (v) => v.toFixed(2) },
      { kind: 'range', path: 'saturation', label: 'Saturation', min: 0, max: 2, step: 0.01, fmt: (v) => v.toFixed(2) },
    ],
  },
];

const inputs: { sec: Section; ctl: Ctl; el: HTMLInputElement | HTMLSelectElement; out?: HTMLOutputElement }[] = [];

function getVal(sec: Section, path: string): unknown { return (params[sec.id] as Record<string, unknown>)[path]; }
function setVal(sec: Section, path: string, v: unknown) { (params[sec.id] as Record<string, unknown>)[path] = v; }

function fmt(ctl: Ctl & { kind: 'range' }, v: number) {
  return ctl.fmt ? ctl.fmt(v) : `${Number.isInteger(ctl.step) ? v.toFixed(0) : v.toFixed(ctl.step < 0.1 ? 2 : 1)}${ctl.unit ?? ''}`;
}

function buildPanel() {
  const panel = $('controls');
  for (const sec of SECTIONS) {
    const det = document.createElement('details');
    det.className = 'sec';
    det.open = sec.open ?? window.innerWidth > 900;
    const sum = document.createElement('summary');
    sum.innerHTML = `<h2>${sec.title}</h2>`;
    det.append(sum);
    if (sec.extra === 'optics') {
      const ex = document.createElement('div');
      ex.className = 'optics-viz';
      ex.innerHTML = `
        <figure><figcaption>PSF</figcaption><canvas id="psf" role="img" aria-label="Point spread function"></canvas></figure>
        <figure><figcaption>System MTF <span class="mono" id="mtf50"></span>
          <span class="mtf-where" role="radiogroup" aria-label="Field position">
            <label><input type="radio" name="mtf-where" value="centre" checked /> centre</label>
            <label><input type="radio" name="mtf-where" value="corner" /> corner</label></span></figcaption>
          <canvas id="mtf" role="img" aria-label="System MTF: lens, diffraction and pixel aperture, and their product"></canvas>
          <p class="mtf-key mono">— system · faint: lens, - - diffraction, ··· pixel</p>
          <p class="mtf-info mono" id="mtf-info" aria-live="polite"></p></figure>`;
      det.append(ex);
      ex.querySelectorAll<HTMLInputElement>('input[name="mtf-where"]').forEach((r) => r.addEventListener('change', updateOpticsViz));
    }
    const body = document.createElement('div');
    body.className = 'ctls';
    for (const ctl of sec.controls) {
      const id = `c-${sec.id}-${ctl.path}`;
      const row = document.createElement('div');
      row.className = `ctl ${ctl.kind}`;
      if (ctl.kind === 'range') {
        row.innerHTML = `<label for="${id}">${ctl.label}</label><output for="${id}" class="mono"></output>
          <input type="range" id="${id}" min="${ctl.min}" max="${ctl.max}" step="${ctl.step}" />`;
        const el = row.querySelector('input')!;
        const out = row.querySelector('output')!;
        el.addEventListener('input', () => {
          const v = ctl.log ? +Math.pow(10, parseFloat(el.value)).toPrecision(3) : parseFloat(el.value);
          setVal(sec, ctl.path, v); out.value = fmt(ctl, v); changed(sec.stage);
        });
        inputs.push({ sec, ctl, el, out });
      } else if (ctl.kind === 'check') {
        row.innerHTML = `<label><input type="checkbox" id="${id}" /> ${ctl.label}</label>`;
        const el = row.querySelector('input')!;
        el.addEventListener('change', () => { setVal(sec, ctl.path, el.checked); changed(sec.stage); });
        inputs.push({ sec, ctl, el });
      } else {
        row.innerHTML = `<label for="${id}">${ctl.label}</label><select id="${id}">${ctl.options.map(([v, l]) => `<option value="${v}">${l}</option>`).join('')}</select>`;
        const el = row.querySelector('select')!;
        el.addEventListener('change', () => { setVal(sec, ctl.path, typeof getVal(sec, ctl.path) === 'number' ? Number(el.value) : el.value); changed(sec.stage); });
        inputs.push({ sec, ctl, el });
      }
      body.append(row);
    }
    if (sec.extra === 'geometry' || (sec.id === 'isp')) {
      const info = document.createElement('p');
      info.className = 'exp-info mono';
      info.id = sec.extra === 'geometry' ? 'lens-info' : 'rect-info';
      info.setAttribute('aria-live', 'polite');
      body.append(info);
    }
    if (sec.id === 'sensor') {
      const res = document.createElement('div');
      res.className = 'res-viz';
      res.innerHTML = `<p class="exp-info mono" id="res-info" aria-live="polite"></p>
        <div class="res-charts">
          <figure><figcaption>Detections vs resolution</figcaption><canvas id="res-count" role="img" aria-label="Number of detections at each readout resolution, binned and skipped"></canvas></figure>
          <figure><figcaption>Mean confidence vs resolution (gap: no detections)</figcaption><canvas id="res-conf" role="img" aria-label="Mean detection confidence at each readout resolution, binned and skipped"></canvas></figure>
        </div>
        <button type="button" class="reset" id="res-sweep">Run the resolution sweep (8 detector runs)</button>`;
      body.append(res);
      res.querySelector('#res-sweep')!.addEventListener('click', () => { sweepResolution(); });
    }
    if (sec.id === 'sensor') {
      const info = document.createElement('p');
      info.className = 'exp-info mono';
      info.id = 'exp-info';
      info.setAttribute('aria-live', 'polite');
      body.append(info);
    }
    const reset = document.createElement('button');
    reset.type = 'button';
    reset.className = 'reset';
    reset.textContent = `Reset ${sec.title.toLowerCase()}`;
    reset.addEventListener('click', () => {
      // reset only this section's controls (two sections share the optics parameters)
      const d = clone(DEFAULTS)[sec.id] as Record<string, unknown>;
      for (const c of sec.controls) setVal(sec, c.path, d[c.path]);
      syncInputs(); changed(sec.stage);
    });
    body.append(reset);
    det.append(body);
    panel.append(det);
  }
}

function syncInputs() {
  for (const { sec, ctl, el, out } of inputs) {
    const v = getVal(sec, ctl.path);
    if (ctl.kind === 'check') (el as HTMLInputElement).checked = !!v;
    else el.value = String(ctl.kind === 'range' && ctl.log ? Math.log10(v as number) : v);
    if (out && ctl.kind === 'range') out.value = fmt(ctl, v as number);
  }
  updateExposureInfo();
  updateLensInfo();
}

/** Lens geometry readout, the auto focal length when fitting, and the cost of undistortion. */
function updateLensInfo() {
  const el = document.getElementById('lens-info');
  const o = params.optics;
  const w = current?.w ?? 640, h = current?.h ?? 480;
  const lens = lensFor(o, w, h);
  const fovOf = (f: number) => (o.model === 'fisheye' ? (w / 2 / f) * 2 : 2 * Math.atan(w / 2 / f)) * 180 / Math.PI;
  for (const { sec, ctl, el: input, out } of inputs) {
    if (sec.key !== 'geometry' || ctl.kind !== 'range') continue;
    if (ctl.path === 'fov') {
      input.disabled = o.fit;
      const v = o.fit ? fovOf(lens.f) : o.fov;
      input.value = String(v);
      if (out) out.value = o.fit ? `fit ${v.toFixed(0)}°` : fmt(ctl, v);
    }
    if (ctl.path === 'p1' || ctl.path === 'p2') input.disabled = o.model === 'fisheye';
  }
  if (el) {
    el.textContent = isIdentity(o) ? 'Ideal pinhole, same view as the photo: no remapping.'
      : `focal ${lens.f.toFixed(0)} px · actual horizontal FOV ${actualFov(o, w, h).toFixed(0)}° · black: outside the photo's view`;
  }
  const r = document.getElementById('rect-info');
  if (r) {
    const u = params.isp.undistort;
    if (u === 'off' || isIdentity(o)) r.textContent = u === 'off' ? '' : 'Undistort: nothing to rectify.';
    else {
      const rl = rectifiedLens(o, u, w, h, lens);
      const scale = rl.f / lens.f;
      r.textContent = u === 'crop'
        ? `Undistort (crop): centre magnified ×${scale.toFixed(2)}; edges are stretched from fewer camera pixels, so they are softer`
        : `Undistort (full view): centre shrunk to ×${scale.toFixed(2)} of the camera's resolution; black borders where no pixel exists`;
    }
  }
}

const RES_LABELS = ['1×', '½', '¼', '⅛'];
let sweep: { binned: { count: number; conf: number }[]; skipped: { count: number; conf: number }[] } | null = null;
let sweeping = false;

function updateResInfo() {
  const el = document.getElementById('res-info');
  if (!el) return;
  const k = params.sensor.res, w = current?.w ?? 640, h = current?.h ?? 480;
  const [sw, sh] = sensorSize(w, h, k);
  el.textContent = `${sw}×${sh} px at ${(params.optics.pixelUm * k).toFixed(1)} µm · Nyquist ${nyquist(k).toFixed(3)} cy/px of the full sensor`
    + (k > 1 ? (params.sensor.readout === 'binned' ? ' · binned: k² the light per pixel, finer detail averaged away' : ' · skipped: detail above Nyquist aliases') : '');
  $('viewer').classList.toggle('pixelated', k > 1);
  drawSweepCharts();
}

function drawSweepCharts() {
  const a = document.getElementById('res-count') as HTMLCanvasElement | null, b = document.getElementById('res-conf') as HTMLCanvasElement | null;
  if (!a || !b) return;
  const cur = RES_FACTORS.indexOf(params.sensor.res as 1);
  // mean confidence is undefined without detections: leave a gap rather than plot 0
  const get = (r: 'binned' | 'skipped', f: 'count' | 'conf') => RES_LABELS.map((_, i) => {
    const x = sweep?.[r][i];
    return !x || (f === 'conf' && x.count === 0) ? null : x[f];
  });
  const maxCount = Math.max(4, ...(sweep ? [...sweep.binned, ...sweep.skipped].map((x) => x.count) : [0]));
  drawSweep(a, RES_LABELS, [{ label: 'binned', values: get('binned', 'count'), dash: [] }, { label: 'skipped', values: get('skipped', 'count'), dash: [5, 4] }], maxCount, (v) => v.toFixed(0), cur);
  drawSweep(b, RES_LABELS, [{ label: 'binned', values: get('binned', 'conf'), dash: [] }, { label: 'skipped', values: get('skipped', 'conf'), dash: [5, 4] }], 1, (v) => v.toFixed(1), cur);
}

/** Run the detector at every readout resolution, binned and skipped, with all other settings as they are. */
async function sweepResolution() {
  if (!pipe || !detector || !current || sweeping) return;
  sweeping = true;
  const btn = $<HTMLButtonElement>('res-sweep');
  btn.disabled = true;
  while (detecting) await new Promise((r) => setTimeout(r, 20));
  detecting = true; // hold the live detector loop
  const keep = { res: params.sensor.res, readout: params.sensor.readout };
  const res: NonNullable<typeof sweep> = { binned: [], skipped: [] };
  try {
    for (const readout of ['binned', 'skipped'] as const) {
      for (const k of RES_FACTORS) {
        params.sensor.res = k; params.sensor.readout = readout;
        pipe.invalidate('scene');
        pipe.render(params);
        const boxes = await detectOutput();
        res[readout].push({ count: boxes.length, conf: meanScore(boxes) });
      }
    }
    sweep = res;
  } finally {
    Object.assign(params.sensor, keep);
    detecting = false;
    sweeping = false;
    btn.disabled = false;
    pipe.invalidate('scene');
    changed('sensor', true);
  }
}

function fmtMs(v: number) { return v >= 10 ? `${v.toFixed(0)} ms` : v >= 1 ? `${v.toFixed(1)} ms` : `${v.toFixed(2)} ms`; }

/** Effective exposure readout; with auto exposure on, the time and gain sliders show what AE chose. */
function updateExposureInfo() {
  const el = document.getElementById('exp-info');
  if (!el) return;
  const x = exposureInfo(params.sensor);
  const ev = `${x.ev >= 0 ? '+' : '−'}${Math.abs(x.ev).toFixed(1)}`;
  el.textContent = `Exposure ${ev} EV vs clean · ${fmtMs(x.exposureMs)} × ${x.gain.toFixed(2)} · white ${Math.round(x.whiteElectrons)} e⁻ · clips at ${Math.round(x.clipElectrons)} e⁻ · read ${x.readNoiseE.toFixed(1)} e⁻`;
  for (const { sec, ctl, el: input, out } of inputs) {
    if (sec.id !== 'sensor' || (ctl.path !== 'exposureMs' && ctl.path !== 'gain') || ctl.kind !== 'range') continue;
    input.disabled = params.sensor.ae;
    if (params.sensor.ae) {
      const v = ctl.path === 'gain' ? x.gain : x.exposureMs;
      input.value = String(ctl.log ? Math.log10(v) : v);
      if (out) out.value = `auto ${fmt(ctl, +v.toPrecision(3))}`;
    } else {
      const v = params.sensor[ctl.path];
      input.value = String(ctl.log ? Math.log10(v) : v);
      if (out) out.value = fmt(ctl, v);
    }
  }
}

function buildPresets() {
  const row = $('presets');
  for (const p of PRESETS) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'preset';
    b.setAttribute('role', 'radio');
    b.dataset.id = p.id;
    b.textContent = p.name;
    b.addEventListener('click', () => applyPreset(p.id));
    row.append(b);
  }
}

function applyPreset(id: string) {
  const p = PRESETS.find((x) => x.id === id)!;
  for (const k of Object.keys(params) as (keyof Params)[]) Object.assign(params[k], clone(p.params)[k]);
  activePreset = id;
  for (const b of document.querySelectorAll<HTMLButtonElement>('.preset')) b.setAttribute('aria-checked', String(b.dataset.id === id));
  $('story').textContent = p.story;
  syncInputs();
  changed('scene', true);
}

function changed(stage: Stage, keepPreset = false) {
  if (!keepPreset && activePreset) {
    activePreset = '';
    for (const b of document.querySelectorAll<HTMLButtonElement>('.preset')) b.setAttribute('aria-checked', 'false');
    $('story').textContent = 'Custom settings.';
  }
  pipe?.invalidate(stage);
  tracker.invalidate(stage);
  updateExposureInfo();
  updateLensInfo();
  geomKey = '';
  if (stage === 'scene' || stage === 'sensor') updateOpticsViz();
  updateResInfo();
  queueRender();
}

function updateOpticsViz() {
  if (!pipe) return;
  // the pipeline builds the PSF during render; build here too so the view updates immediately
  {
    const o = params.optics, cam = cameraOf(params);
    const psf = makePsf(o, { camera: cam, diffraction: o.diffraction });
    const psfCanvas = document.getElementById('psf') as HTMLCanvasElement | null;
    const mtfCanvas = document.getElementById('mtf') as HTMLCanvasElement | null;
    if (!psfCanvas || !mtfCanvas) return;
    drawPsf(psfCanvas, psf);
    const fp = { field: o.field, corner: o.corner, astig: o.astig };
    const k = params.sensor.res, ro = params.sensor.readout;
    // the readout's pixel aperture: binned pixels are k times wider; skipped keep the small aperture
    const withReadout = (m: SystemMtf): SystemMtf => {
      const pixel = Float64Array.from(m.freq, (f) => readoutPixelMtf(f, k, ro, o.fill));
      const system = Float64Array.from(m.lens, (v, i) => v * m.diffraction[i] * pixel[i]);
      const m50 = mtf50(m.freq, system);
      return { ...m, pixel, system, mtf50: m50, mtf50Lpmm: m50 / (o.pixelUm * 1e-3) };
    };
    const centre = withReadout(systemMtf(o, cam, fp, 'centre', o.diffraction)), corner = withReadout(systemMtf(o, cam, fp, 'corner', o.diffraction));
    const where = (document.querySelector('input[name="mtf-where"]:checked') as HTMLInputElement | null)?.value ?? 'centre';
    drawSystemMtf(mtfCanvas, where === 'corner' ? corner : centre, o.pixelUm, nyquist(k));
    const f50 = (m: SystemMtf) => (m.mtf50 >= 0.5 ? '≥ 0.50' : m.mtf50.toFixed(3));
    $('mtf50').textContent = `MTF50 ${f50(where === 'corner' ? corner : centre)} cy/px`;
    const w = current?.w ?? 640;
    $('mtf-info').textContent = `MTF50 centre ${f50(centre)} cy/px (${Math.round(centre.mtf50Lpmm)} lp/mm) · corner ${f50(corner)} cy/px (${Math.round(corner.mtf50Lpmm)} lp/mm) · `
      + `Airy disc ${(2.44 * 0.54 * o.fNumber).toFixed(1)} µm · thin-lens FOV ${fieldOfViewDeg(cam, w).toFixed(0)}° (blur and rain only; the view is set in Lens geometry) · drops blurred over ${blurCirclePx(cam, cam.glassMm * 1e-3).toFixed(0)} px`;
  }
}

// ---------- rendering and detection ----------

function queueRender() {
  if (renderQueued || !pipe) return;
  renderQueued = true;
  requestAnimationFrame(frame);
}

function frame() {
  renderQueued = false;
  if (!pipe || !current) return;
  if (tracker.active) {
    // the tracker renders both views itself and runs on demand; no detector in this mode
    tracker.update();
    return;
  }
  const t0 = performance.now();
  if ($<HTMLInputElement>('live').checked) { pipe.seed = (pipe.seed + 1) >>> 0; pipe.invalidate('sensor'); }
  pipe.render(params);
  gpu.sync().then(() => {
    pipeMs = performance.now() - t0;
    showTimes();
  });
  detectQueued = true;
  runDetect();
  if ($<HTMLInputElement>('live').checked && !reduceMotion.matches) queueRender();
}

const detCanvas = document.createElement('canvas');
const detCtx = detCanvas.getContext('2d', { willReadFrequently: true })!;

/**
 * The detector reads the pipeline output texture back from the GPU rather than
 * the visible canvas: canvas readback is not reliable for WebGPU canvases.
 */
/** Read the pipeline output into the detector canvas (at the readout size) and run the detector; boxes in photo pixels. */
async function detectOutputTimed() {
  const p = pipe!, cur = current!;
  const f = await p.readOutput();
  const img = new ImageData(p.outW, p.outH);
  for (let i = 0; i < f.length; i++) img.data[i] = (i & 3) === 3 ? 255 : Math.round(f[i] * 255);
  detCanvas.width = p.outW; detCanvas.height = p.outH;
  detCtx.putImageData(img, 0, 0);
  // the detector scales the canvas to its input; boxes come back in photo coordinates (w x h)
  return detector!.detect(detCanvas, cur.w, cur.h);
}
async function detectOutput() { return (await detectOutputTimed()).boxes; }

async function runDetect() {
  if (!detector || !current || !pipe || detecting || !detectQueued) return;
  detectQueued = false;
  detecting = true;
  try {
    const cur = current;
    const { boxes, ms } = await detectOutputTimed();
    if (cur !== current) return;
    detMs = ms;
    lastBoxes = boxes;
    drawOverlay();
    record(boxes);
    showTimes();
  } finally {
    detecting = false;
    if (detectQueued) runDetect();
  }
}

// ground truth and the clean-image boxes live in photo coordinates: map them through the lens
let geomKey = '';
let mapped: { gt: Box[]; clean: Box[] | null } = { gt: [], clean: null };
function mappedRefs() {
  if (!current) return mapped;
  const o = params.optics, u: Undistort = params.isp.undistort;
  const key = JSON.stringify([o.model, o.fov, o.sceneFov, o.fit, o.ppx, o.ppy, o.k1, o.k2, o.k3, o.p1, o.p2, u, current.w, current.h, current.clean?.length]);
  if (key === geomKey) return mapped;
  geomKey = key;
  const m = (b: Box[]) => b.map((x) => mapBox(x, o, u, current!.w, current!.h)).filter((x): x is Box => !!x);
  mapped = { gt: m(current.gt), clean: current.clean ? m(current.clean) : null };
  return mapped;
}

function gtEval(boxes: Box[], gtIn?: Box[]) {
  if (!current || !current.gt.length) return null;
  const gt = gtIn ?? mappedRefs().gt;
  // small objects are judged at their size in the photo (boxes shrink near the edge of a wide lens)
  const big = gt.filter((g) => g.w * g.h >= 32 * 32 * current!.scale * current!.scale);
  return match(boxes, big, 0.5);
}

function record(boxes: Box[]) {
  if (!current) return;
  const g = gtEval(boxes);
  const refs = mappedRefs();
  const agree = refs.clean ? match(boxes, refs.clean, 0.5).f1 : 0;
  history.push({ conf: meanScore(boxes), recall: g ? g.recall : null, agree, count: boxes.length });
  if (history.length > 200) history.shift();
  updateResults();
}

function updateResults() {
  if (!current) return;
  const h = history[history.length - 1];
  const clean = current.clean ?? [];
  const gClean = gtEval(clean, current.gt);
  const tiles: [string, string, string][] = [
    ['Boxes', h ? String(h.count) : '–', `clean ${clean.length}${current.gt.length ? ` · truth ${current.gt.length}` : ''}`],
    ['Mean confidence', h ? h.conf.toFixed(2) : '–', `clean ${meanScore(clean).toFixed(2)}`],
    ['Recall vs truth', h && h.recall !== null ? `${Math.round(h.recall * 100)}%` : 'n/a', gClean ? `clean ${Math.round(gClean.recall * 100)}%` : 'no ground truth for your image'],
    ['Agreement with clean', h ? `${Math.round(h.agree * 100)}%` : '–', 'F1 vs clean-image boxes'],
  ];
  $('tiles').innerHTML = tiles.map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v mono">${v}</div><div class="s">${s}</div></div>`).join('');
  const last = history.slice(-40);
  drawHistory($('hist-conf'), last.map((x) => x.conf), clean.length ? meanScore(clean) : null);
  const hasGt = current.gt.length > 0;
  $('hist-recall-cap').textContent = hasGt ? 'Recall against ground truth (IoU 0.5)' : 'Agreement with the clean image (F1, IoU 0.5)';
  drawHistory($('hist-recall'), last.map((x) => (hasGt ? x.recall ?? 0 : x.agree)), hasGt ? gClean?.recall ?? null : 1);
  $('runs').innerHTML = history.slice(-10).reverse().map((x, i) =>
    `<tr><td>${history.length - i}</td><td>${x.count}</td><td>${x.conf.toFixed(2)}</td><td>${x.recall === null ? 'n/a' : Math.round(x.recall * 100) + '%'}</td><td>${Math.round(x.agree * 100)}%</td></tr>`).join('');
}

function showTimes() {
  $('times').textContent = `pipeline ${pipeMs.toFixed(1)} ms · detector ${detMs.toFixed(0)} ms`;
}

function drawOverlay() {
  const ov = $<HTMLCanvasElement>('overlay');
  const cv = gpu.canvas;
  const rect = cv.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  ov.width = Math.round(rect.width * dpr); ov.height = Math.round(rect.height * dpr);
  ov.style.width = `${rect.width}px`; ov.style.height = `${rect.height}px`;
  const ctx = ov.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!current) return;
  const s = rect.width / current.w;
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.textBaseline = 'top';
  if ($<HTMLInputElement>('show-gt').checked) {
    ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5; ctx.strokeStyle = 'rgba(255,255,255,0.9)';
    for (const g of mappedRefs().gt) ctx.strokeRect(g.x * s, g.y * s, g.w * s, g.h * s);
    ctx.setLineDash([]);
  }
  if ($<HTMLInputElement>('show-grid').checked) drawGrid(ctx, s);
  if (!$<HTMLInputElement>('show-boxes').checked) return;
  const col = cssVar('--box');
  for (const b of lastBoxes) {
    ctx.lineWidth = 2; ctx.strokeStyle = col;
    ctx.strokeRect(b.x * s, b.y * s, b.w * s, b.h * s);
    const label = `${b.cls} ${b.score.toFixed(2)}`;
    const tw = ctx.measureText(label).width + 8;
    const ty = b.y * s > 16 ? b.y * s - 16 : b.y * s;
    ctx.fillStyle = col; ctx.fillRect(b.x * s - 1, ty, tw, 16);
    ctx.fillStyle = '#04121a'; ctx.fillText(label, b.x * s + 3, ty + 2);
  }
}

/** Straight lines of the scene, drawn where the lens puts them (straight again after undistortion). */
function drawGrid(ctx: CanvasRenderingContext2D, s: number) {
  if (!current) return;
  const o: Intrinsics = params.optics, u = params.isp.undistort, w = current.w, h = current.h;
  const lens = lensFor(o, w, h);
  const rl = u !== 'off' && !isIdentity(o) ? rectifiedLens(o, u, w, h, lens) : undefined;
  ctx.save();
  ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(255, 214, 10, 0.85)';
  const N = 10, M = 48;
  const line = (f: (t: number) => [number, number]) => {
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i <= M; i++) {
      const [sx, sy] = f(i / M);
      const p = imagePoint(sx, sy, o, u, w, h, lens, rl);
      if (!p) { pen = false; continue; }
      if (pen) ctx.lineTo(p[0] * s, p[1] * s); else ctx.moveTo(p[0] * s, p[1] * s);
      pen = true;
    }
    ctx.stroke();
  };
  for (let k = 0; k <= N; k++) {
    line((t) => [(w * k) / N, h * t]);
    line((t) => [w * t, (h * k) / N]);
  }
  ctx.restore();
}

// ---------- images ----------

function maxSide() { return window.innerWidth < 700 ? 720 : 1024; }

async function loadBitmap(bmp: ImageBitmap, sample: Sample | null) {
  const scale = Math.min(1, maxSide() / Math.max(bmp.width, bmp.height));
  // even sizes keep the Bayer pattern whole
  const w = Math.max(2, Math.round((bmp.width * scale) / 2) * 2), h = Math.max(2, Math.round((bmp.height * scale) / 2) * 2);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  pipe?.dispose();
  pipe = new Pipeline(gpu, img);
  const orig = $<HTMLCanvasElement>('orig');
  orig.width = w; orig.height = h;
  orig.getContext('2d')!.drawImage(c, 0, 0);
  const sx = w / bmp.width;
  const gt: Box[] = sample ? sample.gt.map((g) => ({ x: g.box[0] * sx, y: g.box[1] * sx, w: g.box[2] * sx, h: g.box[3] * sx, cls: g.cls, score: 1 })) : [];
  current = { sample, w, h, scale: sx, clean: null, gt };
  history.length = 0;
  lastBoxes = [];
  geomKey = '';
  tracker.sampleChanged();
  $('viewer').style.aspectRatio = `${w} / ${h}`;
  $('gpu').setAttribute('aria-label', `Simulated camera output: ${sample ? sample.alt : 'your image'}`);
  for (const t of document.querySelectorAll<HTMLButtonElement>('.thumb')) t.setAttribute('aria-pressed', String(t.dataset.id === sample?.id));
  if (detector) {
    const { boxes } = await detector.detect(c, w, h);
    if (current.sample === sample) current.clean = boxes;
  }
  pipe.invalidate('scene');
  updateOpticsViz();
  queueRender();
}

async function loadSample(s: Sample) {
  const r = await fetch(BASE + s.file);
  await loadBitmap(await createImageBitmap(await r.blob()), s);
}

async function loadFile(f: File) {
  if (!f.type.startsWith('image/')) return;
  await loadBitmap(await createImageBitmap(f), null);
}

function buildThumbs() {
  const el = $('thumbs');
  for (const s of SAMPLES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'thumb';
    b.dataset.id = s.id;
    b.title = s.title;
    b.setAttribute('aria-label', `Sample: ${s.title}`);
    b.innerHTML = `<img src="${BASE + s.file}" alt="" loading="lazy" width="96" height="64" />`;
    b.addEventListener('click', () => loadSample(s));
    el.append(b);
  }
  $<HTMLInputElement>('file').addEventListener('change', (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (f) loadFile(f);
  });
  const viewer = $('viewer');
  const hint = $('drop-hint');
  viewer.addEventListener('dragover', (e) => { e.preventDefault(); hint.hidden = false; });
  viewer.addEventListener('dragleave', () => { hint.hidden = true; });
  viewer.addEventListener('drop', (e) => {
    e.preventDefault(); hint.hidden = true;
    const f = e.dataTransfer?.files?.[0];
    if (f) loadFile(f);
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());
}

// ---------- tracker mode ----------

const tracker = createTracker({
  gpu: () => gpu,
  params,
  pipe: () => pipe,
  source: () => (current ? $<HTMLCanvasElement>('orig') : null),
  sampleKey: () => `${current?.sample?.id ?? 'own'}:${current?.w}x${current?.h}`,
  base: BASE,
  ep: query.get('ep'),
});

function setMode(mode: 'detector' | 'tracker') {
  const on = mode === 'tracker';
  for (const b of document.querySelectorAll<HTMLButtonElement>('[data-mode]')) b.setAttribute('aria-checked', String(b.dataset.mode === mode));
  $('track').hidden = !on;
  for (const id of ['gpu', 'overlay']) $(id).hidden = on;
  if (on) { $('orig').hidden = true; } else { $('orig').hidden = !$<HTMLInputElement>('split').checked; }
  $('tracker-sec').hidden = !on;
  $('results-sec').hidden = on;
  document.querySelector<HTMLElement>('.viewer-bar .toggles')!.hidden = on;
  if (!on && current) $('viewer').style.aspectRatio = `${current.w} / ${current.h}`;
  tracker.setActive(on);
  if (!on) { pipe?.invalidate('isp'); queueRender(); }
}

// ---------- start ----------

async function main() {
  buildPanel();
  buildPresets();
  buildThumbs();
  const gpuPref = (query.get('gpu') as 'webgpu' | 'webgl2' | null) ?? 'auto';
  gpu = await createGpu($('gpu'), gpuPref);
  gpu.canvas.id = 'gpu';
  $('gpu-chip').textContent = `GPU ${gpu.kind === 'webgpu' ? 'WebGPU' : 'WebGL2'}`;
  let leaving = false;
  window.addEventListener('pagehide', () => { leaving = true; });
  gpu.lost.then((why) => {
    if (leaving) return;
    // degrade gracefully: reload on the WebGL2 path
    console.warn('[sensor-lab] GPU device lost, switching to WebGL2:', why);
    const q = new URLSearchParams(location.search);
    q.set('gpu', 'webgl2');
    location.replace(`${location.pathname}?${q}`);
  });
  for (const id of ['show-boxes', 'show-gt', 'show-grid']) $(id).addEventListener('change', drawOverlay);
  $('split').addEventListener('change', () => { $('orig').hidden = !$<HTMLInputElement>('split').checked; });
  $('live').addEventListener('change', () => queueRender());
  window.addEventListener('resize', () => { drawOverlay(); updateResults(); updateOpticsViz(); if (tracker.active) tracker.redraw(); });
  tracker.build();
  for (const b of document.querySelectorAll<HTMLButtonElement>('[data-mode]')) b.addEventListener('click', () => setMode(b.dataset.mode as 'detector' | 'tracker'));
  const detPref = (query.get('ep') as 'webgpu' | 'wasm' | null) ?? 'auto';
  const detP = createDetector(BASE + 'models/yolox_nano.onnx', detPref).then((d) => {
    detector = d;
    $('det-chip').textContent = `Detector ${d.backend === 'webgpu' ? 'WebGPU' : 'WASM'}`;
    return d;
  }).catch((e) => {
    $('det-chip').textContent = 'Detector unavailable';
    console.error(e);
    return null;
  });
  applyPreset(query.get('preset') ?? 'clean');
  await detP;
  const first = SAMPLES.find((s) => s.id === query.get('sample')) ?? SAMPLES[0];
  await loadSample(first);
  $('loading').hidden = true;
  if (query.get('mode') === 'tracker') setMode('tracker');
  document.body.dataset.ready = '1';
}

// hooks for the end-to-end tests and the screenshot script
declare global { interface Window { __lab: unknown } }
window.__lab = {
  get backend() { return { gpu: gpu?.kind, detector: detector?.backend }; },
  get boxes() { return lastBoxes; },
  get clean() { return current?.clean; },
  get idle() { return !detecting && !detectQueued && !renderQueued; },
  get history() { return history; },
  get times() { return { pipeMs, detMs }; },
  applyPreset,
  params,
  changed,
  colorRoundTrip: () => pipe!.colorRoundTrip(),
  readOutput: () => pipe!.readOutput(),
  get exposure() { return exposureInfo(params.sensor); },
  readRaw: () => pipe!.readRaw(),
  readScene: () => pipe!.readScene(),
  readDrops: () => pipe!.readDrops(),
  get ort() { return { ...ortInfo }; },
  get size() { return current ? { w: current.w, h: current.h } : null; },
  get seed() { return pipe?.seed; },
  get outSize() { return pipe ? { w: pipe.outW, h: pipe.outH } : null; },
  tracker,
  setMode,
  sweepResolution,
  get sweep() { return sweep; },
  geometry: { buildDistortMap, remapImage, mapped: () => mappedRefs() },
  /** Median timings: full pipeline (from scene), ISP only, and the detector. */
  async bench(n = 10) {
    const med = (a: number[]) => a.sort((x, y) => x - y)[a.length >> 1];
    const run = async (stage: Stage) => {
      const t: number[] = [];
      for (let i = 0; i < n; i++) {
        pipe!.invalidate(stage);
        const t0 = performance.now();
        pipe!.render(params);
        await gpu.sync();
        t.push(performance.now() - t0);
      }
      return med(t);
    };
    const full = await run('scene');
    const isp = await run('isp');
    const d: number[] = [];
    for (let i = 0; i < Math.min(n, 5); i++) d.push((await detector!.detect(detCanvas, current!.w, current!.h)).ms);
    return { full, isp, detector: med(d), size: [current!.w, current!.h], psf: pipe!.psf?.size };
  },
};

reduceMotion.addEventListener('change', () => { if (reduceMotion.matches) $<HTMLInputElement>('live').checked = false; });

main().catch((e) => {
  console.error(e);
  $('loading').textContent = `Sorry, this browser cannot run the lab: ${(e as Error).message}`;
});
