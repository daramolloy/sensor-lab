// Realism pass (26 Dec) on the GPU: rain streaks and veil, drops on the cover glass,
// diffraction, field-dependent blur and vignetting. Reads the scene texture (before the sensor).
import { expect, test, type Page } from '@playwright/test';

const URL = './?ep=wasm&gpu=webgl2';
type Over = Record<string, Record<string, number | boolean | string>>;

async function setup(page: Page) {
  await page.goto(URL);
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  await page.evaluate(() => {
    (window as any).__scene = async (over: Record<string, Record<string, unknown>>) => {
      const lab = (window as any).__lab;
      lab.applyPreset('clean');
      for (const k of Object.keys(over)) Object.assign(lab.params[k], over[k]);
      lab.changed('scene', true);
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 60)));
      const s: Float32Array = await lab.readScene();
      const { w, h } = lab.size;
      const Y = new Float32Array(w * h);
      for (let i = 0; i < w * h; i++) Y[i] = 0.3 * s[i * 4] + 0.55 * s[i * 4 + 1] + 0.15 * s[i * 4 + 2];
      return { w, h, Y: Array.from(Y) };
    };
  });
}

interface Img { w: number; h: number; Y: number[] }
const scene = (page: Page, over: Over): Promise<Img> => page.evaluate((o) => (window as any).__scene(o), over);

/** Least-squares fit rain = a clean + b: a is the veil transmission; the residual is the streaks. */
function veilFit(rain: Img, clean: Img) {
  const n = rain.Y.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { const x = clean.Y[i], y = rain.Y[i]; sx += x; sy += y; sxx += x * x; sxy += x * y; }
  const a = (n * sxy - sx * sy) / (n * sxx - sx * sx), b = (sy - a * sx) / n;
  const res = rain.Y.map((y, i) => y - (a * clean.Y[i] + b));
  const streak = res.reduce((acc, v) => acc + Math.abs(v), 0) / n;
  return { a, b, res, streak };
}

/** Lag (px) at which the vertical autocorrelation of a residual image falls to 0.5. */
function corrLength(res: number[], w: number, h: number): number {
  const m = res.reduce((a, b) => a + b, 0) / res.length;
  const r = res.map((v) => v - m);
  const ac = (lag: number) => {
    let s = 0;
    for (let y = 0; y < h - lag; y++) for (let x = 0; x < w; x++) s += r[y * w + x] * r[(y + lag) * w + x];
    return s / ((h - lag) * w);
  };
  const a0 = ac(0);
  let prev = 1;
  for (let lag = 1; lag < 200; lag++) {
    const v = ac(lag) / a0;
    if (v <= 0.5) return lag - 1 + (prev - 0.5) / (prev - v);
    prev = v;
  }
  return 200;
}

function gradP99(Y: number[], w: number, h: number): number {
  const g: number[] = [];
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    g.push(Math.hypot(Y[i + 1] - Y[i - 1], Y[i + w] - Y[i - w]) / 2);
  }
  g.sort((a, b) => a - b);
  return g[Math.floor(0.99 * g.length)];
}

const diff = (a: Img, b: Img) => a.Y.map((v, i) => v - b.Y[i]);
const meanAbs = (d: number[]) => d.reduce((s, v) => s + Math.abs(v), 0) / d.length;

test.describe.configure({ mode: 'serial' });

test('rain: zero rain adds nothing; more rain gives more streaks and a stronger far-rain veil', async ({ page }) => {
  await setup(page);
  const vertical = { angle: 0 };
  const clean = await scene(page, { weather: vertical });
  const zero = await scene(page, { weather: { ...vertical, rain: 0 } });
  expect(meanAbs(diff(zero, clean))).toBe(0);
  let prevLoss = 0, prevStreak = 0;
  for (const rate of [5, 25, 100]) {
    const f = veilFit(await scene(page, { weather: { ...vertical, rain: rate } }), clean);
    const loss = 1 - f.a;
    console.log(`rain ${rate} mm/h: contrast loss ${loss.toFixed(4)}, streak residual ${f.streak.toExponential(3)}`);
    expect(loss).toBeGreaterThan(prevLoss);
    expect(f.streak).toBeGreaterThan(prevStreak);
    prevLoss = loss; prevStreak = f.streak;
  }
});

test('rain: streaks get longer in proportion to the exposure time', async ({ page }) => {
  await setup(page);
  const w0 = { angle: 0, rain: 50 };
  const clean = await scene(page, { weather: { angle: 0 } });
  const len: number[] = [];
  for (const ms of [4, 16]) {
    const r = await scene(page, { weather: w0, sensor: { exposureMs: ms } });
    const f = veilFit(r, clean);
    len.push(corrLength(f.res, r.w, r.h));
  }
  console.log(`streak correlation length 4 ms ${len[0].toFixed(2)} px, 16 ms ${len[1].toFixed(2)} px, ratio ${(len[1] / len[0]).toFixed(2)}`);
  expect(len[1] / len[0]).toBeGreaterThan(2.5);
  expect(len[1] / len[0]).toBeLessThan(5);
});

test('drops on the cover glass are soft blobs at normal focus and sharpen at small apertures', async ({ page }) => {
  await setup(page);
  const drops = { drops: 15, dropSize: 9, glare: false };
  const base = await scene(page, {});
  const d2 = await scene(page, { weather: drops });
  expect(meanAbs(diff(d2, base))).toBeGreaterThan(0.002); // they are there
  // steepest edge of the drops' coverage of the aperture, per sensor pixel
  const coverageEdge = (fNumber: number) => page.evaluate(async (N) => {
    const lab = (window as any).__lab;
    lab.applyPreset('clean');
    Object.assign(lab.params.weather, { drops: 15, dropSize: 9, glare: false });
    lab.params.optics.fNumber = N;
    lab.changed('scene', true);
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 60)));
    const d = await lab.readDrops();
    let g = 0;
    for (let y = 1; y < d.h - 1; y++) for (let x = 1; x < d.w - 1; x++) {
      const a = (i: number, j: number) => d.data[(j * d.w + i) * 4 + 3];
      g = Math.max(g, Math.hypot(a(x + 1, y) - a(x - 1, y), a(x, y + 1) - a(x, y - 1)) / 2 / d.k);
    }
    return { g, blur: d.blur, k: d.k };
  }, fNumber);
  const f2 = await coverageEdge(2), f16 = await coverageEdge(16);
  // a scene edge through the default lens rises over ~2 px: a unit edge has a gradient of ~0.4 per px
  console.log(`drop coverage: f/2 blur radius ${f2.blur.toFixed(1)} px, max gradient ${f2.g.toFixed(4)}/px; f/16 blur ${f16.blur.toFixed(1)} px, ${f16.g.toFixed(4)}/px`);
  expect(f2.g).toBeLessThan(0.04);
  expect(f16.g).toBeGreaterThan(2 * f2.g);
});

test('contact angle 0 (a flat water film) does not distort; a 60 degree cap does', async ({ page }) => {
  await setup(page);
  const base = await scene(page, {});
  const flat = await scene(page, { weather: { drops: 15, dropSize: 9, glare: false, contact: 0 } });
  const cap = await scene(page, { weather: { drops: 15, dropSize: 9, glare: false, contact: 60 } });
  const a = meanAbs(diff(flat, base)), b = meanAbs(diff(cap, base));
  console.log(`mean change: flat film ${a.toExponential(2)}, 60 degree drops ${b.toExponential(2)}`);
  expect(a).toBeLessThan(0.1 * b);
  expect(a).toBeLessThan(2e-3);
  // veiling glare adds a further contrast loss where drops cover the aperture
  const glare = await scene(page, { weather: { drops: 15, dropSize: 9, glare: true, contact: 60 } });
  expect(meanAbs(diff(glare, base))).toBeGreaterThan(b);
});

test('field effects: centre unchanged, corners softer and darker; diffraction softens at small apertures', async ({ page }) => {
  await setup(page);
  const off = await scene(page, { optics: { field: false } });
  const on = await scene(page, { optics: { field: true, corner: 2.5, astig: 1.5, vignette: true } });
  const { w, h } = off;
  const region = (img: Img, x0: number, y0: number, x1: number, y1: number) => {
    let s = 0, hf = 0, n = 0;
    for (let y = Math.max(1, y0); y < Math.min(h - 1, y1); y++) for (let x = Math.max(1, x0); x < Math.min(w - 1, x1); x++) {
      const i = y * w + x; s += img.Y[i]; n++;
      hf += Math.abs(4 * img.Y[i] - img.Y[i - 1] - img.Y[i + 1] - img.Y[i - w] - img.Y[i + w]);
    }
    return { mean: s / n, hf: hf / n };
  };
  // the centre zone has no extra blur, and vignetting is ~1 there
  let maxc = 0;
  for (let y = Math.round(0.45 * h); y < Math.round(0.55 * h); y++) for (let x = Math.round(0.45 * w); x < Math.round(0.55 * w); x++)
    maxc = Math.max(maxc, Math.abs(on.Y[y * w + x] - off.Y[y * w + x]) / Math.max(off.Y[y * w + x], 1e-3));
  const cOff = region(off, 0, 0, w / 6, h / 6), cOn = region(on, 0, 0, w / 6, h / 6);
  console.log(`centre max rel change ${maxc.toExponential(2)}; corner hf ${cOff.hf.toFixed(4)} -> ${cOn.hf.toFixed(4)}, mean ${cOff.mean.toFixed(4)} -> ${cOn.mean.toFixed(4)}`);
  expect(maxc).toBeLessThan(0.02);
  expect(cOn.hf).toBeLessThan(0.8 * cOff.hf);
  expect(cOn.mean).toBeLessThan(0.9 * cOff.mean);
  // diffraction: f/16 is softer than f/2, and switching it off at f/16 brings detail back
  const f2 = region(await scene(page, { optics: { fNumber: 2 } }), 0, 0, w, h);
  const f16 = region(await scene(page, { optics: { fNumber: 16 } }), 0, 0, w, h);
  const f16off = region(await scene(page, { optics: { fNumber: 16, diffraction: false } }), 0, 0, w, h);
  console.log(`hf f/2 ${f2.hf.toFixed(4)}, f/16 ${f16.hf.toFixed(4)}, f/16 no diffraction ${f16off.hf.toFixed(4)}`);
  expect(f16.hf).toBeLessThan(0.85 * f2.hf);
  expect(f16off.hf).toBeGreaterThan(f16.hf);
});
