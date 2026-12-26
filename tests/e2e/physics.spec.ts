// Review of 26 Dec: every control must move the GPU output in the physically
// expected direction, and blown highlights must stay neutral.
import { expect, test, type Page } from '@playwright/test';

const URL = './?ep=wasm&gpu=webgl2';

interface M { mean: number; std: number; rb: number; chroma: number; hf: number; dist: number; levels: number; hot: number; magenta: number; sat: number; satSpread: number }
type Over = Record<string, Record<string, number | boolean | string>>;

async function setup(page: Page) {
  await page.goto(URL);
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  await page.evaluate(() => {
    const lab = (window as any).__lab;
    let base: Float32Array | null = null;
    (window as any).__measure = async (over: Record<string, Record<string, unknown>>, keepBase = false) => {
      lab.applyPreset('clean');
      for (const k of Object.keys(over)) Object.assign(lab.params[k], over[k]);
      lab.changed('scene', true);
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 60)));
      const [out, raw, scene] = await Promise.all([lab.readOutput(), lab.readRaw(), lab.readScene()]);
      const ex = lab.exposure;
      const { w, h } = lab.size;
      if (keepBase) base = out.slice();
      const Y = new Float32Array(w * h);
      let s = 0, s2 = 0, rb = 0, ch = 0, dist = 0, hot = 0, magenta = 0, sat = 0, satSpread = 0;
      // fully saturated: every camera channel of the pixel and its 5x5 neighbours is past the clip point
      const clipped = (j: number) => Math.min(scene[j * 4], scene[j * 4 + 1], scene[j * 4 + 2]) * ex.whiteElectrons > 1.1 * ex.clipElectrons;
      for (let i = 0; i < w * h; i++) {
        const r = out[i * 4], g = out[i * 4 + 1], b = out[i * 4 + 2];
        const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        Y[i] = y; s += y; s2 += y * y; rb += r - b;
        const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
        ch += mx - mn;
        if (mx > 0.97) { hot++; if ((r + b) / 2 - g > 0.05) magenta++; }
        const x0 = i % w, y0 = (i / w) | 0;
        if (x0 >= 2 && y0 >= 2 && x0 < w - 2 && y0 < h - 2) {
          let all = true;
          for (let dy = -2; dy <= 2 && all; dy++) for (let dx = -2; dx <= 2 && all; dx++) all = clipped(i + dy * w + dx);
          if (all) { sat++; satSpread = Math.max(satSpread, mx - mn); }
        }
        if (base) dist += Math.abs(r - base[i * 4]) + Math.abs(g - base[i * 4 + 1]) + Math.abs(b - base[i * 4 + 2]);
      }
      let hf = 0;
      for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        hf += Math.abs(4 * Y[i] - Y[i - 1] - Y[i + 1] - Y[i - w] - Y[i + w]);
      }
      const lv = new Set<number>();
      for (let i = 0; i < w * h; i += 7) lv.add(raw[i * 4]);
      const n = w * h, mean = s / n;
      return {
        mean, std: Math.sqrt(s2 / n - mean * mean), rb: rb / n, chroma: ch / n, hf: hf / n, dist: dist / n,
        levels: lv.size, hot: hot / n, magenta: hot ? magenta / hot : 0, sat: sat / n, satSpread,
      };
    };
  });
}

const measure = (page: Page, over: Over, keepBase = false): Promise<M> =>
  page.evaluate(([o, k]) => (window as any).__measure(o, k), [over, keepBase] as const);

/** Sweep one parameter and return the metric for each value. */
async function sweep(page: Page, sec: string, key: string, values: (number | string | boolean)[], metric: keyof M, extra: Over = {}) {
  const res: number[] = [];
  for (const [i, v] of values.entries()) {
    const over: Over = JSON.parse(JSON.stringify(extra));
    over[sec] = { ...(over[sec] ?? {}), [key]: v };
    res.push((await measure(page, over, i === 0))[metric]);
  }
  console.log(`${sec}.${key} ${JSON.stringify(values)} -> ${metric} ${res.map((x) => x.toFixed(4)).join(' ')}`);
  return res;
}
const increasing = (a: number[]) => a.every((v, i) => i === 0 || v > a[i - 1]);
const decreasing = (a: number[]) => a.every((v, i) => i === 0 || v < a[i - 1]);

test.describe.configure({ mode: 'serial' });

test('scene light darkens the image at fixed exposure and gain (no hidden normalisation)', async ({ page }) => {
  await setup(page);
  const mean = await sweep(page, 'sensor', 'light', [0, -0.5, -1, -1.5, -2], 'mean');
  expect(decreasing(mean)).toBe(true);
  expect(mean[2]).toBeLessThan(0.5 * mean[0]);
  // the auto-exposure toggle, when switched on, brings it back
  const ae = await measure(page, { sensor: { light: -1, ae: true } });
  expect(Math.abs(ae.mean - mean[0])).toBeLessThan(0.1 * mean[0]);
});

test('exposure time and analogue gain brighten the image; scene light x time is what counts', async ({ page }) => {
  await setup(page);
  const dark = { sensor: { light: -1 } };
  expect(increasing(await sweep(page, 'sensor', 'exposureMs', [4, 8, 16, 32], 'mean', dark))).toBe(true);
  expect(increasing(await sweep(page, 'sensor', 'gain', [1, 2, 4, 8], 'mean', dark))).toBe(true);
  // 10x less light with 10x longer exposure matches the reference
  const ref = await measure(page, {});
  const comp = await measure(page, { sensor: { light: -1, exposureMs: 40 } });
  expect(Math.abs(comp.mean - ref.mean)).toBeLessThan(0.02);
  // same brightness from gain instead of time is noisier (fewer photons)
  const viaTime = await measure(page, { sensor: { light: -1.5, exposureMs: 32, gain: 4 } });
  const viaGain2 = await measure(page, { sensor: { light: -1.5, exposureMs: 8, gain: 16 } });
  expect(Math.abs(viaGain2.mean - viaTime.mean)).toBeLessThan(0.03);
  expect(viaGain2.hf).toBeGreaterThan(viaTime.hf);
});

test('overexposure blows highlights to neutral white, never pink', async ({ page }) => {
  await setup(page);
  for (const over of [
    { sensor: { exposureMs: 64 } },
    { sensor: { exposureMs: 16, gain: 8 } },
    { sensor: { exposureMs: 64 }, isp: { wbShift: 1 } },
    { sensor: { exposureMs: 64 }, isp: { wbShift: -1, demosaic: 'bilinear' } },
  ] as Over[]) {
    const m = await measure(page, over);
    console.log(`${JSON.stringify(over)}: bright ${m.hot.toFixed(3)} magenta ${m.magenta.toFixed(4)} saturated ${m.sat.toFixed(3)} max spread ${m.satSpread.toFixed(4)}`);
    expect(m.sat).toBeGreaterThan(0.05);
    expect(m.satSpread).toBeLessThan(0.01); // fully clipped pixels are neutral white
    expect(m.magenta).toBeLessThan(0.01); // and no bright pixel turns pink
  }
});

test('every other control moves the output in the physically expected direction', async ({ page }) => {
  await setup(page);
  const noisy = { sensor: { light: -1.7, exposureMs: 8, gain: 16 } };
  const noSharp = { isp: { sharpen: false } };
  // sensor
  expect(decreasing(await sweep(page, 'sensor', 'fullWell', [6000, 12000, 24000], 'mean'))).toBe(true);
  expect(increasing(await sweep(page, 'sensor', 'readNoise', [0, 6, 15], 'hf', { sensor: { light: -2, exposureMs: 25, gain: 16 }, isp: { sharpen: false } }))).toBe(true);
  expect(increasing(await sweep(page, 'sensor', 'bits', [6, 8, 12], 'levels'))).toBe(true);
  expect(increasing(await sweep(page, 'sensor', 'blackLevel', [0, 64, 200], 'mean', { isp: { black: false } }))).toBe(true);
  const sub = await sweep(page, 'sensor', 'blackLevel', [0, 64, 200], 'mean');
  expect(Math.max(...sub) - Math.min(...sub)).toBeLessThan(0.02);
  // weather
  expect(increasing(await sweep(page, 'weather', 'haze', [0, 0.3, 0.6], 'mean'))).toBe(true);
  expect(increasing(await sweep(page, 'weather', 'rain', [0, 0.5, 1], 'dist'))).toBe(true);
  expect(increasing(await sweep(page, 'weather', 'drops', [0, 10, 30], 'dist'))).toBe(true);
  expect(increasing(await sweep(page, 'weather', 'dropSize', [1, 4, 9], 'dist', { weather: { drops: 15 } }))).toBe(true);
  // lens
  expect(decreasing(await sweep(page, 'optics', 'defocus', [0, 2, 5], 'hf', noSharp))).toBe(true);
  expect(decreasing(await sweep(page, 'optics', 'sigma', [0.3, 1.5, 3], 'hf', noSharp))).toBe(true);
  expect(increasing(await sweep(page, 'optics', 'chromaLong', [0, 1, 3], 'dist'))).toBe(true);
  expect(increasing(await sweep(page, 'optics', 'chromaLat', [0, 3, 8], 'dist'))).toBe(true);
  // ISP
  expect(increasing(await sweep(page, 'isp', 'wbShift', [-1, 0, 1], 'rb'))).toBe(true);
  expect(increasing(await sweep(page, 'isp', 'gainEv', [-1, 0, 1], 'mean'))).toBe(true);
  expect(increasing(await sweep(page, 'isp', 'ccmStrength', [0, 1, 1.5], 'chroma'))).toBe(true);
  expect(increasing(await sweep(page, 'isp', 'saturation', [0, 1, 2], 'chroma'))).toBe(true);
  expect(increasing(await sweep(page, 'isp', 'contrast', [0.5, 1, 2], 'std'))).toBe(true);
  expect(increasing(await sweep(page, 'isp', 'sharpenAmount', [0, 1, 3], 'hf'))).toBe(true);
  expect(increasing(await sweep(page, 'isp', 'sharpenRadius', [0.5, 1.5, 3], 'dist', { isp: { sharpenAmount: 1.5 } }))).toBe(true);
  expect(decreasing(await sweep(page, 'isp', 'denoiseStrength', [0, 0.5, 1], 'hf', { ...noisy, isp: { denoise: true, sharpen: false } }))).toBe(true);
  expect(decreasing(await sweep(page, 'isp', 'denoiseRange', [0.02, 0.1, 0.3], 'hf', { ...noisy, isp: { denoise: true, denoiseStrength: 1, sharpen: false } }))).toBe(true);
});
