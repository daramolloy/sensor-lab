import { expect, test, type Page } from '@playwright/test';

// The WASM detector path with the WebGL2 image pipeline: available in every headless chromium.
const URL = './?ep=wasm&gpu=webgl2';

async function ready(page: Page) {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(URL);
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  return errors;
}

test('loads, runs the detector on a sample and finds at least one box', async ({ page }) => {
  const errors = await ready(page);
  const backend = await page.evaluate(() => (window as any).__lab.backend);
  expect(backend).toEqual({ gpu: 'webgl2', detector: 'wasm' });
  await expect.poll(() => page.evaluate(() => (window as any).__lab.boxes.length), { timeout: 60_000 }).toBeGreaterThan(0);
  const boxes = await page.evaluate(() => (window as any).__lab.boxes);
  const clean = await page.evaluate(() => (window as any).__lab.clean);
  console.log(`processed boxes: ${boxes.length}, clean boxes: ${clean.length}, top: ${boxes[0].cls} ${boxes[0].score.toFixed(2)}`);
  expect(clean.length).toBeGreaterThan(0);
  await expect(page.locator('#tiles .tile')).toHaveCount(4);
  expect(errors).toEqual([]);
});

test('GPU colour path round-trips (unprocess then ISP colour)', async ({ page }) => {
  await ready(page);
  const r = await page.evaluate(() => (window as any).__lab.colorRoundTrip());
  console.log(`round trip max ${r.max.toExponential(2)} mean ${r.mean.toExponential(2)}`);
  expect(r.max).toBeLessThan(2e-3);
  expect(r.mean).toBeLessThan(1e-4);
});

test('GPU sensor noise statistics match the model', async ({ page }) => {
  await ready(page);
  // flat grey scene stand-in: compare raw against the scene it was made from
  const res = await page.evaluate(async () => {
    const lab = (window as any).__lab;
    lab.applyPreset('clean');
    Object.assign(lab.params.sensor, { bits: 14, light: -1, gain: 1, blackLevel: 64, readNoise: 3 });
    lab.changed('sensor');
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 50)));
    const [scene, raw] = await Promise.all([lab.readScene(), lab.readRaw()]);
    const { w, h } = lab.size;
    const p = lab.params.sensor;
    const black = p.blackLevel / 1023;
    const k = Math.pow(10, p.light) * p.fullWell;
    // normalised residual (measured - expected) / sqrt(expected variance) should be ~N(0,1)
    let s = 0, s2 = 0, n = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const ch = (y & 1) === 0 ? ((x & 1) === 0 ? 0 : 1) : ((x & 1) === 0 ? 1 : 2);
      const e = Math.max(scene[i + ch], 0) * k;
      if (e < 20 || e > 0.9 * p.fullWell) continue;
      const measured = ((raw[i] - black) / (1 - black)) * p.fullWell;
      const z = (measured - e) / Math.sqrt(e + p.readNoise ** 2);
      s += z; s2 += z * z; n++;
    }
    const m = s / n;
    return { n, mean: m, var: s2 / n - m * m };
  });
  console.log(`noise z-score over ${res.n} px: mean ${res.mean.toFixed(3)} var ${res.var.toFixed(3)}`);
  expect(res.n).toBeGreaterThan(10000);
  expect(Math.abs(res.mean)).toBeLessThan(0.05);
  expect(res.var).toBeGreaterThan(0.95);
  expect(res.var).toBeLessThan(1.05);
});

test('every preset renders and the detector keeps running', async ({ page }) => {
  await ready(page);
  for (const id of ['cheap-lens', 'night', 'rain', 'over-sharpened', 'for-humans', 'for-ai', 'clean']) {
    const before = await page.evaluate(() => (window as any).__lab.history.length);
    await page.getByRole('radio', { name: new RegExp(id === 'for-ai' ? 'Tuned for AI' : id === 'for-humans' ? 'Tuned for humans' : id.replace('-', '.'), 'i') }).click();
    await expect.poll(() => page.evaluate(() => (window as any).__lab.history.length), { timeout: 60_000 }).toBeGreaterThan(before);
  }
  const t = await page.evaluate(() => (window as any).__lab.times);
  console.log(`last pipeline ${t.pipeMs.toFixed(1)} ms, detector ${t.detMs.toFixed(0)} ms (headless, software GL)`);
});

test('credits page lists every sample image with its licence, and the model licence', async ({ page }) => {
  await page.goto('./credits.html');
  await expect(page.locator('#credits li')).toHaveCount(10);
  await expect(page.locator('#credits li').first()).toContainText('CC BY 2.0');
  await expect(page.locator('main')).toContainText('Apache License 2.0');
});
