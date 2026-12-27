import { expect, test, type Page } from '@playwright/test';

// Lens intrinsics and distortion on the GPU (WebGL2 path, available headless).
async function ready(page: Page) {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto('./?ep=wasm&gpu=webgl2');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  return errors;
}

const settle = (page: Page) => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 80))));

test('GPU distortion stage matches the CPU remap of the undistorted scene', async ({ page }) => {
  const errors = await ready(page);
  const r = await page.evaluate(async () => {
    const lab = (window as any).__lab;
    const sharp = { defocus: 0, sigma: 0, chromaLong: 0, chromaLat: 0, diffraction: false, field: false, vignette: false };
    lab.applyPreset('clean');
    Object.assign(lab.params.optics, sharp);
    lab.changed('scene');
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 80)));
    const flat = await lab.readScene();
    lab.applyPreset('wide-angle');
    Object.assign(lab.params.optics, sharp);
    lab.changed('scene');
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 80)));
    const dist = await lab.readScene();
    const { w, h } = lab.size;
    const cpu = lab.geometry.remapImage(flat, w, h, lab.geometry.buildDistortMap(lab.params.optics, w, h));
    let err = 0, change = 0, n = 0;
    for (let i = 0; i < cpu.length; i++) {
      if (i % 4 === 3) continue;
      err += Math.abs(cpu[i] - dist[i]); change += Math.abs(flat[i] - dist[i]); n++;
    }
    return { err: err / n, change: change / n };
  });
  console.log(`distortion: GPU vs CPU mean abs ${r.err.toExponential(2)}, change vs undistorted ${r.change.toExponential(2)}`);
  expect(r.change).toBeGreaterThan(0.01);
  expect(r.err).toBeLessThan(2e-4);
  expect(errors).toEqual([]);
});

test('undistort: crop leaves no black border, full view adds one; detector keeps running; grid draws', async ({ page }) => {
  await ready(page);
  const res: Record<string, number> = {};
  for (const mode of ['off', 'crop', 'full']) {
    res[mode] = await page.evaluate(async (mode) => {
      const lab = (window as any).__lab;
      lab.applyPreset('fisheye-drone');
      lab.params.isp.undistort = mode;
      lab.changed('isp');
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 80)));
      const out = await lab.readOutput();
      let black = 0;
      for (let i = 0; i < out.length; i += 4) if (out[i] + out[i + 1] + out[i + 2] < 1e-4) black++;
      return black / (out.length / 4);
    }, mode);
  }
  console.log(`fisheye black fraction: off ${res.off.toFixed(3)}, crop ${res.crop.toFixed(3)}, full ${res.full.toFixed(3)}`);
  expect(res.off).toBeLessThan(0.001); // fit: the fisheye image is filled by the photo
  expect(res.crop).toBeLessThan(0.001);
  expect(res.full).toBeGreaterThan(0.05);
  await page.check('#show-grid');
  await expect(page.locator('#lens-info')).toContainText('focal');
  await expect(page.locator('#rect-info')).toContainText('full view');
  await expect.poll(() => page.evaluate(() => (window as any).__lab.idle)).toBe(true);
  const mapped = await page.evaluate(() => (window as any).__lab.geometry.mapped());
  expect(mapped.gt.length).toBeGreaterThan(0);
});
