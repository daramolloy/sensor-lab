import { expect, test, type Page } from '@playwright/test';

// Sensor resolution on the GPU: binned vs skipped readout, the sweep chart.
async function ready(page: Page) {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto('./?ep=wasm&gpu=webgl2');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  return errors;
}

test('lower resolution: output size, binning keeps the brightness and smooths, skipping keeps edges jagged', async ({ page }) => {
  const errors = await ready(page);
  const r = await page.evaluate(async () => {
    const lab = (window as any).__lab;
    const grab = async (res: number, readout: string) => {
      lab.applyPreset('clean');
      Object.assign(lab.params.sensor, { res, readout, shot: false, read: false });
      lab.changed('sensor');
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 80)));
      const out = await lab.readOutput();
      const { w, h } = lab.outSize;
      let m = 0, hf = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        m += out[i + 1];
        if (x > 0) hf += Math.abs(out[i + 1] - out[i - 3]);
      }
      return { w, h, mean: m / (w * h), hf: hf / (w * h) };
    };
    return { full: await grab(1, 'binned'), bin: await grab(4, 'binned'), skip: await grab(4, 'skipped') };
  });
  console.log(JSON.stringify(r));
  expect(Math.abs(r.bin.w - r.full.w / 4)).toBeLessThan(2);
  expect(Math.abs(r.bin.mean - r.full.mean)).toBeLessThan(0.02);
  // per output pixel, a skipped readout has more pixel-to-pixel variation (aliased detail) than a binned one
  expect(r.skip.hf).toBeGreaterThan(1.2 * r.bin.hf);
  expect(errors).toEqual([]);
});

test('the resolution sweep fills the chart with detections and mean confidence for binned and skipped', async ({ page }) => {
  await ready(page);
  await page.locator('#res-sweep').click();
  await expect.poll(() => page.evaluate(() => (window as any).__lab.sweep), { timeout: 120_000 }).not.toBeNull();
  const s = await page.evaluate(() => (window as any).__lab.sweep);
  console.log(`binned counts ${s.binned.map((x: any) => x.count)}, conf ${s.binned.map((x: any) => x.conf.toFixed(2))}; skipped counts ${s.skipped.map((x: any) => x.count)}`);
  expect(s.binned).toHaveLength(4);
  expect(s.skipped).toHaveLength(4);
  expect(s.binned[0].count).toBeGreaterThan(0);
  expect(s.binned[3].count).toBeLessThanOrEqual(s.binned[0].count);
  // the sweep restores the settings
  expect(await page.evaluate(() => (window as any).__lab.params.sensor.res)).toBe(1);
});
