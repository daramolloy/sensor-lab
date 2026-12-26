// Semantic segmentation smoke and behaviour checks (WASM path, WebGL2 pipeline).
import { expect, test, type Page } from '@playwright/test';

const URL = './?ep=wasm&gpu=webgl2&sample=000000138979';

async function ready(page: Page, url = URL) {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(url);
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  await expect.poll(() => page.evaluate(() => (window as any).__lab.seg?.last?.miou ?? null), { timeout: 60_000 }).not.toBeNull();
  return errors;
}

/** Apply a preset (or overrides on top of clean) and wait for a fresh segmentation of it. */
async function segAfter(page: Page, preset: string, over: Record<string, Record<string, unknown>> = {}) {
  return page.evaluate(async ([preset, over]) => {
    const lab = (window as any).__lab;
    const n = lab.seg.runs;
    lab.applyPreset(preset);
    for (const k of Object.keys(over)) Object.assign(lab.params[k], (over as any)[k]);
    lab.changed('scene', true);
    await new Promise((r) => setTimeout(r, 100));
    for (let t = 0; t < 1200 && !(lab.seg.runs > n && lab.idle); t++) await new Promise((r) => setTimeout(r, 50));
    return lab.seg.last;
  }, [preset, over] as const);
}

test('segmentation runs in the browser and labels the scene', async ({ page }) => {
  const errors = await ready(page);
  const seg = await page.evaluate(() => (window as any).__lab.seg);
  console.log(`seg backend ${seg.backend}, input ${seg.size.w}x${seg.size.h}, ${seg.ms.toFixed(0)} ms, mIoU vs clean ${seg.last.miou.toFixed(3)}, classes ${JSON.stringify(seg.last.present)}`);
  expect(seg.backend).toBe('wasm');
  expect(seg.clean).toBeTruthy();
  // the bus-stop sample: the model finds a bus, cars or people covering a real share of the image
  const fg = Object.entries(seg.last.present as Record<string, number>).filter(([k, v]) => k !== 'background' && v > 0.01);
  expect(fg.length).toBeGreaterThan(0);
  expect(seg.last.miou).toBeGreaterThan(0.5);
  expect(seg.last.miou).toBeLessThanOrEqual(1);
  expect(errors).toEqual([]);
});

test('segmentation agreement with the clean image drops with blur, noise and rain', async ({ page }) => {
  await ready(page);
  const clean = await segAfter(page, 'clean');
  const blur = await segAfter(page, 'clean', { optics: { defocus: 7, sigma: 3 } });
  const night = await segAfter(page, 'night', { isp: { denoise: false } });
  const rain = await segAfter(page, 'rain', { weather: { rain: 1, haze: 0.4, drops: 30, dropSize: 7 } });
  console.log(`mIoU clean ${clean.miou.toFixed(3)} blur ${blur.miou.toFixed(3)} night ${night.miou.toFixed(3)} rain ${rain.miou.toFixed(3)}`);
  for (const bad of [blur, night, rain]) expect(bad.miou).toBeLessThan(clean.miou - 0.05);
});

test('overlay, opacity slider and legend', async ({ page }) => {
  await ready(page);
  const ov = page.locator('#seg-overlay');
  await expect(ov).toBeVisible();
  await page.locator('#seg-opacity').fill('0.8');
  await expect.poll(() => ov.evaluate((e) => getComputedStyle(e).opacity)).toBe('0.8');
  await expect(page.locator('#seg-legend')).toContainText('bus');
  await page.locator('#show-seg').uncheck();
  await expect(ov).toBeHidden();
  await page.locator('#show-seg').check();
  await expect(ov).toBeVisible();
});

test('credits list the segmentation model and its licence', async ({ page }) => {
  await page.goto('./credits.html');
  await expect(page.locator('body')).toContainText('LRASPP');
  await expect(page.locator('body')).toContainText('BSD-3-Clause');
});
