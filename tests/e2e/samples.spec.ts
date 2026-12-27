import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, test } from '@playwright/test';

// The sample set is oriented to automotive and infrastructure camera perception:
// mostly road scenes, each with ground-truth boxes and a complete credit.
interface Sample {
  id: string; title: string; scene: string; file: string; width: number; height: number;
  gt: { cls: string; box: number[] }[];
  credit: { author: string; authorUrl?: string; sourceUrl: string; licence: string; licenceUrl: string };
}
const SAMPLES: Sample[] = JSON.parse(readFileSync(join(process.cwd(), 'src/data/samples.json'), 'utf8'));
const VEHICLES = new Set(['car', 'truck', 'bus', 'motorcycle', 'bicycle']);
const PERMISSIVE = /^(CC BY 2\.0|CC BY 4\.0|CC BY-SA 2\.0|CC BY-SA 4\.0|CC0 1\.0|Public domain)$/;

test('sample list: 8-10 samples, at least 6 with vehicle boxes, permissive licences', () => {
  expect(SAMPLES.length).toBeGreaterThanOrEqual(8);
  expect(SAMPLES.length).toBeLessThanOrEqual(10);
  const withVehicles = SAMPLES.filter((s) => s.gt.some((g) => VEHICLES.has(g.cls)));
  console.log(`${SAMPLES.length} samples, ${withVehicles.length} with vehicle boxes`);
  expect(withVehicles.length).toBeGreaterThanOrEqual(6);
  expect(SAMPLES.filter((s) => s.scene === 'road').length).toBeGreaterThanOrEqual(6);
  expect(SAMPLES[0].scene).toBe('road');
  for (const s of SAMPLES) {
    expect(s.credit.author.trim(), s.id).not.toBe('');
    expect(s.credit.sourceUrl, s.id).toMatch(/^https:\/\//);
    expect(s.credit.licence, s.id).toMatch(PERMISSIVE);
    expect(s.gt.length, s.id).toBeGreaterThan(0);
  }
});

test('credits page names the author, source and licence of every sample', async ({ page }) => {
  await page.goto('./credits.html');
  await expect(page.locator('#credits li')).toHaveCount(SAMPLES.length);
  for (const s of SAMPLES) {
    const li = page.locator(`#credits li[data-id="${s.id}"]`);
    await expect(li.locator('.author')).toHaveText(s.credit.author);
    await expect(li.locator('a.source')).toHaveAttribute('href', s.credit.sourceUrl);
    await expect(li.locator('a.licence')).toHaveText(s.credit.licence);
    await expect(li.locator('a.licence')).toHaveAttribute('href', s.credit.licenceUrl);
  }
});

test('the detector finds at least one vehicle on the default sample', async ({ page }) => {
  await page.goto('./?ep=wasm&gpu=webgl2');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  await expect(page.locator('.thumb[aria-pressed="true"]')).toHaveAttribute('data-id', SAMPLES[0].id);
  await expect.poll(() => page.evaluate(() => ((window as any).__lab.clean ?? []).length), { timeout: 60_000 }).toBeGreaterThan(0);
  const clean: { cls: string; score: number }[] = await page.evaluate(() => (window as any).__lab.clean);
  const veh = clean.filter((b) => VEHICLES.has(b.cls));
  console.log(`default ${SAMPLES[0].id}: ${clean.length} detections, ${veh.length} vehicles (${veh.map((b) => b.cls).join(', ')})`);
  expect(veh.length).toBeGreaterThan(0);
});
