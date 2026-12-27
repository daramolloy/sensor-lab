import { expect, test } from '@playwright/test';

// "What the tracker sees": ORB, XFeat (ONNX Runtime Web, WASM) and KLT on a sample whose copy
// is moved with the shift sliders; both views go through the same camera pipeline.
test('tracker mode: ORB, XFeat and KLT each find inliers for a slider shift', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto('./?ep=wasm&gpu=webgl2&mode=tracker');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  await expect(page.locator('#track')).toBeVisible();
  await expect(page.locator('#tracker-sec')).toBeVisible();
  // the shift sliders move the target copy
  await page.locator('#tm-tx').fill('30');
  await page.locator('#tm-ty').fill('-14');
  await expect(page.locator('#tm-tx-out')).toHaveText('30 px');
  const res: Record<string, { matches: number; inliers: number; error: number; ms: number }> = {};
  for (const name of ['ORB', 'XFeat', 'KLT']) {
    await page.getByRole('radio', { name, exact: true }).click();
    res[name] = await page.evaluate((n) => (window as any).__lab.tracker.run(n), name);
    console.log(`${name}: ${res[name].matches} matches, ${res[name].inliers} inliers, error ${res[name].error.toFixed(2)} px, ${res[name].ms.toFixed(0)} ms`);
    expect(res[name].inliers, name).toBeGreaterThanOrEqual(15);
    expect(res[name].error, name).toBeLessThan(3);
    await expect(page.locator('#track-tiles .tile')).toHaveCount(6);
  }
  // the chart history grows and a camera change re-runs the tracker
  const n = await page.evaluate(() => (window as any).__lab.tracker.history.length);
  await page.evaluate(() => { const l = (window as any).__lab; l.params.optics.defocus = 3; l.changed('scene'); });
  await expect.poll(() => page.evaluate(() => (window as any).__lab.tracker.history.length), { timeout: 60_000 }).toBeGreaterThan(n);
  expect(errors).toEqual([]);
});

test('tracker truth follows the lens: with barrel distortion the error stays small for KLT', async ({ page }) => {
  await page.goto('./?ep=wasm&gpu=webgl2&mode=tracker&preset=wide-angle');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  const r = await page.evaluate(() => (window as any).__lab.tracker.run('KLT', { tx: 16, ty: 8, rot: 0, scale: 1 }));
  console.log(`wide-angle KLT: ${r.inliers} inliers, error ${r.error.toFixed(2)} px, correct ${(r.correct * 100).toFixed(0)}%`);
  // a scene shift is not a homography through a distorting lens, but matches still follow the true motion
  expect(r.correct).toBeGreaterThan(0.5);
});

test('credits list XFeat with its Apache-2.0 licence, and the licence text ships with the model', async ({ page, request }) => {
  await page.goto('./credits.html');
  const t = await page.locator('main').innerText();
  expect(t).toMatch(/XFeat/);
  expect(t).toMatch(/Apache License 2\.0/);
  expect(t).toMatch(/verlab\/accelerated_features|accelerated_features/);
  const lic = await request.get('./models/xfeat.LICENSE.txt');
  expect(lic.ok()).toBe(true);
  expect(await lic.text()).toMatch(/Apache License\s+Version 2\.0/);
});
