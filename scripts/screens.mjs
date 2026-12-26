// Screenshots for docs/screens. Needs the app served (npm run preview, port 4322).
// Usage: node scripts/screens.mjs [baseUrl]
import { chromium } from '@playwright/test';

const base = process.argv[2] ?? 'http://127.0.0.1:4322/';
const shots = [
  ['clean', '000000206487'], ['cheap-lens', '000000206487'], ['night', '000000538364'], ['rain', '000000393226'],
  ['over-sharpened', '000000274272'], ['for-humans', '000000138979'], ['for-ai', '000000138979'],
];
const browser = await chromium.launch();
for (const scheme of ['light', 'dark']) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1480 }, deviceScaleFactor: 1, colorScheme: scheme });
  for (const [preset, sample] of scheme === 'light' ? shots : shots.slice(0, 1)) {
    await page.goto(`${base}?ep=wasm&gpu=webgl2&preset=${preset}&sample=${sample}`);
    await page.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
    await page.waitForFunction(() => window.__lab.history.length > 0, null, { timeout: 60000 });
    await page.waitForTimeout(300);
    const b = await page.evaluate(() => window.__lab.backend);
    await page.screenshot({ path: `docs/screens/${preset}${scheme === 'dark' ? '-dark' : ''}.png` });
    console.log(preset, scheme, JSON.stringify(b), JSON.stringify(await page.evaluate(() => window.__lab.times)));
  }
  await page.close();
}
// full page with the segmentation results, on the rain preset
const fp = await browser.newPage({ viewport: { width: 1440, height: 900 } });
await fp.goto(`${base}?ep=wasm&gpu=webgl2&preset=rain&sample=000000138979`);
await fp.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await fp.waitForFunction(() => window.__lab.history.some((h) => h.miou !== null), null, { timeout: 60000 });
await fp.waitForTimeout(300);
await fp.screenshot({ path: 'docs/screens/segmentation-rain-full.png', fullPage: true });
console.log('segmentation', JSON.stringify(await fp.evaluate(() => window.__lab.seg.last)));
await fp.close();
// drops on the cover glass at a small aperture (f/11): closer to focus, so their refraction shows
const f11 = await browser.newPage({ viewport: { width: 1440, height: 1480 } });
await f11.goto(`${base}?ep=wasm&gpu=webgl2&preset=rain&sample=000000393226`);
await f11.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await f11.evaluate(() => { const el = document.getElementById('c-optics-fNumber'); el.value = String(Math.log10(11)); el.dispatchEvent(new Event('input')); });
await f11.waitForFunction(() => window.__lab.history.length > 1, null, { timeout: 60000 });
await f11.waitForTimeout(300);
await f11.screenshot({ path: 'docs/screens/rain-f11.png' });
await f11.close();
const m = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
await m.goto(`${base}?ep=wasm&gpu=webgl2&preset=rain&sample=000000393226`);
await m.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await m.waitForFunction(() => window.__lab.history.length > 0, null, { timeout: 60000 });
await m.screenshot({ path: 'docs/screens/mobile-rain.png' });
console.log('mobile done');
await browser.close();
