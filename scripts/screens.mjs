// Screenshots for docs/screens. Needs the app served (npm run preview, port 4322).
// Usage: node scripts/screens.mjs [baseUrl]
import { chromium } from '@playwright/test';

const base = process.argv[2] ?? 'http://127.0.0.1:4322/';
const shots = [
  ['clean', 'b2e0d37fac6ecbc4'], ['cheap-lens', 'b2e0d37fac6ecbc4'], ['night', '00010bf498b64bab'], ['rain', '0061ec6e9576b520'],
  ['over-sharpened', '6506a82c7ae63fde'], ['for-humans', '33f7c1d7e4d0aea4'], ['for-ai', '33f7c1d7e4d0aea4'],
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
// drops on the cover glass at a small aperture (f/11): closer to focus, so their refraction shows
const f11 = await browser.newPage({ viewport: { width: 1440, height: 1480 } });
await f11.goto(`${base}?ep=wasm&gpu=webgl2&preset=rain&sample=0061ec6e9576b520`);
await f11.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await f11.evaluate(() => { const el = document.getElementById('c-optics-fNumber'); el.value = String(Math.log10(11)); el.dispatchEvent(new Event('input')); });
await f11.waitForFunction(() => window.__lab.history.length > 1, null, { timeout: 60000 });
await f11.waitForTimeout(300);
await f11.screenshot({ path: 'docs/screens/rain-f11.png' });
await f11.close();
// phase 2: lens geometry, resolution, tracker mode
const shot = async (name, query, js, opts = {}) => {
  const p = await browser.newPage({ viewport: { width: 1440, height: opts.height ?? 1480 }, ...(opts.page ?? {}) });
  await p.goto(`${base}?ep=wasm&gpu=webgl2&${query}`);
  await p.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
  if (js) await p.evaluate(js);
  await p.waitForTimeout(800);
  await p.waitForFunction(() => window.__lab.idle && window.__lab.tracker.idle, null, { timeout: 120000 });
  await p.waitForTimeout(300);
  if (opts.selector) await p.locator(opts.selector).first().screenshot({ path: `docs/screens/${name}.png` });
  else await p.screenshot({ path: `docs/screens/${name}.png`, fullPage: !!opts.full });
  console.log(name, JSON.stringify(await p.evaluate(() => ({ times: window.__lab.times, track: window.__lab.tracker.last }))));
  await p.close();
};
const sec = (title) => `document.querySelectorAll('details.sec').forEach((d) => { d.open = d.querySelector('h2').textContent === ${JSON.stringify(title)}; });`;
await shot('wide-angle-grid', 'preset=wide-angle&sample=b2e0d37fac6ecbc4', `${sec('Lens geometry')} document.getElementById('show-grid').click();`);
await shot('fisheye-undistort-full', 'preset=fisheye-drone&sample=b2e0d37fac6ecbc4', `${sec('ISP')} document.getElementById('show-grid').click(); const s = document.getElementById('c-isp-undistort'); s.value = 'full'; s.dispatchEvent(new Event('change'));`);
await shot('fisheye', 'preset=fisheye-drone&sample=b2e0d37fac6ecbc4', `${sec('Lens geometry')}`);
await shot('resolution-skipped', 'preset=clean&sample=b2e0d37fac6ecbc4', `(async () => { ${sec('Sensor')} await window.__lab.sweepResolution(); for (const [id, v] of [['c-sensor-res', '4'], ['c-sensor-readout', 'skipped']]) { const s = document.getElementById(id); s.value = v; s.dispatchEvent(new Event('change')); } })()`);
await shot('resolution-binned', 'preset=clean&sample=b2e0d37fac6ecbc4', `(async () => { ${sec('Sensor')} await window.__lab.sweepResolution(); const s = document.getElementById('c-sensor-res'); s.value = '4'; s.dispatchEvent(new Event('change')); })()`);
await shot('tracker-xfeat', 'mode=tracker&sample=b2e0d37fac6ecbc4', `window.__lab.tracker.run('XFeat', { tx: 30, ty: -14, rot: 6, scale: 1.05 })`, { full: true });
await shot('tracker-klt-rotation', 'mode=tracker&sample=b2e0d37fac6ecbc4', `window.__lab.tracker.run('KLT', { tx: 10, ty: 0, rot: 20, scale: 1 })`, { selector: '.stage' });
await shot('tracker-orb-night', 'mode=tracker&preset=night&sample=00010bf498b64bab', `window.__lab.tracker.run('ORB', { tx: 24, ty: -12, rot: 0, scale: 1 })`, { selector: '.stage' });
await shot('mobile-tracker', 'mode=tracker&sample=b2e0d37fac6ecbc4', `window.__lab.tracker.run('KLT', { tx: 24, ty: -12, rot: 0, scale: 1 })`, { height: 844, page: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true } });

const m = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
await m.goto(`${base}?ep=wasm&gpu=webgl2&preset=rain&sample=0061ec6e9576b520`);
await m.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
await m.waitForFunction(() => window.__lab.history.length > 0, null, { timeout: 60000 });
await m.screenshot({ path: 'docs/screens/mobile-rain.png' });
console.log('mobile done');
await browser.close();
