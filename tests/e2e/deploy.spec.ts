// Deployment checks for Cloudflare Pages (lab.daramolloy.dev): file size limit,
// cross-origin isolation headers, same-origin assets and multi-threaded WASM inference.
import { expect, test } from '@playwright/test';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

const DIST = join(import.meta.dirname, '../../dist');
// Cloudflare (Workers static assets and Pages) rejects files over 25 MiB; keep a 1 MiB margin
const LIMIT = 24 * 1024 * 1024;

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((f) => {
    const p = join(dir, f);
    return statSync(p).isDirectory() ? walk(p) : [p];
  });
}

test('every file in dist is under 24 MiB, only the ORT wasm builds that are used ship, and _headers sets COOP/COEP and caching', () => {
  const files = walk(DIST);
  const big = files.map((f) => ({ f: f.slice(DIST.length + 1), size: statSync(f).size })).sort((a, b) => b.size - a.size);
  console.log(`largest files: ${big.slice(0, 4).map((x) => `${x.f} ${(x.size / 1048576).toFixed(1)} MiB`).join(', ')}`);
  for (const x of big) expect(x.size, x.f).toBeLessThan(LIMIT);
  // only the two ONNX Runtime builds the app loads: plain WASM and JSPI (WebGPU EP); never Asyncify or JSEP
  const wasm = big.map((x) => x.f).filter((f) => f.endsWith('.wasm')).map((f) => f.replace(/-[A-Za-z0-9_-]{8}\.wasm$/, '.wasm')).sort();
  expect(wasm).toEqual(['assets/ort-wasm-simd-threaded.jspi.wasm', 'assets/ort-wasm-simd-threaded.wasm']);
  expect(big.filter((x) => x.f.endsWith('.onnx')).map((x) => x.f).sort()).toEqual(['models/xfeat.onnx', 'models/yolox_nano.onnx']);
  const h = readFileSync(join(DIST, '_headers'), 'utf8');
  expect(h).toMatch(/Cross-Origin-Opener-Policy: same-origin/);
  expect(h).toMatch(/Cross-Origin-Embedder-Policy: require-corp/);
  expect(h).toMatch(/\/assets\/\*\s*\n\s+Cache-Control: public, max-age=31536000, immutable/);
  expect(h).toMatch(/\/models\/\*\s*\n\s+Cache-Control:/);
});

test('the preview is cross-origin isolated, loads only same-origin assets, and runs WASM inference multi-threaded', async ({ page, baseURL }) => {
  const foreign: string[] = [];
  page.on('request', (r) => {
    const u = r.url();
    if (!u.startsWith(baseURL!) && !u.startsWith('data:') && !u.startsWith('blob:')) foreign.push(u);
  });
  const resp = await page.goto('./?ep=wasm&gpu=webgl2');
  expect(resp!.headers()['cross-origin-opener-policy']).toBe('same-origin');
  expect(resp!.headers()['cross-origin-embedder-policy']).toBe('require-corp');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  await expect.poll(() => page.evaluate(() => (window as any).__lab.boxes.length), { timeout: 60_000 }).toBeGreaterThan(0);
  const info = await page.evaluate(() => ({ coi: self.crossOriginIsolated, ort: (window as any).__lab.ort }));
  console.log(`crossOriginIsolated ${info.coi}, ORT ${JSON.stringify(info.ort)}`);
  expect(info.coi).toBe(true);
  expect(info.ort.threads).toBeGreaterThan(1);
  expect(foreign).toEqual([]);
  // the credits page is isolated too and loads nothing foreign
  await page.goto('./credits.html');
  expect(await page.evaluate(() => self.crossOriginIsolated)).toBe(true);
  expect(foreign).toEqual([]);
});
