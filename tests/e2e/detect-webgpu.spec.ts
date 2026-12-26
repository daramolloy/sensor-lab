import { expect, test } from '@playwright/test';

// The detector on the ONNX Runtime WebGPU execution provider, which now comes from the
// JSPI build (onnxruntime-web/jspi; the Asyncify build is over Cloudflare's 25 MiB limit).
// SwiftShader in headless chromium.
test.use({
  launchOptions: {
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--disable-vulkan-surface'],
  },
});

test('the detector runs on the WebGPU execution provider from the JSPI runtime build', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto('./?ep=webgpu&gpu=webgpu');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 170_000 });
  const info = await page.evaluate(() => ({ backend: (window as any).__lab.backend, ort: (window as any).__lab.ort }));
  console.log(`webgpu detector: ${JSON.stringify(info)}`);
  expect(info.backend.detector).toBe('webgpu');
  expect(info.ort.bundle).toBe('jspi');
  await expect.poll(() => page.evaluate(() => (window as any).__lab.boxes.length), { timeout: 120_000 }).toBeGreaterThan(0);
  expect(errors).toEqual([]);
});
