import { expect, test } from '@playwright/test';

// WebGPU on SwiftShader (software Vulkan) in headless chromium. The visible
// WebGPU canvas cannot be captured headless, so this checks the pipeline and
// detector through texture readback, which is what the app feeds the detector.
test.use({
  launchOptions: {
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--disable-vulkan-surface'],
  },
});

test('WebGPU image pipeline: colour round trip and a detection', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto('./?ep=wasm&gpu=webgpu');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 120_000 });
  expect(await page.evaluate(() => (window as any).__lab.backend.gpu)).toBe('webgpu');
  await expect.poll(() => page.evaluate(() => (window as any).__lab.boxes.length), { timeout: 60_000 }).toBeGreaterThan(0);
  const r = await page.evaluate(() => (window as any).__lab.colorRoundTrip());
  console.log(`webgpu round trip max ${r.max.toExponential(2)}, boxes ${await page.evaluate(() => (window as any).__lab.boxes.length)}`);
  expect(r.max).toBeLessThan(2e-3);
  expect(errors).toEqual([]);
});
