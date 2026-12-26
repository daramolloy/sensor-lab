import { expect, test } from '@playwright/test';

// Both models on the ONNX Runtime WebGPU execution provider (SwiftShader in
// headless chromium). Regression: creating the two WebGPU sessions at once
// failed with "another WebGPU EP inference session is being created".
test.use({
  launchOptions: {
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--disable-vulkan-surface'],
  },
});

test('detector and segmenter both run on the WebGPU execution provider', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto('./?ep=webgpu&gpu=webgpu&sample=000000138979');
  await expect(page.locator('body')).toHaveAttribute('data-ready', '1', { timeout: 170_000 });
  expect(await page.evaluate(() => (window as any).__lab.backend.detector)).toBe('webgpu');
  await expect.poll(() => page.evaluate(() => (window as any).__lab.seg?.last?.miou ?? null), { timeout: 120_000 }).not.toBeNull();
  const seg = await page.evaluate(() => (window as any).__lab.seg);
  console.log(`webgpu seg ${seg.ms.toFixed(0)} ms, mIoU vs clean ${seg.last.miou.toFixed(3)}`);
  expect(seg.backend).toBe('webgpu');
  expect(seg.last.miou).toBeGreaterThan(0.5);
  expect(errors).toEqual([]);
});
