// Median frame times in headless chromium. Needs the preview on 4322.
// Note: headless uses SwiftShader (a CPU implementation of the GPU), so real GPUs are much faster.
import { chromium } from '@playwright/test';
const base = process.argv[2] ?? 'http://127.0.0.1:4322/';
const webgpuArgs = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--disable-vulkan-surface'];
for (const [gpu, ep] of [['webgl2', 'wasm'], ['webgpu', 'wasm'], ['webgpu', 'webgpu']]) {
  const browser = await chromium.launch({ args: gpu === 'webgpu' ? webgpuArgs : [] });
  const page = await browser.newPage();
  for (const preset of ['clean', 'cheap-lens']) {
    await page.goto(`${base}?gpu=${gpu}&ep=${ep}&preset=${preset}`);
    await page.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
    await page.waitForFunction(() => window.__lab.history.length > 0, null, { timeout: 120000 });
    const r = await page.evaluate(() => window.__lab.bench(8));
    console.log(`${gpu}/${ep} ${preset}: image ${r.size.join('x')}, PSF ${r.psf}x${r.psf}, full pipeline ${r.full.toFixed(1)} ms, ISP only ${r.isp.toFixed(1)} ms, detector ${r.detector.toFixed(0)} ms`);
  }
  await browser.close();
}
