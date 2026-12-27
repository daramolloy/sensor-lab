// Median frame times in headless chromium. Needs the preview on 4322.
// Note: headless uses SwiftShader (a CPU implementation of the GPU), so real GPUs are much faster.
import { chromium } from '@playwright/test';
const base = process.argv[2] ?? 'http://127.0.0.1:4322/';
const webgpuArgs = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--disable-vulkan-surface'];
for (const [gpu, ep] of [['webgl2', 'wasm'], ['webgpu', 'wasm'], ['webgpu', 'webgpu']]) {
  const browser = await chromium.launch({ args: gpu === 'webgpu' ? webgpuArgs : [] });
  const page = await browser.newPage();
  for (const preset of ['clean', 'cheap-lens', 'wide-angle', 'fisheye-drone']) {
    await page.goto(`${base}?gpu=${gpu}&ep=${ep}&preset=${preset}`);
    await page.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
    await page.waitForFunction(() => window.__lab.history.length > 0, null, { timeout: 120000 });
    const r = await page.evaluate(() => window.__lab.bench(8));
    console.log(`${gpu}/${ep} ${preset}: image ${r.size.join('x')}, PSF ${r.psf}x${r.psf}, full pipeline ${r.full.toFixed(1)} ms, ISP only ${r.isp.toFixed(1)} ms, detector ${r.detector.toFixed(0)} ms`);
  }
  await browser.close();
}

// phase 2: CPU cost of a new distortion map, the readout at 1/4, and the three trackers (headless, one run each after a warm-up)
{
  const browser = await chromium.launch({ args: webgpuArgs });
  for (const ep of ['wasm', 'webgpu']) {
    const page = await browser.newPage();
    await page.goto(`${base}?gpu=webgl2&ep=${ep}&mode=tracker`);
    await page.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
    const r = await page.evaluate(async () => {
      const lab = window.__lab;
      const out = {};
      if (lab.backend.detector) {
        const { w, h } = lab.size;
        const t0 = performance.now();
        lab.geometry.buildDistortMap({ ...lab.params.optics, k1: -0.3, k2: 0.05, fov: 100, sceneFov: 100, fit: true }, w, h);
        out.distortMapMs = performance.now() - t0;
      }
      for (const name of ['ORB', 'XFeat', 'KLT']) {
        await lab.tracker.run(name, { tx: 24, ty: -12, rot: 0, scale: 1 });
        const x = await lab.tracker.run(name);
        out[name] = { ms: Math.round(x.ms), inliers: x.inliers, error: +x.error.toFixed(2) };
      }
      return out;
    });
    console.log(`tracker mode (WebGL2 pipeline, XFeat EP ${ep}): ${JSON.stringify(r)}`);
    await page.close();
  }
  const page = await browser.newPage();
  await page.goto(`${base}?gpu=webgl2&ep=wasm`);
  await page.waitForSelector('body[data-ready="1"]', { timeout: 120000 });
  await page.waitForFunction(() => window.__lab.history.length > 0, null, { timeout: 120000 });
  const q = await page.evaluate(async () => { const l = window.__lab; l.params.sensor.res = 4; l.changed('sensor'); return l.bench(8); });
  console.log(`webgl2/wasm resolution 1/4 binned: image ${q.size.join('x')} -> readout, full pipeline ${q.full.toFixed(1)} ms, ISP only ${q.isp.toFixed(1)} ms, detector ${q.detector.toFixed(0)} ms`);
  await browser.close();
}
