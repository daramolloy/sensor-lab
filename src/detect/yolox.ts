// YOLOX-nano (Megvii, Apache-2.0) in the browser with ONNX Runtime Web.
// WebGPU execution provider when available, WASM otherwise.
import type * as Ort from 'onnxruntime-web';
import type { Box } from './metrics';
import { decodeYolox, INPUT } from './decode';

export { COCO_CLASSES, INPUT, decodeYolox } from './decode';

export type DetectorBackend = 'webgpu' | 'wasm';

export interface Detector {
  backend: DetectorBackend;
  /** Detect on a canvas or image; boxes are in source pixel coordinates. */
  detect(src: CanvasImageSource, w: number, h: number, scoreThr?: number): Promise<{ boxes: Box[]; ms: number }>;
}

export async function createDetector(modelUrl: string, prefer: DetectorBackend | 'auto' = 'auto'): Promise<Detector> {
  let order: DetectorBackend[] = prefer === 'auto' ? ['webgpu', 'wasm'] : [prefer];
  if (order[0] === 'webgpu' && !(await hasWebGpuAdapter())) order = order.filter((x) => x !== 'webgpu');
  if (!order.length) throw new Error('no WebGPU adapter for the detector');
  // The WebGPU build of the runtime is about twice the size of the WASM-only one, so load it only when it can be used.
  const ort: typeof Ort = order[0] === 'webgpu' ? await import('onnxruntime-web/webgpu') : await import('onnxruntime-web/wasm');
  // Threads need cross-origin isolation, which a static embed cannot promise.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  let session: Ort.InferenceSession | null = null;
  let backend: DetectorBackend = 'wasm';
  let lastErr: unknown;
  for (const ep of order) {
    try {
      session = await ort.InferenceSession.create(modelUrl, { executionProviders: [ep], graphOptimizationLevel: 'all' });
      backend = ep;
      break;
    } catch (e) {
      lastErr = e;
    }
  }
  if (!session) throw lastErr;
  const s = session;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = INPUT;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  const tensorData = new Float32Array(3 * INPUT * INPUT);
  let busy: Promise<unknown> = Promise.resolve();

  async function run(src: CanvasImageSource, w: number, h: number, scoreThr = 0.3) {
    const scale = Math.min(INPUT / w, INPUT / h);
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, INPUT, INPUT);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(src, 0, 0, Math.round(w * scale), Math.round(h * scale));
    const px = ctx.getImageData(0, 0, INPUT, INPUT).data;
    const n = INPUT * INPUT;
    for (let i = 0; i < n; i++) {
      // YOLOX expects BGR, 0..255, no normalisation
      tensorData[i] = px[i * 4 + 2];
      tensorData[n + i] = px[i * 4 + 1];
      tensorData[2 * n + i] = px[i * 4];
    }
    const t0 = performance.now();
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', tensorData, [1, 3, INPUT, INPUT]) });
    const data = (await out[s.outputNames[0]].getData()) as Float32Array;
    const ms = performance.now() - t0;
    return { boxes: decodeYolox(data, scale, scoreThr), ms };
  }

  return {
    backend,
    detect(src, w, h, thr) {
      // serialise: ORT sessions are not re-entrant
      const p = busy.then(() => run(src, w, h, thr));
      busy = p.catch(() => undefined);
      return p;
    },
  };
}

async function hasWebGpuAdapter(): Promise<boolean> {
  try {
    return 'gpu' in navigator && !!(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}
