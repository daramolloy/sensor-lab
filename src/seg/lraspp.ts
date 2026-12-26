// LRASPP-MobileNetV3-Large (torchvision, BSD-3-Clause) semantic segmentation in the browser.
// The exported graph ends in argmax, so the output is a uint8 class id per pixel.
import { createSession, serial, type OrtBackend } from '../ort';
import { normalise, segInputSize } from './seg';

export interface SegResult { labels: Uint8Array; w: number; h: number; ms: number }

export interface Segmenter {
  backend: OrtBackend;
  /** Segment an image; labels come back at the model input size (aspect kept). */
  segment(src: CanvasImageSource, w: number, h: number): Promise<SegResult>;
}

export async function createSegmenter(modelUrl: string, prefer: OrtBackend | 'auto' = 'auto'): Promise<Segmenter> {
  const { ort, session: s, backend } = await createSession(modelUrl, prefer);
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  let buf = new Float32Array(0);

  async function run(src: CanvasImageSource, w: number, h: number): Promise<SegResult> {
    const size = segInputSize(w, h);
    canvas.width = size.w; canvas.height = size.h;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(src, 0, 0, size.w, size.h);
    const n = size.w * size.h;
    if (buf.length !== 3 * n) buf = new Float32Array(3 * n);
    normalise(ctx.getImageData(0, 0, size.w, size.h).data, n, buf);
    const t0 = performance.now();
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', buf, [1, 3, size.h, size.w]) });
    const labels = new Uint8Array((await out[s.outputNames[0]].getData()) as Uint8Array);
    return { labels, w: size.w, h: size.h, ms: performance.now() - t0 };
  }

  return { backend, segment: serial(run) };
}
