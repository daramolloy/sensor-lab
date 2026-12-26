// Semantic segmentation helpers: classes, colours, pre-processing and scores.
// Model: torchvision LRASPP-MobileNetV3-Large (BSD-3-Clause), 21 PASCAL VOC classes.

export const VOC_CLASSES = [
  'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
  'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor',
];
export const NUM_CLASSES = VOC_CLASSES.length;

/** The standard PASCAL VOC colour map (bit-interleaved), familiar from segmentation papers. */
export const VOC_PALETTE: [number, number, number][] = VOC_CLASSES.map((_, i) => {
  let r = 0, g = 0, b = 0, c = i;
  for (let j = 0; j < 8; j++) {
    r |= ((c >> 0) & 1) << (7 - j);
    g |= ((c >> 1) & 1) << (7 - j);
    b |= ((c >> 2) & 1) << (7 - j);
    c >>= 3;
  }
  return [r, g, b];
});

export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

/** Model input size: aspect kept, long side at most `long` (no upscaling), both sides multiples of 32. */
export function segInputSize(w: number, h: number, long = 384): { w: number; h: number } {
  const s = Math.min(1, long / Math.max(w, h)); // never upscale
  const r = (v: number) => Math.max(32, Math.round((v * s) / 32) * 32);
  return { w: r(w), h: r(h) };
}

/** RGBA bytes (n pixels) to ImageNet-normalised planar RGB float32. */
export function normalise(px: ArrayLike<number>, n: number, out = new Float32Array(3 * n)): Float32Array {
  for (let c = 0; c < 3; c++) {
    const m = IMAGENET_MEAN[c], s = IMAGENET_STD[c];
    for (let i = 0; i < n; i++) out[c * n + i] = (px[i * 4 + c] / 255 - m) / s;
  }
  return out;
}

/** Confusion matrix, row = reference class, column = predicted class. */
export function confusion(pred: ArrayLike<number>, ref: ArrayLike<number>, C = NUM_CLASSES): Uint32Array {
  if (pred.length !== ref.length) throw new Error(`label maps differ in size: ${pred.length} vs ${ref.length}`);
  const cm = new Uint32Array(C * C);
  for (let i = 0; i < pred.length; i++) cm[ref[i] * C + pred[i]]++;
  return cm;
}

export interface SegScores {
  miou: number; // mean IoU over the classes present in either map (background included)
  pixelAcc: number; // share of pixels with the same label
  classes: number[]; // the classes the mean is taken over
}

/** Agreement of a label map with a reference label map. */
export function segScores(pred: ArrayLike<number>, ref: ArrayLike<number>, C = NUM_CLASSES): SegScores {
  const cm = confusion(pred, ref, C);
  let diag = 0, sum = 0;
  const classes: number[] = [];
  for (let k = 0; k < C; k++) {
    let row = 0, col = 0;
    for (let j = 0; j < C; j++) { row += cm[k * C + j]; col += cm[j * C + k]; }
    const tp = cm[k * C + k];
    diag += tp;
    const union = row + col - tp;
    if (union > 0) { classes.push(k); sum += tp / union; }
  }
  return { miou: classes.length ? sum / classes.length : 1, pixelAcc: pred.length ? diag / pred.length : 1, classes };
}

/** Share of pixels per class. */
export function classFractions(labels: ArrayLike<number>, C = NUM_CLASSES): number[] {
  const f = new Array<number>(C).fill(0);
  for (let i = 0; i < labels.length; i++) f[labels[i]]++;
  return f.map((v) => v / Math.max(labels.length, 1));
}

/** Overlay pixels: class colour, transparent on background. */
export function labelsToRgba(labels: ArrayLike<number>, out = new Uint8ClampedArray(labels.length * 4)): Uint8ClampedArray {
  for (let i = 0; i < labels.length; i++) {
    const k = labels[i];
    if (k === 0) { out[i * 4 + 3] = 0; continue; }
    const c = VOC_PALETTE[k];
    out[i * 4] = c[0]; out[i * 4 + 1] = c[1]; out[i * 4 + 2] = c[2]; out[i * 4 + 3] = 255;
  }
  return out;
}
