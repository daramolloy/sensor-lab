// Box maths shared by the detector and the evaluation chart.

export interface Box {
  x: number; y: number; w: number; h: number; // pixels in the source image
  cls: string;
  score: number;
}

export function iou(a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }): number {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const u = a.w * a.h + b.w * b.h - inter;
  return u > 0 ? inter / u : 0;
}

/** Class-wise greedy non-maximum suppression. Input need not be sorted. */
export function nms(boxes: Box[], thr = 0.45): Box[] {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const keep: Box[] = [];
  for (const b of sorted) if (!keep.some((k) => k.cls === b.cls && iou(k, b) > thr)) keep.push(b);
  return keep;
}

export interface MatchResult {
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  matched: boolean[]; // per prediction
}

/**
 * Greedy matching of predictions to references (highest score first), same
 * class and IoU >= thr. References can be ground truth or the clean-image detections.
 */
export function match(pred: Box[], ref: { x: number; y: number; w: number; h: number; cls: string }[], thr = 0.5): MatchResult {
  const order = pred.map((_, i) => i).sort((a, b) => pred[b].score - pred[a].score);
  const used = new Array(ref.length).fill(false);
  const matched = new Array(pred.length).fill(false);
  let tp = 0;
  for (const i of order) {
    let best = -1, bestIou = thr;
    for (let j = 0; j < ref.length; j++) {
      if (used[j] || ref[j].cls !== pred[i].cls) continue;
      const v = iou(pred[i], ref[j]);
      if (v >= bestIou) { bestIou = v; best = j; }
    }
    if (best >= 0) { used[best] = true; matched[i] = true; tp++; }
  }
  const fp = pred.length - tp, fn = ref.length - tp;
  const precision = pred.length ? tp / pred.length : 1;
  const recall = ref.length ? tp / ref.length : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return { tp, fp, fn, precision, recall, f1, matched };
}

export function meanScore(b: Box[]): number {
  return b.length ? b.reduce((s, x) => s + x.score, 0) / b.length : 0;
}
