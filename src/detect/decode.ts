// YOLOX output decoding, kept free of the runtime import so it can be unit tested.
import { type Box, nms } from './metrics';

export const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
  'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
  'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
  'scissors', 'teddy bear', 'hair drier', 'toothbrush',
];

export const INPUT = 416;
const STRIDES = [8, 16, 32];

/** Decode the raw YOLOX head output [N, 85] (sigmoid already applied to obj and cls). */
export function decodeYolox(data: Float32Array, scale: number, scoreThr: number, input = INPUT): Box[] {
  const boxes: Box[] = [];
  let i = 0;
  for (const s of STRIDES) {
    const g = input / s;
    for (let gy = 0; gy < g; gy++)
      for (let gx = 0; gx < g; gx++, i++) {
        const o = i * 85;
        const obj = data[o + 4];
        if (obj < scoreThr) continue;
        let best = 0, bi = 0;
        for (let k = 0; k < 80; k++) { const v = data[o + 5 + k]; if (v > best) { best = v; bi = k; } }
        const score = obj * best;
        if (score < scoreThr) continue;
        const cx = (data[o] + gx) * s, cy = (data[o + 1] + gy) * s;
        const w = Math.exp(data[o + 2]) * s, h = Math.exp(data[o + 3]) * s;
        boxes.push({ x: (cx - w / 2) / scale, y: (cy - h / 2) / scale, w: w / scale, h: h / scale, cls: COCO_CLASSES[bi], score });
      }
  }
  return nms(boxes, 0.45);
}

