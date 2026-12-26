import { describe, expect, it } from 'vitest';
import { iou, match, nms, type Box } from '../../src/detect/metrics';
import { decodeYolox, INPUT } from '../../src/detect/decode';

const b = (x: number, y: number, w: number, h: number, cls = 'car', score = 0.9): Box => ({ x, y, w, h, cls, score });

describe('box metrics', () => {
  it('iou', () => {
    expect(iou(b(0, 0, 10, 10), b(0, 0, 10, 10))).toBe(1);
    expect(iou(b(0, 0, 10, 10), b(5, 0, 10, 10))).toBeCloseTo(50 / 150);
    expect(iou(b(0, 0, 10, 10), b(20, 20, 5, 5))).toBe(0);
  });
  it('nms keeps the best of overlapping same-class boxes only', () => {
    const k = nms([b(0, 0, 10, 10, 'car', 0.5), b(1, 0, 10, 10, 'car', 0.9), b(1, 0, 10, 10, 'person', 0.4)]);
    expect(k.map((x) => x.score)).toEqual([0.9, 0.4]);
  });
  it('match counts tp, fp, fn per class', () => {
    const r = match([b(0, 0, 10, 10), b(50, 50, 10, 10), b(0, 0, 10, 10, 'person')], [b(1, 1, 10, 10), b(100, 100, 5, 5)]);
    expect([r.tp, r.fp, r.fn]).toEqual([1, 2, 1]);
    expect(r.recall).toBe(0.5);
  });
});

describe('YOLOX decode', () => {
  it('decodes one anchor at stride 8 into source pixels', () => {
    const n = (INPUT / 8) ** 2 + (INPUT / 16) ** 2 + (INPUT / 32) ** 2;
    const d = new Float32Array(n * 85);
    const gx = 10, gy = 5, i = gy * (INPUT / 8) + gx;
    d.set([0.5, 0.5, Math.log(4), Math.log(2), 0.9], i * 85);
    d[i * 85 + 5 + 2] = 0.8; // car
    const boxes = decodeYolox(d, 0.5, 0.3);
    expect(boxes).toHaveLength(1);
    const [bx] = boxes;
    expect(bx.cls).toBe('car');
    expect(bx.score).toBeCloseTo(0.72);
    // centre (10.5*8, 5.5*8) = (84, 44), size (32, 16) at network scale, /0.5 for the source
    expect([bx.x, bx.y, bx.w, bx.h].map((v) => Math.round(v))).toEqual([136, 72, 64, 32]);
  });
});
