// Semantic segmentation: pre-processing, overlay colours and the agreement scores.
import { describe, expect, it } from 'vitest';
import {
  IMAGENET_MEAN, IMAGENET_STD, VOC_CLASSES, VOC_PALETTE, classFractions, confusion, labelsToRgba, normalise, segInputSize,
  segScores,
} from '../../src/seg/seg';

describe('segmentation helpers', () => {
  it('has 21 PASCAL VOC classes with distinct colours, background first', () => {
    expect(VOC_CLASSES).toHaveLength(21);
    expect(VOC_CLASSES[0]).toBe('background');
    expect(VOC_CLASSES[15]).toBe('person');
    expect(VOC_CLASSES[7]).toBe('car');
    expect(VOC_PALETTE).toHaveLength(21);
    expect(new Set(VOC_PALETTE.map((c) => c.join(','))).size).toBe(21);
  });

  it('model input keeps the aspect ratio, uses multiples of 32 and caps the long side', () => {
    expect(segInputSize(640, 480)).toEqual({ w: 384, h: 288 });
    expect(segInputSize(480, 640)).toEqual({ w: 288, h: 384 });
    const s = segInputSize(1024, 300);
    expect(s.w).toBe(384);
    expect(s.h % 32).toBe(0);
    expect(Math.abs(s.w / s.h - 1024 / 300)).toBeLessThan(0.5);
    expect(segInputSize(10, 10)).toEqual({ w: 32, h: 32 });
  });

  it('normalises RGBA to ImageNet-normalised planar RGB', () => {
    const px = new Uint8ClampedArray([255, 0, 128, 255, 0, 255, 0, 255]);
    const t = normalise(px, 2);
    expect(t).toHaveLength(6);
    expect(t[0]).toBeCloseTo((1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0], 5);
    expect(t[1]).toBeCloseTo((0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0], 5);
    expect(t[3]).toBeCloseTo((1 - IMAGENET_MEAN[1]) / IMAGENET_STD[1], 5);
    expect(t[4]).toBeCloseTo((128 / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2], 5);
  });

  it('identical label maps score mIoU 1 and full pixel agreement', () => {
    const a = Uint8Array.from([0, 0, 15, 15, 7, 7, 0, 15]);
    const s = segScores(a, a, 21);
    expect(s.miou).toBe(1);
    expect(s.pixelAcc).toBe(1);
    expect(s.classes).toEqual([0, 7, 15]);
  });

  it('mIoU averages IoU over the classes present in either map (worked example)', () => {
    // ref: 4 bg, 4 person; pred: 3 bg, 4 person, 1 car
    const ref = Uint8Array.from([0, 0, 0, 0, 15, 15, 15, 15]);
    const pred = Uint8Array.from([0, 0, 0, 15, 15, 15, 15, 7]);
    const cm = confusion(pred, ref, 21);
    expect(cm[0 * 21 + 0]).toBe(3); // ref bg, pred bg
    expect(cm[0 * 21 + 15]).toBe(1); // ref bg, pred person
    expect(cm[15 * 21 + 7]).toBe(1); // ref person, pred car
    const s = segScores(pred, ref, 21);
    // bg: 3 / (4 + 3 - 3) = 0.75; person: 3 / (4 + 4 - 3) = 0.6; car: 0 / 1 = 0
    expect(s.miou).toBeCloseTo((0.75 + 0.6 + 0) / 3, 12);
    expect(s.pixelAcc).toBeCloseTo(6 / 8, 12);
    expect(s.classes).toEqual([0, 7, 15]);
  });

  it('a total miss scores 0 and rejects mismatched sizes', () => {
    const s = segScores(Uint8Array.from([7, 7]), Uint8Array.from([15, 15]), 21);
    expect(s.miou).toBe(0);
    expect(() => segScores(new Uint8Array(3), new Uint8Array(4), 21)).toThrow();
  });

  it('class fractions sum to 1', () => {
    const f = classFractions(Uint8Array.from([0, 0, 15, 7]), 21);
    expect(f[0]).toBe(0.5);
    expect(f[15]).toBe(0.25);
    expect(f.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it('overlay is transparent on background and opaque in class colours elsewhere', () => {
    const rgba = labelsToRgba(Uint8Array.from([0, 15]));
    expect(Array.from(rgba.slice(0, 4))).toEqual([0, 0, 0, 0]);
    expect(Array.from(rgba.slice(4, 8))).toEqual([...VOC_PALETTE[15], 255]);
  });
});
