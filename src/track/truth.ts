// The true motion between the reference and target views in output pixels. The target is the
// photo moved by a similarity (shift, rotation, scale about the centre) before the camera, so a
// point in the reference output goes back through the readout, the undistortion and the lens to
// the photo, is moved there, and comes forward through the same camera.
import { imagePoint, lensFor, rectifiedLens, scenePoint, isIdentity } from '../pipeline/distortion';
import type { Params } from '../pipeline/params';
import type { Pt } from './homography';

export interface Motion { tx: number; ty: number; rot: number; scale: number } // px, px, degrees, factor

export const NO_MOTION: Motion = { tx: 0, ty: 0, rot: 0, scale: 1 };

/** Photo -> moved photo, about the photo centre (the same transform the target view is drawn with). */
export function moveScene(m: Motion, w: number, h: number): (x: number, y: number) => Pt {
  const th = (m.rot * Math.PI) / 180, c = Math.cos(th) * m.scale, s = Math.sin(th) * m.scale;
  return (x, y) => {
    const u = x - w / 2, v = y - h / 2;
    return [w / 2 + m.tx + c * u - s * v, h / 2 + m.ty + s * u + c * v];
  };
}

/** Output pixel of the readout (k = resolution factor) <-> full-resolution pixel, pixel-centre coordinates. */
export function readoutScale(k: number, readout: 'binned' | 'skipped') {
  // binned: output pixel i covers [i k, i k + k); skipped: it is full pixel i k + floor(k / 2)
  const off = k > 1 && readout === 'skipped' ? (k >> 1) + 0.5 - k / 2 : 0;
  return { toFull: (q: number) => q * k + off, toOut: (f: number) => (f - off) / k };
}

/** Truth map for the tracker scores: reference output pixel -> target output pixel. */
export function trackTruth(p: Params, m: Motion, w: number, h: number): (x: number, y: number) => Pt | null {
  const o = p.optics, und = p.isp.undistort;
  const lens = lensFor(o, w, h);
  const rl = und !== 'off' && !isIdentity(o) ? rectifiedLens(o, und, w, h, lens) : undefined;
  const move = moveScene(m, w, h);
  const r = readoutScale(p.sensor.res, p.sensor.readout);
  return (x, y) => {
    const s = scenePoint(r.toFull(x), r.toFull(y), o, und, w, h, lens, rl);
    if (!s) return null;
    const [mx, my] = move(s[0], s[1]);
    const q = imagePoint(mx, my, o, und, w, h, lens, rl);
    if (!q) return null;
    return [r.toOut(q[0]), r.toOut(q[1])];
  };
}
