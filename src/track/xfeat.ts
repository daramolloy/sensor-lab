// XFeat (Potje et al., CVPR 2024; official weights from verlab/accelerated_features, Apache-2.0),
// sparse keypoints and descriptors with mutual nearest-neighbour matching.
// The ONNX model (scripts/export_xfeat.py) returns the dense descriptors, the keypoint heatmap
// after non-maximum suppression and the reliability map; this file follows
// XFeat.detectAndCompute and XFeat.match_xfeat from the reference code:
//   resize to multiples of 32, keypoints = heatmap > 0.05, score = heatmap x reliability
//   (bilinear), top-k by score, descriptors sampled at the keypoints and L2-normalised,
//   then mutual nearest neighbours by cosine similarity.
// One difference: descriptors are sampled bilinearly here, bicubically in the reference.
import type { Keypoint, TrackResult } from './estimate';
import { type Gray, resize } from './image';

/** Runs the network on a grey image [1, 1, h, w]. */
export type XfeatRun = (data: Float32Array, h: number, w: number) => Promise<{ feats: Float32Array; kpts: Float32Array; rel: Float32Array }>;

export interface XfeatOptions { topK?: number; threshold?: number; maxWidth?: number; minCos?: number }

export interface XfeatFeatures { kps: Keypoint[]; desc: Float32Array; ms: number }

/** Bilinear lookup in a C x h x w map at index coordinates (u, v), zero outside (grid_sample's padding). */
function bilinear(map: Float32Array, c: number, h: number, w: number, u: number, v: number, out: Float32Array): void {
  const x0 = Math.floor(u), y0 = Math.floor(v), tx = u - x0, ty = v - y0;
  out.fill(0);
  const add = (x: number, y: number, wt: number) => {
    if (x < 0 || y < 0 || x >= w || y >= h || wt === 0) return;
    for (let k = 0; k < c; k++) out[k] += wt * map[k * h * w + y * w + x];
  };
  add(x0, y0, (1 - tx) * (1 - ty)); add(x0 + 1, y0, tx * (1 - ty)); add(x0, y0 + 1, (1 - tx) * ty); add(x0 + 1, y0 + 1, tx * ty);
}

export async function xfeatDetect(run: XfeatRun, img: Gray, o: XfeatOptions = {}): Promise<XfeatFeatures> {
  const topK = o.topK ?? 1000, thr = o.threshold ?? 0.05;
  const target = Math.min(img.w, o.maxWidth ?? 640);
  const W = Math.max(32, Math.floor(target / 32) * 32);
  const H = Math.max(32, Math.floor((img.h * target) / img.w / 32) * 32);
  const g = resize(img, W, H);
  const t0 = performance.now();
  const { feats, kpts, rel } = await run(g.data, H, W);
  const ms = performance.now() - t0;
  const W8 = W / 8, H8 = H / 8;
  // map a full-resolution index position to the 1/8 maps as grid_sample(align_corners=False) does
  // with the reference's normalisation x / (W - 1)
  const u8 = (x: number) => (x * W8) / (W - 1) - 0.5, v8 = (y: number) => (y * H8) / (H - 1) - 0.5;
  const cand: { x: number; y: number; s: number }[] = [];
  const one = new Float32Array(1);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const k = kpts[y * W + x];
    if (k <= thr) continue;
    bilinear(rel, 1, H8, W8, u8(x), v8(y), one);
    cand.push({ x, y, s: k * one[0] });
  }
  cand.sort((a, b) => b.s - a.s);
  const keep = cand.slice(0, topK);
  const desc = new Float32Array(keep.length * 64);
  const d = new Float32Array(64);
  const rw = img.w / W, rh = img.h / H;
  const kps: Keypoint[] = keep.map((c, i) => {
    bilinear(feats, 64, H8, W8, u8(c.x), v8(c.y), d);
    let n = 0;
    for (let k = 0; k < 64; k++) n += d[k] * d[k];
    n = Math.sqrt(n) || 1;
    for (let k = 0; k < 64; k++) desc[i * 64 + k] = d[k] / n;
    // the reference scales the integer position by (rw, rh); here pixel centres, as everywhere in the app
    return { x: (c.x + 0.5) * rw, y: (c.y + 0.5) * rh, score: c.s };
  });
  return { kps, desc, ms };
}

/** Mutual nearest neighbours by cosine similarity (XFeat.match; minCos -1 = no threshold, as match_xfeat). */
export function matchMnn(a: Float32Array, b: Float32Array, minCos = -1): [number, number][] {
  const na = a.length / 64, nb = b.length / 64;
  const best12 = new Int32Array(na).fill(-1), best21 = new Int32Array(nb).fill(-1);
  const s12 = new Float32Array(na).fill(-2), s21 = new Float32Array(nb).fill(-2);
  for (let i = 0; i < na; i++) {
    const ai = i * 64;
    for (let j = 0; j < nb; j++) {
      const bj = j * 64;
      let s = 0;
      for (let k = 0; k < 64; k++) s += a[ai + k] * b[bj + k];
      if (s > s12[i]) { s12[i] = s; best12[i] = j; }
      if (s > s21[j]) { s21[j] = s; best21[j] = i; }
    }
  }
  const out: [number, number][] = [];
  for (let i = 0; i < na; i++) {
    const j = best12[i];
    if (j >= 0 && best21[j] === i && s12[i] > minCos) out.push([i, j]);
  }
  return out;
}

export async function xfeatTrack(run: XfeatRun, a: Gray, b: Gray, o: XfeatOptions = {}): Promise<TrackResult> {
  const t0 = performance.now();
  const fa = await xfeatDetect(run, a, o), fb = await xfeatDetect(run, b, o);
  const matches = matchMnn(fa.desc, fb.desc, o.minCos ?? -1);
  return { name: 'XFeat', kp1: fa.kps, kp2: fb.kps, matches, ms: performance.now() - t0 };
}
