// Common tracker output, RANSAC homography and the scores shown in the tracker mode.
import { type Pt, applyH, ransacHomography } from './homography';

export interface Keypoint { x: number; y: number; score?: number }

export interface TrackResult {
  name: string;
  kp1: Keypoint[]; // reference view
  kp2: Keypoint[]; // target view (for KLT: the tracked positions)
  matches: [number, number][]; // index into kp1, index into kp2
  ms: number; // time spent in the tracker (feature extraction, matching or tracking)
}

export interface Evaluation {
  matches: number;
  inliers: number;
  ratio: number; // inliers / matches
  H: number[] | null;
  inlierMask: boolean[];
  /** Mean distance (px) between the estimated homography and the true motion over a 9 x 9 grid of the image. */
  error: number;
  /** Fraction of matches within 3 px of where the true motion puts them. */
  correct: number;
}

export type Truth = (x: number, y: number) => Pt | null;

export function evaluate(r: TrackResult, w: number, h: number, truth?: Truth, threshold = 3): Evaluation {
  const p1: Pt[] = r.matches.map(([i]) => [r.kp1[i].x, r.kp1[i].y]);
  const p2: Pt[] = r.matches.map(([, j]) => [r.kp2[j].x, r.kp2[j].y]);
  const { H, inliers } = ransacHomography(p1, p2, { threshold });
  const nIn = inliers.filter(Boolean).length;
  let error = NaN, correct = NaN;
  if (truth) {
    if (H) {
      let s = 0, n = 0;
      for (let j = 0; j <= 8; j++) for (let i = 0; i <= 8; i++) {
        const x = (w * (i + 0.5)) / 9, y = (h * (j + 0.5)) / 9;
        const t = truth(x, y);
        if (!t) continue;
        const e = applyH(H, x, y);
        s += Math.hypot(e[0] - t[0], e[1] - t[1]); n++;
      }
      if (n) error = s / n;
    }
    let c = 0, n = 0;
    for (let k = 0; k < p1.length; k++) {
      const t = truth(p1[k][0], p1[k][1]);
      if (!t) continue;
      n++;
      if (Math.hypot(t[0] - p2[k][0], t[1] - p2[k][1]) < threshold) c++;
    }
    correct = n ? c / n : NaN;
  }
  return { matches: r.matches.length, inliers: nIn, ratio: r.matches.length ? nIn / r.matches.length : 0, H, inlierMask: inliers, error, correct };
}
