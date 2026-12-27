// "What the tracker sees": the photo and a moved copy of it (shift, rotation, scale) both go
// through the same simulated camera, and a feature tracker (ORB, XFeat or KLT) matches the two
// outputs. RANSAC fits a homography; the scores compare it with the known motion.
import type { Gpu } from '../gpu/backend';
import { type Stage, Pipeline } from '../pipeline/render';
import type { Params } from '../pipeline/params';
import { createSession, serial } from '../ort';
import { cssVar, drawSeries } from '../ui/charts';
import { type Evaluation, type TrackResult, evaluate } from './estimate';
import { type Gray, grayFromRgba } from './image';
import { kltTrack } from './klt';
import { orbTrack } from './orb';
import { type Motion, trackTruth } from './truth';
import { type XfeatRun, xfeatTrack } from './xfeat';

export type TrackerName = 'ORB' | 'XFeat' | 'KLT';
export const TRACKERS: TrackerName[] = ['ORB', 'XFeat', 'KLT'];

export interface TrackerHost {
  gpu: () => Gpu;
  params: Params;
  pipe: () => Pipeline | null;
  /** The photo at pipeline size (the 'orig' canvas). */
  source: () => HTMLCanvasElement | null;
  /** Identifies the loaded image, to rebuild the target view when it changes. */
  sampleKey: () => string;
  base: string;
  ep: string | null;
}

interface Run { name: TrackerName; res: TrackResult; ev: Evaluation; ms: number }
interface HistoryRow { name: TrackerName; matches: number; inliers: number; ratio: number; error: number; correct: number; ms: number }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const SMALL = () => window.innerWidth < 700;

export function createTracker(host: TrackerHost) {
  let active = false;
  let tpipe: Pipeline | null = null;
  let tKey = '';
  const motion: Motion = { tx: 24, ty: -12, rot: 0, scale: 1 };
  let tracker: TrackerName = 'ORB';
  let busy = false, queued = false;
  let pending: Stage | null = 'scene';
  const history: HistoryRow[] = [];
  let last: (Run & { a: Float32Array; b: Float32Array; w: number; h: number }) | null = null;
  let xfeat: Promise<XfeatRun> | null = null;
  let xfeatBackend = '';

  function xfeatRun(): Promise<XfeatRun> {
    xfeat ??= createSession(host.base + 'models/xfeat.onnx', host.ep === 'webgpu' ? 'webgpu' : 'wasm').then(({ ort, session, backend }) => {
      xfeatBackend = backend;
      return serial(async (data: Float32Array, h: number, w: number) => {
        const out = await session.run({ image: new ort.Tensor('float32', data, [1, 1, h, w]) });
        const get = async (k: string) => (await out[k].getData()) as Float32Array;
        return { feats: await get('feats'), kpts: await get('kpts'), rel: await get('rel') };
      });
    });
    return xfeat;
  }

  /** The moved photo, drawn with the same transform the truth map uses. */
  function targetPipe(): Pipeline | null {
    const src = host.source(), pipe = host.pipe();
    if (!src || !pipe) return null;
    const key = JSON.stringify([motion, host.sampleKey(), src.width, src.height]);
    if (key === tKey && tpipe) return tpipe;
    const w = src.width, h = src.height;
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true })!;
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, w, h);
    ctx.translate(w / 2 + motion.tx, h / 2 + motion.ty);
    ctx.rotate((motion.rot * Math.PI) / 180);
    ctx.scale(motion.scale, motion.scale);
    ctx.translate(-w / 2, -h / 2);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(src, 0, 0);
    tpipe?.dispose();
    tpipe = new Pipeline(host.gpu(), ctx.getImageData(0, 0, w, h));
    tKey = key;
    pending = 'scene';
    return tpipe;
  }

  async function trackPair(name: TrackerName, a: Gray, b: Gray): Promise<TrackResult> {
    if (name === 'ORB') return orbTrack(a, b);
    if (name === 'KLT') return kltTrack(a, b);
    return xfeatTrack(await xfeatRun(), a, b, { maxWidth: SMALL() ? 320 : 640, topK: SMALL() ? 500 : 1000 });
  }

  /** Render both views, read them back and run one tracker. */
  async function runOnce(name: TrackerName): Promise<Run & { a: Float32Array; b: Float32Array; w: number; h: number }> {
    const pipe = host.pipe()!, tp = targetPipe()!;
    pipe.render(host.params);
    if (pending) tp.invalidate(pending);
    pending = null;
    tp.seed = (pipe.seed + 7919) >>> 0; // a second frame: independent noise
    tp.invalidate('sensor');
    tp.render(host.params);
    // keep the visible canvas on the reference view (nothing to redo: this only presents)
    pipe.render(host.params);
    const [a, b] = await Promise.all([pipe.readOutput(), tp.readOutput()]);
    const w = pipe.outW, h = pipe.outH;
    const ga = grayFromRgba(a, w, h), gb = grayFromRgba(b, w, h);
    const t0 = performance.now();
    const res = await trackPair(name, ga, gb);
    const ms = performance.now() - t0;
    const src = host.source()!;
    const ev = evaluate(res, w, h, trackTruth(host.params, motion, src.width, src.height));
    return { name, res, ev, ms, a, b, w, h };
  }

  async function update(): Promise<void> {
    if (!active) return;
    if (busy) { queued = true; return; }
    if (!host.pipe() || !host.source()) return;
    busy = true;
    try {
      const r = await runOnce(tracker);
      last = r;
      history.push({ name: r.name, matches: r.ev.matches, inliers: r.ev.inliers, ratio: r.ev.ratio, error: r.ev.error, correct: r.ev.correct, ms: r.ms });
      if (history.length > 200) history.shift();
      draw();
      tiles();
    } catch (e) {
      console.error(e);
      $('track-status').textContent = `Tracker failed: ${(e as Error).message}`;
    } finally {
      busy = false;
      if (queued) { queued = false; update(); }
    }
  }

  function tiles() {
    if (!last) return;
    const e = last.ev, r = last.res;
    const f = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : 'n/a');
    const t: [string, string, string][] = [
      ['Keypoints', `${r.kp1.length} / ${r.kp2.length}`, 'reference / target'],
      ['Matches', String(e.matches), r.name === 'KLT' ? 'tracks passing the forward-backward check' : r.name === 'ORB' ? 'ratio test 0.8' : 'mutual nearest neighbours'],
      ['Inliers', `${e.inliers} (${Math.round(e.ratio * 100)}%)`, 'RANSAC homography, 3 px'],
      ['Error vs truth', `${f(e.error)} px`, 'homography vs known motion, image grid'],
      ['Correct matches', Number.isFinite(e.correct) ? `${Math.round(e.correct * 100)}%` : 'n/a', 'within 3 px of the true motion'],
      ['Time', `${last.ms.toFixed(0)} ms`, r.name === 'XFeat' ? `ONNX Runtime ${xfeatBackend.toUpperCase()}` : 'JavaScript, main thread'],
    ];
    $('track-tiles').innerHTML = t.map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v mono">${v}</div><div class="s">${s}</div></div>`).join('');
    const h = history.slice(-40);
    drawSeries($('track-matches'), h.map((x) => x.matches), Math.max(50, ...h.map((x) => x.matches)), (v) => `${v.toFixed(0)}`);
    drawSeries($('track-ratio'), h.map((x) => x.ratio), 1, (v) => `${Math.round(v * 100)}%`);
    drawSeries($('track-error'), h.map((x) => (Number.isFinite(x.error) ? x.error : null)), 10, (v) => `${v.toFixed(2)} px`);
    $('track-status').textContent = `${r.name}: ${e.inliers} inliers of ${e.matches} matches, error ${f(e.error)} px`;
  }

  /** Both views with keypoints and matches: inliers green, outliers red. */
  function draw() {
    const cv = $<HTMLCanvasElement>('track');
    if (!last || !active) return;
    const { w, h, a, b, res, ev } = last;
    const stacked = cv.parentElement!.clientWidth < 560;
    const W = stacked ? w : 2 * w + 8, H = stacked ? 2 * h + 8 : h;
    $('viewer').style.aspectRatio = `${W} / ${H}`;
    const cssW = cv.parentElement!.clientWidth, s = cssW / W;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = Math.round(W * s * dpr); cv.height = Math.round(H * s * dpr);
    cv.style.width = `${W * s}px`; cv.style.height = `${H * s}px`;
    const ctx = cv.getContext('2d')!;
    ctx.setTransform(dpr * s, 0, 0, dpr * s, 0, 0);
    ctx.fillStyle = cssVar('--surface') || '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = host.params.sensor.res === 1;
    const ox = stacked ? 0 : w + 8, oy = stacked ? h + 8 : 0;
    for (const [data, x0, y0] of [[a, 0, 0], [b, ox, oy]] as const) {
      const img = new ImageData(w, h);
      for (let i = 0; i < data.length; i++) img.data[i] = (i & 3) === 3 ? 255 : Math.round(Math.min(Math.max(data[i], 0), 1) * 255);
      const tmp = document.createElement('canvas');
      tmp.width = w; tmp.height = h;
      tmp.getContext('2d')!.putImageData(img, 0, 0);
      ctx.drawImage(tmp, x0, y0);
    }
    ctx.lineWidth = 1.2 / s;
    ctx.fillStyle = 'rgba(94, 234, 212, 0.9)';
    const dot = (x: number, y: number) => { ctx.fillRect(x - 1.2 / s, y - 1.2 / s, 2.4 / s, 2.4 / s); };
    if ($<HTMLInputElement>('track-kps').checked) {
      for (const k of res.kp1) dot(k.x, k.y);
      for (const k of res.kp2) dot(ox + k.x, oy + k.y);
    }
    // at most 150 lines, spread over the match list
    const n = res.matches.length, step = Math.max(1, Math.ceil(n / 150));
    for (const inl of [false, true]) {
      ctx.strokeStyle = inl ? 'rgba(34, 197, 94, 0.9)' : 'rgba(239, 68, 68, 0.85)';
      ctx.beginPath();
      for (let m = 0; m < n; m += step) {
        if (ev.inlierMask[m] !== inl) continue;
        const [i, j] = res.matches[m];
        ctx.moveTo(res.kp1[i].x, res.kp1[i].y);
        ctx.lineTo(ox + res.kp2[j].x, oy + res.kp2[j].y);
      }
      ctx.stroke();
    }
    ctx.font = `${12 / s}px "JetBrains Mono", monospace`;
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    for (const [t, x, y] of [['reference', 0, 0], ['moved', ox, oy]] as const) {
      const tw = ctx.measureText(t).width;
      ctx.fillRect(x, y, tw + 10 / s, 18 / s);
    }
    ctx.fillStyle = '#fff'; ctx.textBaseline = 'top';
    ctx.fillText('reference', 5 / s, 3 / s);
    ctx.fillText('moved', ox + 5 / s, oy + 3 / s);
  }

  function build() {
    const sl = (id: keyof Motion, label: string, min: number, max: number, step: number, unit: string) => `
      <div class="ctl range"><label for="tm-${id}">${label}</label><output for="tm-${id}" class="mono" id="tm-${id}-out"></output>
      <input type="range" id="tm-${id}" min="${min}" max="${max}" step="${step}" value="${motion[id]}" data-unit="${unit}" /></div>`;
    $('track-controls').innerHTML = `
      <div class="preset-row" role="radiogroup" aria-label="Tracker">${TRACKERS.map((t) => `<button type="button" class="preset" role="radio" data-tracker="${t}">${t}</button>`).join('')}</div>
      <p class="story" id="track-story"></p>
      <div class="track-sliders">
        ${sl('tx', 'Shift x', -120, 120, 1, ' px')}${sl('ty', 'Shift y', -120, 120, 1, ' px')}
        ${sl('rot', 'Rotation', -45, 45, 0.5, '°')}${sl('scale', 'Scale', 0.5, 1.6, 0.01, '×')}
      </div>
      <div class="toggles"><label><input type="checkbox" id="track-kps" checked /> Show keypoints</label>
        <button type="button" class="reset" id="track-all">Run all three on these settings</button></div>
      <p class="exp-info mono" id="track-status" aria-live="polite"></p>
      <table class="track-compare" id="track-compare" hidden><thead><tr><th>Tracker</th><th>Matches</th><th>Inliers</th><th>Error</th><th>Time</th></tr></thead><tbody></tbody></table>`;
    const stories: Record<TrackerName, string> = {
      ORB: 'ORB, classical: FAST corners on an image pyramid, an orientation from the intensity centroid and a 256-bit binary descriptor (rotated BRIEF), matched by Hamming distance with a ratio test. Fast and rotation invariant, but corners and bit tests depend on contrast and noise.',
      XFeat: 'XFeat, learned (CVPR 2024): a small CNN that predicts keypoints, their reliability and 64-D descriptors, matched as mutual nearest neighbours. Trained to survive viewpoint and lighting changes; it runs in ONNX Runtime Web.',
      KLT: 'KLT, classical tracking: Shi-Tomasi corners followed into the moved view by pyramidal Lucas-Kanade (no descriptors: it assumes small motion and constant brightness), with a forward-backward check. Excellent for shifts, poor for rotation and scale.',
    };
    const sync = () => {
      for (const b of document.querySelectorAll<HTMLButtonElement>('[data-tracker]')) b.setAttribute('aria-checked', String(b.dataset.tracker === tracker));
      $('track-story').textContent = stories[tracker] + (tracker === 'XFeat' && SMALL() ? ' On small screens it runs on a 320 px wide copy to stay responsive.' : '');
      for (const id of ['tx', 'ty', 'rot', 'scale'] as const) {
        const el = $<HTMLInputElement>(`tm-${id}`);
        el.value = String(motion[id]);
        $(`tm-${id}-out`).textContent = `${motion[id]}${el.dataset.unit}`;
      }
    };
    for (const b of document.querySelectorAll<HTMLButtonElement>('[data-tracker]')) b.addEventListener('click', () => { tracker = b.dataset.tracker as TrackerName; sync(); update(); });
    for (const id of ['tx', 'ty', 'rot', 'scale'] as const) {
      $<HTMLInputElement>(`tm-${id}`).addEventListener('input', (ev) => { motion[id] = parseFloat((ev.target as HTMLInputElement).value); sync(); update(); });
    }
    $('track-kps').addEventListener('change', draw);
    $('track-all').addEventListener('click', () => { compareAll(); });
    sync();
    api.sync = sync;
  }

  async function compareAll() {
    while (busy) await new Promise((r) => setTimeout(r, 20));
    busy = true;
    const rows: Run[] = [];
    try {
      for (const t of TRACKERS) rows.push(await runOnce(t));
    } finally { busy = false; }
    const tb = $('track-compare');
    tb.hidden = false;
    tb.querySelector('tbody')!.innerHTML = rows.map((r) => `<tr><td>${r.name}</td><td>${r.ev.matches}</td><td>${r.ev.inliers} (${Math.round(r.ev.ratio * 100)}%)</td><td>${Number.isFinite(r.ev.error) ? r.ev.error.toFixed(2) + ' px' : 'n/a'}</td><td>${r.ms.toFixed(0)} ms</td></tr>`).join('');
    return rows.map((r) => ({ name: r.name, matches: r.ev.matches, inliers: r.ev.inliers, ratio: r.ev.ratio, error: r.ev.error, correct: r.ev.correct, ms: r.ms }));
  }

  const api = {
    sync: () => undefined as void,
    build,
    update,
    get active() { return active; },
    setActive(on: boolean) {
      active = on;
      if (on) { pending = 'scene'; update(); } else if (tpipe) { tpipe.dispose(); tpipe = null; tKey = ''; }
    },
    /** A pipeline setting changed: the target view needs the same stage redone. */
    invalidate(stage: Stage) {
      const order: Stage[] = ['scene', 'sensor', 'isp'];
      if (pending === null || order.indexOf(stage) < order.indexOf(pending)) pending = stage;
      if (active) update();
    },
    sampleChanged() { tKey = ''; history.length = 0; last = null; if (active) update(); },
    redraw() { draw(); tiles(); },
    // test hooks
    get idle() { return !busy && !queued; },
    get history() { return history; },
    get last() { return last ? { name: last.name, matches: last.ev.matches, inliers: last.ev.inliers, error: last.ev.error, correct: last.ev.correct, ms: last.ms } : null; },
    async run(name: TrackerName, m?: Partial<Motion>) {
      if (m) Object.assign(motion, m);
      tracker = name;
      api.sync();
      while (busy) await new Promise((r) => setTimeout(r, 20));
      await update();
      while (busy) await new Promise((r) => setTimeout(r, 20));
      return api.last;
    },
    compareAll,
  };
  return api;
}
