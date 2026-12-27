// Small canvas charts: PSF view, MTF curve and the detection history.
import type { Mtf, Psf } from '../pipeline/math';
import type { SystemMtf } from '../pipeline/camera';

export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function setup(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 240, h = canvas.clientHeight || 140;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** PSF as an image: each colour channel's kernel, normalised to the peak. */
export function drawPsf(canvas: HTMLCanvasElement, psf: Psf): void {
  const { ctx, w, h } = setup(canvas);
  const n = psf.size;
  const view = Math.max(n, 9); // show at least a 9x9 window so a sharp PSF reads as a dot
  const off = (view - n) / 2;
  let peak = 0;
  for (let i = 0; i < psf.rgba.length; i++) if (i % 4 !== 3) peak = Math.max(peak, psf.rgba[i]);
  const img = new ImageData(view, view);
  for (let y = 0; y < view; y++)
    for (let x = 0; x < view; x++) {
      const sx = x - off, sy = y - off;
      const j = (y * view + x) * 4;
      img.data[j + 3] = 255;
      if (sx < 0 || sy < 0 || sx >= n || sy >= n) continue;
      const i = (sy * n + sx) * 4;
      for (let c = 0; c < 3; c++) img.data[j + c] = Math.round(255 * Math.pow(psf.rgba[i + c] / peak, 0.6));
    }
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = view;
  tmp.getContext('2d')!.putImageData(img, 0, 0);
  const s = Math.min(w, h);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(tmp, (w - s) / 2, (h - s) / 2, s, s);
  ctx.fillStyle = 'rgba(255,255,255,0.75)';
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.fillText(`${n}×${n} px`, (w - s) / 2 + 6, (h - s) / 2 + 15);
}

interface Pad { l: number; r: number; t: number; b: number }

function axes(ctx: CanvasRenderingContext2D, w: number, h: number, pad: Pad, xTicks: [number, string][], yTicks: [number, string][], xmax: number) {
  const ink = cssVar('--muted'), grid = cssVar('--grid');
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.lineWidth = 1;
  const X = (v: number) => pad.l + (v / xmax) * (w - pad.l - pad.r);
  const Y = (v: number) => h - pad.b - v * (h - pad.t - pad.b);
  ctx.strokeStyle = grid; ctx.fillStyle = ink;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const [v, l] of yTicks) {
    ctx.beginPath(); ctx.moveTo(pad.l, Y(v) + 0.5); ctx.lineTo(w - pad.r, Y(v) + 0.5); ctx.stroke();
    ctx.fillText(l, pad.l - 6, Y(v));
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const [v, l] of xTicks) ctx.fillText(l, X(v), h - pad.b + 5);
  return { X, Y };
}

/** MTF curve from 0 to Nyquist with the MTF50 marker. */
export function drawMtf(canvas: HTMLCanvasElement, mtf: Mtf): void {
  const { ctx, w, h } = setup(canvas);
  const pad = { l: 34, r: 10, t: 10, b: 22 };
  const { X, Y } = axes(ctx, w, h, pad, [[0, '0'], [0.25, '.25'], [0.5, '.5']].map(([v, l]) => [v as number, l as string]) as [number, string][], [[0, '0'], [0.5, '0.5'], [1, '1']], 0.5);
  const acc = cssVar('--series-1');
  ctx.strokeStyle = acc; ctx.lineWidth = 2; ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < mtf.freq.length; i++) {
    const x = X(mtf.freq[i]), y = Y(Math.max(0, Math.min(1, mtf.value[i])));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  // MTF50 marker
  const x50 = X(Math.min(mtf.mtf50, 0.5));
  ctx.setLineDash([3, 3]); ctx.strokeStyle = cssVar('--muted'); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(x50, Y(0)); ctx.lineTo(x50, Y(0.5)); ctx.lineTo(pad.l, Y(0.5)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = acc;
  ctx.beginPath(); ctx.arc(x50, Y(0.5), 4, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = cssVar('--surface'); ctx.lineWidth = 2; ctx.stroke();
}

export interface HistoryPoint { conf: number; recall: number; count: number }

/**
 * Rolling history of the last runs: this camera (solid) vs the clean reference
 * (dashed), for one metric in 0..1. Direct labels at the line ends.
 */
export function drawHistory(canvas: HTMLCanvasElement, pts: number[], ref: number | null, cap = 40): void {
  const { ctx, w, h } = setup(canvas);
  const pad = { l: 34, r: 92, t: 8, b: 10 };
  const { X, Y } = axes(ctx, w, h, pad, [], [[0, '0'], [0.5, '.5'], [1, '1']], cap - 1);
  const s1 = cssVar('--series-1'), s2 = cssVar('--series-2'), ink = cssVar('--fg');
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  let refY: number | null = null;
  if (ref !== null) {
    ctx.strokeStyle = s2; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
    refY = Y(ref);
    ctx.beginPath(); ctx.moveTo(pad.l, refY); ctx.lineTo(w - pad.r, refY); ctx.stroke();
    ctx.setLineDash([]);
  }
  const data = pts.slice(-cap);
  const start = cap - data.length;
  let endY: number | null = null;
  if (data.length) {
    ctx.strokeStyle = s1; ctx.lineWidth = 2; ctx.lineJoin = 'round';
    ctx.beginPath();
    data.forEach((v, i) => { const x = X(start + i), y = Y(v); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.stroke();
    endY = Y(data[data.length - 1]);
    ctx.fillStyle = s1;
    ctx.beginPath(); ctx.arc(X(cap - 1), endY, 4, 0, Math.PI * 2); ctx.fill();
  }
  // direct labels, nudged apart when they collide
  let a = endY, b = refY;
  if (a !== null && b !== null && Math.abs(a - b) < 13) { const m = (a + b) / 2; if (a <= b) { a = m - 7; b = m + 7; } else { a = m + 7; b = m - 7; } }
  ctx.fillStyle = ink;
  if (a !== null) ctx.fillText(`camera ${data[data.length - 1].toFixed(2)}`, w - pad.r + 6, a);
  if (b !== null && ref !== null) ctx.fillText(`clean ${ref.toFixed(2)}`, w - pad.r + 6, b);
}

/**
 * System MTF chart: lens (geometric), diffraction and pixel aperture as faint
 * curves, their product bold, for the centre or the corner of the field. The
 * bottom axis is cycles/px; the top axis the same frequencies in lp/mm.
 */
export function drawSystemMtf(canvas: HTMLCanvasElement, m: SystemMtf, pixelUm: number, nyquist = 0.5): void {
  const { ctx, w, h } = setup(canvas);
  const pad = { l: 40, r: 12, t: 22, b: 22 };
  const xt: [number, string][] = [[0.25, '.25'], [0.5, '.5']];
  const { X, Y } = axes(ctx, w, h, pad, xt, [[0, '0'], [0.5, '0.5'], [1, '1']], 0.5);
  // top axis: lp/mm
  const lpmm = (f: number) => f / (pixelUm * 1e-3);
  ctx.fillStyle = cssVar('--muted'); ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  for (const f of [0.25, 0.5]) ctx.fillText(`${Math.round(lpmm(f))}`, Math.min(X(f), w - pad.r - 8), pad.t - 4);
  // unit labels in the left margin: lp/mm on top, cycles/px at the bottom
  ctx.textAlign = 'right';
  ctx.fillText('lp/mm', pad.l - 4, pad.t - 4);
  ctx.textBaseline = 'top';
  ctx.fillText('cy/px', pad.l - 4, h - pad.b + 5);
  const line = (v: Float64Array, colour: string, width: number, alpha: number, dash: number[] = []) => {
    ctx.strokeStyle = colour; ctx.globalAlpha = alpha; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < m.freq.length; i++) {
      const x = X(m.freq[i]), y = Y(Math.max(0, Math.min(1, v[i])));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke(); ctx.globalAlpha = 1; ctx.setLineDash([]);
  };
  const ink = cssVar('--fg'), acc = cssVar('--series-1');
  if (nyquist < 0.5) {
    // above the readout's Nyquist frequency detail cannot be represented: it is lost (binned) or aliases (skipped)
    ctx.fillStyle = cssVar('--grid'); ctx.globalAlpha = 0.8;
    ctx.fillRect(X(nyquist), Y(1), X(0.5) - X(nyquist), Y(0) - Y(1));
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = cssVar('--series-2'); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(X(nyquist) - 0.5, Y(0)); ctx.lineTo(X(nyquist) - 0.5, Y(1)); ctx.stroke();
  ctx.fillStyle = cssVar('--series-2'); ctx.textAlign = nyquist < 0.4 ? 'left' : 'right'; ctx.textBaseline = 'top';
  ctx.fillText('Nyquist', X(nyquist) + (nyquist < 0.4 ? 3 : -3), Y(1) + 2);
  line(m.lens, ink, 1.2, 0.45);
  line(m.diffraction, ink, 1.2, 0.45, [4, 3]);
  line(m.pixel, ink, 1.2, 0.45, [1, 3]);
  line(m.system, acc, 2, 1);
  const x50 = X(Math.min(m.mtf50, 0.5));
  ctx.setLineDash([3, 3]); ctx.strokeStyle = cssVar('--muted'); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(x50, Y(0)); ctx.lineTo(x50, Y(0.5)); ctx.lineTo(pad.l, Y(0.5)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = acc;
  ctx.beginPath(); ctx.arc(x50, Y(0.5), 4, 0, Math.PI * 2); ctx.fill();
}

export interface SweepSeries { label: string; values: (number | null)[]; dash: number[] }

/**
 * Small line chart over the four readout resolutions (1, 1/2, 1/4, 1/8): one line per readout,
 * direct labels at the right end. ymax sets the top of the axis.
 */
export function drawSweep(canvas: HTMLCanvasElement, xLabels: string[], series: SweepSeries[], ymax: number, fmtY: (v: number) => string, current = -1): void {
  const { ctx, w, h } = setup(canvas);
  const pad = { l: 34, r: 64, t: 10, b: 22 };
  const n = xLabels.length;
  const top = ymax > 0 ? ymax : 1;
  const yt: [number, string][] = [[0, fmtY(0)], [0.5, fmtY(top / 2)], [1, fmtY(top)]];
  const { X, Y } = axes(ctx, w, h, pad, xLabels.map((l, i) => [i, l] as [number, string]), yt, n - 1);
  if (current >= 0) {
    ctx.strokeStyle = cssVar('--line'); ctx.lineWidth = 6; ctx.globalAlpha = 0.5;
    ctx.beginPath(); ctx.moveTo(X(current), Y(0)); ctx.lineTo(X(current), Y(1)); ctx.stroke(); ctx.globalAlpha = 1;
  }
  const col = cssVar('--series-1'), ink = cssVar('--fg');
  ctx.font = '11px "JetBrains Mono", monospace'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  const ends: { y: number; label: string }[] = [];
  for (const s of series) {
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2; ctx.setLineDash(s.dash); ctx.lineJoin = 'round';
    ctx.beginPath();
    let pen = false, last: number | null = null;
    s.values.forEach((v, i) => {
      if (v === null) { pen = false; return; }
      const x = X(i), y = Y(Math.min(v / top, 1));
      if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      pen = true; last = y;
    });
    ctx.stroke(); ctx.setLineDash([]);
    s.values.forEach((v, i) => { if (v !== null) { ctx.beginPath(); ctx.arc(X(i), Y(Math.min(v / top, 1)), 3, 0, Math.PI * 2); ctx.fill(); } });
    if (last !== null) ends.push({ y: last, label: s.label });
  }
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
  ctx.fillStyle = ink;
  for (const e of ends) ctx.fillText(e.label, w - pad.r + 6, e.y);
}

/** Rolling history of one tracker score (last `cap` runs), with a direct label at the end. */
export function drawSeries(canvas: HTMLCanvasElement, pts: (number | null)[], ymax: number, label: (v: number) => string, cap = 40): void {
  const { ctx, w, h } = setup(canvas);
  const pad = { l: 34, r: 76, t: 8, b: 10 };
  const fmtTick = (v: number) => (ymax >= 10 ? v.toFixed(0) : v.toFixed(1).replace(/^0\./, '.'));
  const { X, Y } = axes(ctx, w, h, pad, [], [[0, fmtTick(0)], [0.5, fmtTick(ymax / 2)], [1, fmtTick(ymax)]], cap - 1);
  const data = pts.slice(-cap);
  const start = cap - data.length;
  const col = cssVar('--series-1');
  ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2; ctx.lineJoin = 'round';
  ctx.beginPath();
  let pen = false, lx = 0, ly = 0, lastV: number | null = null;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v === null || !Number.isFinite(v)) { pen = false; continue; }
    const x = X(start + i), y = Y(Math.min(v / ymax, 1));
    if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    pen = true; lx = x; ly = y; lastV = v;
  }
  ctx.stroke();
  if (lastV !== null) {
    const x = lx, y = ly;
    ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = cssVar('--fg'); ctx.font = '11px "JetBrains Mono", monospace'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(label(lastV), w - pad.r + 6, y);
  }
}
