// Runs the simulated camera on the GPU: scene -> weather -> optics -> sensor -> ISP.
import type { Gpu, Tex } from '../gpu/backend';
import type { PassName } from '../gpu/shaders';
import {
  AS_SHOT_WB, CAM_TO_SRGB, IDENTITY3, type Mat3, SIGNAL_REF, T_REF_MS, ccmWithStrength, inputReadNoise, makePsf, mat3Inverse,
  mulberry32, type Psf,
} from './math';
import { type Params, cameraOf, digitalGain, sensorModel, wbGains } from './params';
import { readoutSensor, sensorSize } from './resolution';
import { buildDistortMap, buildRectifyMap, isIdentity } from './distortion';
import { type Camera, N_WATER, blurCirclePx, mpLambda, rainLayers, rainVeil } from './camera';

export type Stage = 'scene' | 'sensor' | 'isp';

export interface StageTimes { total: number }

export class Pipeline {
  readonly w: number;
  readonly h: number;
  private src: Tex;
  private a: Tex; private b: Tex;
  // sensor-resolution textures (1/k of the pixels per axis): optical image sampled by the sensor, raw, ISP
  private sceneOut!: Tex; private raw!: Tex; private out!: Tex; private sa!: Tex; private sb!: Tex;
  private sk = 0;
  private resKey = '';
  /** Size of the sensor readout and the output image. */
  outW = 0; outH = 0;
  private psfTex: Tex | null = null;
  private dropTex: Tex | null = null;
  private dropField: Tex | null = null;
  private dropPre: Tex | null = null;
  private dropLow: Tex | null = null;
  private sceneExposure = -1;
  private psfKey = '';
  private distTex: Tex | null = null;
  private distKey = '';
  private rectTex: Tex | null = null;
  private rectKey = '';
  /** Radius (px) of the defocus disc the drops were blurred with in the last render. */
  dropBlur = 0;
  psf: Psf | null = null;
  split = -1; // 0..1 shows the original left of the line; <0 off
  seed = 1;
  private dirty: Stage | null = 'scene';
  private u = new Float32Array(32);

  constructor(private gpu: Gpu, image: ImageData) {
    this.w = image.width; this.h = image.height;
    const f = new Float32Array(this.w * this.h * 4);
    for (let i = 0; i < f.length; i++) f[i] = image.data[i] / 255;
    this.src = gpu.texture(this.w, this.h, f);
    const t = () => gpu.texture(this.w, this.h);
    this.a = t(); this.b = t();
    this.sensorTextures(1);
  }

  private sensorTextures(k: number): void {
    if (k === this.sk) return;
    if (this.sk) for (const t of [this.sceneOut, this.raw, this.out, this.sa, this.sb]) this.gpu.destroy(t);
    if (this.rectTex) { this.gpu.destroy(this.rectTex); this.rectTex = null; this.rectKey = ''; }
    const [w, h] = sensorSize(this.w, this.h, k);
    const t = () => this.gpu.texture(w, h);
    this.sceneOut = t(); this.raw = t(); this.out = t(); this.sa = t(); this.sb = t();
    this.sk = k; this.outW = w; this.outH = h;
  }

  dispose(): void {
    for (const t of [this.src, this.a, this.b, this.sceneOut, this.raw, this.out, this.sa, this.sb, this.psfTex, this.dropTex, this.dropField, this.dropPre, this.dropLow, this.distTex, this.rectTex]) if (t) this.gpu.destroy(t);
  }

  invalidate(stage: Stage): void {
    const order: Stage[] = ['scene', 'sensor', 'isp'];
    if (this.dirty === null || order.indexOf(stage) < order.indexOf(this.dirty)) this.dirty = stage;
  }

  private U(...vals: number[][]): Float32Array {
    this.u.fill(0);
    vals.forEach((v, i) => this.u.set(v, i * 4));
    return this.u;
  }

  private pass(name: PassName, inputs: Tex[], u: Float32Array, out: Tex): void {
    this.gpu.run(name, inputs, u, out);
  }

  /** Render with the given parameters; returns the texture holding the display image. */
  render(p: Params): void {
    // rain streak length depends on the exposure time, which is a sensor setting
    if (p.weather.rain > 0 && sensorModel(p.sensor).exposureMs !== this.sceneExposure) this.invalidate('scene');
    // the readout resolution resamples the optical image
    const rk = `${p.sensor.res}/${p.sensor.readout}`;
    if (rk !== this.resKey) { this.invalidate('scene'); this.resKey = rk; }
    this.sensorTextures(p.sensor.res);
    if (this.dirty === 'scene') this.renderScene(p);
    if (this.dirty === 'scene' || this.dirty === 'sensor') this.renderSensor(p);
    if (this.dirty !== null) this.renderIsp(p);
    this.dirty = null;
    this.gpu.present([this.out, this.src], this.U([0, this.split, 0, 0]));
  }

  private renderScene(p: Params): void {
    const inv = mat3Inverse(CAM_TO_SRGB);
    const wb = AS_SHOT_WB;
    // sRGB -> linear camera RGB (Brooks et al. 2019)
    this.pass('unprocess', [this.src], this.U(
      [inv[0], inv[1], inv[2], 0], [inv[3], inv[4], inv[5], 0], [inv[6], inv[7], inv[8], 0], [1 / wb[0], 1 / wb[1], 1 / wb[2], 1],
    ), this.a);
    let cur = this.a, nxt = this.b;
    const swap = () => { const t = cur; cur = nxt; nxt = t; };
    const camWhite = [1 / wb[0], 1 / wb[1], 1 / wb[2]];
    const wx = p.weather;
    const cam = cameraOf(p);
    const exposureMs = sensorModel(p.sensor).exposureMs;
    this.sceneExposure = exposureMs;
    if (wx.rain > 0 || wx.haze > 0) {
      // far rain: uniform veil; near rain: streak layers (src/pipeline/camera.ts rainLayers)
      const layers = rainLayers(wx.rain, cam, exposureMs, this.w, this.h);
      const area = this.w * this.h;
      const L = (i: number) => layers[i];
      const cells = layers.map((l) => {
        const dMax = 6 * l.pxPerMm;
        const wMax = Math.sqrt(dMax * dMax + l.blurPx * l.blurPx + 1);
        const ch = 9.4 * l.pxPerMs + dMax + 2 * wMax + 2;
        const cw = l.count > 0 ? Math.max(5 * l.widthPx, 4, (0.5 * area) / (l.count * ch)) : 4;
        const fill = l.count > 0 ? (l.count * cw * ch) / area : 0; // expected drops per cell
        return { cw, ch, prob: Math.min(fill, 1), boost: Math.max(fill, 1) };
      });
      const lam = wx.rain > 0 ? mpLambda(wx.rain) : 1;
      this.pass('rain', [cur], this.U(
        [L(0).pxPerMs, L(0).pxPerMm, L(0).blurPx, cells[0].prob],
        [L(1).pxPerMs, L(1).pxPerMm, L(1).blurPx, cells[1].prob],
        [L(2).pxPerMs, L(2).pxPerMm, L(2).blurPx, cells[2].prob],
        [cells[0].ch, cells[1].ch, cells[2].ch, lam],
        [cells[0].cw, cells[1].cw, cells[2].cw, (wx.angle * Math.PI) / 180],
        [...camWhite.map((v) => v * 0.55), wx.haze],
        [...camWhite.map((v) => v * 0.9), rainVeil(wx.rain)],
        [17, cells[0].boost, cells[1].boost, cells[2].boost],
      ), nxt);
      swap();
    }
    if (wx.drops > 0) {
      this.drawDrops(p, cam, cur, nxt);
      swap();
    }
    const o = p.optics;
    if (o.chromaLat !== 0) {
      this.pass('lateral', [cur], this.U([o.chromaLat * 1e-3, -o.chromaLat * 1e-3, 0, 0]), nxt);
      swap();
    }
    // lens geometry: intrinsics and distortion, before the blur (the remap map is rebuilt only when they change)
    if (!isIdentity(o)) {
      const key = JSON.stringify([o.model, o.fov, o.sceneFov, o.fit, o.ppx, o.ppy, o.k1, o.k2, o.k3, o.p1, o.p2]);
      if (key !== this.distKey || !this.distTex) {
        const map = buildDistortMap(o, this.w, this.h);
        if (!this.distTex) this.distTex = this.gpu.texture(this.w, this.h, map); else this.gpu.write(this.distTex, map);
        this.distKey = key;
      }
      this.pass('remap', [cur, this.distTex], this.U([0, 0, 0, 0]), nxt);
      swap();
    }
    // the PSF (with its Airy FFTs) only depends on the lens settings: rebuild it only when they change
    const key = JSON.stringify([o.defocus, o.sigma, o.chromaLong, o.diffraction, o.diffraction ? [o.fNumber, o.pixelUm] : 0]);
    if (key !== this.psfKey || !this.psf) {
      this.psf = makePsf(o, { camera: cam, diffraction: o.diffraction });
      this.psfKey = key;
      if (this.psfTex) this.gpu.destroy(this.psfTex);
      this.psfTex = this.psf.radius > 0 ? this.gpu.texture(this.psf.size, this.psf.size, this.psf.rgba) : null;
    }
    if (this.psf.radius > 0 && this.psfTex) {
      this.pass('psf', [cur, this.psfTex], this.U([this.psf.radius, 0, 0, 0]), nxt);
      swap();
    }
    if (o.field || o.vignette) {
      this.pass('field', [cur], this.U(
        [this.w / 2, this.h / 2, Math.hypot(this.w, this.h) / 2, o.vignette ? 1 : 0],
        [o.corner, o.astig, o.field ? 1 : 0, o.focalMm / (o.pixelUm * 1e-3)],
      ), nxt);
      swap();
    }
    // keep the scene result in its own texture so sensor/ISP changes do not redo optics;
    // at a lower resolution the sensor samples it with bigger (binned) or sparser (skipped) pixels
    const k = p.sensor.res;
    if (k > 1) this.pass('resample', [cur], this.U([k, p.sensor.readout === 'skipped' ? 1 : 0, 0, 0]), this.sceneOut);
    else this.pass('color', [cur], this.U([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]), this.sceneOut);
  }

  /**
   * Drops on the cover glass: height field -> refraction -> thin-lens defocus blur -> composite
   * with veiling glare. The drop table is seeded, so the same drops come back for every frame.
   */
  private drawDrops(p: Params, cam: Camera, cur: Tex, out: Tex): void {
    const wx = p.weather;
    const rnd = mulberry32(7);
    const d = new Float32Array(64 * 2 * 4);
    let n = 0;
    const add = (x: number, y: number, a: number, contact: number, elong: number, rot: number) => {
      if (n >= 64) return;
      d.set([x, y, a, contact], n * 4);
      d.set([elong, rot, rnd() * 6.283, 0], (64 + n) * 4);
      n++;
    };
    const want = Math.min(64, Math.round(wx.drops));
    for (let i = 0; i < want && n < 64; i++) {
      const x = rnd() * this.w, y = rnd() * this.h;
      const a = Math.max(3, (wx.dropSize / 100) * this.w * (0.45 + rnd()));
      const contact = wx.contact * (0.8 + 0.4 * rnd());
      add(x, y, a, contact, 1 + 0.35 * rnd(), rnd() * Math.PI);
      const kind = rnd();
      if (kind < 0.15) {
        // a trail left above a drop that slid down: long, thin, flatter
        const el = 3 + 2 * rnd();
        add(x, y - a * el * 0.55, a * 0.4, contact * 0.5, el, (rnd() - 0.5) * 0.3);
      } else if (kind < 0.4) {
        // two drops that have merged into one irregular blob
        const ang = rnd() * 6.283;
        add(x + Math.cos(ang) * a * 0.9, y + Math.sin(ang) * a * 0.9, a * (0.6 + 0.3 * rnd()), contact, 1 + 0.3 * rnd(), rnd() * Math.PI);
      }
    }
    const rb = blurCirclePx(cam, cam.glassMm * 1e-3) / 2;
    const k = rb >= 8 ? 4 : 1;
    const lw = Math.ceil(this.w / k), lh = Math.ceil(this.h / k);
    if (!this.dropTex) this.dropTex = this.gpu.texture(64, 2);
    if (!this.dropField) { this.dropField = this.gpu.texture(this.w, this.h); this.dropPre = this.gpu.texture(this.w, this.h); }
    if (!this.dropLow || this.dropLow.w !== lw || this.dropLow.h !== lh) {
      if (this.dropLow) this.gpu.destroy(this.dropLow);
      this.dropLow = this.gpu.texture(lw, lh);
    }
    this.gpu.write(this.dropTex, d);
    this.pass('dropfield', [cur, this.dropTex], this.U([n, 0, 0, 0]), this.dropField);
    this.pass('droprefract', [cur, this.dropField], this.U([cam.focalMm / (cam.pixelUm * 1e-3), N_WATER, 1, 0.2]), this.dropPre!);
    this.pass('dropblur', [this.dropPre!], this.U([k, rb, 128, 0]), this.dropLow);
    this.pass('dropcomp', [cur, this.dropLow], this.U([k, wx.glare ? 0.25 : 0, 0, 0]), out);
    this.dropBlur = rb;
  }

  private renderSensor(p: Params): void {
    // photons: scene light x exposure time; gain only scales electrons to DN (see math.ts sensorPixel)
    const m = readoutSensor(sensorModel(p.sensor), p.sensor.res, p.sensor.readout);
    const levels = Math.pow(2, m.bits) - 1;
    const eScale = m.light * (m.exposureMs / T_REF_MS) * SIGNAL_REF;
    this.pass('sensor', [this.sceneOut], this.U(
      [eScale, m.gain / m.fullWell, inputReadNoise(m), m.blackLevel], [levels, this.seed, m.shot ? 1 : 0, m.read ? 1 : 0],
      [m.fullWell, 0, 0, 0],
    ), this.raw);
  }

  private renderIsp(p: Params): void {
    const i = p.isp;
    const s = p.sensor;
    const black = s.blackLevel / 1023;
    const mode = i.demosaic === 'none' ? 0 : i.demosaic === 'bilinear' ? 1 : 2;
    const wb = wbGains(p);
    // black level and white balance are applied to the raw mosaic, then demosaic;
    // samples are clipped to the white point min(wb) so blown highlights stay neutral
    const white = Math.min(wb[0], wb[1], wb[2]);
    this.pass('demosaic', [this.raw], this.U([mode, i.black ? 1 : 0, black, 0], [wb[0], wb[1], wb[2], white]), this.sa);
    let cur = this.sa, nxt = this.sb;
    const swap = () => { const t = cur; cur = nxt; nxt = t; };
    const dg = digitalGain(p);
    const m: Mat3 = i.ccm ? ccmWithStrength(CAM_TO_SRGB, i.ccmStrength) : IDENTITY3;
    this.pass('color', [cur], this.U([m[0], m[1], m[2], 0], [m[3], m[4], m[5], 0], [m[6], m[7], m[8], 0], [1, 1, 1, dg]), nxt);
    swap();
    if (i.denoise && i.denoiseStrength > 0) {
      this.pass('denoise', [cur], this.U([1.6, i.denoiseRange, i.denoiseStrength, 3]), nxt);
      swap();
    }
    // gamma exponent g: the sRGB curve is close to x^0.45, so raising it to g / 0.45 gives about x^g
    this.pass('tone', [cur], this.U([i.tone ? 1 : 0, i.gamma ? 1 : 0, i.contrast, i.saturation], [i.gammaExp / 0.45, 0, 0, 0]), nxt);
    swap();
    const o = p.optics;
    const rectify = i.undistort !== 'off' && !isIdentity(o);
    const last = rectify ? nxt : this.out;
    if (i.sharpen && i.sharpenAmount > 0) {
      this.pass('sharpen', [cur], this.U([i.sharpenAmount, i.sharpenRadius, 0.002, 0]), last);
    } else {
      this.pass('color', [cur], this.U([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]), last);
    }
    if (rectify) {
      // undistortion: resample the processed image onto a pinhole camera (crop: no black border; full: all pixels)
      const key = JSON.stringify([i.undistort, o.model, o.fov, o.sceneFov, o.fit, o.ppx, o.ppy, o.k1, o.k2, o.k3, o.p1, o.p2]);
      if (key !== this.rectKey || !this.rectTex) {
        const map = buildRectifyMap(o, i.undistort as 'crop' | 'full', this.outW, this.outH);
        if (!this.rectTex) this.rectTex = this.gpu.texture(this.outW, this.outH, map); else this.gpu.write(this.rectTex, map);
        this.rectKey = key;
      }
      this.pass('remap', [last, this.rectTex], this.U([0, 0, 0, 0]), this.out);
    }
  }

  /**
   * GPU self-test of the colour path: unprocess then the forward ISP colour
   * stages, skipping sensor and demosaic. Returns max and mean abs error vs the source.
   */
  async colorRoundTrip(): Promise<{ max: number; mean: number }> {
    const inv = mat3Inverse(CAM_TO_SRGB), wb = AS_SHOT_WB, m = CAM_TO_SRGB;
    this.pass('unprocess', [this.src], this.U(
      [inv[0], inv[1], inv[2], 0], [inv[3], inv[4], inv[5], 0], [inv[6], inv[7], inv[8], 0], [1 / wb[0], 1 / wb[1], 1 / wb[2], 1],
    ), this.a);
    this.pass('color', [this.a], this.U([m[0], m[1], m[2], 0], [m[3], m[4], m[5], 0], [m[6], m[7], m[8], 0], [wb[0], wb[1], wb[2], 1]), this.b);
    this.pass('tone', [this.b], this.U([1, 1, 1, 1]), this.a);
    const [out, src] = await Promise.all([this.gpu.read(this.a), this.gpu.read(this.src)]);
    let max = 0, sum = 0, n = 0;
    for (let i = 0; i < out.length; i++) {
      if (i % 4 === 3) continue;
      const e = Math.abs(out[i] - src[i]);
      max = Math.max(max, e); sum += e; n++;
    }
    this.invalidate('scene');
    return { max, mean: sum / n };
  }

  /** Read back the final display image (sRGB, 0..1, RGBA). */
  readOutput(): Promise<Float32Array> { return this.gpu.read(this.out); }
  readRaw(): Promise<Float32Array> { return this.gpu.read(this.raw); }
  readScene(): Promise<Float32Array> { return this.gpu.read(this.sceneOut); }
  /** The defocused drop image (premultiplied RGB, coverage in alpha) at 1/k resolution; null without drops. */
  async readDrops(): Promise<{ data: Float32Array; w: number; h: number; k: number; blur: number } | null> {
    if (!this.dropLow) return null;
    return { data: await this.gpu.read(this.dropLow), w: this.dropLow.w, h: this.dropLow.h, k: this.w / this.dropLow.w, blur: this.dropBlur };
  }
}

