// Runs the simulated camera on the GPU: scene -> weather -> optics -> sensor -> ISP.
import type { Gpu, Tex } from '../gpu/backend';
import type { PassName } from '../gpu/shaders';
import {
  AS_SHOT_WB, CAM_TO_SRGB, IDENTITY3, type Mat3, SIGNAL_REF, T_REF_MS, ccmWithStrength, inputReadNoise, makePsf, mat3Inverse,
  mulberry32, type Psf,
} from './math';
import { type Params, digitalGain, sensorModel, wbGains } from './params';

export type Stage = 'scene' | 'sensor' | 'isp';

export interface StageTimes { total: number }

export class Pipeline {
  readonly w: number;
  readonly h: number;
  private src: Tex;
  private a: Tex; private b: Tex; private sceneOut: Tex; private raw: Tex; private out: Tex;
  private psfTex: Tex | null = null;
  private dropTex: Tex | null = null;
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
    this.a = t(); this.b = t(); this.sceneOut = t(); this.raw = t(); this.out = t();
  }

  dispose(): void {
    for (const t of [this.src, this.a, this.b, this.sceneOut, this.raw, this.out, this.psfTex, this.dropTex]) if (t) this.gpu.destroy(t);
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
    if (wx.rain > 0 || wx.haze > 0) {
      const len = this.h * 0.09;
      this.pass('rain', [cur], this.U(
        [wx.rain, (wx.angle * Math.PI) / 180, 17, wx.haze], [len, 1.2, 0.5, 0], [...camWhite, 0.55],
      ), nxt);
      swap();
    }
    const o = p.optics;
    if (o.chromaLat !== 0) {
      this.pass('lateral', [cur], this.U([o.chromaLat * 1e-3, -o.chromaLat * 1e-3, 0, 0]), nxt);
      swap();
    }
    this.psf = makePsf(o);
    if (this.psf.radius > 0) {
      if (this.psfTex) this.gpu.destroy(this.psfTex);
      this.psfTex = this.gpu.texture(this.psf.size, this.psf.size, this.psf.rgba);
      this.pass('psf', [cur, this.psfTex], this.U([this.psf.radius, 0, 0, 0]), nxt);
      swap();
    }
    if (wx.drops > 0) {
      const n = Math.min(64, Math.round(wx.drops));
      const rnd = mulberry32(7);
      const d = new Float32Array(64 * 4);
      for (let i = 0; i < n; i++) {
        d[i * 4] = rnd() * this.w;
        d[i * 4 + 1] = rnd() * this.h;
        d[i * 4 + 2] = Math.max(3, (wx.dropSize / 100) * this.w * (0.45 + rnd()));
        d[i * 4 + 3] = 0.75 + 0.25 * rnd();
      }
      if (!this.dropTex) this.dropTex = this.gpu.texture(64, 1);
      this.gpu.write(this.dropTex, d);
      this.pass('drops', [cur, this.dropTex], this.U([n, 0.45, 0, 0]), nxt);
      swap();
    }
    // keep the scene result in its own texture so sensor/ISP changes do not redo optics
    this.pass('color', [cur], this.U([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]), this.sceneOut);
  }

  private renderSensor(p: Params): void {
    // photons: scene light x exposure time; gain only scales electrons to DN (see math.ts sensorPixel)
    const m = sensorModel(p.sensor);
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
    this.pass('demosaic', [this.raw], this.U([mode, i.black ? 1 : 0, black, 0], [wb[0], wb[1], wb[2], white]), this.a);
    let cur = this.a, nxt = this.b;
    const swap = () => { const t = cur; cur = nxt; nxt = t; };
    const dg = digitalGain(p);
    const m: Mat3 = i.ccm ? ccmWithStrength(CAM_TO_SRGB, i.ccmStrength) : IDENTITY3;
    this.pass('color', [cur], this.U([m[0], m[1], m[2], 0], [m[3], m[4], m[5], 0], [m[6], m[7], m[8], 0], [1, 1, 1, dg]), nxt);
    swap();
    if (i.denoise && i.denoiseStrength > 0) {
      this.pass('denoise', [cur], this.U([1.6, i.denoiseRange, i.denoiseStrength, 3]), nxt);
      swap();
    }
    this.pass('tone', [cur], this.U([i.tone ? 1 : 0, i.gamma ? 1 : 0, i.contrast, i.saturation]), nxt);
    swap();
    if (i.sharpen && i.sharpenAmount > 0) {
      this.pass('sharpen', [cur], this.U([i.sharpenAmount, i.sharpenRadius, 0.002, 0]), this.out);
    } else {
      this.pass('color', [cur], this.U([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]), this.out);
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
}

