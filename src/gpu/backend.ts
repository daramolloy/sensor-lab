// Two GPU backends with one small interface: WebGPU first, WebGL2 as fallback.
import { type PassName, PASS_NAMES, GLSL_VS, glslFragment, wgslModule } from './shaders';

export interface Tex {
  w: number;
  h: number;
}

export interface Gpu {
  kind: 'webgpu' | 'webgl2';
  canvas: HTMLCanvasElement;
  /** rgba32f texture, optionally initialised from interleaved RGBA float data. */
  texture(w: number, h: number, data?: Float32Array): Tex;
  write(t: Tex, data: Float32Array): void;
  destroy(t: Tex): void;
  run(pass: PassName, inputs: Tex[], u: Float32Array, out: Tex): void;
  /** Draw to the visible canvas (resized to the texture size). */
  present(inputs: Tex[], u: Float32Array): void;
  /** Wait for the GPU to finish all submitted work. */
  sync(): Promise<void>;
  read(t: Tex): Promise<Float32Array>;
  /** Resolves if the device is lost (WebGPU only). */
  lost: Promise<string>;
}

// ---------------- WebGL2 ----------------

interface GlTex extends Tex { tex: WebGLTexture; fbo: WebGLFramebuffer }

export function createWebGL2(canvas: HTMLCanvasElement): Gpu {
  const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true, antialias: false, premultipliedAlpha: false, alpha: false });
  if (!gl) throw new Error('WebGL2 is not available');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float is not available');
  const compile = (type: number, src: string) => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('shader: ' + gl.getShaderInfoLog(s));
    return s;
  };
  const vs = compile(gl.VERTEX_SHADER, GLSL_VS);
  const progs = new Map<PassName, { p: WebGLProgram; u: WebGLUniformLocation | null }>();
  for (const name of PASS_NAMES) {
    const p = gl.createProgram()!;
    gl.attachShader(p, vs);
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, glslFragment(name)));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(name + ': ' + gl.getProgramInfoLog(p));
    gl.useProgram(p);
    for (let i = 0; i < 3; i++) gl.uniform1i(gl.getUniformLocation(p, 'T' + i), i);
    progs.set(name, { p, u: gl.getUniformLocation(p, 'U') });
  }
  gl.bindVertexArray(gl.createVertexArray());
  gl.disable(gl.DITHER);

  const make = (w: number, h: number, data?: Float32Array): GlTex => {
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, w, h);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    if (data) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.FLOAT, data);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { w, h, tex, fbo };
  };
  const dummy = make(1, 1, new Float32Array(4));

  const draw = (pass: PassName, inputs: Tex[], u: Float32Array) => {
    const pr = progs.get(pass)!;
    gl.useProgram(pr.p);
    gl.uniform4fv(pr.u, u);
    for (let i = 0; i < 3; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, ((inputs[i] as GlTex) ?? dummy).tex);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };

  return {
    kind: 'webgl2',
    lost: new Promise<string>(() => undefined),
    canvas,
    texture: make,
    write(t, data) {
      gl.bindTexture(gl.TEXTURE_2D, (t as GlTex).tex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, t.w, t.h, gl.RGBA, gl.FLOAT, data);
    },
    destroy(t) {
      gl.deleteTexture((t as GlTex).tex);
      gl.deleteFramebuffer((t as GlTex).fbo);
    },
    run(pass, inputs, u, out) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, (out as GlTex).fbo);
      gl.viewport(0, 0, out.w, out.h);
      draw(pass, inputs, u);
    },
    present(inputs, u) {
      const t = inputs[0];
      if (canvas.width !== t.w || canvas.height !== t.h) { canvas.width = t.w; canvas.height = t.h; }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, t.w, t.h);
      const uu = Float32Array.from(u);
      uu[0] = 1; // flip y for the default framebuffer
      draw('present', inputs, uu);
    },
    async sync() {
      const px = new Uint8Array(4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    },
    async read(t) {
      const out = new Float32Array(t.w * t.h * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, (t as GlTex).fbo);
      gl.readPixels(0, 0, t.w, t.h, gl.RGBA, gl.FLOAT, out);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return out;
    },
  };
}

// ---------------- WebGPU ----------------

interface GpuTex extends Tex { t: GPUTexture; view: GPUTextureView }

export async function createWebGPU(canvas: HTMLCanvasElement): Promise<Gpu> {
  if (!('gpu' in navigator)) throw new Error('WebGPU is not available');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext('webgpu');
  if (!ctx) throw new Error('no webgpu canvas context');
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });
  let lost = false;
  device.lost.then((info) => { lost = true; console.warn('[sensor-lab] WebGPU device lost:', info.reason, info.message); });
  device.addEventListener('uncapturederror', (e) => console.error('[sensor-lab] WebGPU error:', (e as GPUUncapturedErrorEvent).error.message));

  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ...[1, 2, 3].map((b) => ({ binding: b, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' as const } })),
    ],
  });
  const plLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const pipes = new Map<PassName, GPURenderPipeline>();
  for (const name of PASS_NAMES) {
    const module = device.createShaderModule({ code: wgslModule(name) });
    pipes.set(name, device.createRenderPipeline({
      layout: plLayout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: name === 'present' ? format : 'rgba32float' }] },
      primitive: { topology: 'triangle-list' },
    }));
  }
  // one uniform buffer per pass invocation in flight; recycled after each submit
  const ubufs: GPUBuffer[] = [];
  let uidx = 0;
  const ubuf = () => {
    if (uidx >= ubufs.length) ubufs.push(device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    return ubufs[uidx++];
  };
  let encoder: GPUCommandEncoder | null = null;
  const enc = () => (encoder ??= device.createCommandEncoder());
  const flush = () => {
    if (encoder) { device.queue.submit([encoder.finish()]); encoder = null; }
    uidx = 0;
  };

  const make = (w: number, h: number, data?: Float32Array): GpuTex => {
    const t = device.createTexture({
      size: [w, h], format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
    });
    const tex: GpuTex = { w, h, t, view: t.createView() };
    if (data) { flush(); device.queue.writeTexture({ texture: t }, data, { bytesPerRow: w * 16 }, [w, h]); }
    return tex;
  };
  const dummy = make(1, 1, new Float32Array(4));

  const encodePass = (pass: PassName, inputs: Tex[], u: Float32Array, view: GPUTextureView) => {
    const b = ubuf();
    device.queue.writeBuffer(b, 0, u.buffer, u.byteOffset, 128);
    const bg = device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: b } },
        ...[0, 1, 2].map((i) => ({ binding: i + 1, resource: ((inputs[i] as GpuTex) ?? dummy).view })),
      ],
    });
    const rp = enc().beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    rp.setPipeline(pipes.get(pass)!);
    rp.setBindGroup(0, bg);
    rp.draw(3);
    rp.end();
  };

  return {
    kind: 'webgpu',
    lost: device.lost.then((i) => `${i.reason}: ${i.message}`),
    canvas,
    texture: make,
    write(t, data) {
      flush();
      device.queue.writeTexture({ texture: (t as GpuTex).t }, data, { bytesPerRow: t.w * 16 }, [t.w, t.h]);
    },
    destroy(t) { flush(); (t as GpuTex).t.destroy(); },
    run(pass, inputs, u, out) {
      // uniform writes are queued before the encoder is submitted, so each run needs its own buffer
      if (uidx >= 64) flush();
      encodePass(pass, inputs, u, (out as GpuTex).view);
    },
    present(inputs, u) {
      const t = inputs[0];
      if (canvas.width !== t.w || canvas.height !== t.h) { canvas.width = t.w; canvas.height = t.h; }
      const uu = Float32Array.from(u);
      uu[0] = 0;
      encodePass('present', inputs, uu, ctx.getCurrentTexture().createView());
      flush();
    },
    async sync() {
      flush();
      if (!lost) await device.queue.onSubmittedWorkDone();
    },
    async read(t) {
      flush();
      const bpr = Math.ceil((t.w * 16) / 256) * 256;
      const buf = device.createBuffer({ size: bpr * t.h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = device.createCommandEncoder();
      e.copyTextureToBuffer({ texture: (t as GpuTex).t }, { buffer: buf, bytesPerRow: bpr }, [t.w, t.h]);
      device.queue.submit([e.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Float32Array(buf.getMappedRange());
      const out = new Float32Array(t.w * t.h * 4);
      for (let y = 0; y < t.h; y++) out.set(src.subarray((y * bpr) / 4, (y * bpr) / 4 + t.w * 4), y * t.w * 4);
      buf.unmap();
      buf.destroy();
      return out;
    },
  };
}

export async function createGpu(canvas: HTMLCanvasElement, prefer: 'auto' | 'webgpu' | 'webgl2' = 'auto'): Promise<Gpu> {
  if (prefer !== 'webgl2') {
    try {
      return await createWebGPU(canvas);
    } catch (e) {
      if (prefer === 'webgpu') throw e;
      console.info('[sensor-lab] WebGPU unavailable, using WebGL2:', (e as Error).message);
      // a canvas keeps its first context type, so start the fallback on a fresh one
      const fresh = canvas.cloneNode(false) as HTMLCanvasElement;
      canvas.replaceWith(fresh);
      canvas = fresh;
    }
  }
  return createWebGL2(canvas);
}
