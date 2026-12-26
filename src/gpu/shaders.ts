// Every pipeline stage is a full-screen fragment pass. Each pass has a GLSL ES 3.0
// body (WebGL2) and a WGSL body (WebGPU) that implement the same maths as
// src/pipeline/math.ts. A body defines `run(p)` returning the output texel for
// integer pixel p. Inputs: textures T0..T2 (rgba32f, unfiltered) and 8 vec4 uniforms U.

export const PASS_NAMES = [
  'unprocess', 'rain', 'lateral', 'psf', 'drops', 'sensor', 'demosaic', 'color', 'denoise', 'tone', 'sharpen', 'present',
] as const;
export type PassName = (typeof PASS_NAMES)[number];

// ---------------- GLSL ----------------

export const GLSL_VS = `#version 300 es
void main() {
  vec2 v = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(v * 2.0 - 1.0, 0.0, 1.0);
}`;

const GLSL_PRELUDE = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D T0;
uniform sampler2D T1;
uniform sampler2D T2;
uniform vec4 U[8];
out vec4 fragOut;
vec4 L0(ivec2 p) { ivec2 s = textureSize(T0, 0); return texelFetch(T0, clamp(p, ivec2(0), s - 1), 0); }
vec4 L1(ivec2 p) { ivec2 s = textureSize(T1, 0); return texelFetch(T1, clamp(p, ivec2(0), s - 1), 0); }
vec4 L2(ivec2 p) { ivec2 s = textureSize(T2, 0); return texelFetch(T2, clamp(p, ivec2(0), s - 1), 0); }
vec2 S0() { return vec2(textureSize(T0, 0)); }
vec4 B0(vec2 q) {
  vec2 f = q - 0.5; ivec2 i = ivec2(floor(f)); vec2 t = f - floor(f);
  return mix(mix(L0(i), L0(i + ivec2(1, 0)), t.x), mix(L0(i + ivec2(0, 1)), L0(i + ivec2(1, 1)), t.x), t.y);
}
uvec3 pcg3d(uvec3 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}
`;

const GLSL_MAIN = `
void main() { fragOut = run(ivec2(gl_FragCoord.xy)); }
`;

const GLSL: Record<PassName, string> = {
  unprocess: `
float s2l(float v) { return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4); }
float itone(float y) { float c = clamp(y, 0.0, 1.0); return 0.5 - sin(asin(1.0 - 2.0 * c) / 3.0); }
vec4 run(ivec2 p) {
  vec3 c = L0(p).rgb;
  vec3 l = vec3(s2l(c.r), s2l(c.g), s2l(c.b));
  if (U[3].w > 0.5) l = vec3(itone(l.r), itone(l.g), itone(l.b));
  vec3 cam = vec3(dot(U[0].xyz, l), dot(U[1].xyz, l), dot(U[2].xyz, l)) * U[3].xyz;
  return vec4(cam, 1.0);
}`,
  rain: `
vec4 run(ivec2 p) {
  vec3 c = L0(p).rgb;
  float I = U[0].x;
  vec2 q = vec2(p) + 0.5;
  float a = U[0].y;
  vec2 r = vec2(cos(a) * q.x - sin(a) * q.y, sin(a) * q.x + cos(a) * q.y);
  float acc = 0.0;
  for (int l = 0; l < 3; l++) {
    float sc = 1.0 + float(l) * 0.7;
    vec2 cell = vec2(7.0, U[1].x) * sc;
    vec2 g = r / cell;
    ivec2 gi = ivec2(floor(g));
    vec2 f = g - floor(g);
    uvec3 h = pcg3d(uvec3(uvec2(gi + 100000), uint(U[0].z) + uint(l) * 7919u));
    float pres = float(h.x & 1023u) / 1023.0;
    if (pres > I * 0.45) continue;
    float x0 = 0.2 + 0.6 * float(h.y & 1023u) / 1023.0;
    float y0 = float(h.z & 1023u) / 1023.0;
    float dx = abs(f.x - x0) * cell.x;
    float wd = U[1].y * sc * 0.5;
    float along = fract(f.y - y0);
    float m = (1.0 - smoothstep(0.0, wd, dx)) * step(along, 0.6) * sin(3.14159265 * along / 0.6);
    acc += m * (0.5 + 0.5 * float((h.x >> 10u) & 255u) / 255.0) / sc;
  }
  float haze = U[0].w;
  c = mix(c, U[2].xyz * U[2].w, haze) + U[2].xyz * acc * U[1].z;
  return vec4(c, 1.0);
}`,
  lateral: `
vec4 run(ivec2 p) {
  vec2 q = vec2(p) + 0.5;
  vec2 c = S0() * 0.5;
  float r = B0(c + (q - c) / (1.0 + U[0].x)).r;
  float b = B0(c + (q - c) / (1.0 + U[0].y)).b;
  return vec4(r, L0(p).g, b, 1.0);
}`,
  psf: `
vec4 run(ivec2 p) {
  int R = int(U[0].x);
  vec3 acc = vec3(0.0);
  for (int dy = -R; dy <= R; dy++)
    for (int dx = -R; dx <= R; dx++) {
      vec3 w = texelFetch(T1, ivec2(dx + R, dy + R), 0).rgb;
      acc += w * L0(p - ivec2(dx, dy)).rgb;
    }
  return vec4(acc, 1.0);
}`,
  drops: `
vec4 run(ivec2 p) {
  vec3 c = L0(p).rgb;
  int N = int(U[0].x);
  vec2 q = vec2(p) + 0.5;
  for (int i = 0; i < N; i++) {
    vec4 d = texelFetch(T1, ivec2(i, 0), 0);
    vec2 v = q - d.xy;
    float rr = length(v) / d.z;
    if (rr < 1.0) {
      vec2 src = d.xy - v * U[0].y;
      vec3 s = vec3(0.0);
      float bl = d.z * 0.15;
      for (int k = 0; k < 8; k++) {
        float an = float(k) * 0.78539816;
        s += B0(src + bl * vec2(cos(an), sin(an))).rgb;
      }
      s /= 8.0;
      float edge = smoothstep(0.7, 1.0, rr);
      vec3 dc = mix(s * 1.08, s * 0.3, edge * 0.85);
      float al = d.w * (1.0 - smoothstep(0.9, 1.0, rr));
      c = mix(c, dc, al);
    }
  }
  return vec4(c, 1.0);
}`,
  sensor: `
vec4 run(ivec2 p) {
  vec3 c = L0(p).rgb;
  int xo = p.x & 1; int yo = p.y & 1;
  float v = yo == 0 ? (xo == 0 ? c.r : c.g) : (xo == 0 ? c.g : c.b);
  float e = max(v, 0.0) * U[0].x;
  uvec3 h = pcg3d(uvec3(uvec2(p), uint(U[1].y)));
  float u1 = (float(h.x) + 1.0) / 4294967297.0;
  float u2 = float(h.y) / 4294967296.0;
  float rad = sqrt(-2.0 * log(u1));
  float n1 = rad * cos(6.28318531 * u2);
  float n2 = rad * sin(6.28318531 * u2);
  // read noise is input-referred (pre- and post-gain parts combined); the pixel saturates at the full well
  float ne = min(e + U[1].z * sqrt(e) * n1 + U[1].w * U[0].z * n2, U[2].x);
  float dn = clamp(ne * U[0].y * (1.0 - U[0].w) + U[0].w, 0.0, 1.0);
  dn = floor(dn * U[1].x + 0.5) / U[1].x;
  return vec4(dn, dn, dn, 1.0);
}`,
  demosaic: `
float P(ivec2 q) {
  ivec2 s = textureSize(T0, 0);
  q = abs(q);
  q = min(q, 2 * (s - 1) - q);
  float r = texelFetch(T0, q, 0).r;
  float b = U[0].y > 0.5 ? (r - U[0].z) / (1.0 - U[0].z) : r;
  // white balance gains on the raw, per CFA colour, before demosaicking (as in a real ISP)
  int c = (q.y & 1) == 0 ? ((q.x & 1) == 0 ? 0 : 1) : ((q.x & 1) == 0 ? 1 : 2);
  // clip to the white point after WB: clipped green x gain would otherwise leave R/B above G (magenta)
  return min(b * U[1][c], U[1].w);
}
vec4 run(ivec2 p) {
  int x = p.x; int y = p.y;
  int ch = (y & 1) == 0 ? ((x & 1) == 0 ? 0 : 1) : ((x & 1) == 0 ? 1 : 2);
  float v = P(p);
  int m = int(U[0].x);
  if (m == 0) {
    return vec4(ch == 0 ? v : 0.0, ch == 1 ? v : 0.0, ch == 2 ? v : 0.0, 1.0);
  }
  float crs = P(ivec2(x - 1, y)) + P(ivec2(x + 1, y)) + P(ivec2(x, y - 1)) + P(ivec2(x, y + 1));
  float diag = P(ivec2(x - 1, y - 1)) + P(ivec2(x + 1, y - 1)) + P(ivec2(x - 1, y + 1)) + P(ivec2(x + 1, y + 1));
  float hor = P(ivec2(x - 1, y)) + P(ivec2(x + 1, y));
  float ver = P(ivec2(x, y - 1)) + P(ivec2(x, y + 1));
  float gRB, rbBR, hG, vG;
  if (m == 1) {
    gRB = crs / 4.0; rbBR = diag / 4.0; hG = hor / 2.0; vG = ver / 2.0;
  } else {
    float ax = P(ivec2(x - 2, y)) + P(ivec2(x + 2, y));
    float ay = P(ivec2(x, y - 2)) + P(ivec2(x, y + 2));
    gRB = (4.0 * v + 2.0 * crs - ax - ay) / 8.0;
    rbBR = (6.0 * v + 2.0 * diag - 1.5 * (ax + ay)) / 8.0;
    hG = (5.0 * v + 4.0 * hor - diag - ax + 0.5 * ay) / 8.0;
    vG = (5.0 * v + 4.0 * ver - diag - ay + 0.5 * ax) / 8.0;
  }
  vec3 o;
  if (ch == 0) o = vec3(v, gRB, rbBR);
  else if (ch == 2) o = vec3(rbBR, gRB, v);
  else if ((y & 1) == 0) o = vec3(hG, v, vG);
  else o = vec3(vG, v, hG);
  return vec4(min(o, vec3(U[1].w)), 1.0);
}`,
  color: `
vec4 run(ivec2 p) {
  vec3 c = L0(p).rgb * U[3].xyz * U[3].w;
  return vec4(dot(U[0].xyz, c), dot(U[1].xyz, c), dot(U[2].xyz, c), 1.0);
}`,
  denoise: `
vec4 run(ivec2 p) {
  vec3 c0 = L0(p).rgb;
  vec3 g0 = pow(max(c0, 0.0), vec3(0.4545));
  int R = int(U[0].w);
  float ss = U[0].x; float sr = U[0].y;
  vec3 acc = vec3(0.0); float ws = 0.0;
  vec3 gs = vec3(0.0); float wg = 0.0;
  for (int dy = -R; dy <= R; dy++)
    for (int dx = -R; dx <= R; dx++) {
      vec3 c = L0(p + ivec2(dx, dy)).rgb;
      vec3 d = pow(max(c, 0.0), vec3(0.4545)) - g0;
      float sp = exp(-float(dx * dx + dy * dy) / (2.0 * ss * ss));
      float w = sp * exp(-dot(d, d) / (2.0 * sr * sr));
      acc += w * c; ws += w;
      gs += sp * c; wg += sp;
    }
  // luma: edge-preserving bilateral; chroma: plain Gaussian, as ISPs denoise colour harder than luma
  vec3 Lw = vec3(0.2126, 0.7152, 0.0722);
  vec3 b = mix(c0, acc / ws, U[0].z);
  vec3 g = gs / wg;
  vec3 chroma = mix(c0 - dot(c0, Lw), g - dot(g, Lw), U[0].z);
  return vec4(dot(b, Lw) + chroma, 1.0);
}`,
  tone: `
float l2s(float v) { v = clamp(v, 0.0, 1.0); return v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1.0 / 2.4) - 0.055; }
float tn(float x) { float c = clamp(x, 0.0, 1.0); return c * c * (3.0 - 2.0 * c); }
vec4 run(ivec2 p) {
  vec3 c = max(L0(p).rgb, 0.0);
  float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = max(mix(vec3(y), c, U[0].w), 0.0);
  if (U[0].x > 0.5) c = vec3(tn(c.r), tn(c.g), tn(c.b));
  if (U[0].y > 0.5) c = vec3(l2s(c.r), l2s(c.g), l2s(c.b));
  c = clamp((c - 0.5) * U[0].z + 0.5, 0.0, 1.0);
  return vec4(c, 1.0);
}`,
  sharpen: `
vec4 run(ivec2 p) {
  vec3 c = L0(p).rgb;
  float s = U[0].y;
  int R = int(ceil(2.0 * s));
  vec3 b = vec3(0.0); float ws = 0.0;
  for (int dy = -R; dy <= R; dy++)
    for (int dx = -R; dx <= R; dx++) {
      float w = exp(-float(dx * dx + dy * dy) / (2.0 * s * s));
      b += w * L0(p + ivec2(dx, dy)).rgb; ws += w;
    }
  b /= ws;
  float yd = dot(c - b, vec3(0.299, 0.587, 0.114));
  float m = abs(yd) > U[0].z ? 1.0 : 0.0;
  return vec4(clamp(c + U[0].x * yd * m, 0.0, 1.0), 1.0);
}`,
  present: `
vec4 run(ivec2 p) {
  vec2 s = S0();
  ivec2 q = U[0].x > 0.5 ? ivec2(p.x, int(s.y) - 1 - p.y) : p;
  vec3 c = (float(q.x) + 0.5) < U[0].y * s.x ? L1(q).rgb : L0(q).rgb;
  if (abs(float(q.x) + 0.5 - U[0].y * s.x) < 1.0) c = vec3(1.0);
  return vec4(clamp(c, 0.0, 1.0), 1.0);
}`,
};

export function glslFragment(name: PassName): string {
  return GLSL_PRELUDE + GLSL[name] + GLSL_MAIN;
}

// ---------------- WGSL ----------------

const WGSL_PRELUDE = `
@group(0) @binding(0) var<uniform> U: array<vec4f, 8>;
@group(0) @binding(1) var T0: texture_2d<f32>;
@group(0) @binding(2) var T1: texture_2d<f32>;
@group(0) @binding(3) var T2: texture_2d<f32>;
fn L0(p: vec2i) -> vec4f { let s = vec2i(textureDimensions(T0)); return textureLoad(T0, clamp(p, vec2i(0), s - 1), 0); }
fn L1(p: vec2i) -> vec4f { let s = vec2i(textureDimensions(T1)); return textureLoad(T1, clamp(p, vec2i(0), s - 1), 0); }
fn L2(p: vec2i) -> vec4f { let s = vec2i(textureDimensions(T2)); return textureLoad(T2, clamp(p, vec2i(0), s - 1), 0); }
fn S0() -> vec2f { return vec2f(textureDimensions(T0)); }
fn B0(q: vec2f) -> vec4f {
  let f = q - 0.5; let i = vec2i(floor(f)); let t = f - floor(f);
  return mix(mix(L0(i), L0(i + vec2i(1, 0)), t.x), mix(L0(i + vec2i(0, 1)), L0(i + vec2i(1, 1)), t.x), t.y);
}
fn pcg3d(a: vec3u) -> vec3u {
  var v = a * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let v = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(v * 2.0 - 1.0, 0.0, 1.0);
}
`;

const WGSL_MAIN = `
@fragment fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f { return run(vec2i(fc.xy)); }
`;

const WGSL: Record<PassName, string> = {
  unprocess: `
fn s2l(v: f32) -> f32 { return select(pow((v + 0.055) / 1.055, 2.4), v / 12.92, v <= 0.04045); }
fn itone(y: f32) -> f32 { let c = clamp(y, 0.0, 1.0); return 0.5 - sin(asin(1.0 - 2.0 * c) / 3.0); }
fn run(p: vec2i) -> vec4f {
  let c = L0(p).rgb;
  var l = vec3f(s2l(c.r), s2l(c.g), s2l(c.b));
  if (U[3].w > 0.5) { l = vec3f(itone(l.r), itone(l.g), itone(l.b)); }
  let cam = vec3f(dot(U[0].xyz, l), dot(U[1].xyz, l), dot(U[2].xyz, l)) * U[3].xyz;
  return vec4f(cam, 1.0);
}`,
  rain: `
fn run(p: vec2i) -> vec4f {
  var c = L0(p).rgb;
  let I = U[0].x;
  let q = vec2f(p) + 0.5;
  let a = U[0].y;
  let r = vec2f(cos(a) * q.x - sin(a) * q.y, sin(a) * q.x + cos(a) * q.y);
  var acc = 0.0;
  for (var l = 0; l < 3; l++) {
    let sc = 1.0 + f32(l) * 0.7;
    let cell = vec2f(7.0, U[1].x) * sc;
    let g = r / cell;
    let gi = vec2i(floor(g));
    let f = g - floor(g);
    let h = pcg3d(vec3u(vec2u(gi + 100000), u32(U[0].z) + u32(l) * 7919u));
    let pres = f32(h.x & 1023u) / 1023.0;
    if (pres > I * 0.45) { continue; }
    let x0 = 0.2 + 0.6 * f32(h.y & 1023u) / 1023.0;
    let y0 = f32(h.z & 1023u) / 1023.0;
    let dx = abs(f.x - x0) * cell.x;
    let wd = U[1].y * sc * 0.5;
    let along = fract(f.y - y0);
    let m = (1.0 - smoothstep(0.0, wd, dx)) * step(along, 0.6) * sin(3.14159265 * along / 0.6);
    acc += m * (0.5 + 0.5 * f32((h.x >> 10u) & 255u) / 255.0) / sc;
  }
  let haze = U[0].w;
  c = mix(c, U[2].xyz * U[2].w, haze) + U[2].xyz * acc * U[1].z;
  return vec4f(c, 1.0);
}`,
  lateral: `
fn run(p: vec2i) -> vec4f {
  let q = vec2f(p) + 0.5;
  let c = S0() * 0.5;
  let r = B0(c + (q - c) / (1.0 + U[0].x)).r;
  let b = B0(c + (q - c) / (1.0 + U[0].y)).b;
  return vec4f(r, L0(p).g, b, 1.0);
}`,
  psf: `
fn run(p: vec2i) -> vec4f {
  let R = i32(U[0].x);
  var acc = vec3f(0.0);
  for (var dy = -R; dy <= R; dy++) {
    for (var dx = -R; dx <= R; dx++) {
      let w = textureLoad(T1, vec2i(dx + R, dy + R), 0).rgb;
      acc += w * L0(p - vec2i(dx, dy)).rgb;
    }
  }
  return vec4f(acc, 1.0);
}`,
  drops: `
fn run(p: vec2i) -> vec4f {
  var c = L0(p).rgb;
  let N = i32(U[0].x);
  let q = vec2f(p) + 0.5;
  for (var i = 0; i < N; i++) {
    let d = textureLoad(T1, vec2i(i, 0), 0);
    let v = q - d.xy;
    let rr = length(v) / d.z;
    if (rr < 1.0) {
      let src = d.xy - v * U[0].y;
      var s = vec3f(0.0);
      let bl = d.z * 0.15;
      for (var k = 0; k < 8; k++) {
        let an = f32(k) * 0.78539816;
        s += B0(src + bl * vec2f(cos(an), sin(an))).rgb;
      }
      s /= 8.0;
      let edge = smoothstep(0.7, 1.0, rr);
      let dc = mix(s * 1.08, s * 0.3, edge * 0.85);
      let al = d.w * (1.0 - smoothstep(0.9, 1.0, rr));
      c = mix(c, dc, al);
    }
  }
  return vec4f(c, 1.0);
}`,
  sensor: `
fn run(p: vec2i) -> vec4f {
  let c = L0(p).rgb;
  let xo = p.x & 1; let yo = p.y & 1;
  let v = select(select(c.b, c.g, xo == 0), select(c.g, c.r, xo == 0), yo == 0);
  let e = max(v, 0.0) * U[0].x;
  let h = pcg3d(vec3u(vec2u(p), u32(U[1].y)));
  let u1 = (f32(h.x) + 1.0) / 4294967297.0;
  let u2 = f32(h.y) / 4294967296.0;
  let rad = sqrt(-2.0 * log(u1));
  let n1 = rad * cos(6.28318531 * u2);
  let n2 = rad * sin(6.28318531 * u2);
  let ne = min(e + U[1].z * sqrt(e) * n1 + U[1].w * U[0].z * n2, U[2].x);
  var dn = clamp(ne * U[0].y * (1.0 - U[0].w) + U[0].w, 0.0, 1.0);
  dn = floor(dn * U[1].x + 0.5) / U[1].x;
  return vec4f(dn, dn, dn, 1.0);
}`,
  demosaic: `
fn P(a: vec2i) -> f32 {
  let s = vec2i(textureDimensions(T0));
  var q = abs(a);
  q = min(q, 2 * (s - 1) - q);
  let r = textureLoad(T0, q, 0).r;
  let b = select(r, (r - U[0].z) / (1.0 - U[0].z), U[0].y > 0.5);
  let c = select(select(2, 1, (q.x & 1) == 0), select(1, 0, (q.x & 1) == 0), (q.y & 1) == 0);
  // clip to the white point after WB: clipped green x gain would otherwise leave R/B above G (magenta)
  return min(b * U[1][c], U[1].w);
}
fn run(p: vec2i) -> vec4f {
  let x = p.x; let y = p.y;
  let ch = select(select(2, 1, (x & 1) == 0), select(1, 0, (x & 1) == 0), (y & 1) == 0);
  let v = P(p);
  let m = i32(U[0].x);
  if (m == 0) {
    return vec4f(select(0.0, v, ch == 0), select(0.0, v, ch == 1), select(0.0, v, ch == 2), 1.0);
  }
  let crs = P(vec2i(x - 1, y)) + P(vec2i(x + 1, y)) + P(vec2i(x, y - 1)) + P(vec2i(x, y + 1));
  let diag = P(vec2i(x - 1, y - 1)) + P(vec2i(x + 1, y - 1)) + P(vec2i(x - 1, y + 1)) + P(vec2i(x + 1, y + 1));
  let hor = P(vec2i(x - 1, y)) + P(vec2i(x + 1, y));
  let ver = P(vec2i(x, y - 1)) + P(vec2i(x, y + 1));
  var gRB: f32; var rbBR: f32; var hG: f32; var vG: f32;
  if (m == 1) {
    gRB = crs / 4.0; rbBR = diag / 4.0; hG = hor / 2.0; vG = ver / 2.0;
  } else {
    let ax = P(vec2i(x - 2, y)) + P(vec2i(x + 2, y));
    let ay = P(vec2i(x, y - 2)) + P(vec2i(x, y + 2));
    gRB = (4.0 * v + 2.0 * crs - ax - ay) / 8.0;
    rbBR = (6.0 * v + 2.0 * diag - 1.5 * (ax + ay)) / 8.0;
    hG = (5.0 * v + 4.0 * hor - diag - ax + 0.5 * ay) / 8.0;
    vG = (5.0 * v + 4.0 * ver - diag - ay + 0.5 * ax) / 8.0;
  }
  var o: vec3f;
  if (ch == 0) { o = vec3f(v, gRB, rbBR); }
  else if (ch == 2) { o = vec3f(rbBR, gRB, v); }
  else if ((y & 1) == 0) { o = vec3f(hG, v, vG); }
  else { o = vec3f(vG, v, hG); }
  return vec4f(min(o, vec3f(U[1].w)), 1.0);
}`,
  color: `
fn run(p: vec2i) -> vec4f {
  let c = L0(p).rgb * U[3].xyz * U[3].w;
  return vec4f(dot(U[0].xyz, c), dot(U[1].xyz, c), dot(U[2].xyz, c), 1.0);
}`,
  denoise: `
fn run(p: vec2i) -> vec4f {
  let c0 = L0(p).rgb;
  let g0 = pow(max(c0, vec3f(0.0)), vec3f(0.4545));
  let R = i32(U[0].w);
  let ss = U[0].x; let sr = U[0].y;
  var acc = vec3f(0.0); var ws = 0.0;
  var gs = vec3f(0.0); var wg = 0.0;
  for (var dy = -R; dy <= R; dy++) {
    for (var dx = -R; dx <= R; dx++) {
      let c = L0(p + vec2i(dx, dy)).rgb;
      let d = pow(max(c, vec3f(0.0)), vec3f(0.4545)) - g0;
      let sp = exp(-f32(dx * dx + dy * dy) / (2.0 * ss * ss));
      let w = sp * exp(-dot(d, d) / (2.0 * sr * sr));
      acc += w * c; ws += w;
      gs += sp * c; wg += sp;
    }
  }
  let Lw = vec3f(0.2126, 0.7152, 0.0722);
  let b = mix(c0, acc / ws, U[0].z);
  let g = gs / wg;
  let chroma = mix(c0 - dot(c0, Lw), g - dot(g, Lw), U[0].z);
  return vec4f(dot(b, Lw) + chroma, 1.0);
}`,
  tone: `
fn l2s(a: f32) -> f32 { let v = clamp(a, 0.0, 1.0); return select(1.055 * pow(v, 1.0 / 2.4) - 0.055, v * 12.92, v <= 0.0031308); }
fn tn(x: f32) -> f32 { let c = clamp(x, 0.0, 1.0); return c * c * (3.0 - 2.0 * c); }
fn run(p: vec2i) -> vec4f {
  var c = max(L0(p).rgb, vec3f(0.0));
  let y = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  c = max(mix(vec3f(y), c, U[0].w), vec3f(0.0));
  if (U[0].x > 0.5) { c = vec3f(tn(c.r), tn(c.g), tn(c.b)); }
  if (U[0].y > 0.5) { c = vec3f(l2s(c.r), l2s(c.g), l2s(c.b)); }
  c = clamp((c - 0.5) * U[0].z + 0.5, vec3f(0.0), vec3f(1.0));
  return vec4f(c, 1.0);
}`,
  sharpen: `
fn run(p: vec2i) -> vec4f {
  let c = L0(p).rgb;
  let s = U[0].y;
  let R = i32(ceil(2.0 * s));
  var b = vec3f(0.0); var ws = 0.0;
  for (var dy = -R; dy <= R; dy++) {
    for (var dx = -R; dx <= R; dx++) {
      let w = exp(-f32(dx * dx + dy * dy) / (2.0 * s * s));
      b += w * L0(p + vec2i(dx, dy)).rgb; ws += w;
    }
  }
  b /= ws;
  let yd = dot(c - b, vec3f(0.299, 0.587, 0.114));
  let m = select(0.0, 1.0, abs(yd) > U[0].z);
  return vec4f(clamp(c + U[0].x * yd * m, vec3f(0.0), vec3f(1.0)), 1.0);
}`,
  present: `
fn run(p: vec2i) -> vec4f {
  let s = S0();
  let q = select(p, vec2i(p.x, i32(s.y) - 1 - p.y), U[0].x > 0.5);
  var c = select(L0(q).rgb, L1(q).rgb, (f32(q.x) + 0.5) < U[0].y * s.x);
  if (abs(f32(q.x) + 0.5 - U[0].y * s.x) < 1.0) { c = vec3f(1.0); }
  return vec4f(clamp(c, vec3f(0.0), vec3f(1.0)), 1.0);
}`,
};

export function wgslModule(name: PassName): string {
  return WGSL_PRELUDE + WGSL[name] + WGSL_MAIN;
}
