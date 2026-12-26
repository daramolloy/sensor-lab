// Shared ONNX Runtime Web loader for the detector (and the planned feature matchers).
// WebGPU execution provider when an adapter exists, WASM otherwise.
import type * as Ort from 'onnxruntime-web';

export type OrtBackend = 'webgpu' | 'wasm';

let runtime: Promise<typeof Ort> | null = null;
let runtimeKind: 'webgpu' | 'wasm' | null = null;

/** What was loaded, for the page's test hook. */
export const info: { bundle: 'jspi' | 'wasm' | null; threads: number; isolated: boolean } = {
  bundle: null, threads: 0, isolated: typeof self !== 'undefined' && !!self.crossOriginIsolated,
};

/**
 * JavaScript Promise Integration (WebAssembly.Suspending). ORT runs its WebGPU EP
 * either on JSPI (17.9 MB wasm) or on an Asyncify build (28.7 MB, over the 25 MiB
 * per-file limit of Cloudflare Pages), so the WebGPU EP is offered only with JSPI.
 */
export function hasJspi(): boolean {
  return typeof WebAssembly === 'object' && 'Suspending' in WebAssembly;
}

async function hasWebGpuAdapter(): Promise<boolean> {
  try {
    return hasJspi() && 'gpu' in navigator && !!(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

/** Load one runtime bundle per page; both models share it. */
function loadRuntime(kind: 'webgpu' | 'wasm'): Promise<typeof Ort> {
  // a WebGPU bundle can also run WASM sessions, so never load both
  if (runtime && (runtimeKind === kind || runtimeKind === 'webgpu')) return runtime;
  runtimeKind = kind;
  // The WebGPU (JSPI) build of the runtime is larger than the WASM-only one, so load it only when it can be used.
  runtime = (kind === 'webgpu' ? import('onnxruntime-web/jspi') : import('onnxruntime-web/wasm')).then((ort) => {
    // Threads need cross-origin isolation (COOP/COEP headers, see public/_headers); without it, one thread.
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    info.threads = ort.env.wasm.numThreads as number;
    info.bundle = kind === 'webgpu' ? 'jspi' : 'wasm';
    // ORT logs node placement notes (shape ops on CPU) as console errors; keep real errors only
    ort.env.logLevel = 'error';
    return ort as typeof Ort;
  });
  return runtime;
}

// The WebGPU EP refuses to create a session while another one is being created,
// so session creation is queued page-wide.
let creating: Promise<unknown> = Promise.resolve();

export function createSession(modelUrl: string, prefer: OrtBackend | 'auto' = 'auto') {
  const p = creating.then(() => createSessionNow(modelUrl, prefer));
  creating = p.catch(() => undefined);
  return p;
}

async function createSessionNow(modelUrl: string, prefer: OrtBackend | 'auto') {
  let order: OrtBackend[] = prefer === 'auto' ? ['webgpu', 'wasm'] : [prefer];
  if (order[0] === 'webgpu' && !(await hasWebGpuAdapter())) order = order.filter((x) => x !== 'webgpu');
  if (!order.length) throw new Error('no WebGPU adapter for ONNX Runtime');
  const ort = await loadRuntime(order[0]);
  let lastErr: unknown;
  for (const ep of order) {
    try {
      const session = await ort.InferenceSession.create(modelUrl, { executionProviders: [ep], graphOptimizationLevel: 'all', logSeverityLevel: 3 });
      return { ort, session, backend: ep };
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr;
}

/** Serialise calls: ORT sessions are not re-entrant. */
export function serial<A extends unknown[], R>(f: (...a: A) => Promise<R>): (...a: A) => Promise<R> {
  let busy: Promise<unknown> = Promise.resolve();
  return (...a: A) => {
    const p = busy.then(() => f(...a));
    busy = p.catch(() => undefined);
    return p;
  };
}
