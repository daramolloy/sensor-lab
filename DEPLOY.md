# Deploying Sensor Lab (Cloudflare Pages)

Target: **https://lab.daramolloy.dev**, a static site, no server code.

## Pages project settings

| Setting | Value |
|---|---|
| Framework preset | None (Vite) |
| Build command | `npm run build` |
| Build output directory | `dist` |
| Root directory | repository root |
| Environment variable | `NODE_VERSION` = `22` |
| Custom domain | `lab.daramolloy.dev` (Pages → Custom domains → add; Cloudflare creates the CNAME when the zone is on Cloudflare) |

`npm run build` type-checks and builds; the tests (`npm test`) need Playwright's chromium and are not part of the Pages build.

## Headers

`public/_headers` is copied to `dist/_headers`, and Pages applies it:

- `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` make the page cross-origin isolated, so ONNX Runtime Web can use multi-threaded WASM (SharedArrayBuffer). Every asset (models, samples, fonts, the runtime) is served from the same origin, so `require-corp` blocks nothing. Do not add third-party scripts, fonts or images without `Cross-Origin-Resource-Policy`/CORS, or they will fail to load.
- `/assets/*` (hashed Vite output): `max-age=31536000, immutable`.
- `/models/*` and `/samples/*` (not hashed): one week, then revalidate. If a model changes, rename the file or expect up to a week of stale copies.
- HTML: always revalidated.

`vite preview` (port 4322) and `vite dev` send the same isolation headers (`vite.config.ts`), so `self.crossOriginIsolated` is `true` locally too.

## File size limit

Pages rejects files over 25 MiB. The largest files are the ONNX Runtime wasm binaries (17.1 MiB for the JSPI/WebGPU build, 14.2 MiB for the WASM-only build) and the segmentation model (12.3 MiB). `tests/e2e/deploy.spec.ts` fails if any file in `dist/` reaches 25 MiB. This is why the app loads `onnxruntime-web/jspi` for the WebGPU execution provider rather than `onnxruntime-web/webgpu`, whose Asyncify wasm is 27.4 MiB. Browsers without JavaScript Promise Integration (`WebAssembly.Suspending`) run the models on WASM instead; the image pipeline can still use WebGPU there.

## Checks after a deploy

1. Open https://lab.daramolloy.dev and wait for the first detection.
2. In the console: `crossOriginIsolated` should be `true`, and `__lab.ort` should show `threads` > 1.
3. Response headers of `/` should include the COOP and COEP lines; `/assets/*.wasm` should have the immutable cache header.
