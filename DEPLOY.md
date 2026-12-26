# Deploying Sensor Lab (Cloudflare Workers static assets)

Target: **https://lab.daramolloy.dev**. The site is static: there is no Worker code, only the Vite build.

## Build settings (Workers Builds)

| Setting | Value |
|---|---|
| Build command | `npm run build` |
| Deploy command | `npx wrangler deploy` |
| Root directory | repository root |
| Environment variable | `NODE_VERSION` = `22` |
| Custom domain | `lab.daramolloy.dev` (Worker → Settings → Domains & Routes) |

`wrangler.jsonc` is committed, so Cloudflare does not generate a config on each build:

- `name: sensor-lab`, `assets.directory: ./dist`.
- `not_found_handling: none`. The site has several pages (`index.html`, `credits.html`) and is not a single-page app, so unknown paths, including missing `/models/*` or `/assets/*` files, return a plain 404 instead of falling back to `index.html`.

Wrangler is not a devDependency: `npx wrangler deploy` fetches it. `npm run build` type-checks and builds. The tests (`npm test`) need Playwright's chromium and are not part of the deploy build.

The same `dist/` also works on Cloudflare Pages (build `npm run build`, output `dist`): `_headers` is honoured there too.

## Headers

`public/_headers` is copied to `dist/_headers`, and Workers static assets apply it (as Pages does):

- `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` make the page cross-origin isolated, so ONNX Runtime Web can use multi-threaded WASM (SharedArrayBuffer).
- Every asset is served from the same origin: the model, the samples, the fonts and the ONNX Runtime files. `require-corp` therefore blocks nothing.
- Do not add third-party scripts, fonts or images without `Cross-Origin-Resource-Policy` or CORS headers, or they will fail to load.
- `/assets/*` (hashed Vite output): `max-age=31536000, immutable`.
- `/models/*` and `/samples/*` (not hashed): cached for one week, then revalidated. If a model changes, rename the file, or expect up to a week of stale copies.
- HTML: always revalidated.

`vite preview` (port 4322) and `vite dev` send the same isolation headers (`vite.config.ts`), so `self.crossOriginIsolated` is `true` locally too.

## File size limit

Cloudflare rejects asset files over 25 MiB. A build before commit 2eca683 shipped ONNX Runtime's Asyncify wasm (27.4 MiB, from `onnxruntime-web/webgpu`), and the deploy failed.

The app now loads two runtime builds:

- `onnxruntime-web/jspi` for the WebGPU execution provider: 17.1 MiB wasm.
- `onnxruntime-web/wasm` for the WASM path: 14.2 MiB wasm.

Vite emits only the wasm files that are imported. Browsers without JavaScript Promise Integration (`WebAssembly.Suspending`) run the detector on WASM; the image pipeline can still use WebGPU there.

`tests/e2e/deploy.spec.ts` checks the built `dist/` and fails in any of these cases:

- any file in `dist/` is 24 MiB or larger (a 1 MiB margin);
- any wasm other than these two ships;
- any model other than `models/yolox_nano.onnx` ships.

## Checks after a deploy

1. Open https://lab.daramolloy.dev and wait for the first detection.
2. In the console, `crossOriginIsolated` should be `true`, and `__lab.ort` should show `threads` > 1.
3. The response headers of `/` should include the COOP and COEP lines, and `/assets/*.wasm` should have the immutable cache header.
