# Sensor Lab

What the camera does to what the AI sees. An interactive camera simulator that runs entirely in the browser: lens geometry (distortion and fisheye), PSF and MTF, Bayer sensor noise and readout resolution, a toggleable ISP and rain, with a live YOLOX-nano object detector reading the result, and a tracker mode that matches the image to a moved copy with ORB, XFeat or KLT.

![Rain preset](docs/screens/rain.png)

## Run

```sh
npm install
npm run dev        # development server
npm run build      # static bundle in dist/ (relative paths, embeddable under any base such as /lab)
npm run preview    # serve dist/ on http://localhost:4322
npm test           # unit tests, build, Playwright end-to-end tests (chromium)
npm run screens    # regenerate docs/screens (needs the preview running)
```

Deployment (Cloudflare Workers static assets, `wrangler.jsonc`, cross-origin isolation headers, 25 MiB file limit): see [DEPLOY.md](DEPLOY.md).

URL parameters: `?preset=night`, `?sample=00010bf498b64bab`, `?gpu=webgl2|webgpu`, `?ep=wasm|webgpu` (detector backend), `?mode=tracker`.

## Pipeline

`src/gpu/shaders.ts` holds every stage as a WGSL (WebGPU) and GLSL ES 3.0 (WebGL2) fragment pass; `src/pipeline/math.ts` and `src/pipeline/camera.ts` (thin lens, diffraction, pixel MTF, field blur, drops, rain) are the CPU reference of the same maths that the unit tests check, and `src/pipeline/render.ts` chains the passes:

scene (sRGB) → unprocess (Brooks et al. 2019) → rain (uniform far-rain veil, extra mist, near streaks from rain rate and exposure time) → drops on the cover glass (height field → refraction → thin-lens defocus → veiling glare) → lateral CA → lens distortion remap (Brown-Conrady or equidistant fisheye, CPU-built map in `src/pipeline/distortion.ts`) → PSF convolution (defocus, aberration, axial CA, per-channel Airy diffraction) → field-dependent blur and cos⁴ vignetting → readout resolution (binned or skipped, `src/pipeline/resolution.ts`) → Bayer RGGB sensor (scene light × exposure time → electrons, shot noise, full-well clip, analogue gain, read noise, black level, ADC clip and bit depth; optional auto exposure) → black level and white balance on raw, clipped to the white point → demosaic (bilinear / Malvar-He-Cutler) → digital gain and CCM → bilateral denoise → tone and gamma → unsharp mask → optional undistort.

Tracker mode (`src/track/`): a second pipeline renders the photo shifted, rotated and scaled by known amounts; ORB, XFeat or KLT match the two outputs, a RANSAC homography marks inliers, and the error is measured against the known transform.

The detector (`src/detect/`) reads the output texture back from the GPU, letterboxes it to 416 × 416 and runs YOLOX-nano with ONNX Runtime Web (WebGPU execution provider when an adapter exists, WASM otherwise). The runtime loader is shared in `src/ort.ts`.

## Data and licences

- Code: MIT (LICENSE).
- Model: `public/models/yolox_nano.onnx`, the official YOLOX 0.1.1rc0 export, Megvii, Apache-2.0.
- Model: `public/models/xfeat.onnx`, XFeat (Potje et al., CVPR 2024, verlab/accelerated_features commit e92685f), Apache-2.0 (`public/models/xfeat.LICENSE.txt`), exported by `scripts/export_xfeat.py`.
- Images: ten road scenes from Open Images V4 (Flickr photos under CC BY 2.0, photographer named per image on the credits page), with the Open Images ground-truth boxes (CC BY 4.0) mapped to the detector's COCO classes. `scripts/fetch_samples.py` reproduces them from the Open Images CSVs. COCO photos are not used because COCO does not record the photographer.
