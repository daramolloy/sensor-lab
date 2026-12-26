# Sensor Lab

What the camera does to what the AI sees. An interactive camera simulator that runs entirely in the browser: lens PSF and MTF, Bayer sensor noise, a toggleable ISP and rain, with a live YOLOX-nano object detector and an LRASPP-MobileNetV3 semantic segmenter reading the result.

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

Deployment (Cloudflare Pages, cross-origin isolation headers, 25 MiB file limit): see [DEPLOY.md](DEPLOY.md).

URL parameters: `?preset=night`, `?sample=000000538364`, `?gpu=webgl2|webgpu`, `?ep=wasm|webgpu` (detector and segmenter backend).

## Pipeline

`src/gpu/shaders.ts` holds every stage as a WGSL (WebGPU) and GLSL ES 3.0 (WebGL2) fragment pass; `src/pipeline/math.ts` and `src/pipeline/camera.ts` (thin lens, diffraction, pixel MTF, field blur, drops, rain) are the CPU reference of the same maths that the unit tests check, and `src/pipeline/render.ts` chains the passes:

scene (sRGB) → unprocess (Brooks et al. 2019) → rain (uniform far-rain veil, extra mist, near streaks from rain rate and exposure time) → drops on the cover glass (height field → refraction → thin-lens defocus → veiling glare) → lateral CA → PSF convolution (defocus, aberration, axial CA, per-channel Airy diffraction) → field-dependent blur and cos⁴ vignetting → Bayer RGGB sensor (scene light × exposure time → electrons, shot noise, full-well clip, analogue gain, read noise, black level, ADC clip and bit depth; optional auto exposure) → black level and white balance on raw, clipped to the white point → demosaic (bilinear / Malvar-He-Cutler) → digital gain and CCM → bilateral denoise → tone and gamma → unsharp mask.

The detector (`src/detect/`) reads the output texture back from the GPU, letterboxes it to 416 × 416 and runs YOLOX-nano with ONNX Runtime Web (WebGPU execution provider when an adapter exists, WASM otherwise). The segmenter (`src/seg/`) resizes the same frame to at most 384 px on the long side, runs LRASPP-MobileNetV3-Large on the same runtime (`src/ort.ts`) and scores the label map against the segmentation of the unprocessed image: mean IoU over the classes in either map, and pixel agreement.

## Data and licences

- Code: MIT (LICENSE).
- Model: `public/models/yolox_nano.onnx`, the official YOLOX 0.1.1rc0 export, Megvii, Apache-2.0.
- Segmentation model: `public/models/lraspp_mbv3.onnx`, torchvision LRASPP-MobileNetV3-Large (`COCO_WITH_VOC_LABELS_V1`, 21 PASCAL VOC classes), BSD-3-Clause, exported by `python3 scripts/export_seg.py` (argmax inside the graph, uint8 labels out).
- Images: eight COCO 2017 val images with licence CC BY 2.0 (COCO licence id 4); boxes from the COCO annotations (CC BY 4.0). `scripts/pick_samples.py` and `scripts/fetch_samples.py` reproduce the selection. See `credits.html`.
