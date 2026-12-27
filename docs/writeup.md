---
title: "Sensor Lab: what the camera does to what the AI sees"
summary: "An interactive, in-browser camera simulator. Blur the lens, starve the sensor of light, retune the ISP or make it rain, and watch a live object detector react."
date: 2026-12-26
tags: [image quality, ISP, optics, MTF, object detection, WebGPU]
demo: /lab
repo: TODO add the public repository URL once it is published
cover: ./screens/rain.png
draft: true
---

<!-- Draft for the projects section of daramolloy.dev. Items marked TODO need Dara's check before publishing. -->

**Try it: [/lab](/lab)** (runs entirely in your browser; images you drop in never leave your device)

![Sensor Lab with the rain preset: a rain veil, faint streaks and out-of-focus drops on the cover glass, with the detector's boxes drawn over the output](./screens/rain.png)

## Why I built it

Most of my research asks one question from different directions: *how much does the camera itself decide what a perception model can see?* A detector is trained on nicely processed photos, but in a car, on a roadside node or on a drone the pixels come from a specific lens, a specific sensor and an image signal processor (ISP) that someone tuned, usually for human eyes. Lens blur, noise, demosaicking, sharpening and weather all change the input, and the detector's accuracy moves with them.

Papers show this with tables and curves. Sensor Lab lets you feel it: move a slider and the boxes change.

## What it does

Every frame goes through a simulated camera, on the GPU, in the browser:

1. **Unprocessing.** The sample photo is inverted back to approximate linear raw camera RGB, following Brooks et al. (2019): inverse sRGB gamma, inverse tone curve, inverse colour correction matrix, inverse white balance.
2. **Weather.** One *rain rate* control (mm/h) drives two parts. Near the camera, drops are drawn as streaks: a Marshall-Palmer drop size distribution sets how many there are, each falls at its terminal speed (4 to 9 m/s by size), so a streak is fall speed × exposure time long, projected through the focal length at its depth, blurred by that depth's defocus, and its light is spread over the length (a longer exposure gives a longer, fainter streak). Further away the drops are too small to resolve, so they become a uniform veil: the extinction coefficient comes from the same drop size distribution, and transmission exp(−β × path) mixes the scene with the ambient light. An extra *mist* slider adds more haze on top. Drops on the cover glass a few millimetres in front of the lens are modelled as spherical caps with a contact angle. A height field gives the surface normals, and Snell's law at the water surface (n = 1.33) gives the direction each ray sees, so a drop shows an inverted wide-angle view with a dark rim where light is totally reflected. The outlines are irregular, and some drops are merged or leave trails. The drops are then defocused by the thin-lens blur circle of the glass distance: with the default f/2 lens a drop becomes a soft, low-contrast blob about 160 px across, and it sharpens only at small apertures or with a shorter focal length. Light scattered by the drops adds veiling glare, a contrast loss in proportion to how much of the aperture they cover.
3. **Lens geometry.** Before any blur, the image is warped by the lens's intrinsics: field of view (which sets the focal length in pixels), principal point offset, Brown-Conrady radial (k1, k2, k3) and tangential (p1, p2) distortion, or an equidistant fisheye (r = f·θ, Kannala-Brandt). The warp is a remap table built on the CPU, where the same maths is unit-tested (distort then undistort round-trips within 0.05 px, zero coefficients are the identity, the fisheye follows r = f·θ), and applied on the GPU. A grid toggle draws straight scene lines through the lens, the detector reads the distorted image, and the ground-truth boxes are carried through the same mapping. An ISP *undistort* stage (crop or full field) rectifies the output again and reports what it costs: resampling blur, and either lost field of view or empty corners.
4. **Optics.** A small camera is described by its focal length (2.2 mm), f-number (f/2), focus distance (2 m) and pixel pitch (3 µm). The image is convolved with a point spread function: a defocus disc, a Gaussian term for aberrations and the optical low-pass filter, optional axial and lateral chromatic aberration, and diffraction, an Airy pattern per colour channel (610, 540 and 460 nm) from the f-number and the pixel pitch. An optional field-dependent stage blends radial zones of extra blur towards the corners, with astigmatism stretching it along the radius, and applies natural cos⁴ vignetting. The PSF is shown live. The **system MTF** chart multiplies the lens (geometric) MTF, the diffraction MTF and the pixel-aperture MTF sinc(f × fill factor), shows each factor as a faint curve, and gives MTF50 at the centre and in the corner in cycles/px and lp/mm. The pixel aperture is only in the chart: the sample photos were already area-integrated by the camera that took them.
5. **Sensor.** An RGGB Bayer mosaic samples the blurred image. Scene light times exposure time sets the electron count, so a darker scene really is darker unless you expose longer or turn the gain up. Shot noise (photon statistics) is added, the pixel saturates at its full well, then analogue gain amplifies the signal ahead of the ADC, which lowers the relative read noise but clips earlier. Black level and an ADC of selectable bit depth come last. Auto exposure is an explicit toggle, off by default. The *resolution* control reads the sensor out at 1×, ½, ¼ or ⅛ of the pixel count, either binned (k × k photosites summed, so each output pixel collects k² times the light and has k² times the full well) or skipped (one photosite in k × k kept, which aliases). The MTF chart adds the readout's pixel aperture and marks the new Nyquist frequency, and a sweep charts detections and mean confidence against resolution for both readouts.
6. **ISP.** Each stage can be switched off or tuned: black level subtraction, white balance (on the raw, before demosaicking, as real ISPs do, with every sample clipped to the white point so blown highlights stay white instead of turning magenta), demosaicking (bilinear or Malvar-He-Cutler), digital gain, colour correction matrix, bilateral denoise, tone curve and gamma, and unsharp-mask sharpening.
7. **Detection.** YOLOX-nano runs on the output with ONNX Runtime Web (WebGPU when available, WASM otherwise). Its boxes are drawn over the image, and a live chart compares mean confidence and recall against the clean reference image and against the COCO ground-truth boxes.
8. **Tracker mode.** A second view takes the same photo moved by known sliders (shift, rotation, scale), sends it through the same camera, and matches it to the first with one of three trackers: ORB (FAST corners, oriented binary descriptors, ratio test), XFeat (a small learned feature network, Apache-2.0, run with ONNX Runtime Web, mutual nearest neighbours) or KLT (pyramidal Lucas-Kanade on Shi-Tomasi corners). A RANSAC homography splits the matches into inliers (green) and outliers (red), and a live chart plots the match count, the inlier ratio and the reprojection error against the known transform, so you can watch blur, noise, rain or distortion break tracking the way they break detection.

Presets tell the stories: **Clean**, **Cheap lens**, **Night**, **Rain**, **Over-sharpened**, **Cheap wide-angle**, **Fisheye drone camera**, and a pair that is the heart of it, **Tuned for humans** versus **Tuned for AI**: the same dark capture, processed once to look good and once to suit the detector.

## How it is built

- Trackers, homography and RANSAC are plain TypeScript; unit tests check that each tracker recovers a pure shift to within 1 px and that KLT follows a moving Gaussian blob.
- Vite + TypeScript, no framework and no server: a static bundle that can be embedded anywhere.
- One set of pipeline stages written twice, in WGSL for WebGPU and GLSL ES 3.0 for WebGL2, as full-screen passes over 32-bit float textures. The app picks WebGPU and falls back to WebGL2, including when a WebGPU device is lost.
- A CPU reference implementation of the same maths in TypeScript, used by the unit tests. The end-to-end tests check that the GPU matches it: the colour path round-trips with a maximum error of about 4 × 10⁻⁵, and the sensor's measured noise, normalised by the model's predicted standard deviation, has mean 0.000 and variance 1.000 over 300 000 photosites.
- Unit tests check the MTF of a Gaussian PSF against the analytic curve exp(−2π²σ²f²) to within 2 %, the first zero of the defocus disc's MTF, the Airy kernel's MTF against the analytic diffraction-limited MTF of a circular aperture (within 2 %), the pixel MTF against a sinc, the shot and read noise statistics, and the demosaicking. Browser tests check on the GPU that zero rain changes nothing, that more rain gives more streaks and a stronger veil, that streaks lengthen with exposure time, that drops are much softer than scene edges at f/2 and sharpen at f/16, that a flat water film (contact angle 0) does not distort, and that field effects leave the centre alone.
- Model: [YOLOX-nano](https://github.com/Megvii-BaseDetection/YOLOX) (Megvii, Apache-2.0, 0.91 M parameters, 3.7 MB ONNX). Sample images: ten road scenes, from a car and from roadside or overhead cameras (motorway, signal junction, city crossing, cyclists in mixed traffic, a rainy night, a wet crossing, fog, a flooded car park, a roundabout from above), Open Images photos under CC BY 2.0 with their ground-truth boxes ([credits](/lab/credits.html)).

## What to try

- **Cheap lens**, then drag *Defocus* up slowly. MTF50 falls and distant, small objects disappear first, while large ones hold on for longer. The lens blur paper below studies this effect on safety-critical classes.
- **Night**, then switch *Denoise* off and on, and change the *Bit depth*. Brightness is not the problem; photons are.
- **Tuned for humans** against **Tuned for AI**. The first looks cleaner. Check which one the detector prefers on each sample, and why there may be no single answer. YOLOX-nano is in neither ISP paper, so their model-specific findings do not transfer to it.
- **Demosaic**: switch between bilinear and Malvar-He-Cutler. The MTF changes more than the detections do: the ISP paper ranked the demosaicing algorithm least harmful of the eight blocks it varied, while the end-of-line MTF paper showed it shifts the measured MTF peak.
- **Lens 0.22** down to **Lens 0.041**: a ladder of centre MTF50 values measured in the lens-blur paper, from a good lens to one and a half wavelengths of defocus.
- **Rain**: then close the *Aperture* to f/11 and watch the drops on the cover glass come into focus as small inverted views of the street. Lengthen the exposure time and the near streaks grow; raise the rain rate and the far veil thickens.

![The rain preset at f/11: the drops on the cover glass are nearer focus, and each shows an inverted view with a dark rim](./screens/rain-f11.png)
- **Cheap wide-angle** with *Grid* on: the straight lines bow outwards towards the corners. Then set *Undistort* to *crop* and compare the detections and the reported cost.

![Cheap wide-angle with the grid overlay](./screens/wide-angle-grid.png)
- **Fisheye drone camera**, then *Undistort* *full*: the whole field comes back, stretched at the edges, with empty corners.
- *Resolution* ¼ *binned* against ¼ *skipped*: binning trades detail for less noise, skipping keeps the noise and aliases fine texture. Run the sweep to see detections fall with resolution.

![A quarter-resolution skipped readout](./screens/resolution-skipped.png)
- **Tracker** mode: rotate the target by 20°, then switch between ORB, XFeat and KLT, and try **Night** or **Rain**. KLT is the most precise on small shifts; watch which tracker holds on as the rotation and the noise grow.

![Tracker mode with XFeat](./screens/tracker-xfeat.png)
- Drop in your own photo. Without ground truth, the chart compares against the detector's result on your unprocessed photo.

## Related papers

- D. Molloy et al., [Impact of ISP Tuning on Object Detection](https://doi.org/10.3390/jimaging9120260), *Journal of Imaging* 9(12):260, 2023.
- D. Molloy et al., [Analysis of the Impact of Lens Blur on Safety-Critical Automotive Object Detection](https://doi.org/10.1109/ACCESS.2023.3348663), *IEEE Access* 12, 2024.
- D. Geever, T. Brophy, D. Molloy et al., [A Study on the Impact of Rain on Object Detection for Automotive Applications](https://doi.org/10.1109/OJVT.2025.3566251), *IEEE OJVT* 6, 2025.
- D. Geever, T. Brophy, D. Molloy et al., [ISP Tuning for Improved Image Quality in Machine Vision](https://doi.org/10.2352/ei.2024.36.9.iqsp-257), *Electronic Imaging* 36, 2024.
- Lin, Mullins, D. Molloy et al., [Optimizing Camera Exposure Time for Automotive Applications](https://doi.org/10.3390/s24165135), *Sensors* 24(16):5135, 2024. TODO add the authors' initials
- D. Molloy et al., [G-MIND](https://doi.org/10.1109/OJVT.2025.3648251), *IEEE OJVT* 7, 2026. TODO add the full title
- B. Deegan, D. Molloy et al., The Influence of Bayer Demosaic Algorithms on Spatiotemporal Frequency Response Measurements, *IEEE Access* 12, 2024. TODO add link
- B. Deegan, D. Molloy et al., [The Influence of Image Capture and Processing on MTF for End of Line Test and Validation](https://doi.org/10.2352/ei.2023.35.16.avm-126), *Electronic Imaging* 2023.
- D. Geever, T. Brophy, D. Molloy et al., [Information Capacity as a Predictor of Perception Performance](https://doi.org/10.1109/OJVT.2026.3655075), *IEEE OJVT*, 2026.
- J. Cahill, D. Geever, L. McMahon, D. Molloy et al., [The Impact of Lossy Compression on Raw Bayer Images in the Automotive Environment](https://doi.org/10.1109/OJVT.2026.3734600), *IEEE OJVT*, 2026.
- D. Jakab et al., [SS-SFR: Synthetic Scenes Spatial Frequency Response on Virtual KITTI and Degraded Automotive Simulations for Object Detection](https://arxiv.org/abs/2407.15646), 2024.
- Code from that work: [ISP_Object_Detection_Benchmark](https://github.com/daramolloy/ISP_Object_Detection_Benchmark).

## Limits

This is a teaching tool, not a camera model you should tune a product against. The scene starts as an sRGB JPEG, so the "raw" is an approximation; the field-dependent blur is a few blended Gaussian zones, not a ray-traced lens (the lens-blur paper shows what that omits: field curvature and astigmatism change which part of the image is sharpest, so a slightly defocused lens can beat nominal focus for small objects in some places); the uniform rain veil assumes one typical scene distance (60 m); noise is Gaussian-approximated Poisson plus read noise, without fixed-pattern noise, dark current or lens shading; rain streaks are placed procedurally on a grid, with physical lengths, widths and brightness. No motion blur or rolling shutter, so the exposure-versus-gain trade-off is only half modelled. YOLOX-nano is a small model and its mistakes are its own; it is not one of the models in the papers. The numbers on screen come from one image at a time, so treat them as a demonstration, not a benchmark.

## What my papers found

Blur costs small objects far more than large ones: averaged over six detectors, large pedestrians scored 82% AP and small ones 48%, and the gap widened with defocus (Molloy et al. 2024). Changing one ISP setting at a time, performance slid gradually away from the human-tuned default, with contrast, sharpening, denoising and gamma hurting most, and the demosaicing algorithm least; most of the extra errors were missed objects, and small ones suffered first (Molloy et al. 2023). Yet some sharpening can help a detector, so there is no single "right" ISP (Geever et al. 2024). In simulation, the useful exposure window shrinks fast for small, moving targets (Lin et al. 2024). This tool lets you test those ideas on your own images, with different, smaller models, so the numbers will not match the papers.

<!-- TODO: check this paragraph is in your own words, and the list above against your publication page. -->
