---
title: "Sensor Lab: what the camera does to what the AI sees"
summary: "An interactive, in-browser camera simulator. Blur the lens, starve the sensor of light, retune the ISP or make it rain, and watch a live object detector and a semantic segmenter react."
date: 2026-12-26
tags: [image quality, ISP, optics, MTF, object detection, WebGPU]
demo: /lab
repo: TODO add the public repository URL once it is published
cover: ./screens/rain.png
draft: true
---

<!-- Draft for the projects section of daramolloy.dev. Items marked TODO need Dara's check before publishing. -->

**Try it: [/lab](/lab)** (runs entirely in your browser; images you drop in never leave your device)

![Sensor Lab with the rain preset: streaks, haze and droplets on the lens, with the detector's boxes drawn over the output](./screens/rain.png)

## Why I built it

Most of my research asks one question from different directions: *how much does the camera itself decide what a perception model can see?* A detector is trained on nicely processed photos, but in a car, on a roadside node or on a drone the pixels come from a specific lens, a specific sensor and an image signal processor (ISP) that someone tuned, usually for human eyes. Lens blur, noise, demosaicking, sharpening and weather all change the input, and the detector's accuracy moves with them.

Papers show this with tables and curves. Sensor Lab lets you feel it: move a slider and the boxes change.

## What it does

Every frame goes through a simulated camera, on the GPU, in the browser:

1. **Unprocessing.** The sample photo is inverted back to approximate linear raw camera RGB, following Brooks et al. (2019): inverse sRGB gamma, inverse tone curve, inverse colour correction matrix, inverse white balance.
2. **Weather.** Rain streaks and scattering haze are added to the scene; droplets on the lens act as small inverted lenses.
3. **Optics.** The image is convolved with a physically motivated point spread function: a defocus disc, a Gaussian term for aberrations and the optical low-pass filter, and optional axial and lateral chromatic aberration. The PSF is shown live, and the **MTF** is computed from it by FFT, with MTF50 read off the curve.
4. **Sensor.** An RGGB Bayer mosaic samples the blurred image. Scene light times exposure time sets the electron count, so a darker scene really is darker unless you expose longer or turn the gain up. Shot noise (photon statistics) is added, the pixel saturates at its full well, then analogue gain amplifies the signal ahead of the ADC, which lowers the relative read noise but clips earlier. Black level and an ADC of selectable bit depth come last. Auto exposure is an explicit toggle, off by default.
5. **ISP.** Each stage can be switched off or tuned: black level subtraction, white balance (on the raw, before demosaicking, as real ISPs do, with every sample clipped to the white point so blown highlights stay white instead of turning magenta), demosaicking (bilinear or Malvar-He-Cutler), digital gain, colour correction matrix, bilateral denoise, tone curve and gamma, and unsharp-mask sharpening.
6. **Detection.** YOLOX-nano runs on the output with ONNX Runtime Web (WebGPU when available, WASM otherwise). Its boxes are drawn over the image, and a live chart compares mean confidence and recall against the clean reference image and against the COCO ground-truth boxes.
7. **Segmentation.** A small semantic segmentation network (LRASPP-MobileNetV3, 21 PASCAL VOC classes) labels every pixel of the same output. Its colour overlay has an opacity slider and a legend, and a live score compares its label map with the segmentation of the clean image (mean IoU and pixel agreement). Try blur, low light and rain and compare how the masks and the boxes degrade.

Presets tell the stories: **Clean**, **Cheap lens**, **Night**, **Rain**, **Over-sharpened**, and a pair that is the heart of it, **Tuned for humans** versus **Tuned for AI**: the same dark capture, processed once to look good and once to suit the detector.

## How it is built

- Vite + TypeScript, no framework and no server: a static bundle that can be embedded anywhere.
- One set of pipeline stages written twice, in WGSL for WebGPU and GLSL ES 3.0 for WebGL2, as full-screen passes over 32-bit float textures. The app picks WebGPU and falls back to WebGL2, including when a WebGPU device is lost.
- A CPU reference implementation of the same maths in TypeScript, used by the unit tests. The end-to-end tests check that the GPU matches it: the colour path round-trips with a maximum error of about 4 × 10⁻⁵, and the sensor's measured noise, normalised by the model's predicted standard deviation, has mean 0.000 and variance 1.000 over 300 000 photosites.
- Unit tests check the MTF of a Gaussian PSF against the analytic curve exp(−2π²σ²f²) to within 2 %, the first zero of the defocus disc's MTF, the shot and read noise statistics, and the demosaicking.
- Model: [YOLOX-nano](https://github.com/Megvii-BaseDetection/YOLOX) (Megvii, Apache-2.0, 0.91 M parameters, 3.7 MB ONNX). Segmentation: [LRASPP-MobileNetV3-Large](https://pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.lraspp_mobilenet_v3_large.html) from torchvision (BSD-3-Clause, 3.2 M parameters, 12.9 MB ONNX). Sample images: eight COCO 2017 validation photos under CC BY 2.0, with ground-truth boxes ([credits](/lab/credits.html)).

## What to try

- **Cheap lens**, then drag *Defocus* up slowly. MTF50 falls and distant, small objects disappear first, while large ones hold on for longer. The lens blur paper below studies this effect on safety-critical classes.
- **Night**, then switch *Denoise* off and on, and change the *Bit depth*. Brightness is not the problem; photons are.
- **Tuned for humans** against **Tuned for AI**. The first looks cleaner. Check which one the detector prefers on each sample, and why there may be no single answer.
- **Rain**: count how many objects a single droplet can hide.
- Drop in your own photo. Without ground truth, the chart compares against the detector's result on your unprocessed photo.

## Related papers

- D. Molloy et al., [Impact of ISP Tuning on Object Detection](https://doi.org/10.3390/jimaging9120260), *Journal of Imaging* 9(12):260, 2023.
- D. Molloy et al., [Analysis of the Impact of Lens Blur on Safety-Critical Automotive Object Detection](https://doi.org/10.1109/ACCESS.2023.3348663), *IEEE Access* 12, 2024.
- D. Geever, T. Brophy, D. Molloy et al., [A Study on the Impact of Rain on Object Detection for Automotive Applications](https://research.universityofgalway.ie/en/publications/a-study-on-the-impact-of-rain-on-object-detection-for-automotive-/), *IEEE OJVT* 6, 2025.
- D. Geever, T. Brophy, D. Molloy et al., [ISP Tuning for Improved Image Quality in Machine Vision](https://www.researchgate.net/publication/381234276), *Electronic Imaging* 36, 2024.
- B. Deegan, D. Molloy et al., The Influence of Bayer Demosaic Algorithms on Spatiotemporal Frequency Response Measurements, *IEEE Access* 12, 2024. TODO add link
- [The Influence of Image Capture and Processing on MTF for End of Line Test and Validation](https://doi.org/10.2352/ei.2023.35.16.avm-126), *Electronic Imaging* 2023.
- D. Geever, T. Brophy, D. Molloy et al., [Information Capacity as a Predictor of Perception Performance](https://doi.org/10.1109/OJVT.2026.3655075), *IEEE OJVT*, 2026.
- J. Cahill, D. Geever, L. McMahon, D. Molloy et al., [The Impact of Lossy Compression on Raw Bayer Images in the Automotive Environment](https://doi.org/10.1109/OJVT.2026.3734600), *IEEE OJVT*, 2026.
- D. Jakab et al., [SS-SFR: Synthetic Scenes Spatial Frequency Response on Virtual KITTI and Degraded Automotive Simulations for Object Detection](https://arxiv.org/abs/2407.15646), 2024.
- Code from that work: [ISP_Object_Detection_Benchmark](https://github.com/daramolloy/ISP_Object_Detection_Benchmark).

## Limits

This is a teaching tool, not a camera model you should tune a product against. The scene starts as an sRGB JPEG, so the "raw" is an approximation; the PSF is the same across the field; noise is Gaussian-approximated Poisson plus read noise, without fixed-pattern noise, dark current or lens shading; rain is procedural. YOLOX-nano and LRASPP-MobileNetV3 are small models and their mistakes are their own; the segmenter knows only the 20 PASCAL VOC classes, so road, buildings and sky are all "background". The numbers on screen come from one image at a time, so treat them as a demonstration, not a benchmark.

TODO: add a sentence on what the papers found, in your own words, and check the list above against your publication page.
