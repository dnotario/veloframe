# VeloFrame — Real-Time Video Frame Rate Upscaler

Real-time GPU frame interpolation studio built for computer-generated UIs (**CarPlay**, **Android Auto**, and **3D chase-camera navigation maps**) as well as uploaded videos, capture cards, and screen recordings.

**Live App (HTTPS + WebGPU):** https://dnotario.github.io/veloframe/

## Features

- **Dual GPU Engines**:
  - **WebGL2 UI-Aware Rigid-Block Motion Engine** — 4-level hierarchical motion search, 3×3 Vector Median outlier rejection, occlusion-aware Catmull-Rom warping, Crisp Text Confidence Guard, and **Static HUD Lock** (zero warping on nav chrome, dock icons, and status bars).
  - **Neural RIFE (`.onnx`) via WebGPU** — Load any RIFE v4.x `.onnx` model locally in Chrome (zero server upload) using ONNX Runtime Web (`webgpu` primary / `wasm` fallback), composited with native-resolution Static HUD Lock.
- **Built-in Test Suites**: 3D behind-the-car chase-camera CarPlay Navigation, Android Auto Split-Screen, and UI Motion Stress Test (plus local video upload, webcam/capture card, and screen capture).
- **Maximized Fullscreen**: Edge-to-edge theater/fullscreen with `Fill Screen` / `Fit Video` toggle and floating controls dock.
- **Inspection & Export**: Split-screen A/B wipe, motion-vector / flow / HUD-mask / occlusion overlays, 3× pixel loupe, live telemetry sparkline, live WebM recording, offline frame-exact file export, and PNG snapshots.
- **Native Python RIFE Upscaler** ([`python/rife_realtime.py`](python/rife_realtime.py)): Hardware-accelerated desktop RIFE (`CUDA` / `CoreML` / `DirectML`) with Static HUD Lock and scene-cut gating.

## Running RIFE Neural Mode on Pixel / Android Chrome

1. Download a RIFE v4.x `.onnx` model to your phone (e.g., [`rife49_ensemble_True_scale_1_sim.onnx`](https://huggingface.co/yuvraj108c/rife-onnx/resolve/main/rife49_ensemble_True_scale_1_sim.onnx), ~21.5 MB).
2. Open **https://dnotario.github.io/veloframe/** in Chrome on your Pixel.
3. Open **Controls** (scroll down on mobile) → **Interpolation Engine** → tap **Load RIFE `.onnx` from Downloads** and pick the downloaded file.
4. Keep **360p (Fast)** selected for smooth real-time Pixel WebGPU throughput (or switch to **480p** / **720p** for higher detail).

## Local Development

```bash
npm install
npm run dev
```

Build production site or single-file standalone bundle:

```bash
npm run build
npm run build:standalone
```
