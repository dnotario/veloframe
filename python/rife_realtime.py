#!/usr/bin/env python3
"""
VeloFrame Native Real-Time RIFE Upscaler (CUDA / CoreML / DirectML / CPU)
Specifically tuned for CarPlay, Android Auto, Navigation Maps, and Desktop UI.

Features:
  - Real RIFE v4.x neural frame interpolation via ONNX Runtime (2-5ms/frame on CUDA/CoreML/Vulkan)
  - Optional UI Static-HUD Lock: preserves pixel-identical static chrome (docks, turn banners, speed badges)
    with 100% native pixel sharpness even during fast 3D map movement
  - Automatic Scene-Cut Detection (clean snap on UI screen transitions)
  - Supports video files (--input clip.mp4), USB HDMI capture cards / webcams (--camera 0),
    live split-screen preview (--preview), and high-FPS MP4 output (--output out_60fps.mp4)

Quickstart:
  pip install -r python/requirements.txt
  # Download any RIFE v4.x ONNX model (e.g., rife-v4.15-lite.onnx or rife-v4.25-lite.onnx)
  python python/rife_realtime.py --model rife415_lite.onnx --input carplay_30fps.mp4 --mult 2 --output carplay_60fps.mp4 --preview
"""

import argparse
import time
import cv2
import numpy as np
import onnxruntime as ort


def pick_providers():
    avail = ort.get_available_providers()
    preferred = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "DmlExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]
    chosen = [p for p in preferred if p in avail]
    return chosen or ["CPUExecutionProvider"]


class RifeUIUpscaler:
    def __init__(self, model_path: str, hud_lock: bool = True, hud_thresh: float = 0.016, cut_thresh: float = 0.14):
        providers = pick_providers()
        print(f"[VeloFrame-RIFE] Loading {model_path} on providers: {providers}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        self.in_names = [i.name for i in self.session.get_inputs()]
        self.out_name = self.session.get_outputs()[0].name
        self.in_shape = self.session.get_inputs()[0].shape
        self.hud_lock = hud_lock
        self.hud_thresh = hud_thresh
        self.cut_thresh = cut_thresh

        if len(self.in_names) == 1:
            self.schema = "concat7" if self.in_shape[1] == 7 else "concat6"
        elif len(self.in_names) == 2:
            self.schema = "pair"
        else:
            self.schema = "pair_t"
        print(f"[VeloFrame-RIFE] Detected schema: {self.schema} | inputs={self.in_names}")

    @staticmethod
    def _pad64(img: np.ndarray):
        h, w = img.shape[:2]
        ph = ((h - 1) // 64 + 1) * 64
        pw = ((w - 1) // 64 + 1) * 64
        if ph == h and pw == w:
            return img, h, w
        padded = cv2.copyMakeBorder(img, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE)
        return padded, h, w

    def is_scene_cut(self, f0_rgb: np.ndarray, f1_rgb: np.ndarray) -> bool:
        s0 = cv2.resize(f0_rgb, (64, 36), interpolation=cv2.INTER_AREA)
        s1 = cv2.resize(f1_rgb, (64, 36), interpolation=cv2.INTER_AREA)
        mad = float(np.mean(np.abs(s0 - s1)))
        return mad > self.cut_thresh

    def _run_rife(self, p0: np.ndarray, p1: np.ndarray, t: float) -> np.ndarray:
        # HWC -> CHW float32
        c0 = np.transpose(p0, (2, 0, 1))[None, ...]
        c1 = np.transpose(p1, (2, 0, 1))[None, ...]

        if self.schema == "concat6":
            inp = np.concatenate([c0, c1], axis=1).astype(np.float32)
            out = self.session.run([self.out_name], {self.in_names[0]: inp})[0]
        elif self.schema == "concat7":
            t_plane = np.full((1, 1, p0.shape[0], p0.shape[1]), t, dtype=np.float32)
            inp = np.concatenate([c0, c1, t_plane], axis=1).astype(np.float32)
            out = self.session.run([self.out_name], {self.in_names[0]: inp})[0]
        elif self.schema == "pair":
            out = self.session.run([self.out_name], {self.in_names[0]: c0, self.in_names[1]: c1})[0]
        else:
            t_arr = np.array([t], dtype=np.float32)
            out = self.session.run(
                [self.out_name],
                {self.in_names[0]: c0, self.in_names[1]: c1, self.in_names[2]: t_arr},
            )[0]

        mid = np.clip(np.transpose(out[0], (1, 2, 0)), 0.0, 1.0)
        return mid

    def interpolate_pair(self, bgr0: np.ndarray, bgr1: np.ndarray, mult: int = 2):
        """Returns list of (mult - 1) interpolated BGR frames between bgr0 and bgr1."""
        rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if self.is_scene_cut(rgb0, rgb1):
            return [bgr0 if (k / mult) < 0.5 else bgr1 for k in range(1, mult)]

        p0, h, w = self._pad64(rgb0)
        p1, _, _ = self._pad64(rgb1)

        # Static HUD mask: pixels with near-zero change between source frames stay 100% razor-sharp
        static_mask = None
        if self.hud_lock:
            diff = np.max(np.abs(rgb0 - rgb1), axis=2)
            raw_static = (diff < self.hud_thresh).astype(np.float32)
            # Small morphological clean so isolated coincidence pixels don't freeze
            kernel = np.ones((3, 3), np.uint8)
            static_mask = cv2.erode(raw_static, kernel, iterations=1)[..., None]

        # Generate intermediate frames (supports arbitrary t or recursive 2x/4x for midpoint-only models)
        if self.schema in ("concat7", "pair_t"):
            mids = [self._run_rife(p0, p1, k / mult)[:h, :w] for k in range(1, mult)]
        else:
            mid_half = self._run_rife(p0, p1, 0.5)
            if mult == 2:
                mids = [mid_half[:h, :w]]
            elif mult == 4:
                q1 = self._run_rife(p0, mid_half, 0.5)[:h, :w]
                q3 = self._run_rife(mid_half, p1, 0.5)[:h, :w]
                mids = [q1, mid_half[:h, :w], q3]
            else:
                mids = [mid_half[:h, :w]]

        out_bgrs = []
        for mid in mids:
            if static_mask is not None:
                mid = mid * (1.0 - static_mask) + rgb0 * static_mask
            bgr = cv2.cvtColor((np.clip(mid, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
            out_bgrs.append(bgr)
        return out_bgrs


def main():
    ap = argparse.ArgumentParser(description="VeloFrame Real-Time RIFE UI/Map Upscaler")
    ap.add_argument("--model", required=True, help="Path to RIFE v4.x ONNX model (e.g. rife415_lite.onnx)")
    ap.add_argument("--input", help="Input video path (MP4/MOV/WebM)")
    ap.add_argument("--camera", type=int, default=None, help="Capture card / camera device index (e.g. 0)")
    ap.add_argument("--output", help="Optional output upscaled MP4 path")
    ap.add_argument("--mult", type=int, default=2, choices=[2, 3, 4], help="Frame rate multiplier (2, 3, or 4)")
    ap.add_argument("--no-hud-lock", action="store_true", help="Disable static UI HUD pixel lock")
    ap.add_argument("--preview", action="store_true", help="Show live A/B split comparison window")
    args = ap.parse_args()

    src = args.camera if args.camera is not None else args.input
    if src is None:
        ap.error("Provide --input <video_path> or --camera <index>")

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {src}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = src_fps * args.mult
    print(f"[VeloFrame-RIFE] Source: {w}x{h} @ {src_fps:.1f} FPS -> {out_fps:.1f} FPS ({args.mult}x)")

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, out_fps, (w, h))

    upscaler = RifeUIUpscaler(args.model, hud_lock=not args.no_hud_lock)

    ok, prev = cap.read()
    if not ok:
        raise RuntimeError("Could not read first frame.")

    frame_count = 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, curr = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            mids = upscaler.interpolate_pair(prev, curr, mult=args.mult)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            seq = [prev] + mids
            for f in seq:
                if writer is not None:
                    writer.write(f)
                if args.preview:
                    split = f.copy()
                    half = w // 2
                    split[:, :half] = prev[:, :half]
                    cv2.line(split, (half, 0), (half, h), (235, 240, 245), 2)
                    cv2.putText(split, f"Original {src_fps:.0f} FPS", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2)
                    cv2.putText(split, f"RIFE {out_fps:.0f} FPS ({infer_ms:.1f} ms)", (half + 16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 220, 120), 2)
                    cv2.imshow("VeloFrame RIFE Real-Time Preview (Q to quit)", split)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        return

            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.perf_counter() - t_start
                print(f"[VeloFrame-RIFE] {frame_count} src frames | {infer_ms:.1f} ms/pair | eff {(frame_count * args.mult)/elapsed:.1f} FPS")

            prev = curr
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
