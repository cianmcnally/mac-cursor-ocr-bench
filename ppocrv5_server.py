#!/usr/bin/env python3
"""
Paddle PP-OCRv5 cursor-follow benchmark for macOS.

What it does:
- Captures a square region centered around the mouse cursor.
- Optionally captures at full scale, then resizes before OCR.
- Runs PaddleOCR / PP-OCRv5 every Nth captured frame.
- Shows a live preview of the exact image sent to OCR.
- Shows OCR text output and performance/memory stats.

Install:
    python3 -m pip install paddleocr pillow psutil pyobjc-framework-Quartz

Run:
    python3 ppocrv5_cursor_profiler.py

Optional:
    python3 ppocrv5_cursor_profiler.py --ocr-version PP-OCRv5 --lang en

macOS permissions needed:
- Screen Recording permission for Terminal / Python / VS Code, depending how you run it.

Important:
- Stock PaddlePaddle on macOS is CPU-only. This script profiles the full Python/Paddle pipeline,
  but it will not show Apple GPU/ANE use because PaddleOCR is not using Metal/CoreML here.
- Keep OCR model persistent. Do NOT launch PaddleOCR per frame.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

try:
    import psutil
except Exception as e:
    raise SystemExit("Missing psutil. Install with: python3 -m pip install psutil") from e

try:
    import Quartz
except Exception as e:
    raise SystemExit(
        "Missing Quartz PyObjC bridge. Install with: python3 -m pip install pyobjc-framework-Quartz"
    ) from e

try:
    import numpy as np
except Exception as e:
    raise SystemExit("Missing numpy. Install with: python3 -m pip install numpy") from e

try:
    from PIL import Image, ImageTk
except Exception as e:
    raise SystemExit("Missing Pillow. Install with: python3 -m pip install pillow") from e

try:
    from paddleocr import PaddleOCR
except Exception as e:
    raise SystemExit(
        "Missing PaddleOCR. Install with: python3 -m pip install paddleocr\n"
        f"Original error: {e}"
    ) from e


# -----------------------------
# Data models
# -----------------------------

@dataclass
class LiveSettings:
    box_size_px: int = 500
    resolution_scale: float = 1.0
    ocr_every_n_frames: int = 30
    target_capture_fps: int = 30
    running: bool = True


@dataclass
class PaddleOptions:
    lang: str = "en"
    ocr_version: str = "PP-OCRv5"
    use_doc_orientation_classify: bool = False
    use_doc_unwarping: bool = False
    use_textline_orientation: bool = False


@dataclass
class PerfStats:
    frame_id: int = 0
    capture_ms: float = 0.0
    resize_ms: float = 0.0
    ocr_ms: float = 0.0
    postprocess_ms: float = 0.0
    last_ocr_frame: int = 0
    capture_fps: float = 0.0
    ocr_hits_per_sec: float = 0.0
    process_cpu_pct: float = 0.0
    process_rss_mb: float = 0.0
    process_vms_mb: float = 0.0
    system_mem_used_pct: float = 0.0
    system_mem_available_mb: float = 0.0
    preview_size: Tuple[int, int] = (0, 0)
    capture_size: Tuple[int, int] = (0, 0)
    text_count: int = 0
    error: str = ""


@dataclass
class UIUpdate:
    image: Optional[Image.Image] = None
    text: Optional[str] = None
    stats: Optional[PerfStats] = None


# -----------------------------
# Quartz screen capture helpers
# -----------------------------

def get_cursor_position() -> Tuple[float, float]:
    event = Quartz.CGEventCreate(None)
    point = Quartz.CGEventGetLocation(event)
    return float(point.x), float(point.y)


def get_display_bounds_for_point(x: float, y: float):
    max_displays = 16
    try:
        err, displays, count = Quartz.CGGetDisplaysWithPoint(
            Quartz.CGPointMake(x, y), max_displays, None, None
        )
        if count and displays:
            display_id = displays[0]
        else:
            display_id = Quartz.CGMainDisplayID()
    except Exception:
        display_id = Quartz.CGMainDisplayID()
    return Quartz.CGDisplayBounds(display_id)


def clamp_crop_rect_around_cursor(box_size: int) -> Quartz.CGRect:
    cx, cy = get_cursor_position()
    bounds = get_display_bounds_for_point(cx, cy)

    bx = float(bounds.origin.x)
    by = float(bounds.origin.y)
    bw = float(bounds.size.width)
    bh = float(bounds.size.height)

    size = max(32, int(box_size))
    half = size / 2.0

    x = cx - half
    y = cy - half

    x = max(bx, min(x, bx + bw - size))
    y = max(by, min(y, by + bh - size))

    return Quartz.CGRectMake(x, y, size, size)


def cgimage_to_pil(cg_image) -> Image.Image:
    width = Quartz.CGImageGetWidth(cg_image)
    height = Quartz.CGImageGetHeight(cg_image)
    bytes_per_row = width * 4

    color_space = Quartz.CGColorSpaceCreateDeviceRGB()
    raw = bytearray(height * bytes_per_row)

    ctx = Quartz.CGBitmapContextCreate(
        raw,
        width,
        height,
        8,
        bytes_per_row,
        color_space,
        Quartz.kCGImageAlphaPremultipliedFirst | Quartz.kCGBitmapByteOrder32Little,
    )
    if ctx is None:
        raise RuntimeError("Could not create CGBitmapContext")

    rect = Quartz.CGRectMake(0, 0, width, height)
    Quartz.CGContextDrawImage(ctx, rect, cg_image)

    # Little-endian premultiplied-first is usually BGRA in memory.
    img = Image.frombuffer("RGBA", (width, height), bytes(raw), "raw", "BGRA", 0, 1)
    return img.convert("RGB")


def capture_cursor_box(box_size: int) -> Image.Image:
    rect = clamp_crop_rect_around_cursor(box_size)
    cg_image = Quartz.CGWindowListCreateImage(
        rect,
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID,
        Quartz.kCGWindowImageDefault,
    )
    if cg_image is None:
        raise RuntimeError(
            "Screen capture returned None. Check macOS Screen Recording permission for this Python process."
        )
    return cgimage_to_pil(cg_image)


def resize_for_ocr(img: Image.Image, scale: float) -> Image.Image:
    scale = max(0.1, min(float(scale), 2.0))
    if abs(scale - 1.0) < 1e-3:
        return img

    w, h = img.size
    nw = max(16, int(w * scale))
    nh = max(16, int(h * scale))
    resample = Image.Resampling.LANCZOS if scale >= 1.0 else Image.Resampling.BILINEAR
    return img.resize((nw, nh), resample)


# -----------------------------
# PaddleOCR helpers
# -----------------------------

def make_paddle_ocr(options: PaddleOptions) -> PaddleOCR:
    print("[PaddleOCR] Loading model...", flush=True)
    print(f"[PaddleOCR] lang={options.lang} ocr_version={options.ocr_version}", flush=True)

    # PaddleOCR's public constructor changed across versions.
    # Try modern PaddleOCR 3.x style first, then fallback.
    try:
        ocr = PaddleOCR(
            lang=options.lang,
            ocr_version=options.ocr_version,
            use_doc_orientation_classify=options.use_doc_orientation_classify,
            use_doc_unwarping=options.use_doc_unwarping,
            use_textline_orientation=options.use_textline_orientation,
        )
    except TypeError as e:
        print(f"[PaddleOCR] Modern constructor failed, using fallback: {e}", flush=True)
        ocr = PaddleOCR(
            lang=options.lang,
            use_angle_cls=options.use_textline_orientation,
        )

    print("[PaddleOCR] Ready", flush=True)
    return ocr


def flatten_ppocr_result(result: Any) -> List[str]:
    """Extract recognized text from common PaddleOCR result structures."""
    lines: List[str] = []

    def walk(x: Any) -> None:
        if x is None:
            return

        if isinstance(x, str):
            t = x.strip()
            if t:
                lines.append(t)
            return

        if isinstance(x, dict):
            # Newer PaddleOCR/PaddleX-style result objects often expose rec_texts.
            rec_texts = x.get("rec_texts")
            if isinstance(rec_texts, list):
                for t in rec_texts:
                    if isinstance(t, str) and t.strip():
                        lines.append(t.strip())

            text = x.get("text")
            if isinstance(text, str) and text.strip():
                lines.append(text.strip())

            for v in x.values():
                walk(v)
            return

        if isinstance(x, (list, tuple)):
            # Classic PaddleOCR shape: [box, (text, score)]
            if (
                len(x) == 2
                and isinstance(x[1], (list, tuple))
                and len(x[1]) >= 1
                and isinstance(x[1][0], str)
            ):
                t = x[1][0].strip()
                if t:
                    lines.append(t)
                return

            for v in x:
                walk(v)
            return

        # Some PaddleX Result objects can be dict-like only after conversion.
        for method in ("to_dict", "json", "to_json"):
            fn = getattr(x, method, None)
            if callable(fn):
                try:
                    converted = fn()
                    walk(converted)
                    return
                except Exception:
                    pass

    walk(result)

    # De-dupe while preserving order.
    seen = set()
    deduped: List[str] = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            deduped.append(line)
    return deduped


def run_paddle_ocr(ocr: PaddleOCR, img: Image.Image) -> Tuple[str, float]:
    """Run OCR. Returns (text, postprocess_ms)."""
    if img.mode != "RGB":
        img = img.convert("RGB")

    arr = np.asarray(img)

    # PaddleOCR expects RGB ndarray in most modern examples.
    # If output is weird, test BGR with: arr = arr[:, :, ::-1]
    try:
        if hasattr(ocr, "predict"):
            raw = ocr.predict(arr)
        else:
            raw = ocr.ocr(arr, cls=True)
    except TypeError:
        raw = ocr.ocr(arr)

    p0 = time.perf_counter()
    lines = flatten_ppocr_result(raw)
    text = "\n".join(lines).strip()
    post_ms = (time.perf_counter() - p0) * 1000.0
    return text, post_ms


# -----------------------------
# Benchmark worker
# -----------------------------

class CaptureOCRWorker:
    def __init__(self, settings: LiveSettings, paddle_options: PaddleOptions, out_q: queue.Queue[UIUpdate]):
        self.settings = settings
        self.paddle_options = paddle_options
        self.out_q = out_q
        self.proc = psutil.Process(os.getpid())
        self.proc.cpu_percent(interval=None)
        self.stats = PerfStats()
        self._fps_t0 = time.perf_counter()
        self._fps_frames = 0
        self._ocr_t0 = time.perf_counter()
        self._ocr_hits = 0
        self._last_text = ""
        self.ocr: Optional[PaddleOCR] = None

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run, name="PaddleOCRWorker", daemon=True)
        t.start()
        return t

    def run(self) -> None:
        try:
            self.ocr = make_paddle_ocr(self.paddle_options)
        except Exception as e:
            self.stats.error = f"Failed to load PaddleOCR: {e}"
            self._safe_put(UIUpdate(image=None, text=None, stats=self._copy_stats()))
            return

        while self.settings.running:
            loop_start = time.perf_counter()
            self.stats.error = ""
            self.stats.frame_id += 1
            frame_id = self.stats.frame_id

            try:
                box_size = int(self.settings.box_size_px)
                scale = float(self.settings.resolution_scale)
                every_n = max(1, int(self.settings.ocr_every_n_frames))
                target_fps = max(1, int(self.settings.target_capture_fps))

                t0 = time.perf_counter()
                img = capture_cursor_box(box_size)
                t1 = time.perf_counter()

                ocr_img = resize_for_ocr(img, scale)
                t2 = time.perf_counter()

                self.stats.capture_ms = (t1 - t0) * 1000.0
                self.stats.resize_ms = (t2 - t1) * 1000.0
                self.stats.capture_size = img.size
                self.stats.preview_size = ocr_img.size

                ran_ocr = frame_id % every_n == 0
                text: Optional[str] = None
                if ran_ocr:
                    if self.ocr is None:
                        raise RuntimeError("PaddleOCR model is not loaded")

                    o0 = time.perf_counter()
                    text, post_ms = run_paddle_ocr(self.ocr, ocr_img)
                    o1 = time.perf_counter()

                    self.stats.ocr_ms = (o1 - o0) * 1000.0
                    self.stats.postprocess_ms = post_ms
                    self.stats.last_ocr_frame = frame_id
                    self.stats.text_count = len(text)
                    self._last_text = text
                    self._ocr_hits += 1

                self._fps_frames += 1
                now = time.perf_counter()
                if now - self._fps_t0 >= 1.0:
                    self.stats.capture_fps = self._fps_frames / (now - self._fps_t0)
                    self._fps_frames = 0
                    self._fps_t0 = now

                    self.stats.ocr_hits_per_sec = self._ocr_hits / (now - self._ocr_t0)
                    self._ocr_hits = 0
                    self._ocr_t0 = now

                    mem = self.proc.memory_info()
                    vm = psutil.virtual_memory()
                    self.stats.process_cpu_pct = self.proc.cpu_percent(interval=None)
                    self.stats.process_rss_mb = mem.rss / (1024 * 1024)
                    self.stats.process_vms_mb = mem.vms / (1024 * 1024)
                    self.stats.system_mem_used_pct = float(vm.percent)
                    self.stats.system_mem_available_mb = vm.available / (1024 * 1024)

                self._safe_put(UIUpdate(image=ocr_img, text=text, stats=self._copy_stats()))

                elapsed = time.perf_counter() - loop_start
                sleep_s = max(0.0, (1.0 / target_fps) - elapsed)
                if sleep_s > 0:
                    time.sleep(sleep_s)

            except Exception as e:
                self.stats.error = str(e)
                self._safe_put(UIUpdate(image=None, text=None, stats=self._copy_stats()))
                time.sleep(0.25)

    def _copy_stats(self) -> PerfStats:
        return PerfStats(**self.stats.__dict__)

    def _safe_put(self, update: UIUpdate) -> None:
        try:
            while self.out_q.qsize() > 2:
                self.out_q.get_nowait()
        except Exception:
            pass
        try:
            self.out_q.put_nowait(update)
        except queue.Full:
            pass


# -----------------------------
# Tk GUI
# -----------------------------

class App:
    def __init__(self, root: tk.Tk, paddle_options: PaddleOptions):
        self.root = root
        self.root.title("Paddle PP-OCRv5 Cursor OCR Benchmark")
        self.root.geometry("1120x760")

        self.settings = LiveSettings()
        self.q: queue.Queue[UIUpdate] = queue.Queue(maxsize=5)
        self.worker = CaptureOCRWorker(self.settings, paddle_options, self.q)
        self.worker_thread = self.worker.start()
        self.preview_photo = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(30, self.drain_updates)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        controls = ttk.Frame(self.root, padding=12)
        controls.grid(row=0, column=0, sticky="ns")

        main = ttk.Frame(self.root, padding=12)
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=3)
        main.rowconfigure(1, weight=2)

        ttk.Label(controls, text="Controls", font=("Helvetica", 16, "bold")).pack(anchor="w", pady=(0, 12))

        self.box_var = tk.IntVar(value=self.settings.box_size_px)
        self._add_slider(controls, "Cursor capture box size px", self.box_var, 100, 1400, self.on_box_change)

        self.res_var = tk.IntVar(value=100)
        self._add_slider(controls, "OCR resolution scale %", self.res_var, 10, 200, self.on_res_change)

        self.every_var = tk.IntVar(value=self.settings.ocr_every_n_frames)
        self._add_slider(controls, "Run OCR every N frames", self.every_var, 1, 200, self.on_every_change)

        self.fps_var = tk.IntVar(value=self.settings.target_capture_fps)
        self._add_slider(controls, "Target capture FPS", self.fps_var, 1, 60, self.on_fps_change)

        ttk.Separator(controls).pack(fill="x", pady=12)

        ttk.Label(controls, text="Stats", font=("Helvetica", 16, "bold")).pack(anchor="w", pady=(0, 8))
        self.stats_var = tk.StringVar(value="Loading PaddleOCR model…")
        ttk.Label(controls, textvariable=self.stats_var, justify="left", width=44).pack(anchor="w")

        ttk.Label(
            controls,
            text=(
                "Reality check:\n"
                "Stock PaddleOCR on macOS is CPU-bound.\n"
                "This profiles capture, resize, OCR latency,\n"
                "CPU, memory, and effective FPS."
            ),
            foreground="#666666",
            justify="left",
            wraplength=330,
        ).pack(anchor="w", pady=(16, 0))

        preview_frame = ttk.LabelFrame(main, text="Image sent to Paddle PP-OCRv5", padding=8)
        preview_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(preview_frame, anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        text_frame = ttk.LabelFrame(main, text="Paddle PP-OCRv5 output", padding=8)
        text_frame.grid(row=1, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self.text_box = ScrolledText(text_frame, wrap="word", height=10)
        self.text_box.grid(row=0, column=0, sticky="nsew")
        self.text_box.insert("1.0", "Move your cursor over text. OCR output will appear here.\n")

    def _add_slider(self, parent, label: str, variable: tk.IntVar, mn: int, mx: int, command) -> None:
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=(6, 8))
        ttk.Label(frame, text=label).pack(anchor="w")
        value_label = ttk.Label(frame, textvariable=variable)
        value_label.pack(anchor="e")
        slider = ttk.Scale(frame, from_=mn, to=mx, orient="horizontal")
        slider.set(variable.get())
        slider.pack(fill="x")

        def on_move(value):
            variable.set(int(float(value)))
            command()

        slider.configure(command=on_move)

    def on_box_change(self) -> None:
        self.settings.box_size_px = int(self.box_var.get())

    def on_res_change(self) -> None:
        self.settings.resolution_scale = float(self.res_var.get()) / 100.0

    def on_every_change(self) -> None:
        self.settings.ocr_every_n_frames = max(1, int(self.every_var.get()))

    def on_fps_change(self) -> None:
        self.settings.target_capture_fps = max(1, int(self.fps_var.get()))

    def drain_updates(self) -> None:
        latest: Optional[UIUpdate] = None
        try:
            while True:
                latest = self.q.get_nowait()
        except queue.Empty:
            pass

        if latest is not None:
            if latest.image is not None:
                self.update_preview(latest.image)
            if latest.text is not None:
                self.update_text(latest.text)
            if latest.stats is not None:
                self.update_stats(latest.stats)

        if self.settings.running:
            self.root.after(30, self.drain_updates)

    def update_preview(self, img: Image.Image) -> None:
        max_w, max_h = 760, 430
        preview = img.copy()
        preview.thumbnail((max_w, max_h), Image.Resampling.BILINEAR)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_photo)

    def update_text(self, text: str) -> None:
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", text if text else "[No text recognized]")

    def update_stats(self, s: PerfStats) -> None:
        err = f"\nERROR: {s.error}" if s.error else ""
        self.stats_var.set(
            f"Frame: {s.frame_id}\n"
            f"Capture FPS: {s.capture_fps:.1f}\n"
            f"OCR hits/sec: {s.ocr_hits_per_sec:.2f}\n"
            f"Capture: {s.capture_ms:.1f} ms\n"
            f"Resize: {s.resize_ms:.1f} ms\n"
            f"Paddle OCR: {s.ocr_ms:.1f} ms\n"
            f"Postprocess: {s.postprocess_ms:.1f} ms\n"
            f"Last OCR frame: {s.last_ocr_frame}\n"
            f"Capture size: {s.capture_size[0]}x{s.capture_size[1]}\n"
            f"OCR image size: {s.preview_size[0]}x{s.preview_size[1]}\n"
            f"OCR chars: {s.text_count}\n"
            f"Process CPU: {s.process_cpu_pct:.1f}%\n"
            f"Process RSS: {s.process_rss_mb:.1f} MB\n"
            f"Process VMS: {s.process_vms_mb:.1f} MB\n"
            f"System mem used: {s.system_mem_used_pct:.1f}%\n"
            f"System mem available: {s.system_mem_available_mb:.0f} MB"
            f"{err}"
        )

    def on_close(self) -> None:
        self.settings.running = False
        self.root.after(100, self.root.destroy)


# -----------------------------
# Main
# -----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paddle PP-OCRv5 cursor OCR benchmark")
    parser.add_argument("--lang", default="en", help="PaddleOCR language, e.g. en, ch")
    parser.add_argument("--ocr-version", default="PP-OCRv5", help="PaddleOCR version, e.g. PP-OCRv5")
    parser.add_argument("--use-doc-orientation-classify", action="store_true")
    parser.add_argument("--use-doc-unwarping", action="store_true")
    parser.add_argument("--use-textline-orientation", action="store_true")
    return parser.parse_args()


def main() -> None:
    if sys.platform != "darwin":
        raise SystemExit("This script is macOS-only because it uses Quartz screen capture.")

    args = parse_args()
    options = PaddleOptions(
        lang=args.lang,
        ocr_version=args.ocr_version,
        use_doc_orientation_classify=args.use_doc_orientation_classify,
        use_doc_unwarping=args.use_doc_unwarping,
        use_textline_orientation=args.use_textline_orientation,
    )

    root = tk.Tk()
    App(root, options)
    root.mainloop()


if __name__ == "__main__":
    main()
