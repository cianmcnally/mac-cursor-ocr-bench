#!/usr/bin/env python3
"""
Apple Vision OCR cursor-follow benchmark for macOS.

What it does:
- Captures a square region centered around the mouse cursor.
- Lets you change the capture box size live.
- Lets you downscale/upscale the OCR input size live.
- Runs Apple Vision OCR every Nth captured frame.
- Shows a live preview of the exact image sent to OCR.
- Shows OCR text output and performance/memory stats.

Install:
    python3 -m pip install pyobjc-framework-Quartz pyobjc-framework-Vision pyobjc-framework-Cocoa pillow psutil

Run:
    python3 apple_vision_cursor_ocr_benchmark.py

macOS permissions needed:
- Screen Recording permission for Terminal / Python / VS Code, depending how you run it.
- Accessibility is NOT required just to track the cursor with Quartz, but may be useful for other automation.

Notes:
- Apple Vision OCR may use CPU/GPU/ANE internally, but macOS does not expose clean per-process Vision GPU/ANE usage to Python through a public API.
- This app reports process RSS memory, system memory, process CPU, capture latency, OCR latency, and effective FPS.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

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
    import Vision
except Exception as e:
    raise SystemExit(
        "Missing Vision PyObjC bridge. Install with: python3 -m pip install pyobjc-framework-Vision"
    ) from e

try:
    from Foundation import NSArray
except Exception:
    NSArray = None  # type: ignore

try:
    from PIL import Image, ImageTk
except Exception as e:
    raise SystemExit("Missing Pillow. Install with: python3 -m pip install pillow") from e


# -----------------------------
# Data models
# -----------------------------

@dataclass
class LiveSettings:
    box_size_px: int = 500
    resolution_scale: float = 1.0
    ocr_every_n_frames: int = 30
    target_capture_fps: int = 30
    recognition_level: str = "fast"  # "fast" or "accurate"
    min_text_height: float = 0.01
    use_language_correction: bool = False
    running: bool = True


@dataclass
class PerfStats:
    frame_id: int = 0
    capture_ms: float = 0.0
    resize_ms: float = 0.0
    ocr_ms: float = 0.0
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
    """Return cursor position in global display coordinates."""
    event = Quartz.CGEventCreate(None)
    point = Quartz.CGEventGetLocation(event)
    return float(point.x), float(point.y)


def get_display_bounds_for_point(x: float, y: float):
    """Find the display containing the point; fallback to main display."""
    max_displays = 16
    err, displays, count = Quartz.CGGetDisplaysWithPoint(
        Quartz.CGPointMake(x, y), max_displays, None, None
    )
    # PyObjC signatures vary, so fallback if the bridge returns something unexpected.
    try:
        if count and displays:
            display_id = displays[0]
        else:
            display_id = Quartz.CGMainDisplayID()
    except Exception:
        display_id = Quartz.CGMainDisplayID()
    return Quartz.CGDisplayBounds(display_id)


def clamp_crop_rect_around_cursor(box_size: int) -> Quartz.CGRect:
    """Create a crop rect centered around cursor, clamped to the current display bounds."""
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

    # Clamp within the display that contains the cursor.
    x = max(bx, min(x, bx + bw - size))
    y = max(by, min(y, by + bh - size))

    return Quartz.CGRectMake(x, y, size, size)


def cgimage_to_pil(cg_image) -> Image.Image:
    """Convert CGImage to PIL RGB image."""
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

    # On little-endian premultiplied-first, memory layout is usually BGRA.
    img = Image.frombuffer("RGBA", (width, height), bytes(raw), "raw", "BGRA", 0, 1)
    return img.convert("RGB")


def capture_cursor_box(box_size: int) -> Image.Image:
    """Capture the square region around the cursor as a PIL RGB image."""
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
    """Resize the captured image before OCR to benchmark resolution impact."""
    scale = max(0.1, min(float(scale), 2.0))
    if abs(scale - 1.0) < 1e-3:
        return img

    w, h = img.size
    nw = max(16, int(w * scale))
    nh = max(16, int(h * scale))
    resample = Image.Resampling.LANCZOS if scale >= 1.0 else Image.Resampling.BILINEAR
    return img.resize((nw, nh), resample)


# -----------------------------
# Apple Vision OCR
# -----------------------------

def pil_to_cgimage(img: Image.Image):
    """Convert PIL RGB image to CGImage for Vision."""
    if img.mode != "RGB":
        img = img.convert("RGB")

    width, height = img.size
    data = img.tobytes()
    provider = Quartz.CGDataProviderCreateWithData(None, data, len(data), None)
    color_space = Quartz.CGColorSpaceCreateDeviceRGB()
    cg_image = Quartz.CGImageCreate(
        width,
        height,
        8,
        24,
        width * 3,
        color_space,
        Quartz.kCGImageAlphaNone | Quartz.kCGBitmapByteOrderDefault,
        provider,
        None,
        False,
        Quartz.kCGRenderingIntentDefault,
    )
    if cg_image is None:
        raise RuntimeError("Could not convert PIL image to CGImage")
    return cg_image


def apple_vision_ocr(
    img: Image.Image,
    recognition_level: str = "fast",
    min_text_height: float = 0.01,
    use_language_correction: bool = False,
) -> str:
    """Run Apple Vision OCR and return recognized text."""
    cg_image = pil_to_cgimage(img)

    request = Vision.VNRecognizeTextRequest.alloc().init()

    if recognition_level == "accurate":
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    else:
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)

    request.setUsesLanguageCorrection_(bool(use_language_correction))
    request.setMinimumTextHeight_(float(min_text_height))

    # You can uncomment this if you only want English. Leaving it unset lets Vision auto-handle more cases.
    # request.setRecognitionLanguages_(["en-US"])

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, {})
    ok, err = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(f"Vision OCR failed: {err}")

    observations = request.results() or []
    lines: List[str] = []

    for obs in observations:
        try:
            candidates = obs.topCandidates_(1)
            if candidates and len(candidates) > 0:
                lines.append(str(candidates[0].string()))
        except Exception:
            continue

    return "\n".join(lines).strip()


# -----------------------------
# Benchmark worker
# -----------------------------

class CaptureOCRWorker:
    def __init__(self, settings: LiveSettings, out_q: queue.Queue[UIUpdate]):
        self.settings = settings
        self.out_q = out_q
        self.proc = psutil.Process(os.getpid())
        self.proc.cpu_percent(interval=None)
        self.stats = PerfStats()
        self._fps_t0 = time.perf_counter()
        self._fps_frames = 0
        self._ocr_t0 = time.perf_counter()
        self._ocr_hits = 0
        self._last_text = ""

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run, name="CaptureOCRWorker", daemon=True)
        t.start()
        return t

    def run(self) -> None:
        while self.settings.running:
            loop_start = time.perf_counter()
            self.stats.error = ""
            self.stats.frame_id += 1
            frame_id = self.stats.frame_id

            try:
                # Snapshot settings at frame start so sliders can move safely.
                box_size = int(self.settings.box_size_px)
                scale = float(self.settings.resolution_scale)
                every_n = max(1, int(self.settings.ocr_every_n_frames))
                target_fps = max(1, int(self.settings.target_capture_fps))
                rec_level = self.settings.recognition_level
                min_text_height = float(self.settings.min_text_height)
                use_lang_correction = bool(self.settings.use_language_correction)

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
                if ran_ocr:
                    o0 = time.perf_counter()
                    text = apple_vision_ocr(
                        ocr_img,
                        recognition_level=rec_level,
                        min_text_height=min_text_height,
                        use_language_correction=use_lang_correction,
                    )
                    o1 = time.perf_counter()
                    self.stats.ocr_ms = (o1 - o0) * 1000.0
                    self.stats.last_ocr_frame = frame_id
                    self.stats.text_count = len(text)
                    self._last_text = text
                    self._ocr_hits += 1
                else:
                    text = None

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

                # Don't send a full preview every single high-FPS frame if Tk falls behind.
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
        # Keep only recent UI updates so Tk does not lag behind.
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
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Apple Vision Cursor OCR Benchmark")
        self.root.geometry("1120x760")

        self.settings = LiveSettings()
        self.q: queue.Queue[UIUpdate] = queue.Queue(maxsize=5)
        self.worker = CaptureOCRWorker(self.settings, self.q)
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
        self._add_slider(
            controls,
            "Cursor capture box size px",
            self.box_var,
            100,
            1400,
            self.on_box_change,
        )

        self.res_var = tk.IntVar(value=100)
        self._add_slider(
            controls,
            "OCR resolution scale %",
            self.res_var,
            10,
            200,
            self.on_res_change,
        )

        self.every_var = tk.IntVar(value=self.settings.ocr_every_n_frames)
        self._add_slider(
            controls,
            "Run OCR every N frames",
            self.every_var,
            1,
            200,
            self.on_every_change,
        )

        self.fps_var = tk.IntVar(value=self.settings.target_capture_fps)
        self._add_slider(
            controls,
            "Target capture FPS",
            self.fps_var,
            1,
            60,
            self.on_fps_change,
        )

        ttk.Label(controls, text="Recognition level").pack(anchor="w", pady=(12, 2))
        self.recognition_var = tk.StringVar(value=self.settings.recognition_level)
        rec_box = ttk.Combobox(
            controls,
            textvariable=self.recognition_var,
            values=["fast", "accurate"],
            state="readonly",
            width=18,
        )
        rec_box.pack(anchor="w", fill="x")
        rec_box.bind("<<ComboboxSelected>>", self.on_recognition_change)

        self.lang_correction_var = tk.BooleanVar(value=self.settings.use_language_correction)
        ttk.Checkbutton(
            controls,
            text="Use language correction",
            variable=self.lang_correction_var,
            command=self.on_lang_correction_change,
        ).pack(anchor="w", pady=(10, 0))

        self.min_text_var = tk.IntVar(value=int(self.settings.min_text_height * 1000))
        self._add_slider(
            controls,
            "Min text height x1000",
            self.min_text_var,
            1,
            80,
            self.on_min_text_change,
        )

        ttk.Separator(controls).pack(fill="x", pady=12)

        ttk.Label(controls, text="Stats", font=("Helvetica", 16, "bold")).pack(anchor="w", pady=(0, 8))
        self.stats_var = tk.StringVar(value="Starting…")
        ttk.Label(controls, textvariable=self.stats_var, justify="left", width=42).pack(anchor="w")

        ttk.Label(
            controls,
            text=(
                "GPU / ANE note:\n"
                "Vision may use Apple accelerators internally,\n"
                "but Python cannot read clean per-process\n"
                "Vision GPU/ANE usage via public macOS APIs."
            ),
            foreground="#666666",
            justify="left",
            wraplength=310,
        ).pack(anchor="w", pady=(16, 0))

        preview_frame = ttk.LabelFrame(main, text="Image sent to Apple Vision OCR", padding=8)
        preview_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(preview_frame, anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        text_frame = ttk.LabelFrame(main, text="Apple Vision OCR output", padding=8)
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

    def on_recognition_change(self, _event=None) -> None:
        self.settings.recognition_level = self.recognition_var.get()

    def on_lang_correction_change(self) -> None:
        self.settings.use_language_correction = bool(self.lang_correction_var.get())

    def on_min_text_change(self) -> None:
        self.settings.min_text_height = max(0.001, float(self.min_text_var.get()) / 1000.0)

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
        # Keep preview fitting the UI without changing OCR input itself.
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
            f"OCR: {s.ocr_ms:.1f} ms\n"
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


def main() -> None:
    if sys.platform != "darwin":
        raise SystemExit("This script is macOS-only because it uses Quartz and Apple Vision.")

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
