#!/usr/bin/env python3
"""
Paddle PP-OCRv5 cursor-follow OCR + bounding-box benchmark for macOS.

What it does:
- Captures a square region centered around the mouse cursor.
- Optionally captures at full scale, then resizes before OCR.
- Runs PaddleOCR / PP-OCRv5 every Nth captured frame.
- Parses recognized text AND text bounding boxes/polygons.
- Shows a live preview of the exact image sent to OCR, with OCR boxes overlaid.
- Shows OCR text, score, bbox, and performance/memory stats.

Install:
    python3 -m pip install paddleocr paddlepaddle pillow psutil numpy pyobjc-framework-Quartz

Run:
    python3 ppocrv5_cursor_box_profiler.py

Optional:
    python3 ppocrv5_cursor_box_profiler.py --ocr-version PP-OCRv5 --lang en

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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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
    from PIL import Image, ImageDraw, ImageFont, ImageTk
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

Point = Tuple[float, float]
BBox = Tuple[float, float, float, float]


@dataclass
class OCRItem:
    text: str = ""
    score: Optional[float] = None
    polygon: Optional[List[Point]] = None
    bbox: Optional[BBox] = None


@dataclass
class LiveSettings:
    box_size_px: int = 500
    resolution_scale: float = 1.0
    ocr_every_n_frames: int = 30
    target_capture_fps: int = 30
    min_score: float = 0.0
    show_boxes: bool = True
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
    draw_ms: float = 0.0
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
    box_count: int = 0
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


def _to_builtin(x: Any) -> Any:
    """Convert numpy/Paddle-ish containers into plain Python containers where possible."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, dict):
        return {k: _to_builtin(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_to_builtin(v) for v in x)
    if isinstance(x, list):
        return [_to_builtin(v) for v in x]

    # PaddleX Result objects usually expose one of these.
    for method in ("to_dict", "json", "to_json"):
        fn = getattr(x, method, None)
        if callable(fn):
            try:
                return _to_builtin(fn())
            except Exception:
                pass
    return x


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating))


def _is_point(x: Any) -> bool:
    return (
        isinstance(x, (list, tuple))
        and len(x) >= 2
        and _is_number(x[0])
        and _is_number(x[1])
    )


def _parse_polygon(raw: Any) -> Optional[List[Point]]:
    raw = _to_builtin(raw)
    if raw is None:
        return None

    # Polygon shape: [[x,y], [x,y], ...]
    if isinstance(raw, (list, tuple)) and raw and all(_is_point(p) for p in raw):
        return [(float(p[0]), float(p[1])) for p in raw]

    # Flat xyxy box: [x1, y1, x2, y2]
    if isinstance(raw, (list, tuple)) and len(raw) == 4 and all(_is_number(v) for v in raw):
        x1, y1, x2, y2 = [float(v) for v in raw]
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    return None


def _bbox_from_polygon(poly: Optional[List[Point]]) -> Optional[BBox]:
    if not poly:
        return None
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def _dedupe_items(items: List[OCRItem]) -> List[OCRItem]:
    seen = set()
    out: List[OCRItem] = []
    for item in items:
        bbox_key = None
        if item.bbox is not None:
            bbox_key = tuple(round(v, 1) for v in item.bbox)
        key = (item.text.strip(), None if item.score is None else round(item.score, 3), bbox_key)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _extract_items_from_modern_dict(d: Dict[str, Any]) -> List[OCRItem]:
    """Handle PaddleOCR 3.x / PaddleX-style result dictionaries."""
    items: List[OCRItem] = []

    # Common PaddleOCR 3.x keys:
    # rec_texts: ["hello", ...]
    # rec_scores: [0.99, ...]
    # rec_polys: [[[x,y],...], ...]
    # rec_boxes: [[x1,y1,x2,y2], ...]
    # dt_polys: detection polygons
    texts = d.get("rec_texts")
    scores = d.get("rec_scores") or d.get("scores")
    rec_polys = d.get("rec_polys") or d.get("dt_polys") or d.get("polys")
    rec_boxes = d.get("rec_boxes") or d.get("boxes")

    texts = _to_builtin(texts)
    scores = _to_builtin(scores)
    rec_polys = _to_builtin(rec_polys)
    rec_boxes = _to_builtin(rec_boxes)

    if isinstance(texts, list):
        for i, raw_text in enumerate(texts):
            text = str(raw_text).strip() if raw_text is not None else ""
            score = _safe_float(scores[i]) if isinstance(scores, list) and i < len(scores) else None

            poly = None
            if isinstance(rec_polys, list) and i < len(rec_polys):
                poly = _parse_polygon(rec_polys[i])
            if poly is None and isinstance(rec_boxes, list) and i < len(rec_boxes):
                poly = _parse_polygon(rec_boxes[i])

            bbox = _bbox_from_polygon(poly)
            if text or poly:
                items.append(OCRItem(text=text, score=score, polygon=poly, bbox=bbox))

    # Detection-only case: draw boxes even if recognition failed or is disabled.
    if not items:
        dt_polys = _to_builtin(d.get("dt_polys") or d.get("det_polys") or d.get("polys"))
        dt_scores = _to_builtin(d.get("dt_scores") or d.get("det_scores") or d.get("scores"))
        if isinstance(dt_polys, list):
            for i, raw_poly in enumerate(dt_polys):
                poly = _parse_polygon(raw_poly)
                if poly is None:
                    continue
                score = _safe_float(dt_scores[i]) if isinstance(dt_scores, list) and i < len(dt_scores) else None
                items.append(OCRItem(text="", score=score, polygon=poly, bbox=_bbox_from_polygon(poly)))

    return items


def _extract_classic_item(x: Any) -> Optional[OCRItem]:
    """Handle classic PaddleOCR structure: [box, (text, score)]."""
    x = _to_builtin(x)
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        return None

    poly = _parse_polygon(x[0])
    rec = x[1]
    text = ""
    score: Optional[float] = None

    if isinstance(rec, (list, tuple)) and len(rec) >= 1 and isinstance(rec[0], str):
        text = rec[0].strip()
        score = _safe_float(rec[1]) if len(rec) >= 2 else None
    elif isinstance(rec, str):
        text = rec.strip()

    if poly is None and not text:
        return None
    return OCRItem(text=text, score=score, polygon=poly, bbox=_bbox_from_polygon(poly))


def extract_ppocr_items(result: Any) -> Tuple[List[OCRItem], float]:
    """Extract OCR text + boxes from PaddleOCR output. Returns (items, postprocess_ms)."""
    p0 = time.perf_counter()
    root = _to_builtin(result)
    items: List[OCRItem] = []

    def walk(x: Any) -> None:
        if x is None:
            return

        classic = _extract_classic_item(x)
        if classic is not None:
            items.append(classic)
            return

        if isinstance(x, dict):
            modern = _extract_items_from_modern_dict(x)
            if modern:
                items.extend(modern)
                # Still walk nested values because some PaddleX objects wrap useful data under "res".
            for v in x.values():
                walk(v)
            return

        if isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
            return

    walk(root)
    items = _dedupe_items(items)
    post_ms = (time.perf_counter() - p0) * 1000.0
    return items, post_ms


def format_items_for_textbox(items: List[OCRItem], min_score: float = 0.0) -> str:
    visible = []
    for item in items:
        if item.score is not None and item.score < min_score:
            continue
        visible.append(item)

    if not visible:
        return "[No text recognized]"

    lines: List[str] = []
    for idx, item in enumerate(visible, start=1):
        score = "" if item.score is None else f" score={item.score:.3f}"
        bbox = ""
        if item.bbox is not None:
            x1, y1, x2, y2 = item.bbox
            bbox = f" bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})"
        text = item.text if item.text else "[box only]"
        lines.append(f"{idx:02d}.{score}{bbox}  {text}")
    return "\n".join(lines)


def run_paddle_ocr(ocr: PaddleOCR, img: Image.Image) -> Tuple[List[OCRItem], str, float]:
    """Run OCR. Returns (items, formatted_text, postprocess_ms)."""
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

    items, post_ms = extract_ppocr_items(raw)
    text = format_items_for_textbox(items)
    return items, text, post_ms


# -----------------------------
# Overlay drawing
# -----------------------------

def draw_ocr_overlay(img: Image.Image, items: List[OCRItem], min_score: float = 0.0) -> Image.Image:
    """Draw OCR polygons/boxes onto the image sent to PaddleOCR."""
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for idx, item in enumerate(items, start=1):
        if item.score is not None and item.score < min_score:
            continue

        poly = item.polygon
        if poly is None and item.bbox is not None:
            x1, y1, x2, y2 = item.bbox
            poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if not poly:
            continue

        pts = [(int(round(x)), int(round(y))) for x, y in poly]
        closed = pts + [pts[0]]

        # Keep colors explicit here because the whole point is a readable overlay.
        draw.line(closed, fill=(0, 255, 0), width=3)

        label_parts = [str(idx)]
        if item.score is not None:
            label_parts.append(f"{item.score:.2f}")
        if item.text:
            clean = item.text.replace("\n", " ")[:32]
            label_parts.append(clean)
        label = " | ".join(label_parts)

        x0 = max(0, min(p[0] for p in pts))
        y0 = max(0, min(p[1] for p in pts) - 16)

        try:
            tb = draw.textbbox((x0, y0), label, font=font)
            draw.rectangle(tb, fill=(0, 0, 0))
        except Exception:
            draw.rectangle((x0, y0, x0 + max(40, len(label) * 7), y0 + 14), fill=(0, 0, 0))
        draw.text((x0, y0), label, fill=(255, 255, 255), font=font)

    return out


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
        self._last_items: List[OCRItem] = []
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
                min_score = float(self.settings.min_score)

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
                    items, text, post_ms = run_paddle_ocr(self.ocr, ocr_img)
                    o1 = time.perf_counter()

                    self._last_items = items
                    self._last_text = text

                    self.stats.ocr_ms = (o1 - o0) * 1000.0
                    self.stats.postprocess_ms = post_ms
                    self.stats.last_ocr_frame = frame_id
                    self.stats.text_count = sum(len(i.text) for i in items)
                    self.stats.box_count = len([i for i in items if i.polygon is not None or i.bbox is not None])
                    self._ocr_hits += 1

                d0 = time.perf_counter()
                if self.settings.show_boxes:
                    display_img = draw_ocr_overlay(ocr_img, self._last_items, min_score=min_score)
                else:
                    display_img = ocr_img
                d1 = time.perf_counter()
                self.stats.draw_ms = (d1 - d0) * 1000.0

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

                self._safe_put(UIUpdate(image=display_img, text=text, stats=self._copy_stats()))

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
        self.root.title("Paddle PP-OCRv5 Cursor OCR + Boxes Benchmark")
        self.root.geometry("1180x790")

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
        self._add_slider(controls, "Cursor capture box size px", self.box_var, 100, 1800, self.on_box_change)

        self.res_var = tk.IntVar(value=100)
        self._add_slider(controls, "OCR resolution scale %", self.res_var, 10, 250, self.on_res_change)

        self.every_var = tk.IntVar(value=self.settings.ocr_every_n_frames)
        self._add_slider(controls, "Run OCR every N frames", self.every_var, 1, 200, self.on_every_change)

        self.fps_var = tk.IntVar(value=self.settings.target_capture_fps)
        self._add_slider(controls, "Target capture FPS", self.fps_var, 1, 60, self.on_fps_change)

        self.min_score_var = tk.IntVar(value=0)
        self._add_slider(controls, "Min OCR score % shown", self.min_score_var, 0, 100, self.on_min_score_change)

        self.show_boxes_var = tk.BooleanVar(value=self.settings.show_boxes)
        ttk.Checkbutton(
            controls,
            text="Draw OCR boxes",
            variable=self.show_boxes_var,
            command=self.on_show_boxes_change,
        ).pack(anchor="w", pady=(4, 8))

        ttk.Separator(controls).pack(fill="x", pady=12)

        ttk.Label(controls, text="Stats", font=("Helvetica", 16, "bold")).pack(anchor="w", pady=(0, 8))
        self.stats_var = tk.StringVar(value="Loading PaddleOCR model…")
        ttk.Label(controls, textvariable=self.stats_var, justify="left", width=46).pack(anchor="w")

        ttk.Label(
            controls,
            text=(
                "Reality check:\n"
                "This detects text boxes + text using PP-OCRv5.\n"
                "On macOS stock Paddle is CPU-bound.\n"
                "For blurry text, increase capture box size\n"
                "and/or OCR resolution scale."
            ),
            foreground="#666666",
            justify="left",
            wraplength=350,
        ).pack(anchor="w", pady=(16, 0))

        preview_frame = ttk.LabelFrame(main, text="Image sent to Paddle PP-OCRv5, with OCR boxes", padding=8)
        preview_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(preview_frame, anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        text_frame = ttk.LabelFrame(main, text="Paddle PP-OCRv5 output: score, bbox, text", padding=8)
        text_frame.grid(row=1, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self.text_box = ScrolledText(text_frame, wrap="word", height=10)
        self.text_box.grid(row=0, column=0, sticky="nsew")
        self.text_box.insert("1.0", "Move your cursor over text. OCR boxes and text will appear here.\n")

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

    def on_min_score_change(self) -> None:
        self.settings.min_score = max(0.0, min(1.0, float(self.min_score_var.get()) / 100.0))

    def on_show_boxes_change(self) -> None:
        self.settings.show_boxes = bool(self.show_boxes_var.get())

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
        max_w, max_h = 820, 460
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
            f"Draw boxes: {s.draw_ms:.1f} ms\n"
            f"Last OCR frame: {s.last_ocr_frame}\n"
            f"Capture size: {s.capture_size[0]}x{s.capture_size[1]}\n"
            f"OCR image size: {s.preview_size[0]}x{s.preview_size[1]}\n"
            f"OCR boxes: {s.box_count}\n"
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
    parser = argparse.ArgumentParser(description="Paddle PP-OCRv5 cursor OCR + boxes benchmark")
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
