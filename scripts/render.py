#!/usr/bin/env python3
"""Overlay 1-3 hand-drawn happy wiggling doodle puppies (#看见小狗的样子烦恼就走了)
onto any user-supplied photo or video, outputting a single H.264 MP4.

Sandbox-ready pure offline implementation:
- Uses OpenCV (cv2) natively when available for fast C++ resizing/blur, CIE Lab
  saliency, Haar face/pet-face & HOG person protection, Canny+HoughLinesP
  structural ledge detection, and inter-frame video motion avoidance; cleanly
  falls back to pure Pillow + NumPy if cv2 is unavailable.
- Content-aware automatic placement (no fixed coordinates, defaulting cleanly
  to 1 dog on ordinary scenes and scaling to 2-3 only on truly spacious scenes)
- Explicit multi-dog placement via --dogs JSON or repeatable --dog flags (max 3)
- Per-dog scale, anchor (flush bottom-center perch), flip, phase offset, speed,
  local median-luminance adaptive color/shadow, and opacity
- Exact 30fps seamless 1.0s wiggle loop, beat-synced intro hold, and
  reference/original/mixed/muted audio modes
- Clean single-MP4 output only (no contact sheets, cover images, or reports)
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

SKILL_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = SKILL_DIR / "assets"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".flv", ".wmv", ".ts", ".mts", ".gif"}
VALID_ANCHORS = ("center", "bottom-center", "top-center")
MAX_DOGS_LIMIT = 3
MAX_IMAGE_FRAME_CACHE = 60


@dataclass
class DogSpec:
    x: float
    y: float
    scale: Optional[float] = None  # None = 'auto' (OpenCV local pocket sizing 0.55..1.45)
    anchor: str = "center"
    flip: bool = False
    offset: float = 0.0
    speed: float = 1.0
    color: str = "auto"
    opacity: float = 1.0
    shadow: str = "auto"


@dataclass
class PreparedDog:
    spec: DogSpec
    left_x: int
    top_y: int
    sprite_w: int
    sprite_h: int
    color_rgb: Tuple[int, int, int]
    opacity: float
    shadow_strength: float
    alphas: list[np.ndarray]
    shadows: list[Optional[np.ndarray]]


def find_ffmpeg() -> str:
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    env_ff = os.environ.get("FFMPEG_BINARY") or os.environ.get("IMAGEIO_FFMPEG_EXE")
    if env_ff and os.path.isfile(env_ff):
        return env_ff

    for candidate in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg"):
        if os.path.isfile(candidate):
            return candidate

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass

    repo_root = SKILL_DIR.parent.parent.parent
    for pattern in (
        str(repo_root / ".venv*" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
        str(repo_root / ".venv*" / "lib" / "python*" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
    ):
        matches = sorted(glob.glob(pattern))
        for m in matches:
            if os.path.isfile(m):
                return m

    raise FileNotFoundError("FFmpeg binary not found on PATH or standard locations.")


def detect_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        if ext == ".gif":
            try:
                with Image.open(path) as im:
                    if getattr(im, "n_frames", 1) <= 1:
                        return "image"
            except Exception:
                pass
        return "video"
    try:
        with Image.open(path) as im:
            im.verify()
        return "image"
    except Exception:
        return "video"


def parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on", "flip"):
        return True
    if s in ("0", "false", "no", "n", "off", ""):
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def parse_scale_opt(val: Any) -> Optional[float]:
    """Parse scale as 'auto'/None or explicit float clamped to [0.25, 3.0]."""
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in ("", "auto"):
        return None
    return float(np.clip(float(val), 0.25, 3.0))


def parse_hex_color(color_str: str) -> Tuple[int, int, int]:
    s = color_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {color_str!r}. Expected #RRGGBB.")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def parse_aspect(aspect: str) -> Optional[Tuple[int, int]]:
    a = aspect.strip().lower()
    if a in ("", "original", "auto", "keep"):
        return None
    m = re.match(r"^(\d+)\s*[:x/]\s*(\d+)$", a)
    if not m:
        raise ValueError(f"Invalid --aspect value: {aspect!r}. Use original, 9:16, 3:4, 1:1, or 16:9.")
    return int(m.group(1)), int(m.group(2))


def compute_target_geometry(
    src_w: int,
    src_h: int,
    aspect: Optional[Tuple[int, int]],
    max_size: int,
) -> Tuple[int, int, int, int, int, int]:
    """Return (crop_x, crop_y, crop_w, crop_h, out_w, out_h) with even out_w/out_h."""
    crop_x, crop_y, crop_w, crop_h = 0, 0, src_w, src_h
    if aspect is not None:
        aw, ah = aspect
        target_ratio = aw / ah
        src_ratio = src_w / src_h
        if src_ratio > target_ratio:
            crop_w = int(round(src_h * target_ratio))
            crop_x = max(0, (src_w - crop_w) // 2)
        else:
            crop_h = int(round(src_w / target_ratio))
            crop_y = max(0, (src_h - crop_h) // 2)

    out_w, out_h = crop_w, crop_h
    if max_size and max_size > 0 and max(out_w, out_h) > max_size:
        scale = max_size / float(max(out_w, out_h))
        out_w = int(round(out_w * scale))
        out_h = int(round(out_h * scale))

    out_w = max(64, (out_w // 2) * 2)
    out_h = max(64, (out_h // 2) * 2)
    return crop_x, crop_y, crop_w, crop_h, out_w, out_h


def probe_media_with_ffmpeg(ffmpeg: str, path: Path) -> dict:
    """Probe video dimensions (post-autorotation), fps, duration, and audio presence using ffmpeg only."""
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(path),
        "-vframes",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_text = proc.stderr.decode("utf-8", errors="replace")

    w, h = 0, 0
    if proc.stdout:
        with Image.open(io.BytesIO(proc.stdout)) as im:
            w, h = im.size
    if w == 0 or h == 0:
        m_dim = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr_text)
        if m_dim:
            w, h = int(m_dim.group(1)), int(m_dim.group(2))
        else:
            raise RuntimeError(f"Could not read video dimensions from {path}.\n{stderr_text[-800:]}")

    dur = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))

    fps = 30.0
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr_text)
    if m_fps:
        fps = float(m_fps.group(1))
    else:
        m_tbr = re.search(r"(\d+(?:\.\d+)?)\s*tbr", stderr_text)
        if m_tbr:
            fps = float(m_tbr.group(1))
    fps = max(1.0, min(120.0, fps))

    has_audio = bool(re.search(r"Stream #\d+:\d+.*?Audio:", stderr_text))
    return {"width": w, "height": h, "duration": dur, "fps": fps, "has_audio": has_audio}


def probe_audio_duration(ffmpeg: str, path: Path) -> float:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    text = proc.stderr.decode("utf-8", errors="replace")
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m_dur:
        return int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    return 0.0


def sample_video_frames(
    ffmpeg: str,
    input_path: Path,
    crop_filter: str,
    out_w: int,
    out_h: int,
    effective_dur: float,
) -> list[np.ndarray]:
    """Sample up to 4 representative RGB frames spread across the clip."""
    if effective_dur > 0.8:
        ratios = (0.15, 0.40, 0.65, 0.85)
        seek_times = [min(max(0.0, effective_dur * r), max(0.0, effective_dur - 0.08)) for r in ratios]
    else:
        seek_times = [0.0]

    expected_bytes = out_w * out_h * 3
    frames: list[np.ndarray] = []
    for seek_t in seek_times:
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{seek_t:.3f}", "-i", str(input_path)]
        if crop_filter:
            cmd += ["-vf", crop_filter]
        cmd += ["-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if len(proc.stdout) == expected_bytes:
            frames.append(np.frombuffer(proc.stdout, dtype=np.uint8).reshape(out_h, out_w, 3).copy())
    if not frames:
        frames.append(np.full((out_h, out_w, 3), 80, dtype=np.uint8))
    return frames


def resize_alpha_sharp(alpha_u8: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize single-channel uint8 alpha with edge-preserving sharpness (OpenCV fast path + Pillow fallback)."""
    src_h, _ = alpha_u8.shape
    scale_ratio = target_h / float(src_h)
    if cv2 is not None:
        interp = cv2.INTER_AREA if scale_ratio < 0.95 else cv2.INTER_CUBIC
        resized = cv2.resize(alpha_u8.astype(np.float32) / 255.0, (target_w, target_h), interpolation=interp)
    else:
        resample = Image.Resampling.BOX if scale_ratio < 0.95 else Image.Resampling.BICUBIC
        resized_im = Image.fromarray(alpha_u8, mode="L").resize((target_w, target_h), resample=resample)
        resized = np.asarray(resized_im, dtype=np.float32) / 255.0
    resized = np.clip(resized, 0.0, 1.0)
    if scale_ratio > 1.12:
        k = 1.0 + 0.58 * min(scale_ratio - 1.0, 2.2)
        resized = np.clip((resized - 0.5) * k + 0.5, 0.0, 1.0)
    return resized


def blur_alpha_map(alpha_f: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-blur a [0, 1] float32 alpha map (OpenCV fast path + Pillow fallback)."""
    sig = max(0.5, float(sigma))
    if cv2 is not None:
        return cv2.GaussianBlur(alpha_f, (0, 0), sigmaX=sig, sigmaY=sig)
    u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    blurred = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=sig))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def compute_placement(
    frame_w: int,
    frame_h: int,
    sprite_w: int,
    sprite_h: int,
    x_norm: float,
    y_norm: float,
    anchor: str,
    base_bottom_ratio: float = 0.945,
) -> Tuple[int, int]:
    """Return (left_x, top_y) in pixel coordinates.

    For bottom-center, aligns the visible puppy bottom outline (base_bottom_ratio * sprite_h)
    directly onto y_norm so the puppy sits flush on ledges, shoulders, tables, or horizons.
    """
    cx = int(round(x_norm * frame_w))
    ay = int(round(y_norm * frame_h))
    left_x = cx - sprite_w // 2
    if anchor == "bottom-center":
        top_y = ay - int(round(sprite_h * base_bottom_ratio))
    elif anchor == "top-center":
        top_y = ay
    else:  # center
        top_y = ay - sprite_h // 2
    return left_x, top_y


def sample_region_luma(frames: Sequence[np.ndarray], left_x: int, top_y: int, w: int, h: int) -> float:
    """Compute representative local background luminance behind the visible puppy strokes.

    Uses the median luminance over the visible interior (excluding bottom transparent margin
    so a dark ledge under a bottom-center perched puppy does not skew bright sky luma).
    """
    lumas: list[float] = []
    vis_y_end = top_y + max(1, int(round(h * 0.92)))
    vis_x_pad = int(round(w * 0.08))
    for rgb_frame in frames:
        fh, fw = rgb_frame.shape[:2]
        x0 = max(0, left_x + vis_x_pad)
        y0 = max(0, top_y + int(round(h * 0.06)))
        x1 = min(fw, left_x + w - vis_x_pad)
        y1 = min(fh, vis_y_end)
        if x1 <= x0 or y1 <= y0:
            x0, y0 = max(0, left_x), max(0, top_y)
            x1, y1 = min(fw, left_x + w), min(fh, top_y + h)
        if x1 <= x0 or y1 <= y0:
            lumas.append(128.0)
            continue
        patch = rgb_frame[y0:y1, x0:x1].astype(np.float32)
        luma = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        lumas.append(float(np.median(luma)))
    if not lumas:
        return 128.0
    return float(np.percentile(lumas, 75))


def _integral(arr: np.ndarray) -> np.ndarray:
    """2D summed-area table with 1-pixel zero top/left border."""
    if cv2 is not None:
        return cv2.integral(arr.astype(np.float32))
    h, w = arr.shape
    out = np.zeros((h + 1, w + 1), dtype=np.float64)
    out[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    return out


def _box_mean(integ: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    area = max(1, (x1 - x0) * (y1 - y0))
    total = float(integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0])
    return total / float(area)


def _box_mean_map(arr: np.ndarray, ksize: int) -> np.ndarray:
    """Fast box filter over a 2D float32 array."""
    if cv2 is not None:
        return cv2.boxFilter(arr.astype(np.float32), cv2.CV_32F, (ksize, ksize))
    h, w = arr.shape
    r = max(1, ksize // 2)
    padded = np.pad(arr.astype(np.float64), ((r, r), (r, r)), mode="edge")
    integ = _integral(padded)
    y0 = np.arange(h)[:, None]
    y1 = y0 + (2 * r + 1)
    x0 = np.arange(w)[None, :]
    x1 = x0 + (2 * r + 1)
    sums = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
    return (sums / float((2 * r + 1) ** 2)).astype(np.float32)


def _blur3x3(arr: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.GaussianBlur(arr.astype(np.float32), (3, 3), 0.8)
    p = np.pad(arr.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    v = 0.25 * p[:-2, :] + 0.5 * p[1:-1, :] + 0.25 * p[2:, :]
    return (0.25 * v[:, :-2] + 0.5 * v[:, 1:-1] + 0.25 * v[:, 2:]).astype(np.float32)


def _sobel3x3(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if cv2 is not None:
        a = arr.astype(np.float32)
        return cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    p = np.pad(arr.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    gx = -p[:-2, :-2] + p[:-2, 2:] - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:] - p[2:, :-2] + p[2:, 2:]
    gy = -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:] + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    return gx, gy


def _dilate_vertical(arr: np.ndarray, ksize: int = 5) -> np.ndarray:
    if cv2 is not None:
        return cv2.dilate(arr.astype(np.float32), np.ones((ksize, 1), dtype=np.uint8))
    h = arr.shape[0]
    r = ksize // 2
    p = np.pad(arr, ((r, r), (0, 0)), mode="constant", constant_values=0.0)
    return np.maximum.reduce([p[i : i + h, :] for i in range(ksize)])


def _load_cascades() -> list[Tuple[Any, int, bool]]:
    """Load OpenCV Haar cascades for human faces, profile faces, and cat faces."""
    if cv2 is None or not hasattr(cv2, "data") or not getattr(cv2.data, "haarcascades", None):
        return []
    base = Path(cv2.data.haarcascades)
    specs = [
        ("haarcascade_frontalface_alt2.xml", 5, False),
        ("haarcascade_frontalface_default.xml", 7, False),
        ("haarcascade_profileface.xml", 6, True),
        ("haarcascade_frontalcatface_extended.xml", 6, False),
    ]
    loaded: list[Tuple[Any, int, bool]] = []
    for fname, min_neighbors, check_flipped in specs:
        p = base / fname
        if not p.is_file():
            continue
        clf = cv2.CascadeClassifier(str(p))
        if not clf.empty():
            loaded.append((clf, min_neighbors, check_flipped))
    return loaded


def _load_hog_people() -> Optional[Any]:
    """Load OpenCV default HOG full-body people detector when available."""
    if cv2 is None:
        return None
    try:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        return hog
    except Exception:
        return None


def _spectral_residual_saliency(gray_u8: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Fast Hou & Zhang (2007) Spectral Residual visual saliency in [0, 1]."""
    if cv2 is not None:
        small = cv2.resize(gray_u8, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    else:
        small = np.asarray(
            Image.fromarray(gray_u8, mode="L").resize((64, 64), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
    fft = np.fft.fft2(small)
    log_amp = np.log(np.abs(fft) + 1e-6)
    phase = np.angle(fft)
    avg_log_amp = _box_mean_map(log_amp.astype(np.float32), 3)
    residual = log_amp - avg_log_amp
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    if cv2 is not None:
        sal_up = cv2.resize(
            cv2.GaussianBlur(sal.astype(np.float32), (9, 9), 2.5), (out_w, out_h), interpolation=cv2.INTER_LINEAR
        )
    else:
        sal_max = float(np.max(sal))
        if sal_max < 1e-9:
            return np.zeros((out_h, out_w), dtype=np.float32)
        sal_u8 = np.clip(np.round((sal / sal_max) * 255.0), 0, 255).astype(np.uint8)
        sal_im = Image.fromarray(sal_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=2.5))
        sal_up = np.asarray(sal_im.resize((out_w, out_h), resample=Image.Resampling.BILINEAR), dtype=np.float32)
    hi = float(np.percentile(sal_up, 98.5))
    lo = float(np.percentile(sal_up, 10.0))
    if hi - lo < 1e-6:
        return np.zeros((out_h, out_w), dtype=np.float32)
    return np.clip((sal_up - lo) / (hi - lo), 0.0, 1.0)


def _rgb_to_perceptual(small_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 to CIE Lab via OpenCV (or opponent space fallback)."""
    if cv2 is not None:
        return cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    rgb_f = small_rgb.astype(np.float32)
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack([lum, 0.7 * (r - g), 0.5 * (0.5 * (r + g) - b)], axis=2)


def _detect_hough_horizontal_ledges(gray_u8: np.ndarray) -> np.ndarray:
    """Detect clean structural horizontal ledges (window bars, railings, horizons, tables) via Canny+HoughLinesP."""
    wh, ww = gray_u8.shape
    ledge_map = np.zeros((wh, ww), dtype=np.float32)
    if cv2 is None:
        return ledge_map
    edges = cv2.Canny(cv2.GaussianBlur(gray_u8, (5, 5), 1.0), 50, 140)
    min_len = max(24, int(round(ww * 0.11)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=32, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return ledge_map
    for line in lines[:, 0]:
        x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if dx >= min_len and dy <= dx * 0.14:  # within ~8 degrees of horizontal
            cv2.line(ledge_map, (x1, y1), (x2, y2), 1.0, thickness=5)
    return ledge_map


def _find_head_crown_y(gy_abs: np.ndarray, fx: int, fy: int, fbw: int, fbh: int) -> Optional[int]:
    """Locate the hair/hat top edge directly above a detected face."""
    wh, ww = gy_abs.shape
    x0 = max(0, int(round(fx + 0.20 * fbw)))
    x1 = min(ww, int(round(fx + 0.80 * fbw)))
    y_bot = max(1, int(round(fy - 0.08 * fbh)))
    y_top = max(0, int(round(fy - 0.85 * fbh)))
    if y_bot <= y_top + 4 or x1 <= x0:
        return None
    profile = gy_abs[y_top:y_bot, x0:x1].mean(axis=1)
    best_rel = int(np.argmax(profile))
    if float(profile[best_rel]) < 35.0:
        return None
    return y_top + best_rel


def _analyze_content_maps(sample_frames: Sequence[np.ndarray]) -> Tuple[int, int, dict[str, np.ndarray]]:
    """Analyze sampled RGB frames to build face/person protection, clutter, saliency, ledge, motion, and luma maps."""
    fh, fw = sample_frames[0].shape[:2]
    max_side = 480
    if max(fw, fh) > max_side:
        ratio = max_side / float(max(fw, fh))
        ww = max(64, int(round(fw * ratio)))
        wh = max(64, int(round(fh * ratio)))
    else:
        ww, wh = fw, fh

    cascades = _load_cascades()
    hog = _load_hog_people()
    min_face = max(20, int(round(min(ww, wh) * 0.045)))
    std_k = max(7, int(round(min(ww, wh) * 0.032)) | 1)

    hard_face = np.zeros((wh, ww), dtype=np.float32)
    soft_protect = np.zeros((wh, ww), dtype=np.float32)
    busy_agg = np.zeros((wh, ww), dtype=np.float32)
    sal_agg = np.zeros((wh, ww), dtype=np.float32)
    horiz_agg = np.zeros((wh, ww), dtype=np.float32)
    motion_agg = np.zeros((wh, ww), dtype=np.float32)
    luma_acc = np.zeros((wh, ww), dtype=np.float32)
    prev_gray_blur: Optional[np.ndarray] = None

    for rgb in sample_frames:
        if (ww, wh) != (fw, fh):
            if cv2 is not None:
                small_rgb = cv2.resize(rgb, (ww, wh), interpolation=cv2.INTER_AREA)
            else:
                small_rgb = np.asarray(
                    Image.fromarray(rgb, mode="RGB").resize((ww, wh), resample=Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
        else:
            small_rgb = rgb

        if cv2 is not None:
            gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
            luma = gray.astype(np.float32)
        else:
            rgb_f = small_rgb.astype(np.float32)
            luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
            gray = np.clip(np.round(luma), 0, 255).astype(np.uint8)
        luma_acc += luma

        # 0. Video inter-frame motion map (avoids moving people/vehicles in video clips)
        cur_blur = _blur3x3(luma)
        if prev_gray_blur is not None:
            diff = np.abs(cur_blur - prev_gray_blur)
            motion_agg = np.maximum(motion_agg, np.clip((diff - 8.0) / 42.0, 0.0, 1.0))
        prev_gray_blur = cur_blur

        # 1. Local gradients & clutter
        gx, gy = _sobel3x3(cur_blur)
        gy_abs = np.abs(gy)
        grad = np.hypot(gx, gy)
        grad_norm = np.clip(grad / 80.0, 0.0, 1.0)

        mean_g = _box_mean_map(luma, std_k)
        mean_sq = _box_mean_map(luma * luma, std_k)
        local_std = np.sqrt(np.maximum(0.0, mean_sq - mean_g * mean_g))
        std_norm = np.clip(local_std / 38.0, 0.0, 1.0)

        busy = np.clip(0.55 * grad_norm + 0.45 * std_norm, 0.0, 1.0)
        busy_agg = np.maximum(busy_agg, busy)

        # 2. Face / pet-face + HOG full-body person protection (OpenCV)
        if cascades and cv2 is not None:
            eq_gray = cv2.equalizeHist(gray)
            for clf, min_nb, check_flipped in cascades:
                boxes = clf.detectMultiScale(
                    eq_gray, scaleFactor=1.12, minNeighbors=min_nb, minSize=(min_face, min_face)
                )
                det_list = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes] if len(boxes) else []
                if check_flipped:
                    flipped = eq_gray[:, ::-1]
                    fboxes = clf.detectMultiScale(
                        flipped, scaleFactor=1.12, minNeighbors=min_nb, minSize=(min_face, min_face)
                    )
                    if len(fboxes):
                        for x, y, w, h in fboxes:
                            det_list.append((ww - int(x) - int(w), int(y), int(w), int(h)))
                for fx, fy, fbw, fbh in det_list:
                    if fbw > 0.85 * ww and fbh > 0.85 * wh:
                        continue
                    crown_y = _find_head_crown_y(gy_abs, fx, fy, fbw, fbh)
                    hx0 = max(0, int(round(fx - 0.35 * fbw)))
                    hx1 = min(ww, int(round(fx + 1.35 * fbw)))
                    hy0_default = max(0, int(round(fy - 0.50 * fbh)))
                    hy0 = max(hy0_default, crown_y + 2) if crown_y is not None else hy0_default
                    hy1 = min(wh, int(round(fy + 1.55 * fbh)))
                    hard_face[hy0:hy1, hx0:hx1] = 1.0
                    soft_protect[hy0:hy1, hx0:hx1] = 1.0

                    bx0 = max(0, int(round(fx - 0.65 * fbw)))
                    bx1 = min(ww, int(round(fx + 1.65 * fbw)))
                    by0 = hy1
                    by1 = min(wh, int(round(fy + 3.0 * fbh)))
                    if by1 > by0 and bx1 > bx0:
                        soft_protect[by0:by1, bx0:bx1] = np.maximum(soft_protect[by0:by1, bx0:bx1], 0.45)

        if hog is not None and ww >= 96 and wh >= 140:
            try:
                rects, weights = hog.detectMultiScale(small_rgb, winStride=(8, 8), padding=(8, 8), scale=1.08)
                for (px, py, pw, ph), wt in zip(rects, weights):
                    if float(wt) < 0.75 or (pw > 0.85 * ww and ph > 0.85 * wh):
                        continue
                    px0, py0 = max(0, int(px)), max(0, int(py))
                    px1, py1 = min(ww, int(px + pw)), min(wh, int(py + ph))
                    soft_protect[py0:py1, px0:px1] = np.maximum(soft_protect[py0:py1, px0:px1], 0.55)
            except Exception:
                pass

        # 3. Visual subject saliency (Spectral Residual + CIE Lab border distinctiveness)
        sr_sal = _spectral_residual_saliency(gray, ww, wh)
        perc = _rgb_to_perceptual(small_rgb)
        bw_strip = max(3, int(round(min(ww, wh) * 0.06)))
        top_med = np.median(perc[:bw_strip, :, :].reshape(-1, 3), axis=0)
        side_pixels = np.concatenate(
            [perc[:, :bw_strip, :].reshape(-1, 3), perc[:, -bw_strip:, :].reshape(-1, 3)], axis=0
        )
        side_med = np.median(side_pixels, axis=0)
        dist_top = np.linalg.norm(perc - top_med[None, None, :], axis=2)
        dist_side = np.linalg.norm(perc - side_med[None, None, :], axis=2)
        border_dist = np.minimum(dist_top, dist_side)
        denom = 58.0 if cv2 is not None else 65.0
        border_sal = np.clip(border_dist / denom, 0.0, 1.0) * (0.45 + 0.55 * np.clip(busy * 1.8, 0.0, 1.0))
        sal = np.clip(0.52 * sr_sal + 0.48 * border_sal, 0.0, 1.0)
        sal_agg = np.maximum(sal_agg, sal)

        # 4. Structural horizontal ledges (HoughLinesP + directional Sobel_y)
        sobel_horiz = np.where(gy_abs > 1.55 * np.abs(gx), gy_abs, 0.0)
        sobel_horiz = _dilate_vertical(np.clip(sobel_horiz / 75.0, 0.0, 1.0), 5)
        if cv2 is not None:
            hough_horiz = _detect_hough_horizontal_ledges(gray)
            horiz = np.clip(0.65 * hough_horiz + 0.35 * sobel_horiz, 0.0, 1.0)
        else:
            horiz = sobel_horiz
        horiz_agg += horiz

    n_frames = float(max(1, len(sample_frames)))
    luma_mean = luma_acc / n_frames
    horiz_mean = horiz_agg / n_frames

    integrals = {
        "hard_face": _integral(hard_face),
        "soft_protect": _integral(soft_protect),
        "busy": _integral(busy_agg),
        "sal": _integral(sal_agg),
        "horiz": _integral(horiz_mean),
        "motion": _integral(motion_agg),
        "luma": _integral(luma_mean),
        "luma_sq": _integral(luma_mean * luma_mean),
    }
    return ww, wh, integrals


def _evaluate_grid_candidates(
    ww: int,
    wh: int,
    integrals: dict[str, np.ndarray],
    sprite_w_px: int,
    sprite_h_px: int,
    base_bottom_ratio: float,
    ink_color: str,
    grid_n: int = 23,
) -> list[dict[str, Any]]:
    """Score candidate puppy positions across the entire canvas without any fixed-spot bias."""
    sw = max(14, min(sprite_w_px, int(ww * 0.75)))
    sh = max(14, min(sprite_h_px, int(wh * 0.75)))
    margin_x = max(4, int(round(ww * 0.045)))
    margin_y = max(4, int(round(wh * 0.045)))
    max_x0 = max(margin_x, ww - sw - margin_x)
    max_y0 = max(margin_y, wh - sh - margin_y)

    xs = np.unique(np.round(np.linspace(margin_x, max_x0, grid_n)).astype(int))
    ys = np.unique(np.round(np.linspace(margin_y, max_y0, grid_n)).astype(int))

    is_auto_color = ink_color.strip().lower() == "auto"
    if is_auto_color:
        prefer_light_ink = True
    else:
        rgb = parse_hex_color(ink_color)
        prefer_light_ink = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) > 140.0

    candidates: list[dict[str, Any]] = []
    for y0 in ys:
        y1 = min(wh, int(y0 + sh))
        for x0 in xs:
            x1 = min(ww, int(x0 + sw))
            if x1 <= x0 or y1 <= y0:
                continue

            hard_f = _box_mean(integrals["hard_face"], x0, y0, x1, y1)
            soft_p = _box_mean(integrals["soft_protect"], x0, y0, x1, y1)
            busy = _box_mean(integrals["busy"], x0, y0, x1, y1)
            sal = _box_mean(integrals["sal"], x0, y0, x1, y1)
            motion = _box_mean(integrals["motion"], x0, y0, x1, y1)
            luma_m = _box_mean(integrals["luma"], x0, y0, x1, y1)
            luma_sq = _box_mean(integrals["luma_sq"], x0, y0, x1, y1)
            luma_std = math.sqrt(max(0.0, luma_sq - luma_m * luma_m)) / 64.0

            if is_auto_color:
                contrast_bonus = 0.08 if (20.0 <= luma_m <= 190.0 or luma_m >= 215.0) else 0.02
            elif prefer_light_ink:
                if 20.0 <= luma_m <= 185.0:
                    contrast_bonus = 0.09
                elif luma_m > 210.0:
                    contrast_bonus = -0.10 * min(1.0, (luma_m - 210.0) / 45.0)
                else:
                    contrast_bonus = 0.03
            else:
                if luma_m >= 130.0:
                    contrast_bonus = 0.09
                elif luma_m < 80.0:
                    contrast_bonus = -0.10 * min(1.0, (80.0 - luma_m) / 80.0)
                else:
                    contrast_bonus = 0.03

            y_base = int(round(y0 + sh * base_bottom_ratio))
            strip_y0 = max(0, min(wh - 1, y_base - 1))
            strip_y1 = min(wh, max(strip_y0 + 2, y_base + max(4, int(round(sh * 0.05)))))
            strip_x0 = min(ww - 1, x0 + int(round(sw * 0.14)))
            strip_x1 = max(strip_x0 + 1, x1 - int(round(sw * 0.14)))
            ledge = _box_mean(integrals["horiz"], strip_x0, strip_y0, strip_x1, strip_y1)
            perched = hard_f < 0.005 and busy < 0.24 and sal < 0.34 and ledge > 0.28
            perch_bonus = min(0.14, (ledge - 0.25) * 0.25) if perched else 0.0

            cx_norm = (x0 + sw * 0.5) / float(ww)
            cy_norm = (y0 + sh * 0.5) / float(wh)

            luma_var_pen = max(0.0, min(1.0, luma_std) - 0.18)
            edge_dist = min(cx_norm, 1.0 - cx_norm, cy_norm, 1.0 - cy_norm)
            edge_penalty = 0.07 * max(0.0, (0.15 - edge_dist) / 0.15)
            y_tiebreak = 0.06 * max(0.0, 1.0 - abs(cy_norm - 0.36) / 0.64)

            score = (
                1.0
                - 5.0 * hard_f
                - 0.85 * soft_p
                - 1.15 * busy
                - 0.80 * sal
                - 0.90 * motion
                - 0.35 * luma_var_pen
                + contrast_bonus
                + perch_bonus
                + y_tiebreak
                - edge_penalty
            )

            anchor = "bottom-center" if perched else "center"
            y_anchor = float(np.clip(y_base / float(wh), 0.05, 0.98)) if perched else float(cy_norm)

            candidates.append(
                {
                    "x": float(cx_norm),
                    "y": float(y_anchor),
                    "cx": float(cx_norm),
                    "cy": float(cy_norm),
                    "anchor": anchor,
                    "perched": perched,
                    "score": float(score),
                    "hard_face": float(hard_f),
                    "soft_protect": float(soft_p),
                    "busy": float(busy),
                    "sal": float(sal),
                    "motion": float(motion),
                    "sw": sw,
                    "sh": sh,
                }
            )
    return candidates


def _build_free_distance_map(integrals: dict[str, np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build physical-obstacle free-space mask and OpenCV L2 distance transform (in working pixels)."""
    hf = np.diff(np.diff(integrals["hard_face"], axis=0), axis=1)
    sp = np.diff(np.diff(integrals["soft_protect"], axis=0), axis=1)
    busy = np.diff(np.diff(integrals["busy"], axis=0), axis=1)
    mot = np.diff(np.diff(integrals["motion"], axis=0), axis=1)
    free = ((hf < 0.05) & (sp < 0.45) & (busy < 0.28) & (mot < 0.20)).astype(np.uint8) * 255
    if cv2 is not None:
        k5 = np.ones((5, 5), dtype=np.uint8)
        free = cv2.morphologyEx(free, cv2.MORPH_OPEN, k5)
        free[0, :] = 0
        free[-1, :] = 0
        free[:, 0] = 0
        free[:, -1] = 0
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
        return free, dist
    free[0, :] = 0
    free[-1, :] = 0
    free[:, 0] = 0
    free[:, -1] = 0
    return free, None


def _estimate_local_scale(
    free: np.ndarray,
    dist: Optional[np.ndarray],
    x_norm: float,
    y_norm: float,
    anchor: str,
    base_h_work: float,
    min_scale: float = 0.55,
    max_scale: float = 1.45,
) -> float:
    """Measure the obstacle-free pocket size at (x_norm, y_norm) to pick a content-tailored scale."""
    wh, ww = free.shape
    px = int(np.clip(round(x_norm * ww), 1, ww - 2))
    py = int(np.clip(round(y_norm * wh), 1, wh - 2))
    pad = max(4, int(round(min(ww, wh) * 0.025)))

    def local_radius(cx_p: int, cy_p: int) -> float:
        if dist is not None:
            y0, y1 = max(0, cy_p - pad), min(wh, cy_p + pad + 1)
            x0, x1 = max(0, cx_p - pad), min(ww, cx_p + pad + 1)
            return float(dist[y0:y1, x0:x1].max())
        # Pure NumPy 4-ray fallback when cv2 is absent
        row = free[cy_p, :]
        col = free[:, cx_p]
        left_d = next((d for d in range(1, cx_p + 1) if row[cx_p - d] == 0), cx_p)
        right_d = next((d for d in range(1, ww - cx_p) if row[cx_p + d] == 0), ww - 1 - cx_p)
        up_d = next((d for d in range(1, cy_p + 1) if col[cy_p - d] == 0), cy_p)
        down_d = next((d for d in range(1, wh - cy_p) if col[cy_p + d] == 0), wh - 1 - cy_p)
        return float(min(left_d, right_d, up_d, down_d))

    if anchor == "bottom-center":
        col_x0, col_x1 = max(0, px - pad), min(ww, px + pad + 1)
        start_y = max(0, py - max(8, int(round(wh * 0.03))))
        up_limit = 0
        for y in range(start_y, -1, -1):
            if float(free[y, col_x0:col_x1].mean()) < 80.0:
                up_limit = y
                break
        clear_up = max(14.0, float(py - up_limit))
        mid_y = int(np.clip(round(py - 0.50 * min(clear_up, base_h_work * 1.45)), 1, wh - 2))
        r_mid = local_radius(px, mid_y)
        avail_h = min(clear_up * 0.82, max(2.0 * r_mid * 0.95, clear_up * 0.62))
    elif anchor == "top-center":
        col_x0, col_x1 = max(0, px - pad), min(ww, px + pad + 1)
        start_y = min(wh - 1, py + max(8, int(round(wh * 0.03))))
        down_limit = wh - 1
        for y in range(start_y, wh):
            if float(free[y, col_x0:col_x1].mean()) < 80.0:
                down_limit = y
                break
        clear_dn = max(14.0, float(down_limit - py))
        mid_y = int(np.clip(round(py + 0.50 * min(clear_dn, base_h_work * 1.45)), 1, wh - 2))
        r_mid = local_radius(px, mid_y)
        avail_h = min(clear_dn * 0.82, max(2.0 * r_mid * 0.95, clear_dn * 0.62))
    else:
        r_local = local_radius(px, py)
        avail_h = 2.0 * r_local * 0.86

    raw_s = avail_h / max(1.0, base_h_work)
    return round(float(np.clip(raw_s, min_scale, max_scale)), 3)


def auto_plan_dogs(
    ww: int,
    wh: int,
    integrals: dict[str, np.ndarray],
    free: np.ndarray,
    dist: Optional[np.ndarray],
    out_w: int,
    out_h: int,
    sprite_src_w: int,
    sprite_src_h: int,
    meta: dict,
    defaults: dict[str, Any],
    requested_count: Optional[int],
    max_dogs: int,
) -> list[DogSpec]:
    """Choose 1 to 3 content-aware puppy placements with local-pocket adaptive sizing."""
    max_allowed = max(1, min(MAX_DOGS_LIMIT, max_dogs))
    if requested_count is not None:
        max_allowed = max(1, min(MAX_DOGS_LIMIT, requested_count))

    height_ratio = float(meta["height_ratio_min_dim"])
    base_bottom_ratio = float(meta.get("base_bottom_ratio", 0.945))
    explicit_scale: Optional[float] = defaults["scale"]
    probe_scale = explicit_scale if explicit_scale is not None else 1.0
    base_h_work = height_ratio * min(ww, wh)
    aspect_ratio = out_w / float(out_h)

    def sprite_dims_work(scale_val: float) -> Tuple[int, int]:
        sh = max(16, int(round(base_h_work * scale_val)))
        sw = max(16, int(round(sh * (sprite_src_w / float(sprite_src_h)))))
        return sw, sh

    # Probe global spaciousness
    sw0, sh0 = sprite_dims_work(probe_scale)
    probe_cands = _evaluate_grid_candidates(ww, wh, integrals, sw0, sh0, base_bottom_ratio, defaults["color"])
    clean_cands = [
        c
        for c in probe_cands
        if c["hard_face"] < 0.005
        and c["soft_protect"] < 0.15
        and c["busy"] < 0.22
        and c["sal"] < 0.34
        and c["motion"] < 0.18
    ]
    clean_ratio = len(clean_cands) / float(max(1, len(probe_cands)))

    probe_cands.sort(key=lambda c: c["score"], reverse=True)
    best_probe = probe_cands[0]

    # Pick Dog #1 scale from its actual obstacle-free pocket size (0.55..1.45) unless user pinned --scale
    if explicit_scale is not None:
        scale_1 = explicit_scale
    else:
        scale_1 = _estimate_local_scale(
            free, dist, best_probe["x"], best_probe["y"], best_probe["anchor"], base_h_work, 0.56, 1.45
        )
        # Re-evaluate placement cleanly at the tailored scale so edge/ledge fit is exact
        sw1, sh1 = sprite_dims_work(scale_1)
        cands_1 = _evaluate_grid_candidates(ww, wh, integrals, sw1, sh1, base_bottom_ratio, defaults["color"])
        cands_1.sort(key=lambda c: c["score"], reverse=True)
        best_1 = cands_1[0]
        scale_1 = _estimate_local_scale(
            free, dist, best_1["x"], best_1["y"], best_1["anchor"], base_h_work, 0.56, 1.45
        )
    if explicit_scale is not None:
        best_1 = best_probe
    sw1, sh1 = sprite_dims_work(scale_1)
    best_1["sw"] = sw1
    best_1["sh"] = sh1

    chosen: list[Tuple[dict[str, Any], DogSpec]] = []
    dog1 = DogSpec(
        x=round(best_1["x"], 4),
        y=round(best_1["y"], 4),
        scale=round(scale_1, 3),
        anchor=best_1["anchor"],
        flip=bool(defaults["flip"]),
        offset=float(defaults["offset"]),
        speed=float(defaults["speed"]),
        color=str(defaults["color"]),
        opacity=float(defaults["opacity"]),
        shadow=str(defaults["shadow"]),
    )
    chosen.append((best_1, dog1))

    if max_allowed == 1:
        return [d for _, d in chosen]

    def is_well_separated(
        cand: dict[str, Any],
        existing_list: list[Tuple[dict[str, Any], DogSpec]],
        min_frame_frac: float,
    ) -> Tuple[bool, float]:
        cx_px = cand["cx"] * ww
        cy_px = cand["cy"] * wh
        min_d = 1e9
        for ex_c, _ in existing_list:
            ex_px = ex_c["cx"] * ww
            ey_px = ex_c["cy"] * wh
            d = math.hypot(cx_px - ex_px, cy_px - ey_px)
            req = max(1.85 * 0.5 * (ex_c["sw"] + cand["sw"]), min_frame_frac * max(ww, wh))
            if d < req:
                return False, d
            if d < min_d:
                min_d = d
        return True, min_d

    # Dog #2: strong 1-dog default; only add a 2nd when truly spacious or explicitly requested
    want_second = (requested_count is not None and requested_count >= 2) or (clean_ratio >= 0.42)
    if want_second:
        scale_2_init = max(0.52, scale_1 * 0.72)
        sw2, sh2 = sprite_dims_work(scale_2_init)
        cands_2 = _evaluate_grid_candidates(ww, wh, integrals, sw2, sh2, base_bottom_ratio, defaults["color"])

        scored_2: list[Tuple[float, dict[str, Any]]] = []
        for c in cands_2:
            if c["hard_face"] >= 0.005:
                continue
            ok_sep, _ = is_well_separated(c, chosen, 0.28)
            if not ok_sep:
                continue
            if requested_count is None:
                if c["busy"] >= 0.16 or c["sal"] >= 0.24 or c["motion"] >= 0.15 or c["score"] < 0.76:
                    continue
            else:
                if c["score"] < 0.05:
                    continue

            d1_c = chosen[0][0]
            balance_bonus = 0.0
            if (d1_c["cx"] < 0.45 and c["cx"] > 0.55) or (d1_c["cx"] > 0.55 and c["cx"] < 0.45):
                balance_bonus += 0.07
            if abs(c["cy"] - d1_c["cy"]) >= 0.06 or (c["perched"] and d1_c["perched"]):
                balance_bonus += 0.04
            scored_2.append((c["score"] + balance_bonus, c))

        if scored_2:
            scored_2.sort(key=lambda item: item[0], reverse=True)
            best_2 = scored_2[0][1]
            if explicit_scale is None:
                local_s2 = _estimate_local_scale(
                    free, dist, best_2["x"], best_2["y"], best_2["anchor"], base_h_work, 0.52, 1.15
                )
                scale_2 = round(max(0.52, min(local_s2, scale_1 * 0.76)), 3)
            else:
                scale_2 = round(scale_2_init, 3)
            dog2 = DogSpec(
                x=round(best_2["x"], 4),
                y=round(best_2["y"], 4),
                scale=scale_2,
                anchor=best_2["anchor"],
                flip=not dog1.flip,
                offset=float(defaults["offset"]),
                speed=float(defaults["speed"]),
                color=str(defaults["color"]),
                opacity=float(defaults["opacity"]),
                shadow=str(defaults["shadow"]),
            )
            chosen.append((best_2, dog2))

    # Dog #3: hard cap 3; only in very spacious/wide scenes or explicitly requested
    want_third = (
        len(chosen) == 2
        and max_allowed >= 3
        and (
            (requested_count is not None and requested_count >= 3)
            or (clean_ratio >= 0.60)
            or (aspect_ratio >= 1.35 and clean_ratio >= 0.50)
        )
    )
    if want_third:
        scale_3_init = max(0.48, scale_1 * 0.58)
        sw3, sh3 = sprite_dims_work(scale_3_init)
        cands_3 = _evaluate_grid_candidates(ww, wh, integrals, sw3, sh3, base_bottom_ratio, defaults["color"])

        scored_3: list[Tuple[float, dict[str, Any]]] = []
        for c in cands_3:
            if c["hard_face"] >= 0.005:
                continue
            ok_sep, d_px = is_well_separated(c, chosen, 0.24)
            if not ok_sep:
                continue
            if requested_count is None:
                if c["busy"] >= 0.14 or c["sal"] >= 0.20 or c["motion"] >= 0.15 or c["score"] < 0.80:
                    continue
            else:
                if c["score"] < 0.05:
                    continue

            spread_bonus = min(0.08, (d_px / float(max(ww, wh))) * 0.16)
            scored_3.append((c["score"] + spread_bonus, c))

        if scored_3:
            scored_3.sort(key=lambda item: item[0], reverse=True)
            best_3 = scored_3[0][1]
            if explicit_scale is None:
                local_s3 = _estimate_local_scale(
                    free, dist, best_3["x"], best_3["y"], best_3["anchor"], base_h_work, 0.48, 0.95
                )
                scale_3 = round(max(0.48, min(local_s3, scale_1 * 0.62)), 3)
            else:
                scale_3 = round(scale_3_init, 3)
            dog3 = DogSpec(
                x=round(best_3["x"], 4),
                y=round(best_3["y"], 4),
                scale=scale_3,
                anchor=best_3["anchor"],
                flip=dog1.flip,
                offset=round((float(defaults["offset"]) + 0.17) % 1.0, 3),
                speed=float(defaults["speed"]),
                color=str(defaults["color"]),
                opacity=float(defaults["opacity"]),
                shadow=str(defaults["shadow"]),
            )
            chosen.append((best_3, dog3))

    return [d for _, d in chosen]


def _build_dog_spec_from_dict(item: dict[str, Any], defaults: dict[str, Any], index: int) -> DogSpec:
    if not isinstance(item, dict):
        raise ValueError(f"Dog #{index + 1} must be a JSON object, got {type(item).__name__}.")
    if "x" not in item or "y" not in item:
        raise ValueError(f"Dog #{index + 1} must specify both 'x' and 'y'.")

    x = float(np.clip(float(item["x"]), 0.0, 1.0))
    y = float(np.clip(float(item["y"]), 0.0, 1.0))
    scale = parse_scale_opt(item["scale"]) if "scale" in item else defaults["scale"]
    anchor = str(item.get("anchor", defaults["anchor"])).strip().lower()
    if anchor not in VALID_ANCHORS:
        raise ValueError(f"Dog #{index + 1} invalid anchor {anchor!r}. Choose from {VALID_ANCHORS}.")
    flip = parse_bool(item["flip"]) if "flip" in item else bool(defaults["flip"])
    offset = float(item.get("offset", defaults["offset"]))
    speed = max(0.1, float(item.get("speed", defaults["speed"])))
    color = str(item.get("color", defaults["color"]))
    opacity = float(np.clip(float(item.get("opacity", defaults["opacity"])), 0.0, 1.0))
    shadow = str(item.get("shadow", defaults["shadow"]))
    return DogSpec(
        x=x,
        y=y,
        scale=scale,
        anchor=anchor,
        flip=flip,
        offset=offset,
        speed=speed,
        color=color,
        opacity=opacity,
        shadow=shadow,
    )


def _parse_single_dog_arg(raw: str, defaults: dict[str, Any], index: int) -> DogSpec:
    """Parse --dog shorthand: 'x,y[,scale[,flip[,offset[,anchor]]]]' or 'k=v,...'."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Empty --dog specification at index {index + 1}.")

    data: dict[str, Any] = {}
    positional: list[str] = []
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            data[k.strip().lower()] = v.strip()
        else:
            positional.append(p)

    pos_keys = ["x", "y", "scale", "flip", "offset", "anchor"]
    for i, val in enumerate(positional):
        if i >= len(pos_keys):
            raise ValueError(f"Too many positional fields in --dog {raw!r}.")
        key = pos_keys[i]
        if i >= 2:
            low = val.lower()
            if low in VALID_ANCHORS:
                data["anchor"] = low
                continue
            if low in ("flip", "noflip", "true", "false"):
                data["flip"] = low != "noflip" and low != "false"
                continue
        data.setdefault(key, val)

    return _build_dog_spec_from_dict(data, defaults, index)


def parse_explicit_dogs(args: argparse.Namespace, defaults: dict[str, Any]) -> Optional[list[DogSpec]]:
    """Return explicit list of 1-3 DogSpecs if provided by user/agent, or None for auto mode."""
    has_dogs_arg = bool(args.dogs and args.dogs.strip().lower() != "auto")
    has_dog_list = bool(args.dog)
    has_xy = args.x is not None or args.y is not None

    mode_count = int(has_dogs_arg) + int(has_dog_list) + int(has_xy)
    if mode_count > 1:
        raise ValueError("Specify placements using only one of --dogs, --dog, or --x/--y.")

    if has_dogs_arg:
        raw_str = args.dogs.strip()
        maybe_path = Path(raw_str).expanduser()
        if maybe_path.suffix.lower() == ".json" and maybe_path.is_file():
            payload = json.loads(maybe_path.read_text(encoding="utf-8"))
        else:
            payload = json.loads(raw_str)
        if isinstance(payload, dict):
            items = payload["dogs"] if "dogs" in payload else [payload]
        elif isinstance(payload, list):
            items = payload
        else:
            raise ValueError("--dogs must be 'auto', a JSON array of 1-3 dog objects, or a .json file path.")
        if not (1 <= len(items) <= MAX_DOGS_LIMIT):
            raise ValueError(f"Number of dogs must be between 1 and {MAX_DOGS_LIMIT} (got {len(items)}).")
        return [_build_dog_spec_from_dict(it, defaults, i) for i, it in enumerate(items)]

    if has_dog_list:
        if not (1 <= len(args.dog) <= MAX_DOGS_LIMIT):
            raise ValueError(f"At most {MAX_DOGS_LIMIT} --dog entries are allowed (got {len(args.dog)}).")
        return [_parse_single_dog_arg(s, defaults, i) for i, s in enumerate(args.dog)]

    if has_xy:
        if args.x is None or args.y is None:
            raise ValueError("Provide both --x and --y together, or omit both for content-aware auto placement.")
        return [_build_dog_spec_from_dict({"x": args.x, "y": args.y}, defaults, 0)]

    return None


def prepare_dogs(
    specs: Sequence[DogSpec],
    alpha_pack: np.ndarray,
    sample_frames: Sequence[np.ndarray],
    out_w: int,
    out_h: int,
    meta: dict,
) -> list[PreparedDog]:
    """Pre-compute placement pixels, local adaptive color/shadow, and 30 resized frames per dog."""
    cycle_n, sprite_src_h, sprite_src_w = alpha_pack.shape
    min_dim = float(min(out_w, out_h))
    height_ratio = float(meta["height_ratio_min_dim"])
    base_bottom_ratio = float(meta.get("base_bottom_ratio", 0.945))
    flipped_pack: Optional[np.ndarray] = None

    prepared: list[PreparedDog] = []
    for spec in specs:
        eff_scale = spec.scale if spec.scale is not None else 1.0
        target_h = max(24, int(round(height_ratio * min_dim * eff_scale)))
        target_w = max(24, int(round(target_h * (sprite_src_w / float(sprite_src_h)))))
        left_x, top_y = compute_placement(
            out_w, out_h, target_w, target_h, spec.x, spec.y, spec.anchor, base_bottom_ratio
        )

        bg_luma = sample_region_luma(sample_frames, left_x, top_y, target_w, target_h)
        if spec.color.strip().lower() == "auto":
            color_rgb = (30, 30, 34) if bg_luma > 210.0 else (255, 255, 255)
        else:
            color_rgb = parse_hex_color(spec.color)

        is_light_ink = (0.299 * color_rgb[0] + 0.587 * color_rgb[1] + 0.114 * color_rgb[2]) > 140.0
        if str(spec.shadow).strip().lower() == "auto":
            if is_light_ink and bg_luma > 175.0:
                shadow_strength = float(np.clip((bg_luma - 175.0) / 65.0 * 0.58, 0.0, 0.58))
            else:
                shadow_strength = 0.0
        else:
            shadow_strength = float(np.clip(float(spec.shadow), 0.0, 1.0))

        if spec.flip:
            if flipped_pack is None:
                flipped_pack = alpha_pack[:, :, ::-1].copy()
            src_pack = flipped_pack
        else:
            src_pack = alpha_pack

        shadow_sigma = max(1.8, target_h * 0.018)
        shadow_offset = max(1, int(round(target_h * 0.008)))
        alphas: list[np.ndarray] = []
        shadows: list[Optional[np.ndarray]] = []
        for k in range(cycle_n):
            a_f = resize_alpha_sharp(src_pack[k], target_w, target_h)
            alphas.append(a_f)
            if shadow_strength > 0.001:
                blurred = blur_alpha_map(a_f, shadow_sigma)
                sh_f = np.zeros_like(blurred)
                sh_f[shadow_offset:, :] = blurred[:-shadow_offset, :]
                shadows.append(sh_f)
            else:
                shadows.append(None)

        prepared.append(
            PreparedDog(
                spec=spec,
                left_x=left_x,
                top_y=top_y,
                sprite_w=target_w,
                sprite_h=target_h,
                color_rgb=color_rgb,
                opacity=spec.opacity,
                shadow_strength=shadow_strength,
                alphas=alphas,
                shadows=shadows,
            )
        )
    return prepared


def blend_sprite(
    frame: np.ndarray,
    alpha_f: np.ndarray,
    shadow_f: Optional[np.ndarray],
    left_x: int,
    top_y: int,
    color_rgb: Tuple[int, int, int],
    opacity: float,
    shadow_strength: float,
) -> None:
    """In-place fast ROI alpha composite of a doodle frame onto an RGB uint8 frame."""
    fh, fw = frame.shape[:2]
    sh, sw = alpha_f.shape

    dst_x0 = max(0, left_x)
    dst_y0 = max(0, top_y)
    dst_x1 = min(fw, left_x + sw)
    dst_y1 = min(fh, top_y + sh)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return

    src_x0 = dst_x0 - left_x
    src_y0 = dst_y0 - top_y
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)

    roi = frame[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32)

    if shadow_f is not None and shadow_strength > 0.001:
        sh_patch = shadow_f[src_y0:src_y1, src_x0:src_x1]
        sh_a = (sh_patch * (shadow_strength * opacity))[:, :, None]
        roi *= 1.0 - sh_a

    a_patch = (alpha_f[src_y0:src_y1, src_x0:src_x1] * opacity)[:, :, None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    roi = roi * (1.0 - a_patch) + col * a_patch
    frame[dst_y0:dst_y1, dst_x0:dst_x1] = np.clip(np.round(roi), 0, 255).astype(np.uint8)


def mux_audio(
    ffmpeg: str,
    video_only_mp4: Path,
    final_mp4: Path,
    actual_duration: float,
    audio_mode: str,
    input_path: Path,
    input_has_audio: bool,
    ref_audio_path: Path,
    soundtrack_override: Optional[Path],
    bgm_volume: float,
) -> None:
    chosen_bgm = soundtrack_override if soundtrack_override is not None else ref_audio_path
    mode = audio_mode.lower()
    if soundtrack_override is not None and mode == "reference":
        mode = "soundtrack"

    if mode == "mute":
        shutil.move(str(video_only_mp4), str(final_mp4))
        return

    if mode == "original":
        if not input_has_audio:
            shutil.move(str(video_only_mp4), str(final_mp4))
            return
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{actual_duration:.4f}",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        subprocess.run(cmd, check=True)
        return

    if mode == "mix" and input_has_audio and chosen_bgm.is_file():
        fade_st = max(0.0, actual_duration - 0.35)
        fc = (
            f"[1:a]aresample=44100,volume=1.0[a0];"
            f"[2:a]aresample=44100,volume={bgm_volume:.3f},atrim=0:{actual_duration:.4f},"
            f"afade=t=out:st={fade_st:.4f}:d=0.35[a1];"
            f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
            "-i",
            str(input_path),
            "-stream_loop",
            "-1",
            "-i",
            str(chosen_bgm),
            "-filter_complex",
            fc,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{actual_duration:.4f}",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        subprocess.run(cmd, check=True)
        return

    if not chosen_bgm.is_file():
        shutil.move(str(video_only_mp4), str(final_mp4))
        return

    bgm_dur = probe_audio_duration(ffmpeg, chosen_bgm)
    use_stream_copy = (
        soundtrack_override is None
        and chosen_bgm.suffix.lower() == ".m4a"
        and abs(bgm_volume - 1.0) < 0.01
        and bgm_dur > 0
        and abs(actual_duration - bgm_dur) <= 0.25
    )

    if use_stream_copy:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
            "-i",
            str(chosen_bgm),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
    else:
        need_loop = bgm_dur > 0 and actual_duration > bgm_dur + 0.15
        fade_st = max(0.0, actual_duration - 0.35)
        af = f"volume={bgm_volume:.3f},atrim=0:{actual_duration:.4f}"
        if actual_duration < bgm_dur - 0.25 or need_loop:
            af += f",afade=t=out:st={fade_st:.4f}:d=0.35"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_only_mp4),
        ]
        if need_loop:
            cmd += ["-stream_loop", "-1"]
        cmd += [
            "-i",
            str(chosen_bgm),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-af",
            af,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{actual_duration:.4f}",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]

    subprocess.run(cmd, check=True)


def _format_output_path(final_mp4: Path) -> str:
    """Prefer workspace-relative POSIX path when inside cwd (for sandbox hosts)."""
    try:
        rel = final_mp4.relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except ValueError:
        return str(final_mp4)


def _make_temp_dir(fallback_dir: Path) -> tempfile.TemporaryDirectory:
    """Create a temporary directory, falling back to fallback_dir if system tmp is unwritable."""
    try:
        return tempfile.TemporaryDirectory(prefix="wiggle_dog_")
    except OSError:
        return tempfile.TemporaryDirectory(prefix=".tmp_wiggle_", dir=str(fallback_dir))


def main() -> int:
    with open(ASSETS_DIR / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    parser = argparse.ArgumentParser(
        description="Overlay 1-3 wiggling doodle puppies (#看见小狗的样子烦恼就走了) onto a photo or video, outputting a single MP4."
    )
    parser.add_argument("--input", "-i", required=True, help="Input image or video path.")
    parser.add_argument("--out", "-o", required=True, help="Output .mp4 file path (or directory for output.mp4).")
    parser.add_argument(
        "--dogs",
        default="",
        help=(
            "Placement plan: 'auto' (default, OpenCV content-aware 1-3 dogs with strong 1-dog default), "
            "a JSON array of 1-3 objects with x/y and optional scale/anchor/flip/offset/speed/color/opacity/shadow, "
            "or a .json file path."
        ),
    )
    parser.add_argument(
        "--dog",
        action="append",
        default=[],
        help=(
            "Repeatable (1-3 times) placement shorthand: 'x,y[,scale[,flip[,offset[,anchor]]]]' "
            "or 'x=0.3,y=0.4,scale=0.9,anchor=bottom-center,flip=true,offset=0.5'."
        ),
    )
    parser.add_argument(
        "--count",
        default="auto",
        help="Auto-placement dog count: 'auto' (defaults to 1; 2-3 only on very spacious scenes) or explicit 1, 2, or 3.",
    )
    parser.add_argument(
        "--max-dogs",
        type=int,
        default=int(meta.get("max_dogs", MAX_DOGS_LIMIT)),
        help="Maximum number of dogs in auto mode (1-3, default 3).",
    )
    parser.add_argument("--x", type=float, default=None, help="Optional explicit single-dog normalized X (0..1).")
    parser.add_argument("--y", type=float, default=None, help="Optional explicit single-dog normalized Y (0..1).")
    parser.add_argument(
        "--anchor",
        choices=list(VALID_ANCHORS),
        default=meta["default_anchor"],
        help="Default anchor point for dogs (center, bottom-center, top-center).",
    )
    parser.add_argument(
        "--scale",
        default="auto",
        help="Default size multiplier: 'auto' (adapts 0.55..1.45 to local free space via OpenCV distance transform) or explicit float.",
    )
    parser.add_argument("--flip", action="store_true", help="Horizontally mirror by default.")
    parser.add_argument(
        "--color",
        default="auto",
        help="Default stroke color: 'auto' (white normally, dark charcoal on very bright overcast/white areas) or #RRGGBB.",
    )
    parser.add_argument("--opacity", type=float, default=1.0, help="Default overlay opacity 0..1 (default 1.0).")
    parser.add_argument(
        "--shadow",
        default="auto",
        help="Soft dark drop shadow behind light strokes: 'auto' (per-dog bright backdrop only) or float 0..1.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Default wiggle playback speed multiplier (default 1.0).")
    parser.add_argument("--offset", type=float, default=0.0, help="Default start phase offset in seconds (default 0.0).")
    parser.add_argument(
        "--intro-hold",
        choices=["auto", "on", "off"],
        default="auto",
        help="0.27s neutral pose hold before first wiggle to match Douyin beat drop (default auto: on with reference audio).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Output duration in seconds (default: 15.23s for image, full length for video).",
    )
    parser.add_argument("--fps", type=float, default=0.0, help="Output FPS (default: 30 for image, source FPS for video).")
    parser.add_argument("--max-size", type=int, default=1920, help="Cap long edge in pixels, 0 for native (default 1920).")
    parser.add_argument("--aspect", default="original", help="Output aspect ratio: original, 9:16, 3:4, 1:1, 16:9.")
    parser.add_argument(
        "--audio",
        choices=["reference", "original", "mix", "mute"],
        default="reference",
        help="Audio mode: reference (Douyin BGM), original (input video audio), mix, or mute.",
    )
    parser.add_argument("--soundtrack", default="", help="Optional custom audio/video file to use as soundtrack.")
    parser.add_argument("--bgm-volume", type=float, default=1.0, help="BGM volume multiplier (default 1.0).")
    parser.add_argument("--crf", type=int, default=17, help="H.264 CRF quality (lower=sharper, default 17).")

    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_arg = Path(args.out).expanduser().resolve()
    if out_arg.suffix.lower() == ".mp4":
        final_mp4 = out_arg
        out_dir = out_arg.parent
    else:
        out_dir = out_arg
        final_mp4 = out_dir / "output.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    count_str = str(args.count).strip().lower()
    requested_count: Optional[int]
    if count_str in ("", "auto"):
        requested_count = None
    else:
        requested_count = int(count_str)
        if not (1 <= requested_count <= MAX_DOGS_LIMIT):
            raise ValueError(f"--count must be 'auto' or an integer between 1 and {MAX_DOGS_LIMIT}.")

    if not (1 <= args.max_dogs <= MAX_DOGS_LIMIT):
        raise ValueError(f"--max-dogs must be between 1 and {MAX_DOGS_LIMIT}.")

    defaults = {
        "scale": parse_scale_opt(args.scale),
        "anchor": args.anchor,
        "flip": bool(args.flip),
        "offset": float(args.offset),
        "speed": max(0.1, float(args.speed)),
        "color": args.color,
        "opacity": float(np.clip(args.opacity, 0.0, 1.0)),
        "shadow": args.shadow,
    }
    explicit_dogs = parse_explicit_dogs(args, defaults)

    ffmpeg = find_ffmpeg()
    media_type = detect_media_type(input_path)
    aspect_tuple = parse_aspect(args.aspect)

    # Load 30-frame averaged seamless wiggle loop
    alpha_pack = np.load(ASSETS_DIR / "dog_alpha.npz")["alpha"]  # (30, H, W) uint8
    anim_fps = float(meta["fps"])
    cycle_n = int(alpha_pack.shape[0])
    sprite_src_h, sprite_src_w = alpha_pack.shape[1], alpha_pack.shape[2]

    if args.intro_hold == "on":
        intro_hold_sec = float(meta["intro_hold_frames"]) / anim_fps
    elif args.intro_hold == "off":
        intro_hold_sec = 0.0
    else:
        intro_hold_sec = (
            float(meta["intro_hold_frames"]) / anim_fps
            if (args.audio == "reference" and not args.soundtrack)
            else 0.0
        )

    input_has_audio = False
    base_image_rgb: Optional[np.ndarray] = None
    sample_frames: list[np.ndarray] = []

    if media_type == "image":
        with Image.open(input_path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                bg = Image.new("RGB", im.size, (32, 82, 148))
                rgba = im.convert("RGBA")
                bg.paste(rgba, mask=rgba.split()[3])
                im = bg
            else:
                im = im.convert("RGB")
            src_w, src_h = im.size
            cx, cy, cw, ch, out_w, out_h = compute_target_geometry(src_w, src_h, aspect_tuple, args.max_size)
            if (cx, cy, cw, ch) != (0, 0, src_w, src_h):
                im = im.crop((cx, cy, cx + cw, cy + ch))
            if (out_w, out_h) != im.size:
                im = im.resize((out_w, out_h), Image.Resampling.LANCZOS)
            base_image_rgb = np.array(im, dtype=np.uint8)

        out_fps = float(args.fps) if args.fps > 0 else anim_fps
        target_dur = float(args.duration) if args.duration > 0 else float(meta["ref_duration_sec"])
        total_frames = max(1, int(round(target_dur * out_fps)))
        sample_frames = [base_image_rgb]
        crop_filter = ""
    else:
        vinfo = probe_media_with_ffmpeg(ffmpeg, input_path)
        src_w, src_h = vinfo["width"], vinfo["height"]
        input_has_audio = vinfo["has_audio"]
        cx, cy, cw, ch, out_w, out_h = compute_target_geometry(src_w, src_h, aspect_tuple, args.max_size)
        out_fps = float(args.fps) if args.fps > 0 else float(vinfo["fps"])
        src_dur = float(vinfo["duration"])
        target_dur = float(args.duration) if args.duration > 0 else src_dur
        total_frames = max(1, int(round(target_dur * out_fps))) if target_dur > 0 else 0

        vf_parts = []
        if (cx, cy, cw, ch) != (0, 0, src_w, src_h):
            vf_parts.append(f"crop={cw}:{ch}:{cx}:{cy}")
        if (out_w, out_h) != (cw, ch):
            vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
        if args.fps > 0:
            vf_parts.append(f"fps={out_fps:.6f}")
        crop_filter = ",".join(vf_parts)

        eff_sample_dur = min(src_dur, target_dur) if (src_dur > 0 and target_dur > 0) else max(src_dur, target_dur)
        sample_frames = sample_video_frames(ffmpeg, input_path, crop_filter, out_w, out_h, eff_sample_dur)

    need_content_maps = (explicit_dogs is None) or any(d.scale is None for d in explicit_dogs)
    if need_content_maps:
        ww, wh, integrals = _analyze_content_maps(sample_frames)
        free_mask, dist_map = _build_free_distance_map(integrals)
    else:
        ww, wh, integrals, free_mask, dist_map = 0, 0, {}, np.empty((0, 0), dtype=np.uint8), None

    if explicit_dogs is not None:
        dog_specs = explicit_dogs
        base_h_work = float(meta["height_ratio_min_dim"]) * min(ww, wh) if ww > 0 else 1.0
        auto_scaled_indices: list[int] = []
        for idx_d, d in enumerate(dog_specs):
            if d.scale is None:
                d.scale = _estimate_local_scale(free_mask, dist_map, d.x, d.y, d.anchor, base_h_work, 0.55, 1.45)
                auto_scaled_indices.append(idx_d)
        # Preserve pleasing primary > secondary > tertiary scale contrast when 2-3 dogs omit explicit scale
        if len(dog_specs) >= 2 and len(auto_scaled_indices) >= 2:
            lead_s = dog_specs[0].scale or 1.0
            for idx_d in auto_scaled_indices[1:]:
                cap_ratio = 0.78 if idx_d == 1 else 0.64
                if (dog_specs[idx_d].scale or 1.0) > lead_s * (cap_ratio + 0.08):
                    dog_specs[idx_d].scale = round(max(0.50, lead_s * cap_ratio), 3)
    else:
        dog_specs = auto_plan_dogs(
            ww=ww,
            wh=wh,
            integrals=integrals,
            free=free_mask,
            dist=dist_map,
            out_w=out_w,
            out_h=out_h,
            sprite_src_w=sprite_src_w,
            sprite_src_h=sprite_src_h,
            meta=meta,
            defaults=defaults,
            requested_count=requested_count,
            max_dogs=args.max_dogs,
        )

    prepared_dogs = prepare_dogs(dog_specs, alpha_pack, sample_frames, out_w, out_h, meta)

    def frame_index_for_dog(dog: PreparedDog, t_sec: float) -> int:
        if t_sec < intro_hold_sec:
            eff_t = dog.spec.offset
        else:
            eff_t = (t_sec - intro_hold_sec) * dog.spec.speed + dog.spec.offset
        return int(math.floor(eff_t * anim_fps)) % cycle_n

    with _make_temp_dir(out_dir) as tmp_dir:
        tmp_video = Path(tmp_dir) / "video_only.mp4"
        enc_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{out_fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(int(args.crf)),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_video),
        ]
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert enc_proc.stdin is not None

        frames_written = 0
        try:
            if media_type == "image":
                assert base_image_rgb is not None
                rendered_bytes: dict[Tuple[int, ...], bytes] = {}
                for i in range(total_frames):
                    t_sec = i / out_fps
                    state_key = tuple(frame_index_for_dog(d, t_sec) for d in prepared_dogs)
                    cached = rendered_bytes.get(state_key)
                    if cached is None:
                        frame = base_image_rgb.copy()
                        for d, idx in zip(prepared_dogs, state_key):
                            blend_sprite(
                                frame,
                                d.alphas[idx],
                                d.shadows[idx],
                                d.left_x,
                                d.top_y,
                                d.color_rgb,
                                d.opacity,
                                d.shadow_strength,
                            )
                        cached = frame.tobytes()
                        if len(rendered_bytes) < MAX_IMAGE_FRAME_CACHE:
                            rendered_bytes[state_key] = cached
                    enc_proc.stdin.write(cached)
                    frames_written += 1
            else:
                dec_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(input_path)]
                if crop_filter:
                    dec_cmd += ["-vf", crop_filter]
                if args.duration > 0:
                    dec_cmd += ["-t", f"{target_dur:.6f}"]
                dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
                dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                assert dec_proc.stdout is not None
                frame_bytes = out_w * out_h * 3
                try:
                    while True:
                        if args.duration > 0 and total_frames > 0 and frames_written >= total_frames:
                            break
                        raw = dec_proc.stdout.read(frame_bytes)
                        if len(raw) < frame_bytes:
                            break
                        t_sec = frames_written / out_fps
                        frame = np.frombuffer(raw, dtype=np.uint8).reshape(out_h, out_w, 3).copy()
                        for d in prepared_dogs:
                            idx = frame_index_for_dog(d, t_sec)
                            blend_sprite(
                                frame,
                                d.alphas[idx],
                                d.shadows[idx],
                                d.left_x,
                                d.top_y,
                                d.color_rgb,
                                d.opacity,
                                d.shadow_strength,
                            )
                        enc_proc.stdin.write(frame.tobytes())
                        frames_written += 1
                finally:
                    dec_proc.stdout.close()
                    dec_proc.wait()
        finally:
            enc_proc.stdin.close()
            enc_err = enc_proc.stderr.read().decode("utf-8", errors="replace") if enc_proc.stderr else ""
            ret = enc_proc.wait()
            if ret != 0:
                raise RuntimeError(f"FFmpeg encoding failed (code {ret}):\n{enc_err}")

        if frames_written == 0:
            raise RuntimeError("No frames were rendered from the input media.")

        actual_dur = frames_written / out_fps
        soundtrack_path = Path(args.soundtrack).expanduser().resolve() if args.soundtrack else None
        mux_audio(
            ffmpeg=ffmpeg,
            video_only_mp4=tmp_video,
            final_mp4=final_mp4,
            actual_duration=actual_dur,
            audio_mode=args.audio,
            input_path=input_path,
            input_has_audio=input_has_audio,
            ref_audio_path=ASSETS_DIR / "reference.m4a",
            soundtrack_override=soundtrack_path,
            bgm_volume=float(args.bgm_volume),
        )

    print(_format_output_path(final_mp4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
