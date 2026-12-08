"""
Unicode-safe, EXIF-orientation-aware image loading and pen ink color utilities.
Eliminates cv2.imread() failures on non-ASCII Windows paths and sideways smartphone photos.
"""

from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps


PEN_COLOR_PRESETS = {
    "original": None,
    "blue": (32, 75, 215),
    "royal_blue": (32, 75, 215),
    "gel_blue": (22, 92, 238),
    "navy": (20, 38, 128),
    "black": (28, 30, 36),
    "red": (185, 34, 42),
    "green": (24, 130, 68),
    "purple": (108, 48, 178),
}


def load_rgb_pil(image_path: Path) -> Image.Image:
    """
    Opens an image file via Pillow (handling non-ASCII Windows paths cleanly),
    applies EXIF orientation tags (so smartphone portrait photos aren't sideways),
    and returns an RGB PIL.Image.
    """
    p = Path(image_path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    with Image.open(p) as im:
        im_fixed = ImageOps.exif_transpose(im)
        return im_fixed.convert("RGB")


def load_bgr_image(image_path: Path, max_dim: int = 0) -> np.ndarray:
    """
    Loads an image as an OpenCV BGR uint8 ndarray with full Unicode path support
    and EXIF auto-rotation, optionally downscaling so max(h, w) <= max_dim.
    Raises ValueError if the image cannot be decoded.
    """
    p = Path(image_path)
    try:
        pil_rgb = load_rgb_pil(p)
        arr_rgb = np.array(pil_rgb, dtype=np.uint8)
        img_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    except FileNotFoundError:
        raise
    except Exception as exc:
        try:
            raw_buf = np.fromfile(str(p), dtype=np.uint8)
            img_bgr = cv2.imdecode(raw_buf, cv2.IMREAD_COLOR) if raw_buf.size > 0 else None
        except Exception:
            img_bgr = None
        if img_bgr is None:
            raise ValueError(f"Could not decode image '{p}': {exc}") from exc

    if max_dim and max_dim > 0:
        h, w = img_bgr.shape[:2]
        if max(h, w) > max_dim:
            sc = max_dim / float(max(h, w))
            img_bgr = cv2.resize(
                img_bgr,
                (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
                interpolation=cv2.INTER_AREA,
            )
    return img_bgr


def parse_pen_color(spec: str = "original") -> Optional[Tuple[int, int, int]]:
    """Parses preset name or #RRGGBB hex string into an RGB tuple (or None for original ink)."""
    if not spec:
        return None
    s = spec.strip().lower()
    if s in PEN_COLOR_PRESETS:
        return PEN_COLOR_PRESETS[s]
    if s.startswith("#") and len(s) == 7:
        try:
            return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
        except ValueError:
            return None
    return None


def recolor_glyph_rgba(img: Image.Image, target_rgb: Tuple[int, int, int]) -> Image.Image:
    """Recolors an RGBA handwriting glyph while preserving pen-pressure shading."""
    arr = np.array(img.convert("RGBA")).astype(np.float32)
    alpha = arr[:, :, 3]
    mask = alpha > 25
    if not np.any(mask):
        return img
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    med_lum = float(np.median(lum[mask]))
    rel = np.clip((lum + 28.0) / max(65.0, med_lum + 28.0), 0.52, 1.28)
    for c in range(3):
        arr[:, :, c] = np.clip(target_rgb[c] * rel, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def _sanitize_glyph_rgba(img: Image.Image, allow_dots: bool = True) -> Image.Image:
    """
    Trims stray translucent dust specks (preventing letters like 'u' from floating due to
    bottom box padding), re-crops tightly to solid ink, and smoothly boosts washed-out
    thin stylus/pad strokes without altering dark ballpoint strokes.
    """
    arr = np.array(img.convert("RGBA"))
    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        return img
    alpha = arr[:, :, 3].copy()
    alpha[alpha <= 24] = 0

    if not allow_dots and h >= 10 and w >= 10:
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 24).astype(np.uint8), connectivity=8)
        if num_l > 2:
            areas = stats[:, cv2.CC_STAT_AREA]
            max_area = int(np.max(areas[1:]))
            if max_area >= 20:
                keep = areas >= max(10, int(max_area * 0.035))
                keep[0] = False
                if np.any(keep):
                    alpha[~keep[labels]] = 0

    nz = alpha[alpha > 24]
    if nz.size == 0:
        return img
    p92 = float(np.percentile(nz, 92))
    if 20.0 < p92 < 210.0:
        alpha = np.clip(alpha.astype(np.float32) * min(2.2, 225.0 / p92), 0, 255).astype(np.uint8)
    arr[:, :, 3] = alpha

    coords = cv2.findNonZero((alpha > 26).astype(np.uint8))
    if coords is None:
        return Image.fromarray(arr, mode="RGBA")
    bx, by, bw, bh = cv2.boundingRect(coords)
    x1, y1 = max(0, bx - 1), max(0, by - 1)
    x2, y2 = min(w, bx + bw + 1), min(h, by + bh + 1)
    return Image.fromarray(arr[y1:y2, x1:x2], mode="RGBA")


def _harmonize_glyph_ink(img: Image.Image, anchor_rgb: Tuple[int, int, int]) -> Image.Image:
    """
    Smoothly brings starkly mismatched work-harvested or multi-pen glyph colors into
    cohesive ink darkness & hue when using 'original' pen color.
    """
    arr = np.array(img.convert("RGBA"))
    mask = arr[:, :, 3] > 60
    if not np.any(mask):
        return img
    med = np.median(arr[mask][:, :3], axis=0)
    dist = float(np.linalg.norm(med - np.array(anchor_rgb, dtype=np.float32)))
    if dist > 58.0:
        return recolor_glyph_rgba(img, anchor_rgb)
    return img
