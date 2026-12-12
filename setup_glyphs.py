#!/usr/bin/env python3
"""
setup_glyphs.py

Personal Handwriting Calibration Sheet Generator & Automatic Glyph Extractor.
Generates a 2-page printable A4 PDF:
  - Page 1: Clean 79-box character grid (A-Z, a-z, 0-9, 17 symbols) with 4 corner
    registration squares for fast 1-photo automatic extraction (no clutter).
  - Page 2: Guided sentences & 2 training paragraphs to write on paper for natural
    flow / Option B neural fine-tuning or custom word variation capture.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

_SCRIPT_BASE = Path(os.environ.get("HANDWRITING_WORKSPACE") or Path(__file__).resolve().parent).resolve()
_MPL_CACHE = _SCRIPT_BASE / ".cache" / "matplotlib"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
DEFAULT_SHEET_OUT = SCRIPT_DIR / "output_pages" / "Handwriting_Calibration_Sheet.pdf"
DEFAULT_GLYPH_DIR = SCRIPT_DIR / "data" / "user_glyphs"
DEFAULT_PREVIEW_OUT = SCRIPT_DIR / "output_pages" / "extracted_glyphs_preview.png"

# Canonical 300 DPI A4 dimensions (pixels)
CANON_W = 2480
CANON_H = 3508

# 4 black corner registration fiducials (center X, center Y)
FIDUCIAL_SIZE = 72
FIDUCIAL_CENTERS = np.array([
    [140.0, 140.0],    # Top-Left
    [2340.0, 140.0],   # Top-Right
    [2340.0, 3368.0],  # Bottom-Right
    [140.0, 3368.0],   # Bottom-Left
], dtype=np.float32)

# Grid Geometry on Page 1 (8 rows x 10 cols = 79 core character boxes)
GRID_X0 = 235
GRID_Y0 = 425
COLS = 10
BOX_W = 186
BOX_H = 196
COL_GAP = 16
ROW_GAP = 114

SYMBOL_SPECS = [
    ("+", "symbols", "plus", "+"),
    ("-", "symbols", "minus", "-"),
    ("=", "symbols", "equal", "="),
    ("/", "symbols", "slash", "/"),
    ("(", "symbols", "lparen", "("),
    (")", "symbols", "rparen", ")"),
    ("%", "symbols", "percent", "%"),
    ("$", "symbols", "dollar", "$"),
    ("#", "symbols", "hashtag", "#"),
    (".", "symbols", "dot", "."),
    (",", "symbols", "comma", ","),
    ("!", "symbols", "exclam", "!"),
    ("?", "symbols", "question", "?"),
    (":", "symbols", "colon", ":"),
    (";", "symbols", "semicolon", ";"),
    ('"', "symbols", "quote", '"'),
    ("'", "symbols", "squote", "'"),
]

FREEFORM_ALPHABET_ROWS = [
    "A B C D E F G H I J K L M",
    "N O P Q R S T U V W X Y Z",
    "a b c d e f g h i j k l m",
    "n o p q r s t u v w x y z",
    "0 1 2 3 4 5 6 7 8 9",
    "+ - = / ( ) % $ # . , ! ? : ; \" '",
]

FREEFORM_CALIBRATION_WORDS = [
    "the and for that with this from have which there",
    "because example system process function value data time",
    "The quick brown fox jumps over the lazy dog.",
    "Every student writes with a natural slant, spacing, and rhythm.",
]

TRAINING_SENTENCES = [
    "1. The quick brown fox jumps calmly over five dozen lazy sleepy dogs near 108 pine trees.",
    "2. Pack my box with five dozen liquor jugs; keen wizards verify every curve, loop & slant!",
    "3. Compute 45 + 18 = 63 (or 75% of 120) cleanly on lined sheets before grading at 09:30 AM.",
    "4. Repeated letters like book, letter, smooth, bubble, and street reveal natural variation.",
]

TRAINING_PARAGRAPH_1 = (
    "Every person holds a distinct rhythm on paper: slight forward tilt, subtle spacing drift across "
    "longer thoughts, and natural curves joining common pairs like th, he, in, re, an, and st. "
    "Write this paragraph at your normal student speed so the model learns authentic word proportions, "
    "baseline flow, descender tails (g, j, p, q, y), and realistic spacing between everyday words."
)

TRAINING_PARAGRAPH_2 = (
    "In computer vision and algorithmic problem solving (2026), graphs model networks with weighted edges "
    "such as A -> B (4) and C -> D (1), while balanced trees keep search runtime near O(log n). "
    "Compare runtime, memory, and accuracy across trials #1-#5: \"Clean inputs yield reliable results; "
    "steady handwriting keeps notes readable.\""
)


def build_calibration_cells() -> list:
    """Returns ordered list of 79 core cells: A-Z, a-z, 0-9, and 17 symbols (no hardcoded alts)."""
    cells = []
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        cells.append((ch, "upper", ch, ch))
    for ch in "abcdefghijklmnopqrstuvwxyz":
        cells.append((ch, "lower", ch, ch))
    for d in "0123456789":
        cells.append((d, "digits", d, d))
    for disp, sub, stem, tag in SYMBOL_SPECS:
        cells.append((disp, sub, stem, tag))
    return cells


def get_cell_rect(idx: int) -> tuple:
    """Returns (x, y, w, h) in canonical 2480x3508 pixel space."""
    r = idx // COLS
    c = idx % COLS
    bx = GRID_X0 + c * (BOX_W + COL_GAP)
    by = GRID_Y0 + r * (BOX_H + ROW_GAP)
    return bx, by, BOX_W, BOX_H


def _draw_page_1_grid(pdf: PdfPages):
    cells = build_calibration_cells()
    fig = plt.figure(figsize=(CANON_W / 300.0, CANON_H / 300.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANON_W)
    ax.set_ylim(CANON_H, 0)
    ax.axis("off")

    half = FIDUCIAL_SIZE / 2.0
    for cx, cy in FIDUCIAL_CENTERS:
        ax.add_patch(patches.Rectangle((cx - half, cy - half), FIDUCIAL_SIZE, FIDUCIAL_SIZE, facecolor="black", linewidth=0))

    ax.text(CANON_W / 2.0, 145, "HANDWRITING AUTOMATOR - GLYPH CALIBRATION SHEET",
            fontsize=14.5, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(CANON_W / 2.0, 225,
            "Page 1 of 2: Write each character cleanly inside its box with your normal pen (avoid touching edges).\n"
            "Keep all 4 solid black corner squares visible when taking a flat overhead photo.",
            fontsize=8.5, color="#334155", ha="center", va="center", linespacing=1.45)

    ax.text(GRID_X0, 355, f"Core Character Set: {len(cells)} Boxes (A-Z, a-z, 0-9, & 17 Punctuation Symbols)",
            fontsize=9.0, fontweight="bold", color="#1E40AF", ha="left", va="center")

    for idx, (disp, sub, stem, tag) in enumerate(cells):
        bx, by, bw, bh = get_cell_rect(idx)
        ax.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, edgecolor="#DCE3EC", linewidth=1.0))
        base_y = by + int(bh * 0.68)
        ax.plot([bx + 14, bx + bw - 14], [base_y, base_y], color="#EEF2F6", linewidth=0.8, linestyle="--")
        ax.text(bx + bw / 2.0, by + bh + 38, disp, fontsize=10.0, fontweight="bold", color="#334155", ha="center", va="center")

    ax.text(CANON_W / 2.0, 3075,
            "Want extra variations for specific letters or whole words? Add them anytime inside Step 1 -> Custom Variations in the app!\n"
            "See Page 2 for natural sentences & paragraphs you can write on paper to improve AI training.",
            fontsize=8.2, color="#475569", ha="center", va="center", linespacing=1.5)

    pdf.savefig(fig, dpi=300)
    plt.close(fig)


def _draw_page_2_paragraphs(pdf: PdfPages):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=300)  # A4 portrait (0..100 x 0..141.4 coord)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")

    ax.add_patch(patches.Rectangle((5, 5), 90, 131.4, fill=False, edgecolor="#CBD5E1", linewidth=1.0))
    ax.add_patch(patches.Rectangle((5, 127.0), 90, 9.4, fill=True, facecolor="#1E293B"))
    ax.text(50, 132.8, "NATURAL WRITING SPECIMEN - SENTENCES & PARAGRAPHS", color="white",
            fontsize=12.5, fontweight="bold", ha="center", va="center")
    ax.text(50, 129.0, "Page 2 of 2: Copy onto lined notebook paper (or the guide lines below) to train the AI",
            color="#94A3B8", fontsize=8.3, ha="center", va="center")

    # Section 1: Practice Sentences
    ax.text(8, 122.0, "1. Pangram & Character-Pair Sentences", color="#1E3A8A", fontsize=10.5, fontweight="bold")
    ax.add_patch(patches.FancyBboxPatch((8, 97.5), 84, 22.0, boxstyle="round,pad=0.8",
                                        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9))
    sent_text = "\n".join(TRAINING_SENTENCES)
    ax.text(10, 117.5, sent_text, color="#1E293B", fontsize=8.2, va="top", linespacing=1.65)

    # Section 2: Paragraph 1
    ax.text(8, 92.5, "2. Paragraph 1 - Natural Flow & Everyday Cursive Pairs", color="#1E3A8A", fontsize=10.5, fontweight="bold")
    ax.add_patch(patches.FancyBboxPatch((8, 72.5), 84, 17.5, boxstyle="round,pad=0.8",
                                        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9))
    import textwrap
    p1_wrapped = textwrap.fill(TRAINING_PARAGRAPH_1, width=92)
    ax.text(10, 88.2, p1_wrapped, color="#1E293B", fontsize=8.3, va="top", linespacing=1.55)

    # Section 3: Paragraph 2
    ax.text(8, 67.5, "3. Paragraph 2 - Structured Assignment & Notation Practice", color="#1E3A8A", fontsize=10.5, fontweight="bold")
    ax.add_patch(patches.FancyBboxPatch((8, 47.5), 84, 17.5, boxstyle="round,pad=0.8",
                                        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9))
    p2_wrapped = textwrap.fill(TRAINING_PARAGRAPH_2, width=92)
    ax.text(10, 63.2, p2_wrapped, color="#1E293B", fontsize=8.3, va="top", linespacing=1.55)

    # Section 4: Blank Lined Writing Area
    ax.text(8, 42.5, "4. Quick Practice Lines (Or write everything on your own lined notebook & upload photos)",
            color="#334155", fontsize=9.0, fontweight="bold")
    for ly in [37.5, 32.0, 26.5, 21.0, 15.5, 10.0]:
        ax.plot([8, 92], [ly, ly], color="#CBD5E1", linewidth=0.8)

    pdf.savefig(fig, dpi=300)
    plt.close(fig)


def create_calibration_sheet(out_pdf: Path):
    """Generates the 2-page printable A4 calibration PDF (79 character boxes + training sentences/paragraphs)."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(out_pdf)) as pdf:
        _draw_page_1_grid(pdf)
        _draw_page_2_paragraphs(pdf)
    print(f"[Success] Generated 2-page calibration sheet PDF ({len(build_calibration_cells())} character cells + sentences & 2 paragraphs): {out_pdf}")


def _detect_fiducials(img_bgr: np.ndarray) -> np.ndarray:
    """Detects the 4 black square registration markers near corners. Returns [TL, TR, BR, BL]."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (w * h) * 0.00015
    max_area = (w * h) * 0.015

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / float(max(1, bh))
        solidity = area / float(max(1, bw * bh))
        if 0.72 <= aspect <= 1.38 and solidity >= 0.76:
            mean_intensity = float(np.mean(gray[y:y + bh, x:x + bw]))
            if mean_intensity > 85.0:
                continue
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            if ((cx < w * 0.25) or (cx > w * 0.75)) and ((cy < h * 0.25) or (cy > h * 0.75)):
                candidates.append((cx, cy, area))

    if len(candidates) < 4:
        return None

    pts = np.array([(c[0], c[1]) for c in candidates], dtype=np.float32)
    corners = np.array([[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]], dtype=np.float32)

    chosen = []
    used = set()
    for corner in corners:
        dists = np.linalg.norm(pts - corner, axis=1)
        for u in used:
            dists[u] = 1e12
        best = int(np.argmin(dists))
        used.add(best)
        chosen.append(pts[best])

    return np.array(chosen, dtype=np.float32)


def _load_bgr_image(path: Path, max_dim: int = 0) -> Optional[np.ndarray]:
    """
    Loads an image as BGR uint8 via Pillow first (avoids OpenCV PngDecoder huge-chunk warnings,
    applies EXIF phone orientation, and downscales oversized photos cleanly when max_dim > 0).
    """
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if max_dim > 0 and max(im.width, im.height) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return rgb[:, :, ::-1].copy()
    except Exception:
        img_bgr = cv2.imread(str(path))
        if img_bgr is not None and max_dim > 0:
            h, w = img_bgr.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / float(max(h, w))
                img_bgr = cv2.resize(
                    img_bgr,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
        return img_bgr


def _cell_to_rgba(crop_bgr: np.ndarray, ink_mode: str = "original", return_bbox: bool = False):
    """Normalizes local illumination/shadows, strips paper & faint guides, returning tight RGBA ink glyph."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = gray.shape
    if h < 4 or w < 4:
        return (None, None) if return_bbox else None

    # Local illumination normalization prevents desk-lamp/hand shadows from leaving grey box halos
    sig = max(10.0, min(h, w) * 0.28)
    bg_est = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=sig, sigmaY=sig)
    bg_est = np.maximum(bg_est, 45.0)
    norm_gray = np.clip((gray.astype(np.float32) / bg_est) * 250.0, 0, 255)

    paper_val = float(np.percentile(norm_gray, 92))
    diff = np.maximum(0.0, paper_val - norm_gray)

    alpha = np.clip((diff - 34.0) / 68.0 * 255.0, 0, 255).astype(np.uint8)
    alpha[alpha < 26] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 24).astype(np.uint8))
    min_area = 12 if min(h, w) < 55 else 20
    areas = stats[:, cv2.CC_STAT_AREA]
    max_comp_area = int(np.max(areas[1:])) if num_labels > 1 else 0
    speck_floor = max(min_area, int(max_comp_area * 0.03)) if (num_labels > 2 and max_comp_area >= 24) else min_area
    keep = areas >= speck_floor
    keep[0] = False
    if not np.any(keep):
        return (None, None) if return_bbox else None
    alpha[~keep[labels]] = 0

    nz = alpha[alpha > 24]
    if nz.size < 14:
        return (None, None) if return_bbox else None
    p92 = float(np.percentile(nz, 92))
    if 20.0 < p92 < 210.0:
        alpha = np.clip(alpha.astype(np.float32) * min(2.2, 225.0 / p92), 0, 255).astype(np.uint8)

    coords = cv2.findNonZero((alpha > 26).astype(np.uint8))
    if coords is None:
        return (None, None) if return_bbox else None

    bx, by, bw, bh = cv2.boundingRect(coords)
    x1, y1 = max(0, bx - 2), max(0, by - 2)
    x2, y2 = min(w, bx + bw + 2), min(h, by + bh + 2)

    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)

    if ink_mode == "blue":
        r = np.clip(r * 0.70, 0, 255)
        g = np.clip(g * 0.80, 0, 255)
        b = np.clip(b * 1.25, 0, 255)
    elif ink_mode == "black":
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        dark = np.clip(lum * 0.65, 0, 120)
        r = g = b = dark

    rgba = np.dstack([r.astype(np.uint8), g.astype(np.uint8), b.astype(np.uint8), alpha])
    out_im = Image.fromarray(rgba[y1:y2, x1:x2], mode="RGBA")
    if return_bbox:
        return out_im, (int(x1), int(y1), int(x2), int(y2))
    return out_im


def extract_glyphs_from_photo(
    photo_path: Path,
    glyph_dir: Path = DEFAULT_GLYPH_DIR,
    ink_mode: str = "original",
    preview_out: Path = DEFAULT_PREVIEW_OUT,
    allow_no_fiducials: bool = False,
    allow_freeform: bool = False,
) -> int:
    """Warps photographed Page 1 calibration sheet via corner fiducials (or falls back to Freeform Paper Mode)."""
    if not photo_path.exists():
        raise FileNotFoundError(f"Photo not found: {photo_path}")

    img_bgr = _load_bgr_image(photo_path, max_dim=0)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {photo_path}")

    src_pts = _detect_fiducials(img_bgr)
    if src_pts is not None:
        M = cv2.getPerspectiveTransform(src_pts, FIDUCIAL_CENTERS)
        warped = cv2.warpPerspective(img_bgr, M, (CANON_W, CANON_H), flags=cv2.INTER_CUBIC)
        print("[Alignment] Detected 4 corner registration markers and aligned sheet cleanly.")
    elif allow_freeform:
        print("[Freeform Mode] No 4 corner squares detected -> extracting directly from normal paper photo (no printer needed)!")
        return extract_glyphs_from_freeform_photo(
            photo_path=photo_path,
            glyph_dir=glyph_dir,
            ink_mode=ink_mode,
            preview_out=preview_out,
        )
    elif allow_no_fiducials:
        print("[Warning] Could not detect all 4 corner black squares; resizing image directly (--allow_no_fiducials).")
        warped = cv2.resize(img_bgr, (CANON_W, CANON_H), interpolation=cv2.INTER_CUBIC)
    else:
        msg = (
            f"Could not detect all 4 corner black alignment squares in '{photo_path.name}'.\n"
            "  - Step 2 ('3. Extract 79 Glyphs') ONLY works on the printed/tablet 79-Box Page 1 Sheet\n"
            "    from '1. Create Calibration PDF' (keep all 4 black corner squares visible).\n"
            "  - Freeform lined notebook photos (like handwriting_style.jpeg) or old assignments belong in\n"
            "    'Your Handwritten PDFs & Work Photos (data/raw_assignments/)' below instead!"
        )
        print(f"[Error] {msg}")
        raise ValueError(msg)

    for sub in ["upper", "lower", "digits", "symbols"]:
        (glyph_dir / sub).mkdir(parents=True, exist_ok=True)

    import json

    cells = build_calibration_cells()
    extracted = []
    pad_in = 14
    metrics_p = glyph_dir / "glyph_metrics.json"
    glyph_metrics: dict = {}
    if metrics_p.exists():
        try:
            old_m = json.loads(metrics_p.read_text(encoding="utf-8"))
            if isinstance(old_m, dict):
                glyph_metrics = old_m
        except Exception:
            glyph_metrics = {}

    for idx, (disp, sub, stem, tag) in enumerate(cells):
        bx, by, bw, bh = get_cell_rect(idx)
        crop = warped[by + pad_in:by + bh - pad_in, bx + pad_in:bx + bw - pad_in]
        glyph, bbox = _cell_to_rgba(crop, ink_mode=ink_mode, return_bbox=True)
        if glyph is not None:
            out_path = glyph_dir / sub / f"{stem}.png"
            glyph.save(str(out_path))
            extracted.append((tag, glyph))
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                ink_h = max(1, y2 - y1)
                ink_w = max(1, x2 - x1)
                cell_base_y = float(int(bh * 0.68) - pad_in)
                base_ratio = (cell_base_y - float(y1)) / float(ink_h)
                if 0.22 <= base_ratio <= 1.45:
                    glyph_metrics[f"{sub}/{stem}"] = {
                        "baseline_ratio": round(float(base_ratio), 4),
                        "ink_h": int(ink_h),
                        "ink_w": int(ink_w),
                    }

    if glyph_metrics:
        metrics_p.write_text(json.dumps(glyph_metrics, indent=2), encoding="utf-8")

    sym_dir = glyph_dir / "symbols"
    if (sym_dir / "dot.png").exists():
        shutil.copy2(str(sym_dir / "dot.png"), str(sym_dir / "bullet.png"))
    if (sym_dir / "minus.png").exists():
        shutil.copy2(str(sym_dir / "minus.png"), str(sym_dir / "dash.png"))
        shutil.copy2(str(sym_dir / "minus.png"), str(sym_dir / "hyphen.png"))
    if (sym_dir / "lparen.png").exists():
        shutil.copy2(str(sym_dir / "lparen.png"), str(sym_dir / "bracket_l.png"))
    if (sym_dir / "rparen.png").exists():
        shutil.copy2(str(sym_dir / "rparen.png"), str(sym_dir / "bracket_r.png"))

    if extracted and preview_out is not None:
        preview_out.parent.mkdir(parents=True, exist_ok=True)
        cw, ch = 130, 120
        cols = 10
        rows = (len(extracted) + cols - 1) // cols
        sheet = np.full((rows * ch, cols * cw, 3), 248, dtype=np.uint8)
        for i, (tag, g_img) in enumerate(extracted):
            r_idx, c_idx = i // cols, i % cols
            x0, y0 = c_idx * cw, r_idx * ch
            arr = cv2.cvtColor(np.array(g_img), cv2.COLOR_RGBA2BGRA)
            gh, gw = arr.shape[:2]
            sc = min(1.0, 72.0 / max(1, gh), 96.0 / max(1, gw))
            nw, nh = max(1, int(gw * sc)), max(1, int(gh * sc))
            res = cv2.resize(arr, (nw, nh))
            a = res[:, :, 3:4] / 255.0
            px = x0 + (cw - nw) // 2
            py = y0 + 26 + (80 - nh) // 2
            sheet[py:py + nh, px:px + nw] = (sheet[py:py + nh, px:px + nw] * (1.0 - a) + res[:, :, :3] * a).astype(np.uint8)
            cv2.putText(sheet, str(tag), (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
            cv2.rectangle(sheet, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (215, 215, 215), 1)
        cv2.imwrite(str(preview_out), sheet)
        print(f"[Preview] Saved glyph verification grid: {preview_out}")

    print(f"[Done] Extracted {len(extracted)}/{len(cells)} glyphs into {glyph_dir}")
    return len(extracted)


def _segment_freeform_characters(img_bgr: np.ndarray) -> list[list[tuple[int, int, int, int]]]:
    """
    Segments individually spaced characters written on ANY plain or lined notebook page
    (no printed boxes or corner markers needed):
    - Strips outer dark spiral bindings / desk borders
    - Normalizes uneven camera lighting and removes horizontal ruled lines & vertical margin rules
    - Clusters characters into reading-order rows and merges multi-part glyphs (i, j, !, ?, =, :, ;, ", %)
    Returns list of rows, each row containing sorted (x1, y1, x2, y2) character boxes.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Mask out ONLY genuine dark spiral bindings / desk borders on outer 16% edges
    x_min_safe = int(w * 0.02)
    x_max_safe = int(w * 0.98)
    mid_band = gray[int(h * 0.20):int(h * 0.82), :]
    paper_med = float(np.median(mid_band[:, int(w * 0.32):int(w * 0.68)]))
    col_med = np.median(mid_band, axis=0)
    col_p12 = np.percentile(mid_band, 12, axis=0)
    dark_cols = (col_med < (paper_med - 35.0)) | (col_p12 < (paper_med - 52.0))
    l_dark = np.where(dark_cols[:int(w * 0.16)])[0]
    r_dark = np.where(dark_cols[int(w * 0.84):])[0] + int(w * 0.84)
    if l_dark.size >= 4:
        x_min_safe = max(x_min_safe, int(l_dark.max()) + max(6, int(w * 0.01)))
    if r_dark.size >= 4:
        x_max_safe = min(x_max_safe, int(r_dark.min()) - max(6, int(w * 0.01)))

    sig_full = max(18.0, w * 0.025)
    ds = 4 if min(h, w) >= 400 else 1
    if ds > 1:
        small_g = cv2.resize(gray, (max(32, w // ds), max(32, h // ds)), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(small_g, (0, 0), sigmaX=max(4.5, sig_full / ds))
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sig_full)
    bg = np.maximum(bg, 45.0)
    norm = np.clip((gray / bg) * 250.0, 0, 255)
    sample_view = norm[::4, ::4] if min(h, w) >= 400 else norm
    diff = np.maximum(0.0, float(np.percentile(sample_view, 93)) - norm)
    ink_bin = ((diff > 32.0).astype(np.uint8)) * 255

    # Suppress horizontal ruled lines & long vertical margin lines while preserving pen strokes that cross them
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, w // 12), 1))
    ruled_h = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, horiz_k)
    crossing_h = (ruled_h > 0) & ((np.roll(ink_bin, 3, axis=0) > 0) | (np.roll(ink_bin, -3, axis=0) > 0))
    ruled_h[crossing_h] = 0
    ink_bin = cv2.subtract(ink_bin, ruled_h)

    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(75, h // 8)))
    ruled_v = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, vert_k)
    crossing_v = (ruled_v > 0) & ((np.roll(ink_bin, 3, axis=1) > 0) | (np.roll(ink_bin, -3, axis=1) > 0))
    ruled_v[crossing_v] = 0
    ink_bin = cv2.subtract(ink_bin, ruled_v)

    # Clear outer edges where spiral rings / shadows sit
    ink_bin[:, :x_min_safe] = 0
    ink_bin[:, x_max_safe:] = 0
    ink_bin[:int(h * 0.02), :] = 0
    ink_bin[int(h * 0.98):, :] = 0

    num_l, _labels, stats, _ = cv2.connectedComponentsWithStats((ink_bin > 0).astype(np.uint8), connectivity=8)
    min_area = max(5, int((h * w) / 450000))
    raw_comps = []
    for ci in range(1, num_l):
        cx = int(stats[ci, cv2.CC_STAT_LEFT])
        cy = int(stats[ci, cv2.CC_STAT_TOP])
        cw = int(stats[ci, cv2.CC_STAT_WIDTH])
        ch = int(stats[ci, cv2.CC_STAT_HEIGHT])
        area = int(stats[ci, cv2.CC_STAT_AREA])
        if area < min_area or cw > int(w * 0.22) or ch > int(h * 0.16):
            continue
        raw_comps.append((cx, cy, cx + cw, cy + ch))

    if not raw_comps:
        return []

    tall_hs = [b[3] - b[1] for b in raw_comps if (b[3] - b[1]) >= max(10, int(h * 0.008))]
    med_h = float(np.median(tall_hs)) if tall_hs else float(np.median([b[3] - b[1] for b in raw_comps]))
    med_h = max(14.0, med_h)

    # 1. Cluster primary components into rows by vertical overlap OR center proximity
    #    (keeps tall ascenders 'b,d,h' and descenders 'g,j,p,q,y' on the exact same row!)
    y_tol = max(24.0, med_h * 1.15)
    primary = [b for b in raw_comps if max(b[2] - b[0], b[3] - b[1]) >= med_h * 0.36]
    small_parts = [b for b in raw_comps if max(b[2] - b[0], b[3] - b[1]) < med_h * 0.36]
    if not primary:
        primary = raw_comps
        small_parts = []

    primary.sort(key=lambda b: 0.5 * (b[1] + b[3]))
    rows_raw: list[dict] = []
    for box in primary:
        cy = 0.5 * (box[1] + box[3])
        if not rows_raw:
            rows_raw.append({"cy": cy, "y1": box[1], "y2": box[3], "boxes": [box]})
            continue
        last_r = rows_raw[-1]
        v_overlap = min(last_r["y2"], box[3]) - max(last_r["y1"], box[1])
        same_row = (abs(cy - last_r["cy"]) <= y_tol) or (v_overlap >= max(4, int(med_h * 0.20)))
        if same_row:
            last_r["boxes"].append(box)
            last_r["y1"] = min(last_r["y1"], box[1])
            last_r["y2"] = max(last_r["y2"], box[3])
            last_r["cy"] = float(np.median([0.5 * (b[1] + b[3]) for b in last_r["boxes"]]))
        else:
            rows_raw.append({"cy": cy, "y1": box[1], "y2": box[3], "boxes": [box]})

    # Attach dots/small punctuation (., :, ;, ', ", i/j dots, - bar) to nearest row (or new row if symbol line)
    for sp in small_parts:
        scy = 0.5 * (sp[1] + sp[3])
        best_r = min(rows_raw, key=lambda r: abs(scy - r["cy"]))
        if abs(scy - best_r["cy"]) <= med_h * 1.45 or (best_r["y1"] - med_h * 0.55 <= scy <= best_r["y2"] + med_h * 0.55):
            best_r["boxes"].append(sp)
        else:
            rows_raw.append({"cy": scy, "y1": sp[1], "y2": sp[3], "boxes": [sp]})

    rows_raw.sort(key=lambda r: r["cy"])
    # Merge any split sub-row (e.g. descender tails or punctuation sitting right against a row)
    merged_rows_raw: list[dict] = []
    for r in rows_raw:
        if merged_rows_raw and (r["y1"] - merged_rows_raw[-1]["y2"]) <= max(10, int(med_h * 0.42)):
            merged_rows_raw[-1]["boxes"].extend(r["boxes"])
            merged_rows_raw[-1]["y1"] = min(merged_rows_raw[-1]["y1"], r["y1"])
            merged_rows_raw[-1]["y2"] = max(merged_rows_raw[-1]["y2"], r["y2"])
            merged_rows_raw[-1]["cy"] = float(np.median([0.5 * (b[1] + b[3]) for b in merged_rows_raw[-1]["boxes"]]))
        else:
            merged_rows_raw.append(r)
    rows_raw = merged_rows_raw

    # 2. Within each row, merge multi-part characters (i, j, !, ?, =, :, ;, ", %)
    final_rows: list[list[tuple[int, int, int, int]]] = []
    x_overlap_tol = max(3, int(med_h * 0.14))
    quote_gap_tol = max(4, int(med_h * 0.24))

    for row in rows_raw:
        boxes = sorted(row["boxes"], key=lambda b: b[0])
        merged: list[list[int]] = []
        for x1, y1, x2, y2 in boxes:
            if not merged:
                merged.append([x1, y1, x2, y2])
                continue
            prev = merged[-1]
            pw, ph = prev[2] - prev[0], prev[3] - prev[1]
            cw, ch = x2 - x1, y2 - y1
            x_gap = x1 - prev[2]

            # Case 1: Horizontally overlapping or tightly aligned stacked parts (i, j, !, ?, =, :, ;)
            stacked = x_gap <= x_overlap_tol and (
                min(prev[2], x2) - max(prev[0], x1) >= -x_overlap_tol
            ) and (min(ph, ch) < med_h * 0.72 or (abs(y1 - prev[3]) < med_h * 0.85 and x_gap < 0))

            # Case 2: Double quote " (two short upper ticks very close together)
            both_upper_ticks = (
                ph < med_h * 0.50 and ch < med_h * 0.50
                and pw < med_h * 0.42 and cw < med_h * 0.42
                and 0 <= x_gap <= quote_gap_tol
                and abs(y1 - prev[1]) <= med_h * 0.35
            )

            # Case 3: Percent % (small circle right next to diagonal slash)
            percent_part = (
                x_gap <= max(2, int(med_h * 0.10))
                and (max(pw, ph) < med_h * 0.55 or max(cw, ch) < med_h * 0.55)
                and (prev[2] - prev[0] + cw) < med_h * 1.45
            )

            if stacked or both_upper_ticks or percent_part:
                prev[0] = min(prev[0], x1)
                prev[1] = min(prev[1], y1)
                prev[2] = max(prev[2], x2)
                prev[3] = max(prev[3], y2)
            else:
                merged.append([x1, y1, x2, y2])

        # Filter out lone stray edge specks that aren't part of a real character row
        if len(merged) >= 2:
            final_rows.append([(b[0], b[1], b[2], b[3]) for b in merged])

    return final_rows


def extract_glyphs_from_freeform_photo(
    photo_path: Path,
    glyph_dir: Path = DEFAULT_GLYPH_DIR,
    ink_mode: str = "original",
    preview_out: Optional[Path] = DEFAULT_PREVIEW_OUT,
) -> int:
    """
    Extracts personal handwriting glyphs (A-Z, a-z, 0-9, and optional 17 symbols) directly from a
    normal plain or lined notebook page photo — NO printer and NO 4 corner squares required!
    Uses row-aware alignment when the user follows the 5- or 6-line on-screen writing guide,
    falling back to sequential reading order otherwise, and saves per-glyph baseline metrics.
    """
    import json

    photo_path = Path(photo_path)
    glyph_dir = Path(glyph_dir)
    if not photo_path.exists():
        raise FileNotFoundError(f"Photo not found: {photo_path}")

    img_bgr = _load_bgr_image(photo_path, max_dim=0)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {photo_path}")

    h, w = img_bgr.shape[:2]
    rows = _segment_freeform_characters(img_bgr)
    total_found = sum(len(r) for r in rows)
    if total_found < 10:
        raise ValueError(
            f"Only detected {total_found} character(s) in '{photo_path.name}'. "
            "Write A-Z, a-z, 0-9 clearly on plain or lined paper with small finger-spaces between letters and take a sharp overhead photo."
        )

    for sub in ("upper", "lower", "digits", "symbols"):
        (glyph_dir / sub).mkdir(parents=True, exist_ok=True)

    cells = build_calibration_cells()
    row_slices = [
        cells[0:13],   # A..M
        cells[13:26],  # N..Z
        cells[26:39],  # a..m
        cells[39:52],  # n..z
        cells[52:62],  # 0..9
        cells[62:79],  # + - = / ( ) % $ # . , ! ? : ; " '
    ]

    # Decide between row-aware mapping (prevents 1 typo in row 1 from shifting rows 2-6!) vs sequential
    use_row_aware = False
    if len(rows) in (5, 6):
        checks = [
            abs(len(rows[i]) - len(row_slices[i])) <= 3
            for i in range(len(rows))
        ]
        if sum(checks) >= len(rows) - 1:
            use_row_aware = True

    pairs: list[tuple[tuple[int, int, int, int], tuple[str, str, str, str], float]] = []
    descender_chars = {"g", "j", "p", "q", "y", ","}

    if use_row_aware:
        print(f"[Freeform Mode] Detected {len(rows)} aligned rows ({total_found} characters) -> using row-aware mapping.")
        for r_idx, r_boxes in enumerate(rows):
            target_cells = row_slices[r_idx]
            # Estimate row baseline from bottom edge of non-descender items
            non_desc_ys = [
                r_boxes[i][3]
                for i in range(min(len(r_boxes), len(target_cells)))
                if target_cells[i][0] not in descender_chars and (r_boxes[i][3] - r_boxes[i][1]) >= 10
            ]
            row_base_y = float(np.median(non_desc_ys)) if non_desc_ys else float(np.median([b[3] for b in r_boxes]))
            for box, cell in zip(r_boxes, target_cells):
                pairs.append((box, cell, row_base_y))
    else:
        print(f"[Freeform Mode] Detected {total_found} characters across {len(rows)} row(s) -> using reading-order mapping.")
        flat_items = []
        for r_boxes in rows:
            row_base_y = float(np.percentile([b[3] for b in r_boxes], 65))
            for box in r_boxes:
                flat_items.append((box, row_base_y))
        for (box, row_base_y), cell in zip(flat_items, cells):
            pairs.append((box, cell, row_base_y))

    metrics_p = glyph_dir / "glyph_metrics.json"
    glyph_metrics: dict = {}
    if metrics_p.exists():
        try:
            old_m = json.loads(metrics_p.read_text(encoding="utf-8"))
            if isinstance(old_m, dict):
                glyph_metrics = old_m
        except Exception:
            glyph_metrics = {}

    extracted = []
    pad = 8
    for (x1, y1, x2, y2), (_disp, sub, stem, tag), row_base_y in pairs:
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = img_bgr[cy1:cy2, cx1:cx2]
        glyph, bbox = _cell_to_rgba(crop, ink_mode=ink_mode, return_bbox=True)
        if glyph is not None:
            out_path = glyph_dir / sub / f"{stem}.png"
            glyph.save(str(out_path))
            extracted.append((tag, glyph))
            if bbox is not None:
                gx1, gy1, gx2, gy2 = bbox
                ink_h = max(1, gy2 - gy1)
                ink_w = max(1, gx2 - gx1)
                rel_base = (row_base_y - float(cy1)) - float(gy1)
                base_ratio = rel_base / float(ink_h)
                if 0.22 <= base_ratio <= 1.45:
                    glyph_metrics[f"{sub}/{stem}"] = {
                        "baseline_ratio": round(float(base_ratio), 4),
                        "ink_h": int(ink_h),
                        "ink_w": int(ink_w),
                    }

    if glyph_metrics:
        metrics_p.write_text(json.dumps(glyph_metrics, indent=2), encoding="utf-8")

    sym_dir = glyph_dir / "symbols"
    if (sym_dir / "dot.png").exists():
        shutil.copy2(str(sym_dir / "dot.png"), str(sym_dir / "bullet.png"))
    if (sym_dir / "minus.png").exists():
        shutil.copy2(str(sym_dir / "minus.png"), str(sym_dir / "dash.png"))
        shutil.copy2(str(sym_dir / "minus.png"), str(sym_dir / "hyphen.png"))
    if (sym_dir / "lparen.png").exists():
        shutil.copy2(str(sym_dir / "lparen.png"), str(sym_dir / "bracket_l.png"))
    if (sym_dir / "rparen.png").exists():
        shutil.copy2(str(sym_dir / "rparen.png"), str(sym_dir / "bracket_r.png"))

    if extracted and preview_out is not None:
        preview_out.parent.mkdir(parents=True, exist_ok=True)
        cw_p, ch_p = 130, 120
        cols = 10
        p_rows = (len(extracted) + cols - 1) // cols
        sheet = np.full((p_rows * ch_p, cols * cw_p, 3), 248, dtype=np.uint8)
        for i, (tag, g_img) in enumerate(extracted):
            r_idx, c_idx = i // cols, i % cols
            x0, y0 = c_idx * cw_p, r_idx * ch_p
            arr = cv2.cvtColor(np.array(g_img), cv2.COLOR_RGBA2BGRA)
            gh, gw = arr.shape[:2]
            sc = min(1.0, 72.0 / max(1, gh), 96.0 / max(1, gw))
            nw, nh = max(1, int(gw * sc)), max(1, int(gh * sc))
            res = cv2.resize(arr, (nw, nh))
            a = res[:, :, 3:4] / 255.0
            px = x0 + (cw_p - nw) // 2
            py = y0 + 26 + (80 - nh) // 2
            sheet[py:py + nh, px:px + nw] = (sheet[py:py + nh, px:px + nw] * (1.0 - a) + res[:, :, :3] * a).astype(np.uint8)
            cv2.putText(sheet, str(tag), (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
            cv2.rectangle(sheet, (x0, y0), (x0 + cw_p - 1, y0 + ch_p - 1), (215, 215, 215), 1)
        cv2.imwrite(str(preview_out), sheet)
        print(f"[Preview] Saved glyph verification grid: {preview_out}")

    print(f"[Done] Freeform Paper Mode extracted {len(extracted)}/{len(cells)} glyphs into {glyph_dir}")
    return len(extracted)


def _segment_ink_lines_and_words(img_bgr: np.ndarray):
    """Shared local illumination normalization, rule-line suppression, and line-ordered word boxes."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Estimate smooth paper background at 1/4 resolution (~16x faster GaussianBlur on high-res photos)
    sig_full = max(18.0, w * 0.025)
    ds = 4 if min(h, w) >= 400 else 1
    if ds > 1:
        small_g = cv2.resize(gray, (max(32, w // ds), max(32, h // ds)), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(small_g, (0, 0), sigmaX=max(4.5, sig_full / ds))
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sig_full)
    bg = np.maximum(bg, 45.0)
    norm = np.clip((gray / bg) * 250.0, 0, 255)
    sample_view = norm[::4, ::4] if min(h, w) >= 400 else norm
    diff = np.maximum(0.0, float(np.percentile(sample_view, 93)) - norm)
    ink_bin = ((diff > 36.0).astype(np.uint8)) * 255

    # Remove long horizontal ruled notebook lines cleanly so word boxes separate accurately
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, w // 12), 1))
    ruled = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, horiz_k)
    ink_bin = cv2.subtract(ink_bin, ruled)

    gap_w = max(8, min(28, int(w * 0.011)))
    merge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_w, 3))
    merged = cv2.dilate(ink_bin, merge_k, iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bx < int(w * 0.03) or (bx + bw) > int(w * 0.97) or by < int(h * 0.04) or (by + bh) > int(h * 0.97):
            continue
        if bw < 16 or bh < 14 or bw > int(w * 0.45) or bh > int(h * 0.14):
            continue
        raw_boxes.append((bx, by, bw, bh))

    if not raw_boxes:
        return ink_bin, []

    med_h = float(np.median([b[3] for b in raw_boxes]))
    y_tol = max(14.0, med_h * 0.65)
    raw_boxes.sort(key=lambda b: b[1] + b[3] * 0.5)
    lines = []
    for box in raw_boxes:
        cy = box[1] + box[3] * 0.5
        if not lines or abs(cy - lines[-1]["cy"]) > y_tol:
            lines.append({"cy": cy, "boxes": [box]})
        else:
            lines[-1]["boxes"].append(box)
            ys_c = [b[1] + b[3] * 0.5 for b in lines[-1]["boxes"]]
            lines[-1]["cy"] = float(np.mean(ys_c))

    for ln in lines:
        ln["boxes"].sort(key=lambda b: b[0])
    return ink_bin, lines


def extract_words_from_page2(
    photo_path: Path,
    glyph_dir: Path = DEFAULT_GLYPH_DIR,
    ink_mode: str = "original",
    reference_text: str = "",
) -> int:
    """
    Auto-extracts written whole-word cutouts from a Page 2 training photo (or notebook sheet
    matching Page 2 sentences/paragraphs) into data/user_glyphs/words/ + manifest.json.
    """
    import json
    import re

    if not photo_path.exists():
        raise FileNotFoundError(f"Page 2 photo not found: {photo_path}")
    img_bgr = _load_bgr_image(photo_path, max_dim=0)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {photo_path}")

    h, w = img_bgr.shape[:2]
    _ink_bin, lines = _segment_ink_lines_and_words(img_bgr)
    ordered_boxes = [box for ln in lines for box in ln["boxes"]]

    if not ordered_boxes:
        print("[Page2 Extractor] No clear handwritten word boxes found in photo.")
        return 0

    # Map extracted word crops onto Page 2 reference tokens
    src_text = reference_text.strip() or ("\n".join(TRAINING_SENTENCES) + "\n" + TRAINING_PARAGRAPH_1 + "\n" + TRAINING_PARAGRAPH_2)
    ref_tokens = []
    for raw_t in src_text.split():
        cleaned = re.sub(r'^[\"\'\(\[#•]+|[\"\'\),.;:!?\]]+$', '', raw_t).strip()
        if cleaned and any(c.isalpha() for c in cleaned) and 2 <= len(cleaned) <= 16:
            ref_tokens.append(cleaned)

    words_dir = glyph_dir / "words"
    words_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = words_dir / "manifest.json"
    manifest = {}
    if manifest_p.exists():
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    pair_count = min(len(ordered_boxes), len(ref_tokens))
    saved = 0
    seen_words = set()
    for idx in range(pair_count):
        word_key = ref_tokens[idx]
        if word_key in seen_words and idx > 12:
            continue
        bx, by, bw, bh = ordered_boxes[idx]
        crop = img_bgr[max(0, by - 4):min(h, by + bh + 4), max(0, bx - 4):min(w, bx + bw + 4)]
        rgba = _cell_to_rgba(crop, ink_mode=ink_mode)
        if rgba is None or rgba.width < 12 or rgba.height < 10:
            continue

        safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", word_key) or "word"
        v_i = 1
        while (words_dir / f"{safe_stem}__p2_{v_i}.png").exists():
            v_i += 1
        fname = f"{safe_stem}__p2_{v_i}.png"
        rgba.save(str(words_dir / fname))
        has_desc = any(c in "gjpqy" for c in word_key)
        manifest.setdefault(word_key, []).append({
            "file": fname,
            "baseline_ratio": 0.74 if has_desc else 0.88,
            "cap_ratio": 0.62 if has_desc else 0.76,
        })
        seen_words.add(word_key)
        saved += 1

    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Page2 Extractor] Auto-extracted {saved} whole-word variation(s) into {words_dir}")
    return saved


def _save_word_cutout(words_dir: Path, manifest: dict, word_key: str, crop_bgr: np.ndarray, ink_mode: str, prefix: str = "work") -> bool:
    """Saves an RGBA word cutout into data/user_glyphs/words/ and registers it in manifest."""
    import re

    rgba = _cell_to_rgba(crop_bgr, ink_mode=ink_mode)
    if rgba is None or rgba.width < 12 or rgba.height < 10:
        return False

    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", word_key) or "word"
    v_i = 1
    while (words_dir / f"{safe_stem}__{prefix}_{v_i}.png").exists():
        v_i += 1
    fname = f"{safe_stem}__{prefix}_{v_i}.png"
    rgba.save(str(words_dir / fname))
    has_desc = any(c in "gjpqy" for c in word_key)
    manifest.setdefault(word_key, []).append({
        "file": fname,
        "baseline_ratio": 0.74 if has_desc else 0.88,
        "cap_ratio": 0.62 if has_desc else 0.76,
    })
    return True


def clear_harvested_work_samples(glyph_dir: Path = DEFAULT_GLYPH_DIR) -> int:
    """Removes work-harvested variants (*_work*.png, *__work_*.png) & style_profile.json cleanly."""
    import json

    removed = 0
    for sub in ("upper", "lower", "digits", "symbols"):
        d = glyph_dir / sub
        if d.exists():
            for p in d.glob("*_work*.png"):
                p.unlink(missing_ok=True)
                removed += 1

    words_dir = glyph_dir / "words"
    if words_dir.exists():
        removed_files = set()
        for p in words_dir.glob("*__work_*.png"):
            removed_files.add(p.name)
            p.unlink(missing_ok=True)
            removed += 1
        manifest_p = words_dir / "manifest.json"
        if removed_files and manifest_p.exists():
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                for k in list(manifest.keys()):
                    manifest[k] = [e for e in manifest[k] if e.get("file") not in removed_files]
                    if not manifest[k]:
                        manifest.pop(k, None)
                manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            except Exception:
                pass

    prof_p = glyph_dir / "style_profile.json"
    if prof_p.exists():
        prof_p.unlink(missing_ok=True)
    print(f"[Option A Harvester] Cleared {removed} harvested work variation(s).")
    return removed


def harvest_samples_from_work(
    raw_dir: Path,
    glyph_dir: Path = DEFAULT_GLYPH_DIR,
    ink_mode: str = "original",
    max_variants_per_char: int = 4,
) -> dict:
    """
    Harvests authentic handwriting style metrics (slant angle, word spacing), isolated character
    variations matched against the user's Page 1 glyphs, and whole-word cutouts (via optional AI Vision
    or Option B processed labels when available) from PDFs and assignment photos in raw_dir.
    Works 100% offline with zero GPU/PyTorch required.
    """
    import json
    import re
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24 clean import (no deprecation warning)
    except ImportError:
        import fitz

    raw_dir = Path(raw_dir)
    glyph_dir = Path(glyph_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract pages from any user work PDFs into extracted_pdf_pages/
    page_images: list[Path] = []
    extract_dir = raw_dir / "extracted_pdf_pages"
    pdf_files = sorted(
        p for p in raw_dir.rglob("*.pdf")
        if "extracted_pdf_pages" not in p.parts
        and "glyph_sheet" not in p.name.lower()
        and "calibration" not in p.name.lower()
    )
    for pdf_p in pdf_files:
        extract_dir.mkdir(parents=True, exist_ok=True)
        try:
            with fitz.open(str(pdf_p)) as doc:
                print(f"[Work Harvester] Extracting {len(doc)} page(s) from {pdf_p.name}...")
                mtx = fitz.Matrix(160.0 / 72.0, 160.0 / 72.0)
                for idx_p, page in enumerate(doc):
                    out_p = extract_dir / f"{pdf_p.stem}_workpage_{idx_p + 1:03d}.png"
                    if not out_p.exists():
                        page.get_pixmap(matrix=mtx).save(str(out_p))
                    page_images.append(out_p)
        except Exception as exc:
            print(f"[Work Harvester] Warning reading PDF {pdf_p.name}: {exc}")

    # Collect standalone handwritten photos (skip calibration sheets)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    seen_imgs = {p.resolve() for p in page_images}
    for p in sorted(raw_dir.rglob("*")):
        if p.suffix.lower() in valid_exts and "glyph_sheet" not in p.name.lower() and p.resolve() not in seen_imgs:
            page_images.append(p)
            seen_imgs.add(p.resolve())

    # 2. Load distinct lowercase/digit base glyphs into a vectorized (N_tpl, 1024) matrix.
    # Skip uppercase & highly ambiguous forms so capital letters in assignments never poison lowercase glyphs.
    skip_ambiguous = {"l", "I", "1", "O", "0", "o"}
    x_height_only = set("acemnorsuvwxz")
    tpl_meta: list[tuple[str, str, float]] = []
    tpl_rows: list[np.ndarray] = []
    for sub in ("lower", "digits"):
        d = glyph_dir / sub
        if not d.exists():
            continue
        for gp in sorted(d.glob("*.png")):
            if "_" in gp.stem or gp.stem in skip_ambiguous:
                continue
            with Image.open(gp) as im_g:
                a = np.asarray(im_g.convert("RGBA"))[:, :, 3]
            if a.size == 0 or np.count_nonzero(a > 30) < 25:
                continue
            ys_t, xs_t = np.where(a > 30)
            t_ar = (int(xs_t.max()) - int(xs_t.min()) + 1) / float(max(1, int(ys_t.max()) - int(ys_t.min()) + 1))
            tpl = cv2.resize(a.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
            tpl_norm = (tpl - tpl.mean()) / (tpl.std() + 1e-5)
            tpl_meta.append((sub, gp.stem, t_ar))
            tpl_rows.append(tpl_norm.reshape(-1))
    tpl_matrix: Optional[np.ndarray] = (
        np.vstack(tpl_rows).astype(np.float32) if tpl_rows else None
    )

    slant_samples = []
    gap_ratio_samples = []
    letter_gap_ratios = []
    baseline_drift_samples = []
    comp_height_samples = []
    char_added = 0
    char_counts: dict[str, int] = {}
    for sub in ("upper", "lower", "digits"):
        d = glyph_dir / sub
        if d.exists():
            for wp in d.glob("*_work*.png"):
                stem = wp.stem.split("_work")[0]
                char_counts[stem] = char_counts.get(stem, 0) + 1

    words_dir = glyph_dir / "words"
    words_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = words_dir / "manifest.json"
    manifest = {}
    if manifest_p.exists():
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    words_added = 0

    # Check optional AI Vision config for optional whole-word line transcription
    api_cfg = {}
    cache_dir_cfg = glyph_dir.parent.parent / ".cache"
    cfg_path = cache_dir_cfg / "gui_config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            prov = str(cfg.get("api_provider", "disabled")).strip().lower()
            raw_k = str(cfg.get("api_key", "")).strip()
            try:
                from gui.secret_store import load_api_key
                eff_k = load_api_key(cache_dir_cfg, fallback_plain=raw_k)
            except Exception:
                eff_k = raw_k
            if prov in ("gemini", "openai", "ollama") and (eff_k or prov == "ollama"):
                cfg["api_key"] = eff_k
                api_cfg = cfg
        except Exception:
            api_cfg = {}

    # 3. Analyze each page for style metrics, isolated char variants, & optional AI line transcripts
    ai_lines_budget = 6
    total_pages = len(page_images)
    if total_pages > 0:
        print(f"[Work Harvester] Processing {total_pages} page(s)...")

    for idx_page, img_path in enumerate(page_images, start=1):
        img_bgr = _load_bgr_image(img_path, max_dim=1800)
        if img_bgr is None:
            continue
        # Skip accidental Page 1 calibration sheet grids cleanly
        if _detect_fiducials(img_bgr) is not None and "workpage" not in img_path.name:
            print(f"[Work Harvester] Page {idx_page}/{total_pages}: {img_path.name} (calibration grid skipped)")
            continue

        h, w = img_bgr.shape[:2]
        ink_bin, lines = _segment_ink_lines_and_words(img_bgr)
        if not lines:
            print(f"[Work Harvester] Page {idx_page}/{total_pages}: {img_path.name} (no ink lines detected)")
            continue

        all_boxes = [b for ln in lines for b in ln["boxes"]]
        med_bh = max(14.0, float(np.median([b[3] for b in all_boxes])))

        # Measure horizontal word gaps, organic baseline drift & intra-word letter tightness
        for ln in lines:
            bs = ln["boxes"]
            for i in range(1, len(bs)):
                gap = bs[i][0] - (bs[i - 1][0] + bs[i - 1][2])
                if 0.15 * med_bh <= gap <= 2.4 * med_bh:
                    gap_ratio_samples.append(gap / med_bh)
            if len(bs) >= 4:
                xs_b = np.array([b[0] + b[2] * 0.5 for b in bs], dtype=np.float32)
                ys_b = np.array([b[1] + b[3] for b in bs], dtype=np.float32)
                try:
                    slope_l, intercept_l = np.polyfit(xs_b, ys_b, 1)
                    resid = ys_b - (slope_l * xs_b + intercept_l)
                    drift_norm = float(np.std(resid)) / max(12.0, med_bh)
                    if 0.005 <= drift_norm <= 0.18:
                        baseline_drift_samples.append(drift_norm)
                except Exception:
                    pass
            # Measure inter-character spacing tightness inside each word box
            for bx, by, bw, bh in bs[:12]:
                w_roi = ink_bin[by:by + bh, bx:bx + bw]
                if w_roi.size == 0 or bw < 24:
                    continue
                nl_w, _lw, st_w, _ = cv2.connectedComponentsWithStats((w_roi > 0).astype(np.uint8), connectivity=8)
                sub_xs = []
                for wi in range(1, nl_w):
                    wa = int(st_w[wi, cv2.CC_STAT_AREA])
                    wh_i = int(st_w[wi, cv2.CC_STAT_HEIGHT])
                    if wa >= 16 and wh_i >= max(8, int(med_bh * 0.25)):
                        wl_i = int(st_w[wi, cv2.CC_STAT_LEFT])
                        ww_i = int(st_w[wi, cv2.CC_STAT_WIDTH])
                        sub_xs.append((wl_i, wl_i + ww_i))
                if len(sub_xs) >= 2:
                    sub_xs.sort(key=lambda t: t[0])
                    for si in range(1, len(sub_xs)):
                        cg = sub_xs[si][0] - sub_xs[si - 1][1]
                        if -0.08 * med_bh <= cg <= 0.28 * med_bh:
                            letter_gap_ratios.append(cg / med_bh)

        # Inspect connected components on clean ink mask -> slant + batch isolated char matching
        num_l, _lbl, stats, _ = cv2.connectedComponentsWithStats((ink_bin > 0).astype(np.uint8), connectivity=8)
        cand_vecs: list[np.ndarray] = []
        cand_rects: list[tuple[int, int, int, int]] = []
        page_chars = 0
        min_ch = max(12, int(med_bh * 0.28))
        min_cw = max(8, int(med_bh * 0.18))
        max_ch = int(med_bh * 2.2)
        max_cw = int(med_bh * 2.0)

        for ci in range(1, num_l):
            cx, cy, cw, ch, area = (
                int(stats[ci, cv2.CC_STAT_LEFT]),
                int(stats[ci, cv2.CC_STAT_TOP]),
                int(stats[ci, cv2.CC_STAT_WIDTH]),
                int(stats[ci, cv2.CC_STAT_HEIGHT]),
                int(stats[ci, cv2.CC_STAT_AREA]),
            )
            if area < 28 or ch < min_ch or cw < min_cw or ch > max_ch or cw > max_cw:
                continue
            density = area / float(max(1, cw * ch))
            if density < 0.04 or density > 0.92:
                continue
            comp_height_samples.append(ch)
            comp_roi = (ink_bin[cy:cy + ch, cx:cx + cw] > 0).astype(np.float32)

            # Estimate vertical stroke slant on tall components
            if ch >= 1.25 * cw:
                ys_i, xs_i = np.where(comp_roi > 0)
                if len(ys_i) >= 20:
                    yc = ys_i - ys_i.mean()
                    xc = xs_i - xs_i.mean()
                    denom = float(np.sum(yc * yc))
                    if denom > 1e-3:
                        ang = float(np.degrees(np.arctan2(-float(np.sum(xc * yc)), denom)))
                        if -12.0 <= ang <= 12.0:
                            slant_samples.append(ang)

            # Queue plausible single-letter shapes for vectorized BLAS correlation against all base templates
            if tpl_matrix is not None and 0.35 <= (cw / float(ch)) <= 1.85:
                cand_32 = cv2.resize(comp_roi * 255.0, (32, 32), interpolation=cv2.INTER_AREA)
                c_std = cand_32.std()
                if c_std < 12.0:
                    continue
                cand_norm = ((cand_32 - cand_32.mean()) / (c_std + 1e-5)).reshape(-1)
                cand_vecs.append(cand_norm)
                cand_rects.append((cx, cy, cw, ch))

        if cand_vecs and tpl_matrix is not None:
            cands_mat = np.vstack(cand_vecs).astype(np.float32)
            scores = (cands_mat @ tpl_matrix.T) * (1.0 / 1024.0)
            for row_idx in range(scores.shape[0]):
                row_s = scores[row_idx]
                best_idx = int(np.argmax(row_s))
                best_score = float(row_s[best_idx])
                if best_score < 0.80:
                    continue
                if row_s.size >= 2:
                    # Find second highest cleanly without sorting full row
                    saved_val = row_s[best_idx]
                    row_s[best_idx] = -2.0
                    second_score = float(np.max(row_s))
                    row_s[best_idx] = saved_val
                    if (best_score - second_score) < 0.12:
                        continue
                sub, stem, t_ar = tpl_meta[best_idx]
                cx, cy, cw, ch = cand_rects[row_idx]
                c_ar = cw / float(max(1, ch))
                if max(c_ar / max(0.15, t_ar), t_ar / max(0.15, c_ar)) > 1.36:
                    continue
                if stem in x_height_only and ch > med_bh * 0.94:
                    continue
                if char_counts.get(stem, 0) < max_variants_per_char:
                    crop_bgr = img_bgr[max(0, cy - 3):min(h, cy + ch + 3), max(0, cx - 3):min(w, cx + cw + 3)]
                    rgba = _cell_to_rgba(crop_bgr, ink_mode=ink_mode)
                    if rgba is not None and rgba.width >= 10 and rgba.height >= 12:
                        out_idx = 1
                        while (glyph_dir / sub / f"{stem}_work{out_idx}.png").exists():
                            out_idx += 1
                        rgba.save(str(glyph_dir / sub / f"{stem}_work{out_idx}.png"))
                        char_counts[stem] = char_counts.get(stem, 0) + 1
                        char_added += 1
                        page_chars += 1

        print(f"[Work Harvester] Page {idx_page}/{total_pages}: {img_path.name} -> +{page_chars} glyph variant(s)")

        # Optional AI Vision API line transcription for whole-word cutouts
        if api_cfg and ai_lines_budget > 0:
            try:
                from gui.api_helper import call_text_or_vision
            except ImportError as exc:
                print(f"[Work Harvester] Optional AI word pass unavailable ({exc}); continuing offline matching only.")
                ai_lines_budget = 0
                call_text_or_vision = None

            if call_text_or_vision is not None:
                try:
                    tmp_line = words_dir / "_tmp_ai_line.png"
                    for ln in lines:
                        if ai_lines_budget <= 0 or len(ln["boxes"]) < 2:
                            break
                        x1 = max(0, min(b[0] for b in ln["boxes"]) - 8)
                        y1 = max(0, min(b[1] for b in ln["boxes"]) - 8)
                        x2 = min(w, max(b[0] + b[2] for b in ln["boxes"]) + 8)
                        y2 = min(h, max(b[1] + b[3] for b in ln["boxes"]) + 8)
                        cv2.imwrite(str(tmp_line), img_bgr[y1:y2, x1:x2])
                        ai_lines_budget -= 1
                        txt = call_text_or_vision(
                            api_cfg["api_provider"],
                            api_cfg.get("api_key", ""),
                            api_cfg.get("api_model", ""),
                            "Transcribe this single line of handwriting accurately with normal spaces. Reply ONLY with the exact plain text.",
                            base_url=api_cfg.get("api_base_url", ""),
                            image_path=tmp_line,
                        )
                        toks = [re.sub(r'^[\"\'\(]+|[\"\'\),.;:!?\]]+$', '', t).strip() for t in txt.split()]
                        toks = [t for t in toks if t]
                        if len(toks) == len(ln["boxes"]):
                            for tok, (bx, by, bw, bh) in zip(toks, ln["boxes"]):
                                if len(tok) >= 2 and any(c.isalpha() for c in tok):
                                    crop_bgr = img_bgr[max(0, by - 4):min(h, by + bh + 4), max(0, bx - 4):min(w, bx + bw + 4)]
                                    if _save_word_cutout(words_dir, manifest, tok, crop_bgr, ink_mode=ink_mode, prefix="work"):
                                        words_added += 1
                    tmp_line.unlink(missing_ok=True)
                except Exception as exc:
                    print(f"[Work Harvester] AI line pass skipped: {exc}")

    # 4. Also reuse labeled words from data/processed_dataset/labels.txt if user ran Option B prep
    proc_dir = glyph_dir.parent / "processed_dataset"
    labels_p = proc_dir / "labels.txt"
    if labels_p.exists() and (proc_dir / "words").exists():
        for raw_ln in labels_p.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = [p.strip() for p in raw_ln.split(",")]
            if len(parts) < 3:
                continue
            fname_w, _wid, label_w = parts[0], parts[1], parts[2]
            if not (2 <= len(label_w) <= 16 and any(c.isalpha() for c in label_w)):
                continue
            src_w = proc_dir / "words" / fname_w
            if src_w.exists():
                crop_bgr = _load_bgr_image(src_w, max_dim=0)
                if crop_bgr is not None and len(manifest.get(label_w, [])) < 3:
                    if _save_word_cutout(words_dir, manifest, label_w, crop_bgr, ink_mode=ink_mode, prefix="work"):
                        words_added += 1

    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Compute calm, bounded handwriting rhythm metrics from real samples (100% offline)
    med_slant = float(np.clip(np.median(slant_samples), -5.5, 5.5)) if slant_samples else 0.0
    if gap_ratio_samples:
        med_gap = float(np.median(gap_ratio_samples))
        spacing_mult = float(np.clip(med_gap / 0.58, 0.82, 1.25))
    else:
        spacing_mult = 1.0
    if letter_gap_ratios:
        med_lg = float(np.median(letter_gap_ratios))
        # Typical print/semi-cursive internal gap is ~0.07 * line_h
        letter_tightness = float(np.clip(1.0 + (med_lg - 0.07) * 2.4, 0.78, 1.24))
    else:
        letter_tightness = 1.0
    if baseline_drift_samples:
        baseline_drift_px = float(np.clip(float(np.median(baseline_drift_samples)) * 36.0, 0.6, 2.8))
    else:
        baseline_drift_px = 1.25
    if len(comp_height_samples) >= 15:
        p50_h = float(np.percentile(comp_height_samples, 50))
        p88_h = float(np.percentile(comp_height_samples, 88))
        x_height_ratio = float(np.clip(p50_h / max(12.0, p88_h), 0.56, 0.76))
    else:
        x_height_ratio = 0.66

    profile = {
        "pages_analyzed": len(page_images),
        "pdfs_count": len(pdf_files),
        "slant_deg": round(med_slant, 2),
        "word_spacing_mult": round(spacing_mult, 3),
        "letter_tightness_mult": round(letter_tightness, 3),
        "baseline_drift_px": round(baseline_drift_px, 2),
        "x_height_ratio": round(x_height_ratio, 3),
        "char_variants_total": int(sum(char_counts.values())),
        "char_variants_added": int(char_added),
        "words_added": int(words_added),
    }
    (glyph_dir / "style_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(
        f"[Option A Harvester] Analyzed {profile['pages_analyzed']} page(s) ({profile['pdfs_count']} PDF) -> "
        f"Slant {profile['slant_deg']:+.1f} deg | Spacing {profile['word_spacing_mult']:.2f}x | "
        f"Tightness {profile['letter_tightness_mult']:.2f}x | +{char_added} letter variant(s), +{words_added} word(s)."
    )
    return profile


def main():
    parser = argparse.ArgumentParser(description="Handwriting Calibration Sheet Generator & Glyph Extractor")
    parser.add_argument("--create_sheet", action="store_true",
                        help="Generate printable 2-page Handwriting_Calibration_Sheet.pdf")
    parser.add_argument("--sheet_out", type=str, default=str(DEFAULT_SHEET_OUT),
                        help="Output path for calibration sheet PDF")
    parser.add_argument("--extract", type=str, default=None,
                        help="Path to filled calibration sheet or freeform paper photo (.jpg/.png) to extract glyphs")
    parser.add_argument("--extract_freeform", type=str, default=None,
                        help="Directly extract A-Z, a-z, 0-9, symbols from a normal notebook/plain paper photo (no printer)")
    parser.add_argument("--auto_freeform", action="store_true",
                        help="Automatically fall back to Freeform Paper Mode if 4 corner squares are not found")
    parser.add_argument("--extract_page2", type=str, default=None,
                        help="Path to handwritten Page 2 sentences/paragraphs photo to auto-extract whole words")
    parser.add_argument("--page2_text", type=str, default="",
                        help="Optional transcript matching lines in --extract_page2 photo")
    parser.add_argument("--harvest_work", type=str, default=None,
                        help="Folder of real handwritten PDFs/photos to extract style profile, char variants & words into Option A")
    parser.add_argument("--clear_work_variants", action="store_true",
                        help="Remove harvested work variations & style_profile.json (preserves Page 1 sheet & Sketch Pad)")
    parser.add_argument("--glyph_dir", type=str, default=str(DEFAULT_GLYPH_DIR),
                        help="Destination folder for extracted glyphs (default: data/user_glyphs)")
    parser.add_argument("--ink", type=str, default="original", choices=["original", "blue", "black"],
                        help="Ink color preservation mode (original, blue, or black)")
    parser.add_argument("--allow_no_fiducials", action="store_true",
                        help="Force grid slicing even if 4 corner squares are missing (pre-cropped sheets only)")
    args = parser.parse_args()

    if not args.create_sheet and not args.extract and not args.extract_freeform and not args.extract_page2 and not args.harvest_work and not args.clear_work_variants:
        parser.print_help()
        return

    if args.create_sheet:
        create_calibration_sheet(Path(args.sheet_out))

    if args.clear_work_variants:
        clear_harvested_work_samples(Path(args.glyph_dir))

    if args.extract_freeform:
        extract_glyphs_from_freeform_photo(
            Path(args.extract_freeform),
            Path(args.glyph_dir),
            ink_mode=args.ink,
        )

    if args.extract:
        extract_glyphs_from_photo(
            Path(args.extract),
            Path(args.glyph_dir),
            ink_mode=args.ink,
            allow_no_fiducials=args.allow_no_fiducials,
            allow_freeform=args.auto_freeform,
        )

    if args.extract_page2:
        extract_words_from_page2(
            Path(args.extract_page2),
            Path(args.glyph_dir),
            ink_mode=args.ink,
            reference_text=args.page2_text,
        )

    if args.harvest_work:
        harvest_samples_from_work(
            Path(args.harvest_work),
            Path(args.glyph_dir),
            ink_mode=args.ink,
        )


if __name__ == "__main__":
    main()
