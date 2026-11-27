#!/usr/bin/env python3
"""
setup_glyphs.py

Personal Handwriting Calibration Sheet Generator & Automatic Glyph Extractor.
Allows any user to set up their personal handwriting library (data/user_glyphs/)
in minutes using a single printable 1-page grid sheet and a smartphone photo.

Usage:
  1. Generate printable A4 calibration sheet:
       python setup_glyphs.py --create_sheet
  2. Print or trace onto lined/plain paper, fill the boxes with your normal pen,
     photograph flat overhead, and extract every character automatically:
       python setup_glyphs.py --extract path/to/photo.jpg
"""

import argparse
import shutil
from pathlib import Path
import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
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

# Grid Geometry in Canonical Pixel Coordinates (10 rows x 10 cols = 100 boxes)
GRID_X0 = 245
GRID_Y0 = 405
COLS = 10
BOX_W = 180
BOX_H = 180
COL_GAP = 21
ROW_GAP = 96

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

VARIANT_SPECS = [
    ("r (print)", "lower", "r_print", "r_print"),
    ("r (hook)", "lower", "r_hook", "r_hook"),
    ("r (cursive)", "lower", "r_cursive", "r_curv"),
    ("a (alt)", "lower", "a_1", "a alt"),
    ("e (alt)", "lower", "e_1", "e alt"),
    ("o (alt)", "lower", "o_1", "o alt"),
    ("s (alt)", "lower", "s_1", "s alt"),
    ("t (alt)", "lower", "t_1", "t alt"),
    ("w (alt)", "lower", "w_1", "w alt"),
    ("l (alt)", "lower", "l_1", "l alt"),
    ("n (alt)", "lower", "n_1", "n alt"),
    ("i (alt)", "lower", "i_1", "i alt"),
    ("h (alt)", "lower", "h_1", "h alt"),
    ("c (alt)", "lower", "c_1", "c alt"),
    ("u (alt)", "lower", "u_1", "u alt"),
    ("m (alt)", "lower", "m_1", "m alt"),
    ("p (alt)", "lower", "p_1", "p alt"),
    ("d (alt)", "lower", "d_1", "d alt"),
    ("g (alt)", "lower", "g_1", "g alt"),
    ("y (alt)", "lower", "y_1", "y alt"),
    ("k (alt)", "lower", "k_1", "k alt"),
]


def build_calibration_cells() -> list:
    """Returns ordered list of (display_label, subdir, file_stem, short_tag)."""
    cells = []
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        cells.append((ch, "upper", ch, ch))
    for ch in "abcdefghijklmnopqrstuvwxyz":
        cells.append((ch, "lower", ch, ch))
    for d in "0123456789":
        cells.append((d, "digits", d, d))
    for disp, sub, stem, tag in SYMBOL_SPECS:
        cells.append((disp, sub, stem, tag))
    for disp, sub, stem, tag in VARIANT_SPECS:
        cells.append((disp, sub, stem, tag))
    return cells


def get_cell_rect(idx: int) -> tuple:
    """Returns (x, y, w, h) in canonical 2480x3508 pixel space."""
    r = idx // COLS
    c = idx % COLS
    bx = GRID_X0 + c * (BOX_W + COL_GAP)
    by = GRID_Y0 + r * (BOX_H + ROW_GAP)
    return bx, by, BOX_W, BOX_H


def create_calibration_sheet(out_pdf: Path):
    """Generates a printable A4 calibration PDF with 4 corner alignment squares."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    cells = build_calibration_cells()

    fig = plt.figure(figsize=(CANON_W / 300.0, CANON_H / 300.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANON_W)
    ax.set_ylim(CANON_H, 0)  # Top-down pixel space
    ax.axis("off")

    # 4 corner black square registration markers
    half = FIDUCIAL_SIZE / 2.0
    for cx, cy in FIDUCIAL_CENTERS:
        ax.add_patch(patches.Rectangle((cx - half, cy - half), FIDUCIAL_SIZE, FIDUCIAL_SIZE,
                                       facecolor="black", edgecolor="black", linewidth=0))

    # Header instructions (kept cleanly inset from corner fiducials)
    ax.text(CANON_W / 2.0, 145, "HANDWRITING AUTOMATOR - GLYPH CALIBRATION SHEET",
            fontsize=14.5, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(CANON_W / 2.0, 225,
            "Write each character naturally inside its box using your normal pen (stay clear of box edges).\n"
            "Keep all 4 black corner squares visible when taking a flat overhead photo.",
            fontsize=8.5, color="#334155", ha="center", va="center", linespacing=1.45)

    ax.text(GRID_X0, 345, f"Total Boxes: {len(cells)} (A-Z, a-z, 0-9, Punctuation, & Multi-Variant Styles)",
            fontsize=9.0, fontweight="bold", color="#1E40AF", ha="left", va="center")

    # Draw grid cells
    for idx, (disp, sub, stem, tag) in enumerate(cells):
        bx, by, bw, bh = get_cell_rect(idx)

        # Very pale border so empty boxes are completely ignored during extraction
        ax.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False,
                                       edgecolor="#E4E9F0", linewidth=0.9))

        # Faint baseline guide inside box (68% height)
        base_y = by + int(bh * 0.68)
        ax.plot([bx + 14, bx + bw - 14], [base_y, base_y], color="#EEF2F6",
                linewidth=0.75, linestyle="--")

        # Label below box
        label_color = "#1D4ED8" if sub == "lower" and "_" in stem else "#334155"
        ax.text(bx + bw / 2.0, by + bh + 34, disp, fontsize=9.5, fontweight="bold",
                color=label_color, ha="center", va="center")

    with PdfPages(str(out_pdf)) as pdf:
        pdf.savefig(fig, dpi=300)
    plt.close(fig)
    print(f"[Success] Generated calibration sheet PDF ({len(cells)} cells): {out_pdf}")


def _detect_fiducials(img_bgr: np.ndarray) -> np.ndarray:
    """
    Detects the 4 black square registration markers near the corners of the photographed sheet.
    Returns ordered float32 array [TL, TR, BR, BL].
    """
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
        rect_area = bw * bh
        solidity = area / float(max(1, rect_area))
        # Solid dark square check (excludes text characters)
        if 0.72 <= aspect <= 1.38 and solidity >= 0.76:
            mean_intensity = float(np.mean(gray[y:y + bh, x:x + bw]))
            if mean_intensity > 85.0:
                continue
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            in_left_or_right = (cx < w * 0.25) or (cx > w * 0.75)
            in_top_or_bot = (cy < h * 0.25) or (cy > h * 0.75)
            if in_left_or_right and in_top_or_bot:
                candidates.append((cx, cy, area))

    if len(candidates) < 4:
        return None

    pts = np.array([(c[0], c[1]) for c in candidates], dtype=np.float32)
    # Assign corners closest to ideal image corners
    corners = np.array([
        [0.0, 0.0],
        [float(w), 0.0],
        [float(w), float(h)],
        [0.0, float(h)],
    ], dtype=np.float32)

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


def _cell_to_rgba(crop_bgr: np.ndarray, ink_mode: str = "original") -> Image.Image:
    """Strips paper background and light box guide lines, returning tight RGBA ink glyph."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = gray.shape

    paper_val = float(np.percentile(gray, 90))
    diff = np.maximum(0.0, paper_val - gray.astype(float))

    # Pale gray guide lines/borders have low diff (<=32) vs pen ink (>45)
    alpha = np.clip((diff - 38.0) / 72.0 * 255.0, 0, 255).astype(np.uint8)
    alpha[alpha < 28] = 0

    # Strip tiny isolated noise specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 20).astype(np.uint8))
    clean_mask = np.zeros_like(alpha, dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 22:
            clean_mask[labels == i] = 1
    alpha[clean_mask == 0] = 0

    coords = cv2.findNonZero((alpha > 20).astype(np.uint8))
    if coords is None:
        return None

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
    return Image.fromarray(rgba[y1:y2, x1:x2], mode="RGBA")


def extract_glyphs_from_photo(
    photo_path: Path,
    glyph_dir: Path = DEFAULT_GLYPH_DIR,
    ink_mode: str = "original",
    preview_out: Path = DEFAULT_PREVIEW_OUT
) -> int:
    """Warps photographed calibration sheet via corner fiducials and extracts all filled glyphs."""
    if not photo_path.exists():
        raise FileNotFoundError(f"Photo not found: {photo_path}")

    img_bgr = cv2.imread(str(photo_path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {photo_path}")

    src_pts = _detect_fiducials(img_bgr)
    if src_pts is not None:
        M = cv2.getPerspectiveTransform(src_pts, FIDUCIAL_CENTERS)
        warped = cv2.warpPerspective(img_bgr, M, (CANON_W, CANON_H), flags=cv2.INTER_CUBIC)
        print("[Alignment] Detected 4 corner registration markers and aligned sheet cleanly.")
    else:
        print("[Warning] Could not detect all 4 corner black squares; resizing image directly as fallback.")
        warped = cv2.resize(img_bgr, (CANON_W, CANON_H), interpolation=cv2.INTER_CUBIC)

    for sub in ["upper", "lower", "digits", "symbols"]:
        (glyph_dir / sub).mkdir(parents=True, exist_ok=True)

    cells = build_calibration_cells()
    extracted = []
    pad_in = 14  # Interior margin to ignore box borders completely

    for idx, (disp, sub, stem, tag) in enumerate(cells):
        bx, by, bw, bh = get_cell_rect(idx)
        crop = warped[by + pad_in:by + bh - pad_in, bx + pad_in:bx + bw - pad_in]
        glyph = _cell_to_rgba(crop, ink_mode=ink_mode)
        if glyph is not None:
            out_path = glyph_dir / sub / f"{stem}.png"
            glyph.save(str(out_path))
            extracted.append((tag, glyph))

    # Populate helpful symbol aliases automatically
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

    # Also ensure base lowercase 'r.png' exists if variants were provided
    low_dir = glyph_dir / "lower"
    if not (low_dir / "r.png").exists() and (low_dir / "r_print.png").exists():
        shutil.copy2(str(low_dir / "r_print.png"), str(low_dir / "r.png"))

    # Build visual preview sheet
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


def main():
    parser = argparse.ArgumentParser(description="Handwriting Calibration Sheet Generator & Glyph Extractor")
    parser.add_argument("--create_sheet", action="store_true",
                        help="Generate printable Handwriting_Calibration_Sheet.pdf")
    parser.add_argument("--sheet_out", type=str, default=str(DEFAULT_SHEET_OUT),
                        help="Output path for calibration sheet PDF")
    parser.add_argument("--extract", type=str, default=None,
                        help="Path to filled calibration sheet photo (.jpg/.png) to extract glyphs from")
    parser.add_argument("--glyph_dir", type=str, default=str(DEFAULT_GLYPH_DIR),
                        help="Destination folder for extracted glyphs (default: data/user_glyphs)")
    parser.add_argument("--ink", type=str, default="original", choices=["original", "blue", "black"],
                        help="Ink color preservation mode (original, blue, or black)")
    args = parser.parse_args()

    if not args.create_sheet and not args.extract:
        parser.print_help()
        return

    if args.create_sheet:
        create_calibration_sheet(Path(args.sheet_out))

    if args.extract:
        extract_glyphs_from_photo(Path(args.extract), Path(args.glyph_dir), ink_mode=args.ink)


if __name__ == "__main__":
    main()
