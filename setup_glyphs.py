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


def _cell_to_rgba(crop_bgr: np.ndarray, ink_mode: str = "original") -> Image.Image:
    """Normalizes local illumination/shadows, strips paper & faint guides, returning tight RGBA ink glyph."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = gray.shape
    if h < 4 or w < 4:
        return None

    # Local illumination normalization prevents desk-lamp/hand shadows from leaving grey box halos
    sig = max(10.0, min(h, w) * 0.28)
    bg_est = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=sig, sigmaY=sig)
    bg_est = np.maximum(bg_est, 45.0)
    norm_gray = np.clip((gray.astype(np.float32) / bg_est) * 250.0, 0, 255)

    paper_val = float(np.percentile(norm_gray, 92))
    diff = np.maximum(0.0, paper_val - norm_gray)

    alpha = np.clip((diff - 34.0) / 68.0 * 255.0, 0, 255).astype(np.uint8)
    alpha[alpha < 26] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 20).astype(np.uint8))
    clean_mask = np.zeros_like(alpha, dtype=np.uint8)
    min_area = 12 if min(h, w) < 55 else 20
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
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
    preview_out: Path = DEFAULT_PREVIEW_OUT,
) -> int:
    """Warps photographed Page 1 calibration sheet via corner fiducials and extracts all filled glyphs."""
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
    pad_in = 14

    for idx, (disp, sub, stem, tag) in enumerate(cells):
        bx, by, bw, bh = get_cell_rect(idx)
        crop = warped[by + pad_in:by + bh - pad_in, bx + pad_in:bx + bw - pad_in]
        glyph = _cell_to_rgba(crop, ink_mode=ink_mode)
        if glyph is not None:
            out_path = glyph_dir / sub / f"{stem}.png"
            glyph.save(str(out_path))
            extracted.append((tag, glyph))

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
    img_bgr = cv2.imread(str(photo_path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {photo_path}")

    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(18.0, w * 0.025))
    bg = np.maximum(bg, 45.0)
    norm = np.clip((gray / bg) * 250.0, 0, 255)
    diff = np.maximum(0.0, float(np.percentile(norm, 93)) - norm)
    ink_bin = ((diff > 36.0).astype(np.uint8)) * 255

    # Remove long horizontal ruled notebook lines cleanly so word boxes separate accurately
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, w // 12), 1))
    ruled = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, horiz_k)
    ink_bin = cv2.subtract(ink_bin, ruled)

    # Group adjacent letters into words while leaving word spaces separate
    gap_w = max(8, min(28, int(w * 0.011)))
    merge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_w, 3))
    merged = cv2.dilate(ink_bin, merge_k, iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Skip page margins/borders and noise/huge blocks
        if bx < int(w * 0.03) or (bx + bw) > int(w * 0.97) or by < int(h * 0.04) or (by + bh) > int(h * 0.97):
            continue
        if bw < 18 or bh < 14 or bw > int(w * 0.42) or bh > int(h * 0.14):
            continue
        raw_boxes.append((bx, by, bw, bh))

    if not raw_boxes:
        print("[Page2 Extractor] No clear handwritten word boxes found in photo.")
        return 0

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

    ordered_boxes = []
    for ln in lines:
        ln["boxes"].sort(key=lambda b: b[0])
        ordered_boxes.extend(ln["boxes"])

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


def main():
    parser = argparse.ArgumentParser(description="Handwriting Calibration Sheet Generator & Glyph Extractor")
    parser.add_argument("--create_sheet", action="store_true",
                        help="Generate printable 2-page Handwriting_Calibration_Sheet.pdf")
    parser.add_argument("--sheet_out", type=str, default=str(DEFAULT_SHEET_OUT),
                        help="Output path for calibration sheet PDF")
    parser.add_argument("--extract", type=str, default=None,
                        help="Path to filled Page 1 calibration sheet photo (.jpg/.png) to extract glyphs")
    parser.add_argument("--extract_page2", type=str, default=None,
                        help="Path to handwritten Page 2 sentences/paragraphs photo to auto-extract whole words")
    parser.add_argument("--page2_text", type=str, default="",
                        help="Optional transcript matching lines in --extract_page2 photo")
    parser.add_argument("--glyph_dir", type=str, default=str(DEFAULT_GLYPH_DIR),
                        help="Destination folder for extracted glyphs (default: data/user_glyphs)")
    parser.add_argument("--ink", type=str, default="original", choices=["original", "blue", "black"],
                        help="Ink color preservation mode (original, blue, or black)")
    args = parser.parse_args()

    if not args.create_sheet and not args.extract and not args.extract_page2:
        parser.print_help()
        return

    if args.create_sheet:
        create_calibration_sheet(Path(args.sheet_out))

    if args.extract:
        extract_glyphs_from_photo(Path(args.extract), Path(args.glyph_dir), ink_mode=args.ink)

    if args.extract_page2:
        extract_words_from_page2(
            Path(args.extract_page2),
            Path(args.glyph_dir),
            ink_mode=args.ink,
            reference_text=args.page2_text,
        )


if __name__ == "__main__":
    main()
