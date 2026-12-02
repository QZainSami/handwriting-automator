#!/usr/bin/env python3
"""
3_render_on_template.py

Authentic Personal Handwriting & Dual-Page Notebook Compositing Pipeline:
1. Automatically discovers input document (PDF, TXT, MD) in input_pdfs/ (e.g. assig.txt).
2. Uses the user's authentic personal handwriting glyph library (royal blue ballpoint ink,
   custom letterforms, all 3 variations of lowercase 'r': print, hook, and cursive).
3. Multi-variant glyph engine preventing clone repetition of repeated letters (ee, tt, oo, ll, ss, aa).
4. Physical ink-paper Multiply blending (ruled lines and paper fibers show naturally through ink).
5. Organic left margin drift and smart end-of-line margin squeezing.
6. Auto-filled handwritten Date headers on printed notebook template lines.
7. Freehand organic ballpoint underlines under major section headings.
8. Ballpoint micro-physics & velocity pooling at stroke vertices.
9. Context-aware organic kerning for natural ligature pairs (th, he, in, on, st, er, an, etc.).
10. Natural hand fatigue and progressive relaxation over pages 1 through 5.
11. Photorealistic mobile camera optics: soft lens vignette & spiral contact ambient shadow.
12. Handwritten corner page numbering ('Page 1', 'Page 2', etc.) in outer header margins.
13. Authentic human touch: neat single-stroke pen correction / strike-through.
14. Compiles final output into output_pages/final_handwritten.pdf and individual page images.
"""

import os
import sys
import re
import json
import math
import random
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Optional, Tuple
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm
from scipy.signal import find_peaks

SCRIPT_DIR = Path(__file__).resolve().parent
GLYPH_DIR = SCRIPT_DIR / "data" / "user_glyphs"
TEMPLATES_DIR = SCRIPT_DIR / "data" / "blank_templates"
INPUT_DIR = SCRIPT_DIR / "input_pdfs"
OUTPUT_DIR = SCRIPT_DIR / "output_pages"

# Configure self-contained cache directories (never touch OS C: user profile caches)
CACHE_DIR = Path(os.environ.get("HANDWRITING_WORKSPACE") or SCRIPT_DIR).resolve() / ".cache"
(CACHE_DIR / "home").mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("USERPROFILE", str(CACHE_DIR / "home"))
os.environ.setdefault("HOME", str(CACHE_DIR / "home"))
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(CACHE_DIR / "huggingface" / "hub"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("TIMM_CACHE_DIR", str(CACHE_DIR / "timm"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

# Common cursive ligature pairs for natural stroke flow
COMMON_LIGATURE_PAIRS = {
    ("t", "h"), ("h", "e"), ("i", "n"), ("o", "n"), ("s", "t"),
    ("e", "r"), ("a", "n"), ("c", "h"), ("o", "r"), ("e", "n"),
    ("r", "e"), ("t", "i"), ("a", "l"), ("l", "e"), ("n", "d"),
    ("n", "t"), ("d", "e"), ("v", "e"), ("a", "t"), ("e", "d"),
    ("i", "s"), ("o", "u"), ("a", "r"), ("p", "a"), ("m", "a"),
    ("q", "u"), ("e", "x"), ("o", "f")
}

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


def _detect_writable_x_bounds(img_bgr: np.ndarray, requested_side: str) -> tuple:
    """
    Detects dark spiral wire coils, punched holes, and desk margins directly from template
    pixels so handwriting never overflows over spiral rings regardless of filename.
    Returns (left_m, right_m, effective_side).
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    band = gray[int(h * 0.22):int(h * 0.82), :]
    paper_med = float(np.median(band[:, int(w * 0.34):int(w * 0.66)]))

    # Sample column darkness smoothly; horizontal ruled lines affect all columns mildly, whereas
    # spiral coils/holes/desk drop column 12th percentile or median well below clean paper.
    col_p12 = np.percentile(band, 12, axis=0)
    col_med = np.median(band, axis=0)
    bad_cols = (col_p12 < (paper_med - 42.0)) | (col_med < (paper_med - 30.0))

    left_scan_end = int(w * 0.24)
    right_scan_start = int(w * 0.76)

    bad_left_idxs = np.where(bad_cols[:left_scan_end])[0]
    bad_right_idxs = np.where(bad_cols[right_scan_start:])[0] + right_scan_start

    # Contiguous inward extent of outer clutter/spiral
    bad_left = int(bad_left_idxs.max()) if bad_left_idxs.size >= 4 else 0
    bad_right = int(bad_right_idxs.min()) if bad_right_idxs.size >= 4 else w

    pad_inward = int(w * 0.032)
    right_spiral_heavy = (w - bad_right) > int(w * 0.085) and (w - bad_right) > bad_left * 1.25
    left_spiral_heavy = bad_left > int(w * 0.085) and bad_left > (w - bad_right) * 1.25

    if right_spiral_heavy:
        effective_side = "left"
        left_m = max(int(w * 0.065), bad_left + int(w * 0.025) if bad_left > 0 else int(w * 0.065))
        right_m = min(int(w * 0.835), bad_right - pad_inward)
    elif left_spiral_heavy:
        effective_side = "right"
        left_m = max(int(w * 0.165), bad_left + pad_inward)
        right_m = min(int(w * 0.92), bad_right - int(w * 0.025) if bad_right < w else int(w * 0.92))
    else:
        effective_side = requested_side if requested_side in ("left", "right") else "left"
        default_l = int(w * 0.065) if effective_side == "left" else int(w * 0.17)
        default_r = int(w * 0.835) if effective_side == "left" else int(w * 0.92)
        left_m = max(default_l, (bad_left + int(w * 0.028)) if bad_left > 0 else default_l)
        right_m = min(default_r, (bad_right - int(w * 0.028)) if bad_right < w else default_r)

    if right_m <= left_m + int(w * 0.35):
        left_m = int(w * 0.08)
        right_m = int(w * 0.88)
    return left_m, right_m, effective_side


def find_input_document(requested_path: str = None) -> Path:
    """
    Locates the input document. If requested_path exists, use it.
    Otherwise, automatically searches input_pdfs/ for .docx, assig.txt, .pdf, or .txt/.md.
    """
    if requested_path:
        p = Path(requested_path)
        if not p.is_absolute():
            p = (SCRIPT_DIR / p).resolve()
        if p.exists() and p.is_file():
            return p
        print(f"[Notice] Specified input '{requested_path}' not found on disk.")

    # Search in input_pdfs/
    if INPUT_DIR.exists():
        # 1. Prefer Word (.docx) files if present (excluding temporary ~$ lock files)
        docx_files = sorted([p for p in INPUT_DIR.glob("*.docx") if not p.name.startswith("~$")])
        if docx_files:
            print(f"[Auto-Detector] Found Word document: {docx_files[0].name}")
            return docx_files[0]

        # 2. Prefer assig.txt if present
        assig_txt = INPUT_DIR / "assig.txt"
        if assig_txt.exists():
            print(f"[Auto-Detector] Found competition document: {assig_txt.name}")
            return assig_txt

        # 3. Prefer any PDF
        pdfs = list(INPUT_DIR.glob("*.pdf"))
        if pdfs:
            print(f"[Auto-Detector] Found PDF document: {pdfs[0].name}")
            return pdfs[0]

        # 4. Any text or markdown file
        txts = list(INPUT_DIR.glob("*.txt")) + list(INPUT_DIR.glob("*.md"))
        if txts:
            print(f"[Auto-Detector] Found text document: {txts[0].name}")
            return txts[0]

    raise FileNotFoundError(
        f"No input document found in {INPUT_DIR}. Please place your .docx, .pdf, or .txt into {INPUT_DIR}."
    )


_SUP_MAP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "ⁿ": "n", "ⁱ": "i"}
_SUB_MAP = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9", "ᵢ": "i", "ⱼ": "j", "ₖ": "k", "ₙ": "n"}


def _replace_unicode_scripts(text: str) -> str:
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹ⁿⁱ]+", lambda m: "^{" + "".join(_SUP_MAP[c] for c in m.group(0)) + "}", text)
    text = re.sub(r"[₀₁₂₃₄₅₆₇₈₉ᵢⱼₖₙ]+", lambda m: "_{" + "".join(_SUB_MAP[c] for c in m.group(0)) + "}", text)
    return text


def _normalize_extracted_line(text: str) -> str:
    """Normalizes quotes, tabs, math operators/scripts, spacing, and stray space before colons."""
    text = text.replace("\ufeff", "").replace("Ã¢â‚¬Â¢", "•")
    text = text.replace("“", "\"").replace("”", "\"").replace("‘", "'").replace("’", "'")
    text = text.replace("→", "->").replace("←", "<-").replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    text = _replace_unicode_scripts(text)
    text = text.replace("\t", " ")
    text = " ".join(text.split())
    text = re.sub(r"\s+:", ":", text)
    return text.strip()


def _load_gui_api_config() -> Optional[dict]:
    """Loads optional AI Vision API settings from .cache/gui_config.json when enabled."""
    cfg_p = CACHE_DIR / "gui_config.json"
    if not cfg_p.exists():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        prov = str(cfg.get("api_provider", "disabled")).strip().lower()
        key = str(cfg.get("api_key", "")).strip()
        if prov in ("gemini", "openai", "ollama") and (key or prov == "ollama"):
            return {
                "provider": prov,
                "key": key,
                "model": str(cfg.get("api_model", "")).strip(),
                "base_url": str(cfg.get("api_base_url", "")).strip(),
            }
    except Exception:
        pass
    return None


def _classify_figure_with_ai(pil_img: Image.Image, api_cfg: Optional[dict]) -> Optional[dict]:
    """If an AI Vision API is configured, parses a figure crop into [TREE], [GRAPH], [ARRAY], or [TABLE]."""
    if not api_cfg:
        return None
    tmp_p = CACHE_DIR / "_tmp_pdf_diagram.png"
    try:
        from gui.api_helper import image_to_diagram_spec
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pil_img.save(str(tmp_p))
        spec = image_to_diagram_spec(
            api_cfg["provider"],
            api_cfg.get("key", ""),
            api_cfg.get("model", ""),
            tmp_p,
            base_url=api_cfg.get("base_url", ""),
        ).strip()
        up = spec.upper()
        if "|" in spec and "\n" in spec:
            clean_t = "\n".join(ln for ln in spec.splitlines() if ln.strip() and "[TABLE]" not in ln.upper() and "[/TABLE]" not in ln.upper())
            return {"type": "diagram", "kind": "table", "data": clean_t}
        for tag_k in ("TREE", "GRAPH", "ARRAY"):
            if f"[{tag_k}:" in up:
                start = spec.find(":") + 1
                end = spec.rfind("]") if "]" in spec else len(spec)
                payload = spec[start:end].strip()
                if payload:
                    return {"type": "diagram", "kind": tag_k.lower(), "data": payload}
    except Exception:
        pass
    finally:
        tmp_p.unlink(missing_ok=True)
    return None


def _parse_aligned_table_block(block_lines: list) -> Optional[dict]:
    """Converts consecutive tab/multi-space separated lines into {'headers': ..., 'rows': ...}."""
    split_rows = []
    for raw_ln in block_lines:
        cols = [c.strip() for c in re.split(r"\t+| {3,}", raw_ln.strip()) if c.strip()]
        split_rows.append(cols)
    if not split_rows:
        return None
    ncols = len(split_rows[0])
    if not (2 <= ncols <= 7):
        return None
    if any(len(r) != ncols for r in split_rows):
        return None
    if max(len(c) for r in split_rows for c in r) > 40:
        return None
    return {"headers": split_rows[0], "rows": split_rows[1:]}


def _extract_edges_if_graph(line: str) -> Optional[str]:
    """Returns canonical 'A -> B (w), ...' string if line is strictly graph edge list notation."""
    clean = re.sub(r"^(?:Graph|Directed\s+Graph|Undirected\s+Graph|Edges?)\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"[,;]+", clean) if p.strip()]
    if not parts:
        return None
    edge_re = re.compile(r"^([A-Za-z0-9_]+)\s*(->|-->|=>|--)\s*([A-Za-z0-9_]+)(?:\s*(?:\(\s*([^)]+)\s*\)|:\s*([0-9]+(?:\.[0-9]+)?)))?$")
    parsed = []
    for p in parts:
        m = edge_re.match(p)
        if not m:
            return None
        u, op, v, w1, w2 = m.groups()
        norm_op = "--" if op == "--" else "->"
        w = (w1 or w2)
        parsed.append(f"{u} {norm_op} {v}" + (f" ({w})" if w else ""))
    return ", ".join(parsed) if parsed else None


def _try_parse_inline_tree_or_array(raw: str) -> Optional[dict]:
    """Recognizes inline nested BST/tree syntax ([50, [30, ...], [70, ...]]) or labeled Array syntax."""
    import ast
    s = raw.strip()
    m_arr = re.match(r"^(?:Array|1D\s*Array|List|Arr)\s*[:=]\s*(\[[^\]]+\])\s*$", s, re.IGNORECASE)
    if m_arr:
        return {"type": "diagram", "kind": "array", "data": m_arr.group(1).strip()}

    m_tree = re.match(r"^(?:(?:Tree|BST|Binary\s+Tree)\s*[:=]\s*)?(\[.+\])\s*$", s, re.IGNORECASE)
    if m_tree and "[" in m_tree.group(1)[1:]:
        candidate = m_tree.group(1).strip()
        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, list) and len(parsed) in (2, 3) and any(isinstance(ch, list) or ch is None for ch in parsed[1:]):
                return {"type": "diagram", "kind": "tree", "data": candidate}
        except Exception:
            pass
    return None


def _parse_text_sequence_to_items(raw_lines: list, diagram_mode: str = "auto") -> list:
    """
    Converts raw text lines into structured items ('text', 'code', or 'diagram' specs)
    supporting fenced blocks, inline tags, Markdown tables, graph edge lists, trees, and aligned columns.
    """
    detect_diagrams = (diagram_mode != "off")
    items = []
    i = 0
    n = len(raw_lines)
    while i < n:
        raw_orig = raw_lines[i]
        raw = raw_orig.strip()
        if not raw:
            i += 1
            continue

        # 1. Fenced diagram block: ```tree / ```graph / ```table / ```array
        m_fence = re.match(r"^```\s*(tree|graph|table|array)\b", raw, re.IGNORECASE)
        if m_fence:
            kind = m_fence.group(1).lower()
            block = []
            i += 1
            while i < n and not raw_lines[i].strip().startswith("```"):
                block.append(raw_lines[i])
                i += 1
            i += 1  # consume closing ```
            payload = "\n".join(block).strip()
            if payload:
                if detect_diagrams:
                    items.append({"type": "diagram", "kind": kind, "data": payload})
                else:
                    for b_ln in block:
                        cl = _normalize_extracted_line(b_ln)
                        if cl:
                            items.append({"type": "text", "text": cl})
            continue

        # 1b. General fenced code block (```python / ```cpp / ```)
        if raw.startswith("```"):
            lang = raw[3:].strip()
            code_lines = []
            i += 1
            while i < n and not raw_lines[i].strip().startswith("```"):
                code_lines.append(raw_lines[i].rstrip())
                i += 1
            i += 1  # consume closing ```
            if any(ln.strip() for ln in code_lines):
                items.append({"type": "code", "lang": lang, "lines": code_lines})
            continue

        # 2. Inline tag: [TREE: ...] / [GRAPH: ...] / [ARRAY: ...]
        m_tag = re.match(r"^\[(TREE|GRAPH|TABLE|ARRAY):\s*(.+)\]$", raw, re.IGNORECASE)
        if m_tag:
            if detect_diagrams:
                items.append({"type": "diagram", "kind": m_tag.group(1).lower(), "data": m_tag.group(2).strip()})
            else:
                items.append({"type": "text", "text": _normalize_extracted_line(m_tag.group(2))})
            i += 1
            continue

        # 3. Markdown pipe table block (2+ lines starting with |)
        if detect_diagrams and raw.startswith("|") and "|" in raw[1:]:
            tbl_lines = []
            j = i
            while j < n and raw_lines[j].strip().startswith("|"):
                tbl_lines.append(raw_lines[j].strip())
                j += 1
            if len(tbl_lines) >= 2:
                items.append({"type": "diagram", "kind": "table", "data": "\n".join(tbl_lines)})
                i = j
                continue

        # 4. Natural graph edge list (consecutive single-edge lines OR comma-separated multi-edge line)
        if detect_diagrams:
            norm_arrow_line = _normalize_extracted_line(raw)
            single_or_multi = _extract_edges_if_graph(norm_arrow_line)
            if single_or_multi:
                edges_accum = [single_or_multi]
                j = i + 1
                while j < n:
                    nxt = raw_lines[j].strip()
                    if not nxt:
                        break
                    nxt_edges = _extract_edges_if_graph(_normalize_extracted_line(nxt))
                    if not nxt_edges:
                        break
                    edges_accum.append(nxt_edges)
                    j += 1
                combined = ", ".join(edges_accum)
                # Accept multi-edge block (2+ edges) or 1+ if explicitly prefixed with Graph:/Edges: or force mode
                edge_count = combined.count("->") + combined.count("--")
                has_prefix = bool(re.match(r"^(?:Graph|Directed|Undirected|Edges?)\s*:", raw, re.IGNORECASE))
                if edge_count >= 2 or (has_prefix and edge_count >= 1) or (diagram_mode == "force" and edge_count >= 1):
                    items.append({"type": "diagram", "kind": "graph", "data": combined})
                    i = j
                    continue

            # 5. Inline Tree / Array expression
            inline_ta = _try_parse_inline_tree_or_array(raw)
            if inline_ta is not None:
                items.append(inline_ta)
                i += 1
                continue

            # 6. Tab or multi-space aligned column table block (common in PDF/plain-text tables)
            min_rows = 2 if diagram_mode == "force" else 3
            if "\t" in raw_orig or re.search(r" {3,}", raw):
                cand_lines = []
                j = i
                while j < n and raw_lines[j].strip() and ("\t" in raw_lines[j] or re.search(r" {3,}", raw_lines[j].strip())):
                    cand_lines.append(raw_lines[j])
                    j += 1
                if len(cand_lines) >= min_rows:
                    parsed_tbl = _parse_aligned_table_block(cand_lines)
                    if parsed_tbl is not None:
                        items.append({"type": "diagram", "kind": "table", "data": parsed_tbl})
                        i = j
                        continue

        # 7. Markdown Setext headings (==== / ---- underlines) or horizontal divider rules
        if re.match(r"^(={3,}|-{3,}|_{3,}|\*{3,})$", raw):
            if (raw.startswith("=") or raw.startswith("-")) and items and items[-1]["type"] == "text" and len(items[-1]["text"]) <= 85:
                items[-1]["is_heading"] = True
            i += 1
            continue

        # 8. Markdown headings (# / ## / ###) or standard prose line
        m_md_hdr = re.match(r"^#{1,4}\s+(.+)$", raw)
        is_md_hdr = bool(m_md_hdr)
        raw_clean_src = m_md_hdr.group(1) if m_md_hdr else raw
        clean = _normalize_extracted_line(raw_clean_src)
        if clean:
            item = {"type": "text", "text": clean}
            if is_md_hdr:
                item["is_heading"] = True
            items.append(item)
        i += 1
    return items


def _extract_docx_items(doc_path: Path, diagram_mode: str = "auto", api_config: Optional[dict] = None) -> list:
    """
    Extracts structured document items (paragraphs + embedded Word tables + diagram blocks/figures)
    in exact document order from a .docx file.
    """
    import zipfile
    import xml.etree.ElementTree as ET

    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    items = []

    with zipfile.ZipFile(str(doc_path)) as z:
        rel_map = {}
        if "word/_rels/document.xml.rels" in z.namelist():
            rels_xml = ET.fromstring(z.read("word/_rels/document.xml.rels"))
            for rel in rels_xml:
                rid = rel.attrib.get("Id")
                tgt = rel.attrib.get("Target", "")
                if rid and tgt:
                    rel_map[rid] = f"word/{tgt.lstrip('/')}" if not tgt.startswith("word/") else tgt

        abs_map = {}
        num_map = {}
        if "word/numbering.xml" in z.namelist():
            num_xml = ET.fromstring(z.read("word/numbering.xml"))
            for abs_n in num_xml.findall(W + "abstractNum"):
                aid = abs_n.attrib.get(W + "abstractNumId")
                lvl_formats = {}
                for lvl in abs_n.findall(W + "lvl"):
                    ilvl = lvl.attrib.get(W + "ilvl", "0")
                    nf = lvl.find(W + "numFmt")
                    lvl_formats[ilvl] = nf.attrib.get(W + "val", "bullet") if nf is not None else "bullet"
                abs_map[aid] = lvl_formats

            for n in num_xml.findall(W + "num"):
                nid = n.attrib.get(W + "numId")
                aid_el = n.find(W + "abstractNumId")
                if aid_el is not None:
                    num_map[nid] = abs_map.get(aid_el.attrib.get(W + "val"), {})

        doc_xml = ET.fromstring(z.read("word/document.xml"))
        body = doc_xml.find(W + "body")
        if body is None:
            return items

        list_counters = defaultdict(int)
        pending_lines = []

        def flush_pending():
            nonlocal pending_lines
            if pending_lines:
                items.extend(_parse_text_sequence_to_items(pending_lines, diagram_mode=diagram_mode))
                pending_lines = []

        for child in list(body):
            tag = child.tag.split("}")[-1]
            if tag == "p":
                # Reconstruct text while preserving **bold** runs uniformly with Markdown
                chunks = []
                in_bold = False
                for r in child.findall(".//" + W + "r"):
                    r_txt = "".join(t.text or "" for t in r.findall(".//" + W + "t"))
                    if not r_txt:
                        continue
                    rPr = r.find(W + "rPr")
                    b_el = rPr.find(W + "b") if rPr is not None else None
                    is_b = (b_el is not None) and (b_el.attrib.get(W + "val", "1") not in ("0", "false", "False"))
                    if is_b and not in_bold:
                        chunks.append("**")
                        in_bold = True
                    elif not is_b and in_bold:
                        chunks.append("**")
                        in_bold = False
                    chunks.append(r_txt)
                if in_bold:
                    chunks.append("**")
                raw_text = "".join(chunks) if chunks else "".join(t.text or "" for t in child.findall(".//" + W + "t"))
                clean = _normalize_extracted_line(raw_text)
                # Check for embedded diagram images inside this paragraph
                if diagram_mode != "off":
                    blips = child.findall(".//" + A_NS + "blip")
                    for blip in blips:
                        embed_id = blip.attrib.get(R_NS + "embed")
                        media_path = rel_map.get(embed_id, "") if embed_id else ""
                        if media_path and media_path in z.namelist():
                            try:
                                import io
                                pil_fig = Image.open(io.BytesIO(z.read(media_path))).convert("RGB")
                                if pil_fig.width >= 90 and pil_fig.height >= 60:
                                    flush_pending()
                                    ai_item = _classify_figure_with_ai(pil_fig, api_config)
                                    items.append(ai_item or {"type": "diagram", "kind": "sketch_crop", "data": pil_fig})
                            except Exception:
                                pass

                if not clean:
                    continue

                pPr = child.find(W + "pPr")
                pStyle = pPr.find(W + "pStyle") if pPr is not None else None
                if pStyle is not None and "heading" in (pStyle.attrib.get(W + "val", "").lower()):
                    if not clean.startswith("#"):
                        clean = f"## {clean}"

                numPr = pPr.find(W + "numPr") if pPr is not None else None
                if numPr is not None:
                    nid_el = numPr.find(W + "numId")
                    ilvl_el = numPr.find(W + "ilvl")
                    nid = nid_el.attrib.get(W + "val") if nid_el is not None else None
                    ilvl = ilvl_el.attrib.get(W + "val", "0") if ilvl_el is not None else "0"
                    fmt = num_map.get(nid, {}).get(ilvl, "bullet")

                    if fmt == "bullet":
                        if not clean.startswith("•"):
                            clean = f"• {clean}"
                    elif fmt == "decimal":
                        list_counters[(nid, ilvl)] += 1
                        idx_val = list_counters[(nid, ilvl)]
                        if not re.match(r"^\d+\.", clean):
                            clean = f"{idx_val}. {clean}"
                    elif fmt == "lowerLetter":
                        list_counters[(nid, ilvl)] += 1
                        idx_val = list_counters[(nid, ilvl)]
                        letter = chr(ord("a") + (idx_val - 1) % 26)
                        if not re.match(r"^[a-z]\.", clean):
                            clean = f"{letter}. {clean}"
                    elif fmt == "upperLetter":
                        list_counters[(nid, ilvl)] += 1
                        idx_val = list_counters[(nid, ilvl)]
                        letter = chr(ord("A") + (idx_val - 1) % 26)
                        if not re.match(r"^[A-Z]\.", clean):
                            clean = f"{letter}. {clean}"

                pending_lines.append(clean)

            elif tag == "tbl":
                flush_pending()
                tbl_rows = []
                for tr in child.findall(W + "tr"):
                    row_cells = []
                    for tc in tr.findall(W + "tc"):
                        cell_parts = []
                        for cp in tc.findall(".//" + W + "p"):
                            txt = _normalize_extracted_line("".join(t.text or "" for t in cp.findall(".//" + W + "t")))
                            if txt:
                                cell_parts.append(txt)
                        row_cells.append(" ".join(cell_parts))
                    if any(row_cells):
                        tbl_rows.append(row_cells)
                if tbl_rows:
                    if diagram_mode == "off":
                        for r_cells in tbl_rows:
                            items.append({"type": "text", "text": " · ".join(c for c in r_cells if c)})
                    else:
                        items.append({
                            "type": "diagram",
                            "kind": "table",
                            "data": {"headers": tbl_rows[0], "rows": tbl_rows[1:]}
                        })

        flush_pending()

    return items


def _rect_overlap_ratio(r1, r2) -> float:
    inter = r1 & r2
    if inter.is_empty:
        return 0.0
    area1 = max(1e-3, r1.get_area())
    area2 = max(1e-3, r2.get_area())
    return inter.get_area() / min(area1, area2)


def _merge_figure_rects(rects: list) -> list:
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        out = []
        while merged:
            cur = merged.pop(0)
            i = 0
            while i < len(merged):
                other = merged[i]
                if not (cur & other).is_empty or _rect_overlap_ratio(cur, other) > 0.15:
                    cur = cur | other
                    merged.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(cur)
        merged = out
    return merged


def _extract_grid_table_from_clip(page, fig_rect, pil_img: Image.Image) -> Optional[dict]:
    """Detects horizontal + vertical table lines in a PDF clip and maps PDF words into table cells."""
    try:
        arr = np.array(pil_img.convert("L"))
        inv = ((250 - arr) > 35).astype(np.uint8) * 255
        h_px, w_px = inv.shape
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w_px // 5), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h_px // 5)))
        h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk)
        v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)

        ys_proj = np.where(np.sum(h_lines > 0, axis=1) > w_px * 0.25)[0]
        xs_proj = np.where(np.sum(v_lines > 0, axis=0) > h_px * 0.25)[0]
        if len(ys_proj) < 3 or len(xs_proj) < 3:
            return None

        def cluster_coords(vals, tol=8):
            groups = []
            for v in vals:
                if not groups or v - groups[-1][-1] > tol:
                    groups.append([v])
                else:
                    groups[-1].append(v)
            return [int(np.mean(g)) for g in groups]

        row_ys = cluster_coords(ys_proj)
        col_xs = cluster_coords(xs_proj)
        if len(row_ys) < 3 or len(col_xs) < 3:
            return None

        import fitz
        words = page.get_text("words", clip=fig_rect)
        if not words:
            return None

        sx = w_px / max(1e-3, fig_rect.width)
        sy = h_px / max(1e-3, fig_rect.height)
        grid = [[[] for _ in range(len(col_xs) - 1)] for _ in range(len(row_ys) - 1)]
        for wx0, wy0, wx1, wy1, wtxt, *_ in words:
            cx = (0.5 * (wx0 + wx1) - fig_rect.x0) * sx
            cy = (0.5 * (wy0 + wy1) - fig_rect.y0) * sy
            ri = next((r for r in range(len(row_ys) - 1) if row_ys[r] <= cy <= row_ys[r + 1]), None)
            ci = next((c for c in range(len(col_xs) - 1) if col_xs[c] <= cx <= col_xs[c + 1]), None)
            if ri is not None and ci is not None:
                grid[ri][ci].append((wy0, wx0, wtxt))

        rows = []
        for r in grid:
            row_vals = [" ".join(w[2] for w in sorted(cell)) for cell in r]
            if any(row_vals):
                rows.append(row_vals)
        if len(rows) >= 2 and any(c for r in rows for c in r):
            return {"headers": rows[0], "rows": rows[1:]}
    except Exception:
        pass
    return None


def _extract_pdf_items(doc_path: Path, diagram_mode: str = "auto", api_config: Optional[dict] = None) -> list:
    """
    Extracts ordered text, tables (via PyMuPDF find_tables & aligned columns), inline graphs/trees/arrays,
    and embedded PDF vector/image diagrams from PDF documents.
    """
    import fitz  # PyMuPDF

    doc = fitz.open(str(doc_path))
    if diagram_mode == "off":
        raw_lines = []
        for page in doc:
            raw_lines.extend(page.get_text("text").split("\n"))
        return _parse_text_sequence_to_items(raw_lines, diagram_mode="off")

    all_items = []
    for page in doc:
        p_rect = page.rect
        p_area = max(1.0, p_rect.get_area())
        placed = []  # (y0, x0, item_dict)
        excluded_rects = []

        # 1. Native/vector PDF tables via PyMuPDF find_tables()
        try:
            tab_finder = page.find_tables()
            for tab in tab_finder.tables:
                raw_rows = tab.extract()
                clean_rows = []
                for r in raw_rows:
                    cr = [_normalize_extracted_line(str(c or "")) for c in r]
                    if any(cr):
                        clean_rows.append(cr)
                if clean_rows:
                    max_cols = max(len(r) for r in clean_rows)
                    non_empty_cols = [
                        ci for ci in range(max_cols)
                        if any(ci < len(r) and r[ci] for r in clean_rows)
                    ]
                    if non_empty_cols:
                        clean_rows = [[r[ci] if ci < len(r) else "" for ci in non_empty_cols] for r in clean_rows]
                if len(clean_rows) >= 2 and max(len(r) for r in clean_rows) >= 2:
                    tb = fitz.Rect(tab.bbox)
                    placed.append((tb.y0, tb.x0, {
                        "type": "diagram",
                        "kind": "table",
                        "data": {"headers": clean_rows[0], "rows": clean_rows[1:]},
                    }))
                    excluded_rects.append(fitz.Rect(tb.x0 - 4, tb.y0 - 4, tb.x1 + 4, tb.y1 + 4))
        except Exception:
            pass

        # 2. Embedded PDF vector drawings & raster figure regions outside already-captured tables
        cand_rects = []
        try:
            for d_box in page.cluster_drawings():
                r = fitz.Rect(d_box)
                if r.width >= 70 and r.height >= 50 and r.get_area() < 0.85 * p_area:
                    if not any(_rect_overlap_ratio(r, er) > 0.45 for er in excluded_rects):
                        cand_rects.append(r)
        except Exception:
            pass

        try:
            for im_info in page.get_image_info(xrefs=False):
                bbox = im_info.get("bbox")
                if not bbox:
                    continue
                r = fitz.Rect(bbox)
                if r.width >= 75 and r.height >= 55 and r.get_area() < 0.85 * p_area:
                    if not any(_rect_overlap_ratio(r, er) > 0.45 for er in excluded_rects):
                        cand_rects.append(r)
        except Exception:
            pass

        for fig_r in _merge_figure_rects(cand_rects):
            clip_r = fitz.Rect(
                max(p_rect.x0, fig_r.x0 - 8),
                max(p_rect.y0, fig_r.y0 - 8),
                min(p_rect.x1, fig_r.x1 + 8),
                min(p_rect.y1, fig_r.y1 + 8),
            )
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), clip=clip_r)
                pil_fig = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            except Exception:
                continue

            item_fig = _classify_figure_with_ai(pil_fig, api_config)
            if item_fig is None:
                grid_tbl = _extract_grid_table_from_clip(page, clip_r, pil_fig)
                if grid_tbl is not None:
                    item_fig = {"type": "diagram", "kind": "table", "data": grid_tbl}
                else:
                    # Offline ink check: verify it contains strokes (skip plain flat color/gradient banners)
                    gray_f = cv2.cvtColor(np.array(pil_fig), cv2.COLOR_RGB2GRAY)
                    paper_est = float(np.percentile(gray_f, 94))
                    ink_px = float(np.count_nonzero((paper_est - gray_f) > 30.0))
                    ratio = ink_px / max(1.0, float(gray_f.size))
                    if 0.006 <= ratio <= 0.55:
                        item_fig = {"type": "diagram", "kind": "sketch_crop", "data": pil_fig}

            if item_fig is not None:
                placed.append((clip_r.y0, clip_r.x0, item_fig))
                excluded_rects.append(clip_r)

        # 3. Remaining prose blocks outside tables/figures, sorted in reading order
        prose_chars = 0
        blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1] / 6.0), b[0]))
        pending_block_lines = []
        pending_anchor = None

        def flush_block_lines():
            nonlocal pending_block_lines, pending_anchor
            if pending_block_lines and pending_anchor is not None:
                ay, ax = pending_anchor
                for parsed_it in _parse_text_sequence_to_items(pending_block_lines, diagram_mode=diagram_mode):
                    placed.append((ay, ax, parsed_it))
                    ay += 0.01
            pending_block_lines = []
            pending_anchor = None

        for blk in blocks:
            if len(blk) < 5 or blk[6] != 0:
                continue
            br = fitz.Rect(blk[:4])
            if any(_rect_overlap_ratio(br, er) > 0.50 for er in excluded_rects):
                continue
            b_lines = [ln for ln in str(blk[4]).split("\n") if ln.strip()]
            if not b_lines:
                continue
            if pending_anchor is not None and any(pending_anchor[0] < er.y0 < br.y0 for er in excluded_rects):
                flush_block_lines()
            prose_chars += sum(len(ln.strip()) for ln in b_lines)
            if pending_anchor is None:
                pending_anchor = (br.y0, br.x0)
            pending_block_lines.extend(b_lines)

        flush_block_lines()

        # 4. Scanned PDF page with virtually zero selectable text (when force mode or AI enabled)
        if prose_chars < 20 and not placed and (diagram_mode == "force" or api_config):
            inset = fitz.Rect(
                p_rect.x0 + p_rect.width * 0.04,
                p_rect.y0 + p_rect.height * 0.04,
                p_rect.x1 - p_rect.width * 0.04,
                p_rect.y1 - p_rect.height * 0.04,
            )
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), clip=inset)
                pil_pg = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                ai_it = _classify_figure_with_ai(pil_pg, api_config)
                if ai_it is not None:
                    placed.append((inset.y0, inset.x0, ai_it))
                elif diagram_mode == "force":
                    placed.append((inset.y0, inset.x0, {"type": "diagram", "kind": "sketch_crop", "data": pil_pg}))
            except Exception:
                pass

        placed.sort(key=lambda pair: (pair[0], pair[1]))
        all_items.extend(it for _, _, it in placed)

    return all_items


def extract_document_items(doc_path: Path, diagram_mode: str = "auto", api_config: Optional[dict] = None) -> list:
    """
    Extracts structured items ('text', 'code', and inline 'diagram') from DOCX, PDF, TXT, or MD.
    """
    doc_path = Path(doc_path)
    suffix = doc_path.suffix.lower()
    if api_config is None and diagram_mode != "off":
        api_config = _load_gui_api_config()
    if suffix == ".docx":
        return _extract_docx_items(doc_path, diagram_mode=diagram_mode, api_config=api_config)
    elif suffix == ".pdf":
        return _extract_pdf_items(doc_path, diagram_mode=diagram_mode, api_config=api_config)
    else:
        with open(doc_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read().replace("\r\n", "\n")
        return _parse_text_sequence_to_items(content.split("\n"), diagram_mode=diagram_mode)


def extract_content_lines(doc_path: Path) -> list:
    """Backward-compatible wrapper returning extracted text lines cleanly."""
    return [it["text"] for it in extract_document_items(doc_path) if it["type"] == "text"]


def blend_ink_onto_page(page_arr: np.ndarray, ink_img: Image.Image, x: int, y: int, ink_opacity: float = 1.0):
    """
    Physically blends translucent ballpoint ink onto notebook paper.
    Paper fibers, texture, and ruled notebook lines naturally show through
    the translucent dye, eliminating artificial opaque cutout edges.
    """
    if ink_img is None:
        return

    gw, gh = ink_img.size
    page_h, page_w = page_arr.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(page_w, x + gw)
    y2 = min(page_h, y + gh)

    if x1 >= x2 or y1 >= y2:
        return

    gx1 = x1 - x
    gy1 = y1 - y
    gx2 = gx1 + (x2 - x1)
    gy2 = gy1 + (y2 - y1)

    ink_arr = np.array(ink_img)[gy1:gy2, gx1:gx2]
    alpha = ink_arr[:, :, 3:4].astype(float) / 255.0
    if ink_opacity != 1.0:
        alpha = np.clip(alpha * float(ink_opacity), 0.0, 1.0)
    if not np.any(alpha > 0.02):
        return

    ink_rgb = ink_arr[:, :, :3].astype(float)
    bg_rgb = page_arr[y1:y2, x1:x2].astype(float)

    # Physical ballpoint Multiply blending formula:
    # (bg * ink) / 255.0 lets paper fibers and ruled lines show naturally through the dye
    mult_rgb = (bg_rgb * ink_rgb) / 255.0 * 1.12
    blended = np.clip(bg_rgb * (1.0 - alpha) + mult_rgb * alpha, 0, 255).astype(np.uint8)
    page_arr[y1:y2, x1:x2] = blended


def apply_bold_double_stroke(word_img: Image.Image, ink_rgb: tuple = (32, 75, 215)) -> Image.Image:
    """
    Simulates firm ballpoint double-stroke realism for **bold** runs and major headings:
    adds a slightly darkened sub-pixel offset stroke pass without artificial blur.
    """
    if word_img is None:
        return None
    w, h = word_img.size
    dx = max(1, min(3, int(round(h * 0.024))))
    dy = 1 if h >= 42 else 0
    dark_rgb = tuple(max(0, int(c * 0.78)) for c in ink_rgb)
    heavy = recolor_glyph_rgba(word_img, dark_rgb)
    h_arr = np.array(heavy)
    h_arr[:, :, 3] = np.clip(h_arr[:, :, 3].astype(np.float32) * 0.62, 0, 255).astype(np.uint8)
    heavy = Image.fromarray(h_arr, mode="RGBA")

    canvas = Image.new("RGBA", (w + dx, h + dy), (0, 0, 0, 0))
    canvas.paste(word_img, (0, 0), word_img)
    canvas = Image.alpha_composite(canvas, Image.new("RGBA", canvas.size, (0, 0, 0, 0)))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    overlay.paste(heavy, (dx, dy), heavy)
    return Image.alpha_composite(canvas, overlay)


def draw_handwritten_underline(page_arr: np.ndarray, x1: int, x2: int, y: int, slope: float = 0.0, ink_rgb: tuple = (32, 75, 215)):
    """
    Draws a natural, freehand ballpoint underline under major headings.
    Features organic pressure taper, subtle curvature/sag, micro-jitter, and physical multiply blending.
    """
    length = x2 - x1
    if length <= 15:
        return

    num_pts = max(15, length // 12)
    xs = np.linspace(x1, x2, num_pts)
    sag_depth = random.uniform(1.2, 3.2)
    ys = []
    for i, x in enumerate(xs):
        t = (x - x1) / float(length)
        curve_y = 4.0 * sag_depth * t * (1.0 - t)
        jitter_y = random.uniform(-0.5, 0.5)
        slope_y = slope * (x - x1)
        ys.append(y + curve_y + slope_y + jitter_y)

    pad = 15
    min_x, max_x = int(min(xs)) - pad, int(max(xs)) + pad
    min_y, max_y = int(min(ys)) - pad, int(max(ys)) + pad
    cw = max_x - min_x
    ch = max_y - min_y

    stroke_canvas = np.zeros((ch, cw, 4), dtype=np.uint8)

    pts = list(zip(xs - min_x, np.array(ys) - min_y))
    for i in range(len(pts) - 1):
        pt1 = (int(round(pts[i][0])), int(round(pts[i][1])))
        pt2 = (int(round(pts[i + 1][0])), int(round(pts[i + 1][1])))
        t = i / float(len(pts))
        pressure = math.sin(t * math.pi) ** 0.6
        thickness = max(2, int(round(2.0 + 1.8 * pressure)))
        alpha_val = int(round(160 + 85 * pressure))

        cv2.line(stroke_canvas, pt1, pt2, (*ink_rgb, alpha_val), thickness, cv2.LINE_AA)

    stroke_img = Image.fromarray(stroke_canvas, mode="RGBA")
    blend_ink_onto_page(page_arr, stroke_img, min_x, min_y)


def draw_handwritten_strikethrough(page_arr: np.ndarray, x1: int, x2: int, y: int, slope: float = 0.0, ink_rgb: tuple = (32, 75, 215)):
    """
    Draws a neat, realistic ballpoint pen strike-through across an accidental slip-up.
    Simulates a human student correcting an error with a single clean horizontal stroke.
    """
    length = x2 - x1
    if length <= 5:
        return

    num_pts = max(10, length // 8)
    xs = np.linspace(x1 - 3, x2 + 3, num_pts)
    sag = random.uniform(-0.6, 0.6)
    ys = []
    for x in xs:
        t = (x - (x1 - 3)) / float(length + 6)
        slope_y = slope * (x - x1)
        curve_y = 4.0 * sag * t * (1.0 - t)
        jitter_y = random.uniform(-0.35, 0.35)
        ys.append(y + slope_y + curve_y + jitter_y)

    pad = 10
    min_x, max_x = int(min(xs)) - pad, int(max(xs)) + pad
    min_y, max_y = int(min(ys)) - pad, int(max(ys)) + pad
    cw = max_x - min_x
    ch = max_y - min_y

    stroke_canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    pts = list(zip(xs - min_x, np.array(ys) - min_y))
    for i in range(len(pts) - 1):
        pt1 = (int(round(pts[i][0])), int(round(pts[i][1])))
        pt2 = (int(round(pts[i + 1][0])), int(round(pts[i + 1][1])))
        cv2.line(stroke_canvas, pt1, pt2, (*ink_rgb, 220), 2, cv2.LINE_AA)

    stroke_img = Image.fromarray(stroke_canvas, mode="RGBA")
    blend_ink_onto_page(page_arr, stroke_img, min_x, min_y)


def clean_printed_date_label(page_arr: np.ndarray, page_side: str = "left"):
    """
    Cleanly removes the factory-printed 'Date ________' label above the top double header rule
    while keeping the double horizontal rule line intact and preserving subtle paper grain.
    """
    h, w = page_arr.shape[:2]
    gray = cv2.cvtColor(page_arr, cv2.COLOR_RGB2GRAY)

    # Locate the top double header rule vertically in [0.075h .. 0.145h]
    x_probe_l = int(w * 0.18) if page_side == "left" else int(w * 0.22)
    x_probe_r = min(w, x_probe_l + int(w * 0.22))
    vert_prof = np.mean(gray[int(h * 0.075):int(h * 0.145), x_probe_l:x_probe_r], axis=1)
    y_rule = int(h * 0.075) + int(np.argmin(vert_prof))

    # Printed 'Date ____' sits strictly in the horizontal band right above the double rule
    y_top = max(0, y_rule - int(h * 0.020))
    y_bot = max(y_top + 6, y_rule - 7)
    x_start = int(w * 0.10) if page_side == "left" else int(w * 0.165)
    x_end = int(w * 0.36) if page_side == "left" else int(w * 0.40)

    roi_gray = gray[y_top:y_bot, x_start:x_end]
    paper_med = float(np.median(roi_gray))
    ink_mask = (roi_gray < (paper_med - 13.0)).astype(np.uint8) * 255
    if not np.any(ink_mask):
        return

    dilated = cv2.dilate(ink_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    roi_rgb = page_arr[y_top:y_bot, x_start:x_end]
    inpainted = cv2.inpaint(roi_rgb, dilated, inpaintRadius=8, flags=cv2.INPAINT_TELEA)

    # Restore faint organic paper texture over inpainted pixels
    noise = np.random.normal(0.0, 1.3, inpainted.shape).astype(np.float32)
    mask_f = (dilated > 0)[:, :, None].astype(np.float32)
    textured = np.clip(inpainted.astype(np.float32) + noise * mask_f, 0, 255).astype(np.uint8)
    page_arr[y_top:y_bot, x_start:x_end] = textured


def apply_photorealistic_optics(page_arr: np.ndarray, page_side: str = "left") -> np.ndarray:
    """
    Applies physical mobile camera optics to the composited page:
    1. Subtle radial lens vignette (soft 3.5% light falloff towards outer corners).
    2. Soft spiral contact shadow (ambient occlusion where paper curls near spiral wire coils, ~2.5%).
    Makes the page look 100% like a real smartphone photo taken on a desk.
    """
    h, w = page_arr.shape[:2]
    page_float = page_arr.astype(np.float32)

    # 1. Subtle radial lens vignette
    yc, xc = h * 0.48, w * 0.50
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_sq = ((x_grid - xc) / (w * 0.55)) ** 2 + ((y_grid - yc) / (h * 0.55)) ** 2
    vignette = 1.0 - 0.038 * np.clip(dist_sq, 0.0, 1.2)

    # 2. Spiral contact shadow (ambient occlusion)
    # Left page: spiral is on the right side
    # Right page: spiral is on the left side
    spiral_shadow = np.ones((h, w), dtype=np.float32)
    if page_side == "left":
        spiral_edge = int(w * 0.88)
        shadow_width = int(w * 0.11)
        x_dist = np.clip((x_grid - (spiral_edge - shadow_width)), 0, shadow_width)
        shadow_factor = 1.0 - 0.030 * (x_dist / float(shadow_width)) ** 1.5
        spiral_shadow = np.minimum(spiral_shadow, shadow_factor)
    else:
        spiral_edge = int(w * 0.14)
        shadow_width = int(w * 0.11)
        x_dist = np.clip((spiral_edge + shadow_width - x_grid), 0, shadow_width)
        shadow_factor = 1.0 - 0.030 * (x_dist / float(shadow_width)) ** 1.5
        spiral_shadow = np.minimum(spiral_shadow, shadow_factor)

    lighting = (vignette * spiral_shadow).astype(np.float32)
    for c in range(3):
        page_float[:, :, c] *= lighting

    return np.clip(page_float, 0, 255).astype(np.uint8)


def apply_scanner_clean_mode(page_arr: np.ndarray) -> np.ndarray:
    """
    Optional Scanner / Flat-White PDF Mode:
    flattens uneven camera shadows into crisp clean white paper while keeping ink & ruled lines sharp.
    """
    arr = page_arr.astype(np.float32)
    # Estimate smooth illumination field across the page
    bg = cv2.GaussianBlur(arr, (0, 0), sigmaX=55, sigmaY=55)
    bg = np.maximum(bg, 65.0)
    lifted = (arr / bg) * 252.0
    # Slight S-curve contrast boost near crisp ink while holding bright paper white
    lifted = 252.0 - np.power(np.clip((252.0 - lifted) / 252.0, 0.0, 1.0), 0.90) * 252.0 * 1.06
    return np.clip(lifted, 0, 255).astype(np.uint8)


def draw_page_number(page_arr: np.ndarray, engine, page_num: int, page_side: str, t_name: str):
    """
    Draws an authentic handwritten page number ('Page 1', 'Page 2', etc.) in the outer header corner.
    """
    page_text = f"Page {page_num}"
    header_coords = {
        "left_page.jpg": (280, 520, 40),
        "left_page2.jpg": (240, 500, 42),
        "right_page.jpg": (4700, 505, 44),
        "right_page2.jpg": (4400, 475, 42),
    }

    if t_name in header_coords:
        hx, hy, h_cap_h = header_coords[t_name]
    else:
        h, w = page_arr.shape[:2]
        hx = int(w * 0.08) if page_side == "left" else int(w * 0.88)
        hy = int(h * 0.08)
        h_cap_h = 38

    jx = hx + random.randint(-4, 4)
    jy = hy + random.randint(-2, 2)
    res = engine.render_word(page_text, target_cap_height=h_cap_h)
    if res:
        p_img, p_base = res
        paste_y = int(jy - p_base)
        blend_ink_onto_page(page_arr, p_img, jx, paste_y)


def apply_ballpoint_micro_physics(word_img: Image.Image, ink_rgb: tuple = (32, 75, 215)) -> Image.Image:
    """
    Simulates real ballpoint pen ink mechanics:
    1. Subtle rolling-ball micro-texture across paper fibers.
    2. Micro-pooling at stroke turnarounds / direction vertices.
    """
    arr = np.array(word_img)
    h, w = arr.shape[:2]
    alpha = arr[:, :, 3]
    if not np.any(alpha > 40):
        return word_img

    # 1. Micro-texture
    tex = np.random.uniform(0.96, 1.04, (h, w)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (3, 3), 0.6)
    rgb = arr[:, :, :3].astype(np.float32)
    for c in range(3):
        rgb[:, :, c] = np.clip(rgb[:, :, c] * tex, 0, 255)
    arr[:, :, :3] = rgb.astype(np.uint8)

    # 2. Micro-pooling at stroke vertices
    pool_col = tuple(max(0, int(v * 0.65)) for v in ink_rgb)
    bin_mask = (alpha > 80).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(bin_mask, maxCorners=4, qualityLevel=0.35, minDistance=8)
    if corners is not None:
        pool_overlay = np.zeros((h, w, 4), dtype=np.uint8)
        for pt in corners:
            cx, cy = int(pt[0][0]), int(pt[0][1])
            if 0 <= cy < h and 0 <= cx < w and alpha[cy, cx] > 60:
                cv2.circle(pool_overlay, (cx, cy), 1, (*pool_col, 55), -1)

        ov_a = pool_overlay[:, :, 3:4].astype(float) / 255.0
        ov_rgb = pool_overlay[:, :, :3].astype(float)
        cur_rgb = arr[:, :, :3].astype(float)
        blended_rgb = cur_rgb * (1.0 - ov_a) + ov_rgb * ov_a
        arr[:, :, :3] = np.clip(blended_rgb, 0, 255).astype(np.uint8)
        arr[:, :, 3] = np.clip(arr[:, :, 3].astype(float) + pool_overlay[:, :, 3].astype(float) * 0.25, 0, 255).astype(np.uint8)

    return Image.fromarray(arr)


class AuthenticHandwritingEngine:
    """
    Personal handwriting generation engine using authentic ballpoint pen glyphs
    extracted from the user's calibration sheet, optional DiffusionPen neural synthesis,
    math sub/superscript layout, bold double-stroke pressure, and vector symbol fallbacks.
    """
    def __init__(
        self,
        glyph_base_dir: Path = GLYPH_DIR,
        r_mode: str = "mix",
        pen_color: str = "original",
        heading_pen_color: str = "",
        diffusion_synth=None,
    ):
        self.glyph_base_dir = Path(glyph_base_dir)
        self.r_mode = r_mode
        self.pen_rgb = parse_pen_color(pen_color)
        self.heading_pen_rgb = parse_pen_color(heading_pen_color) if heading_pen_color and heading_pen_color.lower() not in ("same", "none") else None
        self.active_ink_rgb = self.pen_rgb or (32, 75, 215)
        self.active_heading_rgb = self.heading_pen_rgb or self.active_ink_rgb
        self.diffusion_synth = diffusion_synth
        self.upper_glyphs = defaultdict(list)
        self.lower_glyphs = defaultdict(list)
        self.digit_glyphs = defaultdict(list)
        self.symbol_glyphs = defaultdict(list)
        self.word_glyphs = defaultdict(list)
        self.last_used_indices = defaultdict(int)
        self._fallback_cache: dict = {}
        self._desc_ratio_cache: dict = {}
        self.ref_cap_h = 80.0
        self.x_height_ratio = 0.66
        self.calibrated_slant = 0.0
        self.calibrated_spacing_mult = 1.0
        self.style_profile_pages = 0
        prof_p = self.glyph_base_dir / "style_profile.json"
        if prof_p.exists():
            try:
                sp = json.loads(prof_p.read_text(encoding="utf-8"))
                self.calibrated_slant = float(np.clip(float(sp.get("slant_deg", 0.0)), -4.5, 4.5))
                self.calibrated_spacing_mult = float(np.clip(float(sp.get("word_spacing_mult", 1.0)), 0.82, 1.25))
                self.style_profile_pages = int(sp.get("pages_analyzed", 0))
            except Exception:
                pass
        self.load_glyphs()

        # Descender fraction below baseline
        self.descenders = {
            "g": 0.42,
            "j": 0.48,
            "p": 0.36,
            "q": 0.52,
            "y": 0.42,
            ",": 0.58,
            "/": 0.08
        }

        # Elevated punctuation fraction above baseline
        self.high_puncts = {
            "\"": 0.64,
            "'": 0.64,
            "-": 0.35,
            "~": 0.36,
            "=": 0.30,
            "•": 0.34,
            "^": 0.62,
            "*": 0.46,
            "<": 0.16,
            ">": 0.16,
        }

        self.punct_map = {
            ".": "dot", ",": "comma", "!": "exclam", "?": "question",
            ":": "colon", ";": "semicolon", "-": "minus", "_": "underscore",
            "+": "plus", "=": "equal", "/": "slash", "(": "lparen",
            ")": "rparen", "%": "percent", "$": "dollar", "\"": "quote",
            "'": "squote", "•": "bullet", "*": "asterisk", "<": "lt",
            ">": "gt", "[": "bracket_l", "]": "bracket_r", "{": "brace_l",
            "}": "brace_r", "#": "hashtag", "@": "at", "&": "ampersand",
            "~": "tilde", "\\": "backslash", "|": "pipe", "^": "caret",
            "×": "times", "÷": "divide",
        }

        self.r_variants = ["r_print", "r_hook", "r_cursive"]

    def load_glyphs(self):
        upper_dir = self.glyph_base_dir / "upper"
        lower_dir = self.glyph_base_dir / "lower"
        digit_dir = self.glyph_base_dir / "digits"
        sym_dir = self.glyph_base_dir / "symbols"

        dotted_stems = {
            "i", "j", "dot", "comma", "exclam", "question", "colon", "semicolon",
            "percent", "divide", "bullet", "equal", "quote", "squote", "asterisk", "tilde", "5",
        }

        def _prep_glyph(p: Path, allow_dots: bool = True) -> Image.Image:
            im = Image.open(p).convert("RGBA")
            im = _sanitize_glyph_rgba(im, allow_dots=allow_dots)
            if self.pen_rgb is not None:
                im = recolor_glyph_rgba(im, self.pen_rgb)
            return im

        if upper_dir.exists():
            for p in sorted(upper_dir.glob("*.png")):
                img = _prep_glyph(p, allow_dots=False)
                stem = p.stem
                base = stem.split("_")[0]
                self.upper_glyphs[base].append(img)
                if stem != base:
                    self.upper_glyphs[stem].append(img)

        if lower_dir.exists():
            for p in sorted(lower_dir.glob("*.png")):
                stem = p.stem
                base = stem.split("_")[0]
                img = _prep_glyph(p, allow_dots=(base in dotted_stems))
                if stem.startswith("r_"):
                    self.lower_glyphs[stem].append(img)
                    self.lower_glyphs["r"].append(img)
                else:
                    self.lower_glyphs[base].append(img)
                    if stem != base:
                        self.lower_glyphs[stem].append(img)

        if digit_dir.exists():
            for p in sorted(digit_dir.glob("*.png")):
                img = _prep_glyph(p, allow_dots=False)
                stem = p.stem
                base = stem.split("_")[0]
                self.digit_glyphs[base].append(img)
                if stem != base:
                    self.digit_glyphs[stem].append(img)

        if sym_dir.exists():
            for p in sorted(sym_dir.glob("*.png")):
                stem = p.stem
                base = stem.split("_")[0]
                img = _prep_glyph(p, allow_dots=(base in dotted_stems))
                self.symbol_glyphs[base].append(img)
                if stem != base:
                    self.symbol_glyphs[stem].append(img)

        # Load optional custom whole-word handwriting variations (data/user_glyphs/words/)
        words_dir = self.glyph_base_dir / "words"
        if words_dir.exists():
            manifest_p = words_dir / "manifest.json"
            loaded_files = set()
            if manifest_p.exists():
                try:
                    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                    for word_key, entries in manifest.items():
                        for ent in entries:
                            fp = words_dir / ent.get("file", "")
                            if fp.exists():
                                loaded_files.add(fp.name)
                                self.word_glyphs[word_key].append({
                                    "img": _prep_glyph(fp),
                                    "baseline_ratio": float(ent.get("baseline_ratio", 0.78)),
                                    "cap_ratio": float(ent.get("cap_ratio", 0.65)),
                                })
                except Exception:
                    pass
            for p in sorted(words_dir.glob("*.png")):
                if p.name in loaded_files:
                    continue
                word_key = p.stem.split("__")[0]
                self.word_glyphs[word_key].append({
                    "img": _prep_glyph(p),
                    "baseline_ratio": 0.78,
                    "cap_ratio": 0.65,
                })

        # Set default anchor ink RGB from loaded glyphs when pen_color='original'
        if self.pen_rgb is None:
            sample_pool = self.lower_glyphs.get("a") or self.upper_glyphs.get("A") or []
            if sample_pool:
                arr = np.array(sample_pool[0])
                px = arr[arr[:, :, 3] > 90][:, :3]
                if len(px) > 0:
                    self.active_ink_rgb = tuple(int(v) for v in np.median(px, axis=0))
            for g_map in (self.upper_glyphs, self.lower_glyphs, self.digit_glyphs, self.symbol_glyphs):
                for gk in list(g_map.keys()):
                    g_map[gk] = [_harmonize_glyph_ink(gi, self.active_ink_rgb) for gi in g_map[gk]]
        if self.heading_pen_rgb is None:
            self.active_heading_rgb = self.active_ink_rgb

        # Compute typographic reference cap-height & x-height from user's own extracted glyphs
        # (fixes undersized writing-pad boxes and giant/tiny work-harvested variants cleanly).
        cap_hs = [
            lst[0].height for ch_k, lst in self.upper_glyphs.items()
            if len(ch_k) == 1 and ch_k.isupper() and lst
        ]
        if cap_hs:
            self.ref_cap_h = float(np.clip(np.median(cap_hs), 32.0, 220.0))
        x_hs = [
            lst[0].height for ch_k, lst in self.lower_glyphs.items()
            if len(ch_k) == 1 and ch_k in "acemnorsuvwxz" and lst
        ]
        if x_hs:
            self.x_height_ratio = float(np.clip(np.median(x_hs) / max(24.0, self.ref_cap_h), 0.56, 0.78))

        total_u = sum(len(v) for v in self.upper_glyphs.values())
        total_l = sum(len(v) for v in self.lower_glyphs.values())
        total_d = sum(len(v) for v in self.digit_glyphs.values())
        total_s = sum(len(v) for v in self.symbol_glyphs.values())
        total_w = sum(len(v) for v in self.word_glyphs.values())

        print(f"[Handwriting Engine] Loaded {total_u + total_l + total_d + total_s} glyph variants + {total_w} custom word variation(s).")
        print(f"  - Uppercase letters : {len(self.upper_glyphs)} classes | {total_u} total variants")
        print(f"  - Lowercase letters : {len(self.lower_glyphs)} classes | {total_l} total variants")
        print(f"  - Digits            : {len(self.digit_glyphs)} classes | {total_d} total variants")
        print(f"  - Symbols           : {len(self.symbol_glyphs)} classes | {total_s} total variants")
        if total_w > 0:
            print(f"  - Custom Words      : {len(self.word_glyphs)} word(s) | {total_w} total variants")
        if self.style_profile_pages > 0:
            print(f"  - Work Style Profile: {self.style_profile_pages} page(s) -> Slant {self.calibrated_slant:+.1f} deg | Spacing {self.calibrated_spacing_mult:.2f}x")

    def _pick_variant(self, glyph_list: list, key: str, is_repeated: bool = False) -> Image.Image:
        """Picks a variant from glyph_list and adds subtle natural variation so repeated glyphs never clone."""
        if not glyph_list:
            return None

        if len(glyph_list) == 1:
            img = glyph_list[0]
            # Apply subtle natural posture jitter on every occurrence (stronger on immediate repeats)
            if is_repeated or random.random() < 0.65:
                w, h = img.size
                s_min, s_max = (0.95, 1.05) if is_repeated else (0.97, 1.03)
                rot_lim = 1.15 if is_repeated else 0.70
                nw = max(2, int(round(w * random.uniform(s_min, s_max))))
                nh = max(2, int(round(h * random.uniform(s_min, s_max))))
                img = img.resize((nw, nh), Image.BICUBIC)
                rot = random.uniform(-rot_lim, rot_lim)
                if abs(rot) > 0.1:
                    img = img.rotate(rot, resample=Image.BICUBIC, expand=True)
            return img

        # Multiple physical variants available on disk
        last_idx = self.last_used_indices[key]
        if is_repeated:
            # Strictly pick a DIFFERENT variant for immediate double letters (ee, tt, oo, ll, ss)
            choices = [i for i in range(len(glyph_list)) if i != last_idx]
            next_idx = random.choice(choices) if choices else 0
        else:
            # Varied selection with natural rotation
            choices = list(range(len(glyph_list)))
            weights = [0.20 if i == last_idx else 0.80 / (len(glyph_list) - 1) for i in range(len(glyph_list))]
            next_idx = random.choices(choices, weights=weights, k=1)[0]

        self.last_used_indices[key] = next_idx
        return glyph_list[next_idx]

    def get_char_glyph(self, ch: str, r_choice: str = None, is_repeated: bool = False) -> tuple:
        """Returns (PIL.Image, descender_ratio, high_ratio)."""
        if ch == "r":
            if self.r_mode in ("print", "hook", "cursive") and f"r_{self.r_mode}" in self.lower_glyphs:
                cand = self.lower_glyphs[f"r_{self.r_mode}"]
            elif self.r_mode == "mix" and r_choice in self.lower_glyphs:
                cand = self.lower_glyphs[r_choice]
            else:
                cand = self.lower_glyphs.get("r")
            img = self._pick_variant(cand, "r", is_repeated=is_repeated)
            return img, 0.0, 0.0

        if ch in self.punct_map:
            key = self.punct_map[ch]
            cand = self.symbol_glyphs.get(key)
            if cand:
                img = self._pick_variant(cand, key, is_repeated=is_repeated)
                return img, self.descenders.get(ch, 0.0), self.high_puncts.get(ch, 0.0)
            fb = self._draw_fallback_symbol_glyph(ch)
            if fb is not None:
                return fb, self.descenders.get(ch, 0.0), self.high_puncts.get(ch, 0.0)

        if ch.isupper() and ch in self.upper_glyphs:
            img = self._pick_variant(self.upper_glyphs[ch], ch, is_repeated=is_repeated)
            return img, 0.0, 0.0

        if ch.islower() and ch in self.lower_glyphs:
            img = self._pick_variant(self.lower_glyphs[ch], ch, is_repeated=is_repeated)
            return img, self.descenders.get(ch, 0.0), 0.0

        if ch.isdigit() and ch in self.digit_glyphs:
            img = self._pick_variant(self.digit_glyphs[ch], ch, is_repeated=is_repeated)
            return img, 0.0, 0.0

        # Case fallbacks
        if ch.upper() in self.upper_glyphs:
            img = self._pick_variant(self.upper_glyphs[ch.upper()], ch.upper(), is_repeated=is_repeated)
            return img, 0.0, 0.0
        if ch.lower() in self.lower_glyphs:
            img = self._pick_variant(self.lower_glyphs[ch.lower()], ch.lower(), is_repeated=is_repeated)
            return img, self.descenders.get(ch.lower(), 0.0), 0.0

        return None, 0.0, 0.0

    def _draw_fallback_symbol_glyph(self, ch: str) -> Optional[Image.Image]:
        """Generates a crisp ballpoint pen vector glyph for extra math & code symbols missing from boxes."""
        supported = {"<", ">", "[", "]", "{", "}", "*", "^", "_", "~", "×", "÷", "\\", "|", "&", "#", "@"}
        if ch not in supported:
            return None
        cached = self._fallback_cache.get(ch)
        if cached is not None:
            return cached

        w, h = 58, 86
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        col = (*self.active_ink_rgb, 212)
        th = 4

        def ln(p1, p2, t=th):
            cv2.line(canvas, p1, p2, col, t, cv2.LINE_AA)

        if ch == "<":
            ln((44, 24), (14, 44)); ln((14, 44), (44, 64))
        elif ch == ">":
            ln((14, 24), (44, 44)); ln((44, 44), (14, 64))
        elif ch == "[":
            ln((38, 12), (20, 12)); ln((20, 12), (20, 76)); ln((20, 76), (38, 76))
        elif ch == "]":
            ln((20, 12), (38, 12)); ln((38, 12), (38, 76)); ln((38, 76), (20, 76))
        elif ch == "{":
            ln((38, 12), (26, 16)); ln((26, 16), (26, 38)); ln((26, 38), (15, 44))
            ln((15, 44), (26, 50)); ln((26, 50), (26, 72)); ln((26, 72), (38, 76))
        elif ch == "}":
            ln((20, 12), (32, 16)); ln((32, 16), (32, 38)); ln((32, 38), (43, 44))
            ln((43, 44), (32, 50)); ln((32, 50), (32, 72)); ln((32, 72), (20, 76))
        elif ch == "*":
            ln((29, 18), (29, 46)); ln((16, 25), (42, 39)); ln((42, 25), (16, 39))
        elif ch == "^":
            ln((14, 38), (29, 14)); ln((29, 14), (44, 38))
        elif ch == "_":
            ln((8, 78), (50, 78))
        elif ch == "~":
            pts = np.array([(10, 44), (20, 34), (34, 52), (48, 40)], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, th, cv2.LINE_AA)
        elif ch == "×":
            ln((14, 30), (44, 60)); ln((44, 30), (14, 60))
        elif ch == "÷":
            ln((12, 44), (46, 44))
            cv2.circle(canvas, (29, 27), 4, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (29, 61), 4, col, -1, cv2.LINE_AA)
        elif ch == "\\":
            ln((16, 14), (42, 74))
        elif ch == "|":
            ln((29, 10), (29, 78))
        elif ch == "#":
            ln((21, 14), (17, 72)); ln((39, 14), (35, 72))
            ln((10, 34), (48, 34)); ln((8, 54), (46, 54))
        elif ch == "&":
            pts = np.array([(44, 72), (16, 40), (24, 18), (38, 20), (36, 36), (16, 62), (28, 74), (46, 56)], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, th, cv2.LINE_AA)
        elif ch == "@":
            cv2.ellipse(canvas, (30, 46), (10, 12), 0, 0, 360, col, th - 1, cv2.LINE_AA)
            cv2.ellipse(canvas, (30, 46), (20, 22), 0, 20, 330, col, th - 1, cv2.LINE_AA)

        ys, xs = np.where(canvas[:, :, 3] > 20)
        if len(xs) == 0:
            return None
        x1, x2 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
        y1, y2 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
        img = Image.fromarray(canvas[y1:y2, x1:x2], mode="RGBA")
        self._fallback_cache[ch] = img
        return img

    @staticmethod
    def _tokenize_math_segments(word: str, literal_symbols: bool = False) -> Optional[list]:
        """Splits a math token with ^ / _ into [('base'|'sup'|'sub', text), ...] without breaking snake_case."""
        if literal_symbols or ("^" not in word and "_" not in word):
            return None
        # Guard technical snake_case tokens like x86_64 / utf_8 / win_32 while preserving x_1, CO_2, H_2SO_4
        if "^" not in word and "{" not in word and re.search(r"(?:[0-9]|[a-z]{2,})_[0-9]+", word):
            return None
        pat = re.compile(
            r"(\^\{[^}]+\}|\^[+-]?[0-9]+|\^[A-Za-z](?![A-Za-z0-9_])"
            r"|_\{[^}]+\}|_[0-9]+|_[A-Za-z](?![A-Za-z0-9_]))"
        )
        segs = []
        pos = 0
        for m in pat.finditer(word):
            if m.start() == 0 and not segs:
                return None
            if m.start() > pos:
                segs.append(("base", word[pos:m.start()]))
            tok = m.group(0)
            kind = "sup" if tok.startswith("^") else "sub"
            inner = tok[1:]
            if inner.startswith("{") and inner.endswith("}"):
                inner = inner[1:-1]
            if inner:
                segs.append((kind, inner))
            pos = m.end()
        if pos == 0:
            return None
        if pos < len(word):
            segs.append(("base", word[pos:]))
        return segs if any(k in ("sup", "sub") for k, _ in segs) else None

    def _estimate_descender_ratio(self, ch: str, g_img: Image.Image, default_desc: float) -> float:
        """
        Measures where the upper oval/fork meets the descending tail on g, p, q, y so
        the main body aligns with neighboring x-height letters while the tail drops below the line.
        """
        key = (ch, id(g_img))
        if key in self._desc_ratio_cache:
            return self._desc_ratio_cache[key]
        if ch not in ("g", "p", "q", "y"):
            return default_desc

        alpha = np.asarray(g_img)[:, :, 3]
        h, w = alpha.shape
        if h < 14 or w < 4:
            self._desc_ratio_cache[key] = default_desc
            return default_desc

        fg = alpha > 40
        row_has = np.any(fg, axis=1)
        row_spans = np.zeros(h, dtype=np.int32)
        for r in range(h):
            if row_has[r]:
                cols = np.where(fg[r])[0]
                row_spans[r] = int(cols[-1] - cols[0] + 1)

        top_zone = row_spans[int(h * 0.14):int(h * 0.65)]
        max_upper = int(np.max(top_zone)) if top_zone.size > 0 else 0
        if max_upper >= 6:
            waist_y = None
            for r in range(int(h * 0.78), int(h * 0.40), -1):
                if row_spans[r] >= max(3, int(round(max_upper * 0.46))):
                    waist_y = r
                    break
            if waist_y is not None and waist_y < int(h * 0.80):
                has_tail = bool(np.any(row_spans[min(h - 1, waist_y + 2):int(h * 0.94)] > 0))
                if has_tail:
                    raw_desc = float(np.clip((h - waist_y) / float(h), 0.24, 0.48))
                    res = 0.65 * raw_desc + 0.35 * default_desc
                    self._desc_ratio_cache[key] = res
                    return res

        self._desc_ratio_cache[key] = default_desc
        return default_desc

    def _scale_and_metrics_for_char(
        self,
        ch: str,
        g_img: Image.Image,
        target_cap_height: int,
        base_desc: float,
        base_high: float,
    ) -> tuple:
        """
        Normalizes individual glyph scale by typographic class (caps, x-height, ascenders,
        descenders, punctuation) so writing-pad & work-harvested variants match seamlessly.
        Returns (gw, gh, desc_ratio, high_ratio).
        """
        cap_h = float(target_cap_height)
        x_h = cap_h * self.x_height_ratio
        raw_w = max(1, g_img.width)
        raw_h = max(1, g_img.height)
        aspect = raw_w / float(raw_h)
        h0 = raw_h * (cap_h / max(24.0, self.ref_cap_h))

        def _clamp(v: float, lo: float, hi: float) -> float:
            return float(max(lo, min(hi, v)))

        desc_r = base_desc
        high_r = base_high
        if ch.isupper():
            gh = _clamp(h0, 0.86 * cap_h, 1.14 * cap_h)
        elif ch.isdigit():
            gh = _clamp(h0, 0.80 * cap_h, 1.06 * cap_h)
        elif ch in "acemnorsuvwxz":
            gh = _clamp(h0, 0.84 * x_h, 1.16 * x_h)
        elif ch == "i":
            gh = _clamp(h0, 1.04 * x_h, 1.06 * cap_h)
        elif ch in "bdhkltf":
            lo = 0.72 * cap_h if ch == "t" else 0.82 * cap_h
            hi = 1.02 * cap_h if ch == "t" else 1.10 * cap_h
            gh = _clamp(h0, lo, hi)
        elif ch in "gjpqy":
            lo = 0.92 * cap_h if ch == "j" else 0.88 * cap_h
            hi = 1.30 * cap_h if ch == "j" else 1.24 * cap_h
            gh = _clamp(h0, lo, hi)
            desc_r = self._estimate_descender_ratio(ch, g_img, base_desc)
            above = gh * (1.0 - desc_r)
            ab_lo = 0.95 * x_h if ch == "j" else 0.78 * x_h
            ab_hi = 1.38 * x_h if ch == "j" else 1.18 * x_h
            above_c = _clamp(above, ab_lo, ab_hi)
            desc_r = float(np.clip(1.0 - (above_c / max(2.0, gh)), 0.20, 0.54))
        elif ch == "_":
            gh = _clamp(h0, max(2.0, 0.06 * cap_h), 0.14 * cap_h)
            desc_r = 0.04
            high_r = 0.0
        elif ch == ".":
            gh = _clamp(h0, max(2.0, 0.09 * cap_h), 0.22 * cap_h)
            desc_r = 0.0
            high_r = 0.0
        elif ch == ",":
            gh = _clamp(h0, 0.20 * cap_h, 0.36 * cap_h)
            desc_r = 0.52
            high_r = 0.0
        elif ch == "-":
            gh = _clamp(h0, max(2.0, 0.06 * cap_h), 0.18 * cap_h)
            desc_r = 0.0
            high_r = 0.32
        elif ch in "<>":
            gh = _clamp(h0, 0.36 * cap_h, 0.56 * cap_h)
            high_r = 0.16
        elif ch in "=+~":
            lo = 0.36 * cap_h if ch == "+" else 0.24 * cap_h
            hi = 0.68 * cap_h if ch == "+" else 0.44 * cap_h
            gh = _clamp(h0, lo, hi)
            high_r = 0.24 if ch == "=" else base_high
        elif ch in "()[]{}|/":
            gh = _clamp(h0, 0.86 * cap_h, 1.15 * cap_h)
            desc_r = 0.14 if ch in "()[]{}" else 0.08
            high_r = 0.0
        else:
            gh = max(2.0, h0)

        gh_i = max(2, int(round(gh)))
        gw_i = max(2, int(round(gh_i * aspect)))
        return gw_i, gh_i, desc_r, high_r

    def _finalize_word_image(self, word_img: Image.Image, baseline_y: int, ink_rgb=None, bold: bool = False) -> tuple:
        """Applies final ink color override, bold double-stroke pressure, and ballpoint micro-physics."""
        target_ink = ink_rgb or self.active_ink_rgb
        if target_ink != self.active_ink_rgb:
            word_img = recolor_glyph_rgba(word_img, target_ink)
        if bold:
            word_img = apply_bold_double_stroke(word_img, ink_rgb=target_ink)
        word_img = apply_ballpoint_micro_physics(word_img, ink_rgb=target_ink)
        return word_img, baseline_y

    def render_word(self, word: str, target_cap_height: int = 110, line_slope: float = 0.0,
                    jitter: bool = True, fatigue_slant: float = 0.0, ink_rgb=None, bold: bool = False,
                    literal_symbols: bool = False) -> tuple:
        """
        Renders a single handwritten word with authentic glyphs or Option B DiffusionPen weights,
        supporting math super/subscripts, bold double-stroke pressure, and custom ink recoloring.
        Returns (PIL.Image RGBA, baseline_y_at_start).
        """
        if not word:
            return None

        target_ink = ink_rgb or self.active_ink_rgb

        # Math superscript / subscript segment composition (x^2, H_2O, 2^{k+1}, a_{i,j})
        math_segs = self._tokenize_math_segments(word, literal_symbols=literal_symbols)
        if math_segs:
            rendered_segs = []
            for seg_kind, seg_txt in math_segs:
                sub_cap = target_cap_height if seg_kind == "base" else max(14, int(round(target_cap_height * 0.62)))
                seg_res = self.render_word(
                    seg_txt,
                    target_cap_height=sub_cap,
                    line_slope=line_slope,
                    jitter=jitter,
                    fatigue_slant=fatigue_slant,
                    ink_rgb=None,
                    bold=False,
                    literal_symbols=True,
                )
                if seg_res is None:
                    continue
                s_img, s_base = seg_res
                y_off = 0
                if seg_kind == "sup":
                    y_off = -int(round(target_cap_height * 0.48))
                elif seg_kind == "sub":
                    y_off = int(round(target_cap_height * 0.25))
                rendered_segs.append((s_img, s_base, y_off))

            if rendered_segs:
                cur_x = 0
                placed = []
                gap = max(1, int(round(target_cap_height * 0.03)))
                for s_img, s_base, y_off in rendered_segs:
                    slope_y = int(round(line_slope * cur_x))
                    top_y = y_off + slope_y - s_base
                    placed.append((s_img, cur_x, top_y))
                    cur_x += s_img.width + gap
                min_y = min(py for _, _, py in placed)
                max_y = max(py + im.height for im, _, py in placed)
                comb = Image.new("RGBA", (max(4, cur_x), max(4, max_y - min_y + 4)), (0, 0, 0, 0))
                for im, px, py in placed:
                    comb.paste(im, (px, py - min_y), im)
                return self._finalize_word_image(comb, -min_y, ink_rgb=target_ink, bold=bold)

        # Custom Whole-Word Variation Check & Optional DiffusionPen AI Word Synthesis
        m_word = re.match(r'^([^\s.,!?;:\'\")\]\}]+)([.,!?;:\'\")\]\}]*)$', word)
        word_core = m_word.group(1) if m_word else word
        word_tail = m_word.group(2) if m_word else ""
        if word_core in self.word_glyphs:
            entry = random.choice(self.word_glyphs[word_core])
            w_raw = entry["img"]
            cap_px = max(8.0, w_raw.height * entry.get("cap_ratio", 0.65))
            sc = target_cap_height / cap_px
            nw = max(4, int(round(w_raw.width * sc)))
            nh = max(4, int(round(w_raw.height * sc)))
            w_scaled = w_raw.resize((nw, nh), Image.LANCZOS)
            rot = fatigue_slant + (random.uniform(-0.35, 0.35) if jitter else 0.0)
            if abs(rot) > 0.08:
                w_scaled = w_scaled.rotate(rot, resample=Image.BICUBIC, expand=True)
            base_y = int(round(w_scaled.height * entry.get("baseline_ratio", 0.78)))
            if word_tail:
                tail_res = self.render_word(word_tail, target_cap_height=target_cap_height, line_slope=line_slope, jitter=jitter, fatigue_slant=fatigue_slant, literal_symbols=literal_symbols)
                if tail_res:
                    t_img, t_base = tail_res
                    gap = max(1, int(3 * (target_cap_height / 80.0)))
                    min_y = min(0, base_y - t_base)
                    max_y = max(w_scaled.height, base_y - t_base + t_img.height)
                    comb = Image.new("RGBA", (w_scaled.width + gap + t_img.width, max_y - min_y), (0, 0, 0, 0))
                    comb.paste(w_scaled, (0, -min_y), w_scaled)
                    comb.paste(t_img, (w_scaled.width + gap, (base_y - t_base) - min_y), t_img)
                    w_scaled = comb
                    base_y = base_y - min_y
            return self._finalize_word_image(w_scaled, base_y, ink_rgb=target_ink, bold=bold)

        if (
            self.diffusion_synth is not None
            and not literal_symbols
            and 2 <= len(word_core) <= 18
            and all(c.isalnum() or c == "-" for c in word_core)
        ):
            dp_res = self.diffusion_synth.synthesize_word(
                word_core,
                ink_rgb=target_ink,
                target_cap_height=target_cap_height,
            )
            if dp_res is not None:
                w_scaled, base_y = dp_res
                if word_tail:
                    tail_res = self.render_word(word_tail, target_cap_height=target_cap_height, line_slope=line_slope, jitter=jitter, fatigue_slant=fatigue_slant, ink_rgb=target_ink, literal_symbols=literal_symbols)
                    if tail_res:
                        t_img, t_base = tail_res
                        gap = max(1, int(3 * (target_cap_height / 80.0)))
                        min_y = min(0, base_y - t_base)
                        max_y = max(w_scaled.height, base_y - t_base + t_img.height)
                        comb = Image.new("RGBA", (w_scaled.width + gap + t_img.width, max_y - min_y), (0, 0, 0, 0))
                        comb.paste(w_scaled, (0, -min_y), w_scaled)
                        comb.paste(t_img, (w_scaled.width + gap, (base_y - t_base) - min_y), t_img)
                        w_scaled = comb
                        base_y = base_y - min_y
                return self._finalize_word_image(w_scaled, base_y, ink_rgb=target_ink, bold=bold)

        # Page-scale factor (relative to standard ~80px target cap size) for layout kerning/arcs/bridges
        scale_factor = target_cap_height / 80.0

        # Choose a dominant 'r' variant for this word or sample naturally
        word_r_choice = random.choice(self.r_variants)

        char_items = []
        max_above = 0
        max_below = 0

        prev_ch = None
        for ch in word:
            is_repeated = (ch == prev_ch)
            g_img, base_desc, base_high = self.get_char_glyph(ch, r_choice=word_r_choice, is_repeated=is_repeated)
            prev_ch = ch
            if g_img is None:
                continue

            gw, gh, desc_ratio, high_ratio = self._scale_and_metrics_for_char(
                ch, g_img, target_cap_height, base_desc, base_high
            )
            scaled_g = g_img.resize((gw, gh), Image.LANCZOS)

            # Human micro-jitter + progressive hand fatigue slant
            total_rot = fatigue_slant
            if jitter:
                total_rot += random.uniform(-0.35, 0.35)

            if abs(total_rot) > 0.08:
                scaled_g = scaled_g.rotate(total_rot, resample=Image.BICUBIC, expand=True)
                gw, gh = scaled_g.size

            descender_px = int(gh * desc_ratio)
            high_px = int(target_cap_height * high_ratio)

            above_baseline = gh - descender_px + high_px
            below_baseline = descender_px

            char_items.append({
                "img": scaled_g,
                "w": gw,
                "h": gh,
                "above": above_baseline,
                "below": below_baseline,
                "ch": ch
            })

            max_above = max(max_above, above_baseline)
            max_below = max(max_below, below_baseline)

        if not char_items:
            return None

        base_ref_y = max_above + 4

        # Assemble characters with realistic handwriting kerning, word-level micro-arc, and line slope
        word_arc = random.uniform(-1.5, 1.5) * scale_factor if (jitter and len(char_items) >= 4) else 0.0
        word_drift = random.uniform(-0.8, 0.8) * scale_factor if (jitter and len(char_items) >= 3) else 0.0
        est_span = max(1.0, sum(it["w"] for it in char_items) - 3.0 * scale_factor * len(char_items))

        curr_x = 0
        placements = []
        for i, item in enumerate(char_items):
            kern = int(random.uniform(-1.5, 1.5))
            if i > 0:
                prev_c = char_items[i - 1]["ch"]
                if prev_c in [".", ",", ":", ";", "!"]:
                    kern += int(8 * scale_factor)
                elif prev_c in ["\"", "'", "•"]:
                    kern += int(4 * scale_factor)
                elif prev_c in ["f", "t", "r"]:
                    kern -= int(2 * scale_factor)
                elif (prev_c.lower(), item["ch"].lower()) in COMMON_LIGATURE_PAIRS:
                    # Organic cursive ligature connection: kiss adjacent letter strokes
                    kern -= int(3.0 * scale_factor)

            char_x = max(0, curr_x + kern)
            t_word = min(1.0, char_x / est_span)
            arc_dy = (4.0 * word_arc * t_word * (1.0 - t_word)) + (word_drift * t_word)
            bj = random.uniform(-0.65, 0.65) if jitter else 0.0
            slope_dy = line_slope * char_x
            char_y = int(base_ref_y - item["above"] + slope_dy + arc_dy + bj)

            placements.append((item["img"], char_x, char_y, item["ch"]))
            # Natural stroke overlap (capped on narrow punctuation like ',', '.', 'i' so they never collide)
            overlap = min(int(round(3.0 * (target_cap_height / 80.0))), max(0, int(round(item["w"] * 0.16))))
            curr_x = char_x + item["w"] - overlap

        all_min_y = min(cy for _, _, cy, _ in placements)
        all_max_y = max(cy + img.height for img, _, cy, _ in placements)

        y_pad = max(4, 4 - all_min_y)
        total_w = curr_x + 8
        total_h = (all_max_y - all_min_y) + y_pad + 8

        # Draw natural ballpoint cursive bridges for adjacent ligature pairs underneath the glyphs
        word_img = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
        bridge_arr = np.zeros((total_h, total_w, 4), dtype=np.uint8)
        for i in range(1, len(placements)):
            prev_img, px1, py1, prev_ch = placements[i - 1]
            curr_img, px2, py2, curr_ch = placements[i]
            if not (prev_ch.islower() and curr_ch.islower()):
                continue
            if (prev_ch, curr_ch) not in COMMON_LIGATURE_PAIRS:
                continue

            p_arr = np.array(prev_img)
            c_arr = np.array(curr_img)
            # Lower-body y zone (tracking local baseline slope cleanly)
            local_base_y = (base_ref_y + y_pad) + int(line_slope * px2)
            y_band_min = int(local_base_y - target_cap_height * 0.48)
            y_band_max = int(local_base_y + target_cap_height * 0.08)

            # Exit pixel from rightmost 28% of prev glyph in lower body
            p_cols = max(1, int(prev_img.width * 0.28))
            p_ink = np.argwhere(p_arr[:, prev_img.width - p_cols:, 3] > 70)
            p_valid = []
            for ry, rx in p_ink:
                abs_y = py1 + y_pad + ry
                if y_band_min <= abs_y <= y_band_max:
                    p_valid.append((px1 + (prev_img.width - p_cols) + rx, abs_y))

            # Entry pixel from leftmost 28% of curr glyph in lower body
            c_cols = max(1, int(curr_img.width * 0.28))
            c_ink = np.argwhere(c_arr[:, :c_cols, 3] > 70)
            c_valid = []
            for ry, rx in c_ink:
                abs_y = py2 + y_pad + ry
                if y_band_min <= abs_y <= y_band_max:
                    c_valid.append((px2 + rx, abs_y))

            if not p_valid or not c_valid:
                continue

            exit_pt = max(p_valid, key=lambda pt: pt[0])
            entry_pt = min(c_valid, key=lambda pt: pt[0])
            dx = entry_pt[0] - exit_pt[0]
            dy = abs(entry_pt[1] - exit_pt[1])

            if 1 <= dx <= int(18 * scale_factor) and dy <= int(16 * scale_factor):
                ink_pixels = p_arr[p_arr[:, :, 3] > 100][:, :3]
                if len(ink_pixels) > 0:
                    med_rgb = tuple(int(v) for v in np.median(ink_pixels, axis=0))
                else:
                    med_rgb = (32, 75, 215)

                mid_x = 0.5 * (exit_pt[0] + entry_pt[0])
                mid_y = 0.5 * (exit_pt[1] + entry_pt[1]) + (1.6 * scale_factor)
                steps = max(6, int(dx))
                b_thick = max(1, int(round(1.9 * scale_factor)))
                prev_bp = exit_pt
                for s_i in range(1, steps + 1):
                    t = s_i / float(steps)
                    bx = int(round(((1 - t) ** 2) * exit_pt[0] + 2 * (1 - t) * t * mid_x + (t ** 2) * entry_pt[0]))
                    by = int(round(((1 - t) ** 2) * exit_pt[1] + 2 * (1 - t) * t * mid_y + (t ** 2) * entry_pt[1]))
                    b_alpha = int(round(150 - 30 * math.sin(t * math.pi)))
                    cv2.line(bridge_arr, prev_bp, (bx, by), (*med_rgb, b_alpha), b_thick, cv2.LINE_AA)
                    prev_bp = (bx, by)

        bridge_img = Image.fromarray(bridge_arr, mode="RGBA")
        word_img = Image.alpha_composite(word_img, bridge_img)
        for g_img, cx, cy, _ in placements:
            word_img.paste(g_img, (cx, cy + y_pad), g_img)

        # Baseline position at the word's initial X coordinate (char_x = 0)
        baseline_y = base_ref_y + y_pad
        return self._finalize_word_image(word_img, baseline_y, ink_rgb=target_ink, bold=bold)


class TemplateProfile:
    """Represents a notebook page template with detected 2D ruled line curves and margins."""
    def __init__(self, path: Path, side: str, line_curves: list, left_margin: int, right_margin: int, line_spacing: int):
        self.path = path
        self.side = side
        self.line_curves = line_curves  # list of (full_xs, full_ys) numpy arrays for each ruled line
        self.num_lines = len(line_curves)
        self.ruled_lines = [int(ys[len(ys) // 2]) for _, ys in line_curves]  # center baseline for backward-compat
        self.left_margin = left_margin
        self.right_margin = right_margin
        self.line_spacing = line_spacing
        # Proportion: capital letter height is ~55% of line spacing
        self.target_cap_h = int(line_spacing * 0.55)

    def get_line_y(self, line_idx: int, x: int) -> int:
        idx = min(max(0, line_idx), self.num_lines - 1)
        xs, ys = self.line_curves[idx]
        return int(np.interp(x, xs, ys))

    def get_line_slope(self, line_idx: int, x: int) -> float:
        idx = min(max(0, line_idx), self.num_lines - 1)
        xs, ys = self.line_curves[idx]
        y1 = np.interp(x - 50, xs, ys)
        y2 = np.interp(x + 50, xs, ys)
        return float((y2 - y1) / 100.0)


def analyze_template_profile(template_path: Path, page_side: str = "left") -> TemplateProfile:
    """
    Analyzes template photo to accurately track 2D horizontal lines and margins across columns,
    intelligently ignoring the printed top header ('Date: ...') and completely clearing spiral wire bindings.
    """
    img_bgr = cv2.imread(str(template_path))
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Auto-detect real spiral wire coils, punched holes & desk borders from image pixels
    # so writing margins stay strictly inside clean ruled paper regardless of filename.
    left_m, right_m, effective_side = _detect_writable_x_bounds(img_bgr, page_side)

    xc = int(w * 0.50)
    strip_c = np.mean(gray[:, xc - 25:xc + 25], axis=1)

    expected_spacing = max(40, int(h / 32))
    min_dist = max(30, int(expected_spacing * 0.75))

    peaks, _ = find_peaks(-strip_c, distance=min_dist, prominence=1.2)
    # Strictly exclude top header (top 12.5%) and bottom 5%
    valid_c = [int(y) for y in peaks if int(h * 0.125) <= y <= int(h * 0.94)]

    if len(valid_c) >= 5:
        spacing = int(np.median(np.diff(valid_c)))
        # Drop header line if abnormally spaced
        if len(valid_c) > 2 and (valid_c[1] - valid_c[0]) > 1.35 * spacing:
            valid_c = valid_c[1:]
    else:
        spacing = int(h / 30)
        valid_c = list(range(int(h * 0.14), int(h * 0.92), spacing))

    # Track 2D line curves across the writable width from center outwards
    sample_xs = list(range(left_m, right_m + 1, 250))
    line_curves = []

    for line_idx in range(len(valid_c)):
        y_curr = valid_c[line_idx]

        # Walk left from center
        left_xs = [x for x in sample_xs if x <= xc][::-1]
        left_ys = []
        y_walk = y_curr
        for x in left_xs:
            window = gray[max(0, y_walk - 25):min(h, y_walk + 25), max(0, x - 15):min(w, x + 15)]
            y_local = np.argmin(np.mean(window, axis=1)) - 25
            y_walk += y_local
            left_ys.append(y_walk)

        # Walk right from center
        right_xs = [x for x in sample_xs if x > xc]
        right_ys = []
        y_walk = y_curr
        for x in right_xs:
            window = gray[max(0, y_walk - 25):min(h, y_walk + 25), max(0, x - 15):min(w, x + 15)]
            y_local = np.argmin(np.mean(window, axis=1)) - 25
            y_walk += y_local
            right_ys.append(y_walk)

        full_xs = np.array(left_xs[::-1] + right_xs)
        full_ys = np.array(left_ys[::-1] + right_ys)
        line_curves.append((full_xs, full_ys))

    return TemplateProfile(
        path=template_path,
        side=effective_side,
        line_curves=line_curves,
        left_margin=left_m,
        right_margin=right_m,
        line_spacing=spacing
    )


def detect_prewritten_lines(template_path: Path, prof: TemplateProfile, max_check: int = 10) -> int:
    """
    Scans the top ruled lines of a notebook page photo to detect pre-written handwriting
    (such as Subject title, Name, Class, Enrollment).
    Returns the index of the first empty line where new content should begin.
    """
    img_bgr = cv2.imread(str(template_path))
    if img_bgr is None:
        return 0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # Sample background brightness on lower clean paper
    clean_sample = gray[int(h * 0.65):int(h * 0.85), prof.left_margin:prof.right_margin]
    paper_median = float(np.median(clean_sample))

    occupied_count = 0
    check_limit = min(max_check, len(prof.ruled_lines))
    for idx in range(check_limit):
        y_line = prof.ruled_lines[idx]
        y_top = max(0, y_line - prof.line_spacing + 4)
        y_bot = min(h, y_line + 4)
        strip = gray[y_top:y_bot, prof.left_margin:prof.right_margin]
        # Dark ink pixels significantly darker than background paper
        ink_pixels = np.sum(strip < (paper_median - 28))
        if ink_pixels > 450:
            occupied_count = idx + 1

    return occupied_count


def discover_templates(templates_dir: Path) -> tuple:
    """Discovers left and right template photos in data/blank_templates/."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_files = [p for p in templates_dir.glob("*") if p.suffix.lower() in valid_exts]

    left_pages = sorted([p for p in all_files if "left" in p.name.lower()])
    right_pages = sorted([p for p in all_files if "right" in p.name.lower()])

    if not left_pages and not right_pages:
        if all_files:
            left_pages = [all_files[0]]
            right_pages = [all_files[1 % len(all_files)]]
        else:
            raise FileNotFoundError(f"No notebook templates found in {templates_dir}")

    if not left_pages:
        left_pages = right_pages
    if not right_pages:
        right_pages = left_pages

    return left_pages, right_pages


def _split_words_with_bold(line: str, force_bold: bool = False) -> list:
    """
    Splits a line into [(clean_word, is_bold), ...] while cleanly resolving multi-word **bold** spans.
    """
    out = []
    in_bold = False
    for raw_tok in line.split(" "):
        if not raw_tok:
            continue
        if "**" not in raw_tok:
            clean = raw_tok.strip()
            if clean:
                out.append((clean, bool(force_bold or in_bold)))
            continue

        parts = raw_tok.split("**")
        state = in_bold
        rebuilt = []
        tok_bold = False
        for k, seg in enumerate(parts):
            if seg:
                rebuilt.append(seg)
                if state:
                    tok_bold = True
            if k < len(parts) - 1:
                state = not state
        in_bold = state
        clean = "".join(rebuilt).strip()
        if clean:
            out.append((clean, bool(force_bold or tok_bold)))
    return out


_PREVIEW_TEMPLATE_CACHE: dict = {}


def render_live_preview_strip(
    workspace_dir: Path,
    templates_dir: Path,
    sample_heading: str = "Algorithm Overview",
    sample_body: str = "Time complexity O(n^2) with H_2O & **bold ink** flow.",
    pen_color: str = "original",
    heading_pen_color: str = "",
    cap_scale: float = 1.0,
    word_spacing_scale: float = 1.0,
    ink_opacity: float = 1.0,
    slant_offset: float = 0.0,
    scanner_mode: bool = False,
    r_style: str = "mix",
    engine_mode: str = "glyph",
    ckpt_mode: str = "auto",
) -> Optional[Image.Image]:
    """
    Fast (<150ms) single-strip 2-line preview rendered directly onto the user's real blank template crop.
    Used by Step 3 Render Studio sliders and color pickers for instant feedback.
    """
    ws = Path(workspace_dir).resolve()
    t_dir = Path(templates_dir).resolve()
    try:
        lefts, rights = discover_templates(t_dir)
        t_path = (rights or lefts)[0]
    except Exception:
        return None

    cache_key = str(t_path)
    if cache_key not in _PREVIEW_TEMPLATE_CACHE:
        side = "right" if t_path in (rights or []) else "left"
        prof = analyze_template_profile(t_path, page_side=side)
        base_arr = np.array(Image.open(t_path).convert("RGB"))
        _PREVIEW_TEMPLATE_CACHE[cache_key] = (base_arr, prof)

    base_arr, prof = _PREVIEW_TEMPLATE_CACHE[cache_key]
    if len(prof.ruled_lines) < 4:
        return None

    line_idx = min(3, max(1, len(prof.ruled_lines) // 4))
    y_top = max(0, prof.get_line_y(line_idx, prof.left_margin) - int(prof.line_spacing * 1.15))
    y_bot = min(base_arr.shape[0], prof.get_line_y(min(prof.num_lines - 1, line_idx + 1), prof.left_margin) + int(prof.line_spacing * 0.75))
    x_l = max(0, prof.left_margin - 40)
    x_r = min(base_arr.shape[1], prof.right_margin + 40)
    strip = base_arr[y_top:y_bot, x_l:x_r].copy()

    if scanner_mode:
        strip = apply_scanner_clean_mode(strip)

    diff_synth = None
    if engine_mode == "diffusion":
        try:
            from diffusionpen_infer import DiffusionPenWordSynthesizer
            ok, _ = DiffusionPenWordSynthesizer.probe(ws, ckpt_mode=ckpt_mode)
            if ok:
                diff_synth = DiffusionPenWordSynthesizer(ws, ckpt_mode=ckpt_mode)
        except Exception:
            diff_synth = None

    engine = AuthenticHandwritingEngine(
        glyph_base_dir=ws / "data" / "user_glyphs",
        r_mode=r_style,
        pen_color=pen_color,
        heading_pen_color=heading_pen_color,
        diffusion_synth=diff_synth,
    )
    if (len(engine.upper_glyphs) + len(engine.lower_glyphs) + len(engine.digit_glyphs)) == 0:
        return Image.fromarray(strip)

    cap_h = max(18, int(round(prof.target_cap_h * max(0.65, min(1.45, cap_scale)))))
    rows = [
        (0, sample_heading, engine.active_heading_rgb, True),
        (1, sample_body, engine.active_ink_rgb, False),
    ]
    for r_off, text_line, ink_rgb, is_hdr in rows:
        cur_li = min(prof.num_lines - 1, line_idx + r_off)
        cx = 40
        hx1 = None
        hx2 = 0
        for w_tok, is_b in _split_words_with_bold(text_line, force_bold=is_hdr):
            abs_x = x_l + cx
            if abs_x > x_r - 120:
                break
            slope = prof.get_line_slope(cur_li, abs_x)
            res = engine.render_word(
                w_tok,
                target_cap_height=cap_h,
                line_slope=slope,
                jitter=False,
                fatigue_slant=float(slant_offset),
                ink_rgb=ink_rgb,
                bold=is_b,
            )
            if res is None:
                continue
            w_im, w_base = res
            ly = prof.get_line_y(cur_li, abs_x) - y_top
            blend_ink_onto_page(strip, w_im, cx, int(ly - w_base), ink_opacity=ink_opacity)
            if hx1 is None:
                hx1 = cx
            hx2 = cx + w_im.width
            char_w = max(9, w_im.width // max(1, len(w_tok)))
            cx += w_im.width + int(char_w * 1.25 * max(0.65, min(1.55, word_spacing_scale)))
        if is_hdr and hx1 is not None and hx2 > hx1 + 10:
            uy = prof.get_line_y(line_idx, x_l + hx1) - y_top + int(prof.line_spacing * 0.16)
            draw_handwritten_underline(strip, hx1, hx2, uy, slope=prof.get_line_slope(line_idx, x_l + hx1), ink_rgb=ink_rgb)

    return Image.fromarray(strip)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Authentic Personal Handwriting Page Renderer (Dual-Page Notebook)"
    )
    parser.add_argument("--pdf", "--input", "--file", dest="input_file", type=str, default=None,
                        help="Input PDF or text document (auto-detects assig.txt if omitted)")
    parser.add_argument("--templates_dir", type=str, default="data/blank_templates",
                        help="Directory with blank notebook page photos")
    parser.add_argument("--output", type=str, default="output_pages/final_handwritten.pdf",
                        help="Path for compiled multi-page handwritten PDF")
    parser.add_argument("--r_style", type=str, default="mix", choices=["mix", "print", "hook", "cursive"],
                        help="Lowercase 'r' variation preference (mix, print, hook, cursive)")
    parser.add_argument("--date", type=str, default=None,
                        help="Handwritten date string to auto-fill onto notebook Date header (default: None/omitted)")
    parser.add_argument("--cover_template", type=str, default=None,
                        help="Optional photo for Page 1 with physically pre-written subject heading, name, etc.")
    parser.add_argument("--start_line_p1", type=int, default=None,
                        help="0-indexed line number to start writing on Page 1 (e.g. 4 to start on line 4)")
    parser.add_argument("--page_numbers", action="store_true",
                        help="Enable handwritten corner page numbering ('Page 1', 'Page 2', ...; default: disabled)")
    parser.add_argument("--no_page_numbers", action="store_true",
                        help="Legacy flag to explicitly disable corner page numbering (already off by default)")
    parser.add_argument("--no_optics", action="store_true",
                        help="Disable mobile camera lens vignette and spiral contact ambient shadow")
    parser.add_argument("--no_fatigue", action="store_true",
                        help="Disable natural handwriting fatigue progression across pages")
    parser.add_argument("--no_correction", action="store_true",
                        help="Disable authentic human neat strike-through correction")
    parser.add_argument("--clean_printed_date", action="store_true",
                        help="Cleanly remove factory-printed 'Date ____' text from blank notebook headers")
    parser.add_argument("--pen_color", type=str, default="original",
                        help="Body ink color preset (original, blue, navy, gel_blue, black, red, green, purple) or #RRGGBB hex")
    parser.add_argument("--heading_pen_color", type=str, default="",
                        help="Optional separate heading ink color preset or #RRGGBB (blank = match body --pen_color)")
    parser.add_argument("--engine", type=str, default="glyph", choices=["glyph", "diffusion", "auto"],
                        help="Word synthesis engine: glyph (Option A fast), diffusion (Option B DiffusionPen), or auto")
    parser.add_argument("--ckpt_mode", type=str, default="auto", choices=["auto", "iam", "finetuned"],
                        help="Option B checkpoint policy: auto (verified legible), iam (base IAM + 5-shot style), or finetuned")
    parser.add_argument("--cap_scale", type=float, default=1.0,
                        help="Multiplier for letter cap height (default: 1.0, range ~0.75-1.35)")
    parser.add_argument("--word_spacing_scale", type=float, default=1.0,
                        help="Multiplier for horizontal gap between words (default: 1.0)")
    parser.add_argument("--ink_opacity", type=float, default=1.0,
                        help="Ink darkness/opacity multiplier (default: 1.0, range ~0.65-1.30)")
    parser.add_argument("--slant_offset", type=float, default=0.0,
                        help="Additional handwriting tilt offset in degrees (default: 0.0)")
    parser.add_argument("--scanner_mode", action="store_true",
                        help="Flat white scanned-PDF mode: normalizes shadows cleanly and disables vignette")
    parser.add_argument("--diagram_mode", type=str, default="auto", choices=["auto", "force", "off"],
                        help="Graphs/Trees/Tables recognition: auto (detect if present), force (deep PDF/text scan), off (text only)")
    parser.add_argument("--preview_line", type=str, default="",
                        help="Render a fast 1-strip preview image and save to --preview_out")
    parser.add_argument("--preview_out", type=str, default="",
                        help="Output image path for --preview_line mode")
    parser.add_argument("--page_sequence", type=str, default="auto_rl",
                        help="Template pagination order: auto_rl (Right->Left loop), auto_lr (Left->Right loop), or comma-separated filenames")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.preview_line:
        prev_img = render_live_preview_strip(
            workspace_dir=SCRIPT_DIR,
            templates_dir=(SCRIPT_DIR / args.templates_dir).resolve(),
            sample_body=args.preview_line,
            pen_color=args.pen_color,
            heading_pen_color=args.heading_pen_color,
            cap_scale=args.cap_scale,
            word_spacing_scale=args.word_spacing_scale,
            ink_opacity=args.ink_opacity,
            slant_offset=args.slant_offset,
            scanner_mode=args.scanner_mode,
            r_style=args.r_style,
            engine_mode=args.engine,
            ckpt_mode=args.ckpt_mode,
        )
        out_p = Path(args.preview_out or (OUTPUT_DIR / "live_preview_strip.png"))
        if not out_p.is_absolute():
            out_p = (SCRIPT_DIR / out_p).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if prev_img is not None:
            prev_img.save(str(out_p))
            print(f"[Preview] Saved live strip preview: {out_p}")
        return

    # 1. Locate and validate input document
    input_path = find_input_document(args.input_file)
    templates_dir = (SCRIPT_DIR / args.templates_dir).resolve()
    output_path = (SCRIPT_DIR / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    left_templates, right_templates = discover_templates(templates_dir)

    # Resolve optional custom page sequence (if comma-separated filenames specified)
    seq_arg = (args.page_sequence or "auto_rl").strip()
    custom_seq = []
    if seq_arg not in ("auto_rl", "auto_lr"):
        for fname in seq_arg.split(","):
            fn = fname.strip()
            if not fn:
                continue
            cand = templates_dir / fn
            if not cand.exists():
                cand = Path(fn)
            if cand.exists():
                custom_seq.append(cand)
        if not custom_seq:
            print(f"[Notice] Custom --page_sequence files not found; falling back to auto_rl.")
            seq_arg = "auto_rl"

    # Discover cover template if specified or present in templates_dir
    cover_template = None
    if args.cover_template:
        cp = Path(args.cover_template)
        if not cp.is_absolute():
            cp = (SCRIPT_DIR / cp).resolve()
        if cp.exists():
            cover_template = cp
        else:
            print(f"[Notice] Specified cover template '{args.cover_template}' not found.")
    else:
        # Auto-detect any cover template in templates_dir
        covers = [p for p in templates_dir.glob("*") if any(k in p.name.lower() for k in ["cover", "p1_", "page1", "first_page"])]
        if covers:
            cover_template = covers[0]

    date_display = f"'{args.date}' (Auto-filled on printed Date line)" if args.date else "None (Omitted)"
    cover_display = f"{cover_template.name}" if cover_template else "Standard Blank Template (Line 1)"

    print("\n" + "=" * 70)
    print(" Authentic Handwriting Page Renderer (Dual-Page Spiral Notebook)")
    print("=" * 70)
    print(f"Input Document   : {input_path.name}")
    print(f"Left Templates   : {[p.name for p in left_templates]}")
    print(f"Right Templates  : {[p.name for p in right_templates]}")
    print(f"Cover Page (P1)  : {cover_display}")
    print(f"Lowercase 'r'    : {args.r_style.upper()} (Auto-varies when variants exist)")
    print(f"Synth Engine     : {args.engine.upper()}")
    print(f"Pen Ink Color    : {args.pen_color}" + (f" | Headings: {args.heading_pen_color}" if args.heading_pen_color else " (Single Ink)"))
    print(f"Fine Tuning      : Size={args.cap_scale:.2f}x | Spacing={args.word_spacing_scale:.2f}x | Opacity={args.ink_opacity:.2f} | Slant={args.slant_offset:+.1f}°")
    print(f"Paper Finish     : {'Scanner Clean White Mode' if args.scanner_mode else ('Natural Paper (No Optics)' if args.no_optics else 'Mobile Photo Optics')}")
    print(f"Graphs & Tables  : {args.diagram_mode.upper()}")
    print(f"Page Sequence    : {seq_arg}")
    print(f"Date Header      : {date_display}")
    corner_numbers_enabled = args.page_numbers and not args.no_page_numbers
    print(f"Corner Numbers   : {'Enabled (Page 1, Page 2, ...)' if corner_numbers_enabled else 'Disabled (Omitted)'}")
    print(f"Mobile Optics    : {'Disabled (Scanner mode)' if args.scanner_mode else ('Disabled' if args.no_optics else 'Enabled (Lens Vignette + Spiral Ambient Shadow)')}")
    print(f"Hand Fatigue     : {'Disabled' if args.no_fatigue else 'Enabled (Progressive Slant & Space Relaxation)'}")
    print(f"Human Correction : {'Disabled' if args.no_correction else 'Enabled (Authentic Ballpoint Strike-Through)'}")
    print(f"Printed Date     : {'Cleaned / Removed' if args.clean_printed_date else 'Preserved on Paper'}")
    print(f"Output PDF       : {output_path}")
    print("=" * 70 + "\n")

    # 2. Extract structured items (text lines + inline tables/diagrams/graphs/trees)
    doc_items = extract_document_items(input_path, diagram_mode=args.diagram_mode)
    if not doc_items:
        print("[Error] No readable content found in document.")
        return
    num_text = sum(1 for it in doc_items if it["type"] == "text")
    num_diag = sum(1 for it in doc_items if it["type"] == "diagram")
    print(f"[1/4] Extracted {num_text} text lines and {num_diag} inline diagram/table block(s).")

    # 3. Analyze templates
    print("[2/4] Detecting horizontal ruled lines and margins on notebook templates...")
    template_profiles = {}
    for p in left_templates:
        prof = analyze_template_profile(p, page_side="left")
        template_profiles[(p, "left")] = prof
        print(f"  - (LEFT)  {p.name}: {len(prof.ruled_lines)} lines | Spacing: {prof.line_spacing}px | Margins: [{prof.left_margin}..{prof.right_margin}] ({prof.side})")
    for p in right_templates:
        prof = analyze_template_profile(p, page_side="right")
        template_profiles[(p, "right")] = prof
        print(f"  - (RIGHT) {p.name}: {len(prof.ruled_lines)} lines | Spacing: {prof.line_spacing}px | Margins: [{prof.left_margin}..{prof.right_margin}] ({prof.side})")
    for p in custom_seq:
        s_side = "right" if "right" in p.name.lower() else "left"
        if (p, s_side) not in template_profiles:
            prof = analyze_template_profile(p, page_side=s_side)
            template_profiles[(p, s_side)] = prof
            print(f"  - (CUSTOM {s_side.upper()}) {p.name}: {len(prof.ruled_lines)} lines | Spacing: {prof.line_spacing}px")

    cover_prof = None
    start_line_p1 = 0
    if cover_template:
        print(f"[Cover Page] Initializing custom Page 1 template: {cover_template.name}")
        cover_prof = analyze_template_profile(cover_template, page_side="left")
        template_profiles[(cover_template, "cover")] = cover_prof
        if args.start_line_p1 is not None:
            start_line_p1 = max(0, args.start_line_p1)
        else:
            detected = detect_prewritten_lines(cover_template, cover_prof)
            start_line_p1 = max(4, detected) if detected > 0 else 4
        print(f"[Cover Page] Pre-written header detected. Writing starts on Line {start_line_p1 + 1} (line index {start_line_p1}).")

    # 4. Initialize Handwriting Engine (Option A Glyphs + Optional Option B DiffusionPen)
    diff_synth = None
    if args.engine in ("diffusion", "auto"):
        try:
            from diffusionpen_infer import DiffusionPenWordSynthesizer
            ok_dp, dp_msg = DiffusionPenWordSynthesizer.probe(SCRIPT_DIR, ckpt_mode=args.ckpt_mode)
            if ok_dp:
                diff_synth = DiffusionPenWordSynthesizer(SCRIPT_DIR, ckpt_mode=args.ckpt_mode)
                print(f"[Option B] DiffusionPen neural engine active: {dp_msg} (mode={args.ckpt_mode})")
            else:
                print(f"[Notice] DiffusionPen weights not ready ({dp_msg}); falling back to Option A glyphs.")
        except Exception as exc:
            print(f"[Notice] Could not initialize DiffusionPen ({exc}); falling back to Option A glyphs.")

    engine = AuthenticHandwritingEngine(
        glyph_base_dir=GLYPH_DIR,
        r_mode=args.r_style,
        pen_color=args.pen_color,
        heading_pen_color=args.heading_pen_color,
        diffusion_synth=diff_synth,
    )
    if (len(engine.upper_glyphs) + len(engine.lower_glyphs) + len(engine.digit_glyphs)) == 0:
        print("\n[Error] No personal handwriting glyphs found in data/user_glyphs/!")
        print("Before rendering, set up your handwriting library:")
        print("  1. Generate calibration sheet : python setup_glyphs.py --create_sheet")
        print("  2. Fill & photo it, then run  : python setup_glyphs.py --extract <photo_path>")
        print("See README.md for the full step-by-step setup and training guide.")
        sys.exit(1)

    # 5. Dual-Page Writing Loop (Supports Right->Left loop, Left->Right loop, or custom sequence)
    print("\n[3/4] Writing document onto notebook pages...")
    rendered_pages = []
    left_idx = 0
    right_idx = 0
    seq_idx = 0

    # Calibrated coordinates for printed Date header across template photos
    date_coords = {
        "left_page.jpg": (920, 558, 38),
        "left_page2.jpg": (780, 525, 48),
        "right_page.jpg": (1270, 615, 55),
        "right_page2.jpg": (1420, 485, 44),
    }

    def switch_page(side: str = None):
        nonlocal left_idx, right_idx, seq_idx
        page_num = len(rendered_pages) + 1

        if page_num == 1 and cover_template:
            t_path = cover_template
            prof = cover_prof
            actual_side = prof.side
        elif custom_seq:
            t_path = custom_seq[seq_idx % len(custom_seq)]
            seq_idx += 1
            s_side = "right" if "right" in t_path.name.lower() else "left"
            prof = template_profiles[(t_path, s_side)]
            actual_side = prof.side
        else:
            if side is None:
                req_side = "right" if (seq_arg == "auto_rl" and seq_idx % 2 == 0) or (seq_arg == "auto_lr" and seq_idx % 2 == 1) else "left"
            else:
                req_side = side
            seq_idx += 1
            if req_side == "left":
                t_path = left_templates[left_idx % len(left_templates)]
                left_idx += 1
            else:
                t_path = right_templates[right_idx % len(right_templates)]
                right_idx += 1
            prof = template_profiles[(t_path, req_side)]
            actual_side = prof.side

        page_arr = np.array(Image.open(t_path).convert("RGB"))
        print(f"\n  >>> [Page {page_num}] Switched to {actual_side.upper()} Notebook Page ({t_path.name})")

        # Optionally remove factory-printed 'Date ____' label on blank templates
        if args.clean_printed_date and not (page_num == 1 and cover_template):
            clean_printed_date_label(page_arr, page_side=actual_side)

        # Auto-fill handwritten Date header on printed Date line
        if args.date and t_path.name in date_coords:
            dx, dy, d_cap_h = date_coords[t_path.name]
            jx = dx + random.randint(-4, 4)
            jy = dy + random.randint(-2, 2)
            date_res = engine.render_word(args.date, target_cap_height=d_cap_h)
            if date_res:
                d_img, d_base = date_res
                d_paste_y = int(jy - d_base)
                blend_ink_onto_page(page_arr, d_img, jx, d_paste_y)

        # Handwritten corner page numbering (off by default unless --page_numbers is passed)
        if args.page_numbers and not args.no_page_numbers:
            draw_page_number(page_arr, engine, page_num=page_num, page_side=actual_side, t_name=t_path.name)

        return page_arr, prof, actual_side

    def finalize_page(page_arr: np.ndarray, page_side: str) -> Image.Image:
        if args.scanner_mode:
            page_arr = apply_scanner_clean_mode(page_arr)
        elif not args.no_optics:
            page_arr = apply_photorealistic_optics(page_arr, page_side=page_side)
        return Image.fromarray(page_arr)

    first_side = "left" if seq_arg == "auto_lr" else "right"
    current_page_arr, current_prof, current_side = switch_page(first_side)
    current_line_idx = start_line_p1 if cover_template else 0
    total_words = 0
    correction_done = False
    prev_was_heading = False
    total_est_pages = max(2, (num_text // 10) + num_diag)

    # Lazy import DSA diagram renderer if inline diagrams or Word tables appear
    dsa_mod = None
    if num_diag > 0:
        import importlib
        dsa_mod = importlib.import_module("dsa_diagram_renderer")

    text_line_counter = 0
    for item_idx, item in enumerate(tqdm(doc_items, desc="Writing Document", unit="item")):
        # Handle inline DSA trees, graphs, arrays, or Word tables
        if item["type"] == "diagram":
            if dsa_mod is None:
                continue
            avail_w = int((current_prof.right_margin - current_prof.left_margin) * 0.94)
            diag_img = dsa_mod.render_diagram_from_spec(
                item["kind"],
                item["data"],
                engine=engine,
                max_width=avail_w,
                line_spacing=current_prof.line_spacing,
                target_cap_h=current_prof.target_cap_h,
                pen_color=args.pen_color,
            )
            if diag_img is None:
                continue

            lines_needed = max(2, math.ceil(diag_img.height / float(current_prof.line_spacing)))
            if current_line_idx + lines_needed > current_prof.num_lines and current_line_idx > 0:
                rendered_pages.append(finalize_page(current_page_arr, current_side))
                current_page_arr, current_prof, current_side = switch_page()
                current_line_idx = 0
                avail_w = int((current_prof.right_margin - current_prof.left_margin) * 0.94)
                if diag_img.width > avail_w:
                    diag_img = dsa_mod.render_diagram_from_spec(
                        item["kind"], item["data"], engine=engine, max_width=avail_w,
                        line_spacing=current_prof.line_spacing, target_cap_h=current_prof.target_cap_h,
                        pen_color=args.pen_color,
                    )
                    lines_needed = max(2, math.ceil(diag_img.height / float(current_prof.line_spacing)))

            if current_line_idx > 0 and not prev_was_heading:
                current_line_idx = min(current_prof.num_lines - 1, current_line_idx + 1)

            diag_x = current_prof.left_margin + max(0, (avail_w - diag_img.width) // 3)
            top_line_y = current_prof.get_line_y(current_line_idx, diag_x)
            paste_y = int(top_line_y - current_prof.line_spacing * 0.65)
            blend_ink_onto_page(current_page_arr, diag_img, diag_x, paste_y, ink_opacity=args.ink_opacity)
            current_line_idx += lines_needed
            prev_was_heading = False
            continue

        # Handle fenced code blocks neatly indented with left margin pen guide bar
        if item["type"] == "code":
            code_lines = list(item.get("lines", []))
            if item.get("lang"):
                code_lines = [f"[{item['lang']}]"] + code_lines
            code_cap_h = max(16, int(round(current_prof.target_cap_h * max(0.60, float(args.cap_scale)) * 0.86)))
            char_step = max(10, int(round(code_cap_h * 0.56)))
            bar_col = (*engine.active_heading_rgb, 185)
            for raw_cl in code_lines:
                if current_line_idx >= current_prof.num_lines:
                    rendered_pages.append(finalize_page(current_page_arr, current_side))
                    current_page_arr, current_prof, current_side = switch_page()
                    current_line_idx = 0
                lead_spaces = len(raw_cl) - len(raw_cl.lstrip(" "))
                base_indent = int(current_prof.line_spacing * 0.50)
                line_x0 = current_prof.left_margin + base_indent
                ly0 = current_prof.get_line_y(current_line_idx, line_x0)
                # Subtle handwritten code bracket bar
                bx = max(12, line_x0 - int(code_cap_h * 0.35))
                bar_h = max(12, int(current_prof.line_spacing * 0.85))
                bar_canv = np.zeros((bar_h, 8, 4), dtype=np.uint8)
                cv2.line(bar_canv, (4, 2), (4, bar_h - 3), bar_col, 2, cv2.LINE_AA)
                blend_ink_onto_page(current_page_arr, Image.fromarray(bar_canv, mode="RGBA"), bx, int(ly0 - bar_h * 0.72), ink_opacity=args.ink_opacity)

                cur_cx = line_x0 + lead_spaces * char_step
                for c_tok in raw_cl.strip().split(" "):
                    if not c_tok:
                        continue
                    slope_c = current_prof.get_line_slope(current_line_idx, int(cur_cx))
                    cres = engine.render_word(
                        c_tok,
                        target_cap_height=code_cap_h,
                        line_slope=slope_c,
                        jitter=False,
                        fatigue_slant=float(args.slant_offset),
                        ink_rgb=engine.active_ink_rgb,
                        bold=False,
                        literal_symbols=True,
                    )
                    if cres is None:
                        continue
                    cim, cbase = cres
                    if cur_cx + cim.width > current_prof.right_margin:
                        current_line_idx += 1
                        if current_line_idx >= current_prof.num_lines:
                            rendered_pages.append(finalize_page(current_page_arr, current_side))
                            current_page_arr, current_prof, current_side = switch_page()
                            current_line_idx = 0
                        cur_cx = line_x0 + int(code_cap_h * 0.8)
                        slope_c = current_prof.get_line_slope(current_line_idx, int(cur_cx))
                    ly_tok = current_prof.get_line_y(current_line_idx, int(cur_cx))
                    blend_ink_onto_page(current_page_arr, cim, int(cur_cx), int(ly_tok - cbase), ink_opacity=args.ink_opacity)
                    cur_cx += cim.width + int(char_step * 0.95)
                current_line_idx += 1
            if current_line_idx < current_prof.num_lines:
                current_line_idx += 1
            prev_was_heading = False
            continue

        line = item["text"]
        line_idx = text_line_counter
        text_line_counter += 1

        # Calculate natural page fatigue progression + learned work style + manual slant offset
        page_progress = min(1.0, len(rendered_pages) / float(max(1, total_est_pages - 1)))
        learned_slant = 0.0 if args.no_fatigue else (engine.calibrated_slant * 0.50)
        page_slant = float(args.slant_offset) + learned_slant + (0.0 if args.no_fatigue else (page_progress * 0.70))
        fatigue_spacing_factor = (
            (1.0 if args.no_fatigue else (1.0 + page_progress * 0.045))
            * max(0.55, float(args.word_spacing_scale))
            * engine.calibrated_spacing_mult
        )
        fatigue_wander_scale = 1.0 if args.no_fatigue else (1.0 + page_progress * 0.30)

        # Check if line is a bullet item, numbered step, part label, or section title
        stripped = line.strip()
        is_bullet = stripped.startswith("•") or stripped.startswith("-") or stripped.startswith("*")
        is_letter_item = bool(re.match(r'^[a-z]\.\s+', stripped))
        is_part_label = bool(re.match(r'^\([a-zA-Z]\)\s*$', stripped))
        is_numbered_line = bool(re.match(r'^[1-9]\.\s+[A-Za-z]', stripped))
        has_inline_colon_body = (":" in stripped and not stripped.endswith(":"))
        is_major_heading = (
            (is_numbered_line and len(stripped) < 90 and not has_inline_colon_body)
            or (bool(re.match(r'^\([a-zA-Z]\)\s+[A-Za-z]', stripped)) and len(stripped) < 90)
        )
        is_named_section = stripped in ["Allowed Items", "Disallowed Items", "Tie-Breaker Policy", "Working:", "Examples:"]
        is_main_title = (line_idx == 0 and len(stripped) < 90 and not stripped.endswith("."))
        is_section_title = is_major_heading or is_named_section or bool(item.get("is_heading", False))
        is_numbered_step = is_numbered_line and not is_major_heading
        line_is_heading = (is_section_title or is_main_title or is_part_label)
        line_ink_rgb = engine.active_heading_rgb if line_is_heading else engine.active_ink_rgb

        # 1. Smart Multi-Line Orphan Heading Prevention (Keep with Following Lines):
        remaining_lines = current_prof.num_lines - current_line_idx
        est_chars_per_line = max(28, int((current_prof.right_margin - current_prof.left_margin) / max(20.0, current_prof.target_cap_h * 0.65)))
        est_heading_lines = max(1, math.ceil(len(stripped) / float(est_chars_per_line)))
        min_keep_lines = est_heading_lines + 4
        if (is_section_title or is_part_label) and remaining_lines <= min_keep_lines and current_line_idx > 0:
            rendered_pages.append(finalize_page(current_page_arr, current_side))
            current_page_arr, current_prof, current_side = switch_page()
            current_line_idx = 0

        # Extra spacing before major section headings and part headers (skip if immediately after another heading)
        if (is_section_title or is_part_label) and current_line_idx > 0 and not prev_was_heading:
            current_line_idx += 1

        # Check page overflow before starting new item
        if current_line_idx >= current_prof.num_lines:
            rendered_pages.append(finalize_page(current_page_arr, current_side))
            current_page_arr, current_prof, current_side = switch_page()
            current_line_idx = 0

        # Starting X for this line with Organic Left Margin Drift
        if is_bullet or is_letter_item:
            indent = int(current_prof.line_spacing * 0.45)
        elif is_numbered_step:
            indent = int(current_prof.line_spacing * 0.30)
        elif is_section_title:
            indent = int(current_prof.line_spacing * 0.15)
        else:
            indent = 0

        # Human wrist margin drift down the page (±4-8px wander)
        margin_wander = int((math.sin(current_line_idx * 0.38 + len(rendered_pages) * 1.5) * 7.5 + random.uniform(-2.5, 2.5)) * fatigue_wander_scale)
        current_x = current_prof.left_margin + indent + margin_wander

        # 2. Text Hierarchy: Make explanation text after early title/colon slightly smaller (~82%)
        colon_pos = stripped.find(":")
        has_colon_label = (0 < colon_pos < 48) and (colon_pos < len(stripped) - 1) and (not stripped.isupper()) and (not is_section_title)
        is_after_colon = False

        title_line_spans = {}

        word_tokens = _split_words_with_bold(line, force_bold=line_is_heading)
        for w_idx, (clean_w, is_bold_tok) in enumerate(word_tokens):
            if not clean_w:
                continue

            # Target cap height with user scale + hierarchy sizing + subtle rhythm jitter (±3%)
            scaled_prof_cap = current_prof.target_cap_h * max(0.60, float(args.cap_scale))
            base_word_cap_h = int(scaled_prof_cap * 0.82) if (has_colon_label and is_after_colon) else int(scaled_prof_cap)
            word_cap_h = max(18, int(round(base_word_cap_h * random.uniform(0.968, 1.032))))

            # Calculate local line slope at current_x
            local_slope = current_prof.get_line_slope(current_line_idx, int(current_x))

            # Generalized authentic human slip-up / single-stroke pen correction (once per multi-page document)
            if (
                not args.no_correction
                and not correction_done
                and not line_is_heading
                and ((len(rendered_pages) >= 1 and total_words >= 150) or clean_w.lower() == "cheat,")
                and clean_w.isalpha()
                and 5 <= len(clean_w) <= 8
            ):
                if clean_w.lower() == "cheat,":
                    slip_w = clean_w
                elif clean_w[1] != clean_w[2]:
                    slip_w = clean_w[0] + clean_w[2] + clean_w[1] + clean_w[3:]
                else:
                    slip_w = clean_w[:3]
                slip_res = engine.render_word(slip_w, target_cap_height=word_cap_h, line_slope=local_slope, fatigue_slant=page_slant, ink_rgb=line_ink_rgb)
                if slip_res is not None:
                    s_img, s_base = slip_res
                    if current_x + (s_img.width * 2.2) < current_prof.right_margin:
                        line_y = current_prof.get_line_y(current_line_idx, int(current_x))
                        paste_y = int(line_y - s_base)
                        blend_ink_onto_page(current_page_arr, s_img, int(current_x), paste_y, ink_opacity=args.ink_opacity)
                        strike_y = int(line_y - s_base + s_img.height * 0.58)
                        draw_handwritten_strikethrough(current_page_arr, int(current_x), int(current_x + s_img.width), strike_y, slope=local_slope, ink_rgb=line_ink_rgb)
                        current_x += s_img.width + int(18 * (word_cap_h / 80.0))
                        correction_done = True
                        if clean_w.lower() == "cheat,":
                            continue

            # Render handwritten word with authentic glyphs / DiffusionPen following local line slope
            res = engine.render_word(
                clean_w,
                target_cap_height=word_cap_h,
                line_slope=local_slope,
                fatigue_slant=page_slant,
                ink_rgb=line_ink_rgb,
                bold=is_bold_tok,
            )
            if res is None:
                continue
            w_img, w_base = res
            word_w = w_img.width

            # Smart End-of-Line Margin Squeeze or Line Wrap
            if current_x + word_w > current_prof.right_margin:
                overflow = (current_x + word_w) - current_prof.right_margin
                squeeze_factor = (current_prof.right_margin - current_x) / float(word_w)

                # If word barely overflows (by <= 15%) and is short/medium length, squeeze strictly inside right_margin
                if 0.85 <= squeeze_factor < 1.0 and len(clean_w) <= 8:
                    sq_w = max(2, min(current_prof.right_margin - current_x, int(round(word_w * squeeze_factor))))
                    w_img = w_img.resize((sq_w, w_img.height), Image.LANCZOS)
                    word_w = sq_w
                else:
                    # Wrap cleanly to next line
                    current_line_idx += 1
                    if current_line_idx >= current_prof.num_lines:
                        if is_section_title or is_main_title:
                            for t_lidx, (tx1, tx2) in title_line_spans.items():
                                u_y = current_prof.get_line_y(t_lidx, tx1) + int(current_prof.line_spacing * 0.18)
                                u_slope = current_prof.get_line_slope(t_lidx, tx1)
                                draw_handwritten_underline(current_page_arr, tx1, tx2, u_y, slope=u_slope, ink_rgb=line_ink_rgb)
                            title_line_spans.clear()
                        rendered_pages.append(finalize_page(current_page_arr, current_side))
                        current_page_arr, current_prof, current_side = switch_page()
                        current_line_idx = 0

                    # Wrapped line indent (align under bullet / letter / step content)
                    if is_bullet or is_letter_item:
                        wrap_indent = int(current_prof.line_spacing * 0.70)
                    elif is_numbered_step:
                        wrap_indent = int(current_prof.line_spacing * 0.55)
                    else:
                        wrap_indent = 0
                    wrap_wander = int((math.sin(current_line_idx * 0.38 + len(rendered_pages) * 1.5) * 7.5 + random.uniform(-2.5, 2.5)) * fatigue_wander_scale)
                    current_x = current_prof.left_margin + wrap_indent + wrap_wander + random.randint(-2, 2)

                    # Re-calculate slope and render for wrapped line position
                    local_slope = current_prof.get_line_slope(current_line_idx, int(current_x))
                    res = engine.render_word(
                        clean_w,
                        target_cap_height=word_cap_h,
                        line_slope=local_slope,
                        fatigue_slant=page_slant,
                        ink_rgb=line_ink_rgb,
                        bold=is_bold_tok,
                    )
                    if res is not None:
                        w_img, w_base = res
                        word_w = w_img.width
                        avail_line_w = max(60, current_prof.right_margin - int(current_x))
                        if word_w > avail_line_w:
                            sc_fit = avail_line_w / float(word_w)
                            w_img = w_img.resize((avail_line_w, max(6, int(round(w_img.height * sc_fit)))), Image.LANCZOS)
                            w_base = int(round(w_base * sc_fit))
                            word_w = w_img.width

            # Align word directly onto the notebook ruled line at its exact X position
            line_y = current_prof.get_line_y(current_line_idx, int(current_x))
            v_jitter = random.uniform(-0.5, 0.5)
            paste_y = int(line_y - w_base + v_jitter)

            # Physically blend translucent ink onto notebook paper
            blend_ink_onto_page(current_page_arr, w_img, int(current_x), paste_y, ink_opacity=args.ink_opacity)

            # Track X span per line for freehand underlines
            wx1 = int(current_x)
            wx2 = int(current_x + word_w)
            if current_line_idx not in title_line_spans:
                title_line_spans[current_line_idx] = [wx1, wx2]
            else:
                title_line_spans[current_line_idx][1] = max(title_line_spans[current_line_idx][1], wx2)

            # Advance X with natural, comfortable word spacing (with slight fatigue loosening)
            space_jitter = random.uniform(0.90, 1.25)
            char_w = max(10, word_w // max(1, len(clean_w)))
            space_w = int(char_w * 1.35 * space_jitter * fatigue_spacing_factor)
            current_x += word_w + space_w
            total_words += 1

            # Switch to smaller size for all subsequent words once colon is encountered
            if ":" in clean_w:
                is_after_colon = True

        # Freehand ballpoint underlines under major section headers & main document title
        if is_section_title or is_main_title:
            for t_lidx, (tx1, tx2) in title_line_spans.items():
                u_line_y = current_prof.get_line_y(t_lidx, tx1)
                u_y = u_line_y + int(current_prof.line_spacing * 0.18)
                u_slope = current_prof.get_line_slope(t_lidx, tx1)
                draw_handwritten_underline(current_page_arr, tx1, tx2, u_y, slope=u_slope, ink_rgb=line_ink_rgb)

        # Move to next line for next paragraph/entry
        current_line_idx += 1
        prev_was_heading = (is_section_title or is_part_label or is_main_title)

    # Append final page
    rendered_pages.append(finalize_page(current_page_arr, current_side))

    # 6. Save individual page images and compile multi-page PDF
    print(f"\n[4/4] Compiling {len(rendered_pages)} notebook page(s) into {output_path.name}...")
    out_dir = output_path.parent
    page_prefix = "page" if output_path.stem == "final_handwritten" else f"{output_path.stem}_page"
    for old_png in out_dir.glob(f"{page_prefix}_[0-9][0-9][0-9].png"):
        old_png.unlink(missing_ok=True)
    for i, page_img in enumerate(rendered_pages):
        page_png = out_dir / f"{page_prefix}_{i + 1:03d}.png"
        page_img.save(str(page_png), quality=95)
        print(f"  - Saved Page Image: {page_png.name}")

    first_page = rendered_pages[0]
    rest_pages = rendered_pages[1:] if len(rendered_pages) > 1 else []
    first_page.save(str(output_path), save_all=True, append_images=rest_pages, resolution=300.0)

    print("\n" + "=" * 70)
    print(" Pipeline Completed Successfully!")
    print(f"Total Words Written   : {total_words}")
    print(f"Total Pages Generated : {len(rendered_pages)}")
    print(f"Final Compiled PDF    : {output_path}")
    print(f"Page PNG Outputs      : {out_dir}/{page_prefix}_XXX.png")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
