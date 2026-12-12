#!/usr/bin/env python3
"""
3_render_on_template.py

Authentic Personal Handwriting & Dual-Page Notebook Compositing Pipeline:
- Modularized over engine.image_io, engine.doc_parser, engine.template_analyzer, and engine.page_effects
- Multi-variant personal glyph engine + optional Option B DiffusionPen neural synthesis
- Physical Multiply ink-on-paper blending, freehand underlines, dynamic dates & corner page numbers
- Persistent --preview_daemon JSON-line worker for instant Render Studio slider feedback
"""

from collections import defaultdict
import argparse
import contextlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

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

# Re-export modular engine subsystems for 100% backward compatibility
from engine.image_io import (  # noqa: E402
    PEN_COLOR_PRESETS,
    _harmonize_glyph_ink,
    _sanitize_glyph_rgba,
    load_bgr_image,
    load_rgb_pil,
    parse_pen_color,
    recolor_glyph_rgba,
)
from engine.doc_parser import (  # noqa: E402
    _classify_figure_with_ai,
    _extract_docx_items,
    _extract_edges_if_graph,
    _extract_grid_table_from_clip,
    _extract_pdf_items,
    _load_gui_api_config,
    _merge_figure_rects,
    _normalize_extracted_line,
    _parse_aligned_table_block,
    _parse_text_sequence_to_items,
    _rect_overlap_ratio,
    _replace_unicode_scripts,
    _try_parse_inline_tree_or_array,
    extract_content_lines,
    extract_document_items,
    find_input_document,
)
from engine.template_analyzer import (  # noqa: E402
    MARGIN_OVERRIDES_FILENAME,
    TemplateProfile,
    _detect_red_margin_lines,
    _detect_writable_x_bounds,
    _detect_writable_x_bounds_ex,
    analyze_template_profile,
    classify_template_role,
    clear_template_margin_override,
    compute_dynamic_date_coords,
    compute_dynamic_page_number_coords,
    detect_header_rule_y,
    detect_prewritten_lines,
    discover_templates,
    load_template_margin_overrides,
    save_template_margin_override,
)
from engine.page_effects import (  # noqa: E402
    apply_ballpoint_micro_physics,
    apply_bold_double_stroke,
    apply_elastic_micro_warp,
    apply_pen_pressure_modulation,
    apply_photorealistic_optics,
    apply_scanner_clean_mode,
    apply_slant_shear,
    blend_ink_onto_page,
    clean_printed_date_label,
    draw_handwritten_strikethrough,
    draw_handwritten_underline,
    draw_page_number,
)

# Common cursive ligature pairs for natural stroke flow
COMMON_LIGATURE_PAIRS = {
    ("t", "h"), ("h", "e"), ("i", "n"), ("o", "n"), ("s", "t"),
    ("e", "r"), ("a", "n"), ("c", "h"), ("o", "r"), ("e", "n"),
    ("r", "e"), ("t", "i"), ("a", "l"), ("l", "e"), ("n", "d"),
    ("n", "t"), ("d", "e"), ("v", "e"), ("a", "t"), ("e", "d"),
    ("i", "s"), ("o", "u"), ("a", "r"), ("p", "a"), ("m", "a"),
    ("q", "u"), ("e", "x"), ("o", "f"),
}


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
        self.calibrated_glyph_metrics: dict = {}
        self.ref_cap_h = 80.0
        self.x_height_ratio = 0.66
        self.calibrated_slant = 0.0
        self.calibrated_spacing_mult = 1.0
        self.calibrated_letter_tightness = 1.0
        self.calibrated_baseline_drift = 1.25
        self.calibrated_x_height_ratio: Optional[float] = None
        self.style_profile_pages = 0

        prof_p = self.glyph_base_dir / "style_profile.json"
        if prof_p.exists():
            try:
                sp = json.loads(prof_p.read_text(encoding="utf-8"))
                self.calibrated_slant = float(np.clip(float(sp.get("slant_deg", 0.0)), -5.5, 5.5))
                self.calibrated_spacing_mult = float(np.clip(float(sp.get("word_spacing_mult", 1.0)), 0.82, 1.25))
                self.calibrated_letter_tightness = float(np.clip(float(sp.get("letter_tightness_mult", 1.0)), 0.78, 1.24))
                self.calibrated_baseline_drift = float(np.clip(float(sp.get("baseline_drift_px", 1.25)), 0.5, 2.8))
                if "x_height_ratio" in sp:
                    self.calibrated_x_height_ratio = float(np.clip(float(sp["x_height_ratio"]), 0.56, 0.76))
                self.style_profile_pages = int(sp.get("pages_analyzed", 0))
            except Exception:
                pass

        metrics_p = self.glyph_base_dir / "glyph_metrics.json"
        if metrics_p.exists():
            try:
                gm = json.loads(metrics_p.read_text(encoding="utf-8"))
                if isinstance(gm, dict):
                    self.calibrated_glyph_metrics = gm
            except Exception:
                pass

        self.load_glyphs()

        self.descenders = {
            "g": 0.42,
            "j": 0.48,
            "p": 0.36,
            "q": 0.52,
            "y": 0.42,
            ",": 0.58,
            "/": 0.08,
        }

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
            with Image.open(p) as raw_im:
                im = ImageOps.exif_transpose(raw_im).convert("RGBA")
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
            if self.calibrated_x_height_ratio is not None:
                self.x_height_ratio = float(np.clip(0.65 * self.x_height_ratio + 0.35 * self.calibrated_x_height_ratio, 0.56, 0.78))
        elif self.calibrated_x_height_ratio is not None:
            self.x_height_ratio = self.calibrated_x_height_ratio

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

        last_idx = self.last_used_indices[key]
        if is_repeated:
            choices = [i for i in range(len(glyph_list)) if i != last_idx]
            next_idx = random.choice(choices) if choices else 0
        else:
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
        Combines saved calibration-box baseline position (glyph_metrics.json) with upper-oval
        waist detection on g, j, p, q, y so bodies sit directly on the ruled line while tails drop cleanly.
        """
        key = (ch, id(g_img))
        if key in self._desc_ratio_cache:
            return self._desc_ratio_cache[key]

        cal_desc: Optional[float] = None
        cal_entry = self.calibrated_glyph_metrics.get(f"lower/{ch}")
        if isinstance(cal_entry, dict) and "baseline_ratio" in cal_entry:
            try:
                br = float(cal_entry["baseline_ratio"])
                if 0.36 <= br <= 0.88:
                    cal_desc = float(np.clip(1.0 - br, 0.18, 0.54))
            except Exception:
                cal_desc = None

        if ch not in ("g", "p", "q", "y"):
            res_j = (0.55 * cal_desc + 0.45 * default_desc) if cal_desc is not None else default_desc
            self._desc_ratio_cache[key] = res_j
            return res_j

        alpha = np.asarray(g_img)[:, :, 3]
        h, w = alpha.shape
        if h < 14 or w < 4:
            res_fb = cal_desc if cal_desc is not None else default_desc
            self._desc_ratio_cache[key] = res_fb
            return res_fb

        fg = alpha > 40
        row_has = np.any(fg, axis=1)
        row_spans = np.zeros(h, dtype=np.int32)
        for r in range(h):
            if row_has[r]:
                cols = np.where(fg[r])[0]
                row_spans[r] = int(cols[-1] - cols[0] + 1)

        geom_desc: Optional[float] = None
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
                    geom_desc = 0.65 * raw_desc + 0.35 * default_desc

        if cal_desc is not None and geom_desc is not None:
            res = 0.50 * cal_desc + 0.50 * geom_desc
        elif cal_desc is not None:
            res = 0.60 * cal_desc + 0.40 * default_desc
        elif geom_desc is not None:
            res = geom_desc
        else:
            res = default_desc

        self._desc_ratio_cache[key] = res
        return res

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

        scale_factor = target_cap_height / 80.0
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

            # Smooth 2D elastic micro-warp + organic pen-pressure variation (no identical pixel clones)
            if jitter and ch.isalnum():
                warp_strength = 1.25 if is_repeated else 0.85
                scaled_g = apply_elastic_micro_warp(scaled_g, strength=warp_strength)
                scaled_g = apply_pen_pressure_modulation(scaled_g)

            # True affine slant shear (keeps feet on baseline) + subtle wrist wobble
            shear_angle = float(fatigue_slant) + (random.uniform(-0.95, 0.95) if jitter else 0.0)
            if abs(shear_angle) > 0.18:
                scaled_g = apply_slant_shear(scaled_g, shear_angle)
            if jitter:
                micro_rot = random.uniform(-0.40, 0.40)
                if abs(micro_rot) > 0.12:
                    scaled_g = scaled_g.rotate(micro_rot, resample=Image.BICUBIC, expand=True)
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
                "ch": ch,
            })

            max_above = max(max_above, above_baseline)
            max_below = max(max_below, below_baseline)

        if not char_items:
            return None

        base_ref_y = max_above + 4

        # Organic word-level baseline wave & drift scaled by user's real measured baseline rhythm
        drift_amp = self.calibrated_baseline_drift * scale_factor
        word_arc = random.uniform(-1.1, 1.1) * drift_amp if (jitter and len(char_items) >= 4) else 0.0
        word_drift = random.uniform(-0.65, 0.65) * drift_amp if (jitter and len(char_items) >= 3) else 0.0
        wave_phase = random.uniform(0.0, math.pi)
        est_span = max(1.0, sum(it["w"] for it in char_items) - 3.0 * scale_factor * len(char_items))

        tight_mult = self.calibrated_letter_tightness
        overhang_left = {"T", "V", "W", "Y", "F", "P", "r", "f"}
        tall_letters = {"b", "d", "h", "k", "l"}

        curr_x = 0
        placements = []
        for i, item in enumerate(char_items):
            ch_cur = item["ch"]
            kern = int(round(random.uniform(-1.4, 1.4) * scale_factor)) if jitter else 0
            if i > 0:
                prev_c = char_items[i - 1]["ch"]
                if prev_c in [".", ",", ":", ";", "!", "?"]:
                    kern += int(round(7.5 * scale_factor))
                elif ch_cur in [".", ",", ":", ";", "!", "?"]:
                    kern += int(round(2.0 * scale_factor))
                elif prev_c in ["\"", "'", "•", "("] or ch_cur in [")"]:
                    kern += int(round(4.0 * scale_factor))
                elif prev_c in overhang_left and ch_cur.islower() and ch_cur in "aeoucnsm":
                    kern -= int(round(2.8 * scale_factor))
                elif (prev_c.lower(), ch_cur.lower()) in COMMON_LIGATURE_PAIRS:
                    # Tighter cursive ligature connection modulated by measured tightness
                    kern -= int(round(3.6 * scale_factor / max(0.75, tight_mult)))
                elif ch_cur in tall_letters or prev_c in ("m", "w"):
                    kern += int(round(1.6 * scale_factor * tight_mult))
                else:
                    kern += int(round((tight_mult - 1.0) * 5.0 * scale_factor))

            char_x = max(0, curr_x + kern)
            t_word = min(1.0, char_x / est_span)
            wave_dy = (math.sin(t_word * math.pi + wave_phase) - math.sin(wave_phase)) * (0.42 * drift_amp) if (jitter and len(char_items) >= 3) else 0.0
            arc_dy = (4.0 * word_arc * t_word * (1.0 - t_word)) + (word_drift * t_word) + wave_dy
            bj = random.uniform(-0.65, 0.65) if jitter else 0.0
            slope_dy = line_slope * char_x
            char_y = int(base_ref_y - item["above"] + slope_dy + arc_dy + bj)

            placements.append((item["img"], char_x, char_y, ch_cur))
            base_overlap = 3.2 * scale_factor / max(0.78, tight_mult)
            overlap = min(int(round(base_overlap)), max(0, int(round(item["w"] * 0.17))))
            curr_x = char_x + item["w"] - overlap

        all_min_y = min(cy for _, _, cy, _ in placements)
        all_max_y = max(cy + img.height for img, _, cy, _ in placements)

        y_pad = max(4, 4 - all_min_y)
        total_w = curr_x + 8
        total_h = (all_max_y - all_min_y) + y_pad + 8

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
            local_base_y = (base_ref_y + y_pad) + int(line_slope * px2)
            y_band_min = int(local_base_y - target_cap_height * 0.48)
            y_band_max = int(local_base_y + target_cap_height * 0.08)

            p_cols = max(1, int(prev_img.width * 0.28))
            p_ink = np.argwhere(p_arr[:, prev_img.width - p_cols:, 3] > 70)
            p_valid = []
            for ry, rx in p_ink:
                abs_y = py1 + y_pad + ry
                if y_band_min <= abs_y <= y_band_max:
                    p_valid.append((px1 + (prev_img.width - p_cols) + rx, abs_y))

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

        baseline_y = base_ref_y + y_pad
        return self._finalize_word_image(word_img, baseline_y, ink_rgb=target_ink, bold=bold)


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
_PREVIEW_ENGINE_CACHE: dict = {}
_PREVIEW_DIFF_CACHE: dict = {}


def _glyph_dir_signature(glyph_dir: Path) -> Tuple[int, float]:
    """Fast file-count + max-mtime signature so warm preview engines auto-reload if glyphs change."""
    if not glyph_dir.exists():
        return (0, 0.0)
    cnt = 0
    latest = 0.0
    for sub in ("upper", "lower", "digits", "symbols", "words"):
        d = glyph_dir / sub
        if not d.exists():
            continue
        try:
            st_d = d.stat().st_mtime
            if st_d > latest:
                latest = st_d
            for p in d.iterdir():
                cnt += 1
                mt = p.stat().st_mtime
                if mt > latest:
                    latest = mt
        except Exception:
            pass
    for jf in ("style_profile.json", "glyph_metrics.json"):
        jp = glyph_dir / jf
        if jp.exists():
            try:
                latest = max(latest, jp.stat().st_mtime)
            except Exception:
                pass
    return (cnt, round(latest, 3))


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
    Fast (<60ms warm) single-strip 2-line preview rendered directly onto the user's real blank template crop.
    Used by Step 3 Render Studio sliders and color pickers for instant feedback.
    """
    ws = Path(workspace_dir).resolve()
    t_dir = Path(templates_dir).resolve()
    try:
        lefts, rights = discover_templates(t_dir)
        t_path = (rights or lefts)[0]
    except Exception:
        return None

    try:
        t_mtime = round(t_path.stat().st_mtime, 3)
    except Exception:
        t_mtime = 0.0
    ov_p = t_dir / MARGIN_OVERRIDES_FILENAME
    try:
        ov_mtime = round(ov_p.stat().st_mtime, 3) if ov_p.exists() else 0.0
    except Exception:
        ov_mtime = 0.0

    cache_key = (str(t_path), t_mtime, ov_mtime)
    if cache_key not in _PREVIEW_TEMPLATE_CACHE:
        if len(_PREVIEW_TEMPLATE_CACHE) > 8:
            _PREVIEW_TEMPLATE_CACHE.clear()
        side = "right" if t_path in (rights or []) else "left"
        prof = analyze_template_profile(t_path, page_side=side)
        base_arr = np.array(load_rgb_pil(t_path))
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
        dp_key = (str(ws), ckpt_mode)
        if dp_key in _PREVIEW_DIFF_CACHE:
            diff_synth = _PREVIEW_DIFF_CACHE[dp_key]
        else:
            try:
                from diffusionpen_infer import DiffusionPenWordSynthesizer
                ok, _ = DiffusionPenWordSynthesizer.probe(ws, ckpt_mode=ckpt_mode)
                if ok:
                    diff_synth = DiffusionPenWordSynthesizer(ws, ckpt_mode=ckpt_mode)
                    _PREVIEW_DIFF_CACHE[dp_key] = diff_synth
            except Exception:
                diff_synth = None

    g_dir = ws / "data" / "user_glyphs"
    eng_key = (
        str(g_dir),
        _glyph_dir_signature(g_dir),
        r_style,
        pen_color,
        heading_pen_color,
        engine_mode if diff_synth is not None else "glyph",
        ckpt_mode,
    )
    engine = _PREVIEW_ENGINE_CACHE.get(eng_key)
    if engine is None:
        if len(_PREVIEW_ENGINE_CACHE) > 6:
            _PREVIEW_ENGINE_CACHE.clear()
        engine = AuthenticHandwritingEngine(
            glyph_base_dir=g_dir,
            r_mode=r_style,
            pen_color=pen_color,
            heading_pen_color=heading_pen_color,
            diffusion_synth=diff_synth,
        )
        _PREVIEW_ENGINE_CACHE[eng_key] = engine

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


def run_preview_daemon(workspace_dir: Path) -> None:
    """
    Persistent JSON-line stdin/stdout worker keeping templates, glyphs, and optional Option B
    DiffusionPen weights warm in memory across GUI slider updates.
    """
    real_stdout = sys.stdout
    ws = Path(workspace_dir).resolve()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                continue
            if req.get("cmd") in ("quit", "exit", "shutdown"):
                real_stdout.write(json.dumps({"ok": True, "bye": True}) + "\n")
                real_stdout.flush()
                break
            req_id = req.get("id")
            t_dir = Path(req.get("templates_dir") or (ws / "data" / "blank_templates"))
            if not t_dir.is_absolute():
                t_dir = (ws / t_dir).resolve()
            out_p = Path(req.get("preview_out") or (ws / "output_pages" / "_live_preview_strip.png"))
            if not out_p.is_absolute():
                out_p = (ws / out_p).resolve()

            with contextlib.redirect_stdout(io.StringIO()):
                prev_img = render_live_preview_strip(
                    workspace_dir=ws,
                    templates_dir=t_dir,
                    sample_heading=str(req.get("sample_heading") or "Algorithm Overview"),
                    sample_body=str(req.get("preview_line") or "Complexity O(n^2) with H_2O & **bold ink**."),
                    pen_color=str(req.get("pen_color") or "original"),
                    heading_pen_color=str(req.get("heading_pen_color") or ""),
                    cap_scale=float(req.get("cap_scale", 1.0)),
                    word_spacing_scale=float(req.get("word_spacing_scale", 1.0)),
                    ink_opacity=float(req.get("ink_opacity", 1.0)),
                    slant_offset=float(req.get("slant_offset", 0.0)),
                    scanner_mode=bool(req.get("scanner_mode", False)),
                    r_style=str(req.get("r_style") or "mix"),
                    engine_mode=str(req.get("engine") or "glyph"),
                    ckpt_mode=str(req.get("ckpt_mode") or "auto"),
                )
            if prev_img is not None:
                out_p.parent.mkdir(parents=True, exist_ok=True)
                prev_img.save(str(out_p))
                resp = {"id": req_id, "ok": True, "out": str(out_p)}
            else:
                resp = {"id": req_id, "ok": False, "error": "No blank templates available for preview"}
        except Exception as exc:
            resp = {"id": req_id, "ok": False, "error": str(exc)}
        real_stdout.write(json.dumps(resp) + "\n")
        real_stdout.flush()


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
    parser.add_argument("--preview_daemon", action="store_true",
                        help="Run persistent JSON-line stdin/stdout live preview daemon")
    parser.add_argument("--page_sequence", type=str, default="auto_rl",
                        help="Template pagination order: auto_rl (Right->Left loop), auto_lr (Left->Right loop), or comma-separated filenames")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.preview_daemon:
        run_preview_daemon(SCRIPT_DIR)
        return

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
    input_path = find_input_document(args.input_file, workspace_dir=SCRIPT_DIR)
    templates_dir = (SCRIPT_DIR / args.templates_dir).resolve()
    output_path = (SCRIPT_DIR / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    left_templates, right_templates = discover_templates(templates_dir)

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
            print("[Notice] Custom --page_sequence files not found; falling back to auto_rl.")
            seq_arg = "auto_rl"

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
        covers = sorted([
            p for p in templates_dir.glob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            and classify_template_role(p) == "cover"
        ])
        if covers:
            cover_template = covers[0]

    date_display = f"'{args.date}' (Dynamic header placement)" if args.date else "None (Omitted)"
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

    # 2. Extract structured items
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
        ov_tag = " [custom override]" if prof.has_margin_override else ""
        print(f"  - (LEFT)  {p.name}: {len(prof.ruled_lines)} lines | Spacing: {prof.line_spacing}px | Margins: [{prof.left_margin}..{prof.right_margin}] ({prof.side}){ov_tag}")
    for p in right_templates:
        prof = analyze_template_profile(p, page_side="right")
        template_profiles[(p, "right")] = prof
        ov_tag = " [custom override]" if prof.has_margin_override else ""
        print(f"  - (RIGHT) {p.name}: {len(prof.ruled_lines)} lines | Spacing: {prof.line_spacing}px | Margins: [{prof.left_margin}..{prof.right_margin}] ({prof.side}){ov_tag}")
    for p in custom_seq:
        role = classify_template_role(p)
        s_side = "right" if role == "right" else "left"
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
        elif cover_prof.skip_top_lines > 0:
            start_line_p1 = cover_prof.skip_top_lines
        else:
            detected = detect_prewritten_lines(cover_template, cover_prof)
            start_line_p1 = max(4, detected) if detected > 0 else 4
        print(f"[Cover Page] Pre-written header detected. Writing starts on Line {start_line_p1 + 1} (line index {start_line_p1}).")

    # 4. Initialize Handwriting Engine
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

    # 5. Dual-Page Writing Loop
    print("\n[3/4] Writing document onto notebook pages...")
    rendered_pages = []
    left_idx = 0
    right_idx = 0
    seq_idx = 0

    def _initial_line_for_prof(prof: TemplateProfile, is_cover_p1: bool = False) -> int:
        if is_cover_p1:
            return min(max(0, prof.num_lines - 1), start_line_p1)
        if args.start_line_p1 is not None and len(rendered_pages) == 0:
            return min(max(0, prof.num_lines - 1), max(0, args.start_line_p1))
        return min(max(0, prof.num_lines - 1), prof.skip_top_lines)

    def switch_page(side: str = None):
        nonlocal left_idx, right_idx, seq_idx
        page_num = len(rendered_pages) + 1
        is_cover_p1 = bool(page_num == 1 and cover_template)

        if is_cover_p1:
            t_path = cover_template
            prof = cover_prof
            actual_side = prof.side
        elif custom_seq:
            t_path = custom_seq[seq_idx % len(custom_seq)]
            seq_idx += 1
            role = classify_template_role(t_path)
            s_side = "right" if role == "right" else "left"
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

        page_arr = np.array(load_rgb_pil(t_path))
        print(f"\n  >>> [Page {page_num}] Switched to {actual_side.upper()} Notebook Page ({t_path.name})")

        if args.clean_printed_date and not is_cover_p1:
            clean_printed_date_label(page_arr, page_side=actual_side)

        drawn_date_x: Optional[int] = None
        if args.date:
            dx, dy, d_cap_h = compute_dynamic_date_coords(page_arr, prof, page_side=actual_side)
            jx = dx + random.randint(-4, 4)
            jy = dy + random.randint(-2, 2)
            date_res = engine.render_word(args.date, target_cap_height=d_cap_h)
            if date_res:
                d_img, d_base = date_res
                max_dx = max(prof.left_margin, prof.right_margin - d_img.width)
                jx = max(8, min(jx, max_dx))
                d_paste_y = max(4, int(jy - d_base))
                blend_ink_onto_page(page_arr, d_img, jx, d_paste_y)
                drawn_date_x = jx

        if args.page_numbers and not args.no_page_numbers:
            draw_page_number(
                page_arr,
                engine,
                page_num=page_num,
                page_side=actual_side,
                t_name=t_path.name,
                prof=prof,
                has_date=bool(drawn_date_x is not None),
                date_x=drawn_date_x,
            )

        start_li = _initial_line_for_prof(prof, is_cover_p1=is_cover_p1)
        return page_arr, prof, actual_side, start_li

    def finalize_page(page_arr: np.ndarray, page_side: str) -> Image.Image:
        if args.scanner_mode:
            page_arr = apply_scanner_clean_mode(page_arr)
        elif not args.no_optics:
            page_arr = apply_photorealistic_optics(page_arr, page_side=page_side)
        return Image.fromarray(page_arr)

    first_side = "left" if seq_arg == "auto_lr" else "right"
    current_page_arr, current_prof, current_side, current_line_idx = switch_page(first_side)
    total_words = 0
    correction_done = False
    prev_was_heading = False
    total_est_pages = max(2, (num_text // 10) + num_diag)

    dsa_mod = None
    if num_diag > 0:
        import importlib
        dsa_mod = importlib.import_module("dsa_diagram_renderer")

    text_line_counter = 0
    for item in tqdm(doc_items, desc="Writing Document", unit="item"):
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
            if current_line_idx + lines_needed > current_prof.num_lines and current_line_idx > current_prof.skip_top_lines:
                rendered_pages.append(finalize_page(current_page_arr, current_side))
                current_page_arr, current_prof, current_side, current_line_idx = switch_page()
                avail_w = int((current_prof.right_margin - current_prof.left_margin) * 0.94)
                if diag_img.width > avail_w:
                    diag_img = dsa_mod.render_diagram_from_spec(
                        item["kind"], item["data"], engine=engine, max_width=avail_w,
                        line_spacing=current_prof.line_spacing, target_cap_h=current_prof.target_cap_h,
                        pen_color=args.pen_color,
                    )
                    lines_needed = max(2, math.ceil(diag_img.height / float(current_prof.line_spacing)))

            if current_line_idx > current_prof.skip_top_lines and not prev_was_heading:
                current_line_idx = min(current_prof.num_lines - 1, current_line_idx + 1)

            diag_x = current_prof.left_margin + max(0, (avail_w - diag_img.width) // 3)
            top_line_y = current_prof.get_line_y(current_line_idx, diag_x)
            paste_y = int(top_line_y - current_prof.line_spacing * 0.65)
            blend_ink_onto_page(current_page_arr, diag_img, diag_x, paste_y, ink_opacity=args.ink_opacity)
            current_line_idx += lines_needed
            prev_was_heading = False
            continue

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
                    current_page_arr, current_prof, current_side, current_line_idx = switch_page()
                lead_spaces = len(raw_cl) - len(raw_cl.lstrip(" "))
                base_indent = int(current_prof.line_spacing * 0.50)
                line_x0 = current_prof.left_margin + base_indent
                ly0 = current_prof.get_line_y(current_line_idx, line_x0)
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
                            current_page_arr, current_prof, current_side, current_line_idx = switch_page()
                        cur_cx = line_x0 + int(code_cap_h * 0.8)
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

        page_progress = min(1.0, len(rendered_pages) / float(max(1, total_est_pages - 1)))
        learned_slant = 0.0 if args.no_fatigue else (engine.calibrated_slant * 0.50)
        page_slant = float(args.slant_offset) + learned_slant + (0.0 if args.no_fatigue else (page_progress * 0.70))
        fatigue_spacing_factor = (
            (1.0 if args.no_fatigue else (1.0 + page_progress * 0.045))
            * max(0.55, float(args.word_spacing_scale))
            * engine.calibrated_spacing_mult
        )
        fatigue_wander_scale = 1.0 if args.no_fatigue else (1.0 + page_progress * 0.30)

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

        remaining_lines = current_prof.num_lines - current_line_idx
        est_chars_per_line = max(28, int((current_prof.right_margin - current_prof.left_margin) / max(20.0, current_prof.target_cap_h * 0.65)))
        est_heading_lines = max(1, math.ceil(len(stripped) / float(est_chars_per_line)))
        min_keep_lines = est_heading_lines + 4
        if (is_section_title or is_part_label) and remaining_lines <= min_keep_lines and current_line_idx > current_prof.skip_top_lines:
            rendered_pages.append(finalize_page(current_page_arr, current_side))
            current_page_arr, current_prof, current_side, current_line_idx = switch_page()

        if (is_section_title or is_part_label) and current_line_idx > current_prof.skip_top_lines and not prev_was_heading:
            current_line_idx += 1

        if current_line_idx >= current_prof.num_lines:
            rendered_pages.append(finalize_page(current_page_arr, current_side))
            current_page_arr, current_prof, current_side, current_line_idx = switch_page()

        if is_bullet or is_letter_item:
            indent = int(current_prof.line_spacing * 0.45)
        elif is_numbered_step:
            indent = int(current_prof.line_spacing * 0.30)
        elif is_section_title:
            indent = int(current_prof.line_spacing * 0.15)
        else:
            indent = 0

        margin_wander = int((math.sin(current_line_idx * 0.38 + len(rendered_pages) * 1.5) * 7.5 + random.uniform(-2.5, 2.5)) * fatigue_wander_scale)
        current_x = current_prof.left_margin + indent + margin_wander

        colon_pos = stripped.find(":")
        has_colon_label = (0 < colon_pos < 48) and (colon_pos < len(stripped) - 1) and (not stripped.isupper()) and (not is_section_title)
        is_after_colon = False

        title_line_spans = {}

        word_tokens = _split_words_with_bold(line, force_bold=line_is_heading)
        for clean_w, is_bold_tok in word_tokens:
            if not clean_w:
                continue

            scaled_prof_cap = current_prof.target_cap_h * max(0.60, float(args.cap_scale))
            base_word_cap_h = int(scaled_prof_cap * 0.82) if (has_colon_label and is_after_colon) else int(scaled_prof_cap)
            word_cap_h = max(18, int(round(base_word_cap_h * random.uniform(0.968, 1.032))))

            local_slope = current_prof.get_line_slope(current_line_idx, int(current_x))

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

            if current_x + word_w > current_prof.right_margin:
                squeeze_factor = (current_prof.right_margin - current_x) / float(word_w)

                if 0.85 <= squeeze_factor < 1.0 and len(clean_w) <= 8:
                    sq_w = max(2, min(current_prof.right_margin - current_x, int(round(word_w * squeeze_factor))))
                    w_img = w_img.resize((sq_w, w_img.height), Image.LANCZOS)
                    word_w = sq_w
                else:
                    current_line_idx += 1
                    if current_line_idx >= current_prof.num_lines:
                        if is_section_title or is_main_title:
                            for t_lidx, (tx1, tx2) in title_line_spans.items():
                                u_y = current_prof.get_line_y(t_lidx, tx1) + int(current_prof.line_spacing * 0.18)
                                u_slope = current_prof.get_line_slope(t_lidx, tx1)
                                draw_handwritten_underline(current_page_arr, tx1, tx2, u_y, slope=u_slope, ink_rgb=line_ink_rgb)
                            title_line_spans.clear()
                        rendered_pages.append(finalize_page(current_page_arr, current_side))
                        current_page_arr, current_prof, current_side, current_line_idx = switch_page()

                    if is_bullet or is_letter_item:
                        wrap_indent = int(current_prof.line_spacing * 0.70)
                    elif is_numbered_step:
                        wrap_indent = int(current_prof.line_spacing * 0.55)
                    else:
                        wrap_indent = 0
                    wrap_wander = int((math.sin(current_line_idx * 0.38 + len(rendered_pages) * 1.5) * 7.5 + random.uniform(-2.5, 2.5)) * fatigue_wander_scale)
                    current_x = current_prof.left_margin + wrap_indent + wrap_wander + random.randint(-2, 2)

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

            line_y = current_prof.get_line_y(current_line_idx, int(current_x))
            v_jitter = random.uniform(-0.5, 0.5)
            paste_y = int(line_y - w_base + v_jitter)

            blend_ink_onto_page(current_page_arr, w_img, int(current_x), paste_y, ink_opacity=args.ink_opacity)

            wx1 = int(current_x)
            wx2 = int(current_x + word_w)
            if current_line_idx not in title_line_spans:
                title_line_spans[current_line_idx] = [wx1, wx2]
            else:
                title_line_spans[current_line_idx][1] = max(title_line_spans[current_line_idx][1], wx2)

            space_jitter = random.uniform(0.90, 1.25)
            char_w = max(10, word_w // max(1, len(clean_w)))
            space_w = int(char_w * 1.35 * space_jitter * fatigue_spacing_factor)
            current_x += word_w + space_w
            total_words += 1

            if ":" in clean_w:
                is_after_colon = True

        if is_section_title or is_main_title:
            for t_lidx, (tx1, tx2) in title_line_spans.items():
                u_line_y = current_prof.get_line_y(t_lidx, tx1)
                u_y = u_line_y + int(current_prof.line_spacing * 0.18)
                u_slope = current_prof.get_line_slope(t_lidx, tx1)
                draw_handwritten_underline(current_page_arr, tx1, tx2, u_y, slope=u_slope, ink_rgb=line_ink_rgb)

        current_line_idx += 1
        prev_was_heading = (is_section_title or is_part_label or is_main_title)

    rendered_pages.append(finalize_page(current_page_arr, current_side))

    print(f"\n[4/4] Compiling {len(rendered_pages)} notebook page(s) into {output_path.name}...")
    out_dir = output_path.parent
    page_prefix = "page" if output_path.stem == "final_handwritten" else f"{output_path.stem}_page"
    for old_png in out_dir.glob(f"{page_prefix}_[0-9][0-9][0-9].png"):
        old_png.unlink(missing_ok=True)
    for i, page_img in enumerate(rendered_pages):
        page_png = out_dir / f"{page_prefix}_{i + 1:03d}.png"
        page_img.save(str(page_png), quality=95)
        print(f"  - [Page {i + 1}/{len(rendered_pages)}] Saved Page Image: {page_png.name}")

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
