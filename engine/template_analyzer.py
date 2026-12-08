"""
Notebook template geometry analyzer:
- Auto-detects dark spiral wire bindings, punched holes, desk borders, AND printed red/pink vertical margin lines
- Tracks 2D curved horizontal ruled lines across lens distortion
- Persists and applies per-template visual margin overrides (data/blank_templates/template_margins.json)
- Computes resolution-independent coordinates for handwritten Date headers and corner Page Numbers
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.signal import find_peaks

from engine.image_io import load_bgr_image


MARGIN_OVERRIDES_FILENAME = "template_margins.json"
VALID_TEMPLATE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def classify_template_role(path: Path) -> str:
    """
    Classifies a template filename unambiguously into 'cover', 'left', 'right', or 'generic'.
    Leading prefixes ('left_', 'right_', 'cover_') always take precedence over inner substrings
    so a file like 'left_right_page.jpg' never collides across both sides.
    """
    stem = Path(path).stem.lower()
    if stem.startswith(("cover", "p1_", "page1", "first_page")):
        return "cover"
    if stem.startswith("left"):
        return "left"
    if stem.startswith("right"):
        return "right"
    has_cover = any(k in stem for k in ("cover", "first_page"))
    if has_cover:
        return "cover"
    has_l = "left" in stem
    has_r = "right" in stem
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"
    return "generic"


def load_template_margin_overrides(templates_dir: Path) -> Dict[str, dict]:
    """Loads per-template custom margins from data/blank_templates/template_margins.json."""
    cfg_p = Path(templates_dir) / MARGIN_OVERRIDES_FILENAME
    if not cfg_p.exists():
        return {}
    try:
        data = json.loads(cfg_p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_template_margin_override(
    templates_dir: Path,
    template_name: str,
    left_pct: float,
    right_pct: float,
    skip_top_lines: int = 0,
) -> Path:
    """Saves custom left/right margin percentages and top skipped line count for a template."""
    t_dir = Path(templates_dir)
    t_dir.mkdir(parents=True, exist_ok=True)
    data = load_template_margin_overrides(t_dir)
    l_clamped = round(max(1.0, min(48.0, float(left_pct))), 2)
    r_clamped = round(max(l_clamped + 20.0, min(99.0, float(right_pct))), 2)
    data[str(template_name)] = {
        "left_pct": l_clamped,
        "right_pct": r_clamped,
        "skip_top_lines": max(0, min(15, int(skip_top_lines))),
    }
    cfg_p = t_dir / MARGIN_OVERRIDES_FILENAME
    cfg_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return cfg_p


def clear_template_margin_override(templates_dir: Path, template_name: str) -> None:
    """Removes a saved margin override so the template reverts to automatic detection."""
    t_dir = Path(templates_dir)
    cfg_p = t_dir / MARGIN_OVERRIDES_FILENAME
    if not cfg_p.exists():
        return
    data = load_template_margin_overrides(t_dir)
    if str(template_name) in data:
        data.pop(str(template_name), None)
        cfg_p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _detect_red_margin_lines(img_bgr: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
    """
    Detects printed vertical red/pink margin lines (including double red rules and slightly
    tilted smartphone captures) in the left [5%..28%] and right [72%..95%] zones.
    Returns (red_left_x, red_right_x) where red_left_x is the inner (rightmost) edge of the
    left red rule and red_right_x is the inner (leftmost) edge of any right red rule.
    """
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 120:
        return None, None

    y0, y1 = int(h * 0.18), int(h * 0.84)
    band = img_bgr[y0:y1, :]
    band_h = band.shape[0]
    if band_h < 40:
        return None, None

    num_slices = 8
    slice_h = max(8, band_h // num_slices)
    k_smooth = max(3, int(round(w * 0.0025)) | 1)
    win_bg = max(14, int(round(w * 0.026)))
    double_rule_span = max(6, int(round(w * 0.016)))

    l_start, l_end = int(w * 0.045), int(w * 0.285)
    r_start, r_end = int(w * 0.715), int(w * 0.955)

    left_hits: List[int] = []
    right_hits: List[int] = []

    for s_idx in range(num_slices):
        sy0 = s_idx * slice_h
        sy1 = band_h if s_idx == num_slices - 1 else min(band_h, sy0 + slice_h)
        if sy1 - sy0 < 5:
            continue
        sub = band[sy0:sy1, :].astype(np.float32)
        red_ex = sub[:, :, 2] - np.maximum(sub[:, :, 1], sub[:, :, 0])
        col_prof = np.percentile(red_ex, 78, axis=0)
        if k_smooth >= 3:
            col_prof = cv2.blur(col_prof.reshape(1, -1), (k_smooth, 1)).ravel()
        paper_base = float(np.median(col_prof[int(w * 0.35):int(w * 0.65)]))
        rel = col_prof - paper_base

        # Left red margin candidate
        if l_end > l_start + 8:
            l_seg = rel[l_start:l_end]
            pk_rel = int(np.argmax(l_seg))
            pk_val = float(l_seg[pk_rel])
            pk_x = l_start + pk_rel
            nb_l = rel[max(0, pk_x - win_bg):min(w, pk_x + win_bg + 1)]
            local_med = float(np.median(nb_l)) if nb_l.size > 0 else 0.0
            if pk_val >= 10.5 and (pk_val - local_med) >= 7.5:
                # If double red rule exists, step to the inner (rightmost) peak in cluster
                cluster_end = min(w, pk_x + double_rule_span)
                near_strong = np.where(rel[pk_x:cluster_end] >= max(9.5, pk_val * 0.62))[0]
                inner_x = pk_x + int(near_strong[-1]) if near_strong.size > 0 else pk_x
                left_hits.append(inner_x)

        # Right red margin candidate
        if r_end > r_start + 8:
            r_seg = rel[r_start:r_end]
            pk_rel = int(np.argmax(r_seg))
            pk_val = float(r_seg[pk_rel])
            pk_x = r_start + pk_rel
            nb_r = rel[max(0, pk_x - win_bg):min(w, pk_x + win_bg + 1)]
            local_med = float(np.median(nb_r)) if nb_r.size > 0 else 0.0
            if pk_val >= 10.5 and (pk_val - local_med) >= 7.5:
                cluster_start = max(0, pk_x - double_rule_span)
                near_strong = np.where(rel[cluster_start:pk_x + 1] >= max(9.5, pk_val * 0.62))[0]
                inner_x = cluster_start + int(near_strong[0]) if near_strong.size > 0 else pk_x
                right_hits.append(inner_x)

    tol = max(18, int(w * 0.032))
    red_left: Optional[int] = None
    if len(left_hits) >= 5:
        med_l = float(np.median(left_hits))
        inliers = [x for x in left_hits if abs(x - med_l) <= tol]
        if len(inliers) >= 5:
            # 80th percentile keeps tilted red margin lines safely outside writable text
            red_left = int(round(np.percentile(inliers, 80)))

    red_right: Optional[int] = None
    if len(right_hits) >= 5:
        med_r = float(np.median(right_hits))
        inliers = [x for x in right_hits if abs(x - med_r) <= tol]
        if len(inliers) >= 5:
            red_right = int(round(np.percentile(inliers, 20)))

    return red_left, red_right


def _detect_writable_x_bounds_ex(img_bgr: np.ndarray, requested_side: str) -> Tuple[int, int, str, Optional[int], Optional[int]]:
    """
    Detects dark spiral wire coils, punched holes, desk borders, AND printed vertical red/pink
    margin rules directly from template pixels.
    Returns (left_m, right_m, effective_side, red_left_x, red_right_x).
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    band = gray[int(h * 0.22):int(h * 0.82), :]
    paper_med = float(np.median(band[:, int(w * 0.34):int(w * 0.66)]))

    col_p12 = np.percentile(band, 12, axis=0)
    col_med = np.median(band, axis=0)
    bad_cols = (col_p12 < (paper_med - 42.0)) | (col_med < (paper_med - 30.0))

    left_scan_end = int(w * 0.24)
    right_scan_start = int(w * 0.76)

    bad_left_idxs = np.where(bad_cols[:left_scan_end])[0]
    bad_right_idxs = np.where(bad_cols[right_scan_start:])[0] + right_scan_start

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

    red_left, red_right = _detect_red_margin_lines(img_bgr)
    red_pad = max(6, int(round(w * 0.011)))
    if red_left is not None:
        left_m = max(left_m, red_left + red_pad)
    if red_right is not None:
        right_m = min(right_m, red_right - red_pad)

    if right_m <= left_m + int(w * 0.35):
        left_m = int(w * 0.08)
        right_m = int(w * 0.88)
    return left_m, right_m, effective_side, red_left, red_right


def _detect_writable_x_bounds(img_bgr: np.ndarray, requested_side: str) -> Tuple[int, int, str]:
    """Backward-compatible 3-tuple wrapper around _detect_writable_x_bounds_ex."""
    left_m, right_m, effective_side, _, _ = _detect_writable_x_bounds_ex(img_bgr, requested_side)
    return left_m, right_m, effective_side


def detect_header_rule_y(gray: np.ndarray, first_ruled_y: int, line_spacing: int) -> int:
    """Locates the top printed header rule above the first body ruled line."""
    h, w = gray.shape[:2]
    y_min = max(4, int(h * 0.055))
    y_max = min(int(h * 0.155), max(y_min + 12, first_ruled_y - max(10, int(line_spacing * 0.45))))
    if y_max <= y_min + 6:
        return max(int(h * 0.085), first_ruled_y - line_spacing)
    x0, x1 = int(w * 0.24), int(w * 0.72)
    prof = np.mean(gray[y_min:y_max, x0:x1], axis=1)
    med = float(np.median(prof))
    idx = int(np.argmin(prof))
    if med - float(prof[idx]) >= 2.2:
        return y_min + idx
    return max(int(h * 0.085), first_ruled_y - line_spacing)


class TemplateProfile:
    """Represents a notebook page template with detected 2D ruled line curves and margins."""
    def __init__(
        self,
        path: Path,
        side: str,
        line_curves: list,
        left_margin: int,
        right_margin: int,
        line_spacing: int,
        image_width: int = 0,
        image_height: int = 0,
        auto_left_margin: Optional[int] = None,
        auto_right_margin: Optional[int] = None,
        red_left_x: Optional[int] = None,
        red_right_x: Optional[int] = None,
        skip_top_lines: int = 0,
        header_rule_y: int = 0,
        has_margin_override: bool = False,
    ):
        self.path = path
        self.side = side
        self.line_curves = line_curves
        self.num_lines = len(line_curves)
        self.ruled_lines = [int(ys[len(ys) // 2]) for _, ys in line_curves]
        self.left_margin = int(left_margin)
        self.right_margin = int(right_margin)
        self.line_spacing = int(line_spacing)
        self.target_cap_h = int(line_spacing * 0.55)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.auto_left_margin = int(left_margin if auto_left_margin is None else auto_left_margin)
        self.auto_right_margin = int(right_margin if auto_right_margin is None else auto_right_margin)
        self.red_left_x = red_left_x
        self.red_right_x = red_right_x
        self.skip_top_lines = max(0, int(skip_top_lines))
        self.header_rule_y = int(header_rule_y)
        self.has_margin_override = bool(has_margin_override)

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


def analyze_template_profile(
    template_path: Path,
    page_side: str = "left",
    apply_overrides: bool = True,
) -> TemplateProfile:
    """
    Analyzes a template photo (with Unicode path & EXIF rotation support) to track 2D horizontal
    ruled lines, detect spiral/red-line margins, and apply any user-saved margin overrides.
    """
    t_path = Path(template_path)
    img_bgr = load_bgr_image(t_path)
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    auto_left_m, auto_right_m, effective_side, red_l, red_r = _detect_writable_x_bounds_ex(img_bgr, page_side)
    left_m, right_m = auto_left_m, auto_right_m
    skip_top = 0
    has_override = False

    if apply_overrides:
        ov = load_template_margin_overrides(t_path.parent).get(t_path.name)
        if isinstance(ov, dict):
            try:
                ov_l = int(round(w * float(ov.get("left_pct", (left_m * 100.0) / max(1, w))) / 100.0))
                ov_r = int(round(w * float(ov.get("right_pct", (right_m * 100.0) / max(1, w))) / 100.0))
                if 0 <= ov_l < ov_r - int(w * 0.18) <= w:
                    left_m, right_m = ov_l, ov_r
                    has_override = True
                skip_top = max(0, min(15, int(ov.get("skip_top_lines", 0))))
                if "skip_top_lines" in ov:
                    has_override = True
            except Exception:
                pass

    xc = int(w * 0.50)
    x_c0, x_c1 = max(0, xc - 25), min(w, xc + 25)
    strip_c = np.mean(gray[:, x_c0:x_c1], axis=1)

    expected_spacing = max(24, int(h / 32))
    min_dist = max(18, int(expected_spacing * 0.75))

    peaks, _ = find_peaks(-strip_c, distance=min_dist, prominence=1.2)
    valid_c = [int(y) for y in peaks if int(h * 0.125) <= y <= int(h * 0.94)]

    if len(valid_c) >= 5:
        spacing = int(np.median(np.diff(valid_c)))
        if len(valid_c) > 2 and (valid_c[1] - valid_c[0]) > 1.35 * spacing:
            valid_c = valid_c[1:]
    else:
        spacing = max(22, int(h / 30))
        valid_c = list(range(int(h * 0.14), int(h * 0.92), spacing))

    header_y = detect_header_rule_y(gray, valid_c[0] if valid_c else int(h * 0.14), spacing)

    track_l = max(8, min(left_m, auto_left_m))
    track_r = min(w - 8, max(right_m, auto_right_m))
    step_x = max(40, min(250, max(1, (track_r - track_l) // 8)))
    sample_xs = list(range(track_l, track_r + 1, step_x))
    if not sample_xs:
        sample_xs = [xc]
    if sample_xs[-1] < track_r:
        sample_xs.append(track_r)

    win_y = max(10, min(25, spacing // 3))
    line_curves = []

    for y_curr in valid_c:
        left_xs = [x for x in sample_xs if x <= xc][::-1]
        left_ys = []
        y_walk = y_curr
        for x in left_xs:
            y_lo = max(0, y_walk - win_y)
            y_hi = min(h, y_walk + win_y + 1)
            window = gray[y_lo:y_hi, max(0, x - 15):min(w, x + 15)]
            if window.size > 0:
                y_local = int(np.argmin(np.mean(window, axis=1))) - (y_walk - y_lo)
                y_walk = max(0, min(h - 1, y_walk + y_local))
            left_ys.append(y_walk)

        right_xs = [x for x in sample_xs if x > xc]
        right_ys = []
        y_walk = y_curr
        for x in right_xs:
            y_lo = max(0, y_walk - win_y)
            y_hi = min(h, y_walk + win_y + 1)
            window = gray[y_lo:y_hi, max(0, x - 15):min(w, x + 15)]
            if window.size > 0:
                y_local = int(np.argmin(np.mean(window, axis=1))) - (y_walk - y_lo)
                y_walk = max(0, min(h - 1, y_walk + y_local))
            right_ys.append(y_walk)

        full_xs = np.array(left_xs[::-1] + right_xs)
        full_ys = np.array(left_ys[::-1] + right_ys)
        line_curves.append((full_xs, full_ys))

    return TemplateProfile(
        path=t_path,
        side=effective_side,
        line_curves=line_curves,
        left_margin=left_m,
        right_margin=right_m,
        line_spacing=spacing,
        image_width=w,
        image_height=h,
        auto_left_margin=auto_left_m,
        auto_right_margin=auto_right_m,
        red_left_x=red_l,
        red_right_x=red_r,
        skip_top_lines=skip_top,
        header_rule_y=header_y,
        has_margin_override=has_override,
    )


def compute_dynamic_date_coords(
    page_arr: np.ndarray,
    prof: Optional[TemplateProfile],
    page_side: str = "left",
) -> Tuple[int, int, int]:
    """
    Computes resolution-independent (dx, dy, d_cap_h) coordinates for writing --date
    in the top header band of ANY blank notebook template.
    Automatically steps past any printed 'Date' label if present above the header rule.
    """
    h, w = page_arr.shape[:2]
    if prof is not None:
        left_m = prof.left_margin
        right_m = prof.right_margin
        spacing = prof.line_spacing
        d_cap_h = max(18, int(round(prof.target_cap_h * 0.76)))
        y_rule = prof.header_rule_y if prof.header_rule_y > 0 else max(int(h * 0.085), prof.ruled_lines[0] - spacing)
    else:
        left_m = int(w * (0.08 if page_side == "left" else 0.17))
        right_m = int(w * (0.84 if page_side == "left" else 0.92))
        spacing = max(24, int(h / 30))
        d_cap_h = max(18, int(round(spacing * 0.42)))
        y_rule = int(h * 0.098)

    dy = max(d_cap_h + 6, y_rule - max(3, int(round(spacing * 0.07))))

    # Inspect the band right above y_rule to see if a printed 'Date' label sits on the left or right
    gray = cv2.cvtColor(page_arr, cv2.COLOR_RGB2GRAY) if page_arr.ndim == 3 else page_arr
    y_top = max(0, y_rule - max(10, int(h * 0.024)))
    y_bot = max(y_top + 4, y_rule - max(3, int(h * 0.003)))

    dx = left_m + int(w * 0.025)
    if y_bot > y_top + 3 and right_m > left_m + 60:
        band = gray[y_top:y_bot, :]
        paper_med = float(np.median(band[:, left_m:right_m]))
        l_zone_end = min(right_m, left_m + int(w * 0.16))
        l_ink = (band[:, left_m:l_zone_end] < (paper_med - 18.0))
        col_hits = np.sum(l_ink, axis=0)
        ink_cols = np.where(col_hits >= max(2, int(band.shape[0] * 0.16)))[0]
        if ink_cols.size >= max(4, int(w * 0.012)):
            # Printed label (e.g. 'Date') detected on left header: find end of word before blank line
            gaps = np.where(np.diff(ink_cols) > max(6, int(w * 0.008)))[0]
            word_end_col = int(ink_cols[gaps[0]]) if gaps.size > 0 else int(ink_cols[-1])
            dx = min(right_m - int(d_cap_h * 4.5), left_m + word_end_col + max(8, int(w * 0.014)))
        else:
            # Check if printed 'Date' box sits in top-right header instead
            r_zone_start = max(left_m, right_m - int(w * 0.26))
            r_ink = (band[:, r_zone_start:right_m] < (paper_med - 18.0))
            r_cols = np.where(np.sum(r_ink, axis=0) >= max(2, int(band.shape[0] * 0.16)))[0]
            if r_cols.size >= max(4, int(w * 0.012)):
                gaps_r = np.where(np.diff(r_cols) > max(6, int(w * 0.008)))[0]
                word_end_r = int(r_cols[gaps_r[0]]) if gaps_r.size > 0 else min(int(w * 0.08), int(r_cols[-1]))
                cand_dx = r_zone_start + word_end_r + max(8, int(w * 0.012))
                if cand_dx + int(d_cap_h * 4.2) <= right_m:
                    dx = cand_dx

    dx = max(10, min(dx, max(12, right_m - int(d_cap_h * 3.8))))
    return int(dx), int(dy), int(d_cap_h)


def compute_dynamic_page_number_coords(
    page_arr: np.ndarray,
    prof: Optional[TemplateProfile],
    page_side: str = "left",
    has_date: bool = False,
    date_x: Optional[int] = None,
) -> Tuple[int, int, int]:
    """
    Computes resolution-independent (hx, hy, h_cap_h) coordinates for corner page numbering
    ('Page 1', 'Page 2', ...) so it never clips off narrow/custom templates or collides with --date.
    """
    h, w = page_arr.shape[:2]
    if prof is not None:
        left_m = prof.left_margin
        right_m = prof.right_margin
        spacing = prof.line_spacing
        h_cap_h = max(18, int(round(prof.target_cap_h * 0.72)))
        y_rule = prof.header_rule_y if prof.header_rule_y > 0 else max(int(h * 0.085), prof.ruled_lines[0] - spacing)
    else:
        left_m = int(w * (0.08 if page_side == "left" else 0.17))
        right_m = int(w * (0.84 if page_side == "left" else 0.92))
        spacing = max(24, int(h / 30))
        h_cap_h = max(18, int(round(spacing * 0.40)))
        y_rule = int(h * 0.095)

    hy = max(h_cap_h + 6, y_rule - max(4, int(round(spacing * 0.10))))
    est_label_w = int(round(h_cap_h * 4.2))
    right_slot = max(left_m, right_m - est_label_w)
    left_slot = left_m

    if page_side == "left":
        hx = left_slot
        if has_date and date_x is not None and abs(date_x - left_slot) < int(w * 0.22):
            hx = right_slot
    else:
        hx = right_slot
        if has_date and date_x is not None and abs(date_x - right_slot) < int(w * 0.22):
            hx = left_slot

    return int(hx), int(hy), int(h_cap_h)


def detect_prewritten_lines(template_path: Path, prof: TemplateProfile, max_check: int = 10) -> int:
    """
    Scans the top ruled lines of a notebook page photo to detect pre-written handwriting
    (such as Subject title, Name, Class, Enrollment).
    Returns the index of the first empty line where new content should begin.
    """
    try:
        img_bgr = load_bgr_image(Path(template_path))
    except Exception:
        return 0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, _ = gray.shape[:2]

    clean_sample = gray[int(h * 0.65):int(h * 0.85), prof.left_margin:prof.right_margin]
    if clean_sample.size == 0:
        return 0
    paper_median = float(np.median(clean_sample))

    occupied_count = 0
    check_limit = min(max_check, len(prof.ruled_lines))
    for idx in range(check_limit):
        y_line = prof.ruled_lines[idx]
        y_top = max(0, y_line - prof.line_spacing + 4)
        y_bot = min(h, y_line + 4)
        strip = gray[y_top:y_bot, prof.left_margin:prof.right_margin]
        ink_pixels = np.sum(strip < (paper_median - 28))
        if ink_pixels > 450:
            occupied_count = idx + 1

    return occupied_count


def discover_templates(templates_dir: Path) -> Tuple[List[Path], List[Path]]:
    """
    Discovers left and right blank template photos in data/blank_templates/.
    Uses prefix-aware role classification so files never collide across both sides
    and cover templates aren't accidentally mixed into body pages.
    """
    t_dir = Path(templates_dir)
    all_files = sorted([p for p in t_dir.glob("*") if p.is_file() and p.suffix.lower() in VALID_TEMPLATE_EXTS])
    if not all_files:
        raise FileNotFoundError(f"No notebook templates found in {t_dir}")

    non_cover = [p for p in all_files if classify_template_role(p) != "cover"]
    pool = non_cover if non_cover else all_files

    left_pages: List[Path] = []
    right_pages: List[Path] = []
    generic_pages: List[Path] = []

    for p in pool:
        role = classify_template_role(p)
        if role == "left":
            left_pages.append(p)
        elif role == "right":
            right_pages.append(p)
        else:
            generic_pages.append(p)

    if not left_pages and not right_pages:
        targets = generic_pages or pool
        left_pages = [targets[0]]
        right_pages = [targets[1 % len(targets)]]
    else:
        if generic_pages:
            if not left_pages:
                left_pages = list(generic_pages)
            elif not right_pages:
                right_pages = list(generic_pages)
        if not left_pages:
            left_pages = list(right_pages)
        if not right_pages:
            right_pages = list(left_pages)

    return left_pages, right_pages
