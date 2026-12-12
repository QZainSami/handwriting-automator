"""
Physical ink-on-paper blending, freehand ballpoint underlines & strikethroughs,
printed header cleanup, dynamic corner page numbers, and camera/scanner page optics.
"""

import math
import random
from typing import Optional
import cv2
import numpy as np
from PIL import Image

from engine.image_io import recolor_glyph_rgba
from engine.template_analyzer import TemplateProfile, compute_dynamic_page_number_coords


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
    for x in xs:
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

    x_probe_l = int(w * 0.18) if page_side == "left" else int(w * 0.22)
    x_probe_r = min(w, x_probe_l + int(w * 0.22))
    y_band0, y_band1 = int(h * 0.065), int(h * 0.145)
    if y_band1 <= y_band0 + 4 or x_probe_r <= x_probe_l + 4:
        return
    vert_prof = np.mean(gray[y_band0:y_band1, x_probe_l:x_probe_r], axis=1)
    y_rule = y_band0 + int(np.argmin(vert_prof))

    y_top = max(0, y_rule - max(8, int(h * 0.020)))
    y_bot = max(y_top + 4, y_rule - max(3, int(h * 0.002)))
    x_start = int(w * 0.08) if page_side == "left" else int(w * 0.15)
    x_end = int(w * 0.38) if page_side == "left" else int(w * 0.42)
    if y_bot >= h or x_end <= x_start + 4:
        return

    roi_gray = gray[y_top:y_bot, x_start:x_end]
    if roi_gray.size == 0:
        return
    paper_med = float(np.median(roi_gray))
    ink_mask = (roi_gray < (paper_med - 13.0)).astype(np.uint8) * 255
    if not np.any(ink_mask):
        return

    dilated = cv2.dilate(ink_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    roi_rgb = page_arr[y_top:y_bot, x_start:x_end]
    inpainted = cv2.inpaint(roi_rgb, dilated, inpaintRadius=8, flags=cv2.INPAINT_TELEA)

    noise = np.random.normal(0.0, 1.3, inpainted.shape).astype(np.float32)
    mask_f = (dilated > 0)[:, :, None].astype(np.float32)
    textured = np.clip(inpainted.astype(np.float32) + noise * mask_f, 0, 255).astype(np.uint8)
    page_arr[y_top:y_bot, x_start:x_end] = textured


def apply_photorealistic_optics(page_arr: np.ndarray, page_side: str = "left") -> np.ndarray:
    """
    Applies physical mobile camera optics to the composited page:
    1. Subtle radial lens vignette (soft 3.5% light falloff towards outer corners).
    2. Soft spiral contact shadow (ambient occlusion where paper curls near spiral wire coils, ~2.5%).
    """
    h, w = page_arr.shape[:2]
    page_float = page_arr.astype(np.float32)

    yc, xc = h * 0.48, w * 0.50
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_sq = ((x_grid - xc) / (w * 0.55)) ** 2 + ((y_grid - yc) / (h * 0.55)) ** 2
    vignette = 1.0 - 0.038 * np.clip(dist_sq, 0.0, 1.2)

    spiral_shadow = np.ones((h, w), dtype=np.float32)
    shadow_width = max(1, int(w * 0.11))
    if page_side == "left":
        spiral_edge = int(w * 0.88)
        x_dist = np.clip((x_grid - (spiral_edge - shadow_width)), 0, shadow_width)
        shadow_factor = 1.0 - 0.030 * (x_dist / float(shadow_width)) ** 1.5
        spiral_shadow = np.minimum(spiral_shadow, shadow_factor)
    else:
        spiral_edge = int(w * 0.14)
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
    bg = cv2.GaussianBlur(arr, (0, 0), sigmaX=55, sigmaY=55)
    bg = np.maximum(bg, 65.0)
    lifted = (arr / bg) * 252.0
    lifted = 252.0 - np.power(np.clip((252.0 - lifted) / 252.0, 0.0, 1.0), 0.90) * 252.0 * 1.06
    return np.clip(lifted, 0, 255).astype(np.uint8)


def draw_page_number(
    page_arr: np.ndarray,
    engine,
    page_num: int,
    page_side: str,
    t_name: str = "",
    prof: Optional[TemplateProfile] = None,
    has_date: bool = False,
    date_x: Optional[int] = None,
):
    """
    Draws an authentic handwritten page number ('Page 1', 'Page 2', etc.) in the outer header corner
    using dynamic resolution-independent geometry that never clips off custom template dimensions.
    """
    page_text = f"Page {page_num}"
    hx, hy, h_cap_h = compute_dynamic_page_number_coords(
        page_arr,
        prof=prof,
        page_side=page_side,
        has_date=has_date,
        date_x=date_x,
    )
    res = engine.render_word(page_text, target_cap_height=h_cap_h)
    if not res:
        return
    p_img, p_base = res
    h, w = page_arr.shape[:2]
    min_x = prof.left_margin if prof is not None else max(8, int(w * 0.05))
    max_x = (prof.right_margin if prof is not None else int(w * 0.94)) - p_img.width
    jx = hx + random.randint(-4, 4)
    if max_x > min_x:
        jx = max(min_x, min(jx, max_x))
    else:
        jx = max(4, min(jx, max(4, w - p_img.width - 4)))
    jy = hy + random.randint(-2, 2)
    paste_y = max(4, int(jy - p_base))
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

    tex = np.random.uniform(0.96, 1.04, (h, w)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (3, 3), 0.6)
    rgb = arr[:, :, :3].astype(np.float32)
    for c in range(3):
        rgb[:, :, c] = np.clip(rgb[:, :, c] * tex, 0, 255)
    arr[:, :, :3] = rgb.astype(np.uint8)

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


def apply_elastic_micro_warp(img: Image.Image, strength: float = 1.0) -> Image.Image:
    """
    Applies a subtle, smooth 2D low-frequency elastic displacement field (cv2.remap)
    to a glyph so repeated letters never share identical pixel geometry while staying crisp.
    """
    if img is None or strength <= 0.0:
        return img
    arr = np.array(img.convert("RGBA"))
    h, w = arr.shape[:2]
    if h < 10 or w < 6:
        return img

    pad = 2
    padded = cv2.copyMakeBorder(arr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    ph, pw = padded.shape[:2]

    amp = min(2.2, max(0.45, (min(h, w) * 0.032) * float(strength)))
    ax = random.uniform(-amp, amp)
    ay = random.uniform(-amp * 0.78, amp * 0.78)
    phi_x = random.uniform(0.0, 2.0 * math.pi)
    phi_y = random.uniform(0.0, 2.0 * math.pi)
    freq_x = random.uniform(0.65, 1.25)
    freq_y = random.uniform(0.65, 1.25)

    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    dx = ax * np.sin((2.0 * math.pi * freq_y * yy / max(8.0, float(ph))) + phi_y)
    dy = ay * np.sin((2.0 * math.pi * freq_x * xx / max(8.0, float(pw))) + phi_x)
    map_x = (xx + dx).astype(np.float32)
    map_y = (yy + dy).astype(np.float32)

    warped = cv2.remap(
        padded,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    coords = cv2.findNonZero((warped[:, :, 3] > 20).astype(np.uint8))
    if coords is None:
        return img
    bx, by, bw, bh = cv2.boundingRect(coords)
    x1, y1 = max(0, bx - 1), max(0, by - 1)
    x2, y2 = min(pw, bx + bw + 1), min(ph, by + bh + 1)
    return Image.fromarray(warped[y1:y2, x1:x2], mode="RGBA")


def apply_slant_shear(img: Image.Image, slant_deg: float) -> Image.Image:
    """
    Applies true horizontal affine slant shear anchored to the glyph's bottom baseline
    so slanted letters lean naturally forward/backward without lifting off the ruled line.
    Positive slant_deg leans tops right (natural right-handed forward slant).
    """
    if img is None or abs(slant_deg) < 0.15:
        return img
    clamped = float(np.clip(slant_deg, -14.0, 14.0))
    arr = np.array(img.convert("RGBA"))
    h, w = arr.shape[:2]
    if h < 4 or w < 2:
        return img

    k = math.tan(math.radians(clamped))
    extra_w = int(math.ceil(abs(k) * h))
    new_w = max(w + 2, w + extra_w + 2)
    shift_x = (extra_w + 1) if k < 0 else 1.0
    # x' = x + k * (h - 1 - y) + shift_x  ->  x' = x - k * y + (k * (h - 1) + shift_x)
    tx = shift_x + (k * (h - 1) if k > 0 else 0.0)
    M = np.array([[1.0, -k, tx], [0.0, 1.0, 0.0]], dtype=np.float32)
    sheared = cv2.warpAffine(
        arr,
        M,
        (new_w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    coords = cv2.findNonZero((sheared[:, :, 3] > 18).astype(np.uint8))
    if coords is None:
        return img
    bx, by, bw, bh = cv2.boundingRect(coords)
    x1, y1 = max(0, bx - 1), max(0, by)
    x2, y2 = min(new_w, bx + bw + 1), min(h, by + bh)
    return Image.fromarray(sheared[y1:y2, x1:x2], mode="RGBA")


def apply_pen_pressure_modulation(img: Image.Image) -> Image.Image:
    """
    Modulates ballpoint pen pressure smoothly across each glyph (subtle stroke-weight
    and ink-density variation so consecutive letters feel hand-pressed, not stamped).
    """
    if img is None:
        return img
    arr = np.array(img.convert("RGBA"))
    h, w = arr.shape[:2]
    if h < 8 or w < 4:
        return img
    alpha = arr[:, :, 3].astype(np.float32)
    if not np.any(alpha > 30):
        return img

    # Smooth organic horizontal pressure wave (slight start/end taper or mid-stroke press)
    phase = random.uniform(0.0, 2.0 * math.pi)
    xs = np.linspace(0.0, math.pi, w, dtype=np.float32)
    wave_x = 1.0 + random.uniform(0.04, 0.11) * np.sin(xs + phase)
    # Subtle stroke-thickness micro-variation on medium/large glyphs
    if h >= 24 and w >= 12:
        r_roll = random.random()
        k3 = np.ones((2, 2), np.uint8)
        if r_roll < 0.28:
            thick = cv2.dilate(arr[:, :, 3], k3, iterations=1).astype(np.float32)
            alpha = alpha * 0.80 + thick * 0.20
        elif r_roll < 0.52:
            thin = cv2.erode(arr[:, :, 3], k3, iterations=1).astype(np.float32)
            alpha = alpha * 0.82 + thin * 0.18

    alpha = np.clip(alpha * wave_x[None, :], 0.0, 255.0)
    rgb = arr[:, :, :3].astype(np.float32)
    # Stronger pressure slightly deepens ink luminance
    lum_scale = np.clip(1.0 - (wave_x - 1.0) * 0.45, 0.91, 1.07)
    rgb = np.clip(rgb * lum_scale[None, :, None], 0.0, 255.0)

    out = arr.copy()
    out[:, :, :3] = rgb.astype(np.uint8)
    out[:, :, 3] = alpha.astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")
