#!/usr/bin/env python3
"""
dsa_diagram_renderer.py

Authentic Freehand DSA Diagram, Tree, Graph & Table Renderer
Designed specifically for Data Structures & Algorithms notebook assignments.

Features:
1. Organic Hand-Drawn Circles (Tree & Graph Nodes):
   - Natural eccentricity (slight oval distortion) and harmonic wobble.
   - Authentic closure overlap (the stroke begins at ~90-110 deg and overlaps slightly at the end).
   - Ballpoint velocity modulation (ink pressure variation across stroke).
2. Organic Hand-Drawn Edges & Arrows:
   - Subtle hand sag/camber and micro-jitter.
   - Clean intersection calculation (lines stop precisely at circle perimeters).
   - Realistic two-stroke ballpoint arrowheads for directed graphs.
   - Centered handwritten edge weight placement.
3. Binary Tree & General Tree Engine:
   - Automatic hierarchical layout (Reingold-Tilford level spacing).
   - Centered authentic handwritten node values (digits/keys).
4. Directed & Undirected Graph Engine:
   - Automatic circular, bipartite, or coordinate-based node placement.
   - Directed arrowheads, curved multi-edges, and edge weight labels.
5. DSA Tables & Array Memory Visualizer:
   - 1D Array with index headers (e.g. A[0], A[1]...).
   - 2D Tables (DP matrices, Dijkstra distance tables, adjacency tables).
   - Hand-drawn ruler lines with authentic corner overshoots and subtle straightness wobble.
6. Seamless Notebook Compositing:
   - Physical Multiply blending onto notebook template photos (notebook ruled lines show naturally through ink).
"""

import os
import sys
import math
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import cv2
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
GLYPH_DIR = SCRIPT_DIR / "data" / "user_glyphs"

# Dynamic import of AuthenticHandwritingEngine and blend_ink_onto_page from 3_render_on_template
import importlib
try:
    render_mod = importlib.import_module("3_render_on_template")
    AuthenticHandwritingEngine = render_mod.AuthenticHandwritingEngine
    blend_ink_onto_page = render_mod.blend_ink_onto_page
    parse_pen_color = render_mod.parse_pen_color
except Exception as e:
    AuthenticHandwritingEngine = None
    blend_ink_onto_page = None
    parse_pen_color = lambda s: None

# Authentic Royal Blue Ballpoint Ink RGB
BLUE_INK_RGB = (32, 75, 215)


def create_blank_canvas(width: int, height: int) -> np.ndarray:
    """Creates a transparent 4-channel RGBA canvas."""
    return np.zeros((height, width, 4), dtype=np.uint8)


def draw_handwritten_circle(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    ink_rgb: Tuple[int, int, int] = BLUE_INK_RGB,
    wobble_strength: float = 1.0,
    base_thickness: int = 2
) -> None:
    """
    Draws a photorealistic hand-drawn circle for a graph/tree node.
    Features:
    - Slight ellipse eccentricity (aspect ratio ~0.95 - 1.05) and tilt angle.
    - Low-frequency organic wobble using sinusoidal harmonics.
    - Closure overlap: stroke starts at theta0 and completes ~390-415 degrees,
      mimicking a student closing the loop and slightly continuing past the start.
    - Ballpoint pressure & thickness modulation.
    """
    ecc = random.uniform(0.95, 1.05)
    tilt = random.uniform(-0.15, 0.15)
    start_angle = random.uniform(math.pi * 0.45, math.pi * 0.75)  # typically starts top or top-right
    sweep = 2.0 * math.pi + random.uniform(0.25, 0.55)  # 390 to 415 deg total rotation

    num_pts = max(60, int(radius * 3.5))
    thetas = np.linspace(start_angle, start_angle + sweep, num_pts)

    # Harmonics for organic hand wobble
    p1 = random.uniform(0, 2 * math.pi)
    p2 = random.uniform(0, 2 * math.pi)
    scale_w = max(1.0, radius / 36.0)
    amp1 = random.uniform(0.4, 0.9) * wobble_strength * scale_w
    amp2 = random.uniform(0.2, 0.5) * wobble_strength * scale_w

    pts = []
    for theta in thetas:
        # Radial perturbation
        dr = amp1 * math.sin(2.0 * theta + p1) + amp2 * math.cos(3.0 * theta + p2)
        r_eff = radius + dr

        # Elliptical distortion
        x_local = r_eff * math.cos(theta)
        y_local = r_eff * ecc * math.sin(theta)

        # Rotate by tilt
        xr = x_local * math.cos(tilt) - y_local * math.sin(tilt)
        yr = x_local * math.sin(tilt) + y_local * math.cos(tilt)

        # Micro-jitter
        jx = random.uniform(-0.35, 0.35)
        jy = random.uniform(-0.35, 0.35)

        pts.append((cx + xr + jx, cy + yr + jy))

    # Render smooth anti-aliased line segments with pressure modulation
    for i in range(len(pts) - 1):
        pt1 = (int(round(pts[i][0])), int(round(pts[i][1])))
        pt2 = (int(round(pts[i + 1][0])), int(round(pts[i + 1][1])))

        t = i / float(len(pts))
        # Fade out slightly near the very tail overlap
        if t > 0.85:
            overlap_t = (t - 0.85) / 0.15
            alpha = int(round(220 * (1.0 - 0.55 * overlap_t)))
            thickness = max(2, int(round(base_thickness * (1.0 - 0.35 * overlap_t))))
        else:
            pressure = 0.85 + 0.3 * math.sin(t * math.pi * 2.0 + p1)
            alpha = int(np.clip(180 + 60 * pressure, 140, 245))
            thickness = max(2, int(round(base_thickness + 0.45 * base_thickness * (pressure - 0.8))))

        cv2.line(canvas, pt1, pt2, (*ink_rgb, alpha), thickness, cv2.LINE_AA)


def draw_handwritten_stroke(
    canvas: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    ink_rgb: Tuple[int, int, int] = BLUE_INK_RGB,
    sag: float = 0.0,
    thickness: int = 2
) -> None:
    """
    Draws a single organic freehand straight-line stroke between two points.
    Includes subtle hand sag, micro-jitter, and pressure variation.
    """
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return

    num_pts = max(10, int(dist // 6))
    ts = np.linspace(0.0, 1.0, num_pts)

    # Perpendicular unit vector for hand sag
    nx = -dy / dist
    ny = dx / dist

    pts = []
    for t in ts:
        base_x = x1 + t * dx
        base_y = y1 + t * dy
        camber = 4.0 * sag * t * (1.0 - t)
        jitter = random.uniform(-0.4, 0.4)
        px = base_x + (camber + jitter) * nx
        py = base_y + (camber + jitter) * ny
        pts.append((px, py))

    for i in range(len(pts) - 1):
        pt_a = (int(round(pts[i][0])), int(round(pts[i][1])))
        pt_b = (int(round(pts[i + 1][0])), int(round(pts[i + 1][1])))
        t = i / float(len(pts))
        pressure = math.sin(t * math.pi) ** 0.5
        alpha = int(round(180 + 65 * pressure))
        cv2.line(canvas, pt_a, pt_b, (*ink_rgb, alpha), thickness, cv2.LINE_AA)


def draw_handwritten_arrowhead(
    canvas: np.ndarray,
    tip_pt: Tuple[float, float],
    direction_angle: float,
    ink_rgb: Tuple[int, int, int] = BLUE_INK_RGB,
    arrow_len: float = 16.0,
    arrow_spread: float = 0.42,
    thickness: int = 2
) -> None:
    """Draws a clean, two-stroke hand-drawn arrowhead at tip_pt pointing in direction_angle."""
    tx, ty = tip_pt
    angle_left = direction_angle + math.pi - arrow_spread + random.uniform(-0.05, 0.05)
    angle_right = direction_angle + math.pi + arrow_spread + random.uniform(-0.05, 0.05)

    w1_x = tx + arrow_len * math.cos(angle_left)
    w1_y = ty + arrow_len * math.sin(angle_left)
    w2_x = tx + arrow_len * math.cos(angle_right)
    w2_y = ty + arrow_len * math.sin(angle_right)

    draw_handwritten_stroke(canvas, (w1_x, w1_y), (tx, ty), ink_rgb=ink_rgb, sag=random.uniform(-0.5, 0.5), thickness=thickness)
    draw_handwritten_stroke(canvas, (w2_x, w2_y), (tx, ty), ink_rgb=ink_rgb, sag=random.uniform(-0.5, 0.5), thickness=thickness)


def _render_phrase(engine: Any, text: str, cap_h: int) -> Optional[Tuple[Image.Image, int]]:
    """Renders single or multi-word strings cleanly with natural spaces."""
    if not text or engine is None:
        return None
    words = [w for w in str(text).strip().split() if w]
    if not words:
        return None
    if len(words) == 1:
        return engine.render_word(words[0], target_cap_height=cap_h)

    rendered = []
    space_w = max(8, int(cap_h * 0.34))
    max_above = 0
    max_below = 0
    for w in words:
        res = engine.render_word(w, target_cap_height=cap_h)
        if res is None:
            continue
        im, base = res
        rendered.append((im, base))
        max_above = max(max_above, base)
        max_below = max(max_below, im.height - base)
    if not rendered:
        return None

    total_w = sum(im.width for im, _ in rendered) + space_w * (len(rendered) - 1) + 4
    total_h = max(4, max_above + max_below + 4)
    out = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    cx = 0
    for im, base in rendered:
        out.paste(im, (cx, int(max_above - base)), im)
        cx += im.width + space_w
    return out, max_above


def render_centered_label(
    canvas: np.ndarray,
    engine: Any,
    text: str,
    cx: int,
    cy: int,
    cap_h: int = 34
) -> None:
    """Renders handwritten text (single or multi-word) centered precisely at (cx, cy)."""
    res = _render_phrase(engine, text, cap_h)
    if res is None:
        return
    w_img, w_base = res
    gw, gh = w_img.size

    visual_center_y = int(w_base - (cap_h * 0.45))
    paste_x = int(cx - (gw / 2.0))
    paste_y = int(cy - visual_center_y)

    ch, cw = canvas.shape[:2]
    x1, y1 = max(0, paste_x), max(0, paste_y)
    x2, y2 = min(cw, paste_x + gw), min(ch, paste_y + gh)
    if x1 >= x2 or y1 >= y2:
        return

    gx1 = x1 - paste_x
    gy1 = y1 - paste_y
    gx2 = gx1 + (x2 - x1)
    gy2 = gy1 + (y2 - y1)

    ink_patch = np.array(w_img)[gy1:gy2, gx1:gx2]
    alpha = ink_patch[:, :, 3:4].astype(float) / 255.0

    cur_rgba = canvas[y1:y2, x1:x2].astype(float)
    new_rgb = ink_patch[:, :, :3].astype(float)
    new_a = ink_patch[:, :, 3:4].astype(float)

    out_a = cur_rgba[:, :, 3:4] + new_a * (1.0 - cur_rgba[:, :, 3:4] / 255.0)
    out_rgb = cur_rgba[:, :, :3] * (1.0 - alpha) + new_rgb * alpha
    canvas[y1:y2, x1:x2] = np.clip(np.dstack([out_rgb, out_a]), 0, 255).astype(np.uint8)


# =====================================================================
#  1. Binary Tree & General Tree Engine
# =====================================================================

class TreeNode:
    def __init__(self, val: Any, left: Optional['TreeNode'] = None, right: Optional['TreeNode'] = None):
        self.val = str(val)
        self.left = left
        self.right = right
        self.x: float = 0.0
        self.y: float = 0.0


def parse_tree_spec(data: Any) -> Optional[TreeNode]:
    """
    Parses nested lists, tuples, or dicts into a TreeNode hierarchy.
    Examples:
      [50, [30, 20, 40], [70, 60, 80]]
      {"val": 50, "left": {"val": 30}, "right": {"val": 70}}
    """
    if data is None:
        return None
    if isinstance(data, TreeNode):
        return data
    if isinstance(data, (int, str, float)):
        return TreeNode(str(data))
    if isinstance(data, dict):
        val = data.get("val", "")
        left = parse_tree_spec(data.get("left"))
        right = parse_tree_spec(data.get("right"))
        return TreeNode(val, left, right)
    if isinstance(data, (list, tuple)):
        if not data:
            return None
        val = data[0]
        left = parse_tree_spec(data[1]) if len(data) > 1 else None
        right = parse_tree_spec(data[2]) if len(data) > 2 else None
        return TreeNode(val, left, right)
    return None


def layout_binary_tree(root: TreeNode, node_radius: float = 38.0, level_h: float = 110.0) -> Tuple[int, int]:
    """
    Computes (x, y) coordinates for all nodes in the tree so children never collide.
    Returns (width, height) required for the tree.
    """
    # In-order traversal assigns x coordinates proportionally
    current_x = [node_radius + 30.0]

    def assign_coords(node: TreeNode, depth: int):
        if node is None:
            return
        assign_coords(node.left, depth + 1)
        node.x = current_x[0]
        node.y = (depth * level_h) + node_radius + 30.0
        current_x[0] += (node_radius * 2.2) + 25.0
        assign_coords(node.right, depth + 1)

    assign_coords(root, 0)
    max_x = current_x[0] + node_radius + 30.0

    # Find max y
    def get_max_y(node: TreeNode) -> float:
        if node is None:
            return 0.0
        return max(node.y, get_max_y(node.left), get_max_y(node.right))

    max_y = get_max_y(root) + node_radius + 40.0
    return int(max_x), int(max_y)


def render_binary_tree(
    root_data: Any,
    engine: Any = None,
    node_radius: float = 36.0,
    level_h: float = 110.0,
    font_cap_h: int = 34,
    ink_rgb: Optional[Tuple[int, int, int]] = None
) -> Image.Image:
    """
    Renders an authentic hand-drawn binary tree with ballpoint circles, connecting edges,
    and centered handwritten values.
    """
    ink = ink_rgb or getattr(engine, "active_ink_rgb", BLUE_INK_RGB)
    root = parse_tree_spec(root_data)
    if root is None:
        raise ValueError("Invalid tree specification provided.")

    width, height = layout_binary_tree(root, node_radius=node_radius, level_h=level_h)
    canvas = create_blank_canvas(width, height)
    stroke_t = max(2, int(round(font_cap_h / 16.0)))
    sag_scale = max(1.0, font_cap_h / 34.0)

    def draw_edges(node: TreeNode):
        if node is None:
            return
        for child in [node.left, node.right]:
            if child is None:
                continue
            dx = child.x - node.x
            dy = child.y - node.y
            dist = math.hypot(dx, dy)
            if dist > 0.001:
                ux = dx / dist
                uy = dy / dist
                p_start = (node.x + ux * node_radius, node.y + uy * node_radius)
                p_end = (child.x - ux * node_radius, child.y - uy * node_radius)
                sag = random.uniform(-1.5, 1.5) * sag_scale
                draw_handwritten_stroke(canvas, p_start, p_end, ink_rgb=ink, sag=sag, thickness=stroke_t)
            draw_edges(child)

    draw_edges(root)

    def draw_nodes(node: TreeNode):
        if node is None:
            return
        draw_handwritten_circle(canvas, node.x, node.y, node_radius, ink_rgb=ink, base_thickness=stroke_t)
        if engine:
            render_centered_label(canvas, engine, node.val, int(node.x), int(node.y), cap_h=font_cap_h)
        draw_nodes(node.left)
        draw_nodes(node.right)

    draw_nodes(root)
    return Image.fromarray(canvas, mode="RGBA")


# =====================================================================
#  2. Graph Engine (Directed / Undirected with Weights)
# =====================================================================

def render_graph(
    nodes: Union[List[str], Dict[str, Tuple[float, float]]],
    edges: List[Tuple[str, str, Optional[Union[int, float, str]]]],
    directed: bool = True,
    engine: Any = None,
    node_radius: float = 38.0,
    width: int = 700,
    height: int = 500,
    font_cap_h: int = 34,
    ink_rgb: Optional[Tuple[int, int, int]] = None
) -> Image.Image:
    """
    Renders an authentic hand-drawn graph (directed or undirected) with nodes,
    connection strokes, arrowheads, and optional edge weights.
    """
    ink = ink_rgb or getattr(engine, "active_ink_rgb", BLUE_INK_RGB)
    node_coords: Dict[str, Tuple[float, float]] = {}
    if isinstance(nodes, dict):
        node_coords = {k: (float(v[0]), float(v[1])) for k, v in nodes.items()}
    else:
        n = max(1, len(nodes))
        cx = width / 2.0
        cy = height / 2.0
        r_layout = min(width, height) * 0.36
        for i, name in enumerate(nodes):
            angle = (2.0 * math.pi * i / n) - (math.pi / 2.0)
            nx = cx + r_layout * math.cos(angle)
            ny = cy + r_layout * math.sin(angle)
            node_coords[name] = (nx, ny)

    canvas = create_blank_canvas(width, height)
    stroke_t = max(2, int(round(font_cap_h / 16.0)))
    scale_g = max(1.0, font_cap_h / 34.0)

    # 2. Draw Edges
    for edge in edges:
        u_name = str(edge[0])
        v_name = str(edge[1])
        weight = edge[2] if len(edge) > 2 else None

        if u_name not in node_coords or v_name not in node_coords:
            continue

        p_u = node_coords[u_name]
        p_v = node_coords[v_name]

        dx = p_v[0] - p_u[0]
        dy = p_v[1] - p_u[1]
        dist = math.hypot(dx, dy)
        if dist < 0.001:
            continue

        ux = dx / dist
        uy = dy / dist
        angle = math.atan2(dy, dx)

        start_pt = (p_u[0] + ux * node_radius, p_u[1] + uy * node_radius)
        end_pt = (p_v[0] - ux * node_radius, p_v[1] - uy * node_radius)

        sag = random.uniform(-2.0, 2.0) * scale_g
        draw_handwritten_stroke(canvas, start_pt, end_pt, ink_rgb=ink, sag=sag, thickness=stroke_t)

        if directed:
            draw_handwritten_arrowhead(canvas, end_pt, angle, ink_rgb=ink, arrow_len=16.0 * scale_g, thickness=stroke_t)

        if weight is not None and engine is not None:
            mid_x = (start_pt[0] + end_pt[0]) / 2.0
            mid_y = (start_pt[1] + end_pt[1]) / 2.0
            nx = -uy * (22.0 * scale_g)
            ny = ux * (22.0 * scale_g)
            render_centered_label(canvas, engine, str(weight), int(mid_x + nx), int(mid_y + ny), cap_h=int(font_cap_h * 0.78))

    # 3. Draw Nodes and Labels
    for name, (nx, ny) in node_coords.items():
        draw_handwritten_circle(canvas, nx, ny, node_radius, ink_rgb=ink, base_thickness=stroke_t)
        if engine:
            render_centered_label(canvas, engine, name, int(nx), int(ny), cap_h=font_cap_h)

    return Image.fromarray(canvas, mode="RGBA")


# =====================================================================
#  3. DSA Table & 1D Array Visualizer
# =====================================================================

def render_table(
    headers: List[str],
    rows: List[List[str]],
    engine: Any = None,
    col_widths: Optional[List[int]] = None,
    row_height: int = 58,
    font_cap_h: int = 32,
    pad_x: int = 40,
    pad_y: int = 30,
    ink_rgb: Optional[Tuple[int, int, int]] = None
) -> Image.Image:
    """
    Renders an authentic student hand-drawn table (e.g. DP matrix, Dijkstra distance table).
    """
    ink = ink_rgb or getattr(engine, "active_ink_rgb", BLUE_INK_RGB)
    num_cols = len(headers)
    if num_cols == 0:
        raise ValueError("Table must have at least one header column.")

    cell_pad = max(36, int(font_cap_h * 1.15))
    if col_widths is None:
        col_widths = []
        for col_idx in range(num_cols):
            max_w = max(90, int(font_cap_h * 3.0))
            col_texts = [headers[col_idx]] + [r[col_idx] for r in rows if col_idx < len(r)]
            for txt in col_texts:
                if engine is not None:
                    res = _render_phrase(engine, str(txt), int(font_cap_h * 1.05))
                    if res is not None:
                        max_w = max(max_w, res[0].width + cell_pad)
                else:
                    max_w = max(max_w, int(len(str(txt)) * font_cap_h * 0.75 + cell_pad))
            col_widths.append(max_w)

    table_w = sum(col_widths)
    num_rows = len(rows) + 1
    table_h = num_rows * row_height

    total_w = table_w + (pad_x * 2)
    total_h = table_h + (pad_y * 2)

    canvas = create_blank_canvas(total_w, total_h)
    stroke_t = max(2, int(round(font_cap_h / 16.0)))
    scale_t = max(1.0, font_cap_h / 32.0)

    col_xs = [pad_x]
    curr_x = pad_x
    for cw in col_widths:
        curr_x += cw
        col_xs.append(curr_x)

    row_ys = [pad_y + i * row_height for i in range(num_rows + 1)]

    # Draw Horizontal Lines with organic corner overshoot
    for y in row_ys:
        overshoot_l = random.uniform(4.0, 9.0) * scale_t
        overshoot_r = random.uniform(4.0, 9.0) * scale_t
        p1 = (col_xs[0] - overshoot_l, y + random.uniform(-0.5, 0.5))
        p2 = (col_xs[-1] + overshoot_r, y + random.uniform(-0.5, 0.5))
        sag = random.uniform(-1.0, 1.0) * scale_t
        draw_handwritten_stroke(canvas, p1, p2, ink_rgb=ink, sag=sag, thickness=stroke_t)

    # Draw Vertical Lines with organic top/bottom overshoot
    for x in col_xs:
        overshoot_t = random.uniform(4.0, 9.0) * scale_t
        overshoot_b = random.uniform(4.0, 9.0) * scale_t
        p1 = (x + random.uniform(-0.5, 0.5), row_ys[0] - overshoot_t)
        p2 = (x + random.uniform(-0.5, 0.5), row_ys[-1] + overshoot_b)
        sag = random.uniform(-1.0, 1.0) * scale_t
        draw_handwritten_stroke(canvas, p1, p2, ink_rgb=ink, sag=sag, thickness=stroke_t)

    # Render Header Text
    for col_idx, h_text in enumerate(headers):
        cell_cx = int((col_xs[col_idx] + col_xs[col_idx + 1]) / 2.0)
        cell_cy = int((row_ys[0] + row_ys[1]) / 2.0)
        if engine:
            render_centered_label(canvas, engine, h_text, cell_cx, cell_cy, cap_h=int(font_cap_h * 1.05))

    # Render Data Rows Text
    for row_idx, row in enumerate(rows):
        y_top = row_ys[row_idx + 1]
        y_bot = row_ys[row_idx + 2]
        cell_cy = int((y_top + y_bot) / 2.0)
        for col_idx, cell_text in enumerate(row):
            if col_idx >= num_cols:
                break
            cell_cx = int((col_xs[col_idx] + col_xs[col_idx + 1]) / 2.0)
            if engine:
                render_centered_label(canvas, engine, str(cell_text), cell_cx, cell_cy, cap_h=font_cap_h)

    return Image.fromarray(canvas, mode="RGBA")


def render_1d_array(
    elements: List[Any],
    engine: Any = None,
    box_size: int = 70,
    font_cap_h: int = 34,
    array_name: str = "A",
    ink_rgb: Optional[Tuple[int, int, int]] = None
) -> Image.Image:
    """
    Renders an authentic hand-drawn 1D array box layout with array index numbers
    displayed neatly above each cell (e.g. 0, 1, 2, 3...).
    """
    n = len(elements)
    headers = [str(i) for i in range(n)]
    rows = [[str(x) for x in elements]]
    col_widths = [box_size] * n
    return render_table(headers, rows, engine=engine, col_widths=col_widths, row_height=box_size, font_cap_h=font_cap_h, ink_rgb=ink_rgb)


def render_figure_as_pen_ink(
    spec: Any,
    ink_rgb: Tuple[int, int, int] = BLUE_INK_RGB,
    max_width: int = 2400,
) -> Optional[Image.Image]:
    """
    Converts an embedded PDF/document graph, flowchart, or diagram crop into transparent
    ballpoint pen-colored ink so it composites naturally onto lined notebook paper.
    """
    if isinstance(spec, (str, Path)):
        p = Path(spec)
        if not p.exists():
            return None
        pil_img = Image.open(p).convert("RGB")
    elif isinstance(spec, Image.Image):
        pil_img = spec.convert("RGB")
    else:
        return None

    arr = np.array(pil_img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return None

    sig = max(14.0, min(h, w) * 0.16)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sig, sigmaY=sig)
    bg = np.maximum(bg, 45.0)
    norm = np.clip((gray / bg) * 252.0, 0, 255)
    paper = float(np.percentile(norm, 94))
    diff = np.maximum(0.0, paper - norm)

    alpha = np.clip((diff - 22.0) / 64.0 * 255.0, 0, 255).astype(np.uint8)
    alpha[alpha < 20] = 0

    ink_count = int(np.count_nonzero(alpha > 25))
    ratio = ink_count / float(h * w)
    if ink_count < 30 or ratio > 0.65:
        return None

    coords = cv2.findNonZero((alpha > 20).astype(np.uint8))
    if coords is None:
        return None
    bx, by, bw, bh = cv2.boundingRect(coords)
    x1, y1 = max(0, bx - 4), max(0, by - 4)
    x2, y2 = min(w, bx + bw + 4), min(h, by + bh + 4)

    sub_a = alpha[y1:y2, x1:x2]
    sub_n = norm[y1:y2, x1:x2]
    rel = np.clip((sub_n + 24.0) / 145.0, 0.55, 1.15)
    rgba = np.zeros((y2 - y1, x2 - x1, 4), dtype=np.uint8)
    for c in range(3):
        rgba[:, :, c] = np.clip(ink_rgb[c] * rel, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = sub_a

    out = Image.fromarray(rgba, mode="RGBA")
    target_w = min(max_width, max(out.width, min(int(max_width * 0.72), int(out.width * 1.45))))
    if target_w != out.width and out.width > 0:
        nh = max(16, int(round(out.height * (target_w / float(out.width)))))
        out = out.resize((target_w, nh), Image.LANCZOS)
    return out


def render_diagram_from_spec(
    kind: str,
    spec: Any,
    engine: Any = None,
    max_width: int = 3000,
    line_spacing: int = 180,
    target_cap_h: int = 95,
    pen_color: str = "original"
) -> Optional[Image.Image]:
    """
    Parses and renders a graph, tree, table, 1D array, or embedded figure cutout directly at notebook
    resolution, scaling proportionally if wider than max_width.
    """
    import ast
    import re

    cap_h = max(28, int(target_cap_h * 0.85))
    kind_l = kind.lower().strip()
    ink = parse_pen_color(pen_color) if pen_color and pen_color != "original" else getattr(engine, "active_ink_rgb", BLUE_INK_RGB)
    img = None

    if kind_l in ("sketch", "sketch_crop", "figure"):
        return render_figure_as_pen_ink(spec, ink_rgb=ink, max_width=max_width)

    if kind_l == "tree":
        try:
            data = ast.literal_eval(spec) if isinstance(spec, str) else spec
        except Exception:
            return None
        node_r = max(42.0, cap_h * 1.15)
        lvl_h = max(115.0, line_spacing * 1.50)
        img = render_binary_tree(data, engine=engine, node_radius=node_r, level_h=lvl_h, font_cap_h=cap_h, ink_rgb=ink)

    elif kind_l == "graph":
        if isinstance(spec, dict):
            nodes = spec.get("nodes", [])
            edges = spec.get("edges", [])
            directed = bool(spec.get("directed", True))
        else:
            raw = str(spec)
            directed = ("->" in raw or "=>" in raw)
            edges = []
            node_set = []
            for part in re.split(r"[,;\n]+", raw):
                part = part.strip()
                if not part:
                    continue
                m = re.match(r"([A-Za-z0-9_]+)\s*(?:->|-->|=>|--)\s*([A-Za-z0-9_]+)(?:\s*(?:\(\s*([^)]+)\s*\)|:\s*([A-Za-z0-9_.+-]+)))?", part)
                if m:
                    u, v, w = m.group(1), m.group(2), (m.group(3) or m.group(4))
                    if u not in node_set:
                        node_set.append(u)
                    if v not in node_set:
                        node_set.append(v)
                    edges.append((u, v, w))
            if not edges:
                return None
            nodes = node_set
        node_r = max(42.0, cap_h * 1.15)
        g_w = max(650, min(max_width, int(line_spacing * 7.5)))
        g_h = max(480, int(line_spacing * 5.2))
        img = render_graph(nodes, edges, directed=directed, engine=engine, node_radius=node_r, width=g_w, height=g_h, font_cap_h=cap_h, ink_rgb=ink)

    elif kind_l == "table":
        if isinstance(spec, dict):
            headers = [str(c) for c in spec.get("headers", [])]
            rows = [[str(c) for c in r] for r in spec.get("rows", [])]
        else:
            parsed_rows = []
            for raw_l in str(spec).strip().splitlines():
                line = raw_l.strip()
                if not line:
                    continue
                if re.match(r"^\|?[\s\-:|]+\|?$", line):
                    continue
                cells = [c.strip() for c in line.strip("|").split("|")]
                if cells:
                    parsed_rows.append(cells)
            if not parsed_rows:
                return None
            headers = parsed_rows[0]
            rows = parsed_rows[1:]
        row_h = max(54, int(line_spacing * 0.92))
        img = render_table(headers, rows, engine=engine, row_height=row_h, font_cap_h=cap_h,
                           pad_x=max(30, cap_h // 2), pad_y=max(24, cap_h // 3), ink_rgb=ink)

    elif kind_l == "array":
        try:
            if isinstance(spec, str):
                s = spec.strip()
                if s.startswith("["):
                    elems = ast.literal_eval(s)
                else:
                    elems = [x.strip() for x in s.split(",") if x.strip()]
            else:
                elems = list(spec)
        except Exception:
            return None
        box_sz = max(66, int(line_spacing * 0.90))
        img = render_1d_array(elems, engine=engine, box_size=box_sz, font_cap_h=cap_h, ink_rgb=ink)

    if img is not None and max_width > 0 and img.width > max_width:
        scale = max_width / float(img.width)
        new_h = max(10, int(round(img.height * scale)))
        img = img.resize((max_width, new_h), Image.LANCZOS)

    return img


def embed_diagram_on_page(
    page_arr: np.ndarray,
    diagram_img: Image.Image,
    x: int,
    y: int
) -> None:
    """
    Physically blends a generated diagram onto a notebook page photo using Multiply blending.
    Ruled lines and paper fibers show naturally through the royal blue ballpoint ink.
    """
    if blend_ink_onto_page is not None:
        blend_ink_onto_page(page_arr, diagram_img, x, y)
    else:
        # Fallback manual multiply blend
        gw, gh = diagram_img.size
        h, w = page_arr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + gw), min(h, y + gh)
        if x1 >= x2 or y1 >= y2:
            return
        gx1, gy1 = x1 - x, y1 - y
        gx2, gy2 = gx1 + (x2 - x1), gy1 + (y2 - y1)
        patch = np.array(diagram_img)[gy1:gy2, gx1:gx2]
        alpha = patch[:, :, 3:4].astype(float) / 255.0
        ink_rgb = patch[:, :, :3].astype(float)
        bg_rgb = page_arr[y1:y2, x1:x2].astype(float)
        mult_rgb = (bg_rgb * ink_rgb) / 255.0 * 1.12
        page_arr[y1:y2, x1:x2] = np.clip(bg_rgb * (1.0 - alpha) + mult_rgb * alpha, 0, 255).astype(np.uint8)


# =====================================================================
#  CLI Demonstration & Verification
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="DSA Hand-Drawn Diagram & Tree Renderer")
    parser.add_argument("--type", type=str, default="tree", choices=["tree", "graph", "table", "array", "all"],
                        help="Diagram type to render (tree, graph, table, array, all)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output PNG path")
    parser.add_argument("--template", type=str, default=None,
                        help="Optional template image to blend diagram onto (e.g. data/blank_templates/right_page.jpg)")
    parser.add_argument("--x", type=int, default=1100, help="Paste X coordinate on template")
    parser.add_argument("--y", type=int, default=1200, help="Paste Y coordinate on template")
    parser.add_argument("--pen_color", type=str, default="original", help="Ink color preset or #RRGGBB hex")
    args = parser.parse_args()

    engine = None
    if AuthenticHandwritingEngine is not None and GLYPH_DIR.exists():
        engine = AuthenticHandwritingEngine(glyph_base_dir=GLYPH_DIR, r_mode="mix", pen_color=args.pen_color)
        total_classes = len(engine.upper_glyphs) + len(engine.lower_glyphs) + len(engine.digit_glyphs) + len(engine.symbol_glyphs)
        print(f"[DSA Renderer] Authentic handwriting engine loaded with {total_classes} glyph classes.")
    else:
        print("[Notice] Running in geometry-only mode (engine not loaded).")

    out_dir = SCRIPT_DIR / "output_pages" / "dsa_demos"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.type in ["tree", "all"]:
        # Example: Classic Binary Search Tree
        bst_data = [
            50,
            [30, [20, None, None], [40, None, None]],
            [70, [60, None, None], [85, None, None]]
        ]
        tree_img = render_binary_tree(bst_data, engine=engine, node_radius=36.0, level_h=115.0)
        p = out_dir / "dsa_bst_tree.png" if not args.output or args.type == "all" else Path(args.output)
        tree_img.save(p)
        print(f"[OK] Generated BST Tree: {p}")

    if args.type in ["graph", "all"]:
        # Example: Directed Weighted Graph (Dijkstra example)
        nodes = ["A", "B", "C", "D", "E"]
        edges = [
            ("A", "B", 4),
            ("A", "C", 2),
            ("B", "C", 1),
            ("B", "D", 5),
            ("C", "D", 8),
            ("C", "E", 10),
            ("D", "E", 2)
        ]
        graph_img = render_graph(nodes, edges, directed=True, engine=engine, width=680, height=520)
        p = out_dir / "dsa_graph.png" if not args.output or args.type == "all" else Path(args.output)
        graph_img.save(p)
        print(f"[OK] Generated Directed Graph: {p}")

    if args.type in ["table", "all"]:
        # Example: Dijkstra Shortest Path Table
        headers = ["Node", "Visited", "Dist", "Prev"]
        rows = [
            ["A", "T", "0", "-"],
            ["B", "T", "3", "C"],
            ["C", "T", "2", "A"],
            ["D", "F", "8", "B"],
            ["E", "F", "12", "C"]
        ]
        table_img = render_table(headers, rows, engine=engine, row_height=56)
        p = out_dir / "dsa_table.png" if not args.output or args.type == "all" else Path(args.output)
        table_img.save(p)
        print(f"[OK] Generated Table: {p}")

    if args.type in ["array", "all"]:
        # Example: 1D Array
        arr_data = [12, 45, 67, 89, 90, 102]
        arr_img = render_1d_array(arr_data, engine=engine, box_size=68)
        p = out_dir / "dsa_array.png" if not args.output or args.type == "all" else Path(args.output)
        arr_img.save(p)
        print(f"[OK] Generated Array: {p}")

    if args.template:
        t_path = Path(args.template)
        if not t_path.is_absolute():
            t_path = (SCRIPT_DIR / t_path).resolve()
        if t_path.exists():
            page_arr = np.array(Image.open(t_path).convert("RGB"))
            chosen_img = tree_img if args.type in ["tree", "all"] else (graph_img if args.type == "graph" else table_img)
            embed_diagram_on_page(page_arr, chosen_img, args.x, args.y)
            out_comp = out_dir / f"composite_{t_path.name}"
            Image.fromarray(page_arr).save(out_comp, quality=94)
            print(f"[OK] Diagram successfully blended onto template: {out_comp}")


if __name__ == "__main__":
    main()
