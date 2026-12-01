#!/usr/bin/env python3
"""
generate_specimen_pdf.py

Generates a clean, professional 2-page visual PDF reference guide for the user
containing all the text, trees, graphs, tables, and calibration elements
they need to copy by hand onto their notebook.
"""

import os
from pathlib import Path

_SCRIPT_BASE = Path(os.environ.get("HANDWRITING_WORKSPACE") or Path(__file__).resolve().parent).resolve()
_MPL_CACHE = _SCRIPT_BASE / ".cache" / "matplotlib"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as patches

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_PDF = SCRIPT_DIR / "output_pages" / "Handwriting_Visual_Guide.pdf"
OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)


def draw_page_1(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)  # A4 ratio: 1 : 1.414
    ax.axis("off")

    # Background frame
    ax.add_patch(patches.Rectangle((4, 4), 92, 133.4, fill=False, edgecolor="#1E3A8A", linewidth=2.0))
    ax.add_patch(patches.Rectangle((5, 5), 90, 131.4, fill=False, edgecolor="#93C5FD", linewidth=0.8))

    # Header Banner
    ax.add_patch(patches.Rectangle((5, 126.4), 90, 10, fill=True, facecolor="#1E3A8A"))
    ax.text(50, 132.5, "HANDWRITING & DIAGRAM TRAINING SPECIMEN", color="white",
            fontsize=15, fontweight="bold", ha="center", va="center", family="sans-serif")
    ax.text(50, 128.5, "Graphs, Trees & Tables - Visual Copy Reference Sheet (Page 1 of 2)", color="#BFDBFE",
            fontsize=9.5, ha="center", va="center", family="sans-serif")

    # Instruction Note Box
    ax.add_patch(patches.FancyBboxPatch((8, 117), 84, 7.5, boxstyle="round,pad=1.0",
                                        facecolor="#EFF6FF", edgecolor="#3B82F6", linewidth=1.0))
    ax.text(10, 122.2, "INSTRUCTIONS:", color="#1E40AF", fontsize=9, fontweight="bold", family="sans-serif")
    ax.text(10, 118.5, "Copy the content below onto your lined notebook using your normal royal blue ballpoint pen.\nWrite and draw at your natural student speed. Keep nodes circular and arrows clear.",
            color="#1F2937", fontsize=8.2, va="top", family="sans-serif")

    # SECTION 1: HEADER & INTRODUCTORY TEXT
    y_sec1 = 113
    ax.text(8, y_sec1, "1. Page Header & Assignment Text (Write at the top of your lined page)",
            color="#1E3A8A", fontsize=10.5, fontweight="bold", family="sans-serif")

    text_box_y = y_sec1 - 22
    ax.add_patch(patches.Rectangle((8, text_box_y), 84, 20, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
    ax.text(10, text_box_y + 17.5, "Graphs, Trees & Complexity - Assignment Notes", color="#0F172A", fontsize=9.5, fontweight="bold", family="sans-serif")
    ax.text(10, text_box_y + 14.0, "Name: [Your Name]       Roll No: [Your Enrollment]       Section: [Class / Section]", color="#334155", fontsize=8.5, family="sans-serif")
    ax.plot([10, 90], [text_box_y + 12.2, text_box_y + 12.2], color="#E2E8F0", linewidth=0.8)

    sample_p = (
        "Question 1: Construct a Binary Search Tree (BST) by inserting the sequence:\n"
        "45, 25, 65, 15, 35, 55, 75. Explain the left and right subtree properties and\n"
        "trace the shortest path using Dijkstra's algorithm on the directed graph shown below."
    )
    ax.text(10, text_box_y + 10.5, sample_p, color="#1E293B", fontsize=8.5, va="top", linespacing=1.4, family="sans-serif")

    # SECTION 2: TREE DIAGRAMS
    y_sec2 = text_box_y - 4
    ax.text(8, y_sec2, "2. Trees to Draw (Draw with hand-drawn circles and branch lines)",
            color="#1E3A8A", fontsize=10.5, fontweight="bold", family="sans-serif")

    # Tree 1 Box (BST)
    t1_box_y = y_sec2 - 38
    ax.add_patch(patches.Rectangle((8, t1_box_y), 41, 35, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
    ax.text(28.5, t1_box_y + 32.5, "Tree 1: Balanced BST (3 Levels)", color="#0F172A", fontsize=8.5, fontweight="bold", ha="center", family="sans-serif")

    # Draw Tree 1 Nodes & Edges
    def draw_node(cx, cy, val, r=2.6):
        ax.add_patch(patches.Circle((cx, cy), r, facecolor="white", edgecolor="#1D4ED8", linewidth=1.5))
        ax.text(cx, cy, val, color="#1E3A8A", fontsize=8, fontweight="bold", ha="center", va="center", family="sans-serif")

    def draw_branch(x1, y1, x2, y2, r=2.6):
        import math
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        ax.plot([x1 + ux * r, x2 - ux * r], [y1 + uy * r, y2 - uy * r], color="#1D4ED8", linewidth=1.2)

    # Root
    rx, ry = 28.5, t1_box_y + 24
    draw_node(rx, ry, "45")

    # Level 1
    l1x, l1y = 19.0, t1_box_y + 15
    r1x, r1y = 38.0, t1_box_y + 15
    draw_node(l1x, l1y, "25")
    draw_node(r1x, r1y, "65")
    draw_branch(rx, ry, l1x, l1y)
    draw_branch(rx, ry, r1x, r1y)

    # Level 2
    l2a_x, l2a_y = 13.5, t1_box_y + 6
    l2b_x, l2b_y = 24.5, t1_box_y + 6
    r2a_x, r2a_y = 32.5, t1_box_y + 6
    r2b_x, r2b_y = 43.5, t1_box_y + 6

    draw_node(l2a_x, l2a_y, "15")
    draw_node(l2b_x, l2b_y, "35")
    draw_node(r2a_x, r2a_y, "55")
    draw_node(r2b_x, r2b_y, "75")

    draw_branch(l1x, l1y, l2a_x, l2a_y)
    draw_branch(l1x, l1y, l2b_x, l2b_y)
    draw_branch(r1x, r1y, r2a_x, r2a_y)
    draw_branch(r1x, r1y, r2b_x, r2b_y)

    # Tree 2 Box (Unbalanced + Null pointer)
    t2_box_y = y_sec2 - 38
    ax.add_patch(patches.Rectangle((51, t2_box_y), 41, 35, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
    ax.text(71.5, t2_box_y + 32.5, "Tree 2: Tree with NULL Pointers", color="#0F172A", fontsize=8.5, fontweight="bold", ha="center", family="sans-serif")

    # Root
    t2_rx, t2_ry = 71.5, t2_box_y + 24
    draw_node(t2_rx, t2_ry, "10")

    # Level 1
    t2_l1x, t2_l1y = 62.0, t2_box_y + 15
    t2_r1x, t2_r1y = 81.0, t2_box_y + 15
    draw_node(t2_l1x, t2_l1y, "5")
    draw_node(t2_r1x, t2_r1y, "20")
    draw_branch(t2_rx, t2_ry, t2_l1x, t2_l1y)
    draw_branch(t2_rx, t2_ry, t2_r1x, t2_r1y)

    # Left child has 2 and NULL
    t2_l2a_x, t2_l2a_y = 56.5, t2_box_y + 6
    draw_node(t2_l2a_x, t2_l2a_y, "2")
    draw_branch(t2_l1x, t2_l1y, t2_l2a_x, t2_l2a_y)

    # Null pointer
    ax.plot([t2_l1x + 1.2, 67.5], [t2_l1y - 2.0, t2_box_y + 6], color="#1D4ED8", linewidth=1.2)
    ax.text(67.5, t2_box_y + 6, "NULL", color="#EF4444", fontsize=7.5, fontweight="bold", ha="center", va="center", family="sans-serif")

    # Right child has 30
    t2_r2_x, t2_r2_y = 86.0, t2_box_y + 6
    draw_node(t2_r2_x, t2_r2_y, "30")
    draw_branch(t2_r1x, t2_r1y, t2_r2_x, t2_r2_y)

    # SECTION 3: GRAPH DIAGRAMS
    y_sec3 = t1_box_y - 4
    ax.text(8, y_sec3, "3. Graphs to Draw (Directed with arrows & weights, Undirected cycle)",
            color="#1E3A8A", fontsize=10.5, fontweight="bold", family="sans-serif")

    # Graph 1 Box (Directed Weighted)
    g1_box_y = y_sec3 - 41
    ax.add_patch(patches.Rectangle((8, g1_box_y), 47, 38, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
    ax.text(31.5, g1_box_y + 35.5, "Graph 1: Directed Weighted Graph", color="#0F172A", fontsize=8.5, fontweight="bold", ha="center", family="sans-serif")

    # Graph 1 Nodes: A, B, C, D
    ga_x, ga_y = 18.0, g1_box_y + 26
    gb_x, gb_y = 44.0, g1_box_y + 26
    gc_x, gc_y = 18.0, g1_box_y + 8
    gd_x, gd_y = 44.0, g1_box_y + 8

    def draw_directed_edge(x1, y1, x2, y2, label=None, offset=(0, 0)):
        import math
        r = 2.7
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        sx, sy = x1 + ux * r, y1 + uy * r
        ex, ey = x2 - ux * r, y2 - uy * r
        ax.annotate("", xy=(ex, ey), xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>", color="#1D4ED8", lw=1.3, mutation_scale=11))
        if label:
            mx, my = (sx + ex) / 2.0 + offset[0], (sy + ey) / 2.0 + offset[1]
            ax.text(mx, my, label, color="#DC2626", fontsize=7.5, fontweight="bold", ha="center", va="center", family="sans-serif")

    draw_directed_edge(ga_x, ga_y, gb_x, gb_y, label="4", offset=(0, 1.8))
    draw_directed_edge(ga_x, ga_y, gc_x, gc_y, label="6", offset=(-2.2, 0))
    draw_directed_edge(ga_x, ga_y, gd_x, gd_y, label="2", offset=(2.2, 2.2))
    draw_directed_edge(gb_x, gb_y, gd_x, gd_y, label="5", offset=(2.2, 0))
    draw_directed_edge(gc_x, gc_y, gd_x, gd_y, label="1", offset=(0, -1.8))

    draw_node(ga_x, ga_y, "A", r=2.7)
    draw_node(gb_x, gb_y, "B", r=2.7)
    draw_node(gc_x, gc_y, "C", r=2.7)
    draw_node(gd_x, gd_y, "D", r=2.7)

    # Graph 2 Box (Undirected Triangle)
    g2_box_y = y_sec3 - 41
    ax.add_patch(patches.Rectangle((57, g2_box_y), 35, 38, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
    ax.text(74.5, g2_box_y + 35.5, "Graph 2: Undirected Triangle", color="#0F172A", fontsize=8.5, fontweight="bold", ha="center", family="sans-serif")

    u1_x, u1_y = 66.0, g2_box_y + 24
    u2_x, u2_y = 83.0, g2_box_y + 24
    u3_x, u3_y = 74.5, g2_box_y + 9

    draw_branch(u1_x, u1_y, u2_x, u2_y, r=2.7)
    draw_branch(u1_x, u1_y, u3_x, u3_y, r=2.7)
    draw_branch(u2_x, u2_y, u3_x, u3_y, r=2.7)

    draw_node(u1_x, u1_y, "1", r=2.7)
    draw_node(u2_x, u2_y, "2", r=2.7)
    draw_node(u3_x, u3_y, "3", r=2.7)


def draw_page_2(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")

    # Background frame
    ax.add_patch(patches.Rectangle((4, 4), 92, 133.4, fill=False, edgecolor="#1E3A8A", linewidth=2.0))
    ax.add_patch(patches.Rectangle((5, 5), 90, 131.4, fill=False, edgecolor="#93C5FD", linewidth=0.8))

    # Header Banner
    ax.add_patch(patches.Rectangle((5, 126.4), 90, 10, fill=True, facecolor="#1E3A8A"))
    ax.text(50, 132.5, "HANDWRITING & DIAGRAM TRAINING SPECIMEN", color="white",
            fontsize=15, fontweight="bold", ha="center", va="center", family="sans-serif")
    ax.text(50, 128.5, "Tables, 1D Array, & Isolated Stroke Calibration (Page 2 of 2)", color="#BFDBFE",
            fontsize=9.5, ha="center", va="center", family="sans-serif")

    # SECTION 4: TABLES & ARRAYS
    y_sec4 = 122
    ax.text(8, y_sec4, "4. Table to Draw (4 Columns × 5 Rows with grid lines)",
            color="#1E3A8A", fontsize=10.5, fontweight="bold", family="sans-serif")

    tbl_y = y_sec4 - 38
    ax.add_patch(patches.Rectangle((8, tbl_y), 84, 35, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
    ax.text(50, tbl_y + 32, "Table 1: Dijkstra Shortest Path Table", color="#0F172A", fontsize=9, fontweight="bold", ha="center", family="sans-serif")

    # Table Grid
    col_w = [18, 18, 22, 18]
    col_x_starts = [12, 30, 48, 70, 88]
    row_h = 5.2
    row_y_starts = [tbl_y + 26, tbl_y + 20.8, tbl_y + 15.6, tbl_y + 10.4, tbl_y + 5.2, tbl_y]

    # Draw Horizontal Lines
    for ry in row_y_starts:
        lw = 1.3 if ry in [row_y_starts[0], row_y_starts[1], row_y_starts[-1]] else 0.8
        color = "#1D4ED8" if ry in [row_y_starts[0], row_y_starts[1]] else "#64748B"
        ax.plot([10, 90], [ry, ry], color=color, linewidth=lw)

    # Draw Vertical Lines
    for cx in col_x_starts:
        ax.plot([cx, cx], [row_y_starts[-1] - 1, row_y_starts[0] + 1], color="#1D4ED8", linewidth=1.0)

    # Headers
    headers = ["Vertex", "Dist", "Visited", "Prev"]
    for i, h in enumerate(headers):
        mx = (col_x_starts[i] + col_x_starts[i+1]) / 2.0
        ax.text(mx, row_y_starts[0] - 2.8, h, color="#1E3A8A", fontsize=8.5, fontweight="bold", ha="center", va="center", family="sans-serif")

    # Rows data
    rows = [
        ["A", "0", "True", "-"],
        ["B", "4", "True", "A"],
        ["C", "2", "True", "A"],
        ["D", "3", "False", "C"],
        ["E", "8", "False", "D"]
    ]
    for r_idx, r_data in enumerate(rows):
        cy = row_y_starts[r_idx + 1] - 2.6
        for c_idx, val in enumerate(r_data):
            mx = (col_x_starts[c_idx] + col_x_starts[c_idx+1]) / 2.0
            ax.text(mx, cy, val, color="#0F172A", fontsize=8.0, ha="center", va="center", family="sans-serif")

    # SECTION 5: 1D ARRAY
    y_sec5 = tbl_y - 5
    ax.text(8, y_sec5, "5. 1D Array to Draw (Connected memory boxes with index numbers on top)",
            color="#1E3A8A", fontsize=10.5, fontweight="bold", family="sans-serif")

    arr_box_y = y_sec5 - 24
    ax.add_patch(patches.Rectangle((8, arr_box_y), 84, 21, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
    ax.text(50, arr_box_y + 18, "Array: A[0 .. 5] with Index Headers", color="#0F172A", fontsize=9, fontweight="bold", ha="center", family="sans-serif")

    # Array boxes
    box_w = 11.5
    start_x = 15.0
    arr_vals = ["12", "25", "40", "65", "80", "99"]

    for idx, val in enumerate(arr_vals):
        bx = start_x + (idx * box_w)
        # Index on top
        ax.text(bx + box_w / 2.0, arr_box_y + 13.5, f"[{idx}]", color="#2563EB", fontsize=8.0, fontweight="bold", ha="center", family="sans-serif")
        # Box
        ax.add_patch(patches.Rectangle((bx, arr_box_y + 3.5), box_w, 8.0, fill=True, facecolor="white", edgecolor="#1D4ED8", linewidth=1.2))
        # Value
        ax.text(bx + box_w / 2.0, arr_box_y + 7.5, val, color="#0F172A", fontsize=8.5, fontweight="bold", ha="center", va="center", family="sans-serif")

    # SECTION 6: CALIBRATION PRIMITIVES
    y_sec6 = arr_box_y - 5
    ax.text(8, y_sec6, "6. Isolated Calibration Primitives (Draw in any remaining corner)",
            color="#1E3A8A", fontsize=10.5, fontweight="bold", family="sans-serif")

    cal_box_y = y_sec6 - 28
    ax.add_patch(patches.Rectangle((8, cal_box_y), 84, 25, fill=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))

    # A) 3 Circles
    ax.text(12, cal_box_y + 21.5, "A) 3 Isolated Circles:", color="#0F172A", fontsize=8.5, fontweight="bold", family="sans-serif")
    ax.add_patch(patches.Circle((18, cal_box_y + 11), 2.2, fill=False, edgecolor="#1D4ED8", linewidth=1.4))
    ax.text(18, cal_box_y + 4.5, "Small", fontsize=7, ha="center", family="sans-serif")

    ax.add_patch(patches.Circle((27, cal_box_y + 11), 3.5, fill=False, edgecolor="#1D4ED8", linewidth=1.4))
    ax.text(27, cal_box_y + 4.5, "Medium", fontsize=7, ha="center", family="sans-serif")

    ax.add_patch(patches.Circle((39, cal_box_y + 11), 4.8, fill=False, edgecolor="#1D4ED8", linewidth=1.4))
    ax.text(39, cal_box_y + 4.5, "Large", fontsize=7, ha="center", family="sans-serif")

    # B) 4 Directional Arrows
    ax.text(49, cal_box_y + 21.5, "B) 4 Directional Arrows:", color="#0F172A", fontsize=8.5, fontweight="bold", family="sans-serif")
    arrows = [
        ((52, cal_box_y + 12), (59, cal_box_y + 12), "Right (→)"),
        ((68, cal_box_y + 12), (61, cal_box_y + 12), "Left (←)"),
        ((73, cal_box_y + 15), (73, cal_box_y + 8), "Down (↓)"),
        ((80, cal_box_y + 15), (86, cal_box_y + 9), "Diagonal (↘)")
    ]
    for p1, p2, desc in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", color="#1D4ED8", lw=1.3, mutation_scale=10))
        ax.text((p1[0] + p2[0])/2.0, cal_box_y + 4.5, desc.split()[0], fontsize=7, ha="center", family="sans-serif")

    # Final Submission Checklist Bar
    chk_y = cal_box_y - 9
    ax.add_patch(patches.FancyBboxPatch((8, chk_y), 84, 7.5, boxstyle="round,pad=0.8",
                                        facecolor="#EFF6FF", edgecolor="#3B82F6", linewidth=1.0))
    ax.text(10, chk_y + 4.8, "CAMERA CHECKLIST BEFORE UPLOADING:", color="#1E40AF", fontsize=8.5, fontweight="bold", family="sans-serif")
    ax.text(10, chk_y + 1.8, "1. Natural desk light (no hard shadows)  |  2. Phone flat and directly overhead  |  3. Complete page in frame",
            color="#1F2937", fontsize=7.8, family="sans-serif")


def main():
    print(f"[PDF Generator] Creating 2-page specimen PDF...")
    with PdfPages(OUTPUT_PDF) as pdf:
        # Page 1
        fig1 = plt.figure(figsize=(8.27, 11.69), dpi=300)
        draw_page_1(fig1)
        pdf.savefig(fig1, dpi=300)
        plt.close(fig1)
        print("  - Page 1 rendered successfully.")

        # Page 2
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=300)
        draw_page_2(fig2)
        pdf.savefig(fig2, dpi=300)
        plt.close(fig2)
        print("  - Page 2 rendered successfully.")

    print(f"[Success] PDF saved to: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
