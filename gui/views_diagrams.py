"""
Step 4 View: DSA Diagrams & Visual Specimen Studio
- Interactive custom Binary Tree, Directed/Undirected Graph, Table & 1D Array synthesis
- Optional blending onto a blank notebook template photo
- One-click generation of the 2-page DSA Visual Copy Reference PDF (generate_specimen_pdf.py)
"""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from gui.backend import AppBackend, EnvStatus
from gui.theme import Dracula, FONTS
from gui.widgets import (
    DraculaButton,
    DraculaCard,
    DraculaEntry,
    DraculaToggle,
    ImagePreviewPane,
    ScrollableFrame,
    open_path_in_os,
)


DEFAULT_SPECS = {
    "tree": "[50, [30, [20, None, None], [40, None, None]], [70, [60, None, None], [85, None, None]]]",
    "graph": "A -> B (4), A -> C (2), B -> C (1), B -> D (5), C -> D (8), C -> E (10), D -> E (2)",
    "table": "Algorithm | Best Case | Average Case | Space\nMerge Sort | O(n log n) | O(n log n) | O(n)\nQuick Sort | O(n log n) | O(n log n) | O(log n)\nBST Search | O(log n) | O(log n) | O(h)",
    "array": "12, 45, 67, 89, 90, 102",
}


class DsaDiagramStudioView(ScrollableFrame):
    """Interactive DSA diagram generator exposing dsa_diagram_renderer.py & specimen PDF tools."""

    def __init__(self, master, backend: AppBackend, app_ctrl):
        super().__init__(master, bg=Dracula.BACKGROUND)
        self.backend = backend
        self.app = app_ctrl

        self.kind_var = tk.StringVar(value="tree")
        self.composite_var = tk.BooleanVar(value=False)
        self.tpl_choice_var = tk.StringVar(value="")
        self.pos_x_var = tk.StringVar(value="700")
        self.pos_y_var = tk.StringVar(value="1000")

        self._build_ui()

    def _build_ui(self):
        wrap = tk.Frame(self.inner, bg=Dracula.BACKGROUND, padx=24, pady=20)
        wrap.pack(fill="both", expand=True)

        hdr = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        hdr.pack(fill="x", pady=(0, 12))
        tk.Label(hdr, text="Step 4: DSA Diagram Studio & Copy Guide", fg=Dracula.FOREGROUND, bg=Dracula.BACKGROUND, font=FONTS["h1"]).pack(side="left")
        DraculaButton(hdr, text="Generate 2-Page DSA Copy Reference PDF", variant="outline_purple", command=self._gen_specimen_pdf).pack(side="right")

        split = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        split.pack(fill="both", expand=True)
        split.columnconfigure(0, weight=5)
        split.columnconfigure(1, weight=5)

        left = tk.Frame(split, bg=Dracula.BACKGROUND)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        card = DraculaCard(
            left,
            title="Custom Hand-Drawn Diagram Generator",
            subtitle="Render Trees, Directed/Undirected Graphs, Tables & 1D Arrays using your extracted handwriting glyphs.",
            accent=Dracula.PINK,
        )
        card.pack(fill="both", expand=True)

        # Kind selector
        kind_row = tk.Frame(card, bg=Dracula.SURFACE)
        kind_row.pack(fill="x", pady=(0, 8))
        tk.Label(kind_row, text="Diagram Type:", fg=Dracula.CYAN, bg=Dracula.SURFACE, font=FONTS["h3"]).pack(side="left", padx=(0, 10))
        for k, txt in [("tree", "Binary Tree"), ("graph", "Graph"), ("table", "Table"), ("array", "1D Array")]:
            tk.Radiobutton(
                kind_row,
                text=txt,
                variable=self.kind_var,
                value=k,
                fg=Dracula.FOREGROUND,
                bg=Dracula.SURFACE,
                activebackground=Dracula.SURFACE,
                selectcolor=Dracula.SIDEBAR,
                font=FONTS["small"],
                command=self._load_default_spec,
            ).pack(side="left", padx=(0, 10))

        tk.Label(card, text="Diagram Specification:", fg=Dracula.FOREGROUND, bg=Dracula.SURFACE, font=FONTS["small"], anchor="w").pack(fill="x", pady=(2, 4))
        self.spec_text = tk.Text(
            card,
            height=8,
            bg=Dracula.SIDEBAR,
            fg=Dracula.FOREGROUND,
            insertbackground=Dracula.CYAN,
            selectbackground=Dracula.CURRENT_LINE,
            font=FONTS["mono"],
            relief="flat",
            padx=10,
            pady=8,
            highlightthickness=1,
            highlightbackground=Dracula.BORDER,
        )
        self.spec_text.pack(fill="x", pady=(0, 10))
        self.spec_text.insert("1.0", DEFAULT_SPECS["tree"])

        DraculaToggle(card, "Composite directly onto a blank notebook template photo", self.composite_var, bg=Dracula.SURFACE).pack(fill="x", pady=(0, 6))

        tpl_row = tk.Frame(card, bg=Dracula.SIDEBAR, padx=10, pady=8)
        tpl_row.pack(fill="x", pady=(0, 12))
        tk.Label(tpl_row, text="Template:", fg=Dracula.FOREGROUND, bg=Dracula.SIDEBAR, font=FONTS["small"]).grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.tpl_combo = ttk.Combobox(tpl_row, textvariable=self.tpl_choice_var, values=[], state="readonly", style="Dracula.TCombobox", width=28)
        self.tpl_combo.grid(row=0, column=1, columnspan=3, sticky="ew", pady=2)
        tk.Label(tpl_row, text="X (px):", fg=Dracula.FOREGROUND, bg=Dracula.SIDEBAR, font=FONTS["small"]).grid(row=1, column=0, sticky="w", padx=(0, 6), pady=4)
        DraculaEntry(tpl_row, textvariable=self.pos_x_var, width=8, bd=4).grid(row=1, column=1, sticky="w", pady=4)
        tk.Label(tpl_row, text="Y (px):", fg=Dracula.FOREGROUND, bg=Dracula.SIDEBAR, font=FONTS["small"]).grid(row=1, column=2, sticky="w", padx=(12, 6), pady=4)
        DraculaEntry(tpl_row, textvariable=self.pos_y_var, width=8, bd=4).grid(row=1, column=3, sticky="w", pady=4)

        btn_row = tk.Frame(card, bg=Dracula.SURFACE)
        btn_row.pack(fill="x", pady=(0, 8))
        DraculaButton(btn_row, text="Render Diagram Preview", variant="success", command=self._render_custom).pack(side="left", padx=(0, 8))
        DraculaButton(btn_row, text="Copy Inline [TAG] for Docs", variant="outline_cyan", command=self._copy_tag).pack(side="left")

        btn_row2 = tk.Frame(card, bg=Dracula.SURFACE)
        btn_row2.pack(fill="x")
        DraculaButton(btn_row2, text="Generate All 4 Built-In Demo PNGs", variant="primary", command=self._render_all_demos).pack(side="left", padx=(0, 8))
        DraculaButton(btn_row2, text="Open Demos Folder", variant="secondary", command=lambda: open_path_in_os(self.backend.workspace / "output_pages" / "dsa_demos")).pack(side="left")

        self.preview = ImagePreviewPane(split, title="DSA Diagram Preview", height=480)
        self.preview.grid(row=0, column=1, sticky="nsew")

    def _load_default_spec(self):
        kind = self.kind_var.get()
        self.spec_text.delete("1.0", "end")
        self.spec_text.insert("1.0", DEFAULT_SPECS.get(kind, ""))

    def _copy_tag(self):
        kind = self.kind_var.get().upper()
        body = self.spec_text.get("1.0", "end-1c").strip()
        if kind == "TABLE" and "\n" in body:
            tag = f"[TABLE]\n{body}\n[/TABLE]"
        else:
            tag = f"[{kind}: {body}]"
        self.clipboard_clear()
        self.clipboard_append(tag)
        self.app.append_log(f"[Clipboard] Copied {kind} inline tag — paste into your .md / .docx / .txt document.")

    def _render_custom(self):
        kind = self.kind_var.get().strip()
        spec = self.spec_text.get("1.0", "end-1c").strip()
        if not spec:
            messagebox.showwarning("Empty Spec", "Please enter a diagram specification first.")
            return

        out_dir = self.backend.workspace / "output_pages" / "dsa_demos"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_png = out_dir / f"custom_{kind}.png"
        use_tpl = self.composite_var.get()
        tpl_path = self.tpl_choice_var.get().strip()
        try:
            px = int(self.pos_x_var.get().strip() or "700")
            py = int(self.pos_y_var.get().strip() or "1000")
        except ValueError:
            px, py = 700, 1000

        code = (
            "from pathlib import Path\n"
            "import numpy as np\n"
            "from PIL import Image\n"
            "import dsa_diagram_renderer as dsa\n"
            "engine = None\n"
            "if dsa.AuthenticHandwritingEngine is not None and dsa.GLYPH_DIR.exists():\n"
            "    engine = dsa.AuthenticHandwritingEngine(glyph_base_dir=dsa.GLYPH_DIR, r_mode='mix')\n"
            f"img = dsa.render_diagram_from_spec({kind!r}, {spec!r}, engine=engine, max_width=2400, line_spacing=180, target_cap_h=95)\n"
            "if img is None:\n"
            "    raise ValueError('Could not parse diagram spec cleanly.')\n"
            f"out_p = Path({str(out_png)!r})\n"
            "img.save(out_p)\n"
            f"if {use_tpl!r} and {tpl_path!r} and Path({tpl_path!r}).exists():\n"
            f"    page_arr = np.array(Image.open({tpl_path!r}).convert('RGB'))\n"
            f"    dsa.embed_diagram_on_page(page_arr, img, {px}, {py})\n"
            "    comp_p = out_p.parent / ('composite_' + out_p.name)\n"
            "    Image.fromarray(page_arr).save(comp_p, quality=94)\n"
            "    print(f'[OK] Composite diagram saved: {comp_p}')\n"
            "else:\n"
            "    print(f'[OK] Diagram saved: {out_p}')\n"
        )

        expected = out_dir / (f"composite_custom_{kind}.png" if (use_tpl and tpl_path) else f"custom_{kind}.png")

        def done(rc):
            if rc == 0 and expected.exists():
                self.preview.load_image(expected)

        self.app.run_background_task(f"Render Custom {kind.title()}", lambda log: self.backend.run_python_code(code, log), done)

    def _render_all_demos(self):
        out_png = self.backend.workspace / "output_pages" / "dsa_demos" / "dsa_bst_tree.png"

        def done(rc):
            if rc == 0 and out_png.exists():
                self.preview.load_image(out_png)

        self.app.run_background_task(
            "Generate All Demo Diagrams",
            lambda log: self.backend.run_script("dsa_diagram_renderer.py", ["--type", "all"], log),
            done,
        )

    def _gen_specimen_pdf(self):
        out_pdf = self.backend.workspace / "output_pages" / "DSA_Handwriting_Specimen_Guide.pdf"

        def done(rc):
            if rc == 0 and out_pdf.exists():
                open_path_in_os(out_pdf)

        self.app.run_background_task(
            "Generate 2-Page DSA Copy Guide PDF",
            lambda log: self.backend.run_script("generate_specimen_pdf.py", [], log),
            done,
        )

    def refresh_status(self, env: EnvStatus):
        tpls = self.backend.list_template_files()
        vals = [str(p) for p in tpls]
        self.tpl_combo.configure(values=vals)
        if vals and not self.tpl_choice_var.get():
            self.tpl_choice_var.set(vals[0])
