"""
Step 4 View: DSA Diagrams & Visual Specimen Studio (PySide6 Rounded Modern UI)
- Interactive custom Binary Tree, Graph, Table & 1D Array synthesis
- Optional template blending (X, Y)
- 2-Page DSA Copy Reference PDF generator
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QRadioButton,
    QVBoxLayout,
)

from gui.backend import AppBackend, EnvStatus
from gui.theme import MONO_FONT, Palette
from gui.widgets import (
    AnimatedButton,
    AnimatedToggle,
    CardFrame,
    ImagePreviewCard,
    SmoothScrollPage,
    open_path_in_os,
)

DEFAULT_SPECS = {
    "tree": "[50, [30, [20, None, None], [40, None, None]], [70, [60, None, None], [85, None, None]]]",
    "graph": "A -> B (4), A -> C (2), B -> C (1), B -> D (5), C -> D (8), C -> E (10), D -> E (2)",
    "table": "Algorithm | Best Case | Average Case | Space\nMerge Sort | O(n log n) | O(n log n) | O(n)\nQuick Sort | O(n log n) | O(n log n) | O(log n)\nBST Search | O(log n) | O(log n) | O(h)",
    "array": "12, 45, 67, 89, 90, 102",
}


class DsaDiagramStudioView(SmoothScrollPage):
    """Interactive DSA diagram previewer and inline tag helper."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._kind = "tree"
        self._build_ui()

    def _build_ui(self):
        lay = self.page_layout

        hdr = QHBoxLayout()
        t = QLabel("Step 4: DSA Diagram Studio & Copy Guide")
        t.setObjectName("PageTitle")
        hdr.addWidget(t)
        hdr.addStretch(1)
        b_spec = AnimatedButton("Generate 2-Page DSA Copy Reference PDF", "outline_purple")
        b_spec.clicked.connect(self._gen_specimen_pdf)
        hdr.addWidget(b_spec)
        lay.addLayout(hdr)

        split = QHBoxLayout()
        split.setSpacing(14)

        card = CardFrame(
            "Custom Hand-Drawn Diagram Generator",
            "Render Binary Trees, Directed/Undirected Graphs, Tables & 1D Arrays using your handwriting glyphs.",
            accent=Palette.PINK,
        )

        krow = QHBoxLayout()
        krow.setSpacing(12)
        kl = QLabel("Diagram Type:")
        kl.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 700; background: transparent;")
        krow.addWidget(kl)
        for k, txt in [("tree", "Binary Tree"), ("graph", "Graph"), ("table", "Table"), ("array", "1D Array")]:
            rb = QRadioButton(txt)
            rb.setChecked(k == "tree")
            rb.toggled.connect(lambda on, kind=k: on and self._switch_kind(kind))
            krow.addWidget(rb)
        krow.addStretch(1)
        card.body_layout.addLayout(krow)

        sl = QLabel("Diagram Specification:")
        sl.setStyleSheet("background: transparent;")
        card.body_layout.addWidget(sl)

        self.spec_edit = QPlainTextEdit(DEFAULT_SPECS["tree"])
        self.spec_edit.setFixedHeight(165)
        self.spec_edit.setStyleSheet(f"font-family: '{MONO_FONT}', monospace; font-size: 9.2pt;")
        card.body_layout.addWidget(self.spec_edit)

        self.comp_toggle = AnimatedToggle("Composite directly onto a blank notebook template photo", False)
        card.body_layout.addWidget(self.comp_toggle)

        t_box = QFrame()
        t_box.setObjectName("SubPanel")
        tg = QGridLayout(t_box)
        tg.setContentsMargins(12, 10, 12, 10)
        tg.setSpacing(8)
        self.tpl_cb = QComboBox()
        self.pos_x_e = QLineEdit("700")
        self.pos_y_e = QLineEdit("1000")
        tg.addWidget(QLabel("Template:"), 0, 0)
        tg.addWidget(self.tpl_cb, 0, 1, 1, 3)
        tg.addWidget(QLabel("X (px):"), 1, 0)
        tg.addWidget(self.pos_x_e, 1, 1)
        tg.addWidget(QLabel("Y (px):"), 1, 2)
        tg.addWidget(self.pos_y_e, 1, 3)
        card.body_layout.addWidget(t_box)

        b1 = QHBoxLayout()
        b1.setSpacing(8)
        b_rend = AnimatedButton("Render Diagram Preview", "success")
        b_rend.clicked.connect(self._render_custom)
        b_copy = AnimatedButton("Copy Inline [TAG] for Docs", "outline_cyan")
        b_copy.clicked.connect(self._copy_tag)
        b1.addWidget(b_rend)
        b1.addWidget(b_copy)
        b1.addStretch(1)
        card.body_layout.addLayout(b1)

        b2 = QHBoxLayout()
        b2.setSpacing(8)
        b_all = AnimatedButton("Generate All 4 Built-In Demo PNGs", "primary")
        b_all.clicked.connect(self._render_all_demos)
        b_dir = AnimatedButton("Open Demos Folder", "secondary")
        b_dir.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "output_pages" / "dsa_demos"))
        b2.addWidget(b_all)
        b2.addWidget(b_dir)
        b2.addStretch(1)
        card.body_layout.addLayout(b2)
        card.body_layout.addStretch(1)

        split.addWidget(card, 5)
        self.preview = ImagePreviewCard("DSA Diagram Preview", min_height=480)
        split.addWidget(self.preview, 5)
        lay.addLayout(split, 1)

    def _switch_kind(self, kind: str):
        self._kind = kind
        self.spec_edit.setPlainText(DEFAULT_SPECS.get(kind, ""))

    def _copy_tag(self):
        kind_u = self._kind.upper()
        body = self.spec_edit.toPlainText().strip()
        tag = f"[TABLE]\n{body}\n[/TABLE]" if (kind_u == "TABLE" and "\n" in body) else f"[{kind_u}: {body}]"
        QApplication.clipboard().setText(tag)
        self.app.append_log(f"[Clipboard] Copied {kind_u} inline tag for your .md / .docx document.")

    def _render_custom(self):
        kind = self._kind
        spec = self.spec_edit.toPlainText().strip()
        if not spec:
            QMessageBox.warning(self, "Empty Spec", "Enter a diagram specification first.")
            return

        out_dir = self.backend.workspace / "output_pages" / "dsa_demos"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_png = out_dir / f"custom_{kind}.png"
        use_tpl = self.comp_toggle.isChecked()
        tpl_path = str(self.tpl_cb.currentData() or "")
        try:
            px = int(self.pos_x_e.text().strip() or "700")
            py = int(self.pos_y_e.text().strip() or "1000")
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

        self.app.run_background_task("Generate All Demo Diagrams", lambda log: self.backend.run_script("dsa_diagram_renderer.py", ["--type", "all"], log), done)

    def _gen_specimen_pdf(self):
        out_pdf = self.backend.workspace / "output_pages" / "DSA_Handwriting_Specimen_Guide.pdf"

        def done(rc):
            if rc == 0 and out_pdf.exists():
                open_path_in_os(out_pdf)

        self.app.run_background_task("Generate 2-Page DSA Copy Guide PDF", lambda log: self.backend.run_script("generate_specimen_pdf.py", [], log), done)

    def refresh_status(self, env: EnvStatus):
        tpls = self.backend.list_template_files()
        cur = self.tpl_cb.currentData()
        self.tpl_cb.clear()
        for p in tpls:
            self.tpl_cb.addItem(p.name, str(p))
        if cur:
            idx = self.tpl_cb.findData(cur)
            if idx >= 0:
                self.tpl_cb.setCurrentIndex(idx)
