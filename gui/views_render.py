"""
Step 3 View: Render Studio
- Minimal header, Pen Ink Color swatches, AI Note Composer & Live Output Pager
- Adapts dynamically to Dark, Dracula, and Light themes
"""

import threading
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from gui.api_helper import DEFAULT_MODELS, format_text_for_notebook
from gui.backend import AppBackend, EnvStatus
from gui.theme import MONO_FONT, Palette
from gui.views_diagrams import DsaDiagramStudioView
from gui.widgets import (
    AnimatedButton,
    AnimatedToggle,
    CardFrame,
    ImagePreviewCard,
    PenColorPicker,
    SegmentedPills,
    SmoothScrollPage,
    enable_file_drop,
    open_path_in_os,
)

SAMPLE_NOTE = """Algorithms & Complexity - Quick Notes

1. Binary Search Tree Insertion
[TREE: [50, [30, [20, None, None], [40, None, None]], [70, [60, None, None], [85, None, None]]]]

2. Directed Weighted Graph
[GRAPH: A -> B (4), A -> C (2), B -> D (5), C -> D (1), C -> E (8)]

3. Time & Space Complexity Table
| Algorithm | Best Case | Average Case | Space |
| :--- | :--- | :--- | :--- |
| Merge Sort | O(n log n) | O(n log n) | O(n) |
| Quick Sort | O(n log n) | O(n log n) | O(log n) |
| BST Search | O(log n) | O(log n) | O(h) |
"""


class NoteComposerDialog(QDialog):
    """Modal dialog for composing Markdown notes with inline diagrams and optional AI API formatting."""

    _sig_ai_done = Signal(bool, str)

    def __init__(self, backend: AppBackend, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.workspace = backend.workspace
        self.saved_path: Path | None = None
        self._sig_ai_done.connect(self._on_ai_done)

        self.setWindowTitle("Quick Note & Diagram Markdown Composer")
        self.resize(800, 580)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        top = QHBoxLayout()
        lbl = QLabel("Filename (.md / .txt):")
        lbl.setObjectName("AccentHeading")
        self.name_edit = QLineEdit("quick_notes.md")
        top.addWidget(lbl)
        top.addWidget(self.name_edit, 1)

        self.ai_btn = AnimatedButton("Clean / Format with AI API", "secondary", compact=True)
        self.ai_btn.clicked.connect(self._format_with_ai)
        top.addWidget(self.ai_btn)
        lay.addLayout(top)

        tip = QLabel(
            "Include [TREE: ...], [GRAPH: ...], [ARRAY: ...] or Markdown | Pipe | Tables | anywhere, "
            "or paste raw notes and click 'Clean / Format with AI API'."
        )
        tip.setObjectName("MutedText")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        self.editor = QPlainTextEdit()
        self.editor.setPlainText(SAMPLE_NOTE)
        self.editor.setStyleSheet(f"font-family: '{MONO_FONT}', monospace; font-size: 9.5pt;")
        lay.addWidget(self.editor, 1)

        bot = QHBoxLayout()
        self.ai_lbl = QLabel("")
        self.ai_lbl.setObjectName("MutedText")
        bot.addWidget(self.ai_lbl, 1)
        cancel_btn = AnimatedButton("Cancel", "secondary")
        cancel_btn.clicked.connect(self.reject)
        save_btn = AnimatedButton("Save to input_pdfs & Select", "success")
        save_btn.clicked.connect(self._on_save)
        bot.addWidget(cancel_btn)
        bot.addWidget(save_btn)
        lay.addLayout(bot)

    def _format_with_ai(self):
        cfg = self.backend.config
        prov = cfg.get("api_provider", "")
        key = cfg.get("api_key", "")
        model = cfg.get("api_model", "") or DEFAULT_MODELS.get(prov, "")
        base = cfg.get("api_base_url", "")
        if not prov or (not key and prov != "ollama"):
            QMessageBox.information(
                self,
                "AI API Not Configured",
                "Add a Gemini, OpenAI, or Ollama API setting under Settings -> Optional AI API Integration first.",
            )
            return
        raw = self.editor.toPlainText().strip()
        if not raw:
            return
        self.ai_btn.setEnabled(False)
        self.ai_lbl.setText(f"Formatting with {prov} ({model})...")

        def worker():
            try:
                out = format_text_for_notebook(prov, key, model, raw, base)
                self._sig_ai_done.emit(True, out)
            except Exception as exc:
                self._sig_ai_done.emit(False, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_done(self, ok: bool, payload: str):
        self.ai_btn.setEnabled(True)
        if ok:
            self.editor.setPlainText(payload)
            self.ai_lbl.setText("Formatted cleanly for notebook rendering.")
            self.ai_lbl.setObjectName("SuccessText")
        else:
            self.ai_lbl.setText(f"API error: {payload}")
            self.ai_lbl.setObjectName("WarnText")
        self.ai_lbl.style().unpolish(self.ai_lbl)
        self.ai_lbl.style().polish(self.ai_lbl)

    def _on_save(self):
        name = self.name_edit.text().strip() or "quick_note.md"
        if "." not in name:
            name += ".md"
        out_p = self.workspace / "input_pdfs" / name
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(self.editor.toPlainText(), encoding="utf-8")
        self.saved_path = out_p
        self.accept()


class DiagramBuilderDialog(QDialog):
    """Unified Graphs, Trees, Tables & Arrays builder/previewer accessible directly inside Render Studio."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.setWindowTitle("Graphs, Trees, Tables & Arrays Builder")
        self.resize(980, 680)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        self.studio = DsaDiagramStudioView(backend, app_ctrl, embedded=True, parent=self)
        self.studio.refresh_status(self.backend.probe_environment())
        lay.addWidget(self.studio, 1)

        bot = QHBoxLayout()
        tip = QLabel("Tip: Render Studio automatically recognizes PDF tables, edge graphs & trees in your document; use this tool for manual previews or Photo -> Diagram AI extraction.")
        tip.setObjectName("MutedText")
        tip.setWordWrap(True)
        bot.addWidget(tip, 1)
        b_cls = AnimatedButton("Close", "secondary")
        b_cls.clicked.connect(self.accept)
        bot.addWidget(b_cls)
        lay.addLayout(bot)


class RenderStudioView(SmoothScrollPage):
    """Assignment rendering view with dual-pen ink swatches, fine-tuning sliders, live strip preview & batch queue."""

    _sig_strip_ready = Signal(str)

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        cfg = self.backend.config
        self._rendered_pages: list[Path] = []
        self._page_idx = 0
        self._last_output_pdf: Path | None = None
        self._diagram_dialog: DiagramBuilderDialog | None = None
        self._heading_pen_mode = str(cfg.get("last_heading_pen_mode", "same"))
        self._engine_mode = str(cfg.get("last_engine", "glyph"))
        self._ckpt_mode = str(cfg.get("last_option_b_ckpt", "auto"))
        self._diagram_mode = str(cfg.get("last_diagram_mode", "auto"))
        self._strip_busy = False
        self._strip_pending = False
        self._strip_timer = QTimer(self)
        self._strip_timer.setSingleShot(True)
        self._strip_timer.setInterval(260)
        self._strip_timer.timeout.connect(self._compute_live_strip)
        self._sig_strip_ready.connect(self._on_strip_ready)
        self._build_ui()

    def _build_ui(self):
        lay = self.page_layout
        cfg = self.backend.config

        # Clean Reference Header
        hdr = QHBoxLayout()
        h_left = QVBoxLayout()
        h_left.setSpacing(2)
        t = QLabel("Create Handwritten PDF")
        t.setObjectName("PageTitle")
        sub = QLabel("Pick your document, choose pen ink & size, preview a sample line, and generate your PDF.")
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        h_left.addWidget(t)
        h_left.addWidget(sub)
        hdr.addLayout(h_left, 1)

        b_note = AnimatedButton("Quick Note / AI Format", "secondary")
        b_note.clicked.connect(self._open_note_composer)
        hdr.addWidget(b_note)
        b_diag = AnimatedButton("Diagram & Table Builder...", "secondary")
        b_diag.clicked.connect(self.open_diagram_builder)
        hdr.addWidget(b_diag)
        lay.addLayout(hdr)

        split = QHBoxLayout()
        split.setSpacing(14)

        left_w = QVBoxLayout()
        left_w.setSpacing(12)

        self.doc_card = CardFrame(
            "1. Choose Document (.docx, .pdf, .txt, .md)",
            "Pick an assignment file or drag & drop it here.",
            badge_text="0 DOCS",
        )

        pick_row = QHBoxLayout()
        pick_row.setSpacing(8)
        self.doc_combo = QComboBox()
        self.doc_combo.setEditable(True)
        self.doc_combo.setMinimumWidth(140)
        self.doc_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.doc_combo.currentIndexChanged.connect(self._on_doc_combo_changed)
        b_br = AnimatedButton("Browse...", "secondary")
        b_br.clicked.connect(self._browse_doc)
        b_in_dir = AnimatedButton("Folder", "ghost", compact=True)
        b_in_dir.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "input_pdfs"))
        pick_row.addWidget(self.doc_combo, 1)
        pick_row.addWidget(b_br)
        pick_row.addWidget(b_in_dir)
        self.doc_card.body_layout.addLayout(pick_row)

        # Document Graphs, Trees & Tables Selector (Auto / Force / Skip) directly alongside the document picker
        diag_lbl = QLabel("Document Graphs, Trees & Tables:")
        diag_lbl.setObjectName("AccentHeading")
        self.doc_card.body_layout.addWidget(diag_lbl)
        self.diagram_mode_pills = SegmentedPills(
            [
                ("auto", "Auto-Detect"),
                ("force", "Has Graphs / Tables"),
                ("off", "Text Only"),
            ],
            initial=self._diagram_mode,
        )
        self.diagram_mode_pills.selectionChanged.connect(lambda m: setattr(self, "_diagram_mode", m))
        self.doc_card.body_layout.addWidget(self.diagram_mode_pills)

        left_w.addWidget(self.doc_card)
        enable_file_drop(self.doc_card, (".docx", ".pdf", ".txt", ".md"), self._on_docs_dropped)

        # Options card
        opt_card = CardFrame("2. Pen Ink & Writing Style", "Tune color, size, spacing, and optional page effects.")

        # Conditional Engine / Checkpoint Switcher
        self.engine_box = QFrame()
        self.engine_box.setObjectName("SubPanel")
        eb_l = QVBoxLayout(self.engine_box)
        eb_l.setContentsMargins(10, 8, 10, 8)
        eb_l.setSpacing(4)

        # Only shown when BOTH Option A + Option B (Dual Suite) are enabled in Setup
        self.synth_switch_wrap = QWidget()
        sw_l = QVBoxLayout(self.synth_switch_wrap)
        sw_l.setContentsMargins(0, 0, 0, 4)
        sw_l.setSpacing(4)
        eb_lbl = QLabel("Word Synthesis Engine:")
        eb_lbl.setObjectName("AccentHeading")
        sw_l.addWidget(eb_lbl)
        self.engine_pills = SegmentedPills(
            [("glyph", "Option A: Glyphs"), ("diffusion", "Option B: DiffusionPen AI")],
            initial=self._engine_mode,
        )
        self.engine_pills.selectionChanged.connect(self._on_engine_mode_changed)
        sw_l.addWidget(self.engine_pills)
        eb_l.addWidget(self.synth_switch_wrap)

        self.ckpt_box = QWidget()
        ck_l = QVBoxLayout(self.ckpt_box)
        ck_l.setContentsMargins(0, 0, 0, 0)
        ck_l.setSpacing(3)
        ck_lbl = QLabel("Option B Weights:")
        ck_lbl.setObjectName("AccentHeading")
        ck_l.addWidget(ck_lbl)
        self.ckpt_pills = SegmentedPills(
            [("auto", "Auto Best"), ("iam", "Base IAM + Style"), ("finetuned", "Fine-Tuned")],
            initial=self._ckpt_mode,
        )
        self.ckpt_pills.selectionChanged.connect(self._on_ckpt_mode_changed)
        ck_l.addWidget(self.ckpt_pills)
        self.ckpt_box.setVisible(self._engine_mode == "diffusion")
        eb_l.addWidget(self.ckpt_box)

        opt_card.body_layout.addWidget(self.engine_box)

        # Single Pen vs Dual Pen (Headings + Body)
        ink_hdr = QHBoxLayout()
        self.ink_mode_pills = SegmentedPills(
            [("same", "Single Ink Color"), ("dual", "Heading + Body Dual Ink")],
            initial=self._heading_pen_mode,
        )
        self.ink_mode_pills.selectionChanged.connect(self._on_heading_mode_changed)
        ink_hdr.addWidget(self.ink_mode_pills)
        opt_card.body_layout.addLayout(ink_hdr)

        self.pen_lbl = QLabel("Pen Ink Color:")
        self.pen_lbl.setObjectName("AccentHeading")
        opt_card.body_layout.addWidget(self.pen_lbl)
        self.pen_picker = PenColorPicker(initial=cfg.get("last_pen_color", "original"))
        self.pen_picker.colorChanged.connect(lambda _c: self._schedule_live_strip())
        opt_card.body_layout.addWidget(self.pen_picker)

        self.heading_pen_box = QFrame()
        self.heading_pen_box.setStyleSheet("background: transparent;")
        hp_l = QVBoxLayout(self.heading_pen_box)
        hp_l.setContentsMargins(0, 2, 0, 2)
        hp_l.setSpacing(4)
        hp_lbl = QLabel("Heading Pen Color (Subtitles, Titles & Underlines):")
        hp_lbl.setObjectName("AccentHeading")
        hp_l.addWidget(hp_lbl)
        self.heading_pen_picker = PenColorPicker(initial=cfg.get("last_heading_pen_color", "black"))
        self.heading_pen_picker.colorChanged.connect(lambda _c: self._schedule_live_strip())
        hp_l.addWidget(self.heading_pen_picker)
        opt_card.body_layout.addWidget(self.heading_pen_box)
        self._sync_heading_pen_ui()

        form = QFormLayout()
        form.setSpacing(8)
        self.output_name_e = QLineEdit("final_handwritten.pdf")
        self.date_e = QLineEdit(cfg.get("last_date", ""))
        self.date_e.setPlaceholderText("Optional date for top header (e.g. 12/11/2026)")

        form.addRow("Output PDF Name:", self.output_name_e)
        form.addRow("Header Date:", self.date_e)
        opt_card.body_layout.addLayout(form)

        # Fine-Tuning 2x2 Sliders
        tune_box = QFrame()
        tune_box.setObjectName("SubPanel")
        t_grid = QGridLayout(tune_box)
        t_grid.setContentsMargins(10, 8, 10, 8)
        t_grid.setHorizontalSpacing(14)
        t_grid.setVerticalSpacing(6)

        self.sl_size, lbl_sz = self._make_slider(75, 130, int(round(float(cfg.get("last_cap_scale", 1.0)) * 100)), lambda v: f"{v}%")
        self.sl_space, lbl_sp = self._make_slider(70, 145, int(round(float(cfg.get("last_spacing_scale", 1.0)) * 100)), lambda v: f"{v}%")
        self.sl_dark, lbl_dk = self._make_slider(70, 125, int(round(float(cfg.get("last_ink_opacity", 1.0)) * 100)), lambda v: f"{v}%")
        self.sl_slant, lbl_sl = self._make_slider(-30, 30, int(round(float(cfg.get("last_slant_offset", 0.0)) * 10)), lambda v: f"{v / 10.0:+.1f}°")

        for row_i, col_i, title_s, sl, val_l in [
            (0, 0, "Letter Size", self.sl_size, lbl_sz),
            (0, 1, "Word Spacing", self.sl_space, lbl_sp),
            (1, 0, "Ink Darkness", self.sl_dark, lbl_dk),
            (1, 1, "Tilt / Slant", self.sl_slant, lbl_sl),
        ]:
            cell = QVBoxLayout()
            cell.setSpacing(2)
            hl = QHBoxLayout()
            nm = QLabel(title_s)
            nm.setObjectName("MutedText")
            nm.setStyleSheet("font-size: 8.8pt; background: transparent;")
            hl.addWidget(nm)
            hl.addStretch(1)
            hl.addWidget(val_l)
            cell.addLayout(hl)
            cell.addWidget(sl)
            t_grid.addLayout(cell, row_i, col_i)
        opt_card.body_layout.addWidget(tune_box)

        # Collapsible More Options drawer keeps the default view clean and beginner-friendly
        self._more_opts_open = False
        self.more_opts_btn = AnimatedButton("More Page & Realism Options  v", "ghost", compact=True)
        self.more_opts_btn.clicked.connect(self._toggle_more_options)
        opt_card.body_layout.addWidget(self.more_opts_btn)

        self.more_opts_wrap = QFrame()
        self.more_opts_wrap.setObjectName("SubPanel")
        mo_l = QVBoxLayout(self.more_opts_wrap)
        mo_l.setContentsMargins(12, 10, 12, 10)
        mo_l.setSpacing(8)

        adv_form = QFormLayout()
        adv_form.setSpacing(8)
        self.r_style_cb = QComboBox()
        self.r_style_cb.addItem("mix (Auto-cycle variations)", "mix")
        self.r_style_cb.addItem("print (Clean strokes)", "print")
        self.r_style_cb.addItem("hook (Connected tails)", "hook")
        self.r_style_cb.addItem("cursive (Fluid strokes)", "cursive")
        idx = self.r_style_cb.findData(cfg.get("last_r_style", "mix"))
        if idx >= 0:
            self.r_style_cb.setCurrentIndex(idx)
        self.r_style_cb.currentIndexChanged.connect(lambda _i: self._schedule_live_strip())

        cov_row = QHBoxLayout()
        cov_row.setSpacing(6)
        self.cover_e = QLineEdit("Auto-detect (*cover*)")
        b_cov = AnimatedButton("Browse", "secondary", compact=True)
        b_cov.clicked.connect(self._browse_cover)
        cov_row.addWidget(self.cover_e, 1)
        cov_row.addWidget(b_cov)

        self.start_line_e = QLineEdit("")
        self.start_line_e.setPlaceholderText("Auto-detect (0-25)")

        seq_row = QHBoxLayout()
        seq_row.setSpacing(8)
        self.seq_lbl = QLabel("Right -> Left Loop")
        self.seq_lbl.setObjectName("AccentHeading")
        b_seq_cfg = AnimatedButton("Change Order", "ghost", compact=True)
        b_seq_cfg.clicked.connect(lambda: self.app.show_view("templates"))
        seq_row.addWidget(self.seq_lbl)
        seq_row.addWidget(b_seq_cfg)
        seq_row.addStretch(1)

        adv_form.addRow("Variation Style:", self.r_style_cb)
        adv_form.addRow("Cover Page (P1):", cov_row)
        adv_form.addRow("Start Line P1:", self.start_line_e)
        adv_form.addRow("Page Order:", seq_row)
        mo_l.addLayout(adv_form)

        sep = QFrame()
        sep.setObjectName("HairlineDivider")
        sep.setFixedHeight(1)
        mo_l.addWidget(sep)

        self.t_scanner = AnimatedToggle("Scanner Clean White-Paper Mode (Flat PDF)", bool(cfg.get("last_scanner_mode", False)))
        self.t_scanner.toggled.connect(lambda _b: self._schedule_live_strip())
        self.t_clean_date = AnimatedToggle("Erase Printed 'Date ____' Label", bool(cfg.get("last_clean_printed_date", False)))
        self.t_page_nums = AnimatedToggle("Add Corner Page Numbers (Page 1, Page 2...)", bool(cfg.get("last_page_numbers", False)))
        self.t_optics = AnimatedToggle("Mobile Optics (Lens Vignette + Spiral Shadow)", bool(cfg.get("last_optics", True)))
        self.t_fatigue = AnimatedToggle("Progressive Hand Fatigue (Slant & Spacing Drift)", bool(cfg.get("last_fatigue", True)))
        self.t_correction = AnimatedToggle("Authentic Human Typo Slip & Strike-Through", bool(cfg.get("last_correction", True)))

        for tog in (self.t_scanner, self.t_clean_date, self.t_page_nums, self.t_optics, self.t_fatigue, self.t_correction):
            mo_l.addWidget(tog)

        self.more_opts_wrap.setVisible(False)
        opt_card.body_layout.addWidget(self.more_opts_wrap)

        left_w.addWidget(opt_card)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        self.render_cta = AnimatedButton("Generate Handwritten PDF", "primary")
        self.render_cta.setMinimumHeight(42)
        self.render_cta.clicked.connect(self._start_render)
        b_batch = AnimatedButton("Batch Queue...", "secondary")
        b_batch.setMinimumHeight(42)
        b_batch.clicked.connect(self._batch_render)
        cta_row.addWidget(self.render_cta, 1)
        cta_row.addWidget(b_batch)
        left_w.addLayout(cta_row)
        left_w.addStretch(1)

        split.addLayout(left_w, 5)

        # Right column: Live 1-Line Strip + Clean Page Bar + Full Preview Card
        right_w = QVBoxLayout()
        right_w.setSpacing(10)

        strip_card = QFrame()
        strip_card.setObjectName("CardFrame")
        st_l = QVBoxLayout(strip_card)
        st_l.setContentsMargins(12, 10, 12, 10)
        st_l.setSpacing(6)

        st_top = QHBoxLayout()
        st_top.setSpacing(8)
        st_title = QLabel("Live 1-Line Style Strip")
        st_title.setObjectName("AccentHeading")
        self.strip_text_e = QLineEdit("Complexity O(n^2) with H_2O & **bold ink**.")
        self.strip_text_e.textChanged.connect(lambda _t: self._schedule_live_strip())
        b_ref_st = AnimatedButton("Preview", "ghost", compact=True)
        b_ref_st.clicked.connect(self._compute_live_strip)
        st_top.addWidget(st_title)
        st_top.addWidget(self.strip_text_e, 1)
        st_top.addWidget(b_ref_st)
        st_l.addLayout(st_top)

        self.strip_lbl = QLabel("Adjust sliders or pen color to preview live...")
        self.strip_lbl.setFixedHeight(78)
        self.strip_lbl.setMinimumWidth(180)
        self.strip_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.strip_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.strip_lbl.setObjectName("MutedText")
        self.strip_lbl.setStyleSheet(f"background-color: {Palette.INPUT_BG}; border: 1px solid {Palette.BORDER}; border-radius: 7px;")
        st_l.addWidget(self.strip_lbl)
        right_w.addWidget(strip_card)

        nav = QFrame()
        nav.setObjectName("CardFrame")
        nav_l = QHBoxLayout(nav)
        nav_l.setContentsMargins(12, 9, 12, 9)
        nav_l.setSpacing(8)

        b_prev = AnimatedButton("< Prev", "secondary", compact=True)
        b_prev.clicked.connect(lambda: self._step_page(-1))
        self.page_lbl = QLabel("No pages yet")
        self.page_lbl.setObjectName("AccentHeading")
        b_next = AnimatedButton("Next >", "secondary", compact=True)
        b_next.clicked.connect(lambda: self._step_page(1))

        nav_l.addWidget(b_prev)
        nav_l.addWidget(self.page_lbl)
        nav_l.addWidget(b_next)
        nav_l.addStretch(1)

        b_open_pdf = AnimatedButton("Open PDF", "primary", compact=True)
        b_open_pdf.clicked.connect(self._open_compiled_pdf)
        b_open_out = AnimatedButton("Folder", "secondary", compact=True)
        b_open_out.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "output_pages"))
        nav_l.addWidget(b_open_pdf)
        nav_l.addWidget(b_open_out)
        right_w.addWidget(nav)

        self.page_preview = ImagePreviewCard("Page Preview", min_height=430)
        right_w.addWidget(self.page_preview, 1)

        split.addLayout(right_w, 6)
        lay.addLayout(split, 1)

    def _make_slider(self, mn: int, mx: int, val: int, fmt_fn):
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(mn, mx)
        sl.setValue(max(mn, min(mx, val)))
        ro = QLabel(fmt_fn(sl.value()))
        ro.setStyleSheet(f"font-family: '{MONO_FONT}', monospace; font-size: 8pt; background: transparent;")
        sl.valueChanged.connect(lambda v: (ro.setText(fmt_fn(v)), self._schedule_live_strip()))
        return sl, ro

    def _toggle_more_options(self):
        self._more_opts_open = not self._more_opts_open
        self.more_opts_wrap.setVisible(self._more_opts_open)
        self.more_opts_btn.setText(
            "Hide Page & Realism Options  ^" if self._more_opts_open else "More Page & Realism Options  v"
        )

    def _on_heading_mode_changed(self, mode: str):
        self._heading_pen_mode = mode
        self._sync_heading_pen_ui()
        self._schedule_live_strip()

    def _sync_heading_pen_ui(self):
        is_dual = (self._heading_pen_mode == "dual")
        self.pen_lbl.setText("Body Pen Color:" if is_dual else "Pen Ink Color:")
        self.heading_pen_box.setVisible(is_dual)

    def _on_engine_mode_changed(self, mode: str):
        self._engine_mode = mode
        self.backend.config["last_engine"] = mode
        self.backend.save_config()
        if hasattr(self, "ckpt_box"):
            self.ckpt_box.setVisible(mode == "diffusion")
        self._schedule_live_strip()
        self.app.refresh_all_views()

    def _on_ckpt_mode_changed(self, mode: str):
        self._ckpt_mode = mode
        self.backend.config["last_option_b_ckpt"] = mode
        self.backend.save_config()
        self._schedule_live_strip()

    def _on_docs_dropped(self, paths: list[str]):
        if not paths:
            return
        imported = self.backend.import_files_to(paths, "input_pdfs")
        self.app.refresh_all_views()
        if imported:
            self._select_doc_in_combo(imported[0])
            self.app.append_log(f"[Drag & Drop] Added {len(imported)} document(s) to input_pdfs/.")

    def _schedule_live_strip(self):
        if hasattr(self, "_strip_timer"):
            self._strip_timer.start()

    def _resolved_engine_mode(self, env: EnvStatus) -> str:
        has_opt_b = bool(env.option_b_ready and env.show_option_b)
        if has_opt_b and not env.show_option_a:
            return "diffusion"
        if has_opt_b and env.show_option_a:
            return self._engine_mode if self._engine_mode in ("glyph", "diffusion") else "diffusion"
        return "glyph"

    def _compute_live_strip(self):
        if self._strip_busy:
            self._strip_pending = True
            return
        env = self.backend.probe_environment()
        if env.total_glyphs == 0 or env.templates_count == 0 or not env.option_a_ready:
            return

        self._strip_busy = True
        self._strip_pending = False
        sample_txt = self.strip_text_e.text().strip() or "Sample handwriting text"
        pen_color = self.pen_picker.color()
        heading_col = self.heading_pen_picker.color() if self._heading_pen_mode == "dual" else ""
        cap_sc = round(self.sl_size.value() / 100.0, 2)
        sp_sc = round(self.sl_space.value() / 100.0, 2)
        ink_op = round(self.sl_dark.value() / 100.0, 2)
        slant_off = round(self.sl_slant.value() / 10.0, 1)
        scan_mode = self.t_scanner.isChecked()
        r_style = str(self.r_style_cb.currentData() or "mix")
        eng_mode = self._resolved_engine_mode(env)
        out_png = self.backend.cache_dir / "live_preview_strip.png"

        def worker():
            out_s = ""
            try:
                res_p = self.backend.render_preview_strip(
                    preview_line=sample_txt,
                    preview_out=out_png,
                    pen_color=pen_color,
                    heading_pen_color=heading_col,
                    cap_scale=cap_sc,
                    word_spacing_scale=sp_sc,
                    ink_opacity=ink_op,
                    slant_offset=slant_off,
                    scanner_mode=scan_mode,
                    r_style=r_style,
                    engine_mode=eng_mode,
                    ckpt_mode=self._ckpt_mode,
                )
                if res_p is not None and res_p.exists():
                    out_s = str(res_p)
            finally:
                self._sig_strip_ready.emit(out_s)

        threading.Thread(target=worker, daemon=True).start()

    def _on_strip_ready(self, png_path: str):
        self._strip_busy = False
        if png_path and Path(png_path).exists():
            pm = QPixmap(png_path)
            if not pm.isNull():
                target_w = max(240, self.strip_lbl.width() - 12)
                scaled = pm.scaled(target_w, 72, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                self.strip_lbl.setPixmap(scaled)
        if self._strip_pending:
            self._strip_pending = False
            self._compute_live_strip()

    def _on_doc_combo_changed(self, idx: int):
        data = self.doc_combo.itemData(idx)
        if data:
            self.output_name_e.setText(f"{Path(data).stem}_handwritten.pdf")

    def _selected_doc_path(self) -> str:
        idx = self.doc_combo.currentIndex()
        data = self.doc_combo.itemData(idx) if idx >= 0 else None
        txt = self.doc_combo.currentText().strip()
        if data and (Path(data).name in txt or txt == str(data)):
            return str(data)
        return txt

    def _browse_doc(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Assignment or Notes Document",
            str(self.backend.workspace),
            "Documents (*.docx *.pdf *.txt *.md);;All Files (*.*)",
        )
        if path:
            imported = self.backend.import_files_to([path], "input_pdfs")
            self.app.refresh_all_views()
            if imported:
                self._select_doc_in_combo(imported[0])

    def _select_doc_in_combo(self, p: Path):
        for i in range(self.doc_combo.count()):
            if str(self.doc_combo.itemData(i)) == str(p):
                self.doc_combo.setCurrentIndex(i)
                self.output_name_e.setText(f"{p.stem}_handwritten.pdf")
                return
        self.doc_combo.setCurrentText(str(p))
        self.output_name_e.setText(f"{p.stem}_handwritten.pdf")

    def _browse_cover(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Pre-Written Page 1 Cover Photo",
            str(self.backend.workspace / "data" / "blank_templates"),
            "Images (*.jpg *.jpeg *.png *.bmp);;All Files (*.*)",
        )
        if path:
            self.cover_e.setText(path)

    def _open_note_composer(self):
        dlg = NoteComposerDialog(self.backend, self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.saved_path:
            self.app.append_log(f"[Composer] Saved note to {dlg.saved_path}")
            self.app.refresh_all_views()
            self._select_doc_in_combo(dlg.saved_path)

    def open_diagram_builder(self, show_modal: bool = True):
        if self._diagram_dialog is None:
            self._diagram_dialog = DiagramBuilderDialog(self.backend, self.app, parent=self)
        else:
            self._diagram_dialog.studio.refresh_status(self.backend.probe_environment())
        if show_modal:
            self._diagram_dialog.exec()
        return self._diagram_dialog

    def _build_page_sequence_arg(self) -> str:
        mode = self.backend.config.get("template_sequence_mode", "auto_rl")
        order = self.backend.config.get("custom_template_order", [])
        if mode == "custom" and order:
            return ",".join(order)
        if mode == "auto_lr":
            return "auto_lr"
        return "auto_rl"

    def _ensure_render_prereqs(self, env: EnvStatus) -> bool:
        if not env.option_a_ready:
            if QMessageBox.question(self, "Packages Needed", "Option A dependencies aren't installed yet.\nOpen Setup / Settings to download them?") == QMessageBox.StandardButton.Yes:
                self.app.show_view("setup")
            return False

        if env.total_glyphs == 0:
            if QMessageBox.question(self, "No Glyphs Extracted", "Your glyph bank (data/user_glyphs/) is empty.\nGo to Step 1 to set up your calibration sheet first?") == QMessageBox.StandardButton.Yes:
                self.app.show_view("collect")
            return False

        if env.templates_count == 0:
            if QMessageBox.question(self, "No Blank Templates", "data/blank_templates/ is empty.\nAuto-generate clean digital ruled paper (Left + Right) now?") == QMessageBox.StandardButton.Yes:
                self.backend.generate_clean_ruled_templates()
                self.app.refresh_all_views()
            else:
                self.app.show_view("templates")
                return False
        return True

    def _collect_render_args(self, doc_val: str, out_path: Path, env: EnvStatus) -> list[str]:
        r_style_val = str(self.r_style_cb.currentData() or "mix")
        pen_color = self.pen_picker.color()
        heading_col = self.heading_pen_picker.color() if self._heading_pen_mode == "dual" else ""
        eng_mode = self._resolved_engine_mode(env)
        cap_sc = round(self.sl_size.value() / 100.0, 2)
        sp_sc = round(self.sl_space.value() / 100.0, 2)
        ink_op = round(self.sl_dark.value() / 100.0, 2)
        slant_off = round(self.sl_slant.value() / 10.0, 1)
        page_seq = self._build_page_sequence_arg()

        args = [
            "--output", str(out_path),
            "--r_style", r_style_val,
            "--pen_color", pen_color,
            "--engine", eng_mode,
            "--ckpt_mode", self._ckpt_mode,
            "--diagram_mode", self._diagram_mode,
            "--cap_scale", f"{cap_sc:.2f}",
            "--word_spacing_scale", f"{sp_sc:.2f}",
            "--ink_opacity", f"{ink_op:.2f}",
            "--slant_offset", f"{slant_off:.1f}",
            "--page_sequence", page_seq,
        ]
        if heading_col:
            args.extend(["--heading_pen_color", heading_col])
        if doc_val:
            args.extend(["--pdf", doc_val])

        date_s = self.date_e.text().strip()
        if date_s:
            args.extend(["--date", date_s])

        cov_s = self.cover_e.text().strip()
        if cov_s and not cov_s.startswith("Auto-detect") and cov_s.lower() != "none":
            args.extend(["--cover_template", cov_s])

        sl_s = self.start_line_e.text().strip()
        if sl_s:
            args.extend(["--start_line_p1", sl_s])

        if self.t_scanner.isChecked():
            args.append("--scanner_mode")
        if self.t_clean_date.isChecked():
            args.append("--clean_printed_date")
        if self.t_page_nums.isChecked():
            args.append("--page_numbers")
        if not self.t_optics.isChecked():
            args.append("--no_optics")
        if not self.t_fatigue.isChecked():
            args.append("--no_fatigue")
        if not self.t_correction.isChecked():
            args.append("--no_correction")

        self.backend.config.update({
            "last_r_style": r_style_val,
            "last_pen_color": pen_color,
            "last_heading_pen_mode": self._heading_pen_mode,
            "last_heading_pen_color": self.heading_pen_picker.color(),
            "last_engine": eng_mode,
            "last_option_b_ckpt": self._ckpt_mode,
            "last_diagram_mode": self._diagram_mode,
            "last_cap_scale": cap_sc,
            "last_spacing_scale": sp_sc,
            "last_ink_opacity": ink_op,
            "last_slant_offset": slant_off,
            "last_scanner_mode": self.t_scanner.isChecked(),
            "last_date": date_s,
            "last_clean_printed_date": self.t_clean_date.isChecked(),
            "last_page_numbers": self.t_page_nums.isChecked(),
            "last_optics": self.t_optics.isChecked(),
            "last_fatigue": self.t_fatigue.isChecked(),
            "last_correction": self.t_correction.isChecked(),
        })
        self.backend.save_config()
        return args

    def _start_render(self):
        env = self.backend.probe_environment()
        if not self._ensure_render_prereqs(env):
            return

        doc_val = self._selected_doc_path()
        out_name = self.output_name_e.text().strip() or "final_handwritten.pdf"
        if not out_name.lower().endswith(".pdf"):
            out_name += ".pdf"
        out_rel = out_name if ("/" in out_name or "\\" in out_name) else f"output_pages/{out_name}"
        out_path = Path(out_rel)
        if not out_path.is_absolute():
            out_path = (self.backend.workspace / out_rel).resolve()

        args = self._collect_render_args(doc_val, out_path, env)

        def done(rc):
            self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
            self.app.refresh_all_views()
            if rc == 0:
                self._last_output_pdf = out_path
                self._load_rendered_pages_for(out_path)

        self.app.run_background_task(
            "Render Handwritten Pages",
            lambda log: self.backend.run_script("3_render_on_template.py", args, log),
            done,
        )

    def _batch_render(self):
        env = self.backend.probe_environment()
        if not self._ensure_render_prereqs(env):
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Multiple Assignments to Batch Convert",
            str(self.backend.workspace / "input_pdfs"),
            "Documents (*.docx *.pdf *.txt *.md);;All Files (*.*)",
        )
        if not paths:
            return
        imported = self.backend.import_files_to(paths, "input_pdfs")
        targets = imported or [Path(p) for p in paths]
        last_pdf = (self.backend.workspace / "output_pages" / f"{targets[-1].stem}_handwritten.pdf").resolve()

        def job(log):
            for idx, doc_p in enumerate(targets, 1):
                out_p = (self.backend.workspace / "output_pages" / f"{doc_p.stem}_handwritten.pdf").resolve()
                log(f"\n[Batch {idx}/{len(targets)}] Rendering {doc_p.name} -> {out_p.name}...")
                args = self._collect_render_args(str(doc_p), out_p, env)
                rc = self.backend.run_script("3_render_on_template.py", args, log)
                if rc != 0:
                    return rc
            return 0

        def done(rc):
            self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
            self.app.refresh_all_views()
            if rc == 0 and last_pdf.exists():
                self._last_output_pdf = last_pdf
                self._load_rendered_pages_for(last_pdf)

        self.app.run_background_task(f"Batch Render ({len(targets)} Docs)", job, done)

    def _load_rendered_pages_for(self, pdf_path: Path):
        stem = pdf_path.stem
        out_dir = pdf_path.parent
        prefix = "page_" if stem == "final_handwritten" else f"{stem}_page_"
        pages = sorted(out_dir.glob(f"{prefix}*.png"))
        if pages:
            self._rendered_pages = pages
            self._page_idx = 0
            self._show_page()

    def _step_page(self, delta: int):
        if not self._rendered_pages:
            return
        self._page_idx = (self._page_idx + delta) % len(self._rendered_pages)
        self._show_page()

    def _show_page(self):
        if not self._rendered_pages:
            self.page_lbl.setText("No pages yet")
            self.page_preview.set_empty_message("Render a document to preview generated notebook pages here.")
            return
        p = self._rendered_pages[self._page_idx]
        self.page_lbl.setText(f"Page {self._page_idx + 1} / {len(self._rendered_pages)}")
        self.page_preview.load_image(p)

    def _open_compiled_pdf(self):
        target = self._last_output_pdf if (self._last_output_pdf and self._last_output_pdf.exists()) else None
        if target is None:
            pdfs = self.backend.list_output_pdfs()
            for pdf in pdfs:
                if "calibration" not in pdf.name.lower() and "specimen" not in pdf.name.lower() and "visual_guide" not in pdf.name.lower():
                    target = pdf
                    break
            if target is None and pdfs:
                target = pdfs[0]
        if target and target.exists():
            open_path_in_os(target)
        else:
            QMessageBox.information(self, "No PDF Yet", "Generate handwritten pages first.")

    def refresh_status(self, env: EnvStatus):
        has_opt_b = bool(env.option_b_ready and env.show_option_b)
        is_dual = bool(has_opt_b and env.show_option_a)
        self.engine_box.setVisible(has_opt_b)
        self.synth_switch_wrap.setVisible(is_dual)
        if has_opt_b and not env.show_option_a:
            self._engine_mode = "diffusion"
        elif is_dual:
            cfg_eng = str(self.backend.config.get("last_engine", self._engine_mode)).lower()
            if cfg_eng in ("glyph", "diffusion"):
                self._engine_mode = cfg_eng
        else:
            self._engine_mode = "glyph"
        self.engine_pills.set_value(self._engine_mode, emit_signal=False)
        cfg_ckpt = str(self.backend.config.get("last_option_b_ckpt", self._ckpt_mode)).lower()
        if cfg_ckpt in ("auto", "iam", "finetuned"):
            self._ckpt_mode = cfg_ckpt
            self.ckpt_pills.set_value(cfg_ckpt, emit_signal=False)
        if hasattr(self, "ckpt_box"):
            self.ckpt_box.setVisible(has_opt_b and self._engine_mode == "diffusion")
        if self._diagram_dialog is not None:
            self._diagram_dialog.studio.refresh_status(env)
        mode = self.backend.config.get("template_sequence_mode", "auto_rl")
        order = self.backend.config.get("custom_template_order", [])
        if mode == "custom" and order:
            self.seq_lbl.setText(f"Custom ({len(order)} steps)")
        elif mode == "auto_lr":
            self.seq_lbl.setText("Left -> Right Loop")
        else:
            self.seq_lbl.setText("Right -> Left Loop")

        docs = self.backend.list_input_documents()
        prev_data = self.doc_combo.currentData()
        self.doc_combo.blockSignals(True)
        self.doc_combo.clear()
        for p in docs:
            self.doc_combo.addItem(f"{p.name}   (input_pdfs/)", str(p))
        if docs:
            restored = False
            if prev_data:
                idx = self.doc_combo.findData(prev_data)
                if idx >= 0:
                    self.doc_combo.setCurrentIndex(idx)
                    restored = True
            if not restored:
                self.doc_combo.setCurrentIndex(0)
                self.output_name_e.setText(f"{docs[0].stem}_handwritten.pdf")
        self.doc_combo.blockSignals(False)
        if self.doc_combo.lineEdit():
            self.doc_combo.lineEdit().setCursorPosition(0)

        if self.doc_card.badge:
            self.doc_card.badge.update_badge(f"{len(docs)} DOC(S)", "green" if docs else "muted")

        if not self._rendered_pages:
            out_dir = self.backend.workspace / "output_pages"
            existing = sorted([p for p in out_dir.glob("*_page_*.png")], key=lambda p: p.stat().st_mtime, reverse=True)
            if not existing:
                existing = sorted([p for p in out_dir.glob("page_*.png")])
            if existing:
                stem = existing[0].name.split("_page_")[0]
                grouped = sorted([p for p in out_dir.glob(f"{stem}_page_*.png")]) if "_page_" in existing[0].name else existing
                self._rendered_pages = grouped
                self._page_idx = 0
                self._show_page()

        if self.strip_lbl.pixmap() is None and env.total_glyphs > 0 and env.templates_count > 0:
            self._schedule_live_strip()
