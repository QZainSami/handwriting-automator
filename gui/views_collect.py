"""
Step 1 View: Collect Handwriting & Train Your Model (PySide6 Rounded Modern UI)
- Guides user to write & photograph A-Z, a-z, 0-9, symbols & alternate styles
- Extracts transparent glyphs into data/user_glyphs/ with live rounded preview & zoom
- Accepts PDFs / photos containing the user's writings (data/raw_assignments/)
- Exposes Option B PaddleOCR + TrOCR dataset prep and DiffusionPen fine-tuning
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QRadioButton,
    QVBoxLayout,
)

from gui.backend import AppBackend, EnvStatus
from gui.theme import Palette
from gui.widgets import (
    AnimatedButton,
    AnimatedToggle,
    CardFrame,
    ImagePreviewCard,
    SmoothScrollPage,
    open_path_in_os,
)


class CollectHandwritingView(SmoothScrollPage):
    """Unified collection, calibration extraction, and Option B training studio."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._raw_paths: list[Path] = []
        self._ink_mode = "original"
        self._build_ui()

    def _find_default_sheet_photo(self) -> str:
        raw = self.backend.workspace / "data" / "raw_assignments"
        for name in ("glyph_sheet.jpg", "glyph_sheet.png", "calibration_sheet.jpg", "calibration_sheet.png"):
            p = raw / name
            if p.exists():
                return str(p)
        return ""

    def _build_ui(self):
        lay = self.page_layout

        # Top header
        hdr = QHBoxLayout()
        t = QLabel("Step 1: Your Handwriting Samples & Training")
        t.setObjectName("PageTitle")
        hdr.addWidget(t)
        hdr.addStretch(1)
        nxt = AnimatedButton("Next: Blank Templates (Optional) ->", "primary")
        nxt.clicked.connect(lambda: self.app.show_view("templates"))
        hdr.addWidget(nxt)
        lay.addLayout(hdr)

        # Checklist Banner
        tip = QFrame()
        tip.setObjectName("BannerYellow")
        tl = QVBoxLayout(tip)
        tl.setContentsMargins(18, 14, 18, 14)
        tl.setSpacing(6)
        tt = QLabel("WHAT TO PHOTOGRAPH OR UPLOAD")
        tt.setStyleSheet(f"color: {Palette.YELLOW}; font-weight: 700; font-size: 10pt; background: transparent;")
        tl.addWidget(tt)
        tb = QLabel(
            "1. Character Calibration Photo (Option A — Required for Notebook Renderer): Print or copy cleanly onto paper and take "
            "1 overhead photo containing A to Z, a to z, 0 to 9, punctuation (+ - = / . , ! ? : ; \" '), and optional alternate letter styles "
            "inside the boxes with all 4 black corner squares visible.\n"
            "2. PDFs / Photos of Your Writings (Optional / Option B): Add PDFs or 5-10 photos of your handwritten pages (~250-500 words) "
            "below to extract word crops or fine-tune DiffusionPen."
        )
        tb.setWordWrap(True)
        tb.setStyleSheet(f"color: {Palette.FOREGROUND}; line-height: 145%; background: transparent;")
        tl.addWidget(tb)
        lay.addWidget(tip)

        # Top Split: Option A Calibration Card + Preview Card
        split = QHBoxLayout()
        split.setSpacing(14)

        self.cal_card = CardFrame(
            "Option A: A-Z, a-z, 0-9 & Symbols Calibration",
            "Generate the 100-box A4 calibration sheet, fill it with your pen, then extract your glyphs from 1 photo.",
            accent=Palette.CYAN,
            badge_text="CHECKING",
        )

        self.glyph_summary_lbl = QLabel("Glyphs: 0  |  A-Z: 0  |  a-z/var: 0  |  0-9: 0  |  Sym: 0")
        self.glyph_summary_lbl.setObjectName("MonoPill")
        self.cal_card.body_layout.addWidget(self.glyph_summary_lbl)

        row_sheet = QHBoxLayout()
        row_sheet.setSpacing(8)
        b_create = AnimatedButton("1. Create 100-Box Calibration PDF", "cyan")
        b_create.clicked.connect(self._create_calibration_sheet)
        b_open_sheet = AnimatedButton("Open Sheet PDF", "outline_cyan")
        b_open_sheet.clicked.connect(lambda: self._open_or_warn(self.backend.workspace / "output_pages" / "Handwriting_Calibration_Sheet.pdf"))
        row_sheet.addWidget(b_create)
        row_sheet.addWidget(b_open_sheet)
        row_sheet.addStretch(1)
        self.cal_card.body_layout.addLayout(row_sheet)

        p_lbl = QLabel("2. Filled Calibration Sheet Photo (.jpg / .png with A-Z, a-z, 0-9 & 4 corner squares):")
        p_lbl.setWordWrap(True)
        p_lbl.setStyleSheet("background: transparent;")
        self.cal_card.body_layout.addWidget(p_lbl)

        row_pick = QHBoxLayout()
        row_pick.setSpacing(8)
        self.sheet_entry = QLineEdit(self._find_default_sheet_photo())
        self.sheet_entry.setPlaceholderText("Select or drop photo path (e.g. glyph_sheet.jpg)...")
        b_browse = AnimatedButton("Browse Photo...", "secondary")
        b_browse.clicked.connect(self._browse_sheet_photo)
        row_pick.addWidget(self.sheet_entry, 1)
        row_pick.addWidget(b_browse)
        self.cal_card.body_layout.addLayout(row_pick)

        row_ink = QHBoxLayout()
        row_ink.setSpacing(12)
        ik_lbl = QLabel("Ink Mode:")
        ik_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        row_ink.addWidget(ik_lbl)
        for val, lbl_txt in [("original", "Original Pen"), ("blue", "Blue Ballpoint"), ("black", "Black Ink")]:
            rb = QRadioButton(lbl_txt)
            rb.setChecked(val == "original")
            rb.toggled.connect(lambda on, v=val: on and setattr(self, "_ink_mode", v))
            row_ink.addWidget(rb)
        row_ink.addStretch(1)
        self.cal_card.body_layout.addLayout(row_ink)

        row_act = QHBoxLayout()
        row_act.setSpacing(8)
        b_ext = AnimatedButton("3. Extract Glyphs Into Bank", "success")
        b_ext.clicked.connect(self._extract_glyphs)
        b_grid = AnimatedButton("Preview Extracted Grid", "outline_cyan")
        b_grid.clicked.connect(self._show_extracted_preview)
        row_act.addWidget(b_ext)
        row_act.addWidget(b_grid)
        row_act.addStretch(1)
        self.cal_card.body_layout.addLayout(row_act)

        b_spec = AnimatedButton("Optional: Generate 2-Page DSA Copy Reference PDF", "outline_purple")
        b_spec.clicked.connect(self._generate_specimen_pdf)
        self.cal_card.body_layout.addWidget(b_spec, 0, Qt.AlignmentFlag.AlignLeft)

        split.addWidget(self.cal_card, 5)

        self.glyph_preview = ImagePreviewCard("Glyph / Sheet Preview", min_height=340)
        split.addWidget(self.glyph_preview, 4)
        lay.addLayout(split)

        # User Writing PDFs + Option B Trainer Card
        self.raw_card = CardFrame(
            "Your Writing PDFs & Handwritten Assignment Photos (data/raw_assignments/)",
            "Upload PDFs or photos of your handwritten assignments here. Used by Option B dataset extraction.",
            accent=Palette.ORANGE,
            badge_text="0 FILES",
        )

        raw_btns = QHBoxLayout()
        raw_btns.setSpacing(8)
        b_add_raw = AnimatedButton("Add Writing PDFs / Photos...", "orange")
        b_add_raw.clicked.connect(self._add_raw_writings)
        b_rm_raw = AnimatedButton("Remove Selected", "secondary")
        b_rm_raw.clicked.connect(self._remove_selected_raw)
        b_open_raw = AnimatedButton("Open raw_assignments Folder", "outline_cyan")
        b_open_raw.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "raw_assignments"))
        raw_btns.addWidget(b_add_raw)
        raw_btns.addWidget(b_rm_raw)
        raw_btns.addWidget(b_open_raw)
        raw_btns.addStretch(1)
        self.raw_card.body_layout.addLayout(raw_btns)

        self.raw_list = QListWidget()
        self.raw_list.setFixedHeight(130)
        self.raw_card.body_layout.addWidget(self.raw_list)

        self.optb_notice = QLabel("")
        self.optb_notice.setObjectName("MonoPill")
        self.optb_notice.setWordWrap(True)
        self.raw_card.body_layout.addWidget(self.optb_notice)

        # Two Option B subpanels
        b_row = QHBoxLayout()
        b_row.setSpacing(12)

        # Prep Dataset
        prep_box = QFrame()
        prep_box.setObjectName("SubPanel")
        pl = QVBoxLayout(prep_box)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(8)
        pt = QLabel("Option B — Step A: Auto-Crop & Transcribe (1_prepare_dataset.py)")
        pt.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 700; background: transparent;")
        pt.setWordWrap(True)
        pl.addWidget(pt)

        pg = QGridLayout()
        pg.setSpacing(6)
        self.writer_id_e = QLineEdit("writer_0")
        self.prep_device_e = QLineEdit("cuda")
        self.block_size_e = QLineEdit("25")
        self.c_val_e = QLineEdit("12")
        self.min_len_e = QLineEdit("2")
        self.max_len_e = QLineEdit("15")
        self._pair(pg, 0, 0, "Writer ID:", self.writer_id_e)
        self._pair(pg, 0, 2, "Device:", self.prep_device_e)
        self._pair(pg, 1, 0, "Block Size:", self.block_size_e)
        self._pair(pg, 1, 2, "Thresh C:", self.c_val_e)
        self._pair(pg, 2, 0, "Min Len:", self.min_len_e)
        self._pair(pg, 2, 2, "Max Len:", self.max_len_e)
        pl.addLayout(pg)

        self.prep_clean_t = AnimatedToggle("Clean existing processed_dataset first (--clean)", False)
        self.prep_demo_t = AnimatedToggle("Generate demo assignment if empty (--demo)", False)
        pl.addWidget(self.prep_clean_t)
        pl.addWidget(self.prep_demo_t)

        b_prep = AnimatedButton("Run Dataset Preparation & TrOCR", "primary")
        b_prep.clicked.connect(self._run_prepare_dataset)
        pl.addWidget(b_prep, 0, Qt.AlignmentFlag.AlignLeft)
        b_row.addWidget(prep_box, 1)

        # Fine Tune
        ft_box = QFrame()
        ft_box.setObjectName("SubPanel")
        fl = QVBoxLayout(ft_box)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(8)
        ft_t = QLabel("Option B — Step B: Fine-Tune DiffusionPen (2_finetune_model.py)")
        ft_t.setStyleSheet(f"color: {Palette.PINK}; font-weight: 700; background: transparent;")
        ft_t.setWordWrap(True)
        fl.addWidget(ft_t)

        fg = QGridLayout()
        fg.setSpacing(6)
        self.ft_stage_cb = QComboBox()
        self.ft_stage_cb.addItems(["all", "style_only", "diffusion_only"])
        self.ft_device_e = QLineEdit("cuda:0")
        self.style_epochs_e = QLineEdit("25")
        self.style_batch_e = QLineEdit("32")
        self.diff_epochs_e = QLineEdit("150")
        self.diff_batch_e = QLineEdit("16")
        self.ft_save_e = QLineEdit("finetuned_diffusionpen")
        self._pair(fg, 0, 0, "Stage:", self.ft_stage_cb)
        self._pair(fg, 0, 2, "Device:", self.ft_device_e)
        self._pair(fg, 1, 0, "Style Epochs:", self.style_epochs_e)
        self._pair(fg, 1, 2, "Style Batch:", self.style_batch_e)
        self._pair(fg, 2, 0, "UNet Epochs:", self.diff_epochs_e)
        self._pair(fg, 2, 2, "UNet Batch:", self.diff_batch_e)
        self._pair(fg, 3, 0, "Save Folder:", self.ft_save_e)
        fl.addLayout(fg)
        fl.addStretch(1)

        ft_btns = QHBoxLayout()
        ft_btns.setSpacing(8)
        b_ft = AnimatedButton("Start DiffusionPen Training", "orange")
        b_ft.clicked.connect(self._run_finetune)
        b_dl = AnimatedButton("Open Downloader", "outline_cyan")
        b_dl.clicked.connect(lambda: self.app.show_view("settings"))
        ft_btns.addWidget(b_ft)
        ft_btns.addWidget(b_dl)
        ft_btns.addStretch(1)
        fl.addLayout(ft_btns)
        b_row.addWidget(ft_box, 1)

        self.raw_card.body_layout.addLayout(b_row)
        lay.addWidget(self.raw_card)
        lay.addStretch(1)

    def _pair(self, grid: QGridLayout, r: int, c: int, label: str, widget):
        lbl = QLabel(label)
        lbl.setStyleSheet("font-size: 9pt; background: transparent;")
        grid.addWidget(lbl, r, c)
        grid.addWidget(widget, r, c + 1)

    def _create_calibration_sheet(self):
        out_pdf = self.backend.workspace / "output_pages" / "Handwriting_Calibration_Sheet.pdf"

        def done(rc):
            if rc == 0 and out_pdf.exists():
                self.app.append_log(f"[Info] Print {out_pdf}, fill A-Z / a-z / 0-9 & symbols, and photograph all 4 corner squares.")
                open_path_in_os(out_pdf)
            self.app.refresh_all_views()

        self.app.run_background_task("Create 100-Box Calibration Sheet", lambda log: self.backend.run_script("setup_glyphs.py", ["--create_sheet"], log), done)

    def _browse_sheet_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Filled Calibration Sheet Photo (A-Z, a-z, 0-9)",
            str(self.backend.workspace / "data" / "raw_assignments"),
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff *.webp);;All Files (*.*)",
        )
        if path:
            imported = self.backend.import_files_to([path], "data/raw_assignments")
            if imported:
                self.sheet_entry.setText(str(imported[0]))
                self.glyph_preview.load_image(imported[0])
            self.app.refresh_all_views()

    def _extract_glyphs(self):
        photo = self.sheet_entry.text().strip()
        if not photo or not Path(photo).exists():
            QMessageBox.warning(self, "Missing Photo", "Please browse and select your filled calibration sheet photo first.")
            return

        def done(rc):
            self.app.refresh_all_views()
            if rc == 0:
                self._show_extracted_preview()

        self.app.run_background_task(
            "Extract Personal Glyphs",
            lambda log: self.backend.run_script("setup_glyphs.py", ["--extract", photo, "--ink", self._ink_mode], log),
            done,
        )

    def _show_extracted_preview(self):
        preview = self.backend.workspace / "output_pages" / "extracted_glyphs_preview.png"
        if preview.exists():
            self.glyph_preview.load_image(preview, f"Extracted Grid ({preview.name})")
        else:
            self.glyph_preview.set_empty_message("No extracted_glyphs_preview.png yet.\nRun Extract Glyphs after selecting your calibration photo.")

    def _generate_specimen_pdf(self):
        out_pdf = self.backend.workspace / "output_pages" / "DSA_Handwriting_Specimen_Guide.pdf"

        def done(rc):
            if rc == 0 and out_pdf.exists():
                open_path_in_os(out_pdf)
            self.app.refresh_all_views()

        self.app.run_background_task("Generate 2-Page DSA Copy Reference PDF", lambda log: self.backend.run_script("generate_specimen_pdf.py", [], log), done)

    def _add_raw_writings(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select PDFs or Photos of Your Handwriting",
            str(self.backend.workspace),
            "PDFs & Images (*.pdf *.jpg *.jpeg *.png *.bmp *.tiff *.webp);;All Files (*.*)",
        )
        if paths:
            self.backend.import_files_to(paths, "data/raw_assignments")
            self.app.refresh_all_views()

    def _remove_selected_raw(self):
        row = self.raw_list.currentRow()
        if 0 <= row < len(self._raw_paths):
            target = self._raw_paths[row]
            if QMessageBox.question(self, "Remove File", f"Delete {target.name} from data/raw_assignments/?") == QMessageBox.StandardButton.Yes:
                target.unlink(missing_ok=True)
                self.app.refresh_all_views()

    def _run_prepare_dataset(self):
        env = self.backend.probe_environment()
        if not env.option_b_packages_ready or not env.weight_trocr:
            if QMessageBox.question(self, "Option B Required", "Option B packages or TrOCR weights aren't installed yet.\nOpen Settings to download Option B?") == QMessageBox.StandardButton.Yes:
                self.app.show_view("settings")
            return

        args = [
            "--writer_id", self.writer_id_e.text().strip() or "writer_0",
            "--block_size", self.block_size_e.text().strip() or "25",
            "--c_val", self.c_val_e.text().strip() or "12",
            "--padding", "4",
            "--min_len", self.min_len_e.text().strip() or "2",
            "--max_len", self.max_len_e.text().strip() or "15",
            "--device", self.prep_device_e.text().strip() or "cpu",
        ]
        if self.prep_clean_t.isChecked():
            args.append("--clean")
        if self.prep_demo_t.isChecked():
            args.append("--demo")

        self.app.run_background_task("Option B: Prepare Word Dataset", lambda log: self.backend.run_script("1_prepare_dataset.py", args, log), lambda _rc: self.app.refresh_all_views())

    def _run_finetune(self):
        env = self.backend.probe_environment()
        if not env.option_b_ready:
            if QMessageBox.question(self, "Option B Weights Needed", "DiffusionPen weights & DL stack are required.\nOpen Settings to download Option B?") == QMessageBox.StandardButton.Yes:
                self.app.show_view("settings")
            return

        args = [
            "--stage", self.ft_stage_cb.currentText(),
            "--style_epochs", self.style_epochs_e.text().strip() or "25",
            "--style_batch_size", self.style_batch_e.text().strip() or "32",
            "--diffusion_epochs", self.diff_epochs_e.text().strip() or "150",
            "--batch_size", self.diff_batch_e.text().strip() or "16",
            "--device", self.ft_device_e.text().strip() or "cuda:0",
            "--save_path", self.ft_save_e.text().strip() or "finetuned_diffusionpen",
        ]
        self.app.run_background_task("Option B: Fine-Tune DiffusionPen", lambda log: self.backend.run_script("2_finetune_model.py", args, log), lambda _rc: self.app.refresh_all_views())

    def _open_or_warn(self, p: Path):
        if p.exists():
            open_path_in_os(p)
        else:
            QMessageBox.information(self, "Not Generated Yet", f"Click Create first to generate:\n{p}")

    def refresh_status(self, env: EnvStatus):
        gc = env.glyph_counts
        self.glyph_summary_lbl.setText(
            f"Glyphs: {env.total_glyphs}  |  A-Z: {gc.get('upper', 0)}  |  a-z/var: {gc.get('lower', 0)}  |  0-9: {gc.get('digits', 0)}  |  Sym: {gc.get('symbols', 0)}"
        )
        if self.cal_card.badge:
            if env.total_glyphs >= 50:
                self.cal_card.badge.update_badge(f"READY ({env.total_glyphs} GLYPHS)", "green")
            elif env.total_glyphs > 0:
                self.cal_card.badge.update_badge(f"PARTIAL ({env.total_glyphs})", "yellow")
            else:
                self.cal_card.badge.update_badge("NEEDS CALIBRATION", "orange")

        if not self.sheet_entry.text().strip():
            def_p = self._find_default_sheet_photo()
            if def_p:
                self.sheet_entry.setText(def_p)

        preview_p = self.backend.workspace / "output_pages" / "extracted_glyphs_preview.png"
        if self.glyph_preview._current_path is None:
            if preview_p.exists():
                self.glyph_preview.load_image(preview_p)
            elif self.sheet_entry.text().strip() and Path(self.sheet_entry.text().strip()).exists():
                self.glyph_preview.load_image(Path(self.sheet_entry.text().strip()))

        self._raw_paths = self.backend.list_raw_assignment_files()
        self.raw_list.clear()
        for p in self._raw_paths:
            size_mb = p.stat().st_size / (1024 * 1024)
            self.raw_list.addItem(QListWidgetItem(f"{p.name:<38} ({size_mb:.2f} MB)"))
        if self.raw_card.badge:
            self.raw_card.badge.update_badge(f"{len(self._raw_paths)} FILE(S)", "green" if self._raw_paths else "muted")

        if not env.has_nvidia_gpu:
            self.prep_device_e.setText("cpu")
            self.ft_device_e.setText("cpu")

        if env.option_b_ready:
            self.optb_notice.setText(
                f"Option B Ready  |  Processed Words: {env.processed_words_count}  |  Fine-Tuned Checkpoint: {'Saved' if env.finetuned_ckpt_ready else 'Not trained yet'}"
            )
            self.optb_notice.setStyleSheet(f"color: {Palette.GREEN};")
        else:
            self.optb_notice.setText("Option B packages/weights aren't fully downloaded yet. You can still upload writing PDFs here and download Option B in Settings.")
            self.optb_notice.setStyleSheet(f"color: {Palette.ORANGE};")
