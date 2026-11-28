"""
Step 1 View: Collect Handwriting & Custom Variations (PySide6 Rounded Modern UI)
- Guides user to write & photograph Page 1 (79 cells: A-Z, a-z, 0-9, 17 symbols — zero alts)
  plus Page 2 (practice sentences & 2 paragraphs for rich writing training)
- Extracts transparent glyphs into data/user_glyphs/ with live rounded preview & zoom
- Custom Variations Studio: draw or upload variations for ANY letter OR ANY whole word
- Option B cards stay completely hidden until Option B is downloaded or enabled in Settings
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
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
from gui.theme import MONO_FONT, Palette
from gui.widgets import (
    AnimatedButton,
    AnimatedToggle,
    CardFrame,
    DrawingPadWidget,
    ImagePreviewCard,
    SmoothScrollPage,
    open_path_in_os,
)


class CollectHandwritingView(SmoothScrollPage):
    """Unified collection, calibration extraction, custom variations, and conditional Option B studio."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._raw_paths: list[Path] = []
        self._var_entries: list[tuple[str, str, Path]] = []
        self._ink_mode = "original"
        self._var_mode = "char"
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
        t = QLabel("Step 1: Your Handwriting Samples & Variations")
        t.setObjectName("PageTitle")
        hdr.addWidget(t)
        hdr.addStretch(1)
        nxt = AnimatedButton("Next: Blank Templates (Optional) ->", "primary")
        nxt.clicked.connect(lambda: self.app.show_view("templates"))
        hdr.addWidget(nxt)
        lay.addLayout(hdr)

        # Checklist Banner (dynamically reflects active engines)
        tip = QFrame()
        tip.setObjectName("BannerYellow")
        tl = QVBoxLayout(tip)
        tl.setContentsMargins(18, 14, 18, 14)
        tl.setSpacing(6)
        tt = QLabel("WHAT TO WRITE & UPLOAD")
        tt.setStyleSheet(f"color: {Palette.YELLOW}; font-weight: 700; font-size: 10pt; background: transparent;")
        tl.addWidget(tt)
        self.tip_body = QLabel("")
        self.tip_body.setWordWrap(True)
        self.tip_body.setStyleSheet(f"color: {Palette.FOREGROUND}; line-height: 145%; background: transparent;")
        tl.addWidget(self.tip_body)
        lay.addWidget(tip)

        # Option A Top Split: Calibration Card + Preview Card
        self.opt_a_split = QFrame()
        self.opt_a_split.setStyleSheet("background: transparent;")
        split = QHBoxLayout(self.opt_a_split)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(14)

        self.cal_card = CardFrame(
            "Option A: 2-Page Calibration & Training Sheet",
            "Page 1 extracts 79 core boxes (A-Z, a-z, 0-9, 17 symbols). Page 2 gives practice sentences & 2 paragraphs.",
            accent=Palette.CYAN,
            badge_text="CHECKING",
        )

        self.glyph_summary_lbl = QLabel("Glyphs: 0  |  A-Z: 0  |  a-z: 0  |  0-9: 0  |  Sym: 0  |  Words: 0")
        self.glyph_summary_lbl.setObjectName("MonoPill")
        self.cal_card.body_layout.addWidget(self.glyph_summary_lbl)

        row_sheet = QHBoxLayout()
        row_sheet.setSpacing(8)
        b_create = AnimatedButton("1. Create 2-Page Calibration PDF", "cyan")
        b_create.clicked.connect(self._create_calibration_sheet)
        b_open_sheet = AnimatedButton("Open Sheet PDF", "outline_cyan")
        b_open_sheet.clicked.connect(lambda: self._open_or_warn(self.backend.workspace / "output_pages" / "Handwriting_Calibration_Sheet.pdf"))
        row_sheet.addWidget(b_create)
        row_sheet.addWidget(b_open_sheet)
        row_sheet.addStretch(1)
        self.cal_card.body_layout.addLayout(row_sheet)

        p_lbl = QLabel("2. Filled Page 1 Sheet Photo (.jpg / .png with A-Z, a-z, 0-9, symbols & 4 corner squares):")
        p_lbl.setWordWrap(True)
        p_lbl.setStyleSheet("background: transparent;")
        self.cal_card.body_layout.addWidget(p_lbl)

        row_pick = QHBoxLayout()
        row_pick.setSpacing(8)
        self.sheet_entry = QLineEdit(self._find_default_sheet_photo())
        self.sheet_entry.setPlaceholderText("Select or drop Page 1 calibration photo...")
        b_browse = AnimatedButton("Browse Photo...", "secondary")
        b_browse.clicked.connect(self._browse_sheet_photo)
        row_pick.addWidget(self.sheet_entry, 1)
        row_pick.addWidget(b_browse)
        self.cal_card.body_layout.addLayout(row_pick)

        row_ink = QHBoxLayout()
        row_ink.setSpacing(12)
        ik_lbl = QLabel("Extract Mode:")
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
        b_ext = AnimatedButton("3. Extract 79 Glyphs Into Bank", "success")
        b_ext.clicked.connect(self._extract_glyphs)
        b_grid = AnimatedButton("Preview Extracted Grid", "outline_cyan")
        b_grid.clicked.connect(self._show_extracted_preview)
        row_act.addWidget(b_ext)
        row_act.addWidget(b_grid)
        row_act.addStretch(1)
        self.cal_card.body_layout.addLayout(row_act)

        b_spec = AnimatedButton("Optional: Generate 2-Page Visual Copy Guide PDF", "outline_purple")
        b_spec.clicked.connect(self._generate_specimen_pdf)
        self.cal_card.body_layout.addWidget(b_spec, 0, Qt.AlignmentFlag.AlignLeft)

        split.addWidget(self.cal_card, 5)
        self.glyph_preview = ImagePreviewCard("Glyph / Sheet Preview", min_height=340)
        split.addWidget(self.glyph_preview, 4)
        lay.addWidget(self.opt_a_split)

        # Custom Letter & Whole-Word Variations Studio (for Option A)
        self.var_card = CardFrame(
            "Custom Letter & Whole-Word Variations Studio",
            "Add multiple handwriting variants for any letter (e.g. r, g, a, T) OR any whole word (e.g. the, and, algorithm).",
            accent=Palette.PURPLE,
            badge_text="0 CUSTOM",
        )
        var_split = QHBoxLayout()
        var_split.setSpacing(14)

        v_left = QVBoxLayout()
        v_left.setSpacing(8)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        self._var_btn_grp = QButtonGroup(self)
        rb_char = QRadioButton("Single Character Variant")
        rb_word = QRadioButton("Whole Word Variant")
        rb_char.setChecked(True)
        self._var_btn_grp.addButton(rb_char)
        self._var_btn_grp.addButton(rb_word)
        rb_char.toggled.connect(lambda on: on and self._set_var_mode("char"))
        rb_word.toggled.connect(lambda on: on and self._set_var_mode("word"))
        mode_row.addWidget(rb_char)
        mode_row.addWidget(rb_word)
        mode_row.addStretch(1)
        v_left.addLayout(mode_row)

        target_row = QHBoxLayout()
        target_row.setSpacing(8)
        self.var_target_lbl = QLabel("Character:")
        self.var_target_lbl.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 600; background: transparent;")
        self.var_target_e = QLineEdit("r")
        self.var_target_e.setMaxLength(1)
        self.var_target_e.setPlaceholderText("Single letter/symbol (e.g. r, g, A, &)")
        target_row.addWidget(self.var_target_lbl)
        target_row.addWidget(self.var_target_e, 1)

        pen_w_lbl = QLabel("Stroke:")
        pen_w_lbl.setStyleSheet("font-size: 9pt; background: transparent;")
        target_row.addWidget(pen_w_lbl)
        for sz, lbl_s in [(3, "Fine"), (5, "Med"), (8, "Bold")]:
            b_sz = AnimatedButton(lbl_s, "ghost", compact=True)
            b_sz.clicked.connect(lambda _c=False, s=sz: self.sketch_pad.set_pen_width(s))
            target_row.addWidget(b_sz)
        v_left.addLayout(target_row)

        self.sketch_pad = DrawingPadWidget(width=420, height=168)
        v_left.addWidget(self.sketch_pad)

        pad_btns = QHBoxLayout()
        pad_btns.setSpacing(8)
        b_save_pad = AnimatedButton("Save Drawn Variation", "success")
        b_save_pad.clicked.connect(self._save_drawn_variation)
        b_imp_var = AnimatedButton("Or Upload Ink Image...", "outline_cyan")
        b_imp_var.clicked.connect(self._upload_variation_image)
        b_undo = AnimatedButton("Undo", "secondary", compact=True)
        b_undo.clicked.connect(self.sketch_pad.undo)
        b_clr = AnimatedButton("Clear", "secondary", compact=True)
        b_clr.clicked.connect(self.sketch_pad.clear)
        pad_btns.addWidget(b_save_pad)
        pad_btns.addWidget(b_imp_var)
        pad_btns.addStretch(1)
        pad_btns.addWidget(b_undo)
        pad_btns.addWidget(b_clr)
        v_left.addLayout(pad_btns)
        var_split.addLayout(v_left, 5)

        v_right = QVBoxLayout()
        v_right.setSpacing(8)
        vl_hdr = QLabel("Saved Custom Variations (Automatically Mixed During Rendering)")
        vl_hdr.setStyleSheet(f"color: {Palette.YELLOW}; font-size: 9pt; font-weight: 600; background: transparent;")
        v_right.addWidget(vl_hdr)

        self.var_list = QListWidget()
        self.var_list.setFixedHeight(198)
        self.var_list.currentRowChanged.connect(self._on_var_selected)
        v_right.addWidget(self.var_list)

        vr_btns = QHBoxLayout()
        vr_btns.setSpacing(8)
        b_del_var = AnimatedButton("Delete Selected Variation", "danger", compact=True)
        b_del_var.clicked.connect(self._delete_selected_variation)
        b_open_words = AnimatedButton("Open Glyphs Folder", "outline_purple", compact=True)
        b_open_words.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "user_glyphs"))
        vr_btns.addWidget(b_del_var)
        vr_btns.addWidget(b_open_words)
        vr_btns.addStretch(1)
        v_right.addLayout(vr_btns)
        var_split.addLayout(v_right, 4)

        self.var_card.body_layout.addLayout(var_split)
        lay.addWidget(self.var_card)

        # User Writing PDFs + Option B Trainer Card (HIDDEN unless Option B is installed/active)
        self.raw_card = CardFrame(
            "Option B: Your Writing PDFs & DiffusionPen Training (data/raw_assignments/)",
            "Upload many handwritten pages (~250–800+ words), auto-crop words with TrOCR, and fine-tune DiffusionPen.",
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

    def _set_var_mode(self, mode: str):
        self._var_mode = mode
        if mode == "char":
            self.var_target_lbl.setText("Character:")
            self.var_target_e.setMaxLength(1)
            if len(self.var_target_e.text()) > 1 or not self.var_target_e.text():
                self.var_target_e.setText("r")
            self.var_target_e.setPlaceholderText("Single letter/symbol (e.g. r, g, A, &)")
        else:
            self.var_target_lbl.setText("Whole Word:")
            self.var_target_e.setMaxLength(40)
            if len(self.var_target_e.text()) <= 1:
                self.var_target_e.setText("the")
            self.var_target_e.setPlaceholderText("Any word (e.g. the, and, algorithm)")

    def _save_drawn_variation(self):
        if not self.sketch_pad.has_ink():
            QMessageBox.information(self, "Nothing Drawn", "Write on the white sketch pad first (or click Upload Ink Image).")
            return
        target = self.var_target_e.text().strip()
        if not target:
            QMessageBox.warning(self, "Missing Label", "Enter the character or whole word you just wrote.")
            return
        try:
            qimg = self.sketch_pad.to_qimage(scale=2)
            if self._var_mode == "char":
                saved = self.backend.save_char_variation(target[0], qimg)
            else:
                saved = self.backend.save_word_variation(target, qimg)
            self.app.append_log(f"[Variations] Saved {self._var_mode} variation for '{target}' -> {saved.name}")
            self.sketch_pad.clear()
            self.app.refresh_all_views()
            self.glyph_preview.load_image(saved, f"Saved Variation: {saved.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", f"Could not save variation:\n{exc}")

    def _upload_variation_image(self):
        target = self.var_target_e.text().strip()
        if not target:
            QMessageBox.warning(self, "Missing Label", "Enter the target character or whole word first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select Ink Image for '{target}'",
            str(self.backend.workspace),
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*.*)",
        )
        if not path:
            return
        try:
            if self._var_mode == "char":
                saved = self.backend.save_char_variation(target[0], Path(path))
            else:
                saved = self.backend.save_word_variation(target, Path(path))
            self.app.append_log(f"[Variations] Imported {self._var_mode} variation for '{target}' -> {saved.name}")
            self.app.refresh_all_views()
            self.glyph_preview.load_image(saved, f"Saved Variation: {saved.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", f"Could not extract ink from image:\n{exc}")

    def _on_var_selected(self, row: int):
        if 0 <= row < len(self._var_entries):
            disp, kind, p = self._var_entries[row]
            if p.exists():
                self.glyph_preview.load_image(p, disp)

    def _delete_selected_variation(self):
        row = self.var_list.currentRow()
        if not (0 <= row < len(self._var_entries)):
            return
        disp, _kind, p = self._var_entries[row]
        if QMessageBox.question(self, "Delete Variation", f"Remove saved variation:\n{disp}?") == QMessageBox.StandardButton.Yes:
            self.backend.delete_custom_variation(p)
            self.app.refresh_all_views()

    def _create_calibration_sheet(self):
        out_pdf = self.backend.workspace / "output_pages" / "Handwriting_Calibration_Sheet.pdf"

        def done(rc):
            if rc == 0 and out_pdf.exists():
                self.app.append_log(
                    f"[Info] Print {out_pdf}: Page 1 has 79 core boxes (A-Z, a-z, 0-9, 17 symbols). "
                    "Page 2 has practice sentences & 2 paragraphs you can copy onto paper."
                )
                open_path_in_os(out_pdf)
            self.app.refresh_all_views()

        self.app.run_background_task("Create 2-Page Calibration PDF", lambda log: self.backend.run_script("setup_glyphs.py", ["--create_sheet"], log), done)

    def _browse_sheet_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Filled Calibration Sheet Photo (Page 1)",
            str(self.backend.workspace / "data" / "raw_assignments"),
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff *.webp);;All Files (*.*)",
        )
        if path:
            imported = self.backend.import_files_to([path], "data/raw_assignments", unique=True)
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
        out_pdf = self.backend.workspace / "output_pages" / "Handwriting_Visual_Guide.pdf"
        legacy_pdf = self.backend.workspace / "output_pages" / "DSA_Handwriting_Specimen_Guide.pdf"

        def done(rc):
            target = out_pdf if out_pdf.exists() else legacy_pdf
            if rc == 0 and target.exists():
                open_path_in_os(target)
            self.app.refresh_all_views()

        self.app.run_background_task("Generate 2-Page Visual Copy Guide PDF", lambda log: self.backend.run_script("generate_specimen_pdf.py", [], log), done)

    def _add_raw_writings(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select PDFs or Photos of Your Handwriting",
            str(self.backend.workspace),
            "PDFs & Images (*.pdf *.jpg *.jpeg *.png *.bmp *.tiff *.webp);;All Files (*.*)",
        )
        if paths:
            self.backend.import_files_to(paths, "data/raw_assignments", unique=True)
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
        # Single-option dynamic visibility
        self.opt_a_split.setVisible(env.show_option_a)
        self.var_card.setVisible(env.show_option_a)
        self.raw_card.setVisible(env.show_option_b)

        parts = []
        if env.show_option_a:
            parts.append(
                "• Page 1 (79 Boxes): Print or copy cleanly onto paper and take 1 overhead photo of A–Z, a–z, 0–9, "
                "and 17 punctuation symbols with all 4 corner squares visible.\n"
                "• Page 2 (Sentences & Paragraphs): Copy the practice sentences and 2 training paragraphs onto paper when you want natural training writing samples.\n"
                "• Custom Variations: Use the Sketch Pad or upload images below to add multiple variations for ANY letter or whole word."
            )
        if env.show_option_b:
            parts.append(
                "• Option B Training Data: Add PDFs or 5–15+ pages of your handwritten pages (~250–800+ words) below "
                "to auto-crop words with TrOCR and fine-tune DiffusionPen."
            )
        self.tip_body.setText("\n".join(parts))

        gc = env.glyph_counts
        self.glyph_summary_lbl.setText(
            f"Glyphs: {env.total_glyphs}  |  A-Z: {gc.get('upper', 0)}  |  a-z: {gc.get('lower', 0)}  |  "
            f"0-9: {gc.get('digits', 0)}  |  Sym: {gc.get('symbols', 0)}  |  Words: {env.custom_word_count}"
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

        self._var_entries = self.backend.list_custom_variations()
        self.var_list.clear()
        for disp, _kind, _p in self._var_entries:
            self.var_list.addItem(QListWidgetItem(disp))
        if self.var_card.badge:
            self.var_card.badge.update_badge(f"{len(self._var_entries)} CUSTOM", "purple" if self._var_entries else "muted")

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
            self.optb_notice.setText("Option B packages/weights aren't fully downloaded yet. Open Settings to finish downloading Option B.")
            self.optb_notice.setStyleSheet(f"color: {Palette.ORANGE};")
