"""
Step 1 View: Handwriting Calibration & Custom Variations Studio
- Modern MailVet-inspired layout with clean header + SegmentedPills + Sketch Pad
- Dynamically adapts to Dark, Dracula, and Light themes
- Single-option visibility hides unused engine cards cleanly
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gui.backend import AppBackend, EnvStatus
from gui.theme import Palette, UI_FONT
from gui.widgets import (
    AnimatedButton,
    AnimatedToggle,
    CardFrame,
    DrawingPadWidget,
    ImagePreviewCard,
    SegmentedPills,
    SmoothScrollPage,
    StatusBadge,
    enable_file_drop,
    open_path_in_os,
)


class GlyphInspectorDialog(QDialog):
    """Cell-by-cell interactive grid inspector for all 79 extracted glyphs with instant redraw/replace."""

    def __init__(self, backend: AppBackend, on_changed=None, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.on_changed = on_changed
        self._cells = self.backend.list_base_glyph_cells()
        self._warnings: dict[str, str] = {}
        self._selected_idx = 0
        self._tile_buttons: list[QPushButton] = []
        self.setWindowTitle("Cell-by-Cell Calibration Glyph Inspector (79 Core Cells)")
        self.resize(900, 580)
        self._build_ui()
        self._refresh_tiles()
        self._select_cell(0)

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(14)

        # Left 9-column scrollable grid of 79 core cells
        left = QVBoxLayout()
        left.setSpacing(8)
        top_l = QHBoxLayout()
        top_l.setSpacing(8)
        self.grid_summary = QLabel("Click any cell to inspect, redraw, upload, or remove it.")
        self.grid_summary.setObjectName("MutedText")
        self.grid_summary.setWordWrap(True)
        self.next_warn_btn = AnimatedButton("Next Flagged", "secondary", compact=True)
        self.next_warn_btn.clicked.connect(self._jump_next_flagged)
        top_l.addWidget(self.grid_summary, 1)
        top_l.addWidget(self.next_warn_btn)
        left.addLayout(top_l)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setSpacing(6)
        grid.setContentsMargins(2, 2, 6, 2)

        for idx, (disp, sub, stem, _p, _exists) in enumerate(self._cells):
            btn = QPushButton(disp)
            btn.setFixedSize(56, 62)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"'{disp}' ({sub}/{stem}.png)")
            btn.clicked.connect(lambda _c=False, i=idx: self._select_cell(i))
            self._tile_buttons.append(btn)
            grid.addWidget(btn, idx // 8, idx % 8)

        scroll.setWidget(grid_host)
        left.addWidget(scroll, 1)
        root.addLayout(left, 6)

        # Right interactive fix/redraw panel
        right = QFrame()
        right.setObjectName("CardFrame")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(14, 14, 14, 14)
        rl.setSpacing(10)

        top_r = QHBoxLayout()
        self.sel_title = QLabel("Glyph")
        self.sel_title.setObjectName("CardTitle")
        self.sel_badge = StatusBadge("Checking", "muted")
        top_r.addWidget(self.sel_title, 1)
        top_r.addWidget(self.sel_badge)
        rl.addLayout(top_r)

        self.warn_lbl = QLabel("")
        self.warn_lbl.setWordWrap(True)
        self.warn_lbl.setStyleSheet(
            "background-color: rgba(245, 158, 11, 0.16); color: #F59E0B; "
            "border: 1px solid rgba(245, 158, 11, 0.45); border-radius: 6px; padding: 5px 8px; font-size: 8.5pt;"
        )
        self.warn_lbl.setVisible(False)
        rl.addWidget(self.warn_lbl)

        self.preview_lbl = QLabel("Missing")
        self.preview_lbl.setFixedHeight(110)
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setStyleSheet(
            "background-color: #F4F5F7; color: #334155; border: 1px solid #CBD5E1; border-radius: 8px;"
        )
        rl.addWidget(self.preview_lbl)

        redraw_lbl = QLabel("Redraw cleanly to replace this glyph cell:")
        redraw_lbl.setObjectName("MutedText")
        rl.addWidget(redraw_lbl)

        self.pad = DrawingPadWidget(width=310, height=160)
        rl.addWidget(self.pad)

        stroke_r = QHBoxLayout()
        for w_px, nm in [(3, "Fine"), (5, "Med"), (8, "Bold")]:
            bs = AnimatedButton(nm, "ghost", compact=True)
            bs.clicked.connect(lambda _c=False, w=w_px: self.pad.set_pen_width(w))
            stroke_r.addWidget(bs)
        stroke_r.addStretch(1)
        b_u = AnimatedButton("Undo", "ghost", compact=True)
        b_u.clicked.connect(self.pad.undo)
        b_c = AnimatedButton("Clear", "ghost", compact=True)
        b_c.clicked.connect(self.pad.clear)
        stroke_r.addWidget(b_u)
        stroke_r.addWidget(b_c)
        rl.addLayout(stroke_r)

        act1 = QHBoxLayout()
        b_save = AnimatedButton("Save Fixed Glyph", "success")
        b_save.clicked.connect(self._save_pad_glyph)
        b_up = AnimatedButton("Upload Photo...", "secondary")
        b_up.clicked.connect(self._upload_replacement)
        act1.addWidget(b_save, 1)
        act1.addWidget(b_up)
        rl.addLayout(act1)

        act2 = QHBoxLayout()
        b_del = AnimatedButton("Delete Cell", "danger", compact=True)
        b_del.clicked.connect(self._delete_current_cell)
        b_cls = AnimatedButton("Close", "secondary", compact=True)
        b_cls.clicked.connect(self.accept)
        act2.addWidget(b_del)
        act2.addStretch(1)
        act2.addWidget(b_cls)
        rl.addLayout(act2)

        root.addWidget(right, 5)

    def _refresh_tiles(self):
        self._cells = self.backend.list_base_glyph_cells()
        self._warnings = self.backend.inspect_glyph_quality()
        ready_cnt = 0
        flagged_cnt = len(self._warnings)
        for idx, (disp, sub, stem, p, exists) in enumerate(self._cells):
            btn = self._tile_buttons[idx]
            key = f"{sub}/{stem}"
            warn_msg = self._warnings.get(key, "")
            is_sel = (idx == self._selected_idx)
            if is_sel:
                bd = Palette.ACCENT
            elif warn_msg and exists:
                bd = "#F59E0B"
            elif exists:
                bd = Palette.GREEN
            else:
                bd = "#D97706" if warn_msg else Palette.BORDER
            bg = "#FFFBEB" if (exists and warn_msg) else ("#FFFFFF" if exists else Palette.INPUT_BG)
            fg = "#0F172A" if exists else Palette.MUTED_TEXT
            bw = 2 if (is_sel or bool(warn_msg)) else 1
            tip = f"'{disp}' ({sub}/{stem}.png)"
            if warn_msg:
                tip += f"\n⚠ {warn_msg}"
            btn.setToolTip(tip)
            if exists:
                ready_cnt += 1
                pm = QPixmap(str(p))
                if not pm.isNull():
                    btn.setIcon(QIcon(pm.scaled(36, 36, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)))
                    btn.setIconSize(pm.scaled(32, 32, Qt.AspectRatioMode.KeepAspectRatio).size())
                    btn.setText("")
                else:
                    btn.setIcon(QIcon())
                    btn.setText(disp)
            else:
                btn.setIcon(QIcon())
                btn.setText(disp)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {fg}; border: {bw}px solid {bd}; "
                f"border-radius: 7px; font-weight: 700; font-size: 11pt; padding: 2px; }}"
            )
        self.next_warn_btn.setVisible(flagged_cnt > 0)
        if flagged_cnt > 0:
            self.next_warn_btn.setText(f"Next Flagged ({flagged_cnt})")
            self.grid_summary.setText(f"{ready_cnt}/{len(self._cells)} extracted · {flagged_cnt} cell(s) flagged for review.")
        else:
            self.grid_summary.setText(f"{ready_cnt}/{len(self._cells)} core calibration cells healthy.")

    def _jump_next_flagged(self):
        if not self._cells or not self._warnings:
            return
        n = len(self._cells)
        for step in range(1, n + 1):
            cand = (self._selected_idx + step) % n
            _disp, sub, stem, _p, _ex = self._cells[cand]
            if f"{sub}/{stem}" in self._warnings:
                self._select_cell(cand)
                return

    def _select_cell(self, idx: int):
        self._selected_idx = idx
        self._refresh_tiles()
        disp, sub, stem, p, exists = self._cells[idx]
        warn_msg = self._warnings.get(f"{sub}/{stem}", "")
        self.sel_title.setText(f"Glyph '{disp}'  ({sub}/{stem}.png)")
        if not exists:
            self.sel_badge.update_badge("MISSING", "orange")
        elif warn_msg:
            self.sel_badge.update_badge("REVIEW", "orange")
        else:
            self.sel_badge.update_badge("HEALTHY", "green")

        if warn_msg:
            self.warn_lbl.setText(f"⚠ {warn_msg}")
            self.warn_lbl.setVisible(True)
        else:
            self.warn_lbl.setVisible(False)

        self.pad.clear()
        if exists:
            pm = QPixmap(str(p))
            if not pm.isNull():
                self.preview_lbl.setPixmap(pm.scaled(130, 96, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            else:
                self.preview_lbl.setPixmap(QPixmap())
                self.preview_lbl.setText("Corrupt image")
        else:
            self.preview_lbl.setPixmap(QPixmap())
            self.preview_lbl.setText(f"No '{disp}' extracted yet")

    def _save_pad_glyph(self):
        if not self.pad.has_ink():
            QMessageBox.information(self, "Nothing Drawn", "Write smoothly on the white pad first before saving.")
            return
        _disp, sub, stem, _p, _exists = self._cells[self._selected_idx]
        try:
            self.backend.save_base_glyph(sub, stem, self.pad.to_qimage(scale=2), pad_baseline_fraction=0.72)
        except Exception as exc:
            QMessageBox.warning(self, "Save Failed", str(exc))
            return
        self.pad.clear()
        self._select_cell(self._selected_idx)
        if self.on_changed:
            self.on_changed()

    def _upload_replacement(self):
        disp, sub, stem, _p, _exists = self._cells[self._selected_idx]
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Upload Replacement Photo for '{disp}'",
            str(self.backend.workspace),
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*.*)",
        )
        if not path:
            return
        try:
            self.backend.save_base_glyph(sub, stem, path)
        except Exception as exc:
            QMessageBox.warning(self, "Import Failed", str(exc))
            return
        self._select_cell(self._selected_idx)
        if self.on_changed:
            self.on_changed()

    def _delete_current_cell(self):
        _disp, sub, stem, _p, exists = self._cells[self._selected_idx]
        if exists:
            self.backend.delete_base_glyph(sub, stem)
            self._select_cell(self._selected_idx)
            if self.on_changed:
                self.on_changed()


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
        self._optb_preset = "balanced"
        self._optb_adv_open = False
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

        # Reference Header Row
        hdr = QHBoxLayout()
        h_left = QVBoxLayout()
        h_left.setSpacing(2)
        t = QLabel("My Handwriting")
        t.setObjectName("PageTitle")
        self.tip_body = QLabel("")
        self.tip_body.setObjectName("MutedText")
        self.tip_body.setWordWrap(True)
        h_left.addWidget(t)
        h_left.addWidget(self.tip_body)
        hdr.addLayout(h_left, 1)

        nxt = AnimatedButton("Next: Paper Templates ->", "primary")
        nxt.clicked.connect(lambda: self.app.show_view("templates"))
        hdr.addWidget(nxt)
        lay.addLayout(hdr)

        # Option A Top Split: Calibration Card + Preview Card
        self.opt_a_split = QFrame()
        self.opt_a_split.setStyleSheet("background: transparent;")
        split = QHBoxLayout(self.opt_a_split)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(14)

        self.cal_card = CardFrame(
            "Step A · Write Your Letters (No Printer Needed!)",
            "Write the 6 lines below on ANY plain or lined notebook page, snap a photo, and click Extract (printed 79-box PDF is optional).",
            badge_text="CHECKING",
        )

        self.glyph_summary_lbl = QLabel("Glyphs: 0  |  A-Z: 0  |  a-z: 0  |  0-9: 0  |  Sym: 0  |  Words: 0")
        self.glyph_summary_lbl.setObjectName("MonoPill")
        self.glyph_summary_lbl.setWordWrap(True)
        self.cal_card.body_layout.addWidget(self.glyph_summary_lbl)

        # On-screen Freeform Paper Writing Guide (no printer needed!)
        guide_box = QFrame()
        guide_box.setObjectName("SubPanel")
        gb_l = QVBoxLayout(guide_box)
        gb_l.setContentsMargins(12, 10, 12, 10)
        gb_l.setSpacing(6)

        gb_hdr = QLabel("1. Copy these 6 lines onto ANY plain or lined notebook paper:")
        gb_hdr.setObjectName("AccentHeading")
        gb_l.addWidget(gb_hdr)

        self.freeform_guide_lbl = QLabel(
            "A B C D E F G H I J K L M\n"
            "N O P Q R S T U V W X Y Z\n"
            "a b c d e f g h i j k l m\n"
            "n o p q r s t u v w x y z\n"
            "0 1 2 3 4 5 6 7 8 9\n"
            "+ - = / ( ) % $ # . , ! ? : ; \" '"
        )
        self.freeform_guide_lbl.setObjectName("MonoPill")
        self.freeform_guide_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        gb_l.addWidget(self.freeform_guide_lbl)

        how_lbl = QLabel(
            "How to write it: Use your normal pen on any plain/lined paper · Leave a small space between letters so they don't touch · "
            "Keep each row on its own line · Line 6 (symbols) is optional · Take a flat, well-lit overhead photo."
        )
        how_lbl.setObjectName("MutedText")
        how_lbl.setWordWrap(True)
        gb_l.addWidget(how_lbl)

        # Collapsible optional calibration words & sentences guide
        self._words_guide_open = False
        self.words_guide_btn = AnimatedButton("Optional: Words & Sentences for Extra Realism  v", "ghost", compact=True)
        self.words_guide_btn.clicked.connect(self._toggle_words_guide)
        gb_l.addWidget(self.words_guide_btn)

        self.words_guide_box = QFrame()
        self.words_guide_box.setStyleSheet("background: transparent;")
        wg_l = QVBoxLayout(self.words_guide_box)
        wg_l.setContentsMargins(0, 2, 0, 2)
        wg_l.setSpacing(5)
        wg_txt = QLabel(
            "the and for that with this from have which there\n"
            "because example system process function value data time\n"
            "The quick brown fox jumps over the lazy dog.\n"
            "Every student writes with a natural slant, spacing, and rhythm."
        )
        wg_txt.setObjectName("MonoPill")
        wg_txt.setWordWrap(True)
        wg_txt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        wg_l.addWidget(wg_txt)
        wg_tip = QLabel(
            "Write these naturally on lined paper (no extra spacing needed), then click 'Extract Words from Photo...' below to capture whole words!"
        )
        wg_tip.setObjectName("MutedText")
        wg_tip.setWordWrap(True)
        wg_l.addWidget(wg_tip)
        self.words_guide_box.setVisible(False)
        gb_l.addWidget(self.words_guide_box)

        self.cal_card.body_layout.addWidget(guide_box)

        p_lbl = QLabel("2. Upload your handwritten paper photo (auto-detects normal paper OR printed 79-box sheet):")
        p_lbl.setObjectName("MutedText")
        p_lbl.setWordWrap(True)
        self.cal_card.body_layout.addWidget(p_lbl)

        row_pick = QHBoxLayout()
        row_pick.setSpacing(8)
        self.sheet_entry = QLineEdit(self._find_default_sheet_photo())
        self.sheet_entry.setPlaceholderText("Select or drop photo of your handwritten A-Z / a-z / 0-9 page...")
        b_browse = AnimatedButton("Browse Photo...", "secondary")
        b_browse.clicked.connect(self._browse_sheet_photo)
        row_pick.addWidget(self.sheet_entry, 1)
        row_pick.addWidget(b_browse)
        self.cal_card.body_layout.addLayout(row_pick)

        row_ink = QHBoxLayout()
        row_ink.setSpacing(10)
        ik_lbl = QLabel("Ink Mode:")
        ik_lbl.setObjectName("MutedText")
        row_ink.addWidget(ik_lbl)
        self.ink_pills = SegmentedPills(
            [("original", "Original Pen"), ("blue", "Blue Ballpoint"), ("black", "Black Ink")],
            initial="original",
        )
        self.ink_pills.selectionChanged.connect(lambda v: setattr(self, "_ink_mode", v))
        row_ink.addWidget(self.ink_pills, 1)
        self.cal_card.body_layout.addLayout(row_ink)

        row_act = QHBoxLayout()
        row_act.setSpacing(8)
        b_ext = AnimatedButton("3. Extract My Letters", "success")
        b_ext.clicked.connect(self._extract_glyphs)
        b_insp = AnimatedButton("Fix Cells (79)", "primary")
        b_insp.clicked.connect(self._open_glyph_inspector)
        b_grid = AnimatedButton("Preview Grid", "secondary")
        b_grid.clicked.connect(self._show_extracted_preview)
        row_act.addWidget(b_ext)
        row_act.addWidget(b_insp)
        row_act.addWidget(b_grid)
        row_act.addStretch(1)
        self.cal_card.body_layout.addLayout(row_act)

        row_p2 = QHBoxLayout()
        row_p2.setSpacing(8)
        b_p2 = AnimatedButton("Extract Words from Photo...", "secondary")
        b_p2.clicked.connect(self._extract_page2_words)
        b_create = AnimatedButton("Printable 79-Box PDF (Optional)", "ghost")
        b_create.clicked.connect(self._create_calibration_sheet)
        b_open_sheet = AnimatedButton("Open PDF", "ghost", compact=True)
        b_open_sheet.clicked.connect(lambda: self._open_or_warn(self.backend.workspace / "output_pages" / "Handwriting_Calibration_Sheet.pdf"))
        row_p2.addWidget(b_p2)
        row_p2.addWidget(b_create)
        row_p2.addWidget(b_open_sheet)
        row_p2.addStretch(1)
        self.cal_card.body_layout.addLayout(row_p2)

        split.addWidget(self.cal_card, 5)
        self.glyph_preview = ImagePreviewCard("Glyph / Sheet Preview", min_height=310)
        split.addWidget(self.glyph_preview, 4)
        lay.addWidget(self.opt_a_split)
        enable_file_drop(
            self.cal_card,
            (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"),
            self._on_sheet_photo_dropped,
        )

        # Custom Letter & Whole-Word Variations Studio
        self.var_card = CardFrame(
            "Step B (Optional) · Extra Letter & Whole-Word Variations",
            "Draw extra versions of common letters (e, a, r, g, t) or whole words (the, and, with) so your pages feel natural.",
            badge_text="0 CUSTOM",
        )
        var_split = QHBoxLayout()
        var_split.setSpacing(14)

        v_left = QVBoxLayout()
        v_left.setSpacing(8)

        self.var_mode_pills = SegmentedPills(
            [("char", "Single Character"), ("word", "Whole Word")],
            initial="char",
        )
        self.var_mode_pills.selectionChanged.connect(self._set_var_mode)
        v_left.addWidget(self.var_mode_pills)

        target_row = QHBoxLayout()
        target_row.setSpacing(8)
        self.var_target_lbl = QLabel("Character:")
        self.var_target_lbl.setObjectName("AccentHeading")
        self.var_target_e = QLineEdit("r")
        self.var_target_e.setMaxLength(1)
        self.var_target_e.setPlaceholderText("Single letter/symbol (e.g. r, g, A)")
        target_row.addWidget(self.var_target_lbl)
        target_row.addWidget(self.var_target_e, 1)

        pen_w_lbl = QLabel("Stroke:")
        pen_w_lbl.setObjectName("MutedText")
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
        b_imp_var = AnimatedButton("Upload Ink Image...", "secondary")
        b_imp_var.clicked.connect(self._upload_variation_image)
        b_undo = AnimatedButton("Undo", "ghost", compact=True)
        b_undo.clicked.connect(self.sketch_pad.undo)
        b_clr = AnimatedButton("Clear", "ghost", compact=True)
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
        vl_hdr = QLabel("Saved Custom Variations (Auto-Mixed During Rendering)")
        vl_hdr.setObjectName("MutedText")
        v_right.addWidget(vl_hdr)

        self.var_list = QListWidget()
        self.var_list.setFixedHeight(204)
        self.var_list.currentRowChanged.connect(self._on_var_selected)
        v_right.addWidget(self.var_list)

        vr_btns = QHBoxLayout()
        vr_btns.setSpacing(8)
        b_del_var = AnimatedButton("Delete Selected", "danger", compact=True)
        b_del_var.clicked.connect(self._delete_selected_variation)
        b_open_words = AnimatedButton("Open Folder", "secondary", compact=True)
        b_open_words.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "user_glyphs"))
        vr_btns.addWidget(b_del_var)
        vr_btns.addWidget(b_open_words)
        vr_btns.addStretch(1)
        v_right.addLayout(vr_btns)
        var_split.addLayout(v_right, 4)

        self.var_card.body_layout.addLayout(var_split)
        lay.addWidget(self.var_card)

        # Shared Writing PDFs & Work Photos Card (Option A Style/Variant Harvester + Conditional Option B Trainer)
        self.raw_card = CardFrame(
            "Step C (Optional) · Past Handwritten Assignments & Photos",
            "Upload normal lined notebook pages or old assignment PDFs here so the app learns your natural slant, spacing, and writing style.",
            badge_text="0 FILES",
        )

        raw_btns = QHBoxLayout()
        raw_btns.setSpacing(8)
        b_add_raw = AnimatedButton("Add Work PDFs / Photos...", "primary")
        b_add_raw.clicked.connect(self._add_raw_writings)
        b_rm_raw = AnimatedButton("Remove Selected", "secondary")
        b_rm_raw.clicked.connect(self._remove_selected_raw)
        b_open_raw = AnimatedButton("Open Folder", "secondary")
        b_open_raw.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "raw_assignments"))
        raw_btns.addWidget(b_add_raw)
        raw_btns.addWidget(b_rm_raw)
        raw_btns.addWidget(b_open_raw)
        raw_btns.addStretch(1)
        self.raw_card.body_layout.addLayout(raw_btns)

        self.raw_list = QListWidget()
        self.raw_list.setFixedHeight(120)
        self.raw_card.body_layout.addWidget(self.raw_list)

        # Option A Harvester Bar (shown whenever Option A is active)
        self.opta_harvest_box = QFrame()
        self.opta_harvest_box.setObjectName("SubPanel")
        oh_l = QVBoxLayout(self.opta_harvest_box)
        oh_l.setContentsMargins(14, 10, 14, 10)
        oh_l.setSpacing(6)
        oh_title = QLabel("Option A: Harvest Extra Variants, Style & Words from Work Samples")
        oh_title.setObjectName("AccentHeading")
        oh_l.addWidget(oh_title)
        self.opta_harvest_lbl = QLabel("No work samples harvested yet — drop handwritten PDFs or photos above and click Harvest.")
        self.opta_harvest_lbl.setObjectName("MonoPill")
        self.opta_harvest_lbl.setWordWrap(True)
        oh_l.addWidget(self.opta_harvest_lbl)
        oh_btns = QHBoxLayout()
        oh_btns.setSpacing(8)
        b_harv = AnimatedButton("Harvest Style & Variants Into Option A", "success")
        b_harv.clicked.connect(self._harvest_opta_work)
        b_clr_harv = AnimatedButton("Clear Work Variants", "ghost", compact=True)
        b_clr_harv.clicked.connect(self._clear_opta_work)
        oh_btns.addWidget(b_harv)
        oh_btns.addWidget(b_clr_harv)
        oh_btns.addStretch(1)
        oh_l.addLayout(oh_btns)
        self.raw_card.body_layout.addWidget(self.opta_harvest_box)

        # Option B Guided Training Wrap (strictly hidden unless Option B is active!)
        self.optb_training_wrap = QFrame()
        self.optb_training_wrap.setStyleSheet("background: transparent;")
        ob_l = QVBoxLayout(self.optb_training_wrap)
        ob_l.setContentsMargins(0, 6, 0, 0)
        ob_l.setSpacing(10)

        guide_box = QFrame()
        guide_box.setObjectName("SubPanel")
        gl = QVBoxLayout(guide_box)
        gl.setContentsMargins(16, 14, 16, 14)
        gl.setSpacing(10)

        g_hdr = QHBoxLayout()
        g_hdr.setSpacing(8)
        g_title = QLabel("Easy Guided AI Training (Option B)")
        g_title.setObjectName("CardTitle")
        g_hdr.addWidget(g_title)
        g_hdr.addStretch(1)
        self.optb_stage_badge = StatusBadge("CHECK READINESS", "cyan")
        g_hdr.addWidget(self.optb_stage_badge)
        gl.addLayout(g_hdr)

        g_steps = QLabel(
            "1. Drop 5-15 pages of normal handwriting above (avoid gridded boxes)  ->  "
            "2. Pick a training speed preset  ->  3. Click one button to crop, train & auto-score."
        )
        g_steps.setObjectName("MutedText")
        g_steps.setWordWrap(True)
        gl.addWidget(g_steps)

        self.optb_notice = QLabel("")
        self.optb_notice.setObjectName("MonoPill")
        self.optb_notice.setWordWrap(True)
        gl.addWidget(self.optb_notice)

        pre_lbl = QLabel("Training Mode Preset:")
        pre_lbl.setObjectName("AccentHeading")
        gl.addWidget(pre_lbl)

        self.optb_preset_pills = SegmentedPills(
            [
                ("style", "Quick Style (~1m)"),
                ("balanced", "Recommended (~8m)"),
                ("deep", "Deep Fine-Tune (~25m)"),
            ],
            initial=self._optb_preset,
        )
        self.optb_preset_pills.selectionChanged.connect(self._on_optb_preset_changed)
        gl.addWidget(self.optb_preset_pills)

        self.optb_preset_desc = QLabel("")
        self.optb_preset_desc.setObjectName("MutedText")
        self.optb_preset_desc.setWordWrap(True)
        gl.addWidget(self.optb_preset_desc)

        opt_row = QHBoxLayout()
        opt_row.setSpacing(10)
        self.easy_clean_t = AnimatedToggle("Re-extract clean words first", True)
        opt_row.addWidget(self.easy_clean_t)
        opt_row.addStretch(1)
        self.optb_hw_lbl = QLabel("Compute: Auto")
        self.optb_hw_lbl.setObjectName("MonoPill")
        opt_row.addWidget(self.optb_hw_lbl)
        gl.addLayout(opt_row)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        self.optb_oneclick_btn = AnimatedButton("Prepare & Train AI (1-Click)", "orange")
        self.optb_oneclick_btn.setMinimumHeight(38)
        self.optb_oneclick_btn.clicked.connect(self._run_guided_training)
        b_eval = AnimatedButton("Evaluate Quality...", "secondary")
        b_eval.clicked.connect(self._open_eval_dialog)
        b_words_dir = AnimatedButton("Words Folder", "ghost", compact=True)
        b_words_dir.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "processed_dataset"))
        self.optb_adv_btn = AnimatedButton("Advanced v", "ghost", compact=True)
        self.optb_adv_btn.clicked.connect(self._toggle_optb_advanced)
        cta_row.addWidget(self.optb_oneclick_btn)
        cta_row.addWidget(b_eval)
        cta_row.addWidget(b_words_dir)
        cta_row.addStretch(1)
        cta_row.addWidget(self.optb_adv_btn)
        gl.addLayout(cta_row)

        self.optb_eval_lbl = QLabel("Model Quality: Not benchmarked yet — runs automatically at the end of 1-click training.")
        self.optb_eval_lbl.setObjectName("MutedText")
        self.optb_eval_lbl.setWordWrap(True)
        gl.addWidget(self.optb_eval_lbl)
        ob_l.addWidget(guide_box)

        # Collapsible Advanced Panel (hidden cleanly by default for beginners)
        self.optb_adv_wrap = QFrame()
        self.optb_adv_wrap.setStyleSheet("background: transparent;")
        self.optb_adv_wrap.setVisible(False)
        adv_l = QVBoxLayout(self.optb_adv_wrap)
        adv_l.setContentsMargins(0, 0, 0, 0)
        adv_l.setSpacing(8)

        b_row = QHBoxLayout()
        b_row.setSpacing(12)

        prep_box = QFrame()
        prep_box.setObjectName("SubPanel")
        pl = QVBoxLayout(prep_box)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(8)
        pt = QLabel("Expert Step A: Auto-Crop & Transcribe (1_prepare_dataset.py)")
        pt.setObjectName("CardTitle")
        pt.setWordWrap(True)
        pl.addWidget(pt)

        pg = QGridLayout()
        pg.setSpacing(6)
        self.writer_id_e = QLineEdit("writer_0")
        self.prep_device_e = QLineEdit("auto")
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

        self.prep_clean_t = AnimatedToggle("Clean existing processed_dataset first (--clean)", True)
        self.prep_demo_t = AnimatedToggle("Generate demo assignment if empty (--demo)", False)
        pl.addWidget(self.prep_clean_t)
        pl.addWidget(self.prep_demo_t)

        b_prep = AnimatedButton("Run Dataset Prep Only", "primary")
        b_prep.clicked.connect(self._run_prepare_dataset)
        pl.addWidget(b_prep, 0, Qt.AlignmentFlag.AlignLeft)
        b_row.addWidget(prep_box, 1)

        ft_box = QFrame()
        ft_box.setObjectName("SubPanel")
        fl = QVBoxLayout(ft_box)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(8)
        ft_t = QLabel("Expert Step B: Fine-Tune DiffusionPen (2_finetune_model.py)")
        ft_t.setObjectName("CardTitle")
        ft_t.setWordWrap(True)
        fl.addWidget(ft_t)

        fg = QGridLayout()
        fg.setSpacing(6)
        self.ft_stage_cb = QComboBox()
        self.ft_stage_cb.addItems(["all", "style_only", "diffusion_only"])
        self.ft_device_e = QLineEdit("auto")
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
        b_ft = AnimatedButton("Run Fine-Tune Only", "orange")
        b_ft.clicked.connect(self._run_finetune)
        b_dl = AnimatedButton("Open Settings", "secondary")
        b_dl.clicked.connect(lambda: self.app.show_view("settings"))
        ft_btns.addWidget(b_ft)
        ft_btns.addWidget(b_dl)
        ft_btns.addStretch(1)
        fl.addLayout(ft_btns)
        b_row.addWidget(ft_box, 1)

        adv_l.addLayout(b_row)
        ob_l.addWidget(self.optb_adv_wrap)
        self._on_optb_preset_changed(self._optb_preset)
        self.raw_card.body_layout.addWidget(self.optb_training_wrap)
        lay.addWidget(self.raw_card)
        lay.addStretch(1)
        enable_file_drop(
            self.raw_card,
            (".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"),
            self._on_raw_files_dropped,
        )

    def _pair(self, grid: QGridLayout, r: int, c: int, label: str, widget):
        lbl = QLabel(label)
        lbl.setObjectName("MutedText")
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
            self.var_target_e.setPlaceholderText("Single letter/symbol (e.g. r, g, A)")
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
            self.glyph_preview.load_image(saved, f"Saved: {saved.name}")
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
            self.glyph_preview.load_image(saved, f"Saved: {saved.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", f"Could not extract ink from image:\n{exc}")

    def _on_var_selected(self, row: int):
        if 0 <= row < len(self._var_entries):
            disp, _kind, p = self._var_entries[row]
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
                    "Page 2 has practice sentences & 2 paragraphs."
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

    def _toggle_words_guide(self):
        self._words_guide_open = not self._words_guide_open
        self.words_guide_box.setVisible(self._words_guide_open)
        self.words_guide_btn.setText(
            "Hide Optional Words & Sentences Guide  ^"
            if self._words_guide_open
            else "Optional: Words & Sentences for Extra Realism  v"
        )

    def _extract_glyphs(self):
        photo = self.sheet_entry.text().strip()
        if not photo or not Path(photo).exists():
            QMessageBox.warning(self, "Missing Photo", "Please browse and select your handwritten paper photo first.")
            return

        def done(rc):
            self.app.refresh_all_views()
            if rc == 0:
                self._show_extracted_preview()
            else:
                QMessageBox.warning(
                    self,
                    "Extraction Issue",
                    "Could not clearly segment your letters from that photo.\n\n"
                    "Tips for best results:\n"
                    "• Write the 6 rows clearly on plain or lined paper with a small space between letters.\n"
                    "• Take a flat, sharp overhead photo in good lighting.\n"
                    "• After extraction, click 'Fix Cells (79)' to inspect or redraw any individual character.",
                )

        self.app.run_background_task(
            "Extract Personal Glyphs",
            lambda log: self.backend.run_script(
                "setup_glyphs.py",
                ["--extract", photo, "--ink", self._ink_mode, "--auto_freeform"],
                log,
            ),
            done,
        )

    def _show_extracted_preview(self):
        preview = self.backend.workspace / "output_pages" / "extracted_glyphs_preview.png"
        if preview.exists():
            self.glyph_preview.load_image(preview, f"Extracted Grid ({preview.name})")
        else:
            self.glyph_preview.set_empty_message("No extracted_glyphs_preview.png yet.\nRun Extract Glyphs after selecting your calibration photo.")

    def _open_glyph_inspector(self):
        dlg = GlyphInspectorDialog(self.backend, on_changed=self.app.refresh_all_views, parent=self)
        dlg.exec()
        self.app.refresh_all_views()

    def _extract_page2_words(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Page 2 Sentences / Notebook Photo",
            str(self.backend.workspace / "data" / "raw_assignments"),
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff *.webp);;All Files (*.*)",
        )
        if not path:
            return
        imported = self.backend.import_files_to([path], "data/raw_assignments", unique=True)
        target = str(imported[0] if imported else path)

        def done(_rc):
            self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
            self.app.refresh_all_views()

        ref_words = (
            "the and for that with this from have which there "
            "because example system process function value data time "
            "The quick brown fox jumps over the lazy dog. "
            "Every student writes with a natural slant, spacing, and rhythm."
        )
        self.app.run_background_task(
            "Auto-Extract Words from Photo",
            lambda log: self.backend.run_script(
                "setup_glyphs.py",
                ["--extract_page2", target, "--ink", self._ink_mode, "--page2_text", ref_words],
                log,
            ),
            done,
        )

    def _generate_specimen_pdf(self):
        out_pdf = self.backend.workspace / "output_pages" / "Handwriting_Visual_Guide.pdf"
        legacy_pdf = self.backend.workspace / "output_pages" / "DSA_Handwriting_Specimen_Guide.pdf"

        def done(rc):
            target = out_pdf if out_pdf.exists() else legacy_pdf
            if rc == 0 and target.exists():
                open_path_in_os(target)
            self.app.refresh_all_views()

        self.app.run_background_task("Generate 2-Page Visual Copy Guide PDF", lambda log: self.backend.run_script("generate_specimen_pdf.py", [], log), done)

    def _on_sheet_photo_dropped(self, paths: list[str]):
        if not paths:
            return
        imported = self.backend.import_files_to([paths[0]], "data/raw_assignments", unique=True)
        if imported:
            self.sheet_entry.setText(str(imported[0]))
            self.glyph_preview.load_image(imported[0])
            self.app.append_log(f"[Drag & Drop] Loaded calibration photo: {imported[0].name}")
        self.app.refresh_all_views()

    def _on_raw_files_dropped(self, paths: list[str]):
        if not paths:
            return
        imported = self.backend.import_files_to(paths, "data/raw_assignments", unique=True)
        if imported:
            self.app.append_log(f"[Drag & Drop] Imported {len(imported)} handwriting file(s) to data/raw_assignments/.")
        self.app.refresh_all_views()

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

    def _harvest_opta_work(self):
        files = self.backend.list_raw_assignment_files()
        if not files:
            QMessageBox.information(
                self,
                "Add Work Files First",
                "Drop or add PDFs or handwritten assignment photos into the list above first.",
            )
            return

        def done(_rc):
            self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
            self.app.refresh_all_views()

        self.app.run_background_task(
            "Option A: Harvest Style & Variants from Work",
            lambda log: self.backend.run_script(
                "setup_glyphs.py",
                ["--harvest_work", str(self.backend.workspace / "data" / "raw_assignments"), "--ink", self._ink_mode],
                log,
            ),
            done,
        )

    def _clear_opta_work(self):
        self.app.run_background_task(
            "Clear Work Variants",
            lambda log: self.backend.run_script("setup_glyphs.py", ["--clear_work_variants"], log),
            lambda _rc: self.app.refresh_all_views(),
        )

    def _on_optb_preset_changed(self, preset: str):
        self._optb_preset = preset
        desc_map = {
            "style": "Crops clean handwriting words & tunes the Style Encoder only (~1 min). Uses crisp Base IAM spelling + your pen style — best for <10 pages or laptops.",
            "balanced": "Crops clean words, trains Style Encoder (20 epochs) + UNet (80 epochs), and auto-benchmarks (~8 min). Safely skips UNet if <180 clean words exist.",
            "deep": "Full customization: 25 Style + 150 UNet epochs + auto-benchmark (~25 min on GPU). Upload 10-15+ unboxed handwriting pages for best spelling & style.",
        }
        self.optb_preset_desc.setText(desc_map.get(preset, ""))
        if preset == "style":
            self.ft_stage_cb.setCurrentText("style_only")
            self.style_epochs_e.setText("25")
        elif preset == "balanced":
            self.ft_stage_cb.setCurrentText("all")
            self.style_epochs_e.setText("20")
            self.diff_epochs_e.setText("80")
        else:
            self.ft_stage_cb.setCurrentText("all")
            self.style_epochs_e.setText("25")
            self.diff_epochs_e.setText("150")

    def _toggle_optb_advanced(self):
        self._optb_adv_open = not self._optb_adv_open
        self.optb_adv_wrap.setVisible(self._optb_adv_open)
        self.optb_adv_btn.setText("Advanced ^" if self._optb_adv_open else "Advanced v")

    def _count_clean_alpha_words(self) -> tuple[int, int]:
        lp = self.backend.workspace / "data" / "processed_dataset" / "labels.txt"
        clean_cnt, total_cnt = 0, 0
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = [p.strip() for p in ln.split(",", 2)]
                if len(parts) == 3 and parts[2]:
                    total_cnt += 1
                    if parts[2].isalpha() and len(parts[2]) >= 4:
                        clean_cnt += 1
        return clean_cnt, total_cnt

    def _run_guided_training(self):
        env = self.backend.probe_environment()
        if not env.option_b_ready:
            if QMessageBox.question(self, "Option B Weights Needed", "DiffusionPen packages & weights are required.\nOpen Settings to download Option B?") == QMessageBox.StandardButton.Yes:
                self.app.show_view("settings")
            return

        raw_files = self.backend.list_raw_assignment_files()
        use_demo = False
        if not raw_files and env.processed_words_count == 0:
            res = QMessageBox.question(
                self,
                "No Handwriting Samples Uploaded",
                "You haven't uploaded any handwriting photos/PDFs yet.\n"
                "Generate a built-in demo page to test training, or click No to add your own handwriting first?",
            )
            if res != QMessageBox.StandardButton.Yes:
                return
            use_demo = True

        preset = self._optb_preset
        run_prep = bool(self.easy_clean_t.isChecked() or env.processed_words_count == 0 or use_demo)
        if env.torch_cuda_ready or env.has_nvidia_gpu:
            dev_arg = "cuda:0"
            unet_batch = "16"
        elif getattr(env, "torch_xpu_ready", False) or getattr(env, "gpu_vendor", "") == "intel_arc":
            dev_arg = "xpu:0"
            unet_batch = "8"
        else:
            dev_arg = "cpu"
            unet_batch = "4"

        save_name = self.ft_save_e.text().strip() or "finetuned_diffusionpen"
        writer_id = self.writer_id_e.text().strip() or "writer_0"

        def job(log):
            if run_prep:
                log("\n[Guided Step 1/3] Cropping & transcribing handwritten words...")
                prep_args = [
                    "--writer_id", writer_id,
                    "--block_size", self.block_size_e.text().strip() or "25",
                    "--c_val", self.c_val_e.text().strip() or "12",
                    "--padding", "4",
                    "--min_len", self.min_len_e.text().strip() or "2",
                    "--max_len", self.max_len_e.text().strip() or "15",
                    "--device", dev_arg.split(":")[0],
                ]
                if self.easy_clean_t.isChecked():
                    prep_args.append("--clean")
                if use_demo:
                    prep_args.append("--demo")
                rc = self.backend.run_script("1_prepare_dataset.py", prep_args, log)
                if rc != 0:
                    return rc

            clean_w, total_w = self._count_clean_alpha_words()
            log(f"\n[Dataset Check] {total_w} total cropped words ({clean_w} clean 4+ letter words).")
            if total_w < 10:
                log("[Error] Too few legible words extracted (<10). Upload clearer handwritten pages and try again.")
                return 1

            stage = "style_only" if preset == "style" else "all"
            if preset == "balanced" and clean_w < 180:
                log(
                    f"[Guidance] Only {clean_w} clean 4+ letter words found (recommend 220+ for full UNet tuning). "
                    "Running Style Encoder personalization cleanly while keeping Base IAM UNet crisp!"
                )
                stage = "style_only"

            s_epochs = "20" if preset == "balanced" else "25"
            d_epochs = "80" if preset == "balanced" else "150"
            log(f"\n[Guided Step 2/3] Training Option B ({stage}, device={dev_arg})...")
            ft_args = [
                "--stage", stage,
                "--style_epochs", s_epochs,
                "--style_batch_size", "32",
                "--diffusion_epochs", d_epochs,
                "--batch_size", unet_batch,
                "--device", dev_arg,
                "--save_path", save_name,
            ]
            rc = self.backend.run_script("2_finetune_model.py", ft_args, log)
            if rc != 0:
                return rc

            log("\n[Guided Step 3/3] Running TrOCR Readability & Style Benchmark...")
            eval_args = [
                "--samples", "8",
                "--device", dev_arg,
                "--save_name", save_name,
            ]
            return self.backend.run_script("evaluate_option_b.py", eval_args, log)

        def done(rc):
            self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
            self.app.refresh_all_views()
            if rc == 0:
                self._open_eval_dialog()

        self.app.run_background_task("Guided Option B Training", job, done)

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

    def _open_eval_dialog(self):
        from gui.views_eval import OptionBEvalDialog
        save_name = self.ft_save_e.text().strip() or "finetuned_diffusionpen"
        dlg = OptionBEvalDialog(self.backend, self.app, save_name=save_name, parent=self)
        dlg.exec()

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
        self.opt_a_split.setVisible(env.show_option_a)
        self.var_card.setVisible(env.show_option_a)
        self.raw_card.setVisible(True)
        self.opta_harvest_box.setVisible(env.show_option_a)
        self.optb_training_wrap.setVisible(env.show_option_b)

        if env.show_option_a and env.show_option_b:
            self.tip_body.setText("Extract 79 core glyphs (Page 1), add custom variations or work PDFs, and fine-tune DiffusionPen.")
        elif env.show_option_b:
            self.tip_body.setText("Upload 5–15+ pages of your handwriting PDFs or photos below to auto-crop words and fine-tune DiffusionPen.")
        else:
            self.tip_body.setText("Print the 2-page calibration sheet (79 boxes + sentences), draw custom variations, or boost Option A with PDFs/photos of your work.")

        sp = self.backend.read_style_profile()
        if sp and sp.get("pages_analyzed", 0) > 0:
            self.opta_harvest_lbl.setText(
                f"Harvested from {sp.get('pages_analyzed', 0)} page(s) ({sp.get('pdfs_count', 0)} PDF)  |  "
                f"Slant: {float(sp.get('slant_deg', 0.0)):+.1f}°  |  "
                f"Spacing: {float(sp.get('word_spacing_mult', 1.0)):.2f}x  |  "
                f"Letter variants: {sp.get('char_variants_total', 0)} (+{sp.get('words_added', 0)} words)"
            )
        else:
            self.opta_harvest_lbl.setText("Optional: Upload PDFs or photos of your handwritten work above, then click Harvest to learn slant, spacing & extra variants.")

        gc = env.glyph_counts
        self.glyph_summary_lbl.setText(
            f"Glyphs: {env.total_glyphs}  |  A-Z: {gc.get('upper', 0)}  |  a-z: {gc.get('lower', 0)}  |  "
            f"0-9: {gc.get('digits', 0)}  |  Sym: {gc.get('symbols', 0)}  |  Words: {env.custom_word_count}"
        )
        if self.cal_card.badge:
            if env.total_glyphs >= 50:
                self.cal_card.badge.update_badge(f"READY ({env.total_glyphs})", "green")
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

        vendor = getattr(env, "gpu_vendor", "cpu")
        auto_dev = "cuda:0" if (env.has_nvidia_gpu or env.torch_cuda_ready) else ("xpu:0" if (vendor == "intel_arc" or getattr(env, "torch_xpu_ready", False)) else "cpu")
        if self.prep_device_e.text().strip() in ("", "auto", "cuda", "xpu", "cpu"):
            self.prep_device_e.setText(auto_dev.split(":")[0])
        if self.ft_device_e.text().strip() in ("", "auto", "cuda:0", "xpu:0", "cpu"):
            self.ft_device_e.setText(auto_dev)

        hw_mode_str = "CUDA GPU" if "cuda" in auto_dev else ("Intel Arc XPU" if "xpu" in auto_dev else "CPU Mode (Quick Style recommended)")
        self.optb_hw_lbl.setText(f"Compute: {hw_mode_str}")

        clean_w, _total_w = self._count_clean_alpha_words()
        if not env.option_b_ready:
            self.optb_stage_badge.update_badge("NEEDS SETUP", "yellow")
            self.optb_notice.setText("Option B packages or weights aren't fully installed yet. Open Settings to download Option B.")
        elif clean_w >= 220:
            self.optb_stage_badge.update_badge("DATASET READY", "green")
            self.optb_notice.setText(
                f"Uploaded Files: {len(self._raw_paths)}  |  Words Ready: {env.processed_words_count} ({clean_w} clean 4+ char)  |  "
                f"Fine-Tuned Model: {'Saved' if env.finetuned_ckpt_ready else 'Not trained yet'}"
            )
        elif env.processed_words_count > 0:
            self.optb_stage_badge.update_badge("QUICK STYLE READY", "cyan")
            self.optb_notice.setText(
                f"Uploaded Files: {len(self._raw_paths)}  |  Words: {env.processed_words_count} ({clean_w}/220 clean for UNet)  |  "
                "Tip: Use 'Quick Style Match' or add more unboxed handwriting pages."
            )
        else:
            self.optb_stage_badge.update_badge("STEP 1: UPLOAD PAGES", "orange")
            self.optb_notice.setText(
                f"Uploaded Files: {len(self._raw_paths)}  |  No word crops yet — upload 5-15 pages above and click 'Prepare Words, Train AI & Benchmark'."
            )

        ev = self.backend.read_option_b_eval()
        if ev:
            sim_s = f"{float(ev['style_similarity_pct']):.1f}%" if ev.get("style_similarity_pct") is not None else "N/A"
            self.optb_eval_lbl.setText(
                f"Latest Benchmark ({ev.get('evaluated_at', '')}): {ev.get('grade', '')}  |  "
                f"OCR Readability: {float(ev.get('ocr_char_accuracy_pct', 0.0)):.1f}%  |  Style Match: {sim_s}"
            )
        else:
            self.optb_eval_lbl.setText("Model Quality: Not benchmarked yet — auto-runs after 1-click training, or click 'Evaluate Model Quality...'.")
