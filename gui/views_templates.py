"""
Step 2 View: Blank Notebook Templates & Multi-Page Sequencing (PySide6 Rounded Modern UI)
- Upload MULTIPLE blank Left / Right / Cover photos cleanly without overwriting
- Choose output sequence: Loop Right->Left->Right->Left, Left->Right, or Custom Page Order
- Or generate crisp cream digital ruled paper templates in one click
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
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
    CardFrame,
    ImagePreviewCard,
    SmoothScrollPage,
    open_path_in_os,
)


class BlankTemplatesView(SmoothScrollPage):
    """Manage multiple blank Left/Right/Cover notebook templates and output page ordering."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._tpl_paths: list[Path] = []
        self._seq_mode = self.backend.config.get("template_sequence_mode", "auto_rl")
        self._custom_order: list[str] = list(self.backend.config.get("custom_template_order", []))
        self._build_ui()

    def _build_ui(self):
        lay = self.page_layout

        hdr = QHBoxLayout()
        t = QLabel("Step 2: Blank Notebook Templates & Page Order")
        t.setObjectName("PageTitle")
        hdr.addWidget(t)
        hdr.addStretch(1)
        nxt = AnimatedButton("Next: Render Assignment ->", "success")
        nxt.clicked.connect(lambda: self.app.show_view("render"))
        hdr.addWidget(nxt)
        lay.addLayout(hdr)

        tip = QFrame()
        tip.setObjectName("BannerCyan")
        tl = QVBoxLayout(tip)
        tl.setContentsMargins(18, 14, 18, 14)
        tl.setSpacing(6)
        tt = QLabel("MULTIPLE BLANK NOTEBOOK PAGES & OUTPUT ORDER")
        tt.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 700; font-size: 10pt; background: transparent;")
        tl.addWidget(tt)
        tb = QLabel(
            "• Add as many different blank Left Page and Right Page photos as you want—new uploads are kept safely without overwriting.\n"
            "• By default, multi-page PDFs cycle automatically Right -> Left -> Right -> Left across all added Left/Right sheets.\n"
            "• Want an exact custom sequence (e.g. Cover -> Right #1 -> Left #2 -> Right #2)? Switch Page Sequence to Custom Order below."
        )
        tb.setWordWrap(True)
        tb.setStyleSheet(f"color: {Palette.FOREGROUND}; line-height: 145%; background: transparent;")
        tl.addWidget(tb)
        lay.addWidget(tip)

        split = QHBoxLayout()
        split.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        self.card = CardFrame(
            "1. Templates in data/blank_templates/",
            "Select any template to preview it on the right or add it to a custom order.",
            accent=Palette.PURPLE,
            badge_text="0 TEMPLATES",
        )

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        b_l = AnimatedButton("+ Add Left Page Photo(s)", "cyan")
        b_l.clicked.connect(lambda: self._add_template("left_"))
        b_r = AnimatedButton("+ Add Right Page Photo(s)", "primary")
        b_r.clicked.connect(lambda: self._add_template("right_"))
        r1.addWidget(b_l)
        r1.addWidget(b_r)
        r1.addStretch(1)
        self.card.body_layout.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        b_cov = AnimatedButton("+ Add Cover Page (Pre-Written P1)", "secondary")
        b_cov.clicked.connect(lambda: self._add_template("cover_page_"))
        b_gen = AnimatedButton("Generate Digital Ruled Paper", "outline_purple")
        b_gen.clicked.connect(self._generate_digital)
        r2.addWidget(b_cov)
        r2.addWidget(b_gen)
        r2.addStretch(1)
        self.card.body_layout.addLayout(r2)

        self.listbox = QListWidget()
        self.listbox.setMinimumHeight(175)
        self.listbox.currentRowChanged.connect(self._on_select)
        self.card.body_layout.addWidget(self.listbox, 1)

        r3 = QHBoxLayout()
        r3.setSpacing(8)
        b_chk = AnimatedButton("Inspect Ruled Lines", "outline_cyan", compact=True)
        b_chk.clicked.connect(self._inspect_lines)
        b_del = AnimatedButton("Remove Selected", "danger", compact=True)
        b_del.clicked.connect(self._remove_selected)
        b_fld = AnimatedButton("Open Folder", "secondary", compact=True)
        b_fld.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "blank_templates"))
        r3.addWidget(b_chk)
        r3.addWidget(b_del)
        r3.addWidget(b_fld)
        r3.addStretch(1)
        self.card.body_layout.addLayout(r3)
        left_col.addWidget(self.card)

        # Page Appearance / Output Sequence Card
        self.seq_card = CardFrame(
            "2. Multi-Page Output Appearance Order",
            "Choose how Left and Right templates alternate across generated pages.",
            accent=Palette.CYAN,
            badge_text="R -> L LOOP",
        )
        self.seq_group = QButtonGroup(self)
        self.rb_rl = QRadioButton("Loop Right -> Left -> Right -> Left (Notebook Spread Default)")
        self.rb_lr = QRadioButton("Loop Left -> Right -> Left -> Right")
        self.rb_custom = QRadioButton("Custom Page Order (Repeat Sequence Below)")
        for rb, mode in ((self.rb_rl, "auto_rl"), (self.rb_lr, "auto_lr"), (self.rb_custom, "custom")):
            self.seq_group.addButton(rb)
            rb.setChecked(self._seq_mode == mode)
            rb.toggled.connect(lambda on, m=mode: on and self._set_seq_mode(m))
            self.seq_card.body_layout.addWidget(rb)

        self.custom_panel = QFrame()
        self.custom_panel.setObjectName("SubPanel")
        cp_l = QVBoxLayout(self.custom_panel)
        cp_l.setContentsMargins(10, 10, 10, 10)
        cp_l.setSpacing(6)

        self.order_list = QListWidget()
        self.order_list.setFixedHeight(105)
        cp_l.addWidget(self.order_list)

        ord_btns = QHBoxLayout()
        ord_btns.setSpacing(6)
        b_add_seq = AnimatedButton("+ Add Selected Template", "cyan", compact=True)
        b_add_seq.clicked.connect(self._append_to_order)
        b_up = AnimatedButton("Up", "secondary", compact=True)
        b_up.clicked.connect(lambda: self._move_order(-1))
        b_dn = AnimatedButton("Down", "secondary", compact=True)
        b_dn.clicked.connect(lambda: self._move_order(1))
        b_rm_seq = AnimatedButton("Remove", "danger", compact=True)
        b_rm_seq.clicked.connect(self._remove_order_item)
        b_clr_seq = AnimatedButton("Clear", "ghost", compact=True)
        b_clr_seq.clicked.connect(self._clear_order)
        for b in (b_add_seq, b_up, b_dn, b_rm_seq, b_clr_seq):
            ord_btns.addWidget(b)
        ord_btns.addStretch(1)
        cp_l.addLayout(ord_btns)

        self.seq_card.body_layout.addWidget(self.custom_panel)
        left_col.addWidget(self.seq_card)

        split.addLayout(left_col, 5)
        self.preview = ImagePreviewCard("Template Preview", min_height=480)
        split.addWidget(self.preview, 5)
        lay.addLayout(split, 1)

        self._refresh_order_ui()

    def _classify(self, path: Path) -> str:
        low = path.name.lower()
        if any(k in low for k in ("cover", "p1_", "page1", "first_page")):
            return "COVER P1"
        if "left" in low:
            return "LEFT"
        if "right" in low:
            return "RIGHT"
        return "GENERAL"

    def _set_seq_mode(self, mode: str):
        self._seq_mode = mode
        self.backend.config["template_sequence_mode"] = mode
        self.backend.save_config()
        self._refresh_order_ui()
        self.app.refresh_all_views()

    def _save_custom_order(self):
        self.backend.config["custom_template_order"] = list(self._custom_order)
        self.backend.save_config()
        self._refresh_order_ui()

    def _append_to_order(self):
        row = self.listbox.currentRow()
        if not (0 <= row < len(self._tpl_paths)):
            QMessageBox.information(self, "Select Template", "Select a template in list 1 above first.")
            return
        self._custom_order.append(self._tpl_paths[row].name)
        if self._seq_mode != "custom":
            self.rb_custom.setChecked(True)
        self._save_custom_order()

    def _move_order(self, delta: int):
        row = self.order_list.currentRow()
        new_row = row + delta
        if 0 <= row < len(self._custom_order) and 0 <= new_row < len(self._custom_order):
            self._custom_order[row], self._custom_order[new_row] = self._custom_order[new_row], self._custom_order[row]
            self._save_custom_order()
            self.order_list.setCurrentRow(new_row)

    def _remove_order_item(self):
        row = self.order_list.currentRow()
        if 0 <= row < len(self._custom_order):
            self._custom_order.pop(row)
            self._save_custom_order()

    def _clear_order(self):
        self._custom_order.clear()
        self._save_custom_order()

    def _refresh_order_ui(self):
        self.custom_panel.setVisible(self._seq_mode == "custom")
        self.order_list.clear()
        for idx, name in enumerate(self._custom_order, 1):
            self.order_list.addItem(QListWidgetItem(f"Page {idx}:  {name}"))
        if self.seq_card.badge:
            if self._seq_mode == "auto_lr":
                self.seq_card.badge.update_badge("L -> R LOOP", "purple")
            elif self._seq_mode == "custom":
                self.seq_card.badge.update_badge(f"CUSTOM ({len(self._custom_order)})", "green" if self._custom_order else "yellow")
            else:
                self.seq_card.badge.update_badge("R -> L LOOP", "cyan")

    def _add_template(self, prefix: str):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Blank Notebook Photo(s)",
            str(self.backend.workspace),
            "Images (*.jpg *.jpeg *.png *.bmp *.webp);;All Files (*.*)",
        )
        if paths:
            imported = self.backend.import_files_to(paths, "data/blank_templates", prefix=prefix, unique=True)
            self.app.refresh_all_views()
            if imported:
                self.preview.load_image(imported[0], f"[{self._classify(imported[0])}] {imported[0].name}")

    def _generate_digital(self):
        created = self.backend.generate_clean_ruled_templates()
        self.app.append_log(f"[Templates] Generated digital ruled paper templates: {[p.name for p in created]}")
        self.app.refresh_all_views()
        if created:
            self.preview.load_image(created[0], f"[LEFT] {created[0].name}")

    def _on_select(self, row: int):
        if 0 <= row < len(self._tpl_paths):
            p = self._tpl_paths[row]
            self.preview.load_image(p, f"[{self._classify(p)}] {p.name}")

    def _inspect_lines(self):
        row = self.listbox.currentRow()
        if not (0 <= row < len(self._tpl_paths)):
            QMessageBox.information(self, "Select Template", "Select a template from the list first.")
            return
        p = self._tpl_paths[row]
        side = "right" if "right" in p.name.lower() else "left"
        code = (
            "import importlib.util; from pathlib import Path\n"
            "spec = importlib.util.spec_from_file_location('r3', '3_render_on_template.py')\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            f"prof = m.analyze_template_profile(Path({str(p)!r}), page_side={side!r})\n"
            "print(f'[Template Check] {prof.path.name}: {len(prof.ruled_lines)} ruled lines | spacing={prof.line_spacing}px | margins=({prof.left_margin}, {prof.right_margin})')\n"
        )
        self.app.run_background_task(f"Inspect {p.name}", lambda log: self.backend.run_python_code(code, log), None)

    def _remove_selected(self):
        row = self.listbox.currentRow()
        if not (0 <= row < len(self._tpl_paths)):
            return
        target = self._tpl_paths[row]
        if QMessageBox.question(self, "Remove Template", f"Delete {target.name} from data/blank_templates/?") == QMessageBox.StandardButton.Yes:
            self._custom_order = [n for n in self._custom_order if n != target.name]
            self.backend.config["custom_template_order"] = list(self._custom_order)
            self.backend.save_config()
            target.unlink(missing_ok=True)
            self.app.refresh_all_views()

    def refresh_status(self, env: EnvStatus):
        self._tpl_paths = self.backend.list_template_files()
        existing_names = {p.name for p in self._tpl_paths}
        self._custom_order = [n for n in self._custom_order if n in existing_names]
        self._refresh_order_ui()

        self.listbox.clear()
        for p in self._tpl_paths:
            role = self._classify(p)
            self.listbox.addItem(QListWidgetItem(f"[{role:<8}]  {p.name}"))
        if self.card.badge:
            self.card.badge.update_badge(
                f"{len(self._tpl_paths)} READY" if self._tpl_paths else "OPTIONAL / NONE",
                "green" if self._tpl_paths else "yellow",
            )
        if self._tpl_paths and self.preview._current_path is None:
            self.preview.load_image(self._tpl_paths[0], f"[{self._classify(self._tpl_paths[0])}] {self._tpl_paths[0].name}")
        elif not self._tpl_paths:
            self.preview.set_empty_message("No blank templates added yet.\nUpload notebook photos or generate digital ruled paper.")
