"""
Step 2 View: Blank Notebook Templates (Optional, PySide6 Rounded Modern UI)
- Upload optional blank Left / Right / Cover photos
- Or generate crisp cream digital ruled paper templates in one click
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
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
    """Manage optional blank notebook templates and pre-written Cover pages."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._tpl_paths: list[Path] = []
        self._build_ui()

    def _build_ui(self):
        lay = self.page_layout

        hdr = QHBoxLayout()
        t = QLabel("Step 2: Blank Notebook Templates (Optional)")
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
        tt = QLabel("ADD YOUR BLANK NOTEBOOK PHOTOS (IF YOU WANT)")
        tt.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 700; font-size: 10pt; background: transparent;")
        tl.addWidget(tt)
        tb = QLabel(
            "• Take flat, well-lit overhead photos of blank pages from your own lined or spiral notebook.\n"
            "• Use '+ Add Left Page' (spiral rings on the right) and '+ Add Right Page' (spiral rings on the left) so margins clear rings.\n"
            "• Optional Cover Page: Photograph a page with your physically written Title / Name / Roll No on lines 1-3.\n"
            "• No notebook photos handy? Click 'Generate Digital Ruled Paper' to create realistic ruled templates automatically."
        )
        tb.setWordWrap(True)
        tb.setStyleSheet(f"color: {Palette.FOREGROUND}; line-height: 145%; background: transparent;")
        tl.addWidget(tb)
        lay.addWidget(tip)

        split = QHBoxLayout()
        split.setSpacing(14)

        self.card = CardFrame(
            "Templates in data/blank_templates/",
            "Select any template below to preview it cleanly on the right.",
            accent=Palette.PURPLE,
            badge_text="0 TEMPLATES",
        )

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        b_l = AnimatedButton("+ Add Left Page Photo", "cyan")
        b_l.clicked.connect(lambda: self._add_template("left_"))
        b_r = AnimatedButton("+ Add Right Page Photo", "primary")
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
        self.listbox.setMinimumHeight(230)
        self.listbox.currentRowChanged.connect(self._on_select)
        self.card.body_layout.addWidget(self.listbox, 1)

        r3 = QHBoxLayout()
        r3.setSpacing(8)
        b_chk = AnimatedButton("Inspect Ruled Lines", "outline_cyan")
        b_chk.clicked.connect(self._inspect_lines)
        b_del = AnimatedButton("Remove Selected", "danger")
        b_del.clicked.connect(self._remove_selected)
        b_fld = AnimatedButton("Open Folder", "secondary")
        b_fld.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "blank_templates"))
        r3.addWidget(b_chk)
        r3.addWidget(b_del)
        r3.addWidget(b_fld)
        r3.addStretch(1)
        self.card.body_layout.addLayout(r3)

        split.addWidget(self.card, 5)
        self.preview = ImagePreviewCard("Template Preview", min_height=420)
        split.addWidget(self.preview, 5)
        lay.addLayout(split, 1)

    def _classify(self, path: Path) -> str:
        low = path.name.lower()
        if any(k in low for k in ("cover", "p1_", "page1", "first_page")):
            return "COVER P1"
        if "left" in low:
            return "LEFT"
        if "right" in low:
            return "RIGHT"
        return "GENERAL"

    def _add_template(self, prefix: str):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Blank Notebook Photo(s)",
            str(self.backend.workspace),
            "Images (*.jpg *.jpeg *.png *.bmp);;All Files (*.*)",
        )
        if paths:
            imported = self.backend.import_files_to(paths, "data/blank_templates", prefix=prefix)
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
            target.unlink(missing_ok=True)
            self.app.refresh_all_views()

    def refresh_status(self, env: EnvStatus):
        self._tpl_paths = self.backend.list_template_files()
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
