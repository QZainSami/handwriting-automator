"""
Step 2 View: Blank Notebook Templates, Visual Margin Inspector & Multi-Page Sequencing
- Prefix-safe template classification and imports (never produces left_right_page.jpg)
- Interactive TemplateMarginInspectorDialog overlaying detected ruled lines, red margin rules,
  and draggable Left / Right writable margins + Skip Top Lines persisted to template_margins.json
"""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gui.backend import AppBackend, EnvStatus
from gui.theme import MONO_FONT, Palette, UI_FONT
from gui.widgets import (
    AnimatedButton,
    CardFrame,
    ImagePreviewCard,
    SegmentedPills,
    SmoothScrollPage,
    StatusBadge,
    enable_file_drop,
    open_path_in_os,
)


class _MarginOverlayCanvas(QWidget):
    """Interactive template preview canvas with draggable Left/Right margin guides and ruled-line overlay."""

    marginsDragged = Signal(float, float)

    def __init__(self, template_path: Path, geom: dict, parent=None):
        super().__init__(parent)
        self.setMinimumSize(460, 520)
        self.setMouseTracking(True)
        reader = QImageReader(str(template_path))
        reader.setAutoTransform(True)
        qim = reader.read()
        self._pixmap = QPixmap.fromImage(qim) if not qim.isNull() else QPixmap()
        self._geom = geom
        self._img_w = max(1, int(geom.get("width") or (self._pixmap.width() if not self._pixmap.isNull() else 1000)))
        self._img_h = max(1, int(geom.get("height") or (self._pixmap.height() if not self._pixmap.isNull() else 1400)))
        self._left_pct = round(float(geom.get("left_margin", int(self._img_w * 0.08))) * 100.0 / self._img_w, 2)
        self._right_pct = round(float(geom.get("right_margin", int(self._img_w * 0.86))) * 100.0 / self._img_w, 2)
        self._skip_top = int(geom.get("skip_top_lines", 0))
        self._drag_handle: Optional[str] = None

    def set_state(self, left_pct: float, right_pct: float, skip_top: int):
        self._left_pct = max(1.0, min(48.0, float(left_pct)))
        self._right_pct = max(self._left_pct + 20.0, min(99.0, float(right_pct)))
        self._skip_top = max(0, int(skip_top))
        self.update()

    def _image_rect(self) -> QRectF:
        pad = 14.0
        avail_w = max(20.0, self.width() - pad * 2)
        avail_h = max(20.0, self.height() - pad * 2)
        sc = min(avail_w / float(self._img_w), avail_h / float(self._img_h))
        dw = self._img_w * sc
        dh = self._img_h * sc
        dx = (self.width() - dw) * 0.5
        dy = (self.height() - dh) * 0.5
        return QRectF(dx, dy, dw, dh)

    def _x_for_pct(self, rect: QRectF, pct: float) -> float:
        return rect.left() + rect.width() * (pct / 100.0)

    def _pct_for_x(self, rect: QRectF, px: float) -> float:
        if rect.width() <= 1.0:
            return 10.0
        return ((px - rect.left()) / rect.width()) * 100.0

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            rect = self._image_rect()
            mx = event.position().x()
            lx = self._x_for_pct(rect, self._left_pct)
            rx = self._x_for_pct(rect, self._right_pct)
            if abs(mx - lx) <= 14.0:
                self._drag_handle = "left"
            elif abs(mx - rx) <= 14.0:
                self._drag_handle = "right"
            else:
                self._drag_handle = None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        rect = self._image_rect()
        mx = event.position().x()
        if self._drag_handle == "left":
            pct = max(1.0, min(min(48.0, self._right_pct - 20.0), self._pct_for_x(rect, mx)))
            self._left_pct = round(pct, 2)
            self.marginsDragged.emit(self._left_pct, self._right_pct)
            self.update()
        elif self._drag_handle == "right":
            pct = max(self._left_pct + 20.0, min(99.0, self._pct_for_x(rect, mx)))
            self._right_pct = round(pct, 2)
            self.marginsDragged.emit(self._left_pct, self._right_pct)
            self.update()
        else:
            lx = self._x_for_pct(rect, self._left_pct)
            rx = self._x_for_pct(rect, self._right_pct)
            if abs(mx - lx) <= 12.0 or abs(mx - rx) <= 12.0:
                self.setCursor(QCursor(Qt.CursorShape.SizeHorCursor))
            else:
                self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_handle = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        outer = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor(Palette.BORDER), 1.0))
        p.setBrush(QColor(Palette.SUB_PANEL_BG))
        p.drawRoundedRect(outer, 10, 10)

        rect = self._image_rect()
        if not self._pixmap.isNull():
            p.drawPixmap(rect.toRect(), self._pixmap)
        else:
            p.fillRect(rect, QColor("#F8FAFC"))

        lx = self._x_for_pct(rect, self._left_pct)
        rx = self._x_for_pct(rect, self._right_pct)
        sc_x = rect.width() / float(self._img_w)
        sc_y = rect.height() / float(self._img_h)

        # Shade excluded outer margin zones (spiral coils, holes, outer border)
        shade = QColor(15, 23, 42, 92)
        if lx > rect.left():
            p.fillRect(QRectF(rect.left(), rect.top(), lx - rect.left(), rect.height()), shade)
        if rx < rect.right():
            p.fillRect(QRectF(rx, rect.top(), rect.right() - rx, rect.height()), shade)

        # Highlight detected printed red/pink vertical margin line(s)
        for rx_key in ("red_left_x", "red_right_x"):
            red_val = self._geom.get(rx_key)
            if red_val is not None:
                px_red = rect.left() + float(red_val) * sc_x
                p.setPen(QPen(QColor("#FB7185"), 1.6, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(px_red, rect.top()), QPointF(px_red, rect.bottom()))

        # Draw top header rule indicator
        hdr_y = int(self._geom.get("header_rule_y", 0))
        if hdr_y > 0:
            py_hdr = rect.top() + hdr_y * sc_y
            p.setPen(QPen(QColor(148, 163, 184, 190), 1.3, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(lx, py_hdr), QPointF(rx, py_hdr))

        # Draw 2D detected ruled lines inside writable area
        curves = self._geom.get("line_curves") or []
        for idx, pair in enumerate(curves):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            xs, ys = pair
            if not xs or not ys:
                continue
            is_skipped = idx < self._skip_top
            col = QColor(245, 158, 11, 175) if is_skipped else QColor(14, 165, 233, 210)
            style = Qt.PenStyle.DashLine if is_skipped else Qt.PenStyle.SolidLine
            p.setPen(QPen(col, 1.5, style))

            pts = []
            for x_img, y_img in zip(xs, ys):
                px = max(lx, min(rx, rect.left() + float(x_img) * sc_x))
                py = rect.top() + float(y_img) * sc_y
                pts.append(QPointF(px, py))
            if pts:
                pts[0] = QPointF(lx, pts[0].y())
                pts[-1] = QPointF(rx, pts[-1].y())
                path = QPainterPath(pts[0])
                for pt in pts[1:]:
                    path.lineTo(pt)
                p.drawPath(path)

        # Draw draggable Left & Right margin lines + pill tags
        for x_line, label, col_hex in [
            (lx, f"L {self._left_pct:.1f}%", "#22C55E"),
            (rx, f"R {self._right_pct:.1f}%", "#10B981"),
        ]:
            p.setPen(QPen(QColor(col_hex), 2.4))
            p.drawLine(QPointF(x_line, rect.top()), QPointF(x_line, rect.bottom()))
            tag_rect = QRectF(x_line - 31, rect.top() + 8, 62, 20)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(15, 23, 42, 215))
            p.drawRoundedRect(tag_rect, 5, 5)
            p.setPen(QColor(col_hex))
            p.setFont(QFont(MONO_FONT, 7.8, QFont.Weight.Bold))
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, label)


class TemplateMarginInspectorDialog(QDialog):
    """Interactive visual inspector for ruled lines, red margin lines, and custom Left/Right margins."""

    def __init__(self, backend: AppBackend, template_path: Path, on_saved=None, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.template_path = Path(template_path)
        self.on_saved = on_saved
        self.geom = self.backend.inspect_template_geometry(self.template_path)
        self._img_w = max(1, int(self.geom.get("width", 1000)))
        self._img_h = max(1, int(self.geom.get("height", 1400)))
        self._updating = False

        self.setWindowTitle(f"Visual Line & Margin Inspector — {self.template_path.name}")
        self.resize(940, 620)
        self._build_ui()

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(16)

        self.canvas = _MarginOverlayCanvas(self.template_path, self.geom, self)
        self.canvas.marginsDragged.connect(self._on_canvas_dragged)
        root.addWidget(self.canvas, 6)

        right = QFrame()
        right.setObjectName("CardFrame")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(16, 16, 16, 16)
        rl.setSpacing(12)

        hdr = QHBoxLayout()
        title = QLabel(self.template_path.name)
        title.setObjectName("CardTitle")
        title.setWordWrap(True)
        self.badge = StatusBadge(
            "CUSTOM" if self.geom.get("has_override") else "AUTO-DETECTED",
            "purple" if self.geom.get("has_override") else "green",
        )
        hdr.addWidget(title, 1)
        hdr.addWidget(self.badge)
        rl.addLayout(hdr)

        lines_cnt = len(self.geom.get("ruled_lines") or [])
        spacing = int(self.geom.get("line_spacing", 0))
        side = str(self.geom.get("side", "left")).upper()
        red_l = self.geom.get("red_left_x")
        red_r = self.geom.get("red_right_x")
        red_info = []
        if red_l is not None:
            red_info.append(f"Left red rule @ {red_l * 100.0 / self._img_w:.1f}%")
        if red_r is not None:
            red_info.append(f"Right red rule @ {red_r * 100.0 / self._img_w:.1f}%")
        red_str = (" · " + ", ".join(red_info)) if red_info else ""

        stats = QLabel(
            f"Size: {self._img_w}×{self._img_h}px  |  Side: {side}\n"
            f"Detected Lines: {lines_cnt}  |  Spacing: {spacing}px{red_str}"
        )
        stats.setObjectName("MonoPill")
        stats.setWordWrap(True)
        rl.addWidget(stats)

        hint = QLabel(
            "Drag the green Left / Right margin lines directly on the page preview (or tune below) so handwriting "
            "stays strictly inside clean ruled paper, clear of spiral rings and red margin rules."
        )
        hint.setObjectName("MutedText")
        hint.setWordWrap(True)
        rl.addWidget(hint)

        init_l = round(float(self.geom.get("left_margin", int(self._img_w * 0.08))) * 100.0 / self._img_w, 1)
        init_r = round(float(self.geom.get("right_margin", int(self._img_w * 0.85))) * 100.0 / self._img_w, 1)
        init_skip = int(self.geom.get("skip_top_lines", 0))

        # Left Margin (%)
        rl.addWidget(QLabel("Left Writable Margin (% of page width):"))
        l_row = QHBoxLayout()
        self.left_slider = QSlider(Qt.Orientation.Horizontal)
        self.left_slider.setRange(10, 480)
        self.left_slider.setValue(int(round(init_l * 10)))
        self.left_spin = QDoubleSpinBox()
        self.left_spin.setRange(1.0, 48.0)
        self.left_spin.setSingleStep(0.5)
        self.left_spin.setDecimals(1)
        self.left_spin.setSuffix("%")
        self.left_spin.setValue(init_l)
        l_row.addWidget(self.left_slider, 1)
        l_row.addWidget(self.left_spin)
        rl.addLayout(l_row)

        # Right Margin (%)
        rl.addWidget(QLabel("Right Writable Margin (% of page width):"))
        r_row = QHBoxLayout()
        self.right_slider = QSlider(Qt.Orientation.Horizontal)
        self.right_slider.setRange(400, 990)
        self.right_slider.setValue(int(round(init_r * 10)))
        self.right_spin = QDoubleSpinBox()
        self.right_spin.setRange(40.0, 99.0)
        self.right_spin.setSingleStep(0.5)
        self.right_spin.setDecimals(1)
        self.right_spin.setSuffix("%")
        self.right_spin.setValue(init_r)
        r_row.addWidget(self.right_slider, 1)
        r_row.addWidget(self.right_spin)
        rl.addLayout(r_row)

        # Skip Top Ruled Lines
        s_row = QHBoxLayout()
        s_lbl = QLabel("Skip Top Ruled Lines (leave blank header rows):")
        s_lbl.setWordWrap(True)
        self.skip_spin = QSpinBox()
        self.skip_spin.setRange(0, min(15, max(0, lines_cnt - 1)))
        self.skip_spin.setValue(init_skip)
        s_row.addWidget(s_lbl, 1)
        s_row.addWidget(self.skip_spin)
        rl.addLayout(s_row)

        legend = QLabel(
            "Cyan lines = active writing baselines · Amber dashed = skipped top lines · "
            "Pink dashed = detected printed red margin rule"
        )
        legend.setObjectName("MutedText")
        legend.setWordWrap(True)
        rl.addWidget(legend)

        rl.addStretch(1)

        btns = QHBoxLayout()
        b_reset = AnimatedButton("Reset Auto-Detect", "secondary")
        b_reset.clicked.connect(self._reset_auto)
        b_save = AnimatedButton("Save Margins", "success")
        b_save.clicked.connect(self._save_margins)
        b_close = AnimatedButton("Cancel", "ghost")
        b_close.clicked.connect(self.reject)
        btns.addWidget(b_reset)
        btns.addStretch(1)
        btns.addWidget(b_close)
        btns.addWidget(b_save)
        rl.addLayout(btns)

        root.addWidget(right, 4)

        self.left_slider.valueChanged.connect(lambda v: self._sync_controls(left_pct=v / 10.0))
        self.left_spin.valueChanged.connect(lambda v: self._sync_controls(left_pct=v))
        self.right_slider.valueChanged.connect(lambda v: self._sync_controls(right_pct=v / 10.0))
        self.right_spin.valueChanged.connect(lambda v: self._sync_controls(right_pct=v))
        self.skip_spin.valueChanged.connect(lambda _v: self._sync_controls())

    def _on_canvas_dragged(self, left_pct: float, right_pct: float):
        self._sync_controls(left_pct=left_pct, right_pct=right_pct, from_canvas=True)

    def _sync_controls(
        self,
        left_pct: Optional[float] = None,
        right_pct: Optional[float] = None,
        from_canvas: bool = False,
    ):
        if self._updating:
            return
        self._updating = True
        try:
            l_val = self.left_spin.value() if left_pct is None else float(left_pct)
            r_val = self.right_spin.value() if right_pct is None else float(right_pct)
            l_val = max(1.0, min(48.0, l_val))
            if r_val < l_val + 20.0:
                if left_pct is not None and right_pct is None:
                    l_val = max(1.0, r_val - 20.0)
                else:
                    r_val = min(99.0, l_val + 20.0)
            r_val = max(l_val + 20.0, min(99.0, r_val))

            self.left_spin.setValue(round(l_val, 1))
            self.left_slider.setValue(int(round(l_val * 10)))
            self.right_spin.setValue(round(r_val, 1))
            self.right_slider.setValue(int(round(r_val * 10)))
            if not from_canvas:
                self.canvas.set_state(l_val, r_val, self.skip_spin.value())
        finally:
            self._updating = False

    def _reset_auto(self):
        self.backend.reset_template_margins(self.template_path.name)
        auto_l = round(float(self.geom.get("auto_left_margin", int(self._img_w * 0.08))) * 100.0 / self._img_w, 1)
        auto_r = round(float(self.geom.get("auto_right_margin", int(self._img_w * 0.85))) * 100.0 / self._img_w, 1)
        self.skip_spin.setValue(0)
        self._sync_controls(left_pct=auto_l, right_pct=auto_r)
        self.badge.update_badge("AUTO-DETECTED", "green")
        if self.on_saved:
            self.on_saved()

    def _save_margins(self):
        self.backend.save_template_margins(
            self.template_path.name,
            left_pct=self.left_spin.value(),
            right_pct=self.right_spin.value(),
            skip_top_lines=self.skip_spin.value(),
        )
        self.badge.update_badge("CUSTOM", "purple")
        if self.on_saved:
            self.on_saved()
        self.accept()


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
        h_left = QVBoxLayout()
        h_left.setSpacing(2)
        t = QLabel("Blank Templates & Page Order")
        t.setObjectName("PageTitle")
        sub = QLabel(
            "Add multiple Left & Right blank notebook photos (auto-detects spiral rings & red margin lines, "
            "or tune visually per template) and pick how pages cycle in the final PDF."
        )
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        h_left.addWidget(t)
        h_left.addWidget(sub)
        hdr.addLayout(h_left, 1)

        b_gen = AnimatedButton("Generate Digital Paper", "secondary")
        b_gen.clicked.connect(self._generate_digital)
        hdr.addWidget(b_gen)
        nxt = AnimatedButton("Next: Render Studio ->", "primary")
        nxt.clicked.connect(lambda: self.app.show_view("render"))
        hdr.addWidget(nxt)
        lay.addLayout(hdr)

        split = QHBoxLayout()
        split.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        self.card = CardFrame(
            "Templates in data/blank_templates/",
            "Select any template to preview it, visually inspect/drag writable margins, or add to a custom page order.",
            badge_text="0 TEMPLATES",
        )

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        b_l = AnimatedButton("+ Add Left Photo(s)", "primary")
        b_l.clicked.connect(lambda: self._add_template("left_"))
        b_r = AnimatedButton("+ Add Right Photo(s)", "primary")
        b_r.clicked.connect(lambda: self._add_template("right_"))
        b_cov = AnimatedButton("+ Add Cover (P1)", "secondary")
        b_cov.clicked.connect(lambda: self._add_template("cover_page_"))
        r1.addWidget(b_l)
        r1.addWidget(b_r)
        r1.addWidget(b_cov)
        r1.addStretch(1)
        self.card.body_layout.addLayout(r1)

        self.listbox = QListWidget()
        self.listbox.setMinimumHeight(185)
        self.listbox.currentRowChanged.connect(self._on_select)
        self.listbox.itemDoubleClicked.connect(lambda _it: self._inspect_lines())
        self.card.body_layout.addWidget(self.listbox, 1)

        r3 = QHBoxLayout()
        r3.setSpacing(8)
        b_chk = AnimatedButton("Inspect & Tune Margins...", "secondary", compact=True)
        b_chk.clicked.connect(self._inspect_lines)
        b_del = AnimatedButton("Remove Selected", "danger", compact=True)
        b_del.clicked.connect(self._remove_selected)
        b_fld = AnimatedButton("Open Folder", "ghost", compact=True)
        b_fld.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "data" / "blank_templates"))
        r3.addWidget(b_chk)
        r3.addWidget(b_del)
        r3.addWidget(b_fld)
        r3.addStretch(1)
        self.card.body_layout.addLayout(r3)
        left_col.addWidget(self.card)

        self.seq_card = CardFrame(
            "Multi-Page Output Sequence",
            "Choose how Left and Right templates alternate across generated pages.",
            badge_text="R -> L LOOP",
        )
        self.seq_pills = SegmentedPills(
            [("auto_rl", "Right -> Left Loop"), ("auto_lr", "Left -> Right Loop"), ("custom", "Custom Order")],
            initial=self._seq_mode,
        )
        self.seq_pills.selectionChanged.connect(self._set_seq_mode)
        self.seq_card.body_layout.addWidget(self.seq_pills)

        self.custom_panel = QFrame()
        self.custom_panel.setObjectName("SubPanel")
        cp_l = QVBoxLayout(self.custom_panel)
        cp_l.setContentsMargins(10, 10, 10, 10)
        cp_l.setSpacing(6)

        self.order_list = QListWidget()
        self.order_list.setFixedHeight(110)
        cp_l.addWidget(self.order_list)

        ord_btns = QHBoxLayout()
        ord_btns.setSpacing(6)
        b_add_seq = AnimatedButton("+ Add Selected", "primary", compact=True)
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

        enable_file_drop(
            self.card,
            (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"),
            self._on_templates_dropped,
        )
        self._refresh_order_ui()

    def _classify(self, path: Path) -> str:
        role = self.backend.classify_template_role(path)
        if role == "cover":
            return "COVER P1"
        if role == "left":
            return "LEFT"
        if role == "right":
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
            QMessageBox.information(self, "Select Template", "Select a template in the list above first.")
            return
        self._custom_order.append(self._tpl_paths[row].name)
        self.seq_pills.set_value("custom")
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

    def _on_templates_dropped(self, paths: list[str]):
        if not paths:
            return
        for raw_p in paths:
            role = self.backend.classify_template_role(Path(raw_p))
            if role == "cover":
                prefix = "cover_page_"
            elif role == "left":
                prefix = "left_"
            elif role == "right":
                prefix = "right_"
            else:
                existing = self.backend.list_template_files()
                lefts = sum(1 for p in existing if self.backend.classify_template_role(p) == "left")
                rights = sum(1 for p in existing if self.backend.classify_template_role(p) == "right")
                prefix = "right_" if rights <= lefts else "left_"
            self.backend.import_files_to([raw_p], "data/blank_templates", prefix=prefix, unique=True)
        self.app.append_log(f"[Drag & Drop] Added {len(paths)} template photo(s) to data/blank_templates/.")
        self.app.refresh_all_views()

    def _on_select(self, row: int):
        if 0 <= row < len(self._tpl_paths):
            p = self._tpl_paths[row]
            self.preview.load_image(p, f"[{self._classify(p)}] {p.name}")

    def _inspect_lines(self):
        row = self.listbox.currentRow()
        if not (0 <= row < len(self._tpl_paths)):
            if self._tpl_paths:
                row = 0
                self.listbox.setCurrentRow(0)
            else:
                QMessageBox.information(self, "Select Template", "Add or select a template from the list first.")
                return
        p = self._tpl_paths[row]
        dlg = TemplateMarginInspectorDialog(
            self.backend,
            p,
            on_saved=self.app.refresh_all_views,
            parent=self,
        )
        dlg.exec()
        self.app.refresh_all_views()

    def _remove_selected(self):
        row = self.listbox.currentRow()
        if not (0 <= row < len(self._tpl_paths)):
            return
        target = self._tpl_paths[row]
        if QMessageBox.question(self, "Remove Template", f"Delete {target.name} from data/blank_templates/?") == QMessageBox.StandardButton.Yes:
            self._custom_order = [n for n in self._custom_order if n != target.name]
            self.backend.config["custom_template_order"] = list(self._custom_order)
            self.backend.save_config()
            self.backend.reset_template_margins(target.name)
            target.unlink(missing_ok=True)
            self.app.refresh_all_views()

    def refresh_status(self, env: EnvStatus):
        self._tpl_paths = self.backend.list_template_files()
        existing_names = {p.name for p in self._tpl_paths}
        self._custom_order = [n for n in self._custom_order if n in existing_names]
        self._refresh_order_ui()

        overrides = self.backend.get_template_margin_overrides()
        prev_row = self.listbox.currentRow()
        self.listbox.clear()
        for p in self._tpl_paths:
            role = self._classify(p)
            ov = overrides.get(p.name)
            ov_tag = f"  [Margins {ov['left_pct']:.0f}%..{ov['right_pct']:.0f}%]" if isinstance(ov, dict) and "left_pct" in ov else ""
            self.listbox.addItem(QListWidgetItem(f"[{role:<8}]  {p.name}{ov_tag}"))
        if 0 <= prev_row < len(self._tpl_paths):
            self.listbox.setCurrentRow(prev_row)

        if self.card.badge:
            self.card.badge.update_badge(
                f"{len(self._tpl_paths)} READY" if self._tpl_paths else "OPTIONAL / NONE",
                "green" if self._tpl_paths else "yellow",
            )
        if self._tpl_paths and self.preview._current_path is None:
            self.preview.load_image(self._tpl_paths[0], f"[{self._classify(self._tpl_paths[0])}] {self._tpl_paths[0].name}")
        elif not self._tpl_paths:
            self.preview.set_empty_message("No blank templates added yet.\nUpload notebook photos or generate digital ruled paper.")
