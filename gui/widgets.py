"""
Modern rounded & animated PySide6 UI components for Handwriting Automator.
Dynamically adapts to Dark Mode (default Midnight Slate), Dracula, and Light Mode at runtime.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import (
    Property,
    QByteArray,
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QImage,
    QImageReader,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QColorDialog,
    QDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.theme import MONO_FONT, Palette, UI_FONT


def open_path_in_os(path: Path):
    """Open a file or folder safely using the host OS file manager or default viewer."""
    p = Path(path)
    if not p.exists():
        return
    try:
        if sys.platform == "win32":
            os.startfile(str(p))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception:
        pass


_SVG_ICONS = {
    "zap": '<rect x="3" y="3" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8" fill="none"/><rect x="14" y="3" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8" fill="none"/><rect x="3" y="14" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8" fill="none"/><rect x="14" y="14" width="7" height="7" rx="1.5" stroke="{c}" stroke-width="1.8" fill="none"/>',
    "pen": '<path d="M12 20h9" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/><path d="M16.5 3.5a2.121 2.121 0 1 1 3 3L7 19l-4 1 1-4 12.5-12.5z" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2" stroke="{c}" stroke-width="1.8" stroke-linejoin="round" fill="none"/><polyline points="2 17 12 22 22 17" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/><polyline points="2 12 12 17 22 12" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" stroke="{c}" stroke-width="1.8" stroke-linejoin="round" fill="none"/><polyline points="14 2 14 8 20 8" stroke="{c}" stroke-width="1.8" stroke-linejoin="round" fill="none"/><line x1="16" y1="13" x2="8" y2="13" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/><line x1="16" y1="17" x2="8" y2="17" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>',
    "diagram": '<circle cx="12" cy="5" r="2.7" stroke="{c}" stroke-width="1.8" fill="none"/><circle cx="6" cy="19" r="2.7" stroke="{c}" stroke-width="1.8" fill="none"/><circle cx="18" cy="19" r="2.7" stroke="{c}" stroke-width="1.8" fill="none"/><line x1="10.5" y1="7.4" x2="7.5" y2="16.4" stroke="{c}" stroke-width="1.8"/><line x1="13.5" y1="7.4" x2="16.5" y2="16.4" stroke="{c}" stroke-width="1.8"/>',
    "settings": '<circle cx="12" cy="12" r="3" stroke="{c}" stroke-width="1.8" fill="none"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" stroke="{c}" stroke-width="1.7" fill="none"/>',
    "folder": '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" stroke="{c}" stroke-width="1.8" stroke-linejoin="round" fill="none"/>',
    "zoom": '<circle cx="11" cy="11" r="7" stroke="{c}" stroke-width="1.8" fill="none"/><line x1="21" y1="21" x2="16.65" y2="16.65" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/><line x1="11" y1="8" x2="11" y2="14" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/><line x1="8" y1="11" x2="14" y2="11" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>',
    "menu": '<line x1="3" y1="6" x2="21" y2="6" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/><line x1="3" y1="12" x2="21" y2="12" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/><line x1="3" y1="18" x2="21" y2="18" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>',
    "terminal": '<polyline points="4 17 10 11 4 5" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/><line x1="12" y1="19" x2="20" y2="19" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>',
    "sparkles": '<path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8L12 3z" stroke="{c}" stroke-width="1.8" stroke-linejoin="round" fill="none"/><path d="M19 15l1 2.2L22 18l-2 0.8L19 21l-1-2.2L16 18l2-0.8L19 15z" stroke="{c}" stroke-width="1.5" stroke-linejoin="round" fill="none"/>',
}


def render_svg_pixmap(name: str, color: str = "", size: int = 16) -> QPixmap:
    """Render an anti-aliased inline SVG icon into a sharp QPixmap."""
    col = color or Palette.FOREGROUND
    inner = _SVG_ICONS.get(name, _SVG_ICONS["zap"]).format(c=col)
    svg_xml = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{inner}</svg>'
    renderer = QSvgRenderer(QByteArray(svg_xml.encode("utf-8")))
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter)
    painter.end()
    return pm


class AnimatedButton(QPushButton):
    """Smooth anti-aliased button pulling live colors from the active theme."""

    def __init__(self, text: str, variant: str = "primary", compact: bool = False, parent=None):
        super().__init__(text, parent)
        self._variant = variant
        self._compact = compact
        self._hover_t = 0.0
        self._pressed = False
        self._radius = 8 if compact else 9
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setMinimumHeight(30 if compact else 35)
        self.setFont(QFont(UI_FONT, 9 if compact else 9.5, QFont.Weight.DemiBold))
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._update_min_width()

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

    def _update_min_width(self):
        pad_x = 22 if self._compact else 28
        fm_w = self.fontMetrics().horizontalAdvance(self.text()) + pad_x
        self.setMinimumWidth(max(64 if self._compact else 90, fm_w))

    def setText(self, text: str):
        super().setText(text)
        self._update_min_width()

    def _on_anim(self, val):
        self._hover_t = float(val)
        self.update()

    def set_variant(self, variant: str):
        self._variant = variant
        self.update()

    def enterEvent(self, event):
        if self.isEnabled():
            self._anim.stop()
            self._anim.setStartValue(self._hover_t)
            self._anim.setEndValue(1.0)
            self._anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._anim.stop()
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(0.0)
        self._anim.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        self._pressed = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    @staticmethod
    def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
        return QColor(
            int(c1.red() + (c2.red() - c1.red()) * t),
            int(c1.green() + (c2.green() - c1.green()) * t),
            int(c1.blue() + (c2.blue() - c1.blue()) * t),
            int(c1.alpha() + (c2.alpha() - c1.alpha()) * t),
        )

    def paintEvent(self, event):
        tokens = Palette.BUTTONS
        bg_hex, fg_hex, h_bg_hex, bd_hex, h_bd_hex = tokens.get(self._variant, tokens["primary"])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        if self._pressed and self.isEnabled():
            rect = rect.adjusted(0.6, 0.6, -0.6, -0.6)

        if not self.isEnabled():
            bg = QColor(Palette.SURFACE_ELEVATED)
            bd = QColor(Palette.BORDER)
            fg = QColor(Palette.COMMENT)
        else:
            t = self._hover_t
            bg = self._lerp_color(QColor(bg_hex), QColor(h_bg_hex), t)
            bd = self._lerp_color(QColor(bd_hex), QColor(h_bd_hex), t)
            if self._pressed:
                bg = bg.darker(108)
            fg = QColor(fg_hex)

        painter.setPen(QPen(bd, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, self._radius, self._radius)

        painter.setPen(fg)
        painter.setFont(self.font())
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text())


class StatusBadge(QLabel):
    """Smooth rounded status pill badge adapting dynamically to the active theme."""

    def __init__(self, text: str, tone: str = "muted", parent=None):
        super().__init__(text, parent)
        self._tone = tone
        self.setFont(QFont(UI_FONT, 8, QFont.Weight.DemiBold))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.update_badge(text, tone)

    def update_badge(self, text: str, tone: str = "muted"):
        self._tone = tone
        self.setText(text)
        self.refresh_theme()

    def refresh_theme(self):
        bg, fg, bd = Palette.BADGE_TONES.get(self._tone, Palette.BADGE_TONES["muted"])
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {bd}; "
            f"border-radius: 10px; padding: 3px 9px; font-weight: 600; font-size: 8pt;"
        )


class AnimatedToggle(QWidget):
    """Smooth spring-interpolated toggle switch with anti-aliased pill track and thumb."""

    toggled = Signal(bool)

    def __init__(self, label: str, checked: bool = False, subtitle: str = "", parent=None):
        super().__init__(parent)
        self._checked = bool(checked)
        self._pos = 1.0 if self._checked else 0.0
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setMinimumHeight(28 if not subtitle else 40)

        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(170)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(12)

        self._switch_box = _SwitchPaintBox(self)
        lay.addWidget(self._switch_box, 0, Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        self._lbl = QLabel(label)
        self._lbl.setFont(QFont(UI_FONT, 9.5))
        self._lbl.setStyleSheet("background: transparent;")
        self._lbl.setWordWrap(True)
        text_col.addWidget(self._lbl)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("MutedText")
            sub.setFont(QFont(MONO_FONT, 8))
            sub.setWordWrap(True)
            text_col.addWidget(sub)

        lay.addLayout(text_col, 1)

    def get_thumb_pos(self) -> float:
        return self._pos

    def set_thumb_pos(self, val: float):
        self._pos = float(val)
        self._switch_box.update()

    thumb_pos = Property(float, get_thumb_pos, set_thumb_pos)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, val: bool, animate: bool = True):
        val = bool(val)
        if val == self._checked:
            return
        self._checked = val
        target = 1.0 if val else 0.0
        self._anim.stop()
        if animate:
            self._anim.setStartValue(self._pos)
            self._anim.setEndValue(target)
            self._anim.start()
        else:
            self._pos = target
            self._switch_box.update()
        self.toggled.emit(self._checked)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self._checked, animate=True)
        super().mouseReleaseEvent(event)


class _SwitchPaintBox(QWidget):
    def __init__(self, owner: AnimatedToggle):
        super().__init__(owner)
        self._owner = owner
        self.setFixedSize(44, 22)

    def paintEvent(self, event):
        t = self._owner._pos
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        c_off = QColor(Palette.TOGGLE_OFF)
        c_on = QColor(Palette.GREEN)
        track_col = AnimatedButton._lerp_color(c_off, c_on, t)
        bd_off = QColor(Palette.BORDER)
        bd_col = AnimatedButton._lerp_color(bd_off, c_on, t)

        painter.setPen(QPen(bd_col, 1.0))
        painter.setBrush(track_col)
        painter.drawRoundedRect(QRectF(1, 1, 42, 20), 10, 10)

        knob_x = 4.0 + t * 21.0
        knob_col = QColor("#FFFFFF") if Palette.IS_DARK or t > 0.3 else QColor("#FFFFFF")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(knob_col)
        painter.drawEllipse(QRectF(knob_x, 3.5, 15, 15))


class KpiStatCard(QFrame):
    """Reference-inspired KPI metric card with crisp vertical left accent stripe."""

    def __init__(self, label: str, value: str, subtext: str = "", tone: str = "accent", parent=None):
        super().__init__(parent)
        self._tone = tone
        self.setObjectName("KpiCard")
        self.setMinimumHeight(88)
        self.setMinimumWidth(0)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 14, 12)
        lay.setSpacing(2)

        self.lbl_top = QLabel(label)
        self.lbl_top.setObjectName("MutedText")
        self.lbl_top.setStyleSheet("font-size: 8.8pt; font-weight: 500; background: transparent;")
        lay.addWidget(self.lbl_top)

        self.lbl_val = QLabel(value)
        self.lbl_val.setFont(QFont(UI_FONT, 18, QFont.Weight.Bold))
        self.lbl_val.setStyleSheet("background: transparent;")
        lay.addWidget(self.lbl_val)

        self.lbl_sub = QLabel(subtext)
        self.lbl_sub.setObjectName("MutedText")
        self.lbl_sub.setStyleSheet("font-size: 8.2pt; background: transparent;")
        self.lbl_sub.setWordWrap(True)
        lay.addWidget(self.lbl_sub)

    def set_stat(self, value: str, subtext: str = "", tone: Optional[str] = None):
        self.lbl_val.setText(value)
        self.lbl_sub.setText(subtext)
        if tone:
            self._tone = tone
        self.update()

    def _stripe_color(self) -> QColor:
        m = {
            "accent": Palette.ACCENT,
            "green": Palette.GREEN,
            "cyan": Palette.CYAN,
            "orange": Palette.ORANGE,
            "red": Palette.RED,
            "purple": Palette.PURPLE,
        }
        return QColor(m.get(self._tone, Palette.ACCENT))

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._stripe_color())
        painter.drawRoundedRect(QRectF(2.0, 10.0, 3.0, self.height() - 20.0), 1.5, 1.5)


class SegmentedPills(QWidget):
    """Horizontal clean pill switcher inspired by MailVet filter chips."""

    selectionChanged = Signal(str)

    def __init__(self, options: list[tuple[str, str]], initial: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._options = options
        self._value = initial or (options[0][0] if options else "")
        self._buttons: dict[str, QPushButton] = {}

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        for key, label in options:
            btn = QPushButton(label, self)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setMinimumHeight(29)
            btn.clicked.connect(lambda _c=False, k=key: self.set_value(k))
            lay.addWidget(btn)
            self._buttons[key] = btn
        lay.addStretch(1)
        self.refresh_theme()

    def value(self) -> str:
        return self._value

    def set_value(self, key: str, emit_signal: bool = True):
        if key not in self._buttons:
            return
        changed = (key != self._value)
        self._value = key
        self.refresh_theme()
        if emit_signal and changed:
            self.selectionChanged.emit(key)

    def refresh_theme(self):
        for key, btn in self._buttons.items():
            active = (key == self._value)
            if active:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {Palette.ACCENT_SOFT}; color: {Palette.FOREGROUND}; "
                    f"border: 1px solid {Palette.ACCENT}; border-radius: 14px; padding: 4px 13px; "
                    f"font-weight: 600; font-size: 8.8pt; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {Palette.INPUT_BG}; color: {Palette.MUTED_TEXT}; "
                    f"border: 1px solid {Palette.BORDER}; border-radius: 14px; padding: 4px 13px; "
                    f"font-weight: 500; font-size: 8.8pt; }}"
                    f"QPushButton:hover {{ border-color: {Palette.ACCENT}; color: {Palette.FOREGROUND}; }}"
                )


class CardFrame(QFrame):
    """Elevated clean surface card with minimalist header, subtle badge, and hairline framing."""

    def __init__(
        self,
        title: str = "",
        subtitle: str = "",
        accent: str = "",
        badge_text: str = "",
        badge_tone: str = "cyan",
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("CardFrame")
        self.setMinimumWidth(0)
        self.body_layout = QVBoxLayout(self)
        self.body_layout.setContentsMargins(18, 15, 18, 15)
        self.body_layout.setSpacing(9)

        self.badge: Optional[StatusBadge] = None
        if title or badge_text:
            hdr = QHBoxLayout()
            hdr.setSpacing(8)
            if title:
                title_lbl = QLabel(title)
                title_lbl.setObjectName("CardTitle")
                hdr.addWidget(title_lbl)
            hdr.addStretch(1)
            if badge_text:
                self.badge = StatusBadge(badge_text, badge_tone)
                hdr.addWidget(self.badge)
            self.body_layout.addLayout(hdr)

        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("MutedText")
            sub.setWordWrap(True)
            self.body_layout.addWidget(sub)


class ShimmerProgressBar(QWidget):
    """Smooth 60fps animated glowing indeterminate pill progress bar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(190, 7)
        self._phase = 0.0
        self._running = False
        self._percent: Optional[int] = None
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def start(self):
        self._running = True
        self._percent = None
        self.show()
        if not self._timer.isActive():
            self._timer.start()

    def set_progress(self, percent: Optional[int]):
        if percent is None:
            self._percent = None
        else:
            self._percent = max(0, min(100, int(percent)))
        self.update()

    def stop(self):
        self._running = False
        self._percent = None
        self._timer.stop()
        self.hide()

    def _tick(self):
        self._phase = (self._phase + 0.025) % 1.0
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(Palette.CURRENT_LINE))
        painter.drawRoundedRect(rect, 3.5, 3.5)

        if not self._running:
            return

        w = rect.width()
        path = QPainterPath()
        path.addRoundedRect(rect, 3.5, 3.5)
        painter.setClipPath(path)

        if self._percent is not None:
            fill_w = max(6.0, w * (self._percent / 100.0)) if self._percent > 0 else 4.0
            grad = QLinearGradient(0, 0, max(20.0, fill_w), 0)
            grad.setColorAt(0.0, QColor(Palette.ACCENT))
            grad.setColorAt(0.6, QColor(Palette.CYAN))
            grad.setColorAt(1.0, QColor(Palette.GREEN))
            painter.setBrush(grad)
            painter.drawRoundedRect(QRectF(0, 0, fill_w, rect.height()), 3.5, 3.5)
            # Subtle moving shimmer sheen across determinate bar
            sheen_w = max(16.0, fill_w * 0.32)
            sx = (fill_w + sheen_w) * self._phase - sheen_w
            sheen = QLinearGradient(sx, 0, sx + sheen_w, 0)
            sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
            sheen.setColorAt(0.5, QColor(255, 255, 255, 58))
            sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.setBrush(sheen)
            painter.drawRect(QRectF(0, 0, fill_w, rect.height()))
            return

        seg_w = w * 0.45
        sx = (w + seg_w) * self._phase - seg_w
        grad = QLinearGradient(sx, 0, sx + seg_w, 0)
        grad.setColorAt(0.0, QColor(Palette.ACCENT))
        grad.setColorAt(0.5, QColor(Palette.CYAN))
        grad.setColorAt(1.0, QColor(Palette.GREEN))
        painter.setBrush(grad)
        painter.drawRoundedRect(QRectF(sx, 0, seg_w, rect.height()), 3.5, 3.5)


AnimatedProgressBar = ShimmerProgressBar


class SmoothScrollPage(QScrollArea):
    """Clean vertical scroll page constraining width cleanly so cards never clip horizontally."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.container = QWidget()
        self.container.setObjectName("ScrollContainer")
        self.container.setMinimumWidth(0)
        self.page_layout = QVBoxLayout(self.container)
        self.page_layout.setContentsMargins(24, 18, 24, 20)
        self.page_layout.setSpacing(14)
        self.setWidget(self.container)

    def _sync_viewport_width(self):
        # Never cap container.maximumWidth to an earlier windowed width, otherwise
        # maximizing/fullscreen leaves a black empty strip on the right side.
        self.container.setMaximumWidth(16777215)

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_viewport_width()
        QTimer.singleShot(0, self._sync_viewport_width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_viewport_width()


class AnimatedStackedWidget(QStackedWidget):
    """Smooth fade view switcher."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._anim: Optional[QPropertyAnimation] = None
        self._effect: Optional[QGraphicsOpacityEffect] = None

    def setCurrentIndexAnimated(self, index: int):
        if index == self.currentIndex():
            return
        if self._anim is not None:
            self._anim.stop()
            if self._effect:
                self._effect.setOpacity(1.0)

        super().setCurrentIndex(index)
        w = self.currentWidget()
        if w is None:
            return
        if hasattr(w, "_sync_viewport_width"):
            w._sync_viewport_width()
        w.updateGeometry()

        effect = QGraphicsOpacityEffect(w)
        w.setGraphicsEffect(effect)
        self._effect = effect

        anim = QPropertyAnimation(effect, b"opacity", self)
        anim.setDuration(170)
        anim.setStartValue(0.2)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def cleanup():
            if w is not None:
                w.setGraphicsEffect(None)
                if hasattr(w, "_sync_viewport_width"):
                    w._sync_viewport_width()
            self._effect = None
            self._anim = None

        anim.finished.connect(cleanup)
        self._anim = anim
        anim.start()


class _RoundedImageCanvas(QWidget):
    """Interactive EXIF-oriented QPixmap viewer with direct mouse-wheel zoom and drag-to-pan."""

    zoomChanged = Signal(float)

    def __init__(self, empty_msg: str = "No preview available yet.", parent=None):
        super().__init__(parent)
        self._empty_msg = empty_msg
        self._pixmap: Optional[QPixmap] = None
        self._path: Optional[Path] = None
        self._zoom: float = 1.0
        self._pan: QPointF = QPointF(0.0, 0.0)
        self._dragging: bool = False
        self._last_pos: Optional[QPointF] = None
        self.setMouseTracking(True)
        self.setMinimumHeight(240)

    def set_empty(self, msg: str):
        self._pixmap = None
        self._path = None
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._empty_msg = msg
        self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        self.zoomChanged.emit(1.0)
        self.update()

    def set_image(self, path: Path):
        p = Path(path)
        if not p.exists():
            self.set_empty("File not found.")
            return
        reader = QImageReader(str(p))
        reader.setAutoTransform(True)
        img = reader.read()
        if img.isNull():
            self.set_empty(f"Unable to decode {p.name}")
            return
        same_path = self._path is not None and self._path == p
        self._path = p
        self._pixmap = QPixmap.fromImage(img)
        if not same_path:
            self._zoom = 1.0
            self._pan = QPointF(0.0, 0.0)
        self._clamp_pan()
        self._update_cursor()
        self.zoomChanged.emit(self._zoom)
        self.update()

    def reset_zoom(self):
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._update_cursor()
        self.zoomChanged.emit(1.0)
        self.update()

    def step_zoom(self, factor: float):
        if self._pixmap is None or self._pixmap.isNull():
            return
        inner = self._inner_rect()
        self._apply_zoom(self._zoom * factor, anchor=inner.center())

    def zoom_factor(self) -> float:
        return self._zoom

    def _inner_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(9, 9, -9, -9)

    def _fit_size(self, inner: QRectF) -> tuple[float, float]:
        if self._pixmap is None or self._pixmap.isNull() or inner.width() <= 4 or inner.height() <= 4:
            return 1.0, 1.0
        pw = float(max(1, self._pixmap.width()))
        ph = float(max(1, self._pixmap.height()))
        sc = min(inner.width() / pw, inner.height() / ph)
        return pw * sc, ph * sc

    def _clamp_pan(self):
        if self._zoom <= 1.001:
            self._zoom = 1.0
            self._pan = QPointF(0.0, 0.0)
            return
        inner = self._inner_rect()
        bw, bh = self._fit_size(inner)
        dw, dh = bw * self._zoom, bh * self._zoom
        max_x = max(0.0, (dw - inner.width()) / 2.0)
        max_y = max(0.0, (dh - inner.height()) / 2.0)
        self._pan = QPointF(
            max(-max_x, min(max_x, self._pan.x())),
            max(-max_y, min(max_y, self._pan.y())),
        )

    def _update_cursor(self):
        if self._dragging:
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
        elif self._pixmap is not None and self._zoom > 1.01:
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    def _apply_zoom(self, new_zoom: float, anchor: Optional[QPointF] = None):
        if self._pixmap is None or self._pixmap.isNull():
            return
        new_z = max(1.0, min(6.0, float(new_zoom)))
        if abs(new_z - self._zoom) < 1e-4:
            return
        inner = self._inner_rect()
        if new_z <= 1.001:
            self.reset_zoom()
            return
        bw, bh = self._fit_size(inner)
        old_dw, old_dh = bw * self._zoom, bh * self._zoom
        new_dw, new_dh = bw * new_z, bh * new_z
        cx, cy = inner.center().x(), inner.center().y()
        ax = anchor.x() if anchor is not None else cx
        ay = anchor.y() if anchor is not None else cy

        # Preserve pixel under cursor during inline scroll zoom
        old_tx = cx - old_dw / 2.0 + self._pan.x()
        old_ty = cy - old_dh / 2.0 + self._pan.y()
        u = (ax - old_tx) / max(1.0, old_dw)
        v = (ay - old_ty) / max(1.0, old_dh)
        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))
        new_tx = ax - u * new_dw
        new_ty = ay - v * new_dh

        self._zoom = new_z
        self._pan = QPointF(new_tx - (cx - new_dw / 2.0), new_ty - (cy - new_dh / 2.0))
        self._clamp_pan()
        self._update_cursor()
        self.zoomChanged.emit(self._zoom)
        self.update()

    def wheelEvent(self, event):
        if self._pixmap is None or self._pixmap.isNull():
            super().wheelEvent(event)
            return
        dy = event.angleDelta().y()
        if dy == 0:
            dy = event.pixelDelta().y()
        if dy != 0:
            factor = 1.15 if dy > 0 else (1.0 / 1.15)
            self._apply_zoom(self._zoom * factor, anchor=event.position())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if self._pixmap is not None and event.button() == Qt.MouseButton.LeftButton:
            if self._zoom > 1.01:
                self.reset_zoom()
            else:
                self._apply_zoom(2.2, anchor=event.position())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is not None and self._zoom > 1.01:
            self._dragging = True
            self._last_pos = event.position()
            self._update_cursor()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and self._last_pos is not None:
            delta = event.position() - self._last_pos
            self._pan = QPointF(self._pan.x() + delta.x(), self._pan.y() + delta.y())
            self._clamp_pan()
            self._last_pos = event.position()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._last_pos = None
            self._update_cursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._clamp_pan()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        outer = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(Palette.BORDER), 1.0))
        painter.setBrush(QColor(Palette.INPUT_BG))
        painter.drawRoundedRect(outer, 10, 10)

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor(Palette.MUTED_TEXT))
            painter.setFont(QFont(UI_FONT, 9.5))
            painter.drawText(outer.adjusted(20, 20, -20, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._empty_msg)
            return

        inner = self._inner_rect()
        bw, bh = self._fit_size(inner)
        dw, dh = bw * self._zoom, bh * self._zoom
        tx = inner.center().x() - dw / 2.0 + self._pan.x()
        ty = inner.center().y() - dh / 2.0 + self._pan.y()
        target = QRectF(tx, ty, dw, dh)

        clip_rect = inner.intersected(target) if self._zoom <= 1.01 else inner
        clip = QPainterPath()
        clip.addRoundedRect(clip_rect, 8, 8)
        painter.save()
        painter.setClipPath(clip)
        if self._pixmap.hasAlphaChannel():
            painter.fillRect(target, QColor("#F5F2EA"))
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        painter.restore()

        if self._zoom > 1.02:
            badge_rect = QRectF(inner.right() - 154, inner.bottom() - 28, 146, 22)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 17, 26, 195))
            painter.drawRoundedRect(badge_rect, 6, 6)
            painter.setPen(QColor("#E2E8F0"))
            painter.setFont(QFont(MONO_FONT, 8.0))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, f"{self._zoom:.1f}x · Drag · DblClick Fit")


class ImageZoomDialog(QDialog):
    """Smooth rounded modal lightbox for inspecting full-resolution pages and glyphs."""

    def __init__(self, image_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Preview — {image_path.name}")
        self.resize(980, 760)
        self._zoom = 1.0
        self._raw_pm = QPixmap()

        reader = QImageReader(str(image_path))
        reader.setAutoTransform(True)
        img = reader.read()
        if not img.isNull():
            self._raw_pm = QPixmap.fromImage(img)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        bar = QHBoxLayout()
        info = QLabel(f"{image_path.name}  ({self._raw_pm.width()}×{self._raw_pm.height()}px)")
        info.setObjectName("AccentHeading")
        bar.addWidget(info)
        bar.addStretch(1)

        for lbl, factor in [("Fit", 0.0), ("75%", 0.75), ("100%", 1.0), ("Zoom -", -0.2), ("Zoom +", 0.2)]:
            btn = AnimatedButton(lbl, "secondary", compact=True)
            btn.clicked.connect(lambda _c=False, f=factor: self._set_zoom(f))
            bar.addWidget(btn)

        open_btn = AnimatedButton("Open External", "outline_cyan", compact=True)
        open_btn.clicked.connect(lambda: open_path_in_os(image_path))
        bar.addWidget(open_btn)
        lay.addLayout(bar)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setStyleSheet(f"background-color: {Palette.INPUT_BG}; border-radius: 10px;")
        self._scroll.setWidget(self._img_lbl)
        lay.addWidget(self._scroll, 1)

        self._set_zoom(0.0)

    def _set_zoom(self, factor: float):
        if self._raw_pm.isNull():
            return
        if factor == 0.0:
            vw = max(400, self._scroll.viewport().width() - 24)
            vh = max(400, self._scroll.viewport().height() - 24)
            scaled = self._raw_pm.scaled(vw, vh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self._zoom = scaled.width() / float(max(1, self._raw_pm.width()))
        else:
            self._zoom = factor if factor > 0.3 else max(0.15, min(3.0, self._zoom + factor))
            nw = max(40, int(self._raw_pm.width() * self._zoom))
            nh = max(40, int(self._raw_pm.height() * self._zoom))
            scaled = self._raw_pm.scaled(nw, nh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self._img_lbl.setPixmap(scaled)


class ImagePreviewCard(QFrame):
    """High-DPI EXIF-aware rounded image preview card with inline scroll-wheel zoom & pan."""

    def __init__(self, title: str = "Preview", min_height: int = 320, parent=None):
        super().__init__(parent)
        self.setObjectName("CardFrame")
        self._current_path: Optional[Path] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 13, 16, 14)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("CardTitle")
        hdr.addWidget(self.title_lbl)

        self.meta_lbl = QLabel("")
        self.meta_lbl.setObjectName("MutedText")
        self.meta_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.meta_lbl.setMinimumWidth(0)
        self.meta_lbl.setStyleSheet(f"font-family: '{MONO_FONT}', monospace; font-size: 8.5pt; background: transparent;")
        hdr.addWidget(self.meta_lbl, 1)

        self.zoom_out_btn = AnimatedButton("-", "ghost", compact=True)
        self.zoom_out_btn.setFixedWidth(28)
        self.zoom_out_btn.setToolTip("Zoom out (or scroll down on image)")
        self.zoom_out_btn.clicked.connect(lambda: self.canvas.step_zoom(1.0 / 1.25))
        hdr.addWidget(self.zoom_out_btn)

        self.zoom_fit_btn = AnimatedButton("Fit", "ghost", compact=True)
        self.zoom_fit_btn.setToolTip("Reset zoom to Fit (or double-click image)")
        self.zoom_fit_btn.clicked.connect(lambda: self.canvas.reset_zoom())
        hdr.addWidget(self.zoom_fit_btn)

        self.zoom_in_btn = AnimatedButton("+", "ghost", compact=True)
        self.zoom_in_btn.setFixedWidth(28)
        self.zoom_in_btn.setToolTip("Zoom in (or scroll up on image)")
        self.zoom_in_btn.clicked.connect(lambda: self.canvas.step_zoom(1.25))
        hdr.addWidget(self.zoom_in_btn)

        self.open_btn = AnimatedButton("Open", "secondary", compact=True)
        self.open_btn.setToolTip("Open file in OS viewer")
        self.open_btn.clicked.connect(self._open_current)
        hdr.addWidget(self.open_btn)
        lay.addLayout(hdr)

        self.canvas = _RoundedImageCanvas()
        self.canvas.setMinimumHeight(min_height)
        self.canvas.setToolTip("Scroll wheel directly on preview to zoom in/out · Drag to pan · Double-click to reset")
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        lay.addWidget(self.canvas, 1)

    def _on_zoom_changed(self, factor: float):
        self.zoom_fit_btn.setText("Fit" if factor <= 1.02 else f"{factor:.1f}x")

    def set_empty_message(self, msg: str):
        self._current_path = None
        self.meta_lbl.setText("")
        self.canvas.set_empty(msg)

    def load_image(self, image_path: Optional[Path], subtitle: str = ""):
        p = Path(image_path) if image_path else None
        if not p or not p.exists():
            self.set_empty_message("File not found yet.")
            return
        self._current_path = p
        short_n = p.name if len(p.name) <= 24 else f"...{p.name[-21:]}"
        self.meta_lbl.setText(subtitle or short_n)
        self.canvas.set_image(p)

    def _open_zoom(self):
        if self._current_path and self._current_path.exists():
            dlg = ImageZoomDialog(self._current_path, self)
            dlg.exec()

    def _open_current(self):
        if self._current_path and self._current_path.exists():
            open_path_in_os(self._current_path)


class SideNavButton(QWidget):
    """Sleek single-line SaaS-style sidebar navigation button with crisp icon and optional count pill."""

    clicked = Signal()

    def __init__(self, key: str, title: str, subtitle: str = "", icon_name: str = "zap", parent=None):
        super().__init__(parent)
        self.key = key
        self._icon_name = icon_name
        self._active = False
        self._hover_t = 0.0
        self._dot_color = Palette.COMMENT
        self.setFixedHeight(38)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(130)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(lambda v: (setattr(self, "_hover_t", float(v)), self.update()))

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 4, 10, 4)
        lay.setSpacing(10)

        self._icon_lbl = QLabel()
        self._icon_lbl.setFixedSize(16, 16)
        self._icon_lbl.setStyleSheet("background: transparent;")
        lay.addWidget(self._icon_lbl)

        self._title = QLabel(title)
        self._title.setFont(QFont(UI_FONT, 9.5, QFont.Weight.DemiBold))
        self._title.setStyleSheet("background: transparent;")
        lay.addWidget(self._title, 1)

        self._count_lbl = QLabel("")
        self._count_lbl.setVisible(False)
        self._count_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._count_lbl)

        self._dot = QLabel("")
        self._dot.setFixedSize(6, 6)
        self._dot.setStyleSheet("background: transparent;")
        lay.addWidget(self._dot)

        self.refresh_theme()

    def set_active(self, active: bool):
        self._active = active
        self.refresh_theme()
        self.update()

    def set_count(self, count_text: str = ""):
        if count_text:
            self._count_lbl.setText(count_text)
            self._count_lbl.setVisible(True)
            self._dot.setVisible(False)
        else:
            self._count_lbl.setVisible(False)
            self._dot.setVisible(True)
        self.refresh_theme()

    def set_dot_color(self, color: str):
        self._dot_color = color
        self._dot.setStyleSheet(f"background-color: {color}; border-radius: 3px;")

    def refresh_theme(self):
        icon_col = Palette.ACCENT if self._active else Palette.MUTED_TEXT
        text_col = Palette.FOREGROUND if self._active else Palette.MUTED_TEXT
        self._icon_lbl.setPixmap(render_svg_pixmap(self._icon_name, icon_col, 16))
        self._title.setStyleSheet(f"color: {text_col}; background: transparent;")
        self._count_lbl.setStyleSheet(
            f"background-color: {Palette.ACCENT_SOFT}; color: {Palette.ACCENT}; "
            f"border-radius: 9px; padding: 1px 7px; font-size: 7.8pt; font-weight: 700;"
        )

    def enterEvent(self, event):
        self._anim.stop()
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(1.0)
        self._anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._anim.stop()
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(0.0)
        self._anim.start()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(2, 1, -2, -1)

        if self._active:
            bg = QColor(Palette.NAV_ACTIVE_BG)
            painter.setPen(QPen(QColor(Palette.BORDER), 0.8))
        else:
            bg = AnimatedButton._lerp_color(QColor(Palette.SIDEBAR), QColor(Palette.NAV_HOVER_BG), self._hover_t)
            painter.setPen(Qt.PenStyle.NoPen)

        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 9, 9)


class SlidingNavRail(QWidget):
    """Clean vertical navigation list with smooth active pill transitions."""

    nav_selected = Signal(str)

    def __init__(self, items: list[tuple[str, str, str, str]], parent=None):
        super().__init__(parent)
        self._buttons: dict[str, SideNavButton] = {}
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(8, 6, 8, 6)
        self._lay.setSpacing(3)

        for key, title, sub, icon in items:
            btn = SideNavButton(key, title, sub, icon, self)
            btn.clicked.connect(lambda k=key: self.nav_selected.emit(k))
            self._lay.addWidget(btn)
            self._buttons[key] = btn

        self._active_key = items[0][0]

    def set_active(self, key: str, animate: bool = True):
        self._active_key = key
        for k, btn in self._buttons.items():
            btn.set_active(k == key)

    def set_dot(self, key: str, color: str):
        btn = self._buttons.get(key)
        if btn:
            btn.set_dot_color(color)

    def set_count(self, key: str, text: str = ""):
        btn = self._buttons.get(key)
        if btn:
            btn.set_count(text)

    def refresh_theme(self):
        for btn in self._buttons.values():
            btn.refresh_theme()


class DrawingPadWidget(QWidget):
    """Smooth anti-aliased handwriting sketch canvas for drawing custom letter/word variations."""

    strokesChanged = Signal()

    def __init__(self, width: int = 440, height: int = 180, parent=None):
        super().__init__(parent)
        self.setMinimumSize(min(320, width), height)
        self.setFixedHeight(height)
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        self._strokes: list[tuple[int, list[QPoint]]] = []
        self._active_pts: list[QPoint] = []
        self._pen_width = 5

    def set_pen_width(self, px: int):
        self._pen_width = max(2, min(14, int(px)))

    def has_ink(self) -> bool:
        return bool(self._strokes or self._active_pts)

    def clear(self):
        self._strokes.clear()
        self._active_pts.clear()
        self.update()
        self.strokesChanged.emit()

    def undo(self):
        if self._strokes:
            self._strokes.pop()
            self.update()
            self.strokesChanged.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._active_pts = [event.position().toPoint()]
            self.update()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self._active_pts:
            pt = event.position().toPoint()
            if (pt - self._active_pts[-1]).manhattanLength() >= 2:
                self._active_pts.append(pt)
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._active_pts:
            self._strokes.append((self._pen_width, list(self._active_pts)))
            self._active_pts.clear()
            self.update()
            self.strokesChanged.emit()

    def _draw_strokes(self, painter: QPainter, ink_color: QColor, scale_x: float = 1.0, scale_y: float = 1.0):
        all_strokes = list(self._strokes)
        if self._active_pts:
            all_strokes.append((self._pen_width, self._active_pts))
        for width, pts in all_strokes:
            if not pts:
                continue
            pen = QPen(ink_color, max(1.5, width * scale_x))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            if len(pts) == 1:
                painter.drawPoint(int(pts[0].x() * scale_x), int(pts[0].y() * scale_y))
            else:
                path = QPainterPath()
                path.moveTo(pts[0].x() * scale_x, pts[0].y() * scale_y)
                for p in pts[1:]:
                    path.lineTo(p.x() * scale_x, p.y() * scale_y)
                painter.drawPath(path)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)

        clip = QPainterPath()
        clip.addRoundedRect(r, 10, 10)
        painter.setClipPath(clip)
        painter.fillRect(r, QColor("#FAFAF6"))

        baseline_y = int(self.height() * 0.72)
        midline_y = int(self.height() * 0.44)
        painter.setPen(QPen(QColor("#DCE2EC"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(14, midline_y, self.width() - 14, midline_y)
        painter.setPen(QPen(QColor("#8AA4CF"), 1.2, Qt.PenStyle.SolidLine))
        painter.drawLine(14, baseline_y, self.width() - 14, baseline_y)

        if not self.has_ink():
            painter.setPen(QColor("#8B95AA"))
            painter.setFont(QFont(UI_FONT, 9.5))
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, "Write smoothly here with your mouse or stylus")

        self._draw_strokes(painter, QColor("#152B78"))

        painter.setClipping(False)
        painter.setPen(QPen(QColor(Palette.BORDER), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(r, 10, 10)

    def to_qimage(self, scale: int = 2) -> QImage:
        """Render clean high-res strokes on pure white background for ink extraction."""
        w = max(100, self.width() * scale)
        h = max(60, self.height() * scale)
        img = QImage(w, h, QImage.Format.Format_RGBA8888)
        img.fill(QColor(255, 255, 255, 255))
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._draw_strokes(painter, QColor("#152B78"), scale_x=float(scale), scale_y=float(scale))
        painter.end()
        return img

    def export_qimage(self, scale: int = 2) -> QImage:
        """Compatibility alias for callers expecting export_qimage()."""
        return self.to_qimage(scale=scale)


class PenColorSwatch(QWidget):
    """Single circular ink swatch with smooth selection ring."""

    clicked = Signal(str)

    def __init__(self, key: str, label: str, hex_color: str, is_original: bool = False, parent=None):
        super().__init__(parent)
        self.key = key
        self.label = label
        self.hex_color = hex_color
        self.is_original = is_original
        self._selected = False
        self.setFixedSize(24, 24)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip(label)

    def set_selected(self, sel: bool):
        self._selected = sel
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.key)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx, cy = self.width() / 2.0, self.height() / 2.0

        if self._selected:
            p.setPen(QPen(QColor(Palette.ACCENT), 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(2.0, 2.0, self.width() - 4, self.height() - 4))

        inner_r = 7.0 if self._selected else 8.0
        rect = QRectF(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)
        if self.is_original:
            grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
            grad.setColorAt(0.0, QColor("#193CD2"))
            grad.setColorAt(0.5, QColor("#282A36"))
            grad.setColorAt(1.0, QColor("#8B97BD"))
            p.setBrush(grad)
        else:
            p.setBrush(QColor(self.hex_color))
        p.setPen(QPen(QColor(Palette.BORDER), 1))
        p.drawEllipse(rect)


class PenColorPicker(QWidget):
    """Interactive pen ink color swatch strip + custom hex picker dialog."""

    colorChanged = Signal(str)

    PRESETS = [
        ("original", "Original Ink", "#8B97BD", True),
        ("blue", "Royal Blue", "#193CD2", False),
        ("navy", "Deep Navy", "#122264", False),
        ("gel_blue", "Gel Blue", "#1C5AE6", False),
        ("black", "Jet Black", "#1C1E26", False),
        ("red", "Red Ink", "#C82328", False),
        ("green", "Green Ink", "#147A3C", False),
        ("purple", "Violet Ink", "#6E23AA", False),
    ]

    def __init__(self, initial: str = "original", parent=None):
        super().__init__(parent)
        self._value = initial or "original"
        self._swatches: dict[str, PenColorSwatch] = {}

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        for key, label, hx, is_orig in self.PRESETS:
            sw = PenColorSwatch(key, label, hx, is_original=is_orig, parent=self)
            sw.clicked.connect(self.set_color)
            lay.addWidget(sw)
            self._swatches[key] = sw

        self.custom_btn = AnimatedButton("Custom", "ghost", compact=True)
        self.custom_btn.clicked.connect(self._pick_custom)
        lay.addWidget(self.custom_btn)

        self.active_lbl = QLabel("")
        self.active_lbl.setObjectName("MutedText")
        self.active_lbl.setMinimumWidth(0)
        self.active_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.active_lbl.setStyleSheet(f"font-family: '{MONO_FONT}', monospace; font-size: 8.5pt; background: transparent;")
        lay.addWidget(self.active_lbl, 1)
        self.set_color(self._value, emit_signal=False)

    def color(self) -> str:
        return self._value

    def set_color(self, val: str, emit_signal: bool = True):
        v = (val or "original").strip()
        self._value = v
        matched_label = v
        for key, label, _, _ in self.PRESETS:
            sel = (key == v)
            self._swatches[key].set_selected(sel)
            if sel:
                matched_label = label
        self.active_lbl.setText(matched_label)
        if emit_signal:
            self.colorChanged.emit(v)

    def _pick_custom(self):
        init_col = QColor(self._value) if self._value.startswith("#") else QColor("#193CD2")
        col = QColorDialog.getColor(init_col, self, "Choose Custom Pen Ink Color")
        if col.isValid():
            self.set_color(col.name().upper())


class _FileDropFilter(QObject):
    """Lightweight event filter adding clean native drag-and-drop file handling to any card/widget."""

    def __init__(self, extensions: tuple, on_files, parent=None):
        super().__init__(parent)
        self._exts = {e.lower() for e in extensions}
        self._on_files = on_files

    def _matching_paths(self, mime_data) -> list[str]:
        if mime_data is None or not mime_data.hasUrls():
            return []
        matched = []
        for url in mime_data.urls():
            if url.isLocalFile():
                lp = url.toLocalFile()
                if not self._exts or Path(lp).suffix.lower() in self._exts:
                    matched.append(lp)
        return matched

    def eventFilter(self, obj, event):
        et = event.type()
        if et in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
            if self._matching_paths(event.mimeData()):
                event.acceptProposedAction()
                return True
        elif et == QEvent.Type.Drop:
            paths = self._matching_paths(event.mimeData())
            if paths:
                event.acceptProposedAction()
                self._on_files(paths)
                return True
        return super().eventFilter(obj, event)


def enable_file_drop(widget, extensions: tuple, on_files):
    """Enable native desktop file drag-and-drop filtered by suffix tuple (e.g. ('.docx', '.pdf'))."""
    widget.setAcceptDrops(True)
    filt = _FileDropFilter(extensions, on_files, parent=widget)
    widget.installEventFilter(filt)
    widget._file_drop_filter = filt
    return filt
