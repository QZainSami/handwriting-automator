"""
Modern dark-slate & violet color palette and rounded Qt QSS styling for Handwriting Automator.
"""

import ctypes
import sys
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget


class Palette:
    """Crisp dark studio color system."""

    BACKGROUND = "#282A36"
    CURRENT_LINE = "#44475A"
    SELECTION = "#44475A"
    FOREGROUND = "#F8F8F2"
    COMMENT = "#6272A4"
    MUTED_TEXT = "#8B97BD"
    CYAN = "#8BE9FD"
    GREEN = "#50FA7B"
    ORANGE = "#FFB86C"
    PINK = "#FF79C6"
    PURPLE = "#BD93F9"
    RED = "#FF5555"
    YELLOW = "#F1FA8C"

    SIDEBAR = "#21222C"
    SURFACE = "#2F3241"
    SURFACE_ELEVATED = "#373A4B"
    BORDER = "#44475A"
    BORDER_SOFT = "#3A3D4E"
    DARK_TEXT = "#1D1F28"


UI_FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
MONO_FONT = "Cascadia Code" if sys.platform == "win32" else "DejaVu Sans Mono"


def apply_dark_titlebar(window: QWidget):
    """Apply dark immersive titlebar + dark header color on Windows 10/11."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(window.winId())
        dwmapi = ctypes.windll.dwmapi
        val = ctypes.c_int(1)
        for attr in (20, 19):
            dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
        # Caption color BGR for #21222C -> 0x002C2221
        caption_bgr = ctypes.c_int(0x002C2221)
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_bgr), ctypes.sizeof(caption_bgr))
        text_bgr = ctypes.c_int(0x00F2F8F8)
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text_bgr), ctypes.sizeof(text_bgr))
    except Exception:
        pass


def build_stylesheet() -> str:
    """Global modern Qt Style Sheet with smooth rounded corners across all controls."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    chev = (base / "assets" / "chevron_down.svg").resolve()
    chevron_url = chev.as_posix() if chev.exists() else ""
    return f"""
    QMainWindow, QDialog {{
        background-color: {Palette.BACKGROUND};
        color: {Palette.FOREGROUND};
        font-family: "{UI_FONT}";
        font-size: 10pt;
    }}

    QWidget {{
        color: {Palette.FOREGROUND};
        font-family: "{UI_FONT}";
    }}

    /* Cards & Surface Panels */
    QFrame#CardFrame {{
        background-color: {Palette.SURFACE};
        border: 1px solid {Palette.BORDER};
        border-radius: 14px;
    }}

    QFrame#SidePanel {{
        background-color: {Palette.SIDEBAR};
        border-right: 1px solid {Palette.BORDER};
    }}

    QFrame#TopBar {{
        background-color: {Palette.SIDEBAR};
        border-bottom: 1px solid {Palette.BORDER};
    }}

    QFrame#BannerYellow {{
        background-color: {Palette.SIDEBAR};
        border: 1px solid {Palette.YELLOW};
        border-radius: 14px;
    }}

    QFrame#BannerCyan {{
        background-color: {Palette.SIDEBAR};
        border: 1px solid {Palette.CYAN};
        border-radius: 14px;
    }}

    QFrame#BannerPurple {{
        background-color: {Palette.SIDEBAR};
        border: 1px solid {Palette.PURPLE};
        border-radius: 14px;
    }}

    QFrame#SubPanel {{
        background-color: {Palette.SIDEBAR};
        border: 1px solid {Palette.BORDER};
        border-radius: 12px;
    }}

    QFrame#SelectableCard {{
        background-color: {Palette.SURFACE};
        border: 1px solid {Palette.BORDER};
        border-radius: 14px;
    }}

    QFrame#SelectableCard[active="true"][tone="cyan"] {{
        border: 2px solid {Palette.CYAN};
        background-color: #323648;
    }}

    QFrame#SelectableCard[active="true"][tone="orange"] {{
        border: 2px solid {Palette.ORANGE};
        background-color: #353445;
    }}

    QFrame#BottomDrawer {{
        background-color: {Palette.SIDEBAR};
        border-top: 1px solid {Palette.BORDER};
    }}

    QFrame#DrawerBar {{
        background-color: #2B2E3B;
        border-bottom: 1px solid {Palette.BORDER_SOFT};
    }}

    /* Typography */
    QLabel#PageTitle {{
        font-size: 16pt;
        font-weight: 700;
        color: {Palette.FOREGROUND};
    }}

    QLabel#HeroTitle {{
        font-size: 18pt;
        font-weight: 700;
        color: {Palette.FOREGROUND};
    }}

    QLabel#CardTitle {{
        font-size: 11.5pt;
        font-weight: 700;
        color: {Palette.FOREGROUND};
    }}

    QLabel#MutedText {{
        font-size: 9.5pt;
        color: {Palette.MUTED_TEXT};
    }}

    QLabel#MonoPill {{
        background-color: {Palette.SIDEBAR};
        border: 1px solid {Palette.BORDER};
        border-radius: 10px;
        padding: 8px 12px;
        font-family: "{MONO_FONT}", "Consolas";
        font-size: 9pt;
        color: {Palette.CYAN};
    }}

    /* Inputs & Comboboxes */
    QLineEdit, QPlainTextEdit, QTextEdit {{
        background-color: {Palette.SIDEBAR};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.BORDER};
        border-radius: 10px;
        padding: 7px 11px;
        selection-background-color: {Palette.CURRENT_LINE};
        selection-color: {Palette.CYAN};
        font-size: 9.5pt;
    }}

    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {{
        border: 1.5px solid {Palette.PURPLE};
        background-color: #1E2029;
    }}

    QComboBox {{
        background-color: {Palette.SIDEBAR};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.BORDER};
        border-radius: 10px;
        padding: 7px 30px 7px 11px;
        min-height: 20px;
        font-size: 9.5pt;
    }}

    QComboBox:hover {{
        border: 1px solid {Palette.CYAN};
    }}

    QComboBox:focus {{
        border: 1.5px solid {Palette.PURPLE};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 30px;
        border-left: 1px solid {Palette.BORDER_SOFT};
        border-top-right-radius: 10px;
        border-bottom-right-radius: 10px;
    }}

    QComboBox::down-arrow {{
        image: url({chevron_url});
        width: 12px;
        height: 12px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {Palette.SIDEBAR};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.PURPLE};
        border-radius: 10px;
        selection-background-color: {Palette.CURRENT_LINE};
        selection-color: {Palette.CYAN};
        outline: 0px;
        padding: 4px;
    }}

    /* Lists & Log Text */
    QListWidget {{
        background-color: {Palette.SIDEBAR};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.BORDER};
        border-radius: 12px;
        padding: 6px;
        outline: 0px;
        font-family: "{MONO_FONT}", "Consolas";
        font-size: 9pt;
    }}

    QListWidget::item {{
        padding: 7px 10px;
        border-radius: 8px;
        margin: 2px 0px;
    }}

    QListWidget::item:hover {{
        background-color: #303344;
    }}

    QListWidget::item:selected {{
        background-color: {Palette.CURRENT_LINE};
        color: {Palette.CYAN};
    }}

    QTextEdit#LogConsole {{
        background-color: {Palette.SIDEBAR};
        border: none;
        border-radius: 0px;
        padding: 8px 14px;
        font-family: "{MONO_FONT}", "Consolas";
        font-size: 8.8pt;
    }}

    /* Radios */
    QRadioButton {{
        spacing: 8px;
        color: {Palette.FOREGROUND};
        font-size: 9.5pt;
    }}

    QRadioButton::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 9px;
        border: 2px solid {Palette.COMMENT};
        background-color: {Palette.SIDEBAR};
    }}

    QRadioButton::indicator:hover {{
        border-color: {Palette.CYAN};
    }}

    QRadioButton::indicator:checked {{
        width: 10px;
        height: 10px;
        border-radius: 9px;
        border: 4px solid {Palette.PURPLE};
        background-color: {Palette.FOREGROUND};
    }}

    /* Sleek Modern Rounded Scrollbars */
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 4px 2px 4px 2px;
        border-radius: 5px;
    }}

    QScrollBar::handle:vertical {{
        background: {Palette.CURRENT_LINE};
        min-height: 36px;
        border-radius: 4px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {Palette.PURPLE};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 2px 4px 2px 4px;
        border-radius: 5px;
    }}

    QScrollBar::handle:horizontal {{
        background: {Palette.CURRENT_LINE};
        min-width: 36px;
        border-radius: 4px;
    }}

    QScrollBar::handle:horizontal:hover {{
        background: {Palette.CYAN};
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
        width: 0px;
    }}
    """


def apply_app_theme(app: QApplication):
    """Apply dark Fusion palette + rounded QSS stylesheet globally."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(Palette.BACKGROUND))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Base, QColor(Palette.SIDEBAR))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(Palette.SURFACE))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(Palette.SIDEBAR))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Text, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Button, QColor(Palette.CURRENT_LINE))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(Palette.CURRENT_LINE))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(Palette.CYAN))
    app.setPalette(pal)
    app.setFont(QFont(UI_FONT, 10))
    app.setStyleSheet(build_stylesheet())
