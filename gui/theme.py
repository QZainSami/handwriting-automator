"""
Multi-theme styling system for Handwriting Automator:
- "dark"    : Sleek Midnight Slate studio theme (default, periwinkle accent, crisp hairlines)
- "dracula" : Classic Dracula color theme
- "light"   : Crisp Daylight Studio light theme
All themes switch dynamically at runtime without restart.
"""

import ctypes
import sys
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget


THEMES = {
    "dark": {
        "label": "Dark Mode",
        "is_dark": True,
        "BACKGROUND": "#0D0E14",
        "SIDEBAR": "#11121B",
        "SURFACE": "#151621",
        "SURFACE_ELEVATED": "#1C1E2D",
        "INPUT_BG": "#0A0B10",
        "CURRENT_LINE": "#23263A",
        "SELECTION": "#272B42",
        "BORDER": "#23263A",
        "BORDER_SOFT": "#1B1E2E",
        "FOREGROUND": "#F4F6FC",
        "MUTED_TEXT": "#AAB3CC",
        "COMMENT": "#6C7494",
        "ACCENT": "#6C72FF",
        "ACCENT_HOVER": "#8086FF",
        "ACCENT_SOFT": "#222444",
        "NAV_ACTIVE_BG": "#20223A",
        "NAV_HOVER_BG": "#191B2C",
        "CYAN": "#38BDF8",
        "GREEN": "#10B981",
        "ORANGE": "#F59E0B",
        "PINK": "#EC4899",
        "PURPLE": "#6C72FF",
        "RED": "#EF4444",
        "YELLOW": "#FBBF24",
        "DARK_TEXT": "#FFFFFF",
        "TOGGLE_OFF": "#2A2D42",
        "BADGE_TONES": {
            "green": ("#0F2922", "#34D399", "#1B4D3E"),
            "cyan": ("#102536", "#38BDF8", "#1D4663"),
            "purple": ("#1F2040", "#8B90FF", "#343773"),
            "orange": ("#2C2012", "#FBBF24", "#543B16"),
            "yellow": ("#2C2512", "#FCD34D", "#544516"),
            "red": ("#2E161B", "#F87171", "#5C262F"),
            "muted": ("#191B28", "#8D93AE", "#282B3E"),
        },
        "BUTTONS": {
            "primary": ("#6C72FF", "#FFFFFF", "#7D83FF", "#6C72FF", "#979CFF"),
            "success": ("#10B981", "#FFFFFF", "#1AD194", "#10B981", "#4AE0AE"),
            "cyan": ("#0EA5E9", "#FFFFFF", "#38BDF8", "#0EA5E9", "#7DD3FC"),
            "orange": ("#F59E0B", "#11121B", "#FBBF24", "#F59E0B", "#FCD34D"),
            "secondary": ("#1C1E2D", "#F2F4FA", "#26293D", "#2D3148", "#353952"),
            "danger": ("#EF4444", "#FFFFFF", "#F87171", "#EF4444", "#FCA5A5"),
            "outline_purple": ("#151621", "#9DA2FF", "#1F2138", "#6C72FF", "#282B48"),
            "outline_cyan": ("#151621", "#38BDF8", "#162434", "#38BDF8", "#1E344B"),
            "ghost": ("#11121B", "#8D93AE", "#1E2030", "#2A2D42", "#2D3148"),
        },
        "TITLE_BGR": 0x001B1211,
        "TEXT_BGR": 0x00FAF4F2,
    },
    "dracula": {
        "label": "Dracula",
        "is_dark": True,
        "BACKGROUND": "#282A36",
        "SIDEBAR": "#21222C",
        "SURFACE": "#2F3241",
        "SURFACE_ELEVATED": "#373A4B",
        "INPUT_BG": "#1E2029",
        "CURRENT_LINE": "#44475A",
        "SELECTION": "#44475A",
        "BORDER": "#44475A",
        "BORDER_SOFT": "#3A3D4E",
        "FOREGROUND": "#F8F8F2",
        "MUTED_TEXT": "#B0BADB",
        "COMMENT": "#7484B8",
        "ACCENT": "#BD93F9",
        "ACCENT_HOVER": "#CAA8FF",
        "ACCENT_SOFT": "#393354",
        "NAV_ACTIVE_BG": "#35384B",
        "NAV_HOVER_BG": "#2C2E3E",
        "CYAN": "#8BE9FD",
        "GREEN": "#50FA7B",
        "ORANGE": "#FFB86C",
        "PINK": "#FF79C6",
        "PURPLE": "#BD93F9",
        "RED": "#FF5555",
        "YELLOW": "#F1FA8C",
        "DARK_TEXT": "#1D1F28",
        "TOGGLE_OFF": "#3B3E52",
        "BADGE_TONES": {
            "green": ("#1D382B", "#50FA7B", "#2E6F4E"),
            "cyan": ("#1E3440", "#8BE9FD", "#35667A"),
            "purple": ("#2D2844", "#BD93F9", "#5B4A8A"),
            "orange": ("#3C2E22", "#FFB86C", "#7A5835"),
            "yellow": ("#3B3B24", "#F1FA8C", "#6F6E35"),
            "red": ("#3E2127", "#FF5555", "#7B363E"),
            "muted": ("#252734", "#95A0C6", "#3E4257"),
        },
        "BUTTONS": {
            "primary": ("#BD93F9", "#1D1F28", "#CAA8FF", "#BD93F9", "#E0CCFF"),
            "success": ("#50FA7B", "#1D1F28", "#6DFF94", "#50FA7B", "#9EFFB8"),
            "cyan": ("#8BE9FD", "#1D1F28", "#A7F0FF", "#8BE9FD", "#CBF7FF"),
            "orange": ("#FFB86C", "#1D1F28", "#FFC98E", "#FFB86C", "#FFE0BD"),
            "secondary": ("#44475A", "#F8F8F2", "#51556C", "#5E6380", "#6272A4"),
            "danger": ("#FF5555", "#F8F8F2", "#FF7373", "#FF5555", "#FFA0A0"),
            "outline_purple": ("#2B2D3B", "#BD93F9", "#373750", "#BD93F9", "#46426B"),
            "outline_cyan": ("#262D3B", "#8BE9FD", "#303E52", "#8BE9FD", "#3C506B"),
            "ghost": ("#252734", "#95A0C6", "#333648", "#44475A", "#4A4E66"),
        },
        "TITLE_BGR": 0x002C2221,
        "TEXT_BGR": 0x00F2F8F8,
    },
    "light": {
        "label": "Light Mode",
        "is_dark": False,
        "BACKGROUND": "#F4F6FB",
        "SIDEBAR": "#FFFFFF",
        "SURFACE": "#FFFFFF",
        "SURFACE_ELEVATED": "#F1F4FA",
        "INPUT_BG": "#F8FAFC",
        "CURRENT_LINE": "#E5EAF5",
        "SELECTION": "#E0E4FC",
        "BORDER": "#DCE2EE",
        "BORDER_SOFT": "#EAEEF6",
        "FOREGROUND": "#0F172A",
        "MUTED_TEXT": "#475569",
        "COMMENT": "#64748B",
        "ACCENT": "#5B60F6",
        "ACCENT_HOVER": "#4B50E6",
        "ACCENT_SOFT": "#ECEEFE",
        "NAV_ACTIVE_BG": "#EEF0FE",
        "NAV_HOVER_BG": "#F3F5FB",
        "CYAN": "#0284C7",
        "GREEN": "#059669",
        "ORANGE": "#D97706",
        "PINK": "#DB2777",
        "PURPLE": "#5B60F6",
        "RED": "#DC2626",
        "YELLOW": "#B45309",
        "DARK_TEXT": "#FFFFFF",
        "TOGGLE_OFF": "#CBD5E1",
        "BADGE_TONES": {
            "green": ("#ECFDF5", "#047857", "#A7F3D0"),
            "cyan": ("#F0F9FF", "#0369A1", "#BAE6FD"),
            "purple": ("#EEF2FF", "#4F46E5", "#C7D2FE"),
            "orange": ("#FFFBEB", "#B45309", "#FDE68A"),
            "yellow": ("#FEFCE8", "#A16207", "#FEF08A"),
            "red": ("#FEF2F2", "#B91C1C", "#FECACA"),
            "muted": ("#F1F5F9", "#64748B", "#CBD5E1"),
        },
        "BUTTONS": {
            "primary": ("#5B60F6", "#FFFFFF", "#4B50E6", "#5B60F6", "#8185FA"),
            "success": ("#10B981", "#FFFFFF", "#059669", "#10B981", "#34D399"),
            "cyan": ("#0284C7", "#FFFFFF", "#0369A1", "#0284C7", "#38BDF8"),
            "orange": ("#F59E0B", "#FFFFFF", "#D97706", "#F59E0B", "#FBBF24"),
            "secondary": ("#F1F4FA", "#131726", "#E5EAF5", "#CBD5E1", "#DCE2EE"),
            "danger": ("#EF4444", "#FFFFFF", "#DC2626", "#EF4444", "#F87171"),
            "outline_purple": ("#FFFFFF", "#4F46E5", "#EEF2FF", "#5B60F6", "#E0E7FF"),
            "outline_cyan": ("#FFFFFF", "#0284C7", "#F0F9FF", "#0284C7", "#E0F2FE"),
            "ghost": ("#F8FAFC", "#475569", "#EEF2F7", "#CBD5E1", "#E2E8F0"),
        },
        "TITLE_BGR": 0x00FFFFFF,
        "TEXT_BGR": 0x00261713,
    },
}


class Palette:
    """Mutable active theme color tokens read dynamically by stylesheets and painters."""

    THEME_NAME = "dark"
    IS_DARK = True
    BACKGROUND = THEMES["dark"]["BACKGROUND"]
    SIDEBAR = THEMES["dark"]["SIDEBAR"]
    SURFACE = THEMES["dark"]["SURFACE"]
    SURFACE_ELEVATED = THEMES["dark"]["SURFACE_ELEVATED"]
    INPUT_BG = THEMES["dark"]["INPUT_BG"]
    CURRENT_LINE = THEMES["dark"]["CURRENT_LINE"]
    SELECTION = THEMES["dark"]["SELECTION"]
    BORDER = THEMES["dark"]["BORDER"]
    BORDER_SOFT = THEMES["dark"]["BORDER_SOFT"]
    FOREGROUND = THEMES["dark"]["FOREGROUND"]
    MUTED_TEXT = THEMES["dark"]["MUTED_TEXT"]
    COMMENT = THEMES["dark"]["COMMENT"]
    ACCENT = THEMES["dark"]["ACCENT"]
    ACCENT_HOVER = THEMES["dark"]["ACCENT_HOVER"]
    ACCENT_SOFT = THEMES["dark"]["ACCENT_SOFT"]
    NAV_ACTIVE_BG = THEMES["dark"]["NAV_ACTIVE_BG"]
    NAV_HOVER_BG = THEMES["dark"]["NAV_HOVER_BG"]
    CYAN = THEMES["dark"]["CYAN"]
    GREEN = THEMES["dark"]["GREEN"]
    ORANGE = THEMES["dark"]["ORANGE"]
    PINK = THEMES["dark"]["PINK"]
    PURPLE = THEMES["dark"]["PURPLE"]
    RED = THEMES["dark"]["RED"]
    YELLOW = THEMES["dark"]["YELLOW"]
    DARK_TEXT = THEMES["dark"]["DARK_TEXT"]
    TOGGLE_OFF = THEMES["dark"]["TOGGLE_OFF"]
    BADGE_TONES = THEMES["dark"]["BADGE_TONES"]
    BUTTONS = THEMES["dark"]["BUTTONS"]


UI_FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
MONO_FONT = "Cascadia Code" if sys.platform == "win32" else "DejaVu Sans Mono"


def set_active_theme(name: str):
    key = (name or "dark").strip().lower()
    if key not in THEMES:
        key = "dark"
    spec = THEMES[key]
    Palette.THEME_NAME = key
    Palette.IS_DARK = bool(spec["is_dark"])
    for attr in (
        "BACKGROUND", "SIDEBAR", "SURFACE", "SURFACE_ELEVATED", "INPUT_BG",
        "CURRENT_LINE", "SELECTION", "BORDER", "BORDER_SOFT",
        "FOREGROUND", "MUTED_TEXT", "COMMENT",
        "ACCENT", "ACCENT_HOVER", "ACCENT_SOFT", "NAV_ACTIVE_BG", "NAV_HOVER_BG",
        "CYAN", "GREEN", "ORANGE", "PINK", "PURPLE", "RED", "YELLOW",
        "DARK_TEXT", "TOGGLE_OFF", "BADGE_TONES", "BUTTONS",
    ):
        setattr(Palette, attr, spec[attr])


def apply_dark_titlebar(window: QWidget):
    """Apply seamless DWM caption color + light/dark mode matching the active theme on Windows 10/11."""
    if sys.platform != "win32":
        return
    try:
        spec = THEMES.get(Palette.THEME_NAME, THEMES["dark"])
        hwnd = int(window.winId())
        dwmapi = ctypes.windll.dwmapi
        val = ctypes.c_int(1 if spec["is_dark"] else 0)
        for attr in (20, 19):
            dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
        caption_bgr = ctypes.c_int(spec["TITLE_BGR"])
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_bgr), ctypes.sizeof(caption_bgr))
        text_bgr = ctypes.c_int(spec["TEXT_BGR"])
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text_bgr), ctypes.sizeof(text_bgr))
    except Exception:
        pass


def build_stylesheet() -> str:
    """Global modern Qt Style Sheet derived cleanly from active Palette tokens."""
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

    QScrollArea, QWidget#ScrollContainer {{
        background-color: {Palette.BACKGROUND};
    }}

    /* Cards & Surface Panels (Clean 1px Hairline Architecture) */
    QFrame#CardFrame {{
        background-color: {Palette.SURFACE};
        border: 1px solid {Palette.BORDER};
        border-radius: 12px;
    }}

    QFrame#KpiCard {{
        background-color: {Palette.SURFACE};
        border: 1px solid {Palette.BORDER};
        border-radius: 11px;
    }}

    QFrame#SidePanel {{
        background-color: {Palette.SIDEBAR};
        border-right: 1px solid {Palette.BORDER};
    }}

    QFrame#TopBar {{
        background-color: {Palette.BACKGROUND};
        border-bottom: 1px solid {Palette.BORDER_SOFT};
    }}

    QFrame#BannerYellow, QFrame#BannerCyan, QFrame#BannerPurple {{
        background-color: {Palette.SURFACE};
        border: 1px solid {Palette.BORDER};
        border-radius: 12px;
    }}

    QFrame#SubPanel {{
        background-color: {Palette.INPUT_BG};
        border: 1px solid {Palette.BORDER};
        border-radius: 10px;
    }}

    QFrame#SelectableCard {{
        background-color: {Palette.SURFACE};
        border: 1px solid {Palette.BORDER};
        border-radius: 12px;
    }}

    QFrame#SelectableCard[active="true"][tone="cyan"] {{
        border: 1.5px solid {Palette.ACCENT};
        background-color: {Palette.SURFACE_ELEVATED};
    }}

    QFrame#SelectableCard[active="true"][tone="orange"] {{
        border: 1.5px solid {Palette.ORANGE};
        background-color: {Palette.SURFACE_ELEVATED};
    }}

    QFrame#SelectableCard[active="true"][tone="purple"] {{
        border: 1.5px solid {Palette.ACCENT};
        background-color: {Palette.SURFACE_ELEVATED};
    }}

    QFrame#BottomDrawer {{
        background-color: {Palette.SIDEBAR};
        border-top: 1px solid {Palette.BORDER};
    }}

    QFrame#DrawerBar {{
        background-color: {Palette.SIDEBAR};
        border-bottom: 1px solid {Palette.BORDER_SOFT};
    }}

    QFrame#HairlineDivider {{
        background-color: {Palette.BORDER_SOFT};
    }}

    /* Typography */
    QLabel#PageTitle {{
        font-size: 18pt;
        font-weight: 700;
        color: {Palette.FOREGROUND};
        background: transparent;
    }}

    QLabel#HeroTitle {{
        font-size: 18.5pt;
        font-weight: 700;
        color: {Palette.FOREGROUND};
        background: transparent;
    }}

    QLabel#CardTitle {{
        font-size: 11.5pt;
        font-weight: 700;
        color: {Palette.FOREGROUND};
        background: transparent;
    }}

    QLabel#MutedText {{
        font-size: 9.8pt;
        color: {Palette.MUTED_TEXT};
        background: transparent;
    }}

    QLabel#AccentHeading {{
        font-size: 9.8pt;
        font-weight: 700;
        color: {Palette.ACCENT};
        background: transparent;
    }}

    QLabel#SuccessText {{
        font-size: 9.4pt;
        color: {Palette.GREEN};
        background: transparent;
    }}

    QLabel#WarnText {{
        font-size: 9.4pt;
        color: {Palette.ORANGE};
        background: transparent;
    }}

    QLabel#MonoPill {{
        background-color: {Palette.INPUT_BG};
        border: 1px solid {Palette.BORDER};
        border-radius: 9px;
        padding: 9px 12px;
        font-family: "{MONO_FONT}", "Consolas";
        font-size: 9.2pt;
        color: {Palette.FOREGROUND};
    }}

    /* Inputs & Comboboxes */
    QLineEdit, QPlainTextEdit, QTextEdit {{
        background-color: {Palette.INPUT_BG};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.BORDER};
        border-radius: 9px;
        padding: 8px 11px;
        selection-background-color: {Palette.SELECTION};
        selection-color: {Palette.FOREGROUND};
        font-size: 10pt;
    }}

    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {{
        border: 1.5px solid {Palette.ACCENT};
    }}

    QComboBox {{
        background-color: {Palette.INPUT_BG};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.BORDER};
        border-radius: 9px;
        padding: 6px 30px 6px 11px;
        min-height: 20px;
        font-size: 9.5pt;
    }}

    QComboBox:hover {{
        border: 1px solid {Palette.ACCENT};
    }}

    QComboBox:focus {{
        border: 1.5px solid {Palette.ACCENT};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 28px;
        border-left: 1px solid {Palette.BORDER_SOFT};
        border-top-right-radius: 9px;
        border-bottom-right-radius: 9px;
    }}

    QComboBox::down-arrow {{
        image: url({chevron_url});
        width: 11px;
        height: 11px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {Palette.SURFACE};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.BORDER};
        border-radius: 9px;
        selection-background-color: {Palette.SELECTION};
        selection-color: {Palette.FOREGROUND};
        outline: 0px;
        padding: 4px;
    }}

    /* Lists & Log Text */
    QListWidget {{
        background-color: {Palette.INPUT_BG};
        color: {Palette.FOREGROUND};
        border: 1px solid {Palette.BORDER};
        border-radius: 10px;
        padding: 6px;
        outline: 0px;
        font-family: "{MONO_FONT}", "Consolas";
        font-size: 8.8pt;
    }}

    QListWidget::item {{
        padding: 7px 10px;
        border-radius: 7px;
        margin: 1px 0px;
    }}

    QListWidget::item:hover {{
        background-color: {Palette.NAV_HOVER_BG};
    }}

    QListWidget::item:selected {{
        background-color: {Palette.NAV_ACTIVE_BG};
        color: {Palette.ACCENT};
    }}

    QTextEdit#LogConsole {{
        background-color: {Palette.INPUT_BG};
        color: {Palette.FOREGROUND};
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
        background: transparent;
    }}

    QRadioButton::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 9px;
        border: 2px solid {Palette.COMMENT};
        background-color: {Palette.INPUT_BG};
    }}

    QRadioButton::indicator:hover {{
        border-color: {Palette.ACCENT};
    }}

    QRadioButton::indicator:checked {{
        width: 10px;
        height: 10px;
        border-radius: 9px;
        border: 4px solid {Palette.ACCENT};
        background-color: {Palette.FOREGROUND};
    }}

    /* Scrollbars */
    QScrollArea {{
        border: none;
        background-color: {Palette.BACKGROUND};
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 9px;
        margin: 4px 2px 4px 2px;
        border-radius: 4px;
    }}

    QScrollBar::handle:vertical {{
        background: {Palette.BORDER};
        min-height: 36px;
        border-radius: 4px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {Palette.COMMENT};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 9px;
        margin: 2px 4px 2px 4px;
        border-radius: 4px;
    }}

    QScrollBar::handle:horizontal {{
        background: {Palette.BORDER};
        min-width: 36px;
        border-radius: 4px;
    }}

    QScrollBar::handle:horizontal:hover {{
        background: {Palette.COMMENT};
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
        width: 0px;
    }}
    """


def apply_app_theme(app: QApplication, theme_name: str = "dark", window: QWidget | None = None):
    """Apply Dark, Dracula, or Light Fusion palette + QSS stylesheet globally."""
    set_active_theme(theme_name)
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(Palette.BACKGROUND))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Base, QColor(Palette.INPUT_BG))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(Palette.SURFACE))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(Palette.SURFACE))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Text, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Button, QColor(Palette.SURFACE_ELEVATED))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(Palette.FOREGROUND))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(Palette.SELECTION))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(Palette.FOREGROUND))
    app.setPalette(pal)
    app.setFont(QFont(UI_FONT, 10))
    app.setStyleSheet(build_stylesheet())
    if window is not None:
        apply_dark_titlebar(window)
