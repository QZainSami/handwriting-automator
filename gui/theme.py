"""
Official Dracula Theme Specification (https://draculatheme.com/spec)
and Tk/ttk styling helpers for Handwriting Automator.
"""

import ctypes
import sys
import tkinter as tk
from tkinter import ttk


class Dracula:
    """Official Dracula Classic color palette and complementary dark surfaces."""

    # Core Official Dracula Spec Colors
    BACKGROUND = "#282A36"
    CURRENT_LINE = "#44475A"
    SELECTION = "#44475A"
    FOREGROUND = "#F8F8F2"
    COMMENT = "#6272A4"
    CYAN = "#8BE9FD"
    GREEN = "#50FA7B"
    ORANGE = "#FFB86C"
    PINK = "#FF79C6"
    PURPLE = "#BD93F9"
    RED = "#FF5555"
    YELLOW = "#F1FA8C"

    # Official Dracula UI Surface Variants (sidebar, cards, hover)
    SIDEBAR = "#21222C"
    SURFACE = "#303341"
    SURFACE_ALT = "#373A4A"
    BORDER = "#44475A"
    BORDER_FOCUS = "#BD93F9"
    DARK_TEXT = "#1E1F29"


FONT_FAMILY = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
MONO_FAMILY = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"

FONTS = {
    "hero": (FONT_FAMILY, 20, "bold"),
    "h1": (FONT_FAMILY, 16, "bold"),
    "h2": (FONT_FAMILY, 12, "bold"),
    "h3": (FONT_FAMILY, 10, "bold"),
    "body": (FONT_FAMILY, 10),
    "small": (FONT_FAMILY, 9),
    "badge": (FONT_FAMILY, 8, "bold"),
    "mono": (MONO_FAMILY, 9),
    "mono_small": (MONO_FAMILY, 8),
}


def enable_windows_dpi_awareness():
    """Enable crisp Per-Monitor / System DPI rendering on Windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def apply_dark_titlebar(window: tk.Misc):
    """Apply dark immersive titlebar + Dracula caption tint on Windows 10/11."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        dwmapi = ctypes.windll.dwmapi
        val = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Win11 / newer Win10), 19 (older Win10)
        for attr in (20, 19):
            dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
        # DWMWA_CAPTION_COLOR = 35 -> BGR for Dracula Sidebar #21222C -> 0x002C2221
        caption_bgr = ctypes.c_int(0x002C2221)
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_bgr), ctypes.sizeof(caption_bgr))
        # DWMWA_TEXT_COLOR = 36 -> BGR for Dracula Foreground #F8F8F2 -> 0x00F2F8F8
        text_bgr = ctypes.c_int(0x00F2F8F8)
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text_bgr), ctypes.sizeof(text_bgr))
    except Exception:
        pass


def configure_ttk_styles(root: tk.Tk):
    """Configure global ttk widget styles strictly to the Dracula palette."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(
        "Dracula.Vertical.TScrollbar",
        background=Dracula.CURRENT_LINE,
        troughcolor=Dracula.SIDEBAR,
        bordercolor=Dracula.SIDEBAR,
        arrowcolor=Dracula.COMMENT,
        darkcolor=Dracula.CURRENT_LINE,
        lightcolor=Dracula.CURRENT_LINE,
        relief="flat",
        width=11,
    )
    style.map(
        "Dracula.Vertical.TScrollbar",
        background=[("active", Dracula.COMMENT), ("pressed", Dracula.PURPLE)],
    )

    style.configure(
        "Dracula.TCombobox",
        fieldbackground=Dracula.SIDEBAR,
        background=Dracula.CURRENT_LINE,
        foreground=Dracula.FOREGROUND,
        bordercolor=Dracula.COMMENT,
        arrowcolor=Dracula.CYAN,
        selectbackground=Dracula.CURRENT_LINE,
        selectforeground=Dracula.FOREGROUND,
        padding=6,
    )
    style.map(
        "Dracula.TCombobox",
        fieldbackground=[("readonly", Dracula.SIDEBAR)],
        bordercolor=[("focus", Dracula.PURPLE), ("hover", Dracula.CYAN)],
    )

    # Style combobox dropdown listbox via option database
    root.option_add("*TCombobox*Listbox.background", Dracula.SIDEBAR)
    root.option_add("*TCombobox*Listbox.foreground", Dracula.FOREGROUND)
    root.option_add("*TCombobox*Listbox.selectBackground", Dracula.CURRENT_LINE)
    root.option_add("*TCombobox*Listbox.selectForeground", Dracula.CYAN)
    root.option_add("*TCombobox*Listbox.font", FONTS["body"])

    style.configure(
        "Dracula.Horizontal.TProgressbar",
        background=Dracula.PURPLE,
        troughcolor=Dracula.SIDEBAR,
        bordercolor=Dracula.BORDER,
        lightcolor=Dracula.PINK,
        darkcolor=Dracula.PURPLE,
        thickness=10,
    )
    style.configure(
        "Green.Horizontal.TProgressbar",
        background=Dracula.GREEN,
        troughcolor=Dracula.SIDEBAR,
        bordercolor=Dracula.BORDER,
        lightcolor=Dracula.GREEN,
        darkcolor=Dracula.GREEN,
        thickness=10,
    )
    return style
