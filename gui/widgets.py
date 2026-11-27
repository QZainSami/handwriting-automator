"""
Reusable custom Tkinter widgets styled strictly to the Dracula Theme spec.
"""

import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageOps, ImageTk

from gui.theme import Dracula, FONTS


def open_path_in_os(path: Path):
    """Open a file or folder safely using the host OS file manager / viewer."""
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


class DraculaButton(tk.Button):
    """Crisp flat action button with Dracula semantic variants and hover feedback."""

    VARIANTS = {
        "primary": (Dracula.PURPLE, Dracula.DARK_TEXT, "#CFA9FF", Dracula.DARK_TEXT),
        "success": (Dracula.GREEN, Dracula.DARK_TEXT, "#72FF9B", Dracula.DARK_TEXT),
        "cyan": (Dracula.CYAN, Dracula.DARK_TEXT, "#A8F0FF", Dracula.DARK_TEXT),
        "orange": (Dracula.ORANGE, Dracula.DARK_TEXT, "#FFC88A", Dracula.DARK_TEXT),
        "danger": (Dracula.RED, Dracula.FOREGROUND, "#FF7777", Dracula.FOREGROUND),
        "secondary": (Dracula.CURRENT_LINE, Dracula.FOREGROUND, "#555970", Dracula.CYAN),
        "ghost": (Dracula.SURFACE, Dracula.FOREGROUND, Dracula.CURRENT_LINE, Dracula.PINK),
        "outline_cyan": (Dracula.SIDEBAR, Dracula.CYAN, Dracula.CURRENT_LINE, Dracula.CYAN),
        "outline_purple": (Dracula.SIDEBAR, Dracula.PURPLE, Dracula.CURRENT_LINE, Dracula.PURPLE),
    }

    def __init__(self, master, text: str, command=None, variant: str = "primary", **kwargs):
        bg, fg, h_bg, h_fg = self.VARIANTS.get(variant, self.VARIANTS["primary"])
        self._base_bg = bg
        self._base_fg = fg
        self._hover_bg = h_bg
        self._hover_fg = h_fg

        defaults = {
            "text": text,
            "command": command,
            "font": FONTS["h3"],
            "bg": bg,
            "fg": fg,
            "activebackground": h_bg,
            "activeforeground": h_fg,
            "disabledforeground": Dracula.COMMENT,
            "relief": "flat",
            "bd": 0,
            "padx": 14,
            "pady": 8,
            "cursor": "hand2",
            "highlightthickness": 1,
            "highlightbackground": Dracula.COMMENT if "outline" in variant or variant == "secondary" else bg,
            "highlightcolor": Dracula.PURPLE,
        }
        defaults.update(kwargs)
        super().__init__(master, **defaults)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, _evt=None):
        if str(self["state"]) != "disabled":
            self.configure(bg=self._hover_bg, fg=self._hover_fg)

    def _on_leave(self, _evt=None):
        self.configure(bg=self._base_bg, fg=self._base_fg)

    def set_variant(self, variant: str):
        bg, fg, h_bg, h_fg = self.VARIANTS.get(variant, self.VARIANTS["primary"])
        self._base_bg, self._base_fg, self._hover_bg, self._hover_fg = bg, fg, h_bg, h_fg
        self.configure(bg=bg, fg=fg, activebackground=h_bg, activeforeground=h_fg)


class DraculaBadge(tk.Label):
    """Compact Dracula status badge pill."""

    def __init__(self, master, text: str, tone: str = "comment", **kwargs):
        bg, fg = self._colors_for_tone(tone)
        super().__init__(
            master,
            text=text,
            bg=bg,
            fg=fg,
            font=FONTS["badge"],
            padx=9,
            pady=3,
            **kwargs,
        )

    @staticmethod
    def _colors_for_tone(tone: str):
        mapping = {
            "green": (Dracula.CURRENT_LINE, Dracula.GREEN),
            "cyan": (Dracula.CURRENT_LINE, Dracula.CYAN),
            "purple": (Dracula.CURRENT_LINE, Dracula.PURPLE),
            "pink": (Dracula.CURRENT_LINE, Dracula.PINK),
            "orange": (Dracula.CURRENT_LINE, Dracula.ORANGE),
            "yellow": (Dracula.CURRENT_LINE, Dracula.YELLOW),
            "red": (Dracula.CURRENT_LINE, Dracula.RED),
            "comment": (Dracula.SIDEBAR, Dracula.COMMENT),
        }
        return mapping.get(tone, mapping["comment"])

    def update_badge(self, text: str, tone: str = "comment"):
        bg, fg = self._colors_for_tone(tone)
        self.configure(text=text, bg=bg, fg=fg)


class DraculaCard(tk.Frame):
    """Elevated Dracula surface panel with optional header title & status badge."""

    def __init__(
        self,
        master,
        title: str = "",
        subtitle: str = "",
        accent: str = Dracula.PURPLE,
        badge_text: str = "",
        badge_tone: str = "cyan",
        bg: str = Dracula.SURFACE,
        **kwargs,
    ):
        super().__init__(
            master,
            bg=bg,
            highlightbackground=Dracula.BORDER,
            highlightthickness=1,
            padx=16,
            pady=14,
            **kwargs,
        )
        self.card_bg = bg
        self.badge = None

        if title or badge_text:
            header = tk.Frame(self, bg=bg)
            header.pack(fill="x", pady=(0, 8 if subtitle else 10))

            if title:
                dot = tk.Label(header, text="●", fg=accent, bg=bg, font=FONTS["h3"])
                dot.pack(side="left", padx=(0, 6))
                tk.Label(header, text=title, fg=Dracula.FOREGROUND, bg=bg, font=FONTS["h2"]).pack(side="left")

            if badge_text:
                self.badge = DraculaBadge(header, text=badge_text, tone=badge_tone)
                self.badge.pack(side="right")

        if subtitle:
            sub_lbl = tk.Label(
                self,
                text=subtitle,
                fg=Dracula.COMMENT,
                bg=bg,
                font=FONTS["small"],
                justify="left",
                wraplength=420,
                anchor="w",
            )
            sub_lbl.pack(fill="x", pady=(0, 10))
            self.bind("<Configure>", lambda e, l=sub_lbl: l.configure(wraplength=max(220, e.width - 36)), add="+")


class DraculaToggle(tk.Frame):
    """Smooth Canvas-rendered toggle switch bound to a BooleanVar."""

    def __init__(self, master, text: str, variable: tk.BooleanVar, subtitle: str = "", bg: str = Dracula.SURFACE, command=None):
        super().__init__(master, bg=bg)
        self.var = variable
        self.command = command
        self._bg = bg

        row = tk.Frame(self, bg=bg, cursor="hand2")
        row.pack(fill="x", pady=3)

        self.canvas = tk.Canvas(row, width=42, height=22, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.canvas.pack(side="left", padx=(0, 10), pady=1)

        text_box = tk.Frame(row, bg=bg, cursor="hand2")
        text_box.pack(side="left", fill="x", expand=True)
        lbl = tk.Label(text_box, text=text, fg=Dracula.FOREGROUND, bg=bg, font=FONTS["body"], anchor="w", cursor="hand2")
        lbl.pack(fill="x")
        if subtitle:
            sub = tk.Label(
                text_box,
                text=subtitle,
                fg=Dracula.COMMENT,
                bg=bg,
                font=FONTS["mono_small"],
                anchor="w",
                cursor="hand2",
            )
            sub.pack(fill="x")
            sub.bind("<Button-1>", self._toggle)

        for widget in (row, self.canvas, text_box, lbl):
            widget.bind("<Button-1>", self._toggle)

        self.var.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _toggle(self, _evt=None):
        self.var.set(not self.var.get())
        if self.command:
            self.command()

    def _draw(self):
        self.canvas.delete("all")
        on = bool(self.var.get())
        track_color = Dracula.GREEN if on else Dracula.CURRENT_LINE
        border_color = Dracula.GREEN if on else Dracula.COMMENT
        knob_color = Dracula.DARK_TEXT if on else Dracula.FOREGROUND
        # Pill outline
        self.canvas.create_oval(2, 2, 20, 20, fill=track_color, outline=border_color, width=1)
        self.canvas.create_oval(22, 2, 40, 20, fill=track_color, outline=border_color, width=1)
        self.canvas.create_rectangle(11, 2, 31, 20, fill=track_color, outline=track_color)
        self.canvas.create_line(11, 2, 31, 2, fill=border_color)
        self.canvas.create_line(11, 20, 31, 20, fill=border_color)
        # Knob
        kx = 24 if on else 4
        self.canvas.create_oval(kx, 4, kx + 14, 18, fill=knob_color, outline="")


class DraculaEntry(tk.Entry):
    """Dark Dracula text entry field with Cyan/Purple focus highlight."""

    def __init__(self, master, **kwargs):
        defaults = {
            "bg": Dracula.SIDEBAR,
            "fg": Dracula.FOREGROUND,
            "insertbackground": Dracula.CYAN,
            "selectbackground": Dracula.CURRENT_LINE,
            "selectforeground": Dracula.CYAN,
            "relief": "flat",
            "bd": 6,
            "highlightthickness": 1,
            "highlightbackground": Dracula.COMMENT,
            "highlightcolor": Dracula.PURPLE,
            "font": FONTS["body"],
        }
        defaults.update(kwargs)
        super().__init__(master, **defaults)


class ScrollableFrame(tk.Frame):
    """Dracula vertical scroll container supporting smooth mousewheel scrolling."""

    def __init__(self, master, bg: str = Dracula.BACKGROUND, **kwargs):
        super().__init__(master, bg=bg, **kwargs)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(
            self, orient="vertical", command=self.canvas.yview, style="Dracula.Vertical.TScrollbar"
        )
        self.inner = tk.Frame(self.canvas, bg=bg)

        self._window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self._bind_wheel(self.canvas)
        self._bind_wheel(self.inner)

    def _on_inner_configure(self, _evt=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, evt):
        self.canvas.itemconfigure(self._window_id, width=evt.width)

    def _bind_wheel(self, widget):
        widget.bind("<Enter>", lambda _e: self.canvas.bind_all("<MouseWheel>", self._on_mousewheel))
        widget.bind("<Leave>", lambda _e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_mousewheel(self, event):
        if not self.winfo_exists():
            return
        # Only scroll if content exceeds viewport height
        bbox = self.canvas.bbox("all")
        if bbox and (bbox[3] - bbox[1]) > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class ImagePreviewPane(tk.Frame):
    """High-DPI EXIF-aware image preview widget with file metadata & external viewer link."""

    def __init__(self, master, title: str = "Preview", height: int = 320, bg: str = Dracula.SIDEBAR):
        super().__init__(master, bg=bg, highlightbackground=Dracula.BORDER, highlightthickness=1)
        self._photo = None
        self._current_path: Path | None = None
        self._pref_height = height

        top = tk.Frame(self, bg=Dracula.CURRENT_LINE, padx=10, pady=6)
        top.pack(fill="x")
        self.title_lbl = tk.Label(top, text=title, fg=Dracula.FOREGROUND, bg=Dracula.CURRENT_LINE, font=FONTS["h3"])
        self.title_lbl.pack(side="left")

        self.meta_lbl = tk.Label(top, text="", fg=Dracula.CYAN, bg=Dracula.CURRENT_LINE, font=FONTS["mono_small"])
        self.meta_lbl.pack(side="left", padx=(10, 0))

        self.open_btn = DraculaButton(
            top,
            text="Open File",
            variant="outline_cyan",
            font=FONTS["badge"],
            padx=8,
            pady=2,
            command=self._open_current,
        )
        self.open_btn.pack(side="right")

        self.canvas = tk.Canvas(self, height=height, bg=Dracula.SIDEBAR, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda _e: self._render_current())

        self._empty_text = "No preview available yet."
        self._render_current()

    def set_empty_message(self, msg: str):
        self._current_path = None
        self._empty_text = msg
        self.meta_lbl.configure(text="")
        self._render_current()

    def load_image(self, image_path: Path, subtitle: str = ""):
        p = Path(image_path) if image_path else None
        if not p or not p.exists():
            self.set_empty_message("File not found yet.")
            return
        self._current_path = p
        p_name = p.name if len(p.name) <= 26 else f"...{p.name[-23:]}"
        try:
            with Image.open(p) as im:
                self.meta_lbl.configure(text=subtitle or f"{p_name} ({im.width}×{im.height})")
        except Exception:
            self.meta_lbl.configure(text=p_name)
        self._render_current()

    def _render_current(self):
        self.canvas.delete("all")
        cw = max(120, self.canvas.winfo_width())
        ch = max(120, self.canvas.winfo_height())

        if self._current_path is None or not self._current_path.exists():
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text=self._empty_text,
                fill=Dracula.COMMENT,
                font=FONTS["body"],
                justify="center",
                width=max(200, cw - 40),
            )
            return

        try:
            with Image.open(self._current_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                scale = min((cw - 12) / float(im.width), (ch - 12) / float(im.height), 1.0)
                nw = max(1, int(im.width * scale))
                nh = max(1, int(im.height * scale))
                resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
                self._photo = ImageTk.PhotoImage(resized)
                self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
        except Exception as exc:
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text=f"Unable to preview {self._current_path.name}:\n{exc}",
                fill=Dracula.RED,
                font=FONTS["small"],
                justify="center",
            )

    def _open_current(self):
        if self._current_path and self._current_path.exists():
            open_path_in_os(self._current_path)
