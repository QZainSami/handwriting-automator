"""
Step 2 View: Blank Notebook Templates (Optional)
- Upload blank Left / Right notebook page photos and optional pre-written Cover Page
- Or generate clean digital ruled paper templates in one click if user has no paper photos
"""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from gui.backend import AppBackend, EnvStatus
from gui.theme import Dracula, FONTS
from gui.widgets import (
    DraculaButton,
    DraculaCard,
    ImagePreviewPane,
    ScrollableFrame,
    open_path_in_os,
)


class BlankTemplatesView(ScrollableFrame):
    """Manage optional blank notebook templates and custom cover page photos."""

    def __init__(self, master, backend: AppBackend, app_ctrl):
        super().__init__(master, bg=Dracula.BACKGROUND)
        self.backend = backend
        self.app = app_ctrl
        self._tpl_paths: list[Path] = []
        self._build_ui()

    def _build_ui(self):
        wrap = tk.Frame(self.inner, bg=Dracula.BACKGROUND, padx=24, pady=20)
        wrap.pack(fill="both", expand=True)

        hdr = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        hdr.pack(fill="x", pady=(0, 12))
        tk.Label(hdr, text="Step 2: Blank Notebook Templates (Optional)", fg=Dracula.FOREGROUND, bg=Dracula.BACKGROUND, font=FONTS["h1"]).pack(side="left")
        DraculaButton(hdr, text="Next: Render Assignment ->", variant="success", command=lambda: self.app.show_view("render")).pack(side="right")

        tip = tk.Frame(
            wrap,
            bg=Dracula.SIDEBAR,
            highlightbackground=Dracula.CYAN,
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        tip.pack(fill="x", pady=(0, 16))
        tk.Label(tip, text="ADD YOUR BLANK NOTEBOOK PHOTOS (IF YOU WANT)", fg=Dracula.CYAN, bg=Dracula.SIDEBAR, font=FONTS["h3"]).pack(anchor="w")
        tk.Label(
            tip,
            text=(
                "• Take flat, well-lit overhead photos of blank pages from your own lined or spiral notebook.\n"
                "• Use 'Add Left Page' (spiral rings on the right) and 'Add Right Page' (spiral rings on the left) so margins avoid spiral holes.\n"
                "• Optional Cover Page: Photograph a page where you physically wrote your Title / Name / Roll No on lines 1-3 so AI writes beneath it.\n"
                "• Don't have paper photos yet? Click 'Generate Digital Ruled Paper (Left + Right)' to create realistic cream notebook pages automatically."
            ),
            fg=Dracula.FOREGROUND,
            bg=Dracula.SIDEBAR,
            font=FONTS["body"],
            justify="left",
            wraplength=900,
        ).pack(fill="x", pady=(4, 0))

        split = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        split.pack(fill="both", expand=True)
        split.columnconfigure(0, weight=4)
        split.columnconfigure(1, weight=5)

        self.card = DraculaCard(
            split,
            title="Templates in data/blank_templates/",
            subtitle="Select any file below to preview it on the right and check how it will be paginated.",
            accent=Dracula.PURPLE,
            badge_text="0 TEMPLATES",
        )
        self.card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        btns1 = tk.Frame(self.card, bg=Dracula.SURFACE)
        btns1.pack(fill="x", pady=(0, 8))
        DraculaButton(btns1, text="+ Add Left Page Photo", variant="cyan", command=lambda: self._add_template("left_")).pack(side="left", padx=(0, 8))
        DraculaButton(btns1, text="+ Add Right Page Photo", variant="primary", command=lambda: self._add_template("right_")).pack(side="left")

        btns2 = tk.Frame(self.card, bg=Dracula.SURFACE)
        btns2.pack(fill="x", pady=(0, 10))
        DraculaButton(btns2, text="+ Add Cover Page (Pre-Written P1)", variant="secondary", command=lambda: self._add_template("cover_page_")).pack(side="left", padx=(0, 8))
        DraculaButton(btns2, text="Generate Digital Ruled Paper", variant="outline_purple", command=self._generate_digital).pack(side="left")

        list_wrap = tk.Frame(self.card, bg=Dracula.SIDEBAR, highlightbackground=Dracula.BORDER, highlightthickness=1)
        list_wrap.pack(fill="both", expand=True, pady=(0, 10))
        self.listbox = tk.Listbox(
            list_wrap,
            height=11,
            bg=Dracula.SIDEBAR,
            fg=Dracula.FOREGROUND,
            selectbackground=Dracula.CURRENT_LINE,
            selectforeground=Dracula.CYAN,
            font=FONTS["mono"],
            relief="flat",
            bd=6,
            highlightthickness=0,
        )
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        btns3 = tk.Frame(self.card, bg=Dracula.SURFACE)
        btns3.pack(fill="x")
        DraculaButton(btns3, text="Inspect Ruled Lines", variant="outline_cyan", command=self._inspect_lines).pack(side="left", padx=(0, 8))
        DraculaButton(btns3, text="Remove Selected", variant="danger", command=self._remove_selected).pack(side="left", padx=(0, 8))
        DraculaButton(btns3, text="Open Folder", variant="secondary", command=lambda: open_path_in_os(self.backend.workspace / "data" / "blank_templates")).pack(side="left")

        self.preview = ImagePreviewPane(split, title="Template Photo Preview", height=420)
        self.preview.grid(row=0, column=1, sticky="nsew")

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
        paths = filedialog.askopenfilenames(
            title="Select Blank Notebook Photo(s)",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")],
        )
        if paths:
            imported = self.backend.import_files_to(list(paths), "data/blank_templates", prefix=prefix)
            self.app.refresh_all_views()
            if imported:
                self.preview.load_image(imported[0])

    def _generate_digital(self):
        created = self.backend.generate_clean_ruled_templates()
        self.app.append_log(f"[Templates] Generated digital ruled templates: {[p.name for p in created]}")
        self.app.refresh_all_views()
        if created:
            self.preview.load_image(created[0])

    def _on_select(self, _evt=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self._tpl_paths):
            p = self._tpl_paths[idx]
            self.preview.load_image(p, f"[{self._classify(p)}] {p.name}")

    def _inspect_lines(self):
        sel = self.listbox.curselection()
        if not sel or sel[0] >= len(self._tpl_paths):
            messagebox.showinfo("Select Template", "Select a template from the list first.")
            return
        p = self._tpl_paths[sel[0]]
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
        sel = self.listbox.curselection()
        if not sel or sel[0] >= len(self._tpl_paths):
            return
        target = self._tpl_paths[sel[0]]
        if messagebox.askyesno("Remove Template", f"Delete {target.name} from data/blank_templates/?"):
            target.unlink(missing_ok=True)
            self.app.refresh_all_views()

    def refresh_status(self, env: EnvStatus):
        self._tpl_paths = self.backend.list_template_files()
        self.listbox.delete(0, "end")
        for p in self._tpl_paths:
            role = self._classify(p)
            self.listbox.insert("end", f"  [{role:<8}]  {p.name}")
        if self.card.badge:
            self.card.badge.update_badge(
                f"{len(self._tpl_paths)} READY" if self._tpl_paths else "OPTIONAL / NONE",
                "green" if self._tpl_paths else "yellow",
            )
        if self._tpl_paths and self.preview._current_path is None:
            self.preview.load_image(self._tpl_paths[0], f"[{self._classify(self._tpl_paths[0])}] {self._tpl_paths[0].name}")
        elif not self._tpl_paths:
            self.preview.set_empty_message(
                "No blank templates added yet.\n\nUpload your own blank notebook photos OR click 'Generate Digital Ruled Paper'."
            )
