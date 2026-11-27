"""
Step 3 View: Assignment Renderer Studio
- Pick or compose (.docx, .pdf, .txt, .md) documents to handwrite
- Exposes every CLI flag of 3_render_on_template.py with Dracula toggles & inputs
- Built-in multi-page output PNG pager + quick PDF opener
"""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from gui.backend import AppBackend, EnvStatus
from gui.theme import Dracula, FONTS
from gui.widgets import (
    DraculaButton,
    DraculaCard,
    DraculaEntry,
    DraculaToggle,
    ImagePreviewPane,
    ScrollableFrame,
    open_path_in_os,
)


SAMPLE_DSA_NOTE = """Data Structures & Algorithms - Quick Notes

1. Binary Search Tree Insertion
[TREE: [50, [30, [20, None, None], [40, None, None]], [70, [60, None, None], [85, None, None]]]]

2. Directed Weighted Graph
[GRAPH: A -> B (4), A -> C (2), B -> D (5), C -> D (1), C -> E (8)]

3. Time & Space Complexity Table
| Algorithm | Best Case | Average Case | Space |
| :--- | :--- | :--- | :--- |
| Merge Sort | O(n log n) | O(n log n) | O(n) |
| Quick Sort | O(n log n) | O(n log n) | O(log n) |
| BST Search | O(log n) | O(log n) | O(h) |
"""


class RenderStudioView(ScrollableFrame):
    """Main handwritten assignment generation workspace and multi-page output viewer."""

    def __init__(self, master, backend: AppBackend, app_ctrl):
        super().__init__(master, bg=Dracula.BACKGROUND)
        self.backend = backend
        self.app = app_ctrl

        cfg = self.backend.config
        self.input_doc_var = tk.StringVar(value="")
        self.output_name_var = tk.StringVar(value="final_handwritten.pdf")
        self.r_style_var = tk.StringVar(value=cfg.get("last_r_style", "mix"))
        self.date_var = tk.StringVar(value=cfg.get("last_date", ""))
        self.cover_tpl_var = tk.StringVar(value="Auto-detect (*cover*)")
        self.start_line_var = tk.StringVar(value="")

        self.clean_printed_date_var = tk.BooleanVar(value=bool(cfg.get("last_clean_printed_date", False)))
        self.page_numbers_var = tk.BooleanVar(value=bool(cfg.get("last_page_numbers", False)))
        self.optics_var = tk.BooleanVar(value=bool(cfg.get("last_optics", True)))
        self.fatigue_var = tk.BooleanVar(value=bool(cfg.get("last_fatigue", True)))
        self.correction_var = tk.BooleanVar(value=bool(cfg.get("last_correction", True)))

        self._rendered_pages: list[Path] = []
        self._page_idx = 0
        self._last_output_pdf: Path | None = None
        self._doc_paths: list[Path] = []

        self._build_ui()

    def _build_ui(self):
        wrap = tk.Frame(self.inner, bg=Dracula.BACKGROUND, padx=24, pady=20)
        wrap.pack(fill="both", expand=True)

        hdr = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        hdr.pack(fill="x", pady=(0, 12))
        tk.Label(hdr, text="Step 3: Write Assignment & Render PDF", fg=Dracula.FOREGROUND, bg=Dracula.BACKGROUND, font=FONTS["h1"]).pack(side="left")
        DraculaButton(hdr, text="Open DSA Diagram Studio ->", variant="outline_purple", command=lambda: self.app.show_view("diagrams")).pack(side="right")

        split = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        split.pack(fill="both", expand=True)
        split.columnconfigure(0, weight=5)
        split.columnconfigure(1, weight=6)

        # Left column: Input + Options + CTA
        left_col = tk.Frame(split, bg=Dracula.BACKGROUND)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        # Input Document Card
        self.doc_card = DraculaCard(
            left_col,
            title="1. Input Document (.docx, .pdf, .txt, .md)",
            subtitle="Pick any assignment file from disk or input_pdfs/, or compose a Markdown note with inline trees, graphs & tables.",
            accent=Dracula.CYAN,
            badge_text="0 DOCS",
        )
        self.doc_card.pack(fill="x", pady=(0, 12))

        doc_pick = tk.Frame(self.doc_card, bg=Dracula.SURFACE)
        doc_pick.pack(fill="x", pady=(0, 8))
        self.doc_combo = ttk.Combobox(
            doc_pick,
            textvariable=self.input_doc_var,
            values=[],
            style="Dracula.TCombobox",
            font=FONTS["body"],
        )
        self.doc_combo.pack(side="left", fill="x", expand=True, padx=(0, 8))
        DraculaButton(doc_pick, text="Browse Doc...", variant="cyan", command=self._browse_doc).pack(side="left")

        doc_btns = tk.Frame(self.doc_card, bg=Dracula.SURFACE)
        doc_btns.pack(fill="x")
        DraculaButton(doc_btns, text="Write Quick Note / DSA Markdown", variant="secondary", command=self._open_note_composer).pack(side="left", padx=(0, 8))
        DraculaButton(doc_btns, text="Open input_pdfs", variant="outline_cyan", command=lambda: open_path_in_os(self.backend.workspace / "input_pdfs")).pack(side="left")

        # Renderer Options Card
        opt_card = DraculaCard(
            left_col,
            title="2. Handwriting Realism & Page Options",
            accent=Dracula.PURPLE,
        )
        opt_card.pack(fill="x", pady=(0, 12))

        grid = tk.Frame(opt_card, bg=Dracula.SURFACE)
        grid.pack(fill="x", pady=(0, 8))
        grid.columnconfigure(1, weight=1)

        self._form_row(grid, 0, "Output PDF Name:", DraculaEntry(grid, textvariable=self.output_name_var))

        r_box = ttk.Combobox(grid, textvariable=self.r_style_var, values=["mix", "print", "hook", "cursive"], state="readonly", style="Dracula.TCombobox")
        self._form_row(grid, 1, "Lowercase 'r' Style:", r_box)

        date_entry = DraculaEntry(grid, textvariable=self.date_var)
        self._form_row(grid, 2, "Handwritten Date (blank=omit):", date_entry)

        cov_row = tk.Frame(grid, bg=Dracula.SURFACE)
        cov_entry = DraculaEntry(cov_row, textvariable=self.cover_tpl_var)
        cov_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        DraculaButton(cov_row, text="Browse", variant="secondary", padx=8, pady=4, font=FONTS["small"], command=self._browse_cover).pack(side="left")
        self._form_row(grid, 3, "Cover Page (Page 1):", cov_row)

        start_entry = DraculaEntry(grid, textvariable=self.start_line_var)
        self._form_row(grid, 4, "Start Line P1 (blank=auto):", start_entry)

        tk.Frame(opt_card, bg=Dracula.BORDER, height=1).pack(fill="x", pady=8)

        DraculaToggle(opt_card, "Erase Printed 'Date ____' Label (--clean_printed_date)", self.clean_printed_date_var, bg=Dracula.SURFACE).pack(fill="x")
        DraculaToggle(opt_card, "Add Corner Page Numbers (Page 1, Page 2...)", self.page_numbers_var, bg=Dracula.SURFACE).pack(fill="x")
        DraculaToggle(opt_card, "Mobile Optics (Lens Vignette + Spiral Shadow)", self.optics_var, bg=Dracula.SURFACE).pack(fill="x")
        DraculaToggle(opt_card, "Progressive Hand Fatigue (Slant & Spacing Drift)", self.fatigue_var, bg=Dracula.SURFACE).pack(fill="x")
        DraculaToggle(opt_card, "Authentic Human Typo Slip & Strike-Through", self.correction_var, bg=Dracula.SURFACE).pack(fill="x")

        # Main Render CTA
        cta_row = tk.Frame(left_col, bg=Dracula.BACKGROUND)
        cta_row.pack(fill="x", pady=(4, 0))
        DraculaButton(
            cta_row,
            text="Generate Handwritten Assignment PDF",
            variant="success",
            pady=12,
            command=self._start_render,
        ).pack(fill="x")

        # Right column: Output Page Viewer
        right_col = tk.Frame(split, bg=Dracula.BACKGROUND)
        right_col.grid(row=0, column=1, sticky="nsew")

        nav_bar = tk.Frame(right_col, bg=Dracula.SURFACE, highlightbackground=Dracula.BORDER, highlightthickness=1, padx=10, pady=8)
        nav_bar.pack(fill="x", pady=(0, 8))

        DraculaButton(nav_bar, text="< Prev", variant="secondary", padx=8, pady=4, font=FONTS["small"], command=lambda: self._step_page(-1)).pack(side="left")
        self.page_lbl = tk.Label(nav_bar, text="No pages yet", fg=Dracula.CYAN, bg=Dracula.SURFACE, font=FONTS["h3"], padx=10)
        self.page_lbl.pack(side="left")
        DraculaButton(nav_bar, text="Next >", variant="secondary", padx=8, pady=4, font=FONTS["small"], command=lambda: self._step_page(1)).pack(side="left")

        DraculaButton(nav_bar, text="Output Folder", variant="outline_cyan", padx=8, pady=4, font=FONTS["small"], command=lambda: open_path_in_os(self.backend.workspace / "output_pages")).pack(side="right", padx=(6, 0))
        DraculaButton(nav_bar, text="Open PDF", variant="primary", padx=10, pady=4, font=FONTS["small"], command=self._open_compiled_pdf).pack(side="right")

        self.page_preview = ImagePreviewPane(right_col, title="Page Preview", height=540)
        self.page_preview.pack(fill="both", expand=True)

    def _form_row(self, grid: tk.Frame, row: int, label: str, widget: tk.Widget):
        tk.Label(grid, text=label, fg=Dracula.FOREGROUND, bg=Dracula.SURFACE, font=FONTS["small"], anchor="w").grid(row=row, column=0, sticky="w", pady=4, padx=(0, 10))
        widget.grid(row=row, column=1, sticky="ew", pady=4)

    def _browse_doc(self):
        path = filedialog.askopenfilename(
            title="Select Assignment or Notes Document",
            filetypes=[("Supported Documents", "*.docx *.pdf *.txt *.md"), ("All Files", "*.*")],
        )
        if path:
            imported = self.backend.import_files_to([path], "input_pdfs")
            if imported:
                chosen = imported[0]
                self.input_doc_var.set(str(chosen))
                self.output_name_var.set(f"{chosen.stem}_handwritten.pdf")
            self.app.refresh_all_views()

    def _browse_cover(self):
        path = filedialog.askopenfilename(
            title="Select Pre-Written Page 1 Cover Photo",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")],
        )
        if path:
            self.cover_tpl_var.set(path)

    def _open_note_composer(self):
        win = tk.Toplevel(self)
        win.title("Quick Note & DSA Markdown Composer")
        win.geometry("760x560")
        win.configure(bg=Dracula.BACKGROUND)

        top = tk.Frame(win, bg=Dracula.SIDEBAR, padx=14, pady=10)
        top.pack(fill="x")
        tk.Label(top, text="Filename (.md / .txt):", fg=Dracula.CYAN, bg=Dracula.SIDEBAR, font=FONTS["h3"]).pack(side="left", padx=(0, 8))
        fname_var = tk.StringVar(value="dsa_quick_notes.md")
        DraculaEntry(top, textvariable=fname_var, width=28, bd=4).pack(side="left", padx=(0, 12))

        tk.Label(
            win,
            text="Tip: Use [TREE: ...], [GRAPH: ...], [ARRAY: ...] or Markdown | Pipe | Tables | inline anywhere in your note.",
            fg=Dracula.YELLOW,
            bg=Dracula.BACKGROUND,
            font=FONTS["small"],
            anchor="w",
            padx=14,
        ).pack(fill="x", pady=(8, 4))

        txt = tk.Text(
            win,
            bg=Dracula.SIDEBAR,
            fg=Dracula.FOREGROUND,
            insertbackground=Dracula.CYAN,
            selectbackground=Dracula.CURRENT_LINE,
            font=FONTS["mono"],
            relief="flat",
            padx=12,
            pady=10,
            wrap="word",
        )
        txt.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        txt.insert("1.0", SAMPLE_DSA_NOTE)

        bot = tk.Frame(win, bg=Dracula.BACKGROUND, padx=14, pady=10)
        bot.pack(fill="x")

        def save_and_select():
            name = fname_var.get().strip() or "quick_note.md"
            if "." not in name:
                name += ".md"
            out_file = self.backend.workspace / "input_pdfs" / name
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(txt.get("1.0", "end-1c"), encoding="utf-8")
            self.input_doc_var.set(str(out_file))
            self.output_name_var.set(f"{out_file.stem}_handwritten.pdf")
            self.app.append_log(f"[Composer] Saved note to {out_file}")
            self.app.refresh_all_views()
            win.destroy()

        DraculaButton(bot, text="Save to input_pdfs & Select", variant="success", command=save_and_select).pack(side="right")
        DraculaButton(bot, text="Cancel", variant="secondary", command=win.destroy).pack(side="right", padx=(0, 8))

    def _start_render(self):
        env = self.backend.probe_environment()
        if not env.option_a_ready:
            if messagebox.askyesno("Packages Needed", "Option A rendering dependencies aren't installed yet.\nOpen Setup/Settings to download them?"):
                self.app.show_view("setup")
            return

        if env.total_glyphs == 0:
            if messagebox.askyesno(
                "No Handwriting Glyphs Yet",
                "Your personal glyph bank (data/user_glyphs/) is empty!\n\nGo to Step 1 to generate & extract your A-Z, a-z, 0-9 calibration sheet first?",
            ):
                self.app.show_view("collect")
            return

        if env.templates_count == 0:
            if messagebox.askyesno(
                "No Blank Templates Found",
                "data/blank_templates/ is empty.\nWould you like to auto-generate clean digital ruled paper (Left + Right) now?",
            ):
                self.backend.generate_clean_ruled_templates()
                self.app.refresh_all_views()
            else:
                self.app.show_view("templates")
                return

        doc_val = self.input_doc_var.get().strip()
        out_name = self.output_name_var.get().strip() or "final_handwritten.pdf"
        if not out_name.lower().endswith(".pdf"):
            out_name += ".pdf"
        out_rel = out_name if ("/" in out_name or "\\" in out_name) else f"output_pages/{out_name}"
        out_path = Path(out_rel)
        if not out_path.is_absolute():
            out_path = (self.backend.workspace / out_rel).resolve()

        args = ["--output", str(out_path), "--r_style", self.r_style_var.get() or "mix"]
        if doc_val:
            args.extend(["--pdf", doc_val])

        date_s = self.date_var.get().strip()
        if date_s:
            args.extend(["--date", date_s])

        cov_s = self.cover_tpl_var.get().strip()
        if cov_s and not cov_s.startswith("Auto-detect") and cov_s.lower() != "none":
            args.extend(["--cover_template", cov_s])

        sl_s = self.start_line_var.get().strip()
        if sl_s:
            args.extend(["--start_line_p1", sl_s])

        if self.clean_printed_date_var.get():
            args.append("--clean_printed_date")
        if self.page_numbers_var.get():
            args.append("--page_numbers")
        if not self.optics_var.get():
            args.append("--no_optics")
        if not self.fatigue_var.get():
            args.append("--no_fatigue")
        if not self.correction_var.get():
            args.append("--no_correction")

        # Save user preferences
        self.backend.config.update({
            "last_r_style": self.r_style_var.get(),
            "last_date": date_s,
            "last_clean_printed_date": self.clean_printed_date_var.get(),
            "last_page_numbers": self.page_numbers_var.get(),
            "last_optics": self.optics_var.get(),
            "last_fatigue": self.fatigue_var.get(),
            "last_correction": self.correction_var.get(),
        })
        self.backend.save_config()

        def done(rc):
            self.app.refresh_all_views()
            if rc == 0:
                self._last_output_pdf = out_path
                self._load_rendered_pages_for(out_path)

        self.app.run_background_task(
            "Render Handwritten Pages",
            lambda log: self.backend.run_script("3_render_on_template.py", args, log),
            done,
        )

    def _load_rendered_pages_for(self, pdf_path: Path):
        stem = pdf_path.stem
        out_dir = pdf_path.parent
        prefix = "page_" if stem == "final_handwritten" else f"{stem}_page_"
        pages = sorted(out_dir.glob(f"{prefix}*.png"))
        if pages:
            self._rendered_pages = pages
            self._page_idx = 0
            self._show_page()

    def _step_page(self, delta: int):
        if not self._rendered_pages:
            return
        self._page_idx = (self._page_idx + delta) % len(self._rendered_pages)
        self._show_page()

    def _show_page(self):
        if not self._rendered_pages:
            self.page_lbl.configure(text="No pages yet")
            self.page_preview.set_empty_message("Render a document to inspect every generated notebook page right here.")
            return
        p = self._rendered_pages[self._page_idx]
        self.page_lbl.configure(text=f"Page {self._page_idx + 1} / {len(self._rendered_pages)}")
        short_n = p.name if len(p.name) <= 24 else f"...{p.name[-21:]}"
        self.page_preview.load_image(p, f"{short_n}")

    def _open_compiled_pdf(self):
        target = self._last_output_pdf if (self._last_output_pdf and self._last_output_pdf.exists()) else None
        if target is None:
            pdfs = self.backend.list_output_pdfs()
            for pdf in pdfs:
                if "calibration" not in pdf.name.lower() and "specimen" not in pdf.name.lower():
                    target = pdf
                    break
            if target is None and pdfs:
                target = pdfs[0]
        if target and target.exists():
            open_path_in_os(target)
        else:
            messagebox.showinfo("No PDF Yet", "Render an assignment first to generate an output PDF.")

    def refresh_status(self, env: EnvStatus):
        docs = self.backend.list_input_documents()
        self._doc_paths = docs
        values = [str(p) for p in docs]
        self.doc_combo.configure(values=values)
        if docs and not self.input_doc_var.get().strip():
            self.input_doc_var.set(str(docs[0]))
            self.output_name_var.set(f"{docs[0].stem}_handwritten.pdf")
        if self.doc_card.badge:
            self.doc_card.badge.update_badge(f"{len(docs)} DOC(S)", "green" if docs else "comment")

        # Load existing output pages on startup if viewer empty
        if not self._rendered_pages:
            out_dir = self.backend.workspace / "output_pages"
            existing_pngs = sorted([p for p in out_dir.glob("*_page_*.png")], key=lambda p: p.stat().st_mtime, reverse=True)
            if not existing_pngs:
                existing_pngs = sorted([p for p in out_dir.glob("page_*.png")])
            if existing_pngs:
                newest_stem = existing_pngs[0].name.split("_page_")[0]
                grouped = sorted([p for p in out_dir.glob(f"{newest_stem}_page_*.png")]) if "_page_" in existing_pngs[0].name else existing_pngs
                self._rendered_pages = grouped
                self._page_idx = 0
                self._show_page()
