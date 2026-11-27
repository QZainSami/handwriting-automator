"""
Step 1 View: Collect Handwriting & Train Your Model
- Guides user to photograph A-Z, a-z, 0-9, symbols & alternate styles on the calibration sheet
- Extracts glyphs cleanly into data/user_glyphs/ with live preview
- Asks user for PDFs / photos with their writings (data/raw_assignments/)
- Supports Option B PaddleOCR+TrOCR dataset prep & DiffusionPen fine-tuning + specimen PDF
"""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from gui.backend import AppBackend, EnvStatus
from gui.theme import Dracula, FONTS
from gui.widgets import (
    DraculaBadge,
    DraculaButton,
    DraculaCard,
    DraculaEntry,
    DraculaToggle,
    ImagePreviewPane,
    ScrollableFrame,
    open_path_in_os,
)


class CollectHandwritingView(ScrollableFrame):
    """Unified collection & calibration workspace for Option A glyphs and Option B writing PDFs."""

    def __init__(self, master, backend: AppBackend, app_ctrl):
        super().__init__(master, bg=Dracula.BACKGROUND)
        self.backend = backend
        self.app = app_ctrl

        # Option A vars
        self.sheet_photo_var = tk.StringVar(value=self._find_default_sheet_photo())
        self.ink_mode_var = tk.StringVar(value="original")

        # Option B dataset prep vars
        self.writer_id_var = tk.StringVar(value="writer_0")
        self.block_size_var = tk.StringVar(value="25")
        self.c_val_var = tk.StringVar(value="12")
        self.padding_var = tk.StringVar(value="4")
        self.min_len_var = tk.StringVar(value="2")
        self.max_len_var = tk.StringVar(value="15")
        self.prep_device_var = tk.StringVar(value="cuda")
        self.prep_clean_var = tk.BooleanVar(value=False)
        self.prep_demo_var = tk.BooleanVar(value=False)

        # Option B fine-tune vars
        self.ft_stage_var = tk.StringVar(value="all")
        self.style_epochs_var = tk.StringVar(value="25")
        self.style_batch_var = tk.StringVar(value="32")
        self.diff_epochs_var = tk.StringVar(value="150")
        self.diff_batch_var = tk.StringVar(value="16")
        self.ft_device_var = tk.StringVar(value="cuda:0")
        self.ft_save_var = tk.StringVar(value="finetuned_diffusionpen")

        self._raw_paths: list[Path] = []
        self._build_ui()

    def _find_default_sheet_photo(self) -> str:
        raw = self.backend.workspace / "data" / "raw_assignments"
        for name in ("glyph_sheet.jpg", "glyph_sheet.png", "calibration_sheet.jpg", "calibration_sheet.png"):
            p = raw / name
            if p.exists():
                return str(p)
        return ""

    def _build_ui(self):
        wrap = tk.Frame(self.inner, bg=Dracula.BACKGROUND, padx=24, pady=20)
        wrap.pack(fill="both", expand=True)

        # Top Title Row
        hdr = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        hdr.pack(fill="x", pady=(0, 12))
        tk.Label(hdr, text="Step 1: Your Handwriting Samples & Training", fg=Dracula.FOREGROUND, bg=Dracula.BACKGROUND, font=FONTS["h1"]).pack(side="left")
        DraculaButton(hdr, text="Next: Blank Templates (Optional) ->", variant="primary", command=lambda: self.app.show_view("templates")).pack(side="right")

        # Important Visual Checklist Banner
        tip = tk.Frame(
            wrap,
            bg=Dracula.SIDEBAR,
            highlightbackground=Dracula.YELLOW,
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        tip.pack(fill="x", pady=(0, 16))
        tk.Label(tip, text="WHAT TO PHOTOGRAPH OR UPLOAD", fg=Dracula.YELLOW, bg=Dracula.SIDEBAR, font=FONTS["h3"]).pack(anchor="w")
        tk.Label(
            tip,
            text=(
                "1. Character Calibration Photo (Option A — Required for Notebook Renderer): Print or draw cleanly on paper and take "
                "1 overhead photo containing A to Z, a to z, 0 to 9, punctuation (+ - = / . , ! ? : ; \" '), and optional alternate letter styles "
                "inside the boxes with all 4 black corner squares visible.\n"
                "2. PDFs / Photos of Your Writings (Optional / Option B): Add 1+ PDFs or 5-10 photos of your handwritten pages (~250-500 words) "
                "below if you want to prepare a word dataset or fine-tune DiffusionPen."
            ),
            fg=Dracula.FOREGROUND,
            bg=Dracula.SIDEBAR,
            font=FONTS["body"],
            justify="left",
            wraplength=900,
        ).pack(fill="x", pady=(4, 0))

        # Two-column layout for Option A Calibration + Glyph Preview
        top_split = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        top_split.pack(fill="x", pady=(0, 16))
        top_split.columnconfigure(0, weight=5)
        top_split.columnconfigure(1, weight=4)

        # Left: Option A Calibration & Specimen Sheet
        self.cal_card = DraculaCard(
            top_split,
            title="Option A: A-Z, a-z, 0-9 & Symbols Calibration",
            subtitle="Generate the 100-box A4 calibration sheet, fill it with your normal ballpoint pen, then extract your glyphs from 1 photo.",
            accent=Dracula.CYAN,
            badge_text="CHECKING",
        )
        self.cal_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        self.glyph_summary_lbl = tk.Label(
            self.cal_card,
            text="Glyphs extracted: 0",
            fg=Dracula.CYAN,
            bg=Dracula.SIDEBAR,
            font=FONTS["mono"],
            padx=10,
            pady=6,
            anchor="w",
        )
        self.glyph_summary_lbl.pack(fill="x", pady=(0, 10))

        sheet_row = tk.Frame(self.cal_card, bg=Dracula.SURFACE)
        sheet_row.pack(fill="x", pady=(0, 10))
        DraculaButton(
            sheet_row,
            text="1. Create 100-Box Calibration PDF",
            variant="cyan",
            command=self._create_calibration_sheet,
        ).pack(side="left", padx=(0, 8))
        DraculaButton(
            sheet_row,
            text="Open Sheet PDF",
            variant="outline_cyan",
            command=lambda: self._open_or_warn(self.backend.workspace / "output_pages" / "Handwriting_Calibration_Sheet.pdf"),
        ).pack(side="left")

        photo_lbl = tk.Label(
            self.cal_card,
            text="2. Filled Calibration Sheet Photo (.jpg / .png with A-Z, a-z, 0-9 & 4 corner squares):",
            fg=Dracula.FOREGROUND,
            bg=Dracula.SURFACE,
            font=FONTS["small"],
            anchor="w",
        )
        photo_lbl.pack(fill="x", pady=(2, 4))

        p_pick = tk.Frame(self.cal_card, bg=Dracula.SURFACE)
        p_pick.pack(fill="x", pady=(0, 10))
        self.sheet_entry = DraculaEntry(p_pick, textvariable=self.sheet_photo_var)
        self.sheet_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        DraculaButton(p_pick, text="Browse Photo...", variant="secondary", command=self._browse_sheet_photo).pack(side="left")

        ink_row = tk.Frame(self.cal_card, bg=Dracula.SURFACE)
        ink_row.pack(fill="x", pady=(0, 10))
        tk.Label(ink_row, text="Ink Mode:", fg=Dracula.FOREGROUND, bg=Dracula.SURFACE, font=FONTS["h3"]).pack(side="left", padx=(0, 8))
        for val, lbl_txt in [("original", "Original Pen"), ("blue", "Blue Ballpoint"), ("black", "Black Ink")]:
            tk.Radiobutton(
                ink_row,
                text=lbl_txt,
                variable=self.ink_mode_var,
                value=val,
                fg=Dracula.FOREGROUND,
                bg=Dracula.SURFACE,
                activebackground=Dracula.SURFACE,
                selectcolor=Dracula.SIDEBAR,
                font=FONTS["small"],
            ).pack(side="left", padx=(0, 8))

        act_row = tk.Frame(self.cal_card, bg=Dracula.SURFACE)
        act_row.pack(fill="x", pady=(0, 6))
        DraculaButton(act_row, text="3. Extract Glyphs Into Bank", variant="success", command=self._extract_glyphs).pack(side="left", padx=(0, 8))
        DraculaButton(
            act_row,
            text="Preview Extracted Grid",
            variant="outline_cyan",
            command=self._show_extracted_preview,
        ).pack(side="left")

        act_row2 = tk.Frame(self.cal_card, bg=Dracula.SURFACE)
        act_row2.pack(fill="x", pady=(0, 4))
        DraculaButton(
            act_row2,
            text="Optional: Generate 2-Page DSA Copy Reference PDF",
            variant="outline_purple",
            command=self._generate_specimen_pdf,
        ).pack(side="left")

        # Right: Image Preview
        self.glyph_preview = ImagePreviewPane(top_split, title="Glyph / Calibration Photo Preview", height=340)
        self.glyph_preview.grid(row=0, column=1, sticky="nsew")

        # Section 2: User Writing PDFs & Photos (raw_assignments) + Option B Trainer
        self.raw_card = DraculaCard(
            wrap,
            title="Your Writing PDFs & Handwritten Assignment Photos (data/raw_assignments/)",
            subtitle="Drop or select PDFs/photos of your handwritten assignments here. Used directly by Option B dataset extraction and stored safely (.gitignore protected).",
            accent=Dracula.ORANGE,
            badge_text="0 FILES",
        )
        self.raw_card.pack(fill="x", pady=(0, 16))

        raw_top = tk.Frame(self.raw_card, bg=Dracula.SURFACE)
        raw_top.pack(fill="x", pady=(0, 10))

        DraculaButton(raw_top, text="Add Writing PDFs / Photos...", variant="orange", command=self._add_raw_writings).pack(side="left", padx=(0, 8))
        DraculaButton(raw_top, text="Remove Selected", variant="secondary", command=self._remove_selected_raw).pack(side="left", padx=(0, 8))
        DraculaButton(raw_top, text="Open raw_assignments Folder", variant="outline_cyan", command=lambda: open_path_in_os(self.backend.workspace / "data" / "raw_assignments")).pack(side="left")

        list_wrap = tk.Frame(self.raw_card, bg=Dracula.SIDEBAR, highlightbackground=Dracula.BORDER, highlightthickness=1)
        list_wrap.pack(fill="x", pady=(0, 12))
        self.raw_listbox = tk.Listbox(
            list_wrap,
            height=5,
            bg=Dracula.SIDEBAR,
            fg=Dracula.FOREGROUND,
            selectbackground=Dracula.CURRENT_LINE,
            selectforeground=Dracula.CYAN,
            font=FONTS["mono"],
            relief="flat",
            bd=6,
            highlightthickness=0,
        )
        self.raw_listbox.pack(fill="x", expand=True)

        # Option B Pipeline Controls (Dataset Prep + DiffusionPen Fine-Tune + Sample Test)
        self.optb_notice = tk.Label(
            self.raw_card,
            text="",
            fg=Dracula.ORANGE,
            bg=Dracula.SIDEBAR,
            font=FONTS["small"],
            padx=10,
            pady=6,
            anchor="w",
        )
        self.optb_notice.pack(fill="x", pady=(0, 10))

        b_cols = tk.Frame(self.raw_card, bg=Dracula.SURFACE)
        b_cols.pack(fill="x")
        b_cols.columnconfigure(0, weight=1, uniform="ob")
        b_cols.columnconfigure(1, weight=1, uniform="ob")

        # Col 0: 1_prepare_dataset.py
        prep_box = tk.Frame(b_cols, bg=Dracula.SIDEBAR, highlightbackground=Dracula.BORDER, highlightthickness=1, padx=12, pady=10)
        prep_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(prep_box, text="Option B — Step A: Crop & Auto-Transcribe Words (1_prepare_dataset.py)", fg=Dracula.CYAN, bg=Dracula.SIDEBAR, font=FONTS["h3"]).pack(anchor="w", pady=(0, 6))

        f1 = tk.Frame(prep_box, bg=Dracula.SIDEBAR)
        f1.pack(fill="x")
        self._mini_field(f1, "Writer ID:", self.writer_id_var, 0, 0)
        self._mini_field(f1, "Device:", self.prep_device_var, 0, 2)
        self._mini_field(f1, "Block Size:", self.block_size_var, 1, 0)
        self._mini_field(f1, "Thresh C:", self.c_val_var, 1, 2)
        self._mini_field(f1, "Min Len:", self.min_len_var, 2, 0)
        self._mini_field(f1, "Max Len:", self.max_len_var, 2, 2)

        DraculaToggle(prep_box, "Clean existing processed_dataset first (--clean)", self.prep_clean_var, bg=Dracula.SIDEBAR).pack(fill="x", pady=(4, 0))
        DraculaToggle(prep_box, "Generate synthetic demo assignment if empty (--demo)", self.prep_demo_var, bg=Dracula.SIDEBAR).pack(fill="x", pady=(0, 8))

        DraculaButton(prep_box, text="Run Dataset Preparation & TrOCR", variant="primary", command=self._run_prepare_dataset).pack(anchor="w")

        # Col 1: 2_finetune_model.py
        ft_box = tk.Frame(b_cols, bg=Dracula.SIDEBAR, highlightbackground=Dracula.BORDER, highlightthickness=1, padx=12, pady=10)
        ft_box.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        tk.Label(ft_box, text="Option B — Step B: Fine-Tune DiffusionPen (2_finetune_model.py)", fg=Dracula.PINK, bg=Dracula.SIDEBAR, font=FONTS["h3"]).pack(anchor="w", pady=(0, 6))

        f2 = tk.Frame(ft_box, bg=Dracula.SIDEBAR)
        f2.pack(fill="x")
        tk.Label(f2, text="Stage:", fg=Dracula.FOREGROUND, bg=Dracula.SIDEBAR, font=FONTS["small"]).grid(row=0, column=0, sticky="w", pady=3, padx=(0, 6))
        stage_cb = ttk.Combobox(f2, textvariable=self.ft_stage_var, values=["all", "style_only", "diffusion_only"], state="readonly", width=15, style="Dracula.TCombobox")
        stage_cb.grid(row=0, column=1, sticky="w", pady=3, padx=(0, 12))
        self._mini_field(f2, "Device:", self.ft_device_var, 0, 2)
        self._mini_field(f2, "Style Epochs:", self.style_epochs_var, 1, 0)
        self._mini_field(f2, "Style Batch:", self.style_batch_var, 1, 2)
        self._mini_field(f2, "UNet Epochs:", self.diff_epochs_var, 2, 0)
        self._mini_field(f2, "UNet Batch:", self.diff_batch_var, 2, 2)
        self._mini_field(f2, "Save Folder:", self.ft_save_var, 3, 0)

        ft_btns = tk.Frame(ft_box, bg=Dracula.SIDEBAR)
        ft_btns.pack(fill="x", pady=(10, 0))
        DraculaButton(ft_btns, text="Start DiffusionPen Training", variant="orange", command=self._run_finetune).pack(side="left", padx=(0, 8))
        DraculaButton(ft_btns, text="Go to Option B Downloader", variant="outline_cyan", command=lambda: self.app.show_view("settings")).pack(side="left")

    def _mini_field(self, parent, label: str, var: tk.StringVar, row: int, col: int):
        tk.Label(parent, text=label, fg=Dracula.FOREGROUND, bg=Dracula.SIDEBAR, font=FONTS["small"]).grid(row=row, column=col, sticky="w", pady=3, padx=(0, 6))
        DraculaEntry(parent, textvariable=var, width=14, bd=4).grid(row=row, column=col + 1, sticky="w", pady=3, padx=(0, 12))

    def _create_calibration_sheet(self):
        out_pdf = self.backend.workspace / "output_pages" / "Handwriting_Calibration_Sheet.pdf"

        def done(rc):
            if rc == 0 and out_pdf.exists():
                self.app.append_log(f"[Info] Print {out_pdf}, fill A-Z / a-z / 0-9 / symbols & variants, and take a flat overhead photo.")
                open_path_in_os(out_pdf)
            self.app.refresh_all_views()

        self.app.run_background_task(
            "Create 100-Box Calibration Sheet",
            lambda log: self.backend.run_script("setup_glyphs.py", ["--create_sheet"], log),
            done,
        )

    def _browse_sheet_photo(self):
        path = filedialog.askopenfilename(
            title="Select Filled Calibration Sheet Photo (A-Z, a-z, 0-9)",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All Files", "*.*")],
        )
        if path:
            imported = self.backend.import_files_to([path], "data/raw_assignments")
            if imported:
                self.sheet_photo_var.set(str(imported[0]))
                self.glyph_preview.load_image(imported[0])
            self.app.refresh_all_views()

    def _extract_glyphs(self):
        photo = self.sheet_photo_var.get().strip()
        if not photo or not Path(photo).exists():
            messagebox.showwarning("Missing Photo", "Please browse and select your filled calibration sheet photo first.")
            return
        ink = self.ink_mode_var.get()

        def done(rc):
            self.app.refresh_all_views()
            if rc == 0:
                self._show_extracted_preview()

        self.app.run_background_task(
            "Extract Personal Glyphs",
            lambda log: self.backend.run_script("setup_glyphs.py", ["--extract", photo, "--ink", ink], log),
            done,
        )

    def _show_extracted_preview(self):
        preview = self.backend.workspace / "output_pages" / "extracted_glyphs_preview.png"
        if preview.exists():
            self.glyph_preview.load_image(preview, f"Extracted Glyphs Grid — {preview.name}")
        else:
            self.glyph_preview.set_empty_message("No extracted_glyphs_preview.png found yet.\nRun 'Extract Glyphs Into Bank' after uploading your calibration photo.")

    def _generate_specimen_pdf(self):
        out_pdf = self.backend.workspace / "output_pages" / "DSA_Handwriting_Specimen_Guide.pdf"

        def done(rc):
            if rc == 0 and out_pdf.exists():
                open_path_in_os(out_pdf)
            self.app.refresh_all_views()

        self.app.run_background_task(
            "Generate 2-Page DSA Copy Reference PDF",
            lambda log: self.backend.run_script("generate_specimen_pdf.py", [], log),
            done,
        )

    def _add_raw_writings(self):
        paths = filedialog.askopenfilenames(
            title="Select PDFs or Photos of Your Handwriting",
            filetypes=[
                ("Handwriting PDFs & Photos", "*.pdf *.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
                ("PDF Files", "*.pdf"),
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*"),
            ],
        )
        if paths:
            self.backend.import_files_to(list(paths), "data/raw_assignments")
            self.app.refresh_all_views()

    def _remove_selected_raw(self):
        sel = self.raw_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self._raw_paths):
            target = self._raw_paths[idx]
            if messagebox.askyesno("Remove File", f"Delete {target.name} from data/raw_assignments/?"):
                target.unlink(missing_ok=True)
                self.app.refresh_all_views()

    def _run_prepare_dataset(self):
        env = self.backend.probe_environment()
        if not env.option_b_packages_ready or not env.weight_trocr:
            if not messagebox.askyesno(
                "Option B Required",
                "Option B packages (PyTorch, PaddleOCR, TrOCR) or weights are not downloaded yet.\nWould you like to open Settings to download Option B now?",
            ):
                return
            self.app.show_view("settings")
            return

        args = [
            "--writer_id", self.writer_id_var.get().strip() or "writer_0",
            "--block_size", self.block_size_var.get().strip() or "25",
            "--c_val", self.c_val_var.get().strip() or "12",
            "--padding", self.padding_var.get().strip() or "4",
            "--min_len", self.min_len_var.get().strip() or "2",
            "--max_len", self.max_len_var.get().strip() or "15",
            "--device", self.prep_device_var.get().strip() or "cpu",
        ]
        if self.prep_clean_var.get():
            args.append("--clean")
        if self.prep_demo_var.get():
            args.append("--demo")

        self.app.run_background_task(
            "Option B: Prepare Word Dataset",
            lambda log: self.backend.run_script("1_prepare_dataset.py", args, log),
            lambda _rc: self.app.refresh_all_views(),
        )

    def _run_finetune(self):
        env = self.backend.probe_environment()
        if not env.option_b_ready:
            if not messagebox.askyesno(
                "Option B Weights Needed",
                "DiffusionPen weights & deep learning packages must be downloaded first.\nOpen Settings to download Option B?",
            ):
                return
            self.app.show_view("settings")
            return

        args = [
            "--stage", self.ft_stage_var.get().strip() or "all",
            "--style_epochs", self.style_epochs_var.get().strip() or "25",
            "--style_batch_size", self.style_batch_var.get().strip() or "32",
            "--diffusion_epochs", self.diff_epochs_var.get().strip() or "150",
            "--batch_size", self.diff_batch_var.get().strip() or "16",
            "--device", self.ft_device_var.get().strip() or "cuda:0",
            "--save_path", self.ft_save_var.get().strip() or "finetuned_diffusionpen",
        ]
        self.app.run_background_task(
            "Option B: Fine-Tune DiffusionPen",
            lambda log: self.backend.run_script("2_finetune_model.py", args, log),
            lambda _rc: self.app.refresh_all_views(),
        )

    def _open_or_warn(self, p: Path):
        if p.exists():
            open_path_in_os(p)
        else:
            messagebox.showinfo("Not Generated Yet", f"File not generated yet:\n{p}\n\nClick Create first.")

    def refresh_status(self, env: EnvStatus):
        gc = env.glyph_counts
        self.glyph_summary_lbl.configure(
            text=f"Glyphs: {env.total_glyphs}  |  A-Z: {gc.get('upper', 0)}  |  a-z/var: {gc.get('lower', 0)}  |  0-9: {gc.get('digits', 0)}  |  Sym: {gc.get('symbols', 0)}"
        )
        if self.cal_card.badge:
            if env.total_glyphs >= 50:
                self.cal_card.badge.update_badge(f"READY ({env.total_glyphs} GLYPHS)", "green")
            elif env.total_glyphs > 0:
                self.cal_card.badge.update_badge(f"PARTIAL ({env.total_glyphs})", "yellow")
            else:
                self.cal_card.badge.update_badge("NEEDS CALIBRATION", "orange")

        if not self.sheet_photo_var.get():
            default_p = self._find_default_sheet_photo()
            if default_p:
                self.sheet_photo_var.set(default_p)

        # Show glyph preview if exists and preview empty
        preview_p = self.backend.workspace / "output_pages" / "extracted_glyphs_preview.png"
        if self.glyph_preview._current_path is None:
            if preview_p.exists():
                self.glyph_preview.load_image(preview_p, f"Extracted Glyphs Grid — {preview_p.name}")
            elif self.sheet_photo_var.get() and Path(self.sheet_photo_var.get()).exists():
                self.glyph_preview.load_image(Path(self.sheet_photo_var.get()))

        # Update raw_assignments list
        self._raw_paths = self.backend.list_raw_assignment_files()
        self.raw_listbox.delete(0, "end")
        for p in self._raw_paths:
            size_mb = p.stat().st_size / (1024 * 1024)
            self.raw_listbox.insert("end", f"  {p.name:<40} ({size_mb:.2f} MB)")
        if self.raw_card.badge:
            self.raw_card.badge.update_badge(f"{len(self._raw_paths)} FILE(S)", "green" if self._raw_paths else "comment")

        if not env.has_nvidia_gpu:
            self.prep_device_var.set("cpu")
            self.ft_device_var.set("cpu")

        if env.option_b_ready:
            self.optb_notice.configure(
                text=f"Option B Ready  |  Processed Words: {env.processed_words_count}  |  Fine-Tuned UNet Checkpoint: {'Saved' if env.finetuned_ckpt_ready else 'Not trained yet'}",
                fg=Dracula.GREEN,
            )
        else:
            self.optb_notice.configure(
                text="Option B packages/weights are not completely downloaded yet. You can still add writing PDFs here and download Option B anytime in Settings.",
                fg=Dracula.ORANGE,
            )
