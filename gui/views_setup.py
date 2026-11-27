"""
Setup Wizard & Settings / Downloader views (Dracula Theme):
- First-run Option A vs Option B selection & dependency downloader
- Settings page allowing users to download the other option later at any time
"""

import shutil
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable, Optional

from gui.backend import AppBackend, EnvStatus
from gui.theme import Dracula, FONTS
from gui.widgets import (
    DraculaBadge,
    DraculaButton,
    DraculaCard,
    ScrollableFrame,
    open_path_in_os,
)


class WelcomeSetupView(ScrollableFrame):
    """Guided initial engine selector and one-click downloader for Option A / Option B."""

    def __init__(self, master, backend: AppBackend, app_ctrl):
        super().__init__(master, bg=Dracula.BACKGROUND)
        self.backend = backend
        self.app = app_ctrl
        self.selected_opt = tk.StringVar(value=self.backend.config.get("selected_option", "A").upper())
        if self.selected_opt.get() not in ("A", "B", "BOTH"):
            self.selected_opt.set("A")
        self.torch_variant = tk.StringVar(value=self.backend.config.get("pytorch_variant", "cuda124"))

        self._build_ui()

    def _build_ui(self):
        wrap = tk.Frame(self.inner, bg=Dracula.BACKGROUND, padx=26, pady=22)
        wrap.pack(fill="both", expand=True)

        # Hero Banner
        hero = tk.Frame(
            wrap,
            bg=Dracula.SIDEBAR,
            highlightbackground=Dracula.PURPLE,
            highlightthickness=1,
            padx=20,
            pady=18,
        )
        hero.pack(fill="x", pady=(0, 18))

        top_row = tk.Frame(hero, bg=Dracula.SIDEBAR)
        top_row.pack(fill="x")
        tk.Label(
            top_row,
            text="Welcome to Handwriting Automator",
            fg=Dracula.FOREGROUND,
            bg=Dracula.SIDEBAR,
            font=FONTS["hero"],
        ).pack(side="left")
        self.hw_badge = DraculaBadge(top_row, text="Detecting hardware...", tone="cyan")
        self.hw_badge.pack(side="right")

        tk.Label(
            hero,
            text=(
                "Choose how you want to set up your handwriting engine. The app will automatically prepare your local "
                "Python environment (.venv) and download only the libraries & AI models needed for your chosen option.\n"
                "You can always download the other option later in Settings."
            ),
            fg=Dracula.COMMENT,
            bg=Dracula.SIDEBAR,
            font=FONTS["body"],
            justify="left",
            wraplength=860,
        ).pack(fill="x", pady=(8, 0))

        # Option Cards Row
        cards_row = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        cards_row.pack(fill="x", pady=(0, 16))
        cards_row.columnconfigure(0, weight=1, uniform="opt")
        cards_row.columnconfigure(1, weight=1, uniform="opt")

        # --- Option A Card ---
        self.card_a = tk.Frame(
            cards_row,
            bg=Dracula.SURFACE,
            highlightbackground=Dracula.CYAN,
            highlightthickness=2,
            padx=18,
            pady=16,
            cursor="hand2",
        )
        self.card_a.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        a_hdr = tk.Frame(self.card_a, bg=Dracula.SURFACE)
        a_hdr.pack(fill="x", pady=(0, 8))
        tk.Label(a_hdr, text="Option A: Personal Glyph Engine", fg=Dracula.CYAN, bg=Dracula.SURFACE, font=FONTS["h2"]).pack(side="left")
        self.badge_a = DraculaBadge(a_hdr, text="RECOMMENDED", tone="green")
        self.badge_a.pack(side="right")

        lbl_a = tk.Label(
            self.card_a,
            text=(
                "• 1-page calibration photo (A-Z, a-z, 0-9 & symbols)\n"
                "• Fast CPU rendering (~seconds per notebook page)\n"
                "• Crisp ink + cursive bridges + paper Multiply blend\n"
                "• Full DSA Trees, Graphs, Tables & .docx support\n"
                "• Lightweight download (~180 MB, zero large AI weights)"
            ),
            fg=Dracula.FOREGROUND,
            bg=Dracula.SURFACE,
            font=FONTS["body"],
            justify="left",
            wraplength=390,
            anchor="w",
        )
        lbl_a.pack(fill="x", pady=(2, 10))
        self.card_a.bind("<Configure>", lambda e, l=lbl_a: l.configure(wraplength=max(240, e.width - 42)), add="+")

        self.radio_a = tk.Radiobutton(
            self.card_a,
            text="Select Option A (Fast, Lightweight)",
            variable=self.selected_opt,
            value="A",
            fg=Dracula.CYAN,
            bg=Dracula.SURFACE,
            activebackground=Dracula.SURFACE,
            activeforeground=Dracula.CYAN,
            selectcolor=Dracula.SIDEBAR,
            font=FONTS["h3"],
            cursor="hand2",
            command=self._refresh_card_borders,
        )
        self.radio_a.pack(anchor="w")

        # --- Option B Card ---
        self.card_b = tk.Frame(
            cards_row,
            bg=Dracula.SURFACE,
            highlightbackground=Dracula.BORDER,
            highlightthickness=1,
            padx=18,
            pady=16,
            cursor="hand2",
        )
        self.card_b.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        b_hdr = tk.Frame(self.card_b, bg=Dracula.SURFACE)
        b_hdr.pack(fill="x", pady=(0, 8))
        tk.Label(b_hdr, text="Option B: DiffusionPen AI (GPU)", fg=Dracula.ORANGE, bg=Dracula.SURFACE, font=FONTS["h2"]).pack(side="left")
        self.badge_b = DraculaBadge(b_hdr, text="DEEP LEARNING", tone="orange")
        self.badge_b.pack(side="right")

        lbl_b = tk.Label(
            self.card_b,
            text=(
                "• Uses 5-10 pages (~250-500 words) of handwriting PDFs/photos\n"
                "• Installs PyTorch + PaddleOCR + TrOCR + DiffusionPen\n"
                "• Auto-crops & transcribes scanned handwritten assignments\n"
                "• Fine-tunes Style Encoder + Diffusion UNet weights\n"
                "• ~4.5+ GB weights + PyTorch (NVIDIA GPU recommended)"
            ),
            fg=Dracula.FOREGROUND,
            bg=Dracula.SURFACE,
            font=FONTS["body"],
            justify="left",
            wraplength=390,
            anchor="w",
        )
        lbl_b.pack(fill="x", pady=(2, 10))
        self.card_b.bind("<Configure>", lambda e, l=lbl_b: l.configure(wraplength=max(240, e.width - 42)), add="+")

        self.radio_b = tk.Radiobutton(
            self.card_b,
            text="Select Option B (Neural Fine-Tuning)",
            variable=self.selected_opt,
            value="B",
            fg=Dracula.ORANGE,
            bg=Dracula.SURFACE,
            activebackground=Dracula.SURFACE,
            activeforeground=Dracula.ORANGE,
            selectcolor=Dracula.SIDEBAR,
            font=FONTS["h3"],
            cursor="hand2",
            command=self._refresh_card_borders,
        )
        self.radio_b.pack(anchor="w")

        for w in (self.card_a, a_hdr):
            w.bind("<Button-1>", lambda _e: self._choose("A"))
        for w in (self.card_b, b_hdr):
            w.bind("<Button-1>", lambda _e: self._choose("B"))

        # Option Both + CUDA Settings Card
        cfg_card = DraculaCard(
            wrap,
            title="Download Configuration & Both-Options Mode",
            subtitle="Want both engines ready right away, or choose CUDA GPU vs CPU PyTorch build for Option B?",
            accent=Dracula.PINK,
        )
        cfg_card.pack(fill="x", pady=(0, 16))

        opt_row = tk.Frame(cfg_card, bg=Dracula.SURFACE)
        opt_row.pack(fill="x", pady=(0, 8))

        self.radio_both = tk.Radiobutton(
            opt_row,
            text="Download BOTH Option A + Option B (Complete Suite)",
            variable=self.selected_opt,
            value="BOTH",
            fg=Dracula.PINK,
            bg=Dracula.SURFACE,
            activebackground=Dracula.SURFACE,
            activeforeground=Dracula.PINK,
            selectcolor=Dracula.SIDEBAR,
            font=FONTS["h3"],
            cursor="hand2",
            command=self._refresh_card_borders,
        )
        self.radio_both.pack(side="left")

        gpu_box = tk.Frame(cfg_card, bg=Dracula.SIDEBAR, padx=12, pady=10)
        gpu_box.pack(fill="x", pady=(4, 0))
        tk.Label(gpu_box, text="PyTorch Compute Backend (Option B):", fg=Dracula.CYAN, bg=Dracula.SIDEBAR, font=FONTS["h3"]).pack(side="left", padx=(0, 14))
        for val, txt in [("cuda124", "NVIDIA GPU (CUDA 12.4)"), ("cpu", "CPU Only")]:
            tk.Radiobutton(
                gpu_box,
                text=txt,
                variable=self.torch_variant,
                value=val,
                fg=Dracula.FOREGROUND,
                bg=Dracula.SIDEBAR,
                activebackground=Dracula.SIDEBAR,
                activeforeground=Dracula.CYAN,
                selectcolor=Dracula.CURRENT_LINE,
                font=FONTS["body"],
                cursor="hand2",
            ).pack(side="left", padx=(0, 16))

        # Primary Action Bar right beneath selection & options (visible above fold)
        act_bar = tk.Frame(
            wrap,
            bg=Dracula.SIDEBAR,
            highlightbackground=Dracula.BORDER,
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        act_bar.pack(fill="x", pady=(0, 14))

        self.install_btn = DraculaButton(
            act_bar,
            text="Download & Set Up Selected Option",
            variant="success",
            command=self._on_install_clicked,
        )
        self.install_btn.pack(side="left", padx=(0, 10))

        self.continue_btn = DraculaButton(
            act_bar,
            text="Skip / Continue to Step 1 ->",
            variant="primary",
            command=self._on_continue,
        )
        self.continue_btn.pack(side="left")

        self.status_lbl = tk.Label(act_bar, text="", fg=Dracula.CYAN, bg=Dracula.SIDEBAR, font=FONTS["small"])
        self.status_lbl.pack(side="right")

        # Next-Steps Roadmap Card
        guide_card = DraculaCard(
            wrap,
            title="How Your Workflow Proceeds After Setup",
            accent=Dracula.GREEN,
        )
        guide_card.pack(fill="x", pady=(0, 14))

        tk.Label(
            guide_card,
            text=(
                "1. Step 1 — Collect Handwriting: Write A-Z, a-z, 0-9 & symbols on a printable sheet (and take 1 photo), "
                "plus upload PDFs/photos with your handwriting.\n"
                "2. Step 2 — Blank Templates (Optional): Upload photos of your blank notebook pages (or generate digital ruled sheets in 1 click).\n"
                "3. Step 3 — Render Assignment: Pick your .docx / .pdf / .txt / .md assignment and turn it into handwritten pages.\n"
                "4. Step 4 — DSA Diagrams: Draw binary trees, graphs, tables & arrays in your own ink."
            ),
            fg=Dracula.YELLOW,
            bg=Dracula.SURFACE,
            font=FONTS["body"],
            justify="left",
            wraplength=840,
            anchor="w",
        ).pack(fill="x")

        self._refresh_card_borders()

    def _choose(self, opt: str):
        self.selected_opt.set(opt)
        self._refresh_card_borders()

    def _refresh_card_borders(self):
        sel = self.selected_opt.get()
        self.card_a.configure(highlightbackground=Dracula.CYAN if sel in ("A", "BOTH") else Dracula.BORDER, highlightthickness=2 if sel in ("A", "BOTH") else 1)
        self.card_b.configure(highlightbackground=Dracula.ORANGE if sel in ("B", "BOTH") else Dracula.BORDER, highlightthickness=2 if sel in ("B", "BOTH") else 1)

    def refresh_status(self, env: EnvStatus):
        self.hw_badge.update_badge(
            f"GPU: {env.gpu_name}" if env.has_nvidia_gpu else env.gpu_name,
            "green" if env.has_nvidia_gpu else "orange",
        )
        if not env.has_nvidia_gpu and not self.backend.config.get("setup_completed"):
            self.torch_variant.set("cpu")

        if env.option_a_ready:
            self.badge_a.update_badge("INSTALLED & READY", "green")
        else:
            self.badge_a.update_badge("RECOMMENDED (~180 MB)", "cyan")

        if env.option_b_ready:
            self.badge_b.update_badge("INSTALLED & WEIGHTS READY", "green")
        elif env.option_b_packages_ready:
            self.badge_b.update_badge("PKGS READY (NEEDS WEIGHTS)", "yellow")
        else:
            self.badge_b.update_badge("DEEP LEARNING (~4.5+ GB)", "orange")

        if env.option_a_ready or env.option_b_ready:
            self.continue_btn.configure(text="Environment Ready — Go to Step 1 ->")
        else:
            self.continue_btn.configure(text="Skip / Explore App ->")

    def _on_install_clicked(self):
        opt = self.selected_opt.get()
        variant = self.torch_variant.get()
        self.status_lbl.configure(text=f"Installing Option {opt} dependencies...", fg=Dracula.YELLOW)

        def job(log):
            return self.backend.install_option(
                option=opt,
                pytorch_variant=variant,
                install_packages=True,
                download_weights=(opt in ("B", "BOTH")),
                log=log,
            )

        def done(rc):
            if rc == 0:
                self.status_lbl.configure(text=f"Option {opt} is installed and ready!", fg=Dracula.GREEN)
                self.app.refresh_all_views()
                self.app.show_view("collect")
            else:
                self.status_lbl.configure(text=f"Setup exited with code {rc}. Check log drawer.", fg=Dracula.RED)

        self.app.run_background_task(f"Setup Option {opt}", job, done)

    def _on_continue(self):
        self.backend.config["setup_completed"] = True
        self.backend.save_config()
        self.app.show_view("collect")


class SettingsView(ScrollableFrame):
    """Settings view for installing Option A / B anytime, inspecting packages, and managing folders."""

    def __init__(self, master, backend: AppBackend, app_ctrl):
        super().__init__(master, bg=Dracula.BACKGROUND)
        self.backend = backend
        self.app = app_ctrl
        self.torch_variant = tk.StringVar(value=self.backend.config.get("pytorch_variant", "cuda124"))
        self._pkg_labels: dict[str, tk.Label] = {}
        self._weight_labels: dict[str, tk.Label] = {}
        self._build_ui()

    def _build_ui(self):
        wrap = tk.Frame(self.inner, bg=Dracula.BACKGROUND, padx=26, pady=22)
        wrap.pack(fill="both", expand=True)

        hdr = tk.Frame(wrap, bg=Dracula.BACKGROUND)
        hdr.pack(fill="x", pady=(0, 14))
        tk.Label(hdr, text="Settings & Option Downloader", fg=Dracula.FOREGROUND, bg=Dracula.BACKGROUND, font=FONTS["h1"]).pack(side="left")
        DraculaButton(hdr, text="Refresh Diagnostics", variant="secondary", command=self.app.refresh_all_views).pack(side="right", padx=(8, 0))
        DraculaButton(hdr, text="Re-open Setup Wizard", variant="outline_purple", command=lambda: self.app.show_view("setup")).pack(side="right")

        # Environment Overview
        env_card = DraculaCard(wrap, title="Environment & Hardware Diagnostics", accent=Dracula.CYAN, badge_text="CHECKING", badge_tone="comment")
        env_card.pack(fill="x", pady=(0, 14))
        self.env_card = env_card

        self.env_info_lbl = tk.Label(env_card, text="", fg=Dracula.FOREGROUND, bg=Dracula.SURFACE, font=FONTS["mono"], justify="left", anchor="w")
        self.env_info_lbl.pack(fill="x")

        # Option A Card
        opt_a_card = DraculaCard(
            wrap,
            title="Option A: Personal Glyph Engine Packages (~180 MB)",
            subtitle="Lightweight CPU libraries required by setup_glyphs.py, 3_render_on_template.py, dsa_diagram_renderer.py, and generate_specimen_pdf.py.",
            accent=Dracula.CYAN,
            badge_text="...",
        )
        opt_a_card.pack(fill="x", pady=(0, 14))
        self.opt_a_card = opt_a_card

        grid_a = tk.Frame(opt_a_card, bg=Dracula.SURFACE)
        grid_a.pack(fill="x", pady=(0, 10))
        for i, pkg in enumerate(["opencv-python", "pillow", "numpy", "scipy", "PyMuPDF", "matplotlib", "tqdm"]):
            lbl = tk.Label(grid_a, text=f"• {pkg}: ?", fg=Dracula.COMMENT, bg=Dracula.SIDEBAR, font=FONTS["mono_small"], padx=10, pady=4)
            lbl.grid(row=i // 4, column=i % 4, padx=4, pady=4, sticky="w")
            self._pkg_labels[f"A:{pkg}"] = lbl

        DraculaButton(
            opt_a_card,
            text="Download / Verify Option A Packages",
            variant="cyan",
            command=lambda: self._run_install("A", packages=True, weights=False),
        ).pack(anchor="w")

        # Option B Card
        opt_b_card = DraculaCard(
            wrap,
            title="Option B: DiffusionPen + TrOCR + PaddleOCR (~5+ GB)",
            subtitle="Download or upgrade Option B anytime! Includes PyTorch, PaddleOCR word detector, TrOCR transcription, and pretrained DiffusionPen / Stable Diffusion weights.",
            accent=Dracula.ORANGE,
            badge_text="...",
        )
        opt_b_card.pack(fill="x", pady=(0, 14))
        self.opt_b_card = opt_b_card

        backend_row = tk.Frame(opt_b_card, bg=Dracula.SIDEBAR, padx=10, pady=8)
        backend_row.pack(fill="x", pady=(0, 10))
        tk.Label(backend_row, text="PyTorch Build:", fg=Dracula.CYAN, bg=Dracula.SIDEBAR, font=FONTS["h3"]).pack(side="left", padx=(0, 12))
        for val, label in [("cuda124", "NVIDIA CUDA 12.4"), ("cpu", "CPU Only")]:
            tk.Radiobutton(
                backend_row,
                text=label,
                variable=self.torch_variant,
                value=val,
                fg=Dracula.FOREGROUND,
                bg=Dracula.SIDEBAR,
                activebackground=Dracula.SIDEBAR,
                selectcolor=Dracula.CURRENT_LINE,
                font=FONTS["body"],
            ).pack(side="left", padx=(0, 14))

        grid_b = tk.Frame(opt_b_card, bg=Dracula.SURFACE)
        grid_b.pack(fill="x", pady=(0, 8))
        for i, pkg in enumerate(["torch", "torchvision", "diffusers", "transformers", "accelerate", "huggingface_hub", "paddleocr", "paddlepaddle", "timm"]):
            lbl = tk.Label(grid_b, text=f"• {pkg}: ?", fg=Dracula.COMMENT, bg=Dracula.SIDEBAR, font=FONTS["mono_small"], padx=10, pady=4)
            lbl.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="w")
            self._pkg_labels[f"B:{pkg}"] = lbl

        tk.Label(opt_b_card, text="Pretrained Model Weights (download_weights.py):", fg=Dracula.YELLOW, bg=Dracula.SURFACE, font=FONTS["h3"]).pack(anchor="w", pady=(6, 4))
        grid_w = tk.Frame(opt_b_card, bg=Dracula.SURFACE)
        grid_w.pack(fill="x", pady=(0, 10))
        for i, (key, title) in enumerate([
            ("diffusionpen", "konnik/DiffusionPen Checkpoints"),
            ("sd15", "Stable Diffusion v1.5 VAE & Scheduler"),
            ("canine", "google/canine-c Text Encoder"),
            ("trocr", "microsoft/trocr-large-handwritten"),
        ]):
            lbl = tk.Label(grid_w, text=f"• {title}: ?", fg=Dracula.COMMENT, bg=Dracula.SIDEBAR, font=FONTS["mono_small"], padx=10, pady=4)
            lbl.grid(row=i // 2, column=i % 2, padx=4, pady=4, sticky="w")
            self._weight_labels[key] = lbl

        btns_b = tk.Frame(opt_b_card, bg=Dracula.SURFACE)
        btns_b.pack(fill="x")
        DraculaButton(
            btns_b,
            text="Download Full Option B (Packages + Weights)",
            variant="orange",
            command=lambda: self._run_install("B", packages=True, weights=True),
        ).pack(side="left", padx=(0, 8))
        DraculaButton(
            btns_b,
            text="Install Option B Packages Only",
            variant="secondary",
            command=lambda: self._run_install("B", packages=True, weights=False),
        ).pack(side="left", padx=(0, 8))
        DraculaButton(
            btns_b,
            text="Download Pretrained Weights Only",
            variant="outline_purple",
            command=lambda: self._run_install("B", packages=False, weights=True),
        ).pack(side="left")

        # Workspace Folders & Cache Card
        folders_card = DraculaCard(wrap, title="Workspace Folders & Cache Maintenance", accent=Dracula.PINK)
        folders_card.pack(fill="x", pady=(0, 12))

        frow = tk.Frame(folders_card, bg=Dracula.SURFACE)
        frow.pack(fill="x", pady=(0, 8))
        for label, rel in [
            ("Raw Assignments / Sheet", "data/raw_assignments"),
            ("User Glyphs", "data/user_glyphs"),
            ("Blank Templates", "data/blank_templates"),
            ("Input Documents", "input_pdfs"),
            ("Output Pages", "output_pages"),
        ]:
            DraculaButton(
                frow,
                text=label,
                variant="outline_cyan",
                padx=10,
                pady=5,
                font=FONTS["small"],
                command=lambda r=rel: open_path_in_os(self.backend.workspace / r),
            ).pack(side="left", padx=(0, 6))

        DraculaButton(
            folders_card,
            text="Open Workspace Root Folder",
            variant="secondary",
            command=lambda: open_path_in_os(self.backend.workspace),
        ).pack(side="left", padx=(0, 8))
        DraculaButton(
            folders_card,
            text="Clear Extracted Temp Cache (.cache/tools)",
            variant="danger",
            command=self._clear_temp_tools,
        ).pack(side="left")

    def _run_install(self, opt: str, packages: bool, weights: bool):
        variant = self.torch_variant.get()

        def job(log):
            return self.backend.install_option(
                option=opt,
                pytorch_variant=variant,
                install_packages=packages,
                download_weights=weights,
                log=log,
            )

        self.app.run_background_task(f"Settings Install Option {opt}", job, lambda _rc: self.app.refresh_all_views())

    def _clear_temp_tools(self):
        tools_dir = self.backend.cache_dir / "tools"
        if tools_dir.exists():
            shutil.rmtree(tools_dir, ignore_errors=True)
            self.app.append_log(f"[Cleanup] Removed cached bootstrap tools in {tools_dir}")
        self.app.refresh_all_views()

    def refresh_status(self, env: EnvStatus):
        venv_str = str(env.venv_python) if env.venv_python else "Not created yet (.venv will auto-create on setup)"
        uv_str = str(env.uv_path) if env.uv_path else "Auto-downloads when needed"
        self.env_info_lbl.configure(
            text=(
                f"Workspace Root : {env.workspace}\n"
                f"Python (.venv) : {venv_str}\n"
                f"uv Installer   : {uv_str}\n"
                f"Hardware GPU   : {env.gpu_name}  |  PyTorch CUDA Ready: {'Yes' if env.torch_cuda_ready else 'No'}"
            )
        )
        if self.env_card.badge:
            self.env_card.badge.update_badge("CUDA ACTIVE" if env.torch_cuda_ready else ("GPU PRESENT" if env.has_nvidia_gpu else "CPU MODE"), "green" if env.torch_cuda_ready else "cyan")

        for pkg, ok in env.option_a_modules.items():
            lbl = self._pkg_labels.get(f"A:{pkg}")
            if lbl:
                lbl.configure(text=f"• {pkg}: {'OK' if ok else 'Missing'}", fg=Dracula.GREEN if ok else Dracula.RED)
        if self.opt_a_card.badge:
            self.opt_a_card.badge.update_badge("READY" if env.option_a_ready else "INCOMPLETE", "green" if env.option_a_ready else "red")

        for pkg, ok in env.option_b_modules.items():
            lbl = self._pkg_labels.get(f"B:{pkg}")
            if lbl:
                lbl.configure(text=f"• {pkg}: {'OK' if ok else 'Missing'}", fg=Dracula.GREEN if ok else Dracula.ORANGE)

        w_map = {
            "diffusionpen": ("konnik/DiffusionPen Checkpoints", env.weight_diffusionpen),
            "sd15": ("Stable Diffusion v1.5 VAE & Scheduler", env.weight_sd15),
            "canine": ("google/canine-c Text Encoder", env.weight_canine),
            "trocr": ("microsoft/trocr-large-handwritten", env.weight_trocr),
        }
        for key, (label, ok) in w_map.items():
            lbl = self._weight_labels.get(key)
            if lbl:
                lbl.configure(text=f"• {label}: {'Cached' if ok else 'Not Downloaded'}", fg=Dracula.GREEN if ok else Dracula.ORANGE)

        if self.opt_b_card.badge:
            if env.option_b_ready:
                self.opt_b_card.badge.update_badge("FULL READY", "green")
            elif env.option_b_packages_ready:
                self.opt_b_card.badge.update_badge("NEEDS WEIGHTS", "yellow")
            else:
                self.opt_b_card.badge.update_badge("NOT INSTALLED", "orange")
