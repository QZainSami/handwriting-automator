"""
Setup Wizard & Settings / Downloader Views (PySide6 Rounded Modern UI):
- First-launch Option A vs Option B vs Both engine selector & bootstrapper
- Settings page to download the other option later at any time
"""

import shutil

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
)

from gui.backend import AppBackend, EnvStatus
from gui.theme import MONO_FONT, Palette
from gui.widgets import (
    AnimatedButton,
    CardFrame,
    SmoothScrollPage,
    StatusBadge,
    open_path_in_os,
)


class WelcomeSetupView(SmoothScrollPage):
    """First-run engine selection wizard & one-click dependency downloader."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._selected_opt = self.backend.config.get("selected_option", "A").upper()
        if self._selected_opt not in ("A", "B", "BOTH"):
            self._selected_opt = "A"
        self._torch_variant = self.backend.config.get("pytorch_variant", "cuda124")
        self._build_ui()

    def _build_ui(self):
        lay = self.page_layout

        # Hero Card
        hero = QFrame()
        hero.setObjectName("BannerPurple")
        h_lay = QVBoxLayout(hero)
        h_lay.setContentsMargins(20, 18, 20, 18)
        h_lay.setSpacing(8)

        h_top = QHBoxLayout()
        title = QLabel("Welcome to Handwriting Automator")
        title.setObjectName("HeroTitle")
        h_top.addWidget(title)
        h_top.addStretch(1)
        self.hw_badge = StatusBadge("Detecting hardware...", "cyan")
        h_top.addWidget(self.hw_badge)
        h_lay.addLayout(h_top)

        intro = QLabel(
            "Choose which handwriting engine to set up first. Everything required will be configured cleanly into "
            "your local environment (.venv)—and you can download the other option anytime later in Settings."
        )
        intro.setObjectName("MutedText")
        intro.setWordWrap(True)
        h_lay.addWidget(intro)
        lay.addWidget(hero)

        # Two Option Cards Side-by-Side
        opt_grid = QHBoxLayout()
        opt_grid.setSpacing(14)

        self.opt_group = QButtonGroup(self)

        # Card A
        self.card_a = QFrame()
        self.card_a.setObjectName("SelectableCard")
        self.card_a.setProperty("tone", "cyan")
        self.card_a.setCursor(Qt.CursorShape.PointingHandCursor)
        ca = QVBoxLayout(self.card_a)
        ca.setContentsMargins(18, 16, 18, 16)
        ca.setSpacing(10)

        ca_top = QHBoxLayout()
        ta = QLabel("Option A: Personal Glyph Engine")
        ta.setStyleSheet(f"color: {Palette.CYAN}; font-size: 12pt; font-weight: 700; background: transparent;")
        ca_top.addWidget(ta)
        ca_top.addStretch(1)
        self.badge_a = StatusBadge("RECOMMENDED", "green")
        ca_top.addWidget(self.badge_a)
        ca.addLayout(ca_top)

        desc_a = QLabel(
            "• Uses 1 calibration photo (A-Z, a-z, 0-9 & symbols)\n"
            "• Ultra-fast CPU rendering (~seconds per notebook page)\n"
            "• Crisp real ink + cursive bridges + paper Multiply blend\n"
            "• Generates handwritten Trees, Graphs, Tables & supports .docx\n"
            "• Lightweight download (~180 MB packages, no large AI weights)"
        )
        desc_a.setWordWrap(True)
        desc_a.setStyleSheet("line-height: 145%; background: transparent;")
        ca.addWidget(desc_a)
        ca.addStretch(1)

        self.radio_a = QRadioButton("Select Option A (Fast, Lightweight)")
        self.radio_a.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 600;")
        self.opt_group.addButton(self.radio_a)
        ca.addWidget(self.radio_a)
        opt_grid.addWidget(self.card_a, 1)

        # Card B
        self.card_b = QFrame()
        self.card_b.setObjectName("SelectableCard")
        self.card_b.setProperty("tone", "orange")
        self.card_b.setCursor(Qt.CursorShape.PointingHandCursor)
        cb = QVBoxLayout(self.card_b)
        cb.setContentsMargins(18, 16, 18, 16)
        cb.setSpacing(10)

        cb_top = QHBoxLayout()
        tb = QLabel("Option B: DiffusionPen AI (GPU)")
        tb.setStyleSheet(f"color: {Palette.ORANGE}; font-size: 12pt; font-weight: 700; background: transparent;")
        cb_top.addWidget(tb)
        cb_top.addStretch(1)
        self.badge_b = StatusBadge("DEEP LEARNING", "orange")
        cb_top.addWidget(self.badge_b)
        cb.addLayout(cb_top)

        desc_b = QLabel(
            "• Uses 5-10 pages (~250-500 words) of handwriting PDFs/photos\n"
            "• Installs PyTorch + PaddleOCR + TrOCR + DiffusionPen\n"
            "• Auto-crops & transcribes scanned handwritten pages\n"
            "• Fine-tunes Style Encoder + Diffusion UNet checkpoints\n"
            "• ~4.5+ GB weights + PyTorch (NVIDIA GPU recommended)"
        )
        desc_b.setWordWrap(True)
        desc_b.setStyleSheet("line-height: 145%; background: transparent;")
        cb.addWidget(desc_b)
        cb.addStretch(1)

        self.radio_b = QRadioButton("Select Option B (Neural Fine-Tuning)")
        self.radio_b.setStyleSheet(f"color: {Palette.ORANGE}; font-weight: 600;")
        self.opt_group.addButton(self.radio_b)
        cb.addWidget(self.radio_b)
        opt_grid.addWidget(self.card_b, 1)

        lay.addLayout(opt_grid)

        # Download Configuration & Both Mode
        cfg_card = CardFrame(
            "Compute Backend & Both-Options Mode",
            "Install both engines together now, or choose NVIDIA CUDA GPU vs CPU PyTorch for Option B.",
            accent=Palette.PINK,
        )
        self.radio_both = QRadioButton("Download BOTH Option A + Option B (Complete Suite)")
        self.radio_both.setStyleSheet(f"color: {Palette.PINK}; font-weight: 600;")
        self.opt_group.addButton(self.radio_both)
        cfg_card.body_layout.addWidget(self.radio_both)

        sub = QFrame()
        sub.setObjectName("SubPanel")
        sub_l = QHBoxLayout(sub)
        sub_l.setContentsMargins(14, 10, 14, 10)
        lbl_cu = QLabel("PyTorch Compute Backend (Option B):")
        lbl_cu.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 600; background: transparent;")
        sub_l.addWidget(lbl_cu)

        self.gpu_group = QButtonGroup(self)
        self.radio_cuda = QRadioButton("NVIDIA GPU (CUDA 12.4)")
        self.radio_cpu = QRadioButton("CPU Only")
        self.gpu_group.addButton(self.radio_cuda)
        self.gpu_group.addButton(self.radio_cpu)
        sub_l.addWidget(self.radio_cuda)
        sub_l.addWidget(self.radio_cpu)
        sub_l.addStretch(1)
        cfg_card.body_layout.addWidget(sub)
        lay.addWidget(cfg_card)

        # Action Bar
        act = QFrame()
        act.setObjectName("SubPanel")
        act_l = QHBoxLayout(act)
        act_l.setContentsMargins(16, 12, 16, 12)
        act_l.setSpacing(10)

        self.install_btn = AnimatedButton("Download & Set Up Selected Option", "success")
        self.install_btn.clicked.connect(self._on_install_clicked)
        act_l.addWidget(self.install_btn)

        self.continue_btn = AnimatedButton("Skip / Continue to Step 1 ->", "primary")
        self.continue_btn.clicked.connect(self._on_continue)
        act_l.addWidget(self.continue_btn)

        act_l.addStretch(1)
        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet(f"color: {Palette.CYAN}; font-size: 9pt; background: transparent;")
        act_l.addWidget(self.status_lbl)
        lay.addWidget(act)

        # Roadmap Card
        guide = CardFrame("How Your Workflow Proceeds After Setup", accent=Palette.GREEN)
        road = QLabel(
            "1. Step 1 — Handwriting & PDFs: Guides you to write A-Z, a-z, 0-9 & symbols on paper (take 1 photo) "
            "and upload any PDFs/photos containing your handwriting.\n"
            "2. Step 2 — Blank Templates (Optional): Upload photos of your blank notebook pages, or generate clean digital ruled paper.\n"
            "3. Step 3 — Render Assignment: Pick your .docx / .pdf / .txt / .md document and generate photorealistic handwritten pages.\n"
            "4. Step 4 — Graphs & Tables: Preview and export graphs, trees, tables & arrays in your own handwriting."
        )
        road.setWordWrap(True)
        road.setStyleSheet(f"color: {Palette.YELLOW}; line-height: 145%; background: transparent;")
        guide.body_layout.addWidget(road)
        lay.addWidget(guide)
        lay.addStretch(1)

        # Connect signals
        self.radio_a.toggled.connect(lambda on: on and self._set_choice("A"))
        self.radio_b.toggled.connect(lambda on: on and self._set_choice("B"))
        self.radio_both.toggled.connect(lambda on: on and self._set_choice("BOTH"))
        self.radio_cuda.toggled.connect(lambda on: on and setattr(self, "_torch_variant", "cuda124"))
        self.radio_cpu.toggled.connect(lambda on: on and setattr(self, "_torch_variant", "cpu"))
        self.card_a.mouseReleaseEvent = lambda _e: self.radio_a.setChecked(True)
        self.card_b.mouseReleaseEvent = lambda _e: self.radio_b.setChecked(True)

        self._sync_radios()

    def _sync_radios(self):
        self.radio_a.setChecked(self._selected_opt == "A")
        self.radio_b.setChecked(self._selected_opt == "B")
        self.radio_both.setChecked(self._selected_opt == "BOTH")
        self.radio_cuda.setChecked(self._torch_variant == "cuda124")
        self.radio_cpu.setChecked(self._torch_variant != "cuda124")
        self._refresh_card_borders()

    def _set_choice(self, opt: str):
        self._selected_opt = opt
        self._refresh_card_borders()

    def _refresh_card_borders(self):
        a_on = self._selected_opt in ("A", "BOTH")
        b_on = self._selected_opt in ("B", "BOTH")
        self.card_a.setProperty("active", "true" if a_on else "false")
        self.card_b.setProperty("active", "true" if b_on else "false")
        for w in (self.card_a, self.card_b):
            w.style().unpolish(w)
            w.style().polish(w)

    def refresh_status(self, env: EnvStatus):
        self.hw_badge.update_badge(
            f"GPU: {env.gpu_name}" if env.has_nvidia_gpu else env.gpu_name,
            "green" if env.has_nvidia_gpu else "orange",
        )
        if not env.has_nvidia_gpu and not self.backend.config.get("setup_completed"):
            self._torch_variant = "cpu"
            self.radio_cpu.setChecked(True)

        self.badge_a.update_badge("INSTALLED & READY" if env.option_a_ready else "RECOMMENDED (~180 MB)", "green" if env.option_a_ready else "cyan")
        if env.option_b_ready:
            self.badge_b.update_badge("INSTALLED & WEIGHTS READY", "green")
        elif env.option_b_packages_ready:
            self.badge_b.update_badge("PKGS READY (NEEDS WEIGHTS)", "yellow")
        else:
            self.badge_b.update_badge("DEEP LEARNING (~4.5+ GB)", "orange")

        self.continue_btn.setText("Environment Ready — Go to Step 1 ->" if (env.option_a_ready or env.option_b_ready) else "Skip / Explore App ->")

    def _on_install_clicked(self):
        opt = self._selected_opt
        variant = self._torch_variant
        self.status_lbl.setText(f"Installing Option {opt}...")
        self.status_lbl.setStyleSheet(f"color: {Palette.YELLOW}; background: transparent;")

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
                self.status_lbl.setText(f"Option {opt} installed cleanly!")
                self.status_lbl.setStyleSheet(f"color: {Palette.GREEN}; background: transparent;")
                self.app.refresh_all_views()
                self.app.show_view("collect")
            else:
                self.status_lbl.setText(f"Setup exited ({rc}). Open logs below.")
                self.status_lbl.setStyleSheet(f"color: {Palette.RED}; background: transparent;")

        self.app.run_background_task(f"Setup Option {opt}", job, done)

    def _on_continue(self):
        self.backend.config["setup_completed"] = True
        self.backend.save_config()
        self.app.show_view("collect")


class SettingsView(SmoothScrollPage):
    """Settings view for adding/downloading Option A or B later and managing workspace folders."""

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._torch_variant = self.backend.config.get("pytorch_variant", "cuda124")
        self._pkg_pills: dict[str, QLabel] = {}
        self._weight_pills: dict[str, QLabel] = {}
        self._build_ui()

    def _build_ui(self):
        lay = self.page_layout

        hdr = QHBoxLayout()
        t = QLabel("Settings & Option Downloader")
        t.setObjectName("PageTitle")
        hdr.addWidget(t)
        hdr.addStretch(1)
        b_wiz = AnimatedButton("Re-open Setup Wizard", "outline_purple")
        b_wiz.clicked.connect(lambda: self.app.show_view("setup"))
        hdr.addWidget(b_wiz)
        b_ref = AnimatedButton("Refresh Diagnostics", "secondary")
        b_ref.clicked.connect(lambda: (self.backend.refresh_hardware_async(self.app.trigger_refresh_from_thread), self.app.refresh_all_views()))
        hdr.addWidget(b_ref)
        lay.addLayout(hdr)

        # Environment card
        self.env_card = CardFrame("Environment & Hardware Diagnostics", accent=Palette.CYAN, badge_text="CHECKING", badge_tone="muted")
        self.env_lbl = QLabel("")
        self.env_lbl.setObjectName("MonoPill")
        self.env_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.env_card.body_layout.addWidget(self.env_lbl)
        lay.addWidget(self.env_card)

        # Option A card
        self.opt_a_card = CardFrame(
            "Option A: Personal Glyph Engine Packages (~180 MB)",
            "Lightweight CPU libraries required by calibration sheet extraction, notebook rendering, and DSA diagrams.",
            accent=Palette.CYAN,
            badge_text="...",
        )
        grid_a = QGridLayout()
        grid_a.setSpacing(8)
        for i, pkg in enumerate(["opencv-python", "pillow", "numpy", "scipy", "PyMuPDF", "matplotlib", "tqdm"]):
            pill = QLabel(f"• {pkg}: ?")
            pill.setStyleSheet(
                f"background-color: {Palette.SIDEBAR}; border: 1px solid {Palette.BORDER}; border-radius: 8px; "
                f"padding: 5px 10px; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt;"
            )
            grid_a.addWidget(pill, i // 4, i % 4)
            self._pkg_pills[f"A:{pkg}"] = pill
        self.opt_a_card.body_layout.addLayout(grid_a)
        btn_a = AnimatedButton("Download / Verify Option A Packages", "cyan")
        btn_a.clicked.connect(lambda: self._run_install("A", packages=True, weights=False))
        self.opt_a_card.body_layout.addWidget(btn_a, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(self.opt_a_card)

        # Option B card
        self.opt_b_card = CardFrame(
            "Option B: DiffusionPen + TrOCR + PaddleOCR (~5+ GB)",
            "Download or upgrade Option B anytime later: PyTorch, PaddleOCR detector, TrOCR transcription, and pretrained checkpoints.",
            accent=Palette.ORANGE,
            badge_text="...",
        )

        cu_box = QFrame()
        cu_box.setObjectName("SubPanel")
        cu_l = QHBoxLayout(cu_box)
        cu_l.setContentsMargins(12, 8, 12, 8)
        cu_lbl = QLabel("PyTorch Compute Build:")
        cu_lbl.setStyleSheet(f"color: {Palette.CYAN}; font-weight: 600; background: transparent;")
        cu_l.addWidget(cu_lbl)
        self.cuda_r = QRadioButton("NVIDIA CUDA 12.4")
        self.cpu_r = QRadioButton("CPU Only")
        self.cuda_r.setChecked(self._torch_variant == "cuda124")
        self.cpu_r.setChecked(self._torch_variant != "cuda124")
        self.cuda_r.toggled.connect(lambda on: on and setattr(self, "_torch_variant", "cuda124"))
        self.cpu_r.toggled.connect(lambda on: on and setattr(self, "_torch_variant", "cpu"))
        cu_l.addWidget(self.cuda_r)
        cu_l.addWidget(self.cpu_r)
        cu_l.addStretch(1)
        self.opt_b_card.body_layout.addWidget(cu_box)

        grid_b = QGridLayout()
        grid_b.setSpacing(8)
        for i, pkg in enumerate(["torch", "torchvision", "diffusers", "transformers", "accelerate", "huggingface_hub", "paddleocr", "paddlepaddle", "timm"]):
            pill = QLabel(f"• {pkg}: ?")
            pill.setStyleSheet(
                f"background-color: {Palette.SIDEBAR}; border: 1px solid {Palette.BORDER}; border-radius: 8px; "
                f"padding: 5px 10px; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt;"
            )
            grid_b.addWidget(pill, i // 3, i % 3)
            self._pkg_pills[f"B:{pkg}"] = pill
        self.opt_b_card.body_layout.addLayout(grid_b)

        wl = QLabel("Pretrained Model Weights (download_weights.py):")
        wl.setStyleSheet(f"color: {Palette.YELLOW}; font-weight: 600; padding-top: 4px; background: transparent;")
        self.opt_b_card.body_layout.addWidget(wl)

        grid_w = QGridLayout()
        grid_w.setSpacing(8)
        for i, (key, label) in enumerate([
            ("diffusionpen", "konnik/DiffusionPen Checkpoints"),
            ("sd15", "Stable Diffusion v1.5 VAE & Scheduler"),
            ("canine", "google/canine-c Text Encoder"),
            ("trocr", "microsoft/trocr-large-handwritten"),
        ]):
            pill = QLabel(f"• {label}: ?")
            pill.setStyleSheet(
                f"background-color: {Palette.SIDEBAR}; border: 1px solid {Palette.BORDER}; border-radius: 8px; "
                f"padding: 6px 10px; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt;"
            )
            grid_w.addWidget(pill, i // 2, i % 2)
            self._weight_pills[key] = pill
        self.opt_b_card.body_layout.addLayout(grid_w)

        row_b = QHBoxLayout()
        row_b.setSpacing(8)
        b_full = AnimatedButton("Download Full Option B (Packages + Weights)", "orange")
        b_full.clicked.connect(lambda: self._run_install("B", packages=True, weights=True))
        b_pkgs = AnimatedButton("Install Option B Packages Only", "secondary")
        b_pkgs.clicked.connect(lambda: self._run_install("B", packages=True, weights=False))
        b_wts = AnimatedButton("Download Pretrained Weights Only", "outline_purple")
        b_wts.clicked.connect(lambda: self._run_install("B", packages=False, weights=True))
        row_b.addWidget(b_full)
        row_b.addWidget(b_pkgs)
        row_b.addWidget(b_wts)
        row_b.addStretch(1)
        self.opt_b_card.body_layout.addLayout(row_b)
        lay.addWidget(self.opt_b_card)

        # Workspace Maintenance Card
        f_card = CardFrame("Workspace Folders & Cache Maintenance", accent=Palette.PINK)
        f_row1 = QHBoxLayout()
        f_row1.setSpacing(8)
        for label, rel in [
            ("Raw Assignments", "data/raw_assignments"),
            ("User Glyphs", "data/user_glyphs"),
            ("Blank Templates", "data/blank_templates"),
            ("Input Docs", "input_pdfs"),
            ("Output Pages", "output_pages"),
        ]:
            b = AnimatedButton(label, "outline_cyan", compact=True)
            b.clicked.connect(lambda _c=False, r=rel: open_path_in_os(self.backend.workspace / r))
            f_row1.addWidget(b)
        f_row1.addStretch(1)
        f_card.body_layout.addLayout(f_row1)

        f_row2 = QHBoxLayout()
        f_row2.setSpacing(8)
        b_root = AnimatedButton("Open Workspace Root", "secondary")
        b_root.clicked.connect(lambda: open_path_in_os(self.backend.workspace))
        b_clr = AnimatedButton("Clear Temp Tools Cache (.cache/tools)", "danger")
        b_clr.clicked.connect(self._clear_tools)
        f_row2.addWidget(b_root)
        f_row2.addWidget(b_clr)
        f_row2.addStretch(1)
        f_card.body_layout.addLayout(f_row2)
        lay.addWidget(f_card)
        lay.addStretch(1)

    def _run_install(self, opt: str, packages: bool, weights: bool):
        variant = self._torch_variant

        def job(log):
            return self.backend.install_option(
                option=opt,
                pytorch_variant=variant,
                install_packages=packages,
                download_weights=weights,
                log=log,
            )

        self.app.run_background_task(f"Settings Install Option {opt}", job, lambda _rc: self.app.refresh_all_views())

    def _clear_tools(self):
        tools_dir = self.backend.cache_dir / "tools"
        if tools_dir.exists():
            shutil.rmtree(tools_dir, ignore_errors=True)
            self.app.append_log(f"[Cleanup] Removed cached bootstrap tools in {tools_dir}")
        self.app.refresh_all_views()

    def refresh_status(self, env: EnvStatus):
        venv_s = str(env.venv_python) if env.venv_python else "Not created yet (auto-creates on setup)"
        uv_s = str(env.uv_path) if env.uv_path else "Auto-downloads when needed"
        self.env_lbl.setText(
            f"Workspace Root : {env.workspace}\n"
            f"Python (.venv) : {venv_s}\n"
            f"uv Installer   : {uv_s}\n"
            f"Hardware GPU   : {env.gpu_name}  |  PyTorch CUDA Ready: {'Yes' if env.torch_cuda_ready else 'No'}"
        )
        if self.env_card.badge:
            self.env_card.badge.update_badge(
                "CUDA ACTIVE" if env.torch_cuda_ready else ("GPU PRESENT" if env.has_nvidia_gpu else "CPU MODE"),
                "green" if env.torch_cuda_ready else "cyan",
            )

        for pkg, ok in env.option_a_modules.items():
            pill = self._pkg_pills.get(f"A:{pkg}")
            if pill:
                col = Palette.GREEN if ok else Palette.RED
                pill.setText(f"• {pkg}: {'OK' if ok else 'Missing'}")
                pill.setStyleSheet(
                    f"color: {col}; background-color: {Palette.SIDEBAR}; border: 1px solid {Palette.BORDER}; "
                    f"border-radius: 8px; padding: 5px 10px; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt;"
                )
        if self.opt_a_card.badge:
            self.opt_a_card.badge.update_badge("READY" if env.option_a_ready else "INCOMPLETE", "green" if env.option_a_ready else "red")

        for pkg, ok in env.option_b_modules.items():
            pill = self._pkg_pills.get(f"B:{pkg}")
            if pill:
                col = Palette.GREEN if ok else Palette.ORANGE
                pill.setText(f"• {pkg}: {'OK' if ok else 'Missing'}")
                pill.setStyleSheet(
                    f"color: {col}; background-color: {Palette.SIDEBAR}; border: 1px solid {Palette.BORDER}; "
                    f"border-radius: 8px; padding: 5px 10px; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt;"
                )

        w_map = {
            "diffusionpen": ("konnik/DiffusionPen Checkpoints", env.weight_diffusionpen),
            "sd15": ("Stable Diffusion v1.5 VAE & Scheduler", env.weight_sd15),
            "canine": ("google/canine-c Text Encoder", env.weight_canine),
            "trocr": ("microsoft/trocr-large-handwritten", env.weight_trocr),
        }
        for key, (label, ok) in w_map.items():
            pill = self._weight_pills.get(key)
            if pill:
                col = Palette.GREEN if ok else Palette.ORANGE
                pill.setText(f"• {label}: {'Cached' if ok else 'Not Downloaded'}")
                pill.setStyleSheet(
                    f"color: {col}; background-color: {Palette.SIDEBAR}; border: 1px solid {Palette.BORDER}; "
                    f"border-radius: 8px; padding: 6px 10px; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt;"
                )
        if self.opt_b_card.badge:
            if env.option_b_ready:
                self.opt_b_card.badge.update_badge("FULL READY", "green")
            elif env.option_b_packages_ready:
                self.opt_b_card.badge.update_badge("NEEDS WEIGHTS", "yellow")
            else:
                self.opt_b_card.badge.update_badge("NOT INSTALLED", "orange")
