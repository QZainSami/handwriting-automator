"""
Dashboard / Engine Setup Wizard & Settings Views (Dark, Dracula & Light theme aware).
- Minimalist MailVet-inspired KPI metric row + clean engine selector (instant live switch)
- Settings: Appearance Theme Picker (Dark / Dracula / Light), Disk Space Breakdown, AI API, Option Downloads
"""

import shutil
import sys
import threading

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from gui.api_helper import DEFAULT_MODELS, test_api_connection
from gui.backend import APP_VERSION, AppBackend, DiskUsageInfo, EnvStatus, GITHUB_RELEASES_URL, format_bytes
from gui.theme import MONO_FONT, Palette, THEMES, UI_FONT
from gui.widgets import (
    AnimatedButton,
    CardFrame,
    KpiStatCard,
    SegmentedPills,
    SmoothScrollPage,
    StatusBadge,
    open_path_in_os,
)


class _ThemeMiniCard(QFrame):
    """Clickable theme preview card showing tiny color swatches (Dark Mode, Dracula, Light Mode)."""

    selected = Signal(str)

    def __init__(self, theme_key: str, title: str, subtitle: str, parent=None):
        super().__init__(parent)
        self.theme_key = theme_key
        self._active = False
        self.setObjectName("SelectableCard")
        self.setProperty("tone", "purple")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        spec = THEMES[theme_key]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        # Mini color bar previewing theme bg / sidebar / accent / green
        swatch_row = QHBoxLayout()
        swatch_row.setSpacing(5)
        for hx in (spec["BACKGROUND"], spec["SURFACE"], spec["ACCENT"], spec["GREEN"]):
            dot = QLabel("")
            dot.setFixedSize(16, 16)
            dot.setStyleSheet(f"background-color: {hx}; border: 1px solid {spec['BORDER']}; border-radius: 4px;")
            swatch_row.addWidget(dot)
        swatch_row.addStretch(1)
        self.active_lbl = QLabel("")
        self.active_lbl.setObjectName("AccentHeading")
        swatch_row.addWidget(self.active_lbl)
        lay.addLayout(swatch_row)

        t = QLabel(title)
        t.setFont(QFont(UI_FONT, 10, QFont.Weight.DemiBold))
        t.setStyleSheet("background: transparent;")
        lay.addWidget(t)

        sub = QLabel(subtitle)
        sub.setObjectName("MutedText")
        sub.setStyleSheet("font-size: 8.5pt; background: transparent;")
        lay.addWidget(sub)

    def set_active(self, active: bool):
        self._active = active
        self.setProperty("active", "true" if active else "false")
        self.active_lbl.setText("Active" if active else "")
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.theme_key)
        super().mouseReleaseEvent(event)


class WelcomeSetupView(SmoothScrollPage):
    """Dashboard & instant Engine Setup Wizard with MailVet-style KPI tiles & hairline cards."""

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

        # Reference-style clean Header Row (Title + Subtitle left, Ghost & Primary CTA right)
        hdr = QHBoxLayout()
        hdr.setSpacing(12)
        h_left = QVBoxLayout()
        h_left.setSpacing(2)
        title = QLabel("Dashboard & Engine Setup")
        title.setObjectName("PageTitle")
        sub = QLabel("Choose which handwriting engine is active on this PC and see your workspace readiness at a glance.")
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        h_left.addWidget(title)
        h_left.addWidget(sub)
        hdr.addLayout(h_left, 1)

        self.hw_badge = StatusBadge("Checking hardware...", "cyan")
        hdr.addWidget(self.hw_badge)
        b_set = AnimatedButton("Settings", "secondary")
        b_set.clicked.connect(lambda: self.app.show_view("settings"))
        hdr.addWidget(b_set)
        self.quick_render_btn = AnimatedButton("Render Studio ->", "primary")
        self.quick_render_btn.clicked.connect(lambda: self.app.show_view("render"))
        hdr.addWidget(self.quick_render_btn)
        lay.addLayout(hdr)

        # Signature 4 KPI Metric Cards Row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.kpi_glyphs = KpiStatCard("Extracted Glyphs", "0", "Calibration bank", tone="accent")
        self.kpi_tpls = KpiStatCard("Blank Templates", "0", "Notebook paper", tone="green")
        self.kpi_docs = KpiStatCard("Input Documents", "0", "Ready to convert", tone="orange")
        self.kpi_engine = KpiStatCard("Active Engine", "Option A", "Fast CPU glyph synthesis", tone="cyan")
        for k in (self.kpi_glyphs, self.kpi_tpls, self.kpi_docs, self.kpi_engine):
            kpi_row.addWidget(k, 1)
        lay.addLayout(kpi_row)

        # Scenario Comparison Banner (clean subtle card)
        cmp_card = CardFrame(
            "Which Option Gives Better Output?",
            "Pick Option A for fast, razor-sharp CPU results or Option B if you are training heavily on handwritten pages with a GPU.",
        )
        cb_txt = QLabel(
            "• Quick, sharp, reliable output on any laptop/CPU  ->  Choose Option A (1 two-page calibration sheet + Sketch Pad custom words/letters).\n"
            "• Organic neural generation with heavy GPU training  ->  Choose Option B (DiffusionPen + TrOCR trained across many handwritten pages)."
        )
        cb_txt.setObjectName("MutedText")
        cb_txt.setWordWrap(True)
        cb_txt.setStyleSheet("line-height: 145%; background: transparent;")
        cmp_card.body_layout.addWidget(cb_txt)
        lay.addWidget(cmp_card)

        # Two Option Cards Side-by-Side
        opt_grid = QHBoxLayout()
        opt_grid.setSpacing(12)
        self.opt_group = QButtonGroup(self)

        # Card A
        self.card_a = QFrame()
        self.card_a.setObjectName("SelectableCard")
        self.card_a.setProperty("tone", "cyan")
        self.card_a.setMinimumWidth(0)
        self.card_a.setCursor(Qt.CursorShape.PointingHandCursor)
        ca = QVBoxLayout(self.card_a)
        ca.setContentsMargins(18, 16, 18, 16)
        ca.setSpacing(10)

        ca_top = QHBoxLayout()
        ca_top.setSpacing(8)
        ta = QLabel("Option A: Personal Glyph Engine")
        ta.setObjectName("CardTitle")
        ta.setWordWrap(True)
        ca_top.addWidget(ta, 1)
        self.badge_a = StatusBadge("Recommended", "green")
        ca_top.addWidget(self.badge_a)
        ca.addLayout(ca_top)

        desc_a = QLabel(
            "• Best for: Quick, crisp, high-legibility assignments on any PC\n"
            "• Uses 1 two-page calibration sheet (79 glyphs + training sentences)\n"
            "• Draw or upload custom variations for any single letter or whole word\n"
            "• Renders Graphs, Tables, Trees & Arrays in any pen ink color\n"
            "• Lightweight (~180 MB packages, instant CPU rendering)"
        )
        desc_a.setObjectName("MutedText")
        desc_a.setWordWrap(True)
        desc_a.setStyleSheet("line-height: 145%; background: transparent;")
        ca.addWidget(desc_a)
        ca.addStretch(1)

        self.radio_a = QRadioButton("Select Option A (Best Quick, Crisp Output)")
        self.radio_a.setStyleSheet("font-weight: 600;")
        self.opt_group.addButton(self.radio_a)
        ca.addWidget(self.radio_a)
        opt_grid.addWidget(self.card_a, 1)

        # Card B
        self.card_b = QFrame()
        self.card_b.setObjectName("SelectableCard")
        self.card_b.setProperty("tone", "orange")
        self.card_b.setMinimumWidth(0)
        self.card_b.setCursor(Qt.CursorShape.PointingHandCursor)
        cb = QVBoxLayout(self.card_b)
        cb.setContentsMargins(18, 16, 18, 16)
        cb.setSpacing(10)

        cb_top = QHBoxLayout()
        cb_top.setSpacing(8)
        tb = QLabel("Option B: DiffusionPen AI")
        tb.setObjectName("CardTitle")
        tb.setWordWrap(True)
        cb_top.addWidget(tb, 1)
        self.badge_b = StatusBadge("Deep Learning", "orange")
        cb_top.addWidget(self.badge_b)
        cb.addLayout(cb_top)

        desc_b = QLabel(
            "• Best for: NVIDIA GPU users willing to train heavily across many pages\n"
            "• Uses 5–15+ pages (~250–800+ words) of handwriting PDFs/photos\n"
            "• Installs PyTorch + PaddleOCR + TrOCR + DiffusionPen\n"
            "• Shines after heavy multi-epoch fine-tuning (~150+ epochs)\n"
            "• ~4.5+ GB weights + PyTorch (GPU strongly recommended)"
        )
        desc_b.setObjectName("MutedText")
        desc_b.setWordWrap(True)
        desc_b.setStyleSheet("line-height: 145%; background: transparent;")
        cb.addWidget(desc_b)
        cb.addStretch(1)

        self.radio_b = QRadioButton("Select Option B (Neural Fine-Tuning)")
        self.radio_b.setStyleSheet("font-weight: 600;")
        self.opt_group.addButton(self.radio_b)
        cb.addWidget(self.radio_b)
        opt_grid.addWidget(self.card_b, 1)
        lay.addLayout(opt_grid)

        # Both Mode & Compute Backend
        cfg_card = CardFrame(
            "Dual-Engine & Compute Configuration",
            "Run both engines side-by-side or pick CUDA GPU vs CPU PyTorch for Option B.",
        )
        self.radio_both = QRadioButton("Use BOTH Option A + Option B (Complete Suite)")
        self.radio_both.setStyleSheet("font-weight: 600;")
        self.opt_group.addButton(self.radio_both)
        cfg_card.body_layout.addWidget(self.radio_both)

        sub = QFrame()
        sub.setObjectName("SubPanel")
        sub_l = QHBoxLayout(sub)
        sub_l.setContentsMargins(14, 9, 14, 9)
        lbl_cu = QLabel("PyTorch Compute Backend (Option B):")
        lbl_cu.setObjectName("AccentHeading")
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

        # Clean Bottom Action Bar
        act = QFrame()
        act.setObjectName("CardFrame")
        act_l = QHBoxLayout(act)
        act_l.setContentsMargins(16, 12, 16, 12)
        act_l.setSpacing(10)

        self.install_btn = AnimatedButton("Download & Set Up Selected Option", "success")
        self.install_btn.clicked.connect(self._on_install_clicked)
        act_l.addWidget(self.install_btn)

        self.continue_btn = AnimatedButton("Continue to Step 1 ->", "primary")
        self.continue_btn.clicked.connect(self._on_continue)
        act_l.addWidget(self.continue_btn)

        act_l.addStretch(1)
        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("MutedText")
        act_l.addWidget(self.status_lbl)
        lay.addWidget(act)

        lay.addStretch(1)

        # Signals
        self.radio_a.toggled.connect(lambda on: on and self._set_choice("A", apply_live=True))
        self.radio_b.toggled.connect(lambda on: on and self._set_choice("B", apply_live=True))
        self.radio_both.toggled.connect(lambda on: on and self._set_choice("BOTH", apply_live=True))
        self.radio_cuda.toggled.connect(lambda on: on and self._set_torch_variant("cuda124"))
        self.radio_cpu.toggled.connect(lambda on: on and self._set_torch_variant("cpu"))
        self.card_a.mouseReleaseEvent = lambda _e: self.radio_a.setChecked(True)
        self.card_b.mouseReleaseEvent = lambda _e: self.radio_b.setChecked(True)

        self._sync_radios()

    def _sync_radios(self):
        for r in (self.radio_a, self.radio_b, self.radio_both, self.radio_cuda, self.radio_cpu):
            r.blockSignals(True)
        self.radio_a.setChecked(self._selected_opt == "A")
        self.radio_b.setChecked(self._selected_opt == "B")
        self.radio_both.setChecked(self._selected_opt == "BOTH")
        self.radio_cuda.setChecked(self._torch_variant == "cuda124")
        self.radio_cpu.setChecked(self._torch_variant != "cuda124")
        for r in (self.radio_a, self.radio_b, self.radio_both, self.radio_cuda, self.radio_cpu):
            r.blockSignals(False)
        self._refresh_card_borders()

    def _set_torch_variant(self, variant: str):
        self._torch_variant = variant
        self.backend.config["pytorch_variant"] = variant
        self.backend.save_config()

    def _set_choice(self, opt: str, apply_live: bool = False):
        self._selected_opt = opt
        self._refresh_card_borders()
        if apply_live:
            self.backend.config["selected_option"] = opt
            self.backend.config["pytorch_variant"] = self._torch_variant
            self.backend.config["active_options"] = ["A", "B"] if opt == "BOTH" else [opt]
            self.backend.save_config()
            self.app.refresh_all_views()

    def _refresh_card_borders(self):
        a_on = self._selected_opt in ("A", "BOTH")
        b_on = self._selected_opt in ("B", "BOTH")
        self.card_a.setProperty("active", "true" if a_on else "false")
        self.card_b.setProperty("active", "true" if b_on else "false")
        for w in (self.card_a, self.card_b):
            w.style().unpolish(w)
            w.style().polish(w)

    @staticmethod
    def _compact_hw_label(gpu_name: str, has_gpu: bool) -> str:
        if not has_gpu:
            return "CPU Mode"
        short = gpu_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
        # Trim ", 24576 MiB" -> " (24 GB)" if present
        if "MiB" in short and "," in short:
            parts = [p.strip() for p in short.split(",", 1)]
            digits = "".join(c for c in parts[1] if c.isdigit())
            if digits:
                gb = round(int(digits) / 1024.0)
                return f"GPU: {parts[0]} ({gb} GB)"
        return f"GPU: {short[:26]}"

    def refresh_status(self, env: EnvStatus):
        short_hw = self._compact_hw_label(env.gpu_name, env.has_nvidia_gpu)
        self.hw_badge.update_badge(short_hw, "green" if env.has_nvidia_gpu else "orange")
        self.hw_badge.setToolTip(env.gpu_name)
        if not env.has_nvidia_gpu and not self.backend.config.get("setup_completed"):
            self._torch_variant = "cpu"
            self.radio_cpu.blockSignals(True)
            self.radio_cpu.setChecked(True)
            self.radio_cpu.blockSignals(False)

        # Update KPI row
        self.kpi_glyphs.set_stat(str(env.total_glyphs), f"{env.custom_word_count} custom words")
        self.kpi_tpls.set_stat(str(env.templates_count), "Blank ruled pages")
        self.kpi_docs.set_stat(str(env.input_docs_count), f"{env.output_pdfs_count} output PDF(s)")
        eng_str = "Option A + B" if (env.show_option_a and env.show_option_b) else ("Option B" if env.show_option_b else "Option A")
        self.kpi_engine.set_stat(eng_str, short_hw)

        self.badge_a.update_badge("Ready" if env.option_a_ready else "~180 MB", "green" if env.option_a_ready else "cyan")
        if env.option_b_ready:
            self.badge_b.update_badge("Weights Ready", "green")
        elif env.option_b_packages_ready:
            self.badge_b.update_badge("Pkgs Ready", "yellow")
        else:
            self.badge_b.update_badge("~4.5 GB DL", "orange")

        opt = self._selected_opt
        opt_lbl = "A + B" if opt == "BOTH" else opt
        sel_ready = (
            (opt == "A" and env.option_a_ready)
            or (opt == "B" and env.option_b_ready)
            or (opt == "BOTH" and env.option_a_ready and env.option_b_ready)
        )
        if sel_ready:
            self.continue_btn.setText(f"Use Option {opt_lbl} & Go to Step 1 ->")
            self.install_btn.setText(f"Verify / Reinstall Option {opt_lbl}")
            self.install_btn.set_variant("secondary")
            self.continue_btn.set_variant("success")
            self.status_lbl.setText(f"Active Mode: Option {opt_lbl} (Ready)")
            self.status_lbl.setObjectName("SuccessText")
        else:
            self.install_btn.setText(f"Download & Set Up Option {opt_lbl}")
            self.install_btn.set_variant("success")
            self.continue_btn.setText("Skip / Explore App ->")
            self.continue_btn.set_variant("primary")
            self.status_lbl.setText(f"Selected: Option {opt_lbl} (Download needed)")
            self.status_lbl.setObjectName("WarnText")
        self.status_lbl.style().unpolish(self.status_lbl)
        self.status_lbl.style().polish(self.status_lbl)

    def _on_install_clicked(self):
        opt = self._selected_opt
        variant = self._torch_variant
        self.status_lbl.setText(f"Installing Option {opt}...")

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
                self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
                self.app.refresh_all_views()
                self.app.show_view("collect")
            else:
                self.status_lbl.setText(f"Setup exited ({rc}). Open Terminal logs below.")

        self.app.run_background_task(f"Setup Option {opt}", job, done)

    def _on_continue(self):
        self.backend.config["setup_completed"] = True
        self.backend.config["selected_option"] = self._selected_opt
        if self._selected_opt == "BOTH":
            self.backend.config["active_options"] = ["A", "B"]
        else:
            self.backend.config["active_options"] = [self._selected_opt]
        self.backend.save_config()
        self.app.refresh_all_views()
        self.app.show_view("collect")


class SettingsView(SmoothScrollPage):
    """Settings view: Live Theme Switcher (Dark / Dracula / Light), Disk Space, AI API & Engine Downloads."""

    _sig_api_test_done = Signal(bool, str)
    _sig_update_done = Signal(bool, str, str, str)

    def __init__(self, backend: AppBackend, app_ctrl, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._torch_variant = self.backend.config.get("pytorch_variant", "cuda124")
        self._latest_release_url = GITHUB_RELEASES_URL
        self._pkg_pills: dict[str, QLabel] = {}
        self._weight_pills: dict[str, QLabel] = {}
        self._theme_cards: dict[str, _ThemeMiniCard] = {}
        self._sig_api_test_done.connect(self._on_api_test_done)
        self._sig_update_done.connect(self._on_update_checked)
        self._build_ui()

    def _build_ui(self):
        lay = self.page_layout

        hdr = QHBoxLayout()
        h_left = QVBoxLayout()
        h_left.setSpacing(2)
        t = QLabel("Settings")
        t.setObjectName("PageTitle")
        sub = QLabel("Customize theme appearance, monitor per-engine disk usage, configure AI APIs, or install the second engine.")
        sub.setObjectName("MutedText")
        h_left.addWidget(t)
        h_left.addWidget(sub)
        hdr.addLayout(h_left, 1)

        b_wiz = AnimatedButton("Engine Setup", "secondary")
        b_wiz.clicked.connect(lambda: self.app.show_view("setup"))
        hdr.addWidget(b_wiz)
        b_ref = AnimatedButton("Refresh Diagnostics", "primary")
        b_ref.clicked.connect(self._refresh_all_diagnostics)
        hdr.addWidget(b_ref)
        lay.addLayout(hdr)

        # 1. Appearance & Theme Switcher Card (Dark Mode / Dracula / Light Mode)
        self.theme_card = CardFrame(
            "Appearance & Theme",
            "Switch instantly between Modern Dark Mode, classic Dracula, and crisp Light Mode.",
            badge_text="LIVE THEME",
            badge_tone="purple",
        )
        t_grid = QHBoxLayout()
        t_grid.setSpacing(12)
        for key, label, desc in [
            ("dark", "Dark Mode", "Midnight slate · Indigo accent"),
            ("dracula", "Dracula", "Charcoal purple · Neon accents"),
            ("light", "Light Mode", "Clean daylight · Crisp contrast"),
        ]:
            card = _ThemeMiniCard(key, label, desc, self)
            card.selected.connect(self._on_theme_picked)
            t_grid.addWidget(card, 1)
            self._theme_cards[key] = card
        self.theme_card.body_layout.addLayout(t_grid)
        lay.addWidget(self.theme_card)

        # 2. Disk Usage Breakdown Card (Signature KPI Cards)
        self.disk_card = CardFrame(
            "Disk Space Consumed by Each Method",
            "Exact local storage footprint across Option A, Option B (PyTorch + weights cache), and templates/outputs.",
            badge_text="MEASURING",
            badge_tone="muted",
        )
        dgrid = QHBoxLayout()
        dgrid.setSpacing(10)
        self.disk_a_kpi = KpiStatCard("Option A Engine", "...", "Packages + glyphs", tone="cyan")
        self.disk_b_kpi = KpiStatCard("Option B AI Engine", "...", "DL + weights + data", tone="orange")
        self.disk_tpl_kpi = KpiStatCard("Templates & PDFs", "...", "Paper + outputs", tone="green")
        self.disk_tot_kpi = KpiStatCard("Total Footprint", "...", "Combined usage", tone="accent")
        for k in (self.disk_a_kpi, self.disk_b_kpi, self.disk_tpl_kpi, self.disk_tot_kpi):
            dgrid.addWidget(k, 1)
        self.disk_card.body_layout.addLayout(dgrid)

        self.disk_ratio_bar = QProgressBar()
        self.disk_ratio_bar.setRange(0, 100)
        self.disk_ratio_bar.setValue(0)
        self.disk_ratio_bar.setTextVisible(True)
        self.disk_ratio_bar.setFormat("Calculating engine share...")
        self.disk_ratio_bar.setFixedHeight(18)
        self.disk_card.body_layout.addWidget(self.disk_ratio_bar)

        d_row = QHBoxLayout()
        d_recalc = AnimatedButton("Recalculate Disk Usage", "secondary", compact=True)
        d_recalc.clicked.connect(lambda: self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread))
        d_row.addWidget(d_recalc)
        d_row.addStretch(1)
        self.disk_card.body_layout.addLayout(d_row)
        lay.addWidget(self.disk_card)

        # 3. Environment Diagnostics Card
        self.env_card = CardFrame("Environment & Hardware Diagnostics", badge_text="CHECKING", badge_tone="muted")
        self.env_lbl = QLabel("")
        self.env_lbl.setObjectName("MonoPill")
        self.env_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.env_card.body_layout.addWidget(self.env_lbl)
        lay.addWidget(self.env_card)

        # 4. Optional AI API Integration Card
        cfg = self.backend.config
        self.api_card = CardFrame(
            "Optional AI API Integration",
            "Connect Gemini, OpenAI, or Ollama to clean messy notes into structured [GRAPH] / [TABLE] docs or transcribe diagram photos.",
            badge_text="OPTIONAL",
            badge_tone="muted",
        )
        api_form = QFormLayout()
        api_form.setSpacing(8)

        self.api_provider_cb = QComboBox()
        self.api_provider_cb.addItem("None (Fully Offline)", "")
        self.api_provider_cb.addItem("Google Gemini API", "gemini")
        self.api_provider_cb.addItem("OpenAI / Compatible API", "openai")
        self.api_provider_cb.addItem("Ollama (Local HTTP)", "ollama")
        p_idx = self.api_provider_cb.findData(cfg.get("api_provider", ""))
        if p_idx >= 0:
            self.api_provider_cb.setCurrentIndex(p_idx)
        self.api_provider_cb.currentIndexChanged.connect(self._on_provider_changed)

        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        self.api_key_e = QLineEdit(cfg.get("api_key", ""))
        self.api_key_e.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_e.setPlaceholderText("Paste API key (stored locally in .cache/gui_config.json)...")
        self.api_eye_btn = AnimatedButton("Show", "ghost", compact=True)
        self.api_eye_btn.clicked.connect(self._toggle_key_visibility)
        key_row.addWidget(self.api_key_e, 1)
        key_row.addWidget(self.api_eye_btn)

        self.api_model_e = QLineEdit(cfg.get("api_model", ""))
        self.api_model_e.setPlaceholderText("e.g. gemini-2.5-flash, gpt-4o-mini, llama3.2")

        self.api_base_e = QLineEdit(cfg.get("api_base_url", ""))
        self.api_base_e.setPlaceholderText("Optional custom endpoint (e.g. http://localhost:11434)")

        api_form.addRow("AI Provider:", self.api_provider_cb)
        api_form.addRow("API Key:", key_row)
        api_form.addRow("Model Name:", self.api_model_e)
        api_form.addRow("Base URL (Optional):", self.api_base_e)
        self.api_card.body_layout.addLayout(api_form)

        api_btns = QHBoxLayout()
        api_btns.setSpacing(8)
        b_save_api = AnimatedButton("Save API Settings", "primary")
        b_save_api.clicked.connect(self._save_api_settings)
        self.api_test_btn = AnimatedButton("Test Connection", "secondary")
        self.api_test_btn.clicked.connect(self._test_api_settings)
        b_clr_api = AnimatedButton("Clear Key", "ghost")
        b_clr_api.clicked.connect(self._clear_api_settings)
        api_btns.addWidget(b_save_api)
        api_btns.addWidget(self.api_test_btn)
        api_btns.addWidget(b_clr_api)
        api_btns.addStretch(1)
        self.api_card.body_layout.addLayout(api_btns)

        self.api_status_lbl = QLabel("")
        self.api_status_lbl.setObjectName("MutedText")
        self.api_status_lbl.setWordWrap(True)
        self.api_card.body_layout.addWidget(self.api_status_lbl)
        lay.addWidget(self.api_card)

        # 5. Option A Packages Card
        self.opt_a_card = CardFrame(
            "Option A: Personal Glyph Engine (~180 MB)",
            "Lightweight CPU libraries required for calibration sheet extraction, notebook rendering, and Graphs & Tables.",
            badge_text="...",
        )
        grid_a = QGridLayout()
        grid_a.setSpacing(8)
        for i, pkg in enumerate(["opencv-python", "pillow", "numpy", "scipy", "PyMuPDF", "matplotlib", "tqdm"]):
            pill = QLabel(f"• {pkg}: ?")
            pill.setObjectName("MonoPill")
            grid_a.addWidget(pill, i // 4, i % 4)
            self._pkg_pills[f"A:{pkg}"] = pill
        self.opt_a_card.body_layout.addLayout(grid_a)

        row_a = QHBoxLayout()
        btn_a = AnimatedButton("Download & Enable Option A", "primary")
        btn_a.clicked.connect(lambda: self._run_install("A", packages=True, weights=False))
        row_a.addWidget(btn_a)
        row_a.addStretch(1)
        self.opt_a_card.body_layout.addLayout(row_a)
        lay.addWidget(self.opt_a_card)

        # 6. Option B Packages Card
        self.opt_b_card = CardFrame(
            "Option B: DiffusionPen AI + TrOCR + PaddleOCR (~5+ GB)",
            "Download or enable Option B anytime later: PyTorch, PaddleOCR detector, TrOCR transcription, and DiffusionPen checkpoints.",
            badge_text="...",
        )

        cu_box = QFrame()
        cu_box.setObjectName("SubPanel")
        cu_l = QHBoxLayout(cu_box)
        cu_l.setContentsMargins(12, 8, 12, 8)
        cu_lbl = QLabel("PyTorch Compute Build:")
        cu_lbl.setObjectName("AccentHeading")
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
            pill.setObjectName("MonoPill")
            grid_b.addWidget(pill, i // 3, i % 3)
            self._pkg_pills[f"B:{pkg}"] = pill
        self.opt_b_card.body_layout.addLayout(grid_b)

        wl = QLabel("Pretrained Model Weights (download_weights.py):")
        wl.setObjectName("AccentHeading")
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
            pill.setObjectName("MonoPill")
            grid_w.addWidget(pill, i // 2, i % 2)
            self._weight_pills[key] = pill
        self.opt_b_card.body_layout.addLayout(grid_w)

        row_b = QHBoxLayout()
        row_b.setSpacing(8)
        b_full = AnimatedButton("Download & Enable Full Option B", "orange")
        b_full.clicked.connect(lambda: self._run_install("B", packages=True, weights=True))
        b_pkgs = AnimatedButton("Install Packages Only", "secondary")
        b_pkgs.clicked.connect(lambda: self._run_install("B", packages=True, weights=False))
        b_wts = AnimatedButton("Download Weights Only", "secondary")
        b_wts.clicked.connect(lambda: self._run_install("B", packages=False, weights=True))
        row_b.addWidget(b_full)
        row_b.addWidget(b_pkgs)
        row_b.addWidget(b_wts)
        row_b.addStretch(1)
        self.opt_b_card.body_layout.addLayout(row_b)
        lay.addWidget(self.opt_b_card)

        # 7. Workspace Maintenance Card
        f_card = CardFrame("Workspace Folders & Cache Maintenance")
        f_row1 = QHBoxLayout()
        f_row1.setSpacing(8)
        for label, rel in [
            ("Raw Assignments", "data/raw_assignments"),
            ("User Glyphs", "data/user_glyphs"),
            ("Blank Templates", "data/blank_templates"),
            ("Input Docs", "input_pdfs"),
            ("Output Pages", "output_pages"),
        ]:
            b = AnimatedButton(label, "secondary", compact=True)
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

        # 8. App Updates & OS Desktop Integration Card
        self.upd_card = CardFrame(
            f"App Updates & System Integration (v{APP_VERSION})",
            "Check GitHub Releases for newer builds or register a Linux desktop menu shortcut.",
            badge_text=f"v{APP_VERSION}",
            badge_tone="cyan",
        )
        self.upd_status_lbl = QLabel(f"Installed version: v{APP_VERSION}")
        self.upd_status_lbl.setObjectName("MutedText")
        self.upd_status_lbl.setWordWrap(True)
        self.upd_card.body_layout.addWidget(self.upd_status_lbl)

        u_row = QHBoxLayout()
        u_row.setSpacing(8)
        self.upd_check_btn = AnimatedButton("Check for Updates", "primary")
        self.upd_check_btn.clicked.connect(self._check_for_updates)
        self.upd_open_btn = AnimatedButton("Open Releases Page", "secondary")
        self.upd_open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self._latest_release_url)))
        u_row.addWidget(self.upd_check_btn)
        u_row.addWidget(self.upd_open_btn)
        if sys.platform.startswith("linux"):
            b_desk = AnimatedButton("Add to Linux App Menu (.desktop)", "secondary")
            b_desk.clicked.connect(self._install_linux_desktop)
            u_row.addWidget(b_desk)
        u_row.addStretch(1)
        self.upd_card.body_layout.addLayout(u_row)
        lay.addWidget(self.upd_card)
        lay.addStretch(1)

    def _on_theme_picked(self, theme_key: str):
        self.app.set_theme(theme_key)

    def _refresh_all_diagnostics(self):
        self.backend.refresh_hardware_async(self.app.trigger_refresh_from_thread)
        self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
        self.app.refresh_all_views()

    def _on_provider_changed(self):
        prov = str(self.api_provider_cb.currentData() or "")
        if prov and (not self.api_model_e.text().strip() or self.api_model_e.text().strip() in DEFAULT_MODELS.values()):
            self.api_model_e.setText(DEFAULT_MODELS.get(prov, ""))

    def _toggle_key_visibility(self):
        hidden = self.api_key_e.echoMode() == QLineEdit.EchoMode.Password
        self.api_key_e.setEchoMode(QLineEdit.EchoMode.Normal if hidden else QLineEdit.EchoMode.Password)
        self.api_eye_btn.setText("Hide" if hidden else "Show")

    def _save_api_settings(self):
        prov = str(self.api_provider_cb.currentData() or "")
        key = self.api_key_e.text().strip()
        model = self.api_model_e.text().strip() or DEFAULT_MODELS.get(prov, "")
        base = self.api_base_e.text().strip()
        self.backend.config.update({
            "api_provider": prov,
            "api_key": key,
            "api_model": model,
            "api_base_url": base,
        })
        self.backend.save_config()
        if prov:
            self.api_status_lbl.setText(f"Saved {prov} ({model}) locally.")
            self.api_status_lbl.setObjectName("SuccessText")
        else:
            self.api_status_lbl.setText("Offline mode selected (no API key active).")
            self.api_status_lbl.setObjectName("MutedText")
        self.api_status_lbl.style().unpolish(self.api_status_lbl)
        self.api_status_lbl.style().polish(self.api_status_lbl)
        self.app.refresh_all_views()

    def _clear_api_settings(self):
        self.api_provider_cb.setCurrentIndex(0)
        self.api_key_e.clear()
        self.api_model_e.clear()
        self.api_base_e.clear()
        self._save_api_settings()

    def _test_api_settings(self):
        self._save_api_settings()
        prov = str(self.api_provider_cb.currentData() or "")
        if not prov:
            QMessageBox.information(self, "Offline Mode", "Select Gemini, OpenAI, or Ollama first to test an API connection.")
            return
        key = self.api_key_e.text().strip()
        model = self.api_model_e.text().strip() or DEFAULT_MODELS.get(prov, "")
        base = self.api_base_e.text().strip()

        self.api_test_btn.setEnabled(False)
        self.api_status_lbl.setText("Testing API connection...")

        def worker():
            ok, msg = test_api_connection(prov, key, model, base)
            self._sig_api_test_done.emit(ok, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _on_api_test_done(self, ok: bool, msg: str):
        self.api_test_btn.setEnabled(True)
        self.api_status_lbl.setText(msg)
        self.api_status_lbl.setObjectName("SuccessText" if ok else "WarnText")
        self.api_status_lbl.style().unpolish(self.api_status_lbl)
        self.api_status_lbl.style().polish(self.api_status_lbl)
        if self.api_card.badge:
            self.api_card.badge.update_badge("CONNECTED" if ok else "ERROR", "green" if ok else "red")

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

        def done(_rc):
            self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
            self.app.refresh_all_views()

        self.app.run_background_task(f"Settings Install Option {opt}", job, done)

    def _clear_tools(self):
        tools_dir = self.backend.cache_dir / "tools"
        if tools_dir.exists():
            shutil.rmtree(tools_dir, ignore_errors=True)
            self.app.append_log(f"[Cleanup] Removed cached bootstrap tools in {tools_dir}")
        self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread)
        self.app.refresh_all_views()

    def _check_for_updates(self):
        self.upd_check_btn.setEnabled(False)
        self.upd_status_lbl.setText("Checking GitHub releases/latest...")

        def worker():
            has_upd, tag, url, msg = self.backend.check_latest_release()
            self._sig_update_done.emit(has_upd, tag, url, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _on_update_checked(self, has_upd: bool, tag: str, url: str, msg: str):
        self.upd_check_btn.setEnabled(True)
        self._latest_release_url = url or GITHUB_RELEASES_URL
        self.upd_status_lbl.setText(msg)
        self.upd_status_lbl.setObjectName("SuccessText" if not has_upd else "AccentHeading")
        self.upd_status_lbl.style().unpolish(self.upd_status_lbl)
        self.upd_status_lbl.style().polish(self.upd_status_lbl)
        if self.upd_card.badge:
            self.upd_card.badge.update_badge(f"NEW: {tag}" if has_upd else f"v{APP_VERSION}", "green" if not has_upd else "orange")

    def _install_linux_desktop(self):
        ok, path_str = self.backend.install_linux_desktop_shortcut()
        if ok:
            self.app.append_log(f"[Linux Desktop] Installed application menu entry: {path_str}")
            QMessageBox.information(self, "Desktop Shortcut Added", f"Added to your Linux App Menu cleanly:\n{path_str}")

    def _update_disk_ui(self, d: DiskUsageInfo):
        self.disk_a_kpi.set_stat(format_bytes(d.option_a_total), f"Pkgs {format_bytes(d.option_a_pkgs_bytes)} + Glyphs {format_bytes(d.option_a_data_bytes)}")
        self.disk_b_kpi.set_stat(format_bytes(d.option_b_total), f"DL {format_bytes(d.option_b_pkgs_bytes)} + Models {format_bytes(d.option_b_weights_bytes)}")
        self.disk_tpl_kpi.set_stat(format_bytes(d.templates_outputs_bytes), "Templates + docs + outputs")
        self.disk_tot_kpi.set_stat(format_bytes(d.total), "Total workspace storage")

        self.disk_ratio_bar.setStyleSheet(
            f"QProgressBar {{ background-color: {Palette.INPUT_BG}; border: 1px solid {Palette.BORDER}; border-radius: 9px; "
            f"color: {Palette.FOREGROUND}; font-size: 8.5pt; text-align: center; }}"
            f"QProgressBar::chunk {{ background-color: {Palette.ACCENT}; border-radius: 8px; }}"
        )
        engines_sum = d.option_a_total + d.option_b_total
        if engines_sum > 0:
            pct_b = int(round(100.0 * d.option_b_total / engines_sum))
            self.disk_ratio_bar.setValue(pct_b)
            self.disk_ratio_bar.setFormat(
                f"Option A: {format_bytes(d.option_a_total)}  |  Option B: {format_bytes(d.option_b_total)} ({pct_b}%)"
            )
        else:
            self.disk_ratio_bar.setValue(0)
            self.disk_ratio_bar.setFormat("No engine packages installed yet")

        if self.disk_card.badge:
            self.disk_card.badge.update_badge(format_bytes(d.total), "yellow" if d.total > 0 else "muted")

    def refresh_status(self, env: EnvStatus):
        cur_theme = self.backend.config.get("theme", "dark")
        for key, card in self._theme_cards.items():
            card.set_active(key == cur_theme)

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

        self._update_disk_ui(self.backend._cached_disk)

        prov = self.backend.config.get("api_provider", "")
        if self.api_card.badge:
            if prov and (self.backend.config.get("api_key", "") or prov == "ollama"):
                self.api_card.badge.update_badge(f"API: {prov.upper()}", "purple")
            else:
                self.api_card.badge.update_badge("OPTIONAL", "muted")

        for pkg, ok in env.option_a_modules.items():
            pill = self._pkg_pills.get(f"A:{pkg}")
            if pill:
                col = Palette.GREEN if ok else Palette.RED
                pill.setText(f"• {pkg}: {'OK' if ok else 'Missing'}")
                pill.setStyleSheet(
                    f"color: {col}; background-color: {Palette.INPUT_BG}; border: 1px solid {Palette.BORDER}; "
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
                    f"color: {col}; background-color: {Palette.INPUT_BG}; border: 1px solid {Palette.BORDER}; "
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
                    f"color: {col}; background-color: {Palette.INPUT_BG}; border: 1px solid {Palette.BORDER}; "
                    f"border-radius: 8px; padding: 6px 10px; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt;"
                )
        if self.opt_b_card.badge:
            if env.option_b_ready:
                self.opt_b_card.badge.update_badge("FULL READY", "green")
            elif env.option_b_packages_ready:
                self.opt_b_card.badge.update_badge("NEEDS WEIGHTS", "yellow")
            else:
                self.opt_b_card.badge.update_badge("ADD OPTION B", "orange")
