"""
Dashboard / Engine Setup Wizard & Settings Views (Dark, Dracula & Light theme aware).
- Minimalist MailVet-inspired KPI metric row + clean engine selector (instant live switch)
- Settings: Appearance Theme Picker (Dark / Dracula / Light), Disk Space Breakdown, AI API, Option Downloads
"""

import shutil
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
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


class TransferStorageDialog(QDialog):
    """Modal wizard to relocate everything (.venv, weights, data & C: caches) cleanly to another folder/drive."""

    def __init__(self, backend: AppBackend, app_ctrl, initial_dest: str = "", parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self.setWindowTitle("Transfer Handwriting Automator Storage & C: Caches")
        self.resize(690, 520)

        c_info = self.backend.detect_c_drive_caches()
        ws = self.backend.workspace
        free_cur = self.backend.get_free_drive_bytes(ws)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        hdr = QLabel("Move Workspace & Reclaim C: Drive Space")
        hdr.setObjectName("PageTitle")
        hdr.setStyleSheet("font-size: 14pt; background: transparent;")
        lay.addWidget(hdr)

        sub = QLabel(
            "Choose a folder on another drive (e.g. D:\\HandwritingAutomator). "
            "All Python packages (.venv), AI models, glyphs, blank templates, outputs, and caches will transfer and stay 100% inside that folder."
        )
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        cur_box = QFrame()
        cur_box.setObjectName("SubPanel")
        c_l = QVBoxLayout(cur_box)
        c_l.setContentsMargins(12, 10, 12, 10)
        c_l.setSpacing(4)
        c_l.addWidget(QLabel(f"Current Workspace : {ws}  ({format_bytes(free_cur)} free)"))

        c_lines = []
        if c_info["hf_bytes"] > 0:
            c_lines.append(f"HF / Paddle / Torch models on C: {format_bytes(c_info['hf_bytes'])}")
        if c_info["tools_bytes"] > 0:
            c_lines.append(f"uv / pip caches on C: {format_bytes(c_info['tools_bytes'])}")
        c_summary = "  |  ".join(c_lines) if c_lines else "0 B app caches remaining on C: drive"
        c_lbl = QLabel(f"Detected on C:     {c_summary}")
        c_lbl.setObjectName("AccentHeading" if c_info["total_bytes"] > 0 else "SuccessText")
        c_lbl.setWordWrap(True)
        c_l.addWidget(c_lbl)
        lay.addWidget(cur_box)

        dest_lbl = QLabel("Destination Install & Storage Folder:")
        dest_lbl.setObjectName("AccentHeading")
        lay.addWidget(dest_lbl)

        row_d = QHBoxLayout()
        row_d.setSpacing(8)
        self.dest_e = QLineEdit(initial_dest or str(ws))
        self.dest_e.textChanged.connect(self._update_dest_free)
        b_br = AnimatedButton("Browse Drive / Folder...", "secondary")
        b_br.clicked.connect(self._browse_dest)
        b_cur = AnimatedButton("Use Current Folder (Move C: Only)", "ghost", compact=True)
        b_cur.clicked.connect(lambda: self.dest_e.setText(str(ws)))
        row_d.addWidget(self.dest_e, 1)
        row_d.addWidget(b_br)
        lay.addLayout(row_d)

        info_row = QHBoxLayout()
        self.free_lbl = QLabel("")
        self.free_lbl.setObjectName("MutedText")
        info_row.addWidget(self.free_lbl, 1)
        info_row.addWidget(b_cur)
        lay.addLayout(info_row)

        opts_box = QFrame()
        opts_box.setObjectName("SubPanel")
        o_l = QVBoxLayout(opts_box)
        o_l.setContentsMargins(12, 10, 12, 10)
        o_l.setSpacing(8)

        self.chk_venv = QCheckBox("Transfer Python environment (.venv) & rebind Python runtime inside target folder")
        self.chk_venv.setChecked(True)
        self.chk_hf = QCheckBox(
            f"Move Handwriting Automator HF / Paddle / Torch models off C: ({format_bytes(c_info['hf_bytes'])}) — leaves other AI apps untouched"
        )
        self.chk_hf.setChecked(c_info["hf_bytes"] > 0)
        self.chk_tools = QCheckBox(
            f"Clean uv / pip package caches on C: ({format_bytes(c_info['tools_bytes'])}) after copying Python runtime"
        )
        self.chk_tools.setChecked(c_info["tools_bytes"] > 0)
        self.chk_cleanup = QCheckBox("Remove old heavy copies (.venv / DiffusionPen weights / .cache / data) from source after verified copy")
        self.chk_cleanup.setChecked(True)
        for chk in (self.chk_venv, self.chk_hf, self.chk_tools, self.chk_cleanup):
            chk.setStyleSheet("background: transparent;")
            o_l.addWidget(chk)
        lay.addWidget(opts_box)

        lay.addStretch(1)

        bot = QHBoxLayout()
        bot.addStretch(1)
        b_cancel = AnimatedButton("Cancel", "secondary")
        b_cancel.clicked.connect(self.reject)
        self.start_btn = AnimatedButton("Start Verified Transfer", "success")
        self.start_btn.clicked.connect(self._on_start)
        bot.addWidget(b_cancel)
        bot.addWidget(self.start_btn)
        lay.addLayout(bot)

        self._update_dest_free()

    def _browse_dest(self):
        cur = Path(self.dest_e.text().strip() or str(self.backend.workspace))
        start_dir = str(cur.parent if cur.parent.exists() else cur)
        chosen = QFileDialog.getExistingDirectory(self, "Select Destination Folder (e.g. D:\\HandwritingAutomator)", start_dir)
        if chosen:
            p = Path(chosen)
            # If user clicked a bare drive root like D:\, suggest D:\HandwritingAutomator
            if p.parent == p:
                p = p / "HandwritingAutomator"
            self.dest_e.setText(str(p))

    def _update_dest_free(self):
        raw = self.dest_e.text().strip()
        if not raw:
            self.free_lbl.setText("Enter or browse a destination folder.")
            return
        free_b = self.backend.get_free_drive_bytes(Path(raw))
        same = Path(raw).expanduser().resolve() == self.backend.workspace.resolve()
        self.chk_cleanup.setEnabled(not same)
        if free_b > 0:
            self.free_lbl.setText(f"Free space on target drive: {format_bytes(free_b)}" + (" (C: caches -> Workspace)" if same else ""))
        else:
            self.free_lbl.setText("Target drive free space will be checked on transfer.")

    def _on_start(self):
        dest_str = self.dest_e.text().strip()
        if not dest_str:
            QMessageBox.warning(self, "Missing Folder", "Select a valid destination folder.")
            return
        self.accepted_options = {
            "target_dir": Path(dest_str).expanduser().resolve(),
            "include_venv": self.chk_venv.isChecked(),
            "migrate_c_caches": self.chk_hf.isChecked(),
            "clean_c_tool_caches": self.chk_tools.isChecked(),
            "remove_old_heavy": self.chk_cleanup.isChecked(),
        }
        self.accept()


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
        self._b_was_unlocked = "B" in self.backend.config.get("active_options", [])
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

        # Install & Storage Location Card right below Option A/B (immediately visible on Setup!)
        self.storage_card = CardFrame(
            "Install & Cache Location (Zero C: Cache)",
            "Choose which drive/folder holds Python (.venv), ~5 GB AI models, caches, glyphs & outputs. Existing installs can be transferred cleanly.",
            badge_text="CONTAINED",
            badge_tone="green",
        )
        st_row = QHBoxLayout()
        st_row.setSpacing(8)
        self.storage_path_e = QLineEdit(str(self.backend.workspace))
        self.storage_path_e.setReadOnly(True)
        self.storage_path_e.setStyleSheet(f"font-family: '{MONO_FONT}', monospace; font-size: 9pt;")
        st_row.addWidget(self.storage_path_e, 1)
        self.storage_card.body_layout.addLayout(st_row)

        st_btn_row = QHBoxLayout()
        st_btn_row.setSpacing(8)
        self.choose_dir_btn = AnimatedButton("Choose Install Folder...", "secondary")
        self.choose_dir_btn.clicked.connect(self._on_choose_install_folder)
        self.transfer_btn = AnimatedButton("Transfer / Move Everything...", "secondary")
        self.transfer_btn.clicked.connect(self._open_transfer_dialog)
        self.reset_dir_btn = AnimatedButton("Reset to App Folder", "ghost", compact=True)
        self.reset_dir_btn.setToolTip("Reset install location back inside the Handwriting Automator folder")
        self.reset_dir_btn.clicked.connect(self._on_reset_app_folder)
        st_btn_row.addWidget(self.choose_dir_btn)
        st_btn_row.addWidget(self.transfer_btn)
        st_btn_row.addWidget(self.reset_dir_btn)
        st_btn_row.addStretch(1)
        self.storage_card.body_layout.addLayout(st_btn_row)

        self.storage_hint_lbl = QLabel("")
        self.storage_hint_lbl.setObjectName("MutedText")
        self.storage_hint_lbl.setWordWrap(True)
        self.storage_card.body_layout.addWidget(self.storage_hint_lbl)
        lay.addWidget(self.storage_card)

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
        self.radio_xpu = QRadioButton("Intel Arc GPU (XPU)")
        self.radio_cpu = QRadioButton("CPU Only")
        self.gpu_group.addButton(self.radio_cuda)
        self.gpu_group.addButton(self.radio_xpu)
        self.gpu_group.addButton(self.radio_cpu)
        sub_l.addWidget(self.radio_cuda)
        sub_l.addWidget(self.radio_xpu)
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
        self.radio_xpu.toggled.connect(lambda on: on and self._set_torch_variant("xpu"))
        self.radio_cpu.toggled.connect(lambda on: on and self._set_torch_variant("cpu"))
        self.card_a.mouseReleaseEvent = lambda _e: self.radio_a.setChecked(True)
        self.card_b.mouseReleaseEvent = lambda _e: self.radio_b.setChecked(True)

        self._sync_radios()

    def _sync_radios(self):
        for r in (self.radio_a, self.radio_b, self.radio_both, self.radio_cuda, self.radio_xpu, self.radio_cpu):
            r.blockSignals(True)
        self.radio_a.setChecked(self._selected_opt == "A")
        self.radio_b.setChecked(self._selected_opt == "B")
        self.radio_both.setChecked(self._selected_opt == "BOTH")
        self.radio_cuda.setChecked(self._torch_variant == "cuda124")
        self.radio_xpu.setChecked(self._torch_variant == "xpu")
        self.radio_cpu.setChecked(self._torch_variant == "cpu")
        for r in (self.radio_a, self.radio_b, self.radio_both, self.radio_cuda, self.radio_xpu, self.radio_cpu):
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
            b_allowed = self._b_was_unlocked or ("B" in self.backend.config.get("active_options", []))
            if opt in ("B", "BOTH") and not b_allowed:
                opt_lbl = "A + B" if opt == "BOTH" else opt
                self.install_btn.setText(f"Download & Set Up Option {opt_lbl}")
                self.install_btn.set_variant("success")
                self.continue_btn.setText("Skip / Explore App ->")
                self.continue_btn.set_variant("primary")
                self.status_lbl.setText(f"Selected: Option {opt_lbl} (Download needed)")
                self.status_lbl.setObjectName("WarnText")
                self.status_lbl.style().unpolish(self.status_lbl)
                self.status_lbl.style().polish(self.status_lbl)
                return
            self.backend.config["selected_option"] = opt
            self.backend.config["pytorch_variant"] = self._torch_variant
            self.backend.config["active_options"] = ["A", "B"] if opt == "BOTH" else [opt]
            if opt == "A":
                self.backend.config["last_engine"] = "glyph"
            elif opt == "B":
                self.backend.config["last_engine"] = "diffusion"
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
    def _compact_hw_label(gpu_name: str, has_gpu: bool, vendor: str = "cpu") -> str:
        low = (gpu_name or "").lower()
        if vendor == "intel_arc" or "arc" in low:
            cleaned = gpu_name.replace("(R)", "").replace("(TM)", "").replace("Intel ", "").replace(" GPU", "").replace(" (Intel XPU)", "").strip()
            return f"GPU: {cleaned[:20]} (XPU)"
        if not has_gpu and vendor in ("intel_igpu", "amd") and gpu_name and "cpu only" not in low:
            cleaned = gpu_name.replace("(R)", "").replace("(TM)", "").strip()
            return f"GPU: {cleaned[:24]}"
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
        if env.show_option_b or env.option_b_ready:
            self._b_was_unlocked = True
        has_accel = bool(env.has_nvidia_gpu or getattr(env, "has_accel_gpu", False))
        vendor = getattr(env, "gpu_vendor", "nvidia" if env.has_nvidia_gpu else "cpu")
        short_hw = self._compact_hw_label(env.gpu_name, has_accel, vendor=vendor)
        badge_tone = "green" if has_accel else ("cyan" if vendor in ("intel_igpu", "amd") else "orange")
        self.hw_badge.update_badge(short_hw, badge_tone)
        self.hw_badge.setToolTip(env.gpu_name)
        if not self.backend.config.get("setup_completed") and vendor in ("nvidia", "intel_arc", "cpu", "intel_igpu", "amd"):
            rec = env.recommended_pytorch_variant
            if rec != self._torch_variant:
                self._torch_variant = rec
                self._sync_radios()

        # Update KPI row
        self.kpi_glyphs.set_stat(str(env.total_glyphs), f"{env.custom_word_count} custom words")
        self.kpi_tpls.set_stat(str(env.templates_count), "Blank ruled pages")
        self.kpi_docs.set_stat(str(env.input_docs_count), f"{env.output_pdfs_count} output PDF(s)")
        last_eng = str(self.backend.config.get("last_engine", "glyph")).lower()
        if env.show_option_b and not env.show_option_a:
            using_opt_b = True
        elif env.show_option_a and env.show_option_b and env.option_b_ready:
            using_opt_b = (last_eng == "diffusion")
        else:
            using_opt_b = False
        eng_str = "Option A + B" if (env.show_option_a and env.show_option_b) else ("Option B" if env.show_option_b else "Option A")
        self.kpi_engine.set_stat(eng_str, f"Active: {'Option B' if using_opt_b else 'Option A'} · {short_hw}")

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

        # Refresh Install & Cache Storage Location indicator
        self.storage_path_e.setText(str(env.workspace))
        free_txt = format_bytes(env.free_drive_bytes) if env.free_drive_bytes > 0 else "Unknown"
        self.reset_dir_btn.setVisible(env.workspace.resolve() != self.backend.app_root.resolve())
        if env.c_drive_cache_bytes > 0:
            if self.storage_card.badge:
                self.storage_card.badge.update_badge(f"{format_bytes(env.c_drive_cache_bytes)} ON C:", "orange")
            self.storage_hint_lbl.setText(
                f"Target Drive Free: {free_txt}  |  Detected {format_bytes(env.c_drive_cache_bytes)} of older HF / uv / pip caches on C: — click 'Transfer / Move Everything...' to pull them here."
            )
            self.storage_hint_lbl.setObjectName("WarnText")
        else:
            if self.storage_card.badge:
                self.storage_card.badge.update_badge(f"{free_txt} FREE", "green")
            self.storage_hint_lbl.setText(
                f"Target Drive Free: {free_txt}  |  Zero C: cache mode active — .venv, models, uv/pip wheels, temp & outputs all live inside this folder."
            )
            self.storage_hint_lbl.setObjectName("SuccessText")
        self.storage_hint_lbl.style().unpolish(self.storage_hint_lbl)
        self.storage_hint_lbl.style().polish(self.storage_hint_lbl)

    def _has_existing_data_or_env(self, env: EnvStatus) -> bool:
        return bool(
            env.option_a_ready
            or env.option_b_packages_ready
            or env.option_b_weights_ready
            or env.total_glyphs > 0
            or env.templates_count > 0
            or env.c_drive_cache_bytes > 0
            or (self.backend.workspace / ".venv").exists()
        )

    def _on_choose_install_folder(self):
        cur = self.backend.workspace
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose Install & Cache Folder (Any Drive)",
            str(cur.parent if cur.parent.exists() else cur),
        )
        if not chosen:
            return
        dest = Path(chosen)
        if dest.parent == dest:
            dest = dest / "HandwritingAutomator"
        env = self.backend.probe_environment()
        if self._has_existing_data_or_env(env):
            self._open_transfer_dialog(initial_dest=str(dest))
            return
        rc = self.backend.set_install_location(dest, log=self.app.append_log)
        if rc == 0:
            self.app.append_log(f"[Setup] Storage & install folder set to: {dest}")
            self.app.on_workspace_switched()

    def _on_reset_app_folder(self):
        target = self.backend.app_root
        env = self.backend.probe_environment()
        if self._has_existing_data_or_env(env):
            self._open_transfer_dialog(initial_dest=str(target))
            return
        self.backend.set_install_location(target, log=self.app.append_log)
        self.app.on_workspace_switched()

    def _open_transfer_dialog(self, _checked=False, initial_dest: str = ""):
        dlg = TransferStorageDialog(self.backend, self.app, initial_dest=initial_dest, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        opts = dlg.accepted_options
        self.app.run_background_task(
            "Transfer Storage & Free C:",
            lambda log: self.backend.transfer_workspace(
                target_dir=opts["target_dir"],
                migrate_c_caches=opts["migrate_c_caches"],
                clean_c_tool_caches=opts["clean_c_tool_caches"],
                remove_old_heavy=opts["remove_old_heavy"],
                include_venv=opts["include_venv"],
                log=log,
            ),
            lambda _rc: self.app.on_workspace_switched(),
        )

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
        b_allowed = self._b_was_unlocked or ("B" in self.backend.config.get("active_options", []))
        eff_opt = self._selected_opt if (self._selected_opt == "A" or b_allowed) else "A"
        self.backend.config["setup_completed"] = True
        self.backend.config["selected_option"] = eff_opt
        if eff_opt == "BOTH":
            self.backend.config["active_options"] = ["A", "B"]
        else:
            self.backend.config["active_options"] = [eff_opt]
            self.backend.config["last_engine"] = "diffusion" if eff_opt == "B" else "glyph"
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

        # Storage Relocation & C-Drive Cache Reclamation panel
        reloc_box = QFrame()
        reloc_box.setObjectName("SubPanel")
        rl_l = QVBoxLayout(reloc_box)
        rl_l.setContentsMargins(12, 10, 12, 10)
        rl_l.setSpacing(6)

        rl_top = QHBoxLayout()
        rl_top.setSpacing(8)
        self.storage_loc_lbl = QLabel(f"Install Folder: {self.backend.workspace}")
        self.storage_loc_lbl.setObjectName("MonoPill")
        self.storage_loc_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.c_cache_badge = StatusBadge("Checking C: caches...", "muted")
        rl_top.addWidget(self.storage_loc_lbl, 1)
        rl_top.addWidget(self.c_cache_badge)
        rl_l.addLayout(rl_top)

        self.c_cache_desc = QLabel("All caches, .venv packages, AI weights & temp files live inside your selected install folder.")
        self.c_cache_desc.setObjectName("MutedText")
        self.c_cache_desc.setWordWrap(True)
        rl_l.addWidget(self.c_cache_desc)
        self.disk_card.body_layout.addWidget(reloc_box)

        d_row = QHBoxLayout()
        d_row.setSpacing(8)
        self.move_ws_btn = AnimatedButton("Move Everything to Another Drive...", "primary")
        self.move_ws_btn.clicked.connect(self._open_transfer_dialog)
        self.pull_c_btn = AnimatedButton("Transfer C: Caches Here", "secondary")
        self.pull_c_btn.clicked.connect(self._transfer_c_caches_here)
        d_recalc = AnimatedButton("Recalculate Disk Usage", "ghost", compact=True)
        d_recalc.clicked.connect(lambda: self.backend.refresh_disk_async(self.app.trigger_refresh_from_thread))
        d_row.addWidget(self.move_ws_btn)
        d_row.addWidget(self.pull_c_btn)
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
        self.xpu_r = QRadioButton("Intel Arc (XPU)")
        self.cpu_r = QRadioButton("CPU Only")
        self.cuda_r.setChecked(self._torch_variant == "cuda124")
        self.xpu_r.setChecked(self._torch_variant == "xpu")
        self.cpu_r.setChecked(self._torch_variant == "cpu")
        self.cuda_r.toggled.connect(lambda on: on and setattr(self, "_torch_variant", "cuda124"))
        self.xpu_r.toggled.connect(lambda on: on and setattr(self, "_torch_variant", "xpu"))
        self.cpu_r.toggled.connect(lambda on: on and setattr(self, "_torch_variant", "cpu"))
        cu_l.addWidget(self.cuda_r)
        cu_l.addWidget(self.xpu_r)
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
        self.eval_b_btn = AnimatedButton("Evaluate Model Quality...", "secondary")
        self.eval_b_btn.clicked.connect(self._open_eval_dialog)
        row_b.addWidget(b_full)
        row_b.addWidget(b_pkgs)
        row_b.addWidget(b_wts)
        row_b.addWidget(self.eval_b_btn)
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

    def _open_eval_dialog(self):
        from gui.views_eval import OptionBEvalDialog
        dlg = OptionBEvalDialog(self.backend, self.app, parent=self)
        dlg.exec()

    def _open_transfer_dialog(self):
        dlg = TransferStorageDialog(self.backend, self.app, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        opts = dlg.accepted_options
        self.app.run_background_task(
            "Transfer Storage & Free C:",
            lambda log: self.backend.transfer_workspace(
                target_dir=opts["target_dir"],
                migrate_c_caches=opts["migrate_c_caches"],
                clean_c_tool_caches=opts["clean_c_tool_caches"],
                remove_old_heavy=opts["remove_old_heavy"],
                include_venv=opts["include_venv"],
                log=log,
            ),
            lambda _rc: self.app.on_workspace_switched(),
        )

    def _transfer_c_caches_here(self):
        c_info = self.backend.detect_c_drive_caches()
        if c_info["total_bytes"] <= 0:
            QMessageBox.information(self, "Already Clean", "No leftover Handwriting Automator caches were found on C:.")
            return
        msg = (
            f"Transfer & clean {format_bytes(c_info['total_bytes'])} from C: into:\n{self.backend.workspace}\n\n"
            f"• HuggingFace / Paddle / Torch models: {format_bytes(c_info['hf_bytes'])}\n"
            f"• uv / pip package caches: {format_bytes(c_info['tools_bytes'])}\n\n"
            "Unrelated AI models (e.g. Whisper) on C: will NOT be touched."
        )
        if QMessageBox.question(self, "Transfer C: Caches Into Workspace", msg) != QMessageBox.StandardButton.Yes:
            return
        self.app.run_background_task(
            "Migrate C: Caches Here",
            lambda log: self.backend.transfer_c_caches_into_workspace(clean_tool_caches=True, log=log),
            lambda _rc: self.app.on_workspace_switched(),
        )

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

        free_txt = format_bytes(d.free_drive_bytes) if d.free_drive_bytes > 0 else "..."
        self.storage_loc_lbl.setText(f"Install Folder: {self.backend.workspace}  ({free_txt} free)")
        if d.c_drive_cache_bytes > 0:
            self.c_cache_badge.update_badge(f"{format_bytes(d.c_drive_cache_bytes)} ON C:", "orange")
            self.c_cache_desc.setText(
                f"Detected on C: -> Models: {format_bytes(d.c_drive_hf_bytes)} | uv/pip cache: {format_bytes(d.c_drive_tools_bytes)}. "
                "Click 'Transfer C: Caches Here' or 'Move Everything...' to move off C: cleanly."
            )
            self.pull_c_btn.setEnabled(True)
        else:
            self.c_cache_badge.update_badge("0 B ON C: (CONTAINED)", "green")
            self.c_cache_desc.setText("Zero Handwriting Automator caches on C: — everything lives inside your selected install folder.")
            self.pull_c_btn.setEnabled(False)

    def refresh_status(self, env: EnvStatus):
        cur_theme = self.backend.config.get("theme", "dark")
        for key, card in self._theme_cards.items():
            card.set_active(key == cur_theme)

        venv_s = str(env.venv_python) if env.venv_python else "Not created yet (auto-creates on setup)"
        uv_s = str(env.uv_path) if env.uv_path else "Auto-downloads when needed"
        accel_txt = "CUDA" if env.torch_cuda_ready else ("XPU" if getattr(env, "torch_xpu_ready", False) else "No")
        has_accel = bool(env.has_nvidia_gpu or getattr(env, "has_accel_gpu", False))
        self.env_lbl.setText(
            f"Workspace Root : {env.workspace}\n"
            f"Python (.venv) : {venv_s}\n"
            f"uv Installer   : {uv_s}\n"
            f"Hardware GPU   : {env.gpu_name}  |  PyTorch GPU Ready: {accel_txt}"
        )
        if self.env_card.badge:
            if env.torch_cuda_ready:
                b_txt, b_tone = "CUDA ACTIVE", "green"
            elif getattr(env, "torch_xpu_ready", False):
                b_txt, b_tone = "INTEL XPU ACTIVE", "green"
            elif has_accel:
                b_txt, b_tone = "GPU PRESENT", "cyan"
            else:
                b_txt, b_tone = "CPU MODE", "cyan"
            self.env_card.badge.update_badge(b_txt, b_tone)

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
