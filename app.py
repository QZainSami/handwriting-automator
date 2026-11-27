"""
Handwriting Automator — Fast Native Desktop Application (PySide6)
Single entry point for both `python app.py` and compiled `HandwritingAutomator.exe`.
"""

import os
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from gui.backend import AppBackend
from gui.theme import MONO_FONT, Palette, UI_FONT, apply_app_theme, apply_dark_titlebar
from gui.views_collect import CollectHandwritingView
from gui.views_diagrams import DsaDiagramStudioView
from gui.views_render import RenderStudioView
from gui.views_setup import SettingsView, WelcomeSetupView
from gui.views_templates import BlankTemplatesView
from gui.widgets import (
    AnimatedButton,
    AnimatedStackedWidget,
    ShimmerProgressBar,
    SlidingNavRail,
    StatusBadge,
)


class HandwritingAutomatorWindow(QMainWindow):
    """Fast-booting rounded studio shell with smooth animated view & drawer transitions."""

    _sig_log = Signal(str)
    _sig_task_done = Signal(str, int, object)
    _sig_refresh_hw = Signal()

    def __init__(self):
        super().__init__()
        self.backend = AppBackend()
        self._task_running = False
        self._log_visible = False
        self._view_keys: list[str] = ["setup", "collect", "templates", "render", "diagrams", "settings"]
        self._views: dict[str, QWidget] = {}

        self._sig_log.connect(self._write_log_line)
        self._sig_task_done.connect(self._on_task_finished)
        self._sig_refresh_hw.connect(self.refresh_all_views)

        self._configure_window()
        self._build_layout()
        self.refresh_all_views()

        env = self.backend.probe_environment()
        if not self.backend.config.get("setup_completed", False) or (not env.option_a_ready and not env.option_b_ready):
            self.show_view("setup", animate=False)
        elif env.total_glyphs == 0:
            self.show_view("collect", animate=False)
        else:
            self.show_view("render", animate=False)

        # Probe GPU / PyTorch CUDA asynchronously 40ms AFTER first frame paints cleanly
        QTimer.singleShot(40, lambda: self.backend.refresh_hardware_async(self.trigger_refresh_from_thread))

    def _configure_window(self):
        self.setWindowTitle("Handwriting Automator")
        self.resize(1300, 850)
        self.setMinimumSize(1060, 690)

        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        icon_path = base / "assets" / "app_icon.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        apply_dark_titlebar(self)

    def _build_layout(self):
        root_w = QWidget()
        root_lay = QVBoxLayout(root_w)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Left Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("SidePanel")
        sidebar.setFixedWidth(268)
        sb_l = QVBoxLayout(sidebar)
        sb_l.setContentsMargins(12, 18, 12, 12)
        sb_l.setSpacing(10)

        brand = QFrame()
        brand.setStyleSheet("background: transparent;")
        bl = QVBoxLayout(brand)
        bl.setContentsMargins(10, 4, 10, 8)
        bl.setSpacing(1)
        t1 = QLabel("HANDWRITING")
        t1.setStyleSheet(f"color: {Palette.PURPLE}; font-size: 11.5pt; font-weight: 700; letter-spacing: 1px; background: transparent;")
        t2 = QLabel("AUTOMATOR")
        t2.setStyleSheet(f"color: {Palette.PINK}; font-size: 19pt; font-weight: 800; background: transparent;")
        t3 = QLabel("Desktop Studio")
        t3.setStyleSheet(f"color: {Palette.MUTED_TEXT}; font-family: '{MONO_FONT}', monospace; font-size: 8.5pt; background: transparent;")
        bl.addWidget(t1)
        bl.addWidget(t2)
        bl.addWidget(t3)
        sb_l.addWidget(brand)

        div = QFrame()
        div.setFixedHeight(1)
        div.setStyleSheet(f"background-color: {Palette.BORDER};")
        sb_l.addWidget(div)

        nav_items = [
            ("setup", "Engine Setup Wizard", "Option A / Option B", "zap"),
            ("collect", "1. Handwriting & PDFs", "A-Z Sheet + Writings", "pen"),
            ("templates", "2. Blank Templates", "Optional Paper Photos", "layers"),
            ("render", "3. Render Assignment", "Write Out PDF / Docx", "file"),
            ("diagrams", "4. Graphs & Tables", "Trees, Graphs & Tables", "diagram"),
            ("settings", "Settings & Downloads", "Add Other Option Later", "settings"),
        ]
        self.nav_rail = SlidingNavRail(nav_items, sidebar)
        self.nav_rail.nav_selected.connect(self.show_view)
        sb_l.addWidget(self.nav_rail)
        sb_l.addStretch(1)

        # Environment Status Box in Sidebar
        env_box = QFrame()
        env_box.setObjectName("SubPanel")
        env_box.setStyleSheet(
            f"QFrame#SubPanel {{ background-color: {Palette.BACKGROUND}; border: 1px solid {Palette.BORDER}; border-radius: 12px; }}"
        )
        el = QVBoxLayout(env_box)
        el.setContentsMargins(12, 10, 12, 10)
        el.setSpacing(3)
        eh = QLabel("ENVIRONMENT STATUS")
        eh.setStyleSheet(f"color: {Palette.CYAN}; font-size: 8pt; font-weight: 700; background: transparent;")
        el.addWidget(eh)
        self.sb_opt_a = QLabel("Option A : ...")
        self.sb_opt_b = QLabel("Option B : ...")
        self.sb_glyphs = QLabel("Glyphs   : ...")
        self.sb_gpu = QLabel("Device   : ...")
        self.sb_gpu.setWordWrap(True)
        for lbl in (self.sb_opt_a, self.sb_opt_b, self.sb_glyphs, self.sb_gpu):
            lbl.setStyleSheet(f"font-family: '{MONO_FONT}', monospace; font-size: 8pt; background: transparent;")
            el.addWidget(lbl)
        sb_l.addWidget(env_box)

        body.addWidget(sidebar)

        # Stacked Animated Pages
        self.stack = AnimatedStackedWidget()
        self._views = {
            "setup": WelcomeSetupView(self.backend, self),
            "collect": CollectHandwritingView(self.backend, self),
            "templates": BlankTemplatesView(self.backend, self),
            "render": RenderStudioView(self.backend, self),
            "diagrams": DsaDiagramStudioView(self.backend, self),
            "settings": SettingsView(self.backend, self),
        }
        for key in self._view_keys:
            self.stack.addWidget(self._views[key])
        body.addWidget(self.stack, 1)

        root_lay.addLayout(body, 1)

        # Bottom Smoothly Collapsible Console Drawer
        drawer = QFrame()
        drawer.setObjectName("BottomDrawer")
        dl = QVBoxLayout(drawer)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("DrawerBar")
        bar_l = QHBoxLayout(bar)
        bar_l.setContentsMargins(14, 7, 14, 7)
        bar_l.setSpacing(10)

        self.task_badge = StatusBadge("IDLE", "muted")
        bar_l.addWidget(self.task_badge)

        self.task_lbl = QLabel("Ready.")
        self.task_lbl.setStyleSheet(f"color: {Palette.FOREGROUND}; font-size: 9.5pt; background: transparent;")
        bar_l.addWidget(self.task_lbl)

        self.progress = ShimmerProgressBar(bar)
        self.progress.hide()
        bar_l.addWidget(self.progress)

        bar_l.addStretch(1)

        self.cancel_btn = AnimatedButton("Cancel Task", "danger", compact=True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_task)
        bar_l.addWidget(self.cancel_btn)

        self.toggle_logs_btn = AnimatedButton("Show Logs", "ghost", compact=True)
        self.toggle_logs_btn.clicked.connect(self._toggle_logs)
        bar_l.addWidget(self.toggle_logs_btn)
        dl.addWidget(bar)

        self.log_console = QTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumHeight(0)
        self._drawer_anim = QPropertyAnimation(self.log_console, b"maximumHeight", self)
        self._drawer_anim.setDuration(200)
        self._drawer_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        dl.addWidget(self.log_console)

        root_lay.addWidget(drawer)
        self.setCentralWidget(root_w)

    def show_view(self, key: str, animate: bool = True):
        if key not in self._views:
            return
        idx = self._view_keys.index(key)
        if animate:
            self.stack.setCurrentIndexAnimated(idx)
        else:
            self.stack.setCurrentIndex(idx)
        self.nav_rail.set_active(key, animate=animate)

    def trigger_refresh_from_thread(self):
        self._sig_refresh_hw.emit()

    def refresh_all_views(self):
        env = self.backend.probe_environment()
        for view in self._views.values():
            if hasattr(view, "refresh_status"):
                view.refresh_status(env)

        self.sb_opt_a.setText(f"Option A : {'Ready' if env.option_a_ready else 'Not Installed'}")
        self.sb_opt_a.setStyleSheet(
            f"color: {Palette.GREEN if env.option_a_ready else Palette.YELLOW}; font-family: '{MONO_FONT}', monospace; font-size: 8pt; background: transparent;"
        )
        self.sb_opt_b.setText(f"Option B : {'Ready' if env.option_b_ready else ('Pkgs Only' if env.option_b_packages_ready else 'Optional')}")
        self.sb_opt_b.setStyleSheet(
            f"color: {Palette.GREEN if env.option_b_ready else (Palette.ORANGE if env.option_b_packages_ready else Palette.MUTED_TEXT)}; font-family: '{MONO_FONT}', monospace; font-size: 8pt; background: transparent;"
        )
        self.sb_glyphs.setText(f"Glyphs   : {env.total_glyphs} saved")
        self.sb_glyphs.setStyleSheet(
            f"color: {Palette.GREEN if env.total_glyphs >= 50 else Palette.YELLOW}; font-family: '{MONO_FONT}', monospace; font-size: 8pt; background: transparent;"
        )
        self.sb_gpu.setText(f"Device   : {env.gpu_name}")
        self.sb_gpu.setStyleSheet(
            f"color: {Palette.CYAN if env.has_nvidia_gpu else Palette.MUTED_TEXT}; font-family: '{MONO_FONT}', monospace; font-size: 8pt; background: transparent;"
        )

        self.nav_rail.set_dot("setup", Palette.GREEN if (env.option_a_ready or env.option_b_ready) else Palette.YELLOW)
        self.nav_rail.set_dot("collect", Palette.GREEN if (env.total_glyphs >= 50 or env.processed_words_count > 0) else Palette.ORANGE)
        self.nav_rail.set_dot("templates", Palette.GREEN if env.templates_count > 0 else Palette.CYAN)
        self.nav_rail.set_dot("render", Palette.GREEN if env.output_pdfs_count > 0 else (Palette.PURPLE if env.input_docs_count > 0 else Palette.COMMENT))
        self.nav_rail.set_dot("diagrams", Palette.PINK)
        self.nav_rail.set_dot("settings", Palette.CYAN)

    def append_log(self, line: str):
        self._sig_log.emit(line)

    def _write_log_line(self, line: str):
        low = line.lower()
        color = Palette.FOREGROUND
        if line.startswith("$ "):
            color = Palette.PURPLE
        elif any(t in low for t in ("[error]", "traceback", "failed", "exception")):
            color = Palette.RED
        elif any(t in low for t in ("[warning]", "warning:")):
            color = Palette.ORANGE
        elif any(t in low for t in ("[success]", "[done]", "[ok]", "passed", "successfully")):
            color = Palette.GREEN
        elif line.startswith("==="):
            color = Palette.CYAN

        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        cursor = self.log_console.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(line + "\n", fmt)
        self.log_console.setTextCursor(cursor)
        self.log_console.ensureCursorVisible()

    def _set_logs_open(self, open_drawer: bool):
        if self._log_visible == open_drawer:
            return
        self._log_visible = open_drawer
        self.toggle_logs_btn.setText("Hide Logs" if open_drawer else "Show Logs")
        self._drawer_anim.stop()
        self._drawer_anim.setStartValue(self.log_console.maximumHeight())
        self._drawer_anim.setEndValue(168 if open_drawer else 0)
        self._drawer_anim.start()

    def _toggle_logs(self):
        self._set_logs_open(not self._log_visible)

    def run_background_task(self, title: str, fn, on_done=None):
        if self._task_running:
            QMessageBox.information(self, "Task Busy", "Another task is running. Wait for completion or click Cancel Task.")
            return

        self._task_running = True
        self.task_badge.update_badge("RUNNING", "purple")
        self.task_lbl.setText(title)
        self.task_lbl.setStyleSheet(f"color: {Palette.CYAN}; font-size: 9.5pt; background: transparent;")
        self.cancel_btn.setEnabled(True)
        self.progress.start()
        self._set_logs_open(True)
        self._write_log_line(f"=== Started: {title} ===")

        def worker():
            rc = 1
            try:
                rc = int(fn(self.append_log))
            except Exception as exc:
                self.append_log(f"[Error] {exc}")
                rc = 1
            self._sig_task_done.emit(title, rc, on_done)

        threading.Thread(target=worker, daemon=True).start()

    def _on_task_finished(self, title: str, rc: int, on_done):
        self._task_running = False
        self.progress.stop()
        self.cancel_btn.setEnabled(False)
        if rc == 0:
            self.task_badge.update_badge("COMPLETE", "green")
            self.task_lbl.setText(f"{title} — Finished")
            self.task_lbl.setStyleSheet(f"color: {Palette.GREEN}; font-size: 9.5pt; background: transparent;")
            self._write_log_line(f"=== Completed: {title} ===")
        else:
            self.task_badge.update_badge("FAILED", "red")
            self.task_lbl.setText(f"{title} — Exited ({rc})")
            self.task_lbl.setStyleSheet(f"color: {Palette.RED}; font-size: 9.5pt; background: transparent;")
            self._write_log_line(f"=== Exited with code {rc}: {title} ===")
        if on_done:
            on_done(rc)

    def _cancel_task(self):
        if self.backend.cancel_active_task():
            self.append_log("[Warning] Task cancellation requested by user.")

    def closeEvent(self, event):
        if self._task_running:
            res = QMessageBox.question(self, "Exit Application", "A background task is running. Cancel it and exit?")
            if res != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.backend.cancel_active_task()
        event.accept()


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    apply_app_theme(app)
    win = HandwritingAutomatorWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
