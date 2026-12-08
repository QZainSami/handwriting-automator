"""
Handwriting Automator — Fast Native Desktop Application (PySide6)
Single entry point for both `python app.py` and compiled `HandwritingAutomator.exe` / Linux binary.
"""

import sys
import threading
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QPixmap, QTextCharFormat, QTextCursor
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

from gui.backend import AppBackend, apply_contained_env, resolve_workspace_root
from gui.theme import MONO_FONT, Palette, UI_FONT, apply_app_theme, apply_dark_titlebar
from gui.views_collect import CollectHandwritingView
from gui.views_render import RenderStudioView
from gui.views_setup import SettingsView, WelcomeSetupView
from gui.views_templates import BlankTemplatesView
from gui.widgets import (
    AnimatedButton,
    AnimatedStackedWidget,
    KpiStatCard,
    SegmentedPills,
    ShimmerProgressBar,
    SideNavButton,
    SlidingNavRail,
    StatusBadge,
)


SIDEBAR_FULL_WIDTH = 236


class HandwritingAutomatorWindow(QMainWindow):
    """Modern desktop studio shell inspired by minimal dark SaaS workspaces, supporting Dark, Dracula & Light themes."""

    _sig_log = Signal(str)
    _sig_task_done = Signal(str, int, object)
    _sig_refresh_hw = Signal()
    _sig_progress = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.backend = AppBackend()
        self._task_running = False
        self._active_task_title = ""
        self._log_visible = False
        self._sidebar_visible = True
        self._view_keys: list[str] = ["setup", "collect", "templates", "render", "settings"]
        self._view_titles = {
            "setup": "Dashboard & Engine Setup",
            "collect": "Handwriting & Custom Variations",
            "templates": "Blank Templates & Page Order",
            "render": "Render Studio",
            "settings": "Settings, Themes & Disk Usage",
        }
        self._views: dict[str, QWidget] = {}

        # Ensure app palette matches saved theme immediately before building child widgets
        qapp = QApplication.instance()
        if qapp is not None:
            apply_app_theme(qapp, self.backend.config.get("theme", "dark"), window=self)

        self._sig_log.connect(self._write_log_line)
        self._sig_task_done.connect(self._on_task_finished)
        self._sig_refresh_hw.connect(self.refresh_all_views)
        self._sig_progress.connect(self._on_task_progress)
        self.backend.set_progress_callback(lambda pct, info: self._sig_progress.emit(pct, info))

        self._configure_window()
        self._build_layout()
        self.refresh_all_views()

        env = self.backend.probe_environment()
        if not self.backend.config.get("setup_completed", False) or (not env.option_a_ready and not env.option_b_ready):
            self.show_view("setup", animate=False)
        elif env.total_glyphs == 0 and env.show_option_a:
            self.show_view("collect", animate=False)
        elif env.option_b_ready and env.processed_words_count == 0 and not env.show_option_a:
            self.show_view("collect", animate=False)
        else:
            self.show_view("render", animate=False)

        QTimer.singleShot(40, lambda: self.backend.refresh_hardware_async(self.trigger_refresh_from_thread))
        QTimer.singleShot(120, lambda: self.backend.refresh_disk_async(self.trigger_refresh_from_thread))

    def _configure_window(self):
        self.setWindowTitle("Handwriting Automator")
        self._did_initial_show_clamp = False

        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        for icon_name in ("app_icon.ico", "app_icon.png"):
            icon_path = base / "assets" / icon_name
            if icon_path.exists():
                self.setWindowIcon(QIcon(str(icon_path)))
                break

        self.clamp_and_center_to_screen(center=True)

    def clamp_and_center_to_screen(self, center: bool = False):
        """Ensure the window always fits cleanly inside the monitor's usable work area."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            self.setMinimumSize(860, 580)
            self.resize(1180, 740)
            return

        avail = screen.availableGeometry()
        min_w = min(860, max(680, avail.width() - 40))
        min_h = min(560, max(480, avail.height() - 64))
        self.setMinimumSize(min_w, min_h)

        # Account for OS title bar (~36px) & frame padding (~24px)
        max_client_w = max(min_w, avail.width() - 44)
        max_client_h = max(min_h, avail.height() - 72)

        if center:
            target_w = min(1220, max_client_w)
            target_h = min(780, max_client_h)
            self.resize(target_w, target_h)
            pos_x = avail.x() + max(0, (avail.width() - target_w) // 2)
            pos_y = avail.y() + max(0, (avail.height() - target_h - 24) // 2)
            self.move(pos_x, pos_y)
            return

        cur_w = min(self.width(), max_client_w)
        cur_h = min(self.height(), max_client_h)
        if cur_w != self.width() or cur_h != self.height():
            self.resize(cur_w, cur_h)

        fg = self.frameGeometry()
        new_x = max(avail.left(), min(fg.left(), avail.right() - fg.width() + 1))
        new_y = max(avail.top(), min(fg.top(), avail.bottom() - fg.height() + 1))
        if new_x != fg.left() or new_y != fg.top():
            self.move(new_x, new_y)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._did_initial_show_clamp:
            self._did_initial_show_clamp = True
            apply_dark_titlebar(self)
            # Run once after OS window chrome is realized to guarantee 0px off-screen overflow
            QTimer.singleShot(0, lambda: self.clamp_and_center_to_screen(center=False))

    def _build_layout(self):
        root_w = QWidget()
        root_lay = QVBoxLayout(root_w)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Clean Reference-Style Retractable Sidebar
        self.sidebar_clip = QFrame()
        self.sidebar_clip.setObjectName("SidePanel")
        self.sidebar_clip.setMinimumWidth(SIDEBAR_FULL_WIDTH)
        self.sidebar_clip.setMaximumWidth(SIDEBAR_FULL_WIDTH)
        clip_l = QHBoxLayout(self.sidebar_clip)
        clip_l.setContentsMargins(0, 0, 0, 0)
        clip_l.setSpacing(0)

        sidebar_inner = QFrame(self.sidebar_clip)
        sidebar_inner.setFixedWidth(SIDEBAR_FULL_WIDTH)
        sidebar_inner.setStyleSheet("background: transparent;")
        sb_l = QVBoxLayout(sidebar_inner)
        sb_l.setContentsMargins(8, 14, 8, 12)
        sb_l.setSpacing(10)

        # Compact App Header Badge (Icon + Name + Subtitle)
        brand = QFrame()
        brand.setStyleSheet("background: transparent;")
        bl = QHBoxLayout(brand)
        bl.setContentsMargins(10, 4, 8, 6)
        bl.setSpacing(10)

        self.brand_icon = QLabel()
        self.brand_icon.setFixedSize(34, 34)
        self.brand_icon.setScaledContents(True)
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        png_ico = base / "assets" / "app_icon.png"
        if png_ico.exists():
            self.brand_icon.setPixmap(QPixmap(str(png_ico)))
        else:
            self.brand_icon.setText("H")
            self.brand_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.brand_icon.setStyleSheet(f"background-color: {Palette.ACCENT}; color: #FFFFFF; border-radius: 9px; font-weight: 700;")
        bl.addWidget(self.brand_icon)

        b_txt = QVBoxLayout()
        b_txt.setContentsMargins(0, 0, 0, 0)
        b_txt.setSpacing(0)
        t1 = QLabel("Handwriting")
        t1.setFont(QFont(UI_FONT, 11, QFont.Weight.Bold))
        t1.setStyleSheet("background: transparent;")
        t2 = QLabel("Desktop studio")
        t2.setObjectName("MutedText")
        t2.setStyleSheet("font-size: 8.5pt; background: transparent;")
        b_txt.addWidget(t1)
        b_txt.addWidget(t2)
        bl.addLayout(b_txt, 1)
        sb_l.addWidget(brand)

        nav_items = [
            ("setup", "Engine Setup", "", "zap"),
            ("collect", "Handwriting & PDFs", "", "pen"),
            ("templates", "Blank Templates", "", "layers"),
            ("render", "Render Studio", "", "file"),
            ("settings", "Settings", "", "settings"),
        ]
        self.nav_rail = SlidingNavRail(nav_items, sidebar_inner)
        self.nav_rail.nav_selected.connect(self.show_view)
        sb_l.addWidget(self.nav_rail)
        sb_l.addStretch(1)

        # Compact Bottom-Left Engine Status Pill (mirrors reference sidebar footer)
        env_box = QFrame()
        env_box.setObjectName("SubPanel")
        el = QVBoxLayout(env_box)
        el.setContentsMargins(12, 10, 12, 10)
        el.setSpacing(3)

        eh_row = QHBoxLayout()
        eh_row.setSpacing(7)
        self.sb_engine_dot = QLabel("")
        self.sb_engine_dot.setFixedSize(7, 7)
        self.sb_engine_title = QLabel("Engine Ready")
        self.sb_engine_title.setFont(QFont(UI_FONT, 9, QFont.Weight.DemiBold))
        self.sb_engine_title.setStyleSheet("background: transparent;")
        eh_row.addWidget(self.sb_engine_dot)
        eh_row.addWidget(self.sb_engine_title, 1)
        el.addLayout(eh_row)

        self.sb_opt_a = QLabel("Option A : ...")
        self.sb_opt_b = QLabel("Option B : ...")
        self.sb_glyphs = QLabel("Glyphs   : ...")
        self.sb_gpu = QLabel("Device   : ...")
        self.sb_gpu.setWordWrap(True)
        for lbl in (self.sb_opt_a, self.sb_opt_b, self.sb_glyphs, self.sb_gpu):
            lbl.setObjectName("MutedText")
            lbl.setStyleSheet(f"font-size: 8.2pt; background: transparent;")
            el.addWidget(lbl)
        sb_l.addWidget(env_box)
        clip_l.addWidget(sidebar_inner)

        self._sidebar_anim = QVariantAnimation(self)
        self._sidebar_anim.setDuration(200)
        self._sidebar_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._sidebar_anim.valueChanged.connect(self._apply_sidebar_width)

        body.addWidget(self.sidebar_clip)

        # Right column: Minimal TopBar + AnimatedStackedWidget
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(44)
        tb_l = QHBoxLayout(topbar)
        tb_l.setContentsMargins(14, 4, 18, 4)
        tb_l.setSpacing(10)

        self.toggle_sidebar_btn = AnimatedButton("<< Hide Sidebar", "ghost", compact=True)
        self.toggle_sidebar_btn.clicked.connect(self._toggle_sidebar)
        tb_l.addWidget(self.toggle_sidebar_btn)

        self.topbar_view_lbl = QLabel("Dashboard & Engine Setup")
        self.topbar_view_lbl.setObjectName("MutedText")
        self.topbar_view_lbl.setStyleSheet("font-size: 9.2pt; font-weight: 600; background: transparent;")
        tb_l.addWidget(self.topbar_view_lbl)
        tb_l.addStretch(1)

        self.topbar_opt_pill = StatusBadge("Option A Active", "cyan")
        tb_l.addWidget(self.topbar_opt_pill)

        right_col.addWidget(topbar)

        self.stack = AnimatedStackedWidget()
        self._views = {
            "setup": WelcomeSetupView(self.backend, self),
            "collect": CollectHandwritingView(self.backend, self),
            "templates": BlankTemplatesView(self.backend, self),
            "render": RenderStudioView(self.backend, self),
            "settings": SettingsView(self.backend, self),
        }
        for key in self._view_keys:
            self.stack.addWidget(self._views[key])
        right_col.addWidget(self.stack, 1)

        body.addLayout(right_col, 1)
        root_lay.addLayout(body, 1)

        # Bottom Smoothly Retractable Console Drawer
        drawer = QFrame()
        drawer.setObjectName("BottomDrawer")
        dl = QVBoxLayout(drawer)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("DrawerBar")
        bar_l = QHBoxLayout(bar)
        bar_l.setContentsMargins(14, 6, 14, 6)
        bar_l.setSpacing(10)

        self.task_badge = StatusBadge("IDLE", "muted")
        bar_l.addWidget(self.task_badge)

        self.task_lbl = QLabel("Ready.")
        self.task_lbl.setObjectName("MutedText")
        self.task_lbl.setStyleSheet("font-size: 9.2pt; background: transparent;")
        bar_l.addWidget(self.task_lbl)

        self.progress = ShimmerProgressBar(bar)
        self.progress.hide()
        bar_l.addWidget(self.progress)

        bar_l.addStretch(1)

        self.clear_logs_btn = AnimatedButton("Clear", "ghost", compact=True)
        self.clear_logs_btn.clicked.connect(lambda: self.log_console.clear())
        bar_l.addWidget(self.clear_logs_btn)

        self.cancel_btn = AnimatedButton("Cancel Task", "danger", compact=True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_task)
        bar_l.addWidget(self.cancel_btn)

        self.toggle_logs_btn = AnimatedButton("Terminal ^", "ghost", compact=True)
        self.toggle_logs_btn.clicked.connect(self._toggle_logs)
        bar_l.addWidget(self.toggle_logs_btn)
        dl.addWidget(bar)

        self.log_console = QTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMinimumHeight(0)
        self.log_console.setMaximumHeight(0)
        self._drawer_anim = QPropertyAnimation(self.log_console, b"maximumHeight", self)
        self._drawer_anim.setDuration(200)
        self._drawer_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        dl.addWidget(self.log_console)

        root_lay.addWidget(drawer)
        self.setCentralWidget(root_w)

    def set_theme(self, theme_name: str):
        """Switch immediately between Dark Mode, Dracula, and Light Mode without restarting."""
        self.backend.config["theme"] = theme_name
        self.backend.save_config()

        qapp = QApplication.instance()
        if qapp is not None:
            apply_app_theme(qapp, theme_name, window=self)

        self.nav_rail.refresh_theme()
        for badge in self.findChildren(StatusBadge):
            badge.refresh_theme()
        for pills in self.findChildren(SegmentedPills):
            pills.refresh_theme()
        for kpi in self.findChildren(KpiStatCard):
            kpi.update()
        self.refresh_all_views()
        self.repaint()

    def _apply_sidebar_width(self, val):
        w = max(0, int(val))
        self.sidebar_clip.setMinimumWidth(w)
        self.sidebar_clip.setMaximumWidth(w)

    def set_sidebar_open(self, open_sidebar: bool, animate: bool = True):
        if self._sidebar_visible == open_sidebar:
            return
        self._sidebar_visible = open_sidebar
        self.toggle_sidebar_btn.setText("<< Hide Sidebar" if open_sidebar else ">> Show Sidebar")
        target = SIDEBAR_FULL_WIDTH if open_sidebar else 0
        self._sidebar_anim.stop()
        if animate:
            self._sidebar_anim.setStartValue(self.sidebar_clip.width())
            self._sidebar_anim.setEndValue(target)
            self._sidebar_anim.start()
        else:
            self._apply_sidebar_width(target)

    def _toggle_sidebar(self):
        self.set_sidebar_open(not self._sidebar_visible, animate=True)

    def show_view(self, key: str, animate: bool = True):
        if key == "diagrams":
            self.show_view("render", animate=animate)
            rv = self._views.get("render")
            if rv is not None and hasattr(rv, "open_diagram_builder"):
                rv.open_diagram_builder()
            return
        if key not in self._views:
            return
        idx = self._view_keys.index(key)
        if animate:
            self.stack.setCurrentIndexAnimated(idx)
        else:
            self.stack.setCurrentIndex(idx)
        self.nav_rail.set_active(key, animate=animate)
        self.topbar_view_lbl.setText(self._view_titles.get(key, key))

    def trigger_refresh_from_thread(self):
        self._sig_refresh_hw.emit()

    def refresh_all_views(self):
        env = self.backend.probe_environment()
        for view in self._views.values():
            if hasattr(view, "refresh_status"):
                view.refresh_status(env)

        self.sb_opt_a.setVisible(env.show_option_a)
        self.sb_opt_b.setVisible(env.show_option_b)
        self.sb_glyphs.setVisible(env.show_option_a)

        self.sb_opt_a.setText(f"Option A · {'Ready' if env.option_a_ready else 'Not installed'}")
        self.sb_opt_b.setText(
            f"Option B · {'Ready' if env.option_b_ready else ('Pkgs only' if env.option_b_packages_ready else 'Not installed')}"
        )
        self.sb_glyphs.setText(f"{env.total_glyphs} glyphs · {env.custom_word_count} custom words")
        self.sb_gpu.setText(f"{env.gpu_name}")

        # Engine status header & dot (syncs live with Setup choice & Dual-Suite Render Studio toggle)
        last_eng = str(self.backend.config.get("last_engine", "glyph")).lower()
        if env.show_option_b and not env.show_option_a:
            using_opt_b = True
        elif env.show_option_a and env.show_option_b and env.option_b_ready:
            using_opt_b = (last_eng == "diffusion")
        else:
            using_opt_b = False

        if using_opt_b:
            self.sb_engine_title.setText("DiffusionPen Engine")
            self.sb_engine_dot.setStyleSheet(
                f"background-color: {Palette.GREEN if env.option_b_ready else Palette.ORANGE}; border-radius: 3px;"
            )
            self.topbar_opt_pill.update_badge(
                "Option B Active" if env.option_b_ready else "Option B Selected",
                "orange" if env.option_b_ready else "yellow",
            )
            self.topbar_opt_pill.setToolTip(
                "Active Word Synthesis Engine: Option B (DiffusionPen AI)"
                + (" — Dual Suite (Option A + B) enabled" if env.show_option_a else "")
            )
        else:
            self.sb_engine_title.setText("Personal Glyph Engine")
            self.sb_engine_dot.setStyleSheet(
                f"background-color: {Palette.GREEN if env.option_a_ready else Palette.YELLOW}; border-radius: 3px;"
            )
            self.topbar_opt_pill.update_badge(
                "Option A Active" if env.option_a_ready else "Option A Selected",
                "cyan" if env.option_a_ready else "yellow",
            )
            self.topbar_opt_pill.setToolTip(
                "Active Word Synthesis Engine: Option A (Personal Glyphs)"
                + (" — Dual Suite (Option A + B) enabled" if (env.show_option_a and env.show_option_b and env.option_b_ready) else "")
            )

        # Count pills in sidebar (just like reference image)
        self.nav_rail.set_count("collect", str(env.total_glyphs) if env.total_glyphs > 0 else "")
        self.nav_rail.set_count("templates", str(env.templates_count) if env.templates_count > 0 else "")
        self.nav_rail.set_count("render", str(env.input_docs_count) if env.input_docs_count > 0 else "")

        self.nav_rail.set_dot("setup", Palette.GREEN if (env.option_a_ready or env.option_b_ready) else Palette.YELLOW)
        self.nav_rail.set_dot("collect", Palette.GREEN if (env.total_glyphs >= 50 or env.processed_words_count > 0) else Palette.ORANGE)
        self.nav_rail.set_dot("templates", Palette.GREEN if env.templates_count > 0 else Palette.CYAN)
        self.nav_rail.set_dot("render", Palette.GREEN if env.output_pdfs_count > 0 else Palette.COMMENT)
        self.nav_rail.set_dot("settings", Palette.MUTED_TEXT)

    def append_log(self, line: str):
        self._sig_log.emit(line)

    def _write_log_line(self, line: str):
        low = line.lower()
        color = Palette.FOREGROUND
        if line.startswith("$ "):
            color = Palette.ACCENT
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
        self.toggle_logs_btn.setText("Terminal v" if open_drawer else "Terminal ^")
        self._drawer_anim.stop()
        self._drawer_anim.setStartValue(self.log_console.maximumHeight())
        self._drawer_anim.setEndValue(176 if open_drawer else 0)
        self._drawer_anim.start()

    def _toggle_logs(self):
        self._set_logs_open(not self._log_visible)

    def run_background_task(self, title: str, fn, on_done=None):
        if self._task_running:
            QMessageBox.information(self, "Task Busy", "Another task is running. Wait for completion or click Cancel Task.")
            return

        self._task_running = True
        self._active_task_title = title
        self.task_badge.update_badge("RUNNING", "purple")
        self.task_lbl.setText(title)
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

    def _on_task_progress(self, percent: int, detail: str):
        if not self._task_running:
            return
        self.progress.set_progress(percent)
        if detail:
            self.task_lbl.setText(f"{self._active_task_title} — {detail}")
        else:
            self.task_lbl.setText(f"{self._active_task_title} — {percent}%")

    def _on_task_finished(self, title: str, rc: int, on_done):
        self._task_running = False
        self._active_task_title = ""
        self.progress.stop()
        self.cancel_btn.setEnabled(False)
        if rc == 0:
            self.task_badge.update_badge("COMPLETE", "green")
            self.task_lbl.setText(f"{title} — Finished")
            self._write_log_line(f"=== Completed: {title} ===")
        else:
            self.task_badge.update_badge("FAILED", "red")
            self.task_lbl.setText(f"{title} — Exited ({rc})")
            self._write_log_line(f"=== Exited with code {rc}: {title} ===")
        if on_done:
            on_done(rc)

    def on_workspace_switched(self):
        rv = self._views.get("render")
        if rv is not None:
            rv._rendered_pages = []
            rv._last_output_pdf = None
            if hasattr(rv, "strip_lbl"):
                rv.strip_lbl.clear()
        self.refresh_all_views()
        self.backend.refresh_hardware_async(self.trigger_refresh_from_thread, with_disk=True)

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
        self.backend.shutdown_preview_daemon()
        event.accept()


def main():
    apply_contained_env(resolve_workspace_root())
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    apply_app_theme(app, "dark")
    win = HandwritingAutomatorWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
