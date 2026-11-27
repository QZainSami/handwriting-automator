"""
Handwriting Automator — Official Dracula Theme Desktop Application
Single entry point for both `python app.py` and compiled `HandwritingAutomator.exe`.
"""

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from gui.backend import AppBackend, EnvStatus
from gui.theme import Dracula, FONTS, apply_dark_titlebar, configure_ttk_styles, enable_windows_dpi_awareness
from gui.views_collect import CollectHandwritingView
from gui.views_diagrams import DsaDiagramStudioView
from gui.views_render import RenderStudioView
from gui.views_setup import SettingsView, WelcomeSetupView
from gui.views_templates import BlankTemplatesView
from gui.widgets import DraculaBadge, DraculaButton


class HandwritingAutomatorApp:
    """Main Dracula desktop shell coordinating workflow navigation, tasks, and live log streaming."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.backend = AppBackend()
        self._ui_queue: queue.Queue = queue.Queue()
        self._task_running = False
        self._log_visible = False
        self._views: dict[str, tk.Frame] = {}
        self._nav_buttons: dict[str, tuple[tk.Frame, tk.Label, tk.Label]] = {}
        self._active_view = "setup"

        self._configure_window()
        self._build_layout()
        self.refresh_all_views()

        # Open Welcome Setup Wizard if setup not completed or core deps missing, else Render Studio / Step 1
        env = self.backend.probe_environment()
        if not self.backend.config.get("setup_completed", False) or (not env.option_a_ready and not env.option_b_ready):
            self.show_view("setup")
        elif env.total_glyphs == 0:
            self.show_view("collect")
        else:
            self.show_view("render")

        self.root.after(45, self._poll_ui_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_window(self):
        self.root.title("Handwriting Automator — Dracula Studio")
        self.root.geometry("1280x840")
        self.root.minsize(1040, 680)
        self.root.configure(bg=Dracula.BACKGROUND)
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        icon_path = base / "assets" / "app_icon.ico"
        if icon_path.exists():
            try:
                self.root.iconbitmap(str(icon_path))
            except Exception:
                pass
        configure_ttk_styles(self.root)
        apply_dark_titlebar(self.root)

    def _build_layout(self):
        # Root Vertical Split: Main Workspace + Bottom Log Drawer
        self.shell = tk.Frame(self.root, bg=Dracula.BACKGROUND)
        self.shell.pack(fill="both", expand=True)

        body = tk.Frame(self.shell, bg=Dracula.BACKGROUND)
        body.pack(fill="both", expand=True)

        # --- Left Navigation Sidebar ---
        self.sidebar = tk.Frame(body, width=265, bg=Dracula.SIDEBAR, highlightbackground=Dracula.BORDER, highlightthickness=1)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        brand = tk.Frame(self.sidebar, bg=Dracula.SIDEBAR, padx=16, pady=18)
        brand.pack(fill="x")
        tk.Label(brand, text="HANDWRITING", fg=Dracula.PURPLE, bg=Dracula.SIDEBAR, font=FONTS["h2"], anchor="w").pack(fill="x")
        tk.Label(brand, text="AUTOMATOR", fg=Dracula.PINK, bg=Dracula.SIDEBAR, font=FONTS["hero"], anchor="w").pack(fill="x")
        tk.Label(brand, text="Dracula Desktop Studio", fg=Dracula.COMMENT, bg=Dracula.SIDEBAR, font=FONTS["mono_small"], anchor="w").pack(fill="x", pady=(2, 0))

        tk.Frame(self.sidebar, bg=Dracula.BORDER, height=1).pack(fill="x", padx=12, pady=(0, 12))

        nav_items = [
            ("setup", "Engine Setup Wizard", "Option A / Option B"),
            ("collect", "1. Handwriting & PDFs", "A-Z Sheet + Writings"),
            ("templates", "2. Blank Templates", "Optional Paper Photos"),
            ("render", "3. Render Assignment", "Write Out PDF / Docx"),
            ("diagrams", "4. DSA Diagrams", "Trees, Graphs, Tables"),
            ("settings", "Settings & Downloads", "Add Other Option Later"),
        ]

        nav_container = tk.Frame(self.sidebar, bg=Dracula.SIDEBAR, padx=10)
        nav_container.pack(fill="x", expand=False)

        for key, title, sub in nav_items:
            row = tk.Frame(nav_container, bg=Dracula.SIDEBAR, padx=10, pady=8, cursor="hand2")
            row.pack(fill="x", pady=3)
            dot = tk.Label(row, text="●", fg=Dracula.COMMENT, bg=Dracula.SIDEBAR, font=FONTS["small"], cursor="hand2")
            dot.pack(side="left", padx=(0, 8), anchor="n", pady=2)

            txt_col = tk.Frame(row, bg=Dracula.SIDEBAR, cursor="hand2")
            txt_col.pack(side="left", fill="x", expand=True)
            t_lbl = tk.Label(txt_col, text=title, fg=Dracula.FOREGROUND, bg=Dracula.SIDEBAR, font=FONTS["h3"], anchor="w", cursor="hand2")
            t_lbl.pack(fill="x")
            s_lbl = tk.Label(txt_col, text=sub, fg=Dracula.COMMENT, bg=Dracula.SIDEBAR, font=FONTS["mono_small"], anchor="w", cursor="hand2")
            s_lbl.pack(fill="x")

            for w in (row, dot, txt_col, t_lbl, s_lbl):
                w.bind("<Button-1>", lambda _e, k=key: self.show_view(k))
            self._nav_buttons[key] = (row, t_lbl, dot)

        # Bottom Environment Summary Box inside Sidebar
        spacer = tk.Frame(self.sidebar, bg=Dracula.SIDEBAR)
        spacer.pack(fill="both", expand=True)

        env_box = tk.Frame(
            self.sidebar,
            bg=Dracula.BACKGROUND,
            highlightbackground=Dracula.BORDER,
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        env_box.pack(fill="x", padx=12, pady=12)
        tk.Label(env_box, text="ENVIRONMENT STATUS", fg=Dracula.CYAN, bg=Dracula.BACKGROUND, font=FONTS["badge"], anchor="w").pack(fill="x", pady=(0, 6))
        self.sb_opt_a = tk.Label(env_box, text="Option A: checking...", fg=Dracula.COMMENT, bg=Dracula.BACKGROUND, font=FONTS["mono_small"], anchor="w")
        self.sb_opt_a.pack(fill="x")
        self.sb_opt_b = tk.Label(env_box, text="Option B: checking...", fg=Dracula.COMMENT, bg=Dracula.BACKGROUND, font=FONTS["mono_small"], anchor="w")
        self.sb_opt_b.pack(fill="x")
        self.sb_glyphs = tk.Label(env_box, text="Glyphs: 0", fg=Dracula.COMMENT, bg=Dracula.BACKGROUND, font=FONTS["mono_small"], anchor="w")
        self.sb_glyphs.pack(fill="x")
        self.sb_gpu = tk.Label(env_box, text="Hardware: ...", fg=Dracula.COMMENT, bg=Dracula.BACKGROUND, font=FONTS["mono_small"], anchor="w", wraplength=210, justify="left")
        self.sb_gpu.pack(fill="x", pady=(2, 0))

        # --- Right Stacked Views Container ---
        self.main_area = tk.Frame(body, bg=Dracula.BACKGROUND)
        self.main_area.pack(side="left", fill="both", expand=True)

        self._views = {
            "setup": WelcomeSetupView(self.main_area, self.backend, self),
            "collect": CollectHandwritingView(self.main_area, self.backend, self),
            "templates": BlankTemplatesView(self.main_area, self.backend, self),
            "render": RenderStudioView(self.main_area, self.backend, self),
            "diagrams": DsaDiagramStudioView(self.main_area, self.backend, self),
            "settings": SettingsView(self.main_area, self.backend, self),
        }

        # --- Bottom Collapsible Console & Task Progress Drawer ---
        self.drawer = tk.Frame(self.shell, bg=Dracula.SIDEBAR, highlightbackground=Dracula.BORDER, highlightthickness=1)
        self.drawer.pack(fill="x", side="bottom")

        bar = tk.Frame(self.drawer, bg=Dracula.CURRENT_LINE, padx=12, pady=6)
        bar.pack(fill="x")

        self.task_badge = DraculaBadge(bar, text="IDLE", tone="comment")
        self.task_badge.pack(side="left", padx=(0, 8))

        self.task_lbl = tk.Label(bar, text="Ready.", fg=Dracula.FOREGROUND, bg=Dracula.CURRENT_LINE, font=FONTS["small"])
        self.task_lbl.pack(side="left")

        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=180, style="Dracula.Horizontal.TProgressbar")

        DraculaButton(bar, text="Toggle Logs", variant="ghost", padx=8, pady=2, font=FONTS["badge"], command=self._toggle_logs).pack(side="right")
        self.cancel_btn = DraculaButton(bar, text="Cancel Task", variant="danger", padx=8, pady=2, font=FONTS["badge"], command=self._cancel_task)
        self.cancel_btn.configure(state="disabled")
        self.cancel_btn.pack(side="right", padx=(0, 8))

        self.log_wrap = tk.Frame(self.drawer, bg=Dracula.SIDEBAR)

        self.log_text = tk.Text(
            self.log_wrap,
            height=7,
            bg=Dracula.SIDEBAR,
            fg=Dracula.FOREGROUND,
            font=FONTS["mono_small"],
            relief="flat",
            padx=10,
            pady=6,
            state="disabled",
            wrap="word",
        )
        log_scroll = ttk.Scrollbar(self.log_wrap, orient="vertical", command=self.log_text.yview, style="Dracula.Vertical.TScrollbar")
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

        # Dracula log coloring tags
        self.log_text.tag_configure("cmd", foreground=Dracula.PURPLE)
        self.log_text.tag_configure("ok", foreground=Dracula.GREEN)
        self.log_text.tag_configure("warn", foreground=Dracula.ORANGE)
        self.log_text.tag_configure("err", foreground=Dracula.RED)
        self.log_text.tag_configure("info", foreground=Dracula.CYAN)

    def show_view(self, key: str):
        if key not in self._views:
            return
        self._active_view = key
        for k, view in self._views.items():
            if k == key:
                view.pack(fill="both", expand=True)
            else:
                view.pack_forget()

        for k, (row, t_lbl, _dot) in self._nav_buttons.items():
            active = k == key
            bg = Dracula.CURRENT_LINE if active else Dracula.SIDEBAR
            row.configure(bg=bg)
            t_lbl.configure(bg=bg, fg=Dracula.CYAN if active else Dracula.FOREGROUND)
            for child in row.winfo_children():
                child.configure(bg=bg)
                for grand in child.winfo_children():
                    grand.configure(bg=bg)

    def refresh_all_views(self):
        env = self.backend.probe_environment()
        for view in self._views.values():
            if hasattr(view, "refresh_status"):
                view.refresh_status(env)

        # Update sidebar status indicators
        self.sb_opt_a.configure(
            text=f"Option A : {'Ready' if env.option_a_ready else 'Not Installed'}",
            fg=Dracula.GREEN if env.option_a_ready else Dracula.YELLOW,
        )
        self.sb_opt_b.configure(
            text=f"Option B : {'Ready' if env.option_b_ready else ('Pkgs Only' if env.option_b_packages_ready else 'Optional')}",
            fg=Dracula.GREEN if env.option_b_ready else (Dracula.ORANGE if env.option_b_packages_ready else Dracula.COMMENT),
        )
        self.sb_glyphs.configure(
            text=f"Glyphs   : {env.total_glyphs} saved",
            fg=Dracula.GREEN if env.total_glyphs >= 50 else Dracula.YELLOW,
        )
        self.sb_gpu.configure(
            text=f"Device   : {env.gpu_name}",
            fg=Dracula.CYAN if env.has_nvidia_gpu else Dracula.COMMENT,
        )

        # Update sidebar nav step completion dots
        dots = {
            "setup": Dracula.GREEN if (env.option_a_ready or env.option_b_ready) else Dracula.YELLOW,
            "collect": Dracula.GREEN if (env.total_glyphs >= 50 or env.processed_words_count > 0) else Dracula.ORANGE,
            "templates": Dracula.GREEN if env.templates_count > 0 else Dracula.CYAN,
            "render": Dracula.GREEN if env.output_pdfs_count > 0 else (Dracula.PURPLE if env.input_docs_count > 0 else Dracula.COMMENT),
            "diagrams": Dracula.PINK,
            "settings": Dracula.CYAN,
        }
        for k, (_row, _tl, dot) in self._nav_buttons.items():
            dot.configure(fg=dots.get(k, Dracula.COMMENT))

    def append_log(self, line: str):
        self._ui_queue.put(("log", line))

    def _write_log_line(self, line: str):
        tag = None
        low = line.lower()
        if line.startswith("$ "):
            tag = "cmd"
        elif any(t in low for t in ("[error]", "traceback", "failed", "exception")):
            tag = "err"
        elif any(t in low for t in ("[warning]", "warning:")):
            tag = "warn"
        elif any(t in low for t in ("[success]", "[done]", "[ok]", "passed", "successfully")):
            tag = "ok"
        elif line.startswith("==="):
            tag = "info"

        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def run_background_task(self, title: str, fn, on_done=None):
        if self._task_running:
            messagebox.showinfo("Task Busy", "Another task is currently running. Wait for it to finish or click Cancel Task.")
            return

        self._task_running = True
        self.task_badge.update_badge("RUNNING", "purple")
        self.task_lbl.configure(text=title, fg=Dracula.CYAN)
        self.cancel_btn.configure(state="normal")
        self.progress.pack(side="left", padx=(14, 8))
        self.progress.start(12)
        if not self._log_visible:
            self._toggle_logs()

        self._write_log_line(f"=== Started: {title} ===")

        def worker():
            rc = 1
            try:
                rc = int(fn(self.append_log))
            except Exception as exc:
                self.append_log(f"[Error] {exc}")
                rc = 1
            self._ui_queue.put(("done", (title, rc, on_done)))

        threading.Thread(target=worker, daemon=True).start()

    def _cancel_task(self):
        if self.backend.cancel_active_task():
            self.append_log("[Warning] Task cancellation requested by user.")

    def _toggle_logs(self):
        self._log_visible = not self._log_visible
        if self._log_visible:
            self.log_wrap.pack(fill="x")
        else:
            self.log_wrap.pack_forget()

    def _poll_ui_queue(self):
        while not self._ui_queue.empty():
            kind, payload = self._ui_queue.get_nowait()
            if kind == "log":
                self._write_log_line(payload)
            elif kind == "done":
                title, rc, on_done = payload
                self._task_running = False
                self.progress.stop()
                self.progress.pack_forget()
                self.cancel_btn.configure(state="disabled")
                if rc == 0:
                    self.task_badge.update_badge("COMPLETE", "green")
                    self.task_lbl.configure(text=f"{title} — Finished", fg=Dracula.GREEN)
                    self._write_log_line(f"=== Completed: {title} ===")
                else:
                    self.task_badge.update_badge("FAILED", "red")
                    self.task_lbl.configure(text=f"{title} — Exited ({rc})", fg=Dracula.RED)
                    self._write_log_line(f"=== Exited with code {rc}: {title} ===")
                if on_done:
                    on_done(rc)
        if self.root.winfo_exists():
            self.root.after(45, self._poll_ui_queue)

    def _on_close(self):
        if self._task_running:
            if not messagebox.askyesno("Exit Application", "A background task is running. Cancel it and exit?"):
                return
            self.backend.cancel_active_task()
        self.root.destroy()


def main():
    enable_windows_dpi_awareness()
    root = tk.Tk()
    HandwritingAutomatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
