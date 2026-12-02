"""
Option B (DiffusionPen AI) Model Evaluation & Quality Benchmark Dialog:
- Inspects Stage 1 Style Encoder loss, Stage 2 UNet Train vs. Held-Out Val MSE loss curve,
  saved {epoch}_ema.jpg snapshots, and runs TrOCR Legibility + Style Similarity benchmarks.
- Dynamically respects active theme (Dark / Dracula / Light).
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
)

from gui.backend import AppBackend
from gui.widgets import (
    AnimatedButton,
    ImagePreviewCard,
    KpiStatCard,
    SegmentedPills,
    open_path_in_os,
)


class OptionBEvalDialog(QDialog):
    """Interactive Option B training quality, OCR readability, style similarity & loss curve viewer."""

    def __init__(self, backend: AppBackend, app_ctrl, save_name: str = "finetuned_diffusionpen", parent=None):
        super().__init__(parent)
        self.backend = backend
        self.app = app_ctrl
        self._save_name = save_name or "finetuned_diffusionpen"
        self._tab = "report"
        self._epoch_imgs: list[Path] = []
        self.setWindowTitle("Option B Model Evaluation & Quality Benchmark")

        scr = QGuiApplication.primaryScreen()
        if scr is not None:
            av = scr.availableGeometry()
            self.resize(min(980, max(780, av.width() - 60)), min(690, max(540, av.height() - 80)))
        else:
            self.resize(960, 680)

        self._build_ui()
        self.refresh_data()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        h_left = QVBoxLayout()
        h_left.setSpacing(2)
        t = QLabel("Option B Quality & Readability Benchmark")
        t.setObjectName("PageTitle")
        t.setStyleSheet("font-size: 14.5pt; background: transparent;")
        sub = QLabel(
            "Measures TrOCR readability (character accuracy), ImageEncoder handwriting style match, "
            "held-out validation MSE, and loss convergence across epochs."
        )
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        h_left.addWidget(t)
        h_left.addWidget(sub)
        hdr.addLayout(h_left, 1)

        b_fld = AnimatedButton("Open Output Folder", "ghost", compact=True)
        b_fld.clicked.connect(lambda: open_path_in_os(self.backend.workspace / "output_pages"))
        hdr.addWidget(b_fld)
        lay.addLayout(hdr)

        # 4 KPI Cards
        k_row = QHBoxLayout()
        k_row.setSpacing(10)
        self.kpi_grade = KpiStatCard("Overall Grade", "Not Evaluated", "Run live benchmark", tone="accent")
        self.kpi_ocr = KpiStatCard("OCR Readability", "-", "TrOCR character accuracy", tone="cyan")
        self.kpi_style = KpiStatCard("Style Similarity", "-", "Cosine handwriting match", tone="purple")
        self.kpi_loss = KpiStatCard("Train / Val MSE", "-", "Epochs & word crops", tone="green")
        for k in (self.kpi_grade, self.kpi_ocr, self.kpi_style, self.kpi_loss):
            k_row.addWidget(k, 1)
        lay.addLayout(k_row)

        # Controls + Tab Pills row
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.tab_pills = SegmentedPills(
            [
                ("report", "Word Comparison Sheet"),
                ("curve", "Loss Curve Chart"),
                ("epochs", "Epoch _ema.jpg Timeline"),
            ],
            initial="report",
        )
        self.tab_pills.selectionChanged.connect(self._on_tab_changed)
        ctrl.addWidget(self.tab_pills)

        ctrl.addStretch(1)

        self.epoch_img_cb = QComboBox()
        self.epoch_img_cb.setMinimumWidth(150)
        self.epoch_img_cb.currentIndexChanged.connect(self._show_selected_preview)
        self.epoch_img_cb.setVisible(False)
        ctrl.addWidget(self.epoch_img_cb)

        self.samples_cb = QComboBox()
        self.samples_cb.addItem("6 Words (Fast)", 6)
        self.samples_cb.addItem("10 Words (Balanced)", 10)
        self.samples_cb.addItem("15 Words (Thorough)", 15)
        self.samples_cb.setCurrentIndex(1)
        ctrl.addWidget(self.samples_cb)

        self.device_cb = QComboBox()
        self.device_cb.addItems(["auto", "cuda:0", "xpu:0", "cpu"])
        ctrl.addWidget(self.device_cb)

        self.run_btn = AnimatedButton("Run Live Benchmark", "success")
        self.run_btn.clicked.connect(self._run_benchmark)
        ctrl.addWidget(self.run_btn)
        lay.addLayout(ctrl)

        self.preview = ImagePreviewCard("Evaluation Preview", min_height=340)
        lay.addWidget(self.preview, 1)

        bot = QHBoxLayout()
        bot.setSpacing(10)
        self.verdict_lbl = QLabel("Click 'Run Live Benchmark' to score your Option B model.")
        self.verdict_lbl.setObjectName("MonoPill")
        self.verdict_lbl.setWordWrap(True)
        bot.addWidget(self.verdict_lbl, 1)

        b_close = AnimatedButton("Close", "secondary")
        b_close.clicked.connect(self.accept)
        bot.addWidget(b_close)
        lay.addLayout(bot)

    def _on_tab_changed(self, tab_key: str):
        self._tab = tab_key
        self.epoch_img_cb.setVisible(tab_key == "epochs")
        self._show_selected_preview()

    def refresh_data(self):
        env = self.backend.probe_environment()
        ev = self.backend.read_option_b_eval()
        metrics = self.backend.read_option_b_metrics(self._save_name)
        diff_epochs = list(metrics.get("diffusion_epochs") or [])
        style_epochs = list(metrics.get("style_epochs") or [])
        self._epoch_imgs = self.backend.list_option_b_epoch_images(self._save_name)

        self.epoch_img_cb.blockSignals(True)
        self.epoch_img_cb.clear()
        for p in self._epoch_imgs:
            self.epoch_img_cb.addItem(p.name, str(p))
        if self._epoch_imgs:
            self.epoch_img_cb.setCurrentIndex(len(self._epoch_imgs) - 1)
        self.epoch_img_cb.blockSignals(False)

        has_accel = bool(env.has_nvidia_gpu or getattr(env, "has_accel_gpu", False))
        if not has_accel and self.device_cb.currentText() == "auto":
            idx = self.device_cb.findText("cpu")
            if idx >= 0:
                self.device_cb.setCurrentIndex(idx)

        # KPIs from saved evaluation + latest metrics JSON
        if ev:
            self.kpi_grade.set_stat(str(ev.get("grade", "Evaluated")), f"Ckpt: {ev.get('checkpoint', 'N/A')}")
            self.kpi_ocr.set_stat(
                f"{float(ev.get('ocr_char_accuracy_pct', 0.0)):.1f}%",
                f"Exact: {ev.get('exact_word_matches', 0)}/{ev.get('total_words', 0)} words",
            )
            sim = ev.get("style_similarity_pct")
            div = ev.get("sample_diversity_pct")
            self.kpi_style.set_stat(
                f"{float(sim):.1f}%" if sim is not None else "N/A",
                f"Diversity: {float(div):.1f}%" if div is not None else "Real vs generated match",
            )
            self.verdict_lbl.setText(
                f"[{ev.get('evaluated_at', '')}] {ev.get('verdict', '')}"
            )
        else:
            self.kpi_grade.set_stat("Not Evaluated", "Ready to benchmark" if env.option_b_ready else "Needs Option B")
            self.kpi_ocr.set_stat("-", "TrOCR character accuracy")
            self.kpi_style.set_stat("-", "Cosine handwriting match")
            self.verdict_lbl.setText("Run Live Benchmark to score OCR Readability & Style Similarity on held-out words.")

        # MSE / Training progress KPI
        if diff_epochs:
            last = diff_epochs[-1]
            tr_mse = last.get("train_mse")
            va_mse = last.get("val_mse") or (ev.get("latest_val_mse") if ev else None)
            mse_main = f"{float(va_mse):.4f}" if va_mse is not None else (f"{float(tr_mse):.4f}" if tr_mse is not None else "-")
            sub = f"Ep {len(diff_epochs)} | Tr {float(tr_mse):.4f}" if tr_mse is not None else f"{len(diff_epochs)} epochs"
            if style_epochs:
                best_st = min(float(r.get("val_loss", 0.0)) for r in style_epochs)
                sub += f" | Sty {best_st:.3f}"
            self.kpi_loss.set_stat(mse_main, sub)
        elif ev and ev.get("latest_val_mse") is not None:
            self.kpi_loss.set_stat(f"{float(ev['latest_val_mse']):.4f}", f"{env.processed_words_count} dataset words")
        else:
            self.kpi_loss.set_stat(
                "Saved" if env.finetuned_ckpt_ready else "Not Trained",
                f"{env.processed_words_count} dataset word crops",
            )

        # If metrics JSON exists without loss chart PNG yet, generate it lazily for immediate viewing
        chart_p = self.backend.workspace / "output_pages" / "option_b_loss_curve.png"
        if (diff_epochs or style_epochs) and not chart_p.exists():
            try:
                from evaluate_option_b import render_loss_curve_chart
                render_loss_curve_chart(
                    {"diffusion_epochs": diff_epochs},
                    {"style_epochs": style_epochs},
                    chart_p,
                )
            except Exception:
                pass

        self._show_selected_preview()

    def _show_selected_preview(self):
        if self._tab == "report":
            p = self.backend.workspace / "output_pages" / "option_b_eval_report.png"
            if p.exists():
                self.preview.load_image(p, p.name)
            else:
                self.preview.set_empty_message("No Word Comparison Sheet yet.\nClick 'Run Live Benchmark' to generate & score test words.")
        elif self._tab == "curve":
            p = self.backend.workspace / "output_pages" / "option_b_loss_curve.png"
            if p.exists():
                self.preview.load_image(p, p.name)
            else:
                self.preview.set_empty_message("No training_metrics.json / style_metrics.json found yet.\nTrain Option B (2_finetune_model.py) to record Train & Validation loss curves.")
        else:
            sel = self.epoch_img_cb.currentData()
            if sel and Path(sel).exists():
                p = Path(sel)
                self.preview.load_image(p, p.name)
            else:
                self.preview.set_empty_message("No epoch sample grids (*_ema.jpg) found in DiffusionPen/finetuned_diffusionpen/images/ yet.")

    def _run_benchmark(self):
        env = self.backend.probe_environment()
        if not env.option_b_ready:
            QMessageBox.information(
                self,
                "Option B Not Ready",
                "Download Option B packages & pretrained weights in Settings before running the Option B benchmark.",
            )
            return
        self.run_btn.setEnabled(False)
        n_words = int(self.samples_cb.currentData() or 10)
        dev = self.device_cb.currentText() or "auto"
        args = [
            "--workspace", str(self.backend.workspace),
            "--sample_count", str(n_words),
            "--device", dev,
            "--save_path", self._save_name,
        ]

        def done(_rc):
            self.run_btn.setEnabled(True)
            self.refresh_data()
            self.app.refresh_all_views()

        self.app.run_background_task(
            "Option B Quality Benchmark",
            lambda log: self.backend.run_script("evaluate_option_b.py", args, log),
            done,
        )
