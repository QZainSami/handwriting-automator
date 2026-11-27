"""
Fast, non-blocking backend orchestration for Handwriting Automator:
- Millisecond filesystem package probing (zero synchronous `import torch` freeze)
- Cached hardware GPU detection updated asynchronously in background
- Workspace resolution (source Python & compiled HandwritingAutomator.exe)
- Automated uv / venv bootstrapping & Option A / Option B installation
- Safe streaming subprocess task runner with tree cancellation
"""

import io
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO_ARCHIVE_URL = "https://github.com/QZainSami/handwriting-automator/archive/refs/heads/main.zip"
UV_WIN64_ZIP_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"

OPTION_A_IMPORTS = {
    "opencv-python": "cv2",
    "pillow": "PIL",
    "numpy": "numpy",
    "scipy": "scipy",
    "PyMuPDF": "fitz",
    "matplotlib": "matplotlib",
    "tqdm": "tqdm",
}

OPTION_B_IMPORTS = {
    "torch": "torch",
    "torchvision": "torchvision",
    "diffusers": "diffusers",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "huggingface_hub": "huggingface_hub",
    "paddleocr": "paddleocr",
    "paddlepaddle": "paddle",
    "timm": "timm",
}

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VALID_DOC_EXTS = {".pdf", ".docx", ".txt", ".md"}


def resolve_workspace_root() -> Path:
    """Resolve the handwriting-automator workspace root directory."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "3_render_on_template.py").exists():
            return exe_dir
        if (exe_dir.parent / "3_render_on_template.py").exists():
            return exe_dir.parent
        return exe_dir
    return Path(__file__).resolve().parent.parent


def _no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def _site_packages_dir(python_exe: Path) -> Optional[Path]:
    """Locate site-packages directly from a Python binary path without spawning Python."""
    root = python_exe.parent.parent if python_exe.parent.name in ("Scripts", "bin") else python_exe.parent
    win_sp = root / "Lib" / "site-packages"
    if win_sp.exists():
        return win_sp
    lib_dir = root / "lib"
    if lib_dir.exists():
        for sub in lib_dir.glob("python*/site-packages"):
            if sub.exists():
                return sub
    return None


def _fast_check_modules(python_exe: Optional[Path], pkg_to_mod: Dict[str, str]) -> Dict[str, bool]:
    """Check installed modules in ~2ms using site-packages inspection instead of spawning subprocess."""
    if not python_exe or not python_exe.exists():
        return {k: False for k in pkg_to_mod}

    sp = _site_packages_dir(python_exe)
    if sp is None:
        return {k: False for k in pkg_to_mod}

    try:
        entries = {p.name.lower() for p in sp.iterdir()}
    except Exception:
        entries = set()

    results = {}
    for pkg, mod in pkg_to_mod.items():
        mod_l = mod.lower()
        pkg_norm = pkg.lower().replace("-", "_")
        found = (
            mod_l in entries
            or f"{mod_l}.py" in entries
            or pkg_norm in entries
            or any(e.startswith(f"{pkg_norm}-") and e.endswith(".dist-info") for e in entries)
            or any(e.startswith(f"{mod_l}-") and e.endswith(".dist-info") for e in entries)
        )
        results[pkg] = found
    return results


@dataclass
class EnvStatus:
    workspace: Path
    repo_present: bool = False
    venv_python: Optional[Path] = None
    uv_path: Optional[Path] = None
    system_python: Optional[Path] = None
    gpu_name: str = "Detecting hardware..."
    has_nvidia_gpu: bool = False
    torch_cuda_ready: bool = False
    option_a_modules: Dict[str, bool] = field(default_factory=dict)
    option_b_modules: Dict[str, bool] = field(default_factory=dict)
    weight_diffusionpen: bool = False
    weight_sd15: bool = False
    weight_canine: bool = False
    weight_trocr: bool = False
    glyph_counts: Dict[str, int] = field(default_factory=dict)
    raw_assignments_count: int = 0
    processed_words_count: int = 0
    finetuned_ckpt_ready: bool = False
    templates_count: int = 0
    input_docs_count: int = 0
    output_pdfs_count: int = 0

    @property
    def option_a_ready(self) -> bool:
        return bool(self.option_a_modules) and all(self.option_a_modules.values())

    @property
    def option_b_packages_ready(self) -> bool:
        return bool(self.option_b_modules) and all(self.option_b_modules.values())

    @property
    def option_b_weights_ready(self) -> bool:
        return self.weight_diffusionpen and self.weight_sd15 and self.weight_canine and self.weight_trocr

    @property
    def option_b_ready(self) -> bool:
        return self.option_b_packages_ready and self.option_b_weights_ready

    @property
    def total_glyphs(self) -> int:
        return sum(self.glyph_counts.values())


class AppBackend:
    """Manages configuration, fast environment diagnostics, package downloads, and task runners."""

    def __init__(self, workspace: Optional[Path] = None):
        self.workspace = (workspace or resolve_workspace_root()).resolve()
        self.cache_dir = self.workspace / ".cache"
        self.config_path = self.cache_dir / "gui_config.json"
        self.ensure_directories()
        self.config = self._load_config()
        self._active_proc: Optional[subprocess.Popen] = None
        self._cancel_requested = False
        self._lock = threading.Lock()

        # Cached hardware diagnostics updated asynchronously so UI never stutters
        self._gpu_probed = False
        self._cached_has_gpu = bool(self.config.get("_cached_has_gpu", False))
        self._cached_gpu_name = str(self.config.get("_cached_gpu_name", "Checking hardware..."))
        self._cached_torch_cuda = bool(self.config.get("_cached_torch_cuda", False))

    def ensure_directories(self):
        for rel in [
            ".cache",
            "data/raw_assignments",
            "data/processed_dataset/words",
            "data/user_glyphs/upper",
            "data/user_glyphs/lower",
            "data/user_glyphs/digits",
            "data/user_glyphs/symbols",
            "data/blank_templates",
            "input_pdfs",
            "output_pages",
        ]:
            (self.workspace / rel).mkdir(parents=True, exist_ok=True)

    def _load_config(self) -> dict:
        defaults = {
            "setup_completed": False,
            "selected_option": "A",
            "pytorch_variant": "cuda124",
            "last_r_style": "mix",
            "last_date": "",
            "last_clean_printed_date": False,
            "last_page_numbers": False,
            "last_optics": True,
            "last_fatigue": True,
            "last_correction": True,
        }
        if self.config_path.exists():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                defaults.update(loaded)
            except Exception:
                pass
        return defaults

    def save_config(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.config, indent=2), encoding="utf-8")

    def find_venv_python(self) -> Optional[Path]:
        if sys.platform == "win32":
            candidates = [
                self.workspace / ".venv" / "Scripts" / "python.exe",
                self.workspace / "venv" / "Scripts" / "python.exe",
            ]
        else:
            candidates = [
                self.workspace / ".venv" / "bin" / "python",
                self.workspace / "venv" / "bin" / "python",
            ]
        for c in candidates:
            if c.exists():
                return c
        if not getattr(sys, "frozen", False):
            return Path(sys.executable)
        return None

    def find_uv(self) -> Optional[Path]:
        tool_uv = self.cache_dir / "tools" / ("uv.exe" if sys.platform == "win32" else "uv")
        if tool_uv.exists():
            return tool_uv
        which_uv = shutil.which("uv")
        if which_uv:
            return Path(which_uv)
        local_uv = Path.home() / ".local" / "bin" / "uv.exe"
        if local_uv.exists():
            return local_uv
        return None

    def detect_nvidia_gpu(self) -> tuple[bool, str]:
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                res = subprocess.run(
                    [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    creationflags=_no_window_flags(),
                )
                if res.returncode == 0 and res.stdout.strip():
                    line = res.stdout.strip().splitlines()[0].strip()
                    if not line.upper().startswith("NVIDIA"):
                        line = f"NVIDIA {line}"
                    return True, line
            except Exception:
                pass
        return False, "CPU Only (No NVIDIA GPU detected)"

    def refresh_hardware_async(self, on_done: Optional[Callable[[], None]] = None):
        """Run nvidia-smi + PyTorch CUDA verification in a background thread cleanly."""

        def worker():
            has_gpu, gpu_label = self.detect_nvidia_gpu()
            torch_cuda = False
            venv_py = self.find_venv_python()
            if venv_py and venv_py.exists():
                mods = _fast_check_modules(venv_py, {"torch": "torch"})
                if mods.get("torch"):
                    sp = _site_packages_dir(venv_py)
                    # Check PyTorch CUDA tag fast or verify once in background
                    try:
                        res = subprocess.run(
                            [str(venv_py), "-c", "import torch; print('1' if torch.cuda.is_available() else '0')"],
                            capture_output=True,
                            text=True,
                            timeout=12,
                            creationflags=_no_window_flags(),
                        )
                        if res.returncode == 0:
                            torch_cuda = res.stdout.strip().endswith("1")
                    except Exception:
                        pass
                    if not torch_cuda and sp and any(sp.glob("torch-*+cu*.dist-info")) and has_gpu:
                        torch_cuda = True

            self._gpu_probed = True
            self._cached_has_gpu = has_gpu
            self._cached_gpu_name = gpu_label
            self._cached_torch_cuda = torch_cuda
            self.config["_cached_has_gpu"] = has_gpu
            self.config["_cached_gpu_name"] = gpu_label
            self.config["_cached_torch_cuda"] = torch_cuda
            self.save_config()
            if on_done:
                on_done()

        threading.Thread(target=worker, daemon=True).start()

    def probe_environment(self) -> EnvStatus:
        """Ultra-fast (<5ms) workspace, dependency, weight, and file count inspection."""
        status = EnvStatus(workspace=self.workspace)
        status.repo_present = (self.workspace / "3_render_on_template.py").exists() and (
            self.workspace / "setup_glyphs.py"
        ).exists()
        status.venv_python = self.find_venv_python()
        status.uv_path = self.find_uv()
        sys_py = shutil.which("python") or shutil.which("python3")
        status.system_python = Path(sys_py) if sys_py else None

        status.has_nvidia_gpu = self._cached_has_gpu
        status.gpu_name = self._cached_gpu_name
        status.torch_cuda_ready = self._cached_torch_cuda

        status.option_a_modules = _fast_check_modules(status.venv_python, OPTION_A_IMPORTS)
        status.option_b_modules = _fast_check_modules(status.venv_python, OPTION_B_IMPORTS)

        # Check Option B weights on disk / HF cache cleanly
        dp_dir = self.workspace / "DiffusionPen"
        status.weight_diffusionpen = (
            (dp_dir / "diffusionpen_iam_model_path" / "models" / "ckpt.pt").exists()
            and (dp_dir / "style_models" / "iam_style_diffusionpen.pth").exists()
        )
        sd_vae = dp_dir / "stable-diffusion-v1-5" / "vae"
        status.weight_sd15 = sd_vae.exists() and any(sd_vae.iterdir())

        hf_roots = [Path.home() / ".cache" / "huggingface" / "hub", self.cache_dir / "huggingface" / "hub"]
        status.weight_canine = any((r / "models--google--canine-c").exists() for r in hf_roots)
        status.weight_trocr = any((r / "models--microsoft--trocr-large-handwritten").exists() for r in hf_roots)

        ug = self.workspace / "data" / "user_glyphs"
        status.glyph_counts = {
            sub: sum(1 for _ in (ug / sub).glob("*.png")) if (ug / sub).exists() else 0
            for sub in ("upper", "lower", "digits", "symbols")
        }
        status.raw_assignments_count = len(self.list_raw_assignment_files())
        words_dir = self.workspace / "data" / "processed_dataset" / "words"
        status.processed_words_count = sum(1 for _ in words_dir.glob("*.png")) if words_dir.exists() else 0
        status.finetuned_ckpt_ready = (dp_dir / "finetuned_diffusionpen" / "models" / "ckpt.pt").exists()
        status.templates_count = len(self.list_template_files())
        status.input_docs_count = len(self.list_input_documents())
        status.output_pdfs_count = len(self.list_output_pdfs())
        return status

    def list_raw_assignment_files(self) -> List[Path]:
        raw_dir = self.workspace / "data" / "raw_assignments"
        if not raw_dir.exists():
            return []
        exts = VALID_IMAGE_EXTS | {".pdf"}
        return sorted(
            [p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
            key=lambda x: x.name.lower(),
        )

    def list_template_files(self) -> List[Path]:
        tpl_dir = self.workspace / "data" / "blank_templates"
        if not tpl_dir.exists():
            return []
        return sorted(
            [p for p in tpl_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS],
            key=lambda x: x.name.lower(),
        )

    def list_input_documents(self) -> List[Path]:
        in_dir = self.workspace / "input_pdfs"
        if not in_dir.exists():
            return []
        return sorted(
            [p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_DOC_EXTS],
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )

    def list_output_pdfs(self) -> List[Path]:
        out_dir = self.workspace / "output_pages"
        if not out_dir.exists():
            return []
        return sorted(
            [p for p in out_dir.glob("*.pdf") if p.is_file()],
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )

    def import_files_to(self, files: List[str], dest_subdir: str, prefix: str = "") -> List[Path]:
        dest = self.workspace / dest_subdir
        dest.mkdir(parents=True, exist_ok=True)
        imported = []
        for f in files:
            src = Path(f)
            if not src.exists():
                continue
            target_name = f"{prefix}{src.name}" if prefix and not src.name.lower().startswith(prefix.lower()) else src.name
            target = dest / target_name
            if src.resolve() != target.resolve():
                shutil.copy2(src, target)
            imported.append(target)
        return imported

    def generate_clean_ruled_templates(self) -> List[Path]:
        """Generate crisp synthetic cream ruled paper Left + Right templates using Qt QImage."""
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QImage, QPainter, QPen

        tpl_dir = self.workspace / "data" / "blank_templates"
        tpl_dir.mkdir(parents=True, exist_ok=True)
        created = []
        w, h = 2400, 3200
        rng = random.Random(77)

        for side, fname in [("left", "left_page.jpg"), ("right", "right_page.jpg")]:
            img = QImage(w, h, QImage.Format.Format_RGB888)
            img.fill(QColor(245, 243, 236))
            painter = QPainter(img)

            # Soft spiral-edge shading + margin guide
            if side == "left":
                for dx in range(180):
                    shade = int(245 - (1.0 - dx / 180.0) * 26)
                    painter.setPen(QColor(shade, shade - 2, shade - 6))
                    painter.drawLine(w - 1 - dx, 0, w - 1 - dx, h)
                hole_x = int(w * 0.915)
                margin_x = int(w * 0.855)
            else:
                for dx in range(180):
                    shade = int(245 - (1.0 - dx / 180.0) * 26)
                    painter.setPen(QColor(shade, shade - 2, shade - 6))
                    painter.drawLine(dx, 0, dx, h)
                hole_x = int(w * 0.085)
                margin_x = int(w * 0.148)

            # Red vertical margin rule
            painter.setPen(QPen(QColor(214, 152, 160), 3))
            painter.drawLine(margin_x, 0, margin_x, h)

            # Top double header rule
            painter.setPen(QPen(QColor(158, 170, 192), 3))
            painter.drawLine(40, 345, w - 40, 345)
            painter.setPen(QPen(QColor(158, 170, 192), 2))
            painter.drawLine(40, 355, w - 40, 355)

            # Horizontal ruled lines (y=460..3052, spacing=108px)
            painter.setPen(QPen(QColor(176, 188, 206), 3))
            for y in range(460, 3060, 108):
                jitter = rng.randint(-1, 1)
                painter.drawLine(30, y + jitter, w - 30, y + jitter)

            # Spiral ring holes
            painter.setPen(QPen(QColor(185, 182, 175), 2))
            painter.setBrush(QColor(48, 50, 58))
            for hy in range(140, h - 100, 125):
                painter.drawEllipse(hole_x - 22, hy - 22, 44, 44)

            painter.end()
            out_path = tpl_dir / fname
            img.save(str(out_path), "JPG", 94)
            created.append(out_path)
        return created

    def ensure_repo_source(self, log: Callable[[str], None]) -> bool:
        """Download source scripts if the standalone .exe was launched inside an empty folder."""
        if (self.workspace / "3_render_on_template.py").exists() and (self.workspace / "setup_glyphs.py").exists():
            return True

        log("[Bootstrap] Core scripts not found next to launcher. Downloading source files from GitHub...")
        zip_path = self.cache_dir / "repo_main.zip"
        try:
            urllib.request.urlretrieve(REPO_ARCHIVE_URL, str(zip_path))
            with zipfile.ZipFile(zip_path, "r") as zf:
                prefix = zf.namelist()[0].split("/")[0] + "/"
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    rel = member.filename[len(prefix):] if member.filename.startswith(prefix) else member.filename
                    if not rel or (rel.startswith(".") and rel not in (".gitignore",)):
                        continue
                    dest = self.workspace / rel
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, open(dest, "wb") as out:
                            shutil.copyfileobj(src, out)
            log("[Success] Repository files downloaded cleanly.")
            return True
        except Exception as exc:
            log(f"[Error] Could not download project source: {exc}")
            return False

    def ensure_uv_and_venv(self, log: Callable[[str], None]) -> Optional[Path]:
        venv_py = (
            self.workspace / ".venv" / "Scripts" / "python.exe"
            if sys.platform == "win32"
            else self.workspace / ".venv" / "bin" / "python"
        )
        if venv_py.exists():
            log(f"[Env] Using virtual environment: {venv_py}")
            return venv_py

        uv_exe = self.find_uv()
        if uv_exe is None and sys.platform == "win32":
            log("[Bootstrap] Installing portable uv package manager...")
            tools_dir = self.cache_dir / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)
            uv_zip = tools_dir / "uv.zip"
            try:
                urllib.request.urlretrieve(UV_WIN64_ZIP_URL, str(uv_zip))
                with zipfile.ZipFile(uv_zip, "r") as zf:
                    for m in zf.infolist():
                        if m.filename.endswith("uv.exe"):
                            target = tools_dir / "uv.exe"
                            with zf.open(m) as src, open(target, "wb") as out:
                                shutil.copyfileobj(src, out)
                            uv_exe = target
                            break
                if uv_exe and uv_exe.exists():
                    log(f"[Success] Portable uv ready at {uv_exe}")
            except Exception as exc:
                log(f"[Warning] Failed to fetch portable uv: {exc}")

        if uv_exe and uv_exe.exists():
            log("[Env] Creating .venv (Python 3.11)...")
            code = self._run_command_streaming([str(uv_exe), "venv", ".venv", "--python", "3.11"], self.workspace, log)
            if code != 0:
                code = self._run_command_streaming([str(uv_exe), "venv", ".venv"], self.workspace, log)
            if code == 0 and venv_py.exists():
                return venv_py

        sys_py = shutil.which("python") or shutil.which("python3")
        if not sys_py and not getattr(sys, "frozen", False):
            sys_py = sys.executable
        if sys_py:
            log(f"[Env] Creating .venv with {sys_py}...")
            code = self._run_command_streaming([sys_py, "-m", "venv", ".venv"], self.workspace, log)
            if code == 0 and venv_py.exists():
                return venv_py

        log("[Error] Could not initialize .venv. Install Python 3.11 or uv and retry.")
        return None

    def _pip_install(self, venv_py: Path, pkg_args: List[str], log: Callable[[str], None]) -> int:
        uv_exe = self.find_uv()
        if uv_exe and uv_exe.exists():
            cmd = [str(uv_exe), "pip", "install", "--python", str(venv_py), *pkg_args]
        else:
            cmd = [str(venv_py), "-m", "pip", "install", *pkg_args]
        return self._run_command_streaming(cmd, self.workspace, log)

    def install_option(
        self,
        option: str,
        pytorch_variant: str = "cuda124",
        install_packages: bool = True,
        download_weights: bool = True,
        log: Callable[[str], None] = print,
    ) -> int:
        self._cancel_requested = False
        if not self.ensure_repo_source(log):
            return 1

        venv_py = self.ensure_uv_and_venv(log)
        if not venv_py:
            return 1

        opt = option.upper()
        if opt in ("A", "BOTH"):
            req_a = self.workspace / "requirements_option_a.txt"
            if req_a.exists() and install_packages:
                log("\n=== Installing Option A Lightweight Engine Dependencies ===")
                rc = self._pip_install(venv_py, ["-r", str(req_a)], log)
                if rc != 0:
                    return rc
                log("[Success] Option A dependencies installed.")

        if opt in ("B", "BOTH"):
            if install_packages:
                log("\n=== Installing Option B: PyTorch & Deep Learning Stack ===")
                if pytorch_variant == "cuda124":
                    rc = self._pip_install(
                        venv_py,
                        ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu124"],
                        log,
                    )
                else:
                    rc = self._pip_install(venv_py, ["torch", "torchvision"], log)
                if rc != 0:
                    return rc

                log("\n=== Installing Option B: DiffusionPen, PaddleOCR & TrOCR Dependencies ===")
                req_full = self.workspace / "requirements.txt"
                if req_full.exists():
                    rc = self._pip_install(venv_py, ["-r", str(req_full)], log)
                    if rc != 0:
                        return rc
                rc = self._pip_install(venv_py, ["timm", "einops", "wandb"], log)
                if rc != 0:
                    return rc

            if download_weights:
                if self._cancel_requested:
                    return 130
                log("\n=== Downloading Pretrained Weights (DiffusionPen, SD v1.5, Canine, TrOCR) ===")
                dl_script = self.workspace / "download_weights.py"
                if not dl_script.exists():
                    log(f"[Error] Missing script: {dl_script}")
                    return 1
                rc = self.run_script("download_weights.py", [], log)
                if rc != 0:
                    return rc

        self.config["setup_completed"] = True
        self.config["selected_option"] = "both" if opt == "BOTH" else opt
        self.config["pytorch_variant"] = pytorch_variant
        self.save_config()
        self.refresh_hardware_async()
        return 0

    def run_script(self, script_name: str, args: List[str], log: Callable[[str], None]) -> int:
        self._cancel_requested = False
        venv_py = self.find_venv_python()
        if not venv_py or not venv_py.exists():
            log("[Error] Virtual environment (.venv) not ready. Open Setup or Settings to install Option A/B.")
            return 1
        script_path = self.workspace / script_name
        if not script_path.exists():
            log(f"[Error] Script not found: {script_path}")
            return 1
        cmd = [str(venv_py), "-u", str(script_path), *args]
        return self._run_command_streaming(cmd, self.workspace, log)

    def run_python_code(self, code: str, log: Callable[[str], None]) -> int:
        self._cancel_requested = False
        venv_py = self.find_venv_python()
        if not venv_py or not venv_py.exists():
            log("[Error] Virtual environment (.venv) not set up yet.")
            return 1
        return self._run_command_streaming([str(venv_py), "-u", "-c", code], self.workspace, log)

    def _run_command_streaming(self, cmd: List[str], cwd: Path, log: Callable[[str], None]) -> int:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

        log(f"$ {' '.join(cmd)}")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                creationflags=_no_window_flags(),
            )
        except Exception as exc:
            log(f"[Error] Failed to launch process: {exc}")
            return 1

        with self._lock:
            self._active_proc = proc

        try:
            assert proc.stdout is not None
            raw_stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace", newline="")
            buf = []
            last_tqdm_emit = ""
            while True:
                ch = raw_stream.read(1)
                if ch == "" and proc.poll() is not None:
                    break
                if not ch:
                    continue
                if ch == "\n":
                    line = "".join(buf).rstrip()
                    buf.clear()
                    if line:
                        log(line)
                elif ch == "\r":
                    line = "".join(buf).strip()
                    buf.clear()
                    if line and line != last_tqdm_emit:
                        last_tqdm_emit = line
                        log(line)
                else:
                    buf.append(ch)
            if buf:
                tail = "".join(buf).strip()
                if tail:
                    log(tail)
            rc = proc.wait()
        finally:
            with self._lock:
                self._active_proc = None

        return rc

    def cancel_active_task(self) -> bool:
        self._cancel_requested = True
        with self._lock:
            proc = self._active_proc
        if proc is None:
            return False
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    creationflags=_no_window_flags(),
                )
            else:
                proc.terminate()
            return True
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            return True
