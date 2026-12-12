"""
Fast, non-blocking backend orchestration for Handwriting Automator:
- Millisecond filesystem package probing
- Async hardware & PyTorch CUDA inspection + disk usage breakdown (Option A vs B vs Templates)
- Cross-platform Windows & universal Linux (x86_64 / aarch64) uv / venv bootstrapping
- Single-option visibility mode tracking (hide uninstalled option until downloaded)
- Custom character & whole-word handwriting variation management
- Multi-template non-overwriting importer and page sequence helpers
"""

import io
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from gui.proc_runner import PreviewDaemonClient, kill_process_tree, run_command_streaming
from gui.secret_store import load_api_key, save_api_key

APP_VERSION = "2.5.0"

OPTION_B_ROOT_FILES = {
    "1_prepare_dataset.py",
    "2_finetune_model.py",
    "diffusionpen_infer.py",
    "evaluate_option_b.py",
    "download_weights.py",
    "requirements.txt",
}

# Capture OS user home / AppData paths at import BEFORE any self-contained env overrides apply
ORIGINAL_USER_HOME = Path.home()
ORIGINAL_LOCAL_APPDATA = Path(os.environ.get("LOCALAPPDATA") or (ORIGINAL_USER_HOME / "AppData" / "Local"))
ORIGINAL_ROAMING_APPDATA = Path(os.environ.get("APPDATA") or (ORIGINAL_USER_HOME / "AppData" / "Roaming"))

APP_HF_MODEL_DIRS = (
    "models--google--canine-c",
    "models--microsoft--trocr-large-handwritten",
    "models--timm--mobilenetv2_100.ra_in1k",
    "models--konnik--DiffusionPen",
    "models--stable-diffusion-v1-5--stable-diffusion-v1-5",
)
GITHUB_RELEASES_API = "https://api.github.com/repos/QZainSami/handwriting-automator/releases/latest"
GITHUB_RELEASES_URL = "https://github.com/QZainSami/handwriting-automator/releases"
REPO_ARCHIVE_URL = "https://github.com/QZainSami/handwriting-automator/archive/refs/heads/main.zip"
UV_WIN64_ZIP_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
UV_LINUX_X64_TAR_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
UV_LINUX_ARM_TAR_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-gnu.tar.gz"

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

OPTION_A_SITE_PREFIXES = (
    "cv2", "opencv", "numpy", "scipy", "fitz", "pymupdf", "matplotlib",
    "mpl_toolkits", "pil", "pillow", "tqdm", "pyside6", "shiboken6",
    "kiwisolver", "contourpy", "cycler", "fonttools", "pyparsing", "packaging",
)

OPTION_B_SITE_PREFIXES = (
    "torch", "torchvision", "nvidia", "triton", "paddle", "paddleocr", "paddlex",
    "diffusers", "transformers", "accelerate", "huggingface_hub", "hf_xet",
    "safetensors", "tokenizers", "timm", "onnxruntime", "wandb", "einops",
    "modelscope", "aistudio", "rapid", "shapely", "pyclipper", "lmdb", "imgaug",
    "skimage", "scikit_image",
)

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VALID_DOC_EXTS = {".pdf", ".docx", ".txt", ".md"}


def locate_app_root() -> Path:
    """Resolve the Handwriting Automator application/executable folder (not user data pointer)."""
    if getattr(sys, "frozen", False):
        appimage = os.environ.get("APPIMAGE")
        if appimage:
            return Path(appimage).resolve().parent
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_pointer_file(app_root: Optional[Path] = None) -> Path:
    """Store install_location.json inside the app folder (falling back to config dir only if read-only)."""
    root = (app_root or locate_app_root()).resolve()
    candidate = root / "install_location.json"
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / ".ha_write_probe.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return candidate
    except Exception:
        cfg_dir = ORIGINAL_USER_HOME / ".config" / "handwriting-automator"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        return cfg_dir / "install_location.json"


def read_saved_workspace_pointer(app_root: Optional[Path] = None) -> Optional[Path]:
    """Read previously chosen install/workspace directory if configured."""
    root = (app_root or locate_app_root()).resolve()
    for pf in (
        root / "install_location.json",
        ORIGINAL_USER_HOME / ".config" / "handwriting-automator" / "install_location.json",
    ):
        if pf.exists():
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
                ws_str = str(data.get("workspace") or "").strip()
                if ws_str:
                    return Path(ws_str).expanduser().resolve()
            except Exception:
                pass
    return None


def save_workspace_pointer(target_workspace: Path, app_root: Optional[Path] = None) -> Path:
    """Persist chosen install/workspace folder inside app_root/install_location.json (zero C: cache)."""
    root = (app_root or locate_app_root()).resolve()
    target = Path(target_workspace).expanduser().resolve()
    pf = get_pointer_file(root)
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(json.dumps({"workspace": str(target)}, indent=2), encoding="utf-8")
    return pf


def resolve_workspace_root() -> Path:
    """Resolve the handwriting-automator workspace root directory."""
    env_ws = os.environ.get("HANDWRITING_WORKSPACE", "").strip()
    if env_ws:
        return Path(env_ws).expanduser().resolve()

    app_root = locate_app_root()
    saved = read_saved_workspace_pointer(app_root)
    if saved is not None:
        return saved

    if getattr(sys, "frozen", False):
        if (app_root / "3_render_on_template.py").exists():
            return app_root
        if (app_root.parent / "3_render_on_template.py").exists():
            return app_root.parent
        return app_root
    return app_root


def build_contained_env(
    workspace: Path,
    base_env: Optional[Dict[str, str]] = None,
    include_userprofile: bool = True,
) -> Dict[str, str]:
    """Build environment variables keeping ALL caches, uv/pip wheels, Python & temp inside workspace/.cache."""
    ws = Path(workspace).resolve()
    c = ws / ".cache"
    home_dir = c / "home"
    tmp_dir = c / "tmp"
    for sub in (
        c, home_dir, tmp_dir,
        c / "uv" / "cache",
        c / "uv" / "python",
        c / "uv" / "tools",
        c / "pip",
        c / "huggingface" / "hub",
        c / "huggingface" / "datasets",
        c / "torch",
        c / "timm",
        c / "paddle",
        c / "paddlex",
        c / "matplotlib",
        c / "xdg_cache",
        c / "xdg_data",
        c / "xdg_config",
        c / "xdg_state",
        c / "pycache",
    ):
        try:
            sub.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    env = dict(base_env) if base_env is not None else os.environ.copy()
    env.update({
        "HANDWRITING_WORKSPACE": str(ws),
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python",
        "UV_CACHE_DIR": str(c / "uv" / "cache"),
        "UV_PYTHON_INSTALL_DIR": str(c / "uv" / "python"),
        "UV_TOOL_DIR": str(c / "uv" / "tools"),
        "UV_LINK_MODE": "copy",
        "UV_MANAGED_PYTHON": "1",
        "UV_HTTP_TIMEOUT": "600",
        "UV_CONCURRENT_DOWNLOADS": "2",
        "PIP_CACHE_DIR": str(c / "pip"),
        "HF_HOME": str(c / "huggingface"),
        "HUGGINGFACE_HUB_CACHE": str(c / "huggingface" / "hub"),
        "HF_HUB_CACHE": str(c / "huggingface" / "hub"),
        "HF_DATASETS_CACHE": str(c / "huggingface" / "datasets"),
        "TORCH_HOME": str(c / "torch"),
        "TIMM_CACHE_DIR": str(c / "timm"),
        "PADDLE_HOME": str(c / "paddle"),
        "PADDLEX_HOME": str(c / "paddlex"),
        "MPLCONFIGDIR": str(c / "matplotlib"),
        "XDG_CACHE_HOME": str(c / "xdg_cache"),
        "XDG_DATA_HOME": str(c / "xdg_data"),
        "XDG_CONFIG_HOME": str(c / "xdg_config"),
        "XDG_STATE_HOME": str(c / "xdg_state"),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "HOME": str(home_dir),
        "PYTHONPYCACHEPREFIX": str(c / "pycache"),
    })
    if include_userprofile:
        # Subprocesses stay sandboxed inside workspace/.cache/home; the GUI process keeps
        # native USERPROFILE so Windows QFileDialog shows Desktop, Downloads, and Documents.
        env["USERPROFILE"] = str(home_dir)
        if sys.platform == "win32":
            drv, tail = os.path.splitdrive(str(home_dir))
            if drv:
                env["HOMEDRIVE"] = drv
                env["HOMEPATH"] = tail or "\\"
    return env


def apply_contained_env(workspace: Path):
    """Apply contained cache/temp env vars to the current running desktop process."""
    env = build_contained_env(workspace, os.environ, include_userprofile=False)
    os.environ.update(env)
    tmp_dir = str(Path(workspace).resolve() / ".cache" / "tmp")
    tempfile.tempdir = tmp_dir


def _no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def _site_packages_dir(python_exe: Path) -> Optional[Path]:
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


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except Exception:
            return 0
    total = 0
    try:
        for root, _, files in os.walk(path):
            for fn in files:
                try:
                    total += (Path(root) / fn).stat().st_size
                except Exception:
                    pass
    except Exception:
        pass
    return total


def format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n / (1024 ** 2):.1f} MB"
    return f"{n / (1024 ** 3):.2f} GB"


def _fast_check_modules(python_exe: Optional[Path], pkg_to_mod: Dict[str, str]) -> Dict[str, bool]:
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
class DiskUsageInfo:
    option_a_pkgs_bytes: int = 0
    option_a_data_bytes: int = 0
    option_b_pkgs_bytes: int = 0
    option_b_weights_bytes: int = 0
    option_b_data_bytes: int = 0
    templates_outputs_bytes: int = 0
    c_drive_cache_bytes: int = 0
    c_drive_hf_bytes: int = 0
    c_drive_tools_bytes: int = 0
    free_drive_bytes: int = 0

    @property
    def option_a_total(self) -> int:
        return self.option_a_pkgs_bytes + self.option_a_data_bytes

    @property
    def option_b_total(self) -> int:
        return self.option_b_pkgs_bytes + self.option_b_weights_bytes + self.option_b_data_bytes

    @property
    def total(self) -> int:
        return self.option_a_total + self.option_b_total + self.templates_outputs_bytes


@dataclass
class EnvStatus:
    workspace: Path
    repo_present: bool = False
    venv_python: Optional[Path] = None
    uv_path: Optional[Path] = None
    system_python: Optional[Path] = None
    gpu_name: str = "Detecting hardware..."
    gpu_vendor: str = "cpu"
    has_nvidia_gpu: bool = False
    has_accel_gpu: bool = False
    torch_cuda_ready: bool = False
    torch_xpu_ready: bool = False
    option_a_modules: Dict[str, bool] = field(default_factory=dict)
    option_b_modules: Dict[str, bool] = field(default_factory=dict)
    weight_diffusionpen: bool = False
    weight_sd15: bool = False
    weight_canine: bool = False
    weight_trocr: bool = False
    glyph_counts: Dict[str, int] = field(default_factory=dict)
    custom_word_count: int = 0
    raw_assignments_count: int = 0
    processed_words_count: int = 0
    finetuned_ckpt_ready: bool = False
    templates_count: int = 0
    input_docs_count: int = 0
    output_pdfs_count: int = 0
    c_drive_cache_bytes: int = 0
    free_drive_bytes: int = 0
    active_options: List[str] = field(default_factory=lambda: ["A"])

    @property
    def torch_accel_ready(self) -> bool:
        return bool(self.torch_cuda_ready or self.torch_xpu_ready)

    @property
    def recommended_pytorch_variant(self) -> str:
        if self.gpu_vendor == "nvidia":
            return "cuda124"
        if self.gpu_vendor == "intel_arc":
            return "xpu"
        return "cpu"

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

    @property
    def show_option_a(self) -> bool:
        return "A" in self.active_options

    @property
    def show_option_b(self) -> bool:
        return "B" in self.active_options


class AppBackend:
    """Manages config, cross-platform setup, disk metrics, variations, and pipeline execution."""

    def __init__(self, workspace: Optional[Path] = None, app_root: Optional[Path] = None):
        self.app_root = (app_root or locate_app_root()).resolve()
        self.workspace = (workspace or resolve_workspace_root()).resolve()
        self.cache_dir = self.workspace / ".cache"
        self.config_path = self.cache_dir / "gui_config.json"
        self.ensure_directories()
        self.config = self._load_config()
        self._active_proc: Optional[subprocess.Popen] = None
        self._cancel_requested = False
        self._lock = threading.Lock()
        self._progress_cb: Optional[Callable[[int, str], None]] = None
        self._preview_client = PreviewDaemonClient()

        self._gpu_probed = False
        self._cached_has_gpu = bool(self.config.get("_cached_has_gpu", False))
        self._cached_has_accel = bool(self.config.get("_cached_has_accel", self._cached_has_gpu))
        self._cached_gpu_vendor = str(self.config.get("_cached_gpu_vendor", "nvidia" if self._cached_has_gpu else "cpu"))
        self._cached_gpu_name = str(self.config.get("_cached_gpu_name", "Checking hardware..."))
        self._cached_torch_cuda = bool(self.config.get("_cached_torch_cuda", False))
        self._cached_torch_xpu = bool(self.config.get("_cached_torch_xpu", False))
        self._cached_disk = DiskUsageInfo()
        self._cached_c_caches: dict = {
            "hf_models": [],
            "paddle_dirs": [],
            "torch_dirs": [],
            "tool_dirs": [],
            "hf_bytes": 0,
            "tools_bytes": 0,
            "total_bytes": 0,
        }

    def get_free_drive_bytes(self, path: Optional[Path] = None) -> int:
        target = Path(path or self.workspace).expanduser().resolve()
        probe = target
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            return int(shutil.disk_usage(probe).free)
        except Exception:
            return 0

    def switch_workspace(self, new_workspace: Path, persist_pointer: bool = True, contain_env: bool = True):
        """Rebind this backend instance in-place to a new install/storage folder."""
        self.shutdown_preview_daemon()
        new_ws = Path(new_workspace).expanduser().resolve()
        new_ws.mkdir(parents=True, exist_ok=True)
        self.workspace = new_ws
        self.cache_dir = new_ws / ".cache"
        self.config_path = self.cache_dir / "gui_config.json"
        self.ensure_directories()
        if persist_pointer:
            save_workspace_pointer(new_ws, app_root=self.app_root)
        # Preserve current in-memory settings cleanly unless destination has newer saved config
        cur_cfg = dict(self.config)
        loaded = self._load_config()
        cur_cfg.update({k: v for k, v in loaded.items() if k in loaded})
        self.config = cur_cfg
        self.save_config()
        if contain_env:
            apply_contained_env(new_ws)

    def set_install_location(self, target_dir: Path, log: Callable[[str], None] = print) -> int:
        """Set initial install/workspace folder for a new user before downloading packages/weights."""
        target = Path(target_dir).expanduser().resolve()
        try:
            target.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            log(f"[Error] Cannot create install folder {target}: {exc}")
            return 1
        self.switch_workspace(target, persist_pointer=True, contain_env=True)
        ok = self.ensure_repo_source(log)
        self.refresh_disk_async()
        return 0 if ok else 1

    def detect_c_drive_caches(self) -> dict:
        """Scan OS user home / AppData for Handwriting Automator C-drive caches (without touching unrelated projects)."""
        home = ORIGINAL_USER_HOME
        hub = home / ".cache" / "huggingface" / "hub"
        hf_models: list[tuple[str, Path, int]] = []
        if hub.exists():
            for mname in APP_HF_MODEL_DIRS:
                mp = hub / mname
                if mp.exists():
                    hf_models.append((mname, mp, _dir_size_bytes(mp)))

        paddle_dirs: list[tuple[str, Path, int]] = []
        for label, pp in [
            (".paddleocr", home / ".paddleocr"),
            (".paddlex", home / ".paddlex"),
        ]:
            if pp.exists():
                paddle_dirs.append((label, pp, _dir_size_bytes(pp)))

        torch_dirs: list[tuple[str, Path, int]] = []
        for label, tp in [
            ("torch cache", home / ".cache" / "torch"),
            ("timm cache", home / ".cache" / "timm"),
            ("matplotlib cache", home / ".matplotlib"),
        ]:
            if tp.exists():
                torch_dirs.append((label, tp, _dir_size_bytes(tp)))

        tool_dirs: list[tuple[str, Path, int]] = []
        for label, td in [
            ("uv package cache", ORIGINAL_LOCAL_APPDATA / "uv"),
            ("uv python runtime", ORIGINAL_ROAMING_APPDATA / "uv"),
            ("pip download cache", ORIGINAL_LOCAL_APPDATA / "pip"),
        ]:
            if td.exists():
                sz = _dir_size_bytes(td)
                if sz > 0:
                    tool_dirs.append((label, td, sz))

        hf_bytes = sum(s for _, _, s in hf_models) + sum(s for _, _, s in paddle_dirs) + sum(s for _, _, s in torch_dirs)
        tools_bytes = sum(s for _, _, s in tool_dirs)
        res = {
            "hf_models": hf_models,
            "paddle_dirs": paddle_dirs,
            "torch_dirs": torch_dirs,
            "tool_dirs": tool_dirs,
            "hf_bytes": hf_bytes,
            "tools_bytes": tools_bytes,
            "total_bytes": hf_bytes + tools_bytes,
        }
        self._cached_c_caches = res
        return res

    def ensure_directories(self):
        for rel in [
            ".cache",
            "data/raw_assignments",
            "data/processed_dataset/words",
            "data/user_glyphs/upper",
            "data/user_glyphs/lower",
            "data/user_glyphs/digits",
            "data/user_glyphs/symbols",
            "data/user_glyphs/words",
            "data/blank_templates",
            "input_pdfs",
            "output_pages",
        ]:
            (self.workspace / rel).mkdir(parents=True, exist_ok=True)

    def _load_config(self) -> dict:
        defaults = {
            "setup_completed": False,
            "theme": "dark",
            "selected_option": "A",
            "active_options": ["A"],
            "pytorch_variant": "cuda124",
            "last_r_style": "mix",
            "last_pen_color": "original",
            "last_heading_pen_mode": "same",
            "last_heading_pen_color": "black",
            "last_engine": "glyph",
            "last_option_b_ckpt": "auto",
            "last_cap_scale": 1.0,
            "last_spacing_scale": 1.0,
            "last_ink_opacity": 1.0,
            "last_slant_offset": 0.0,
            "last_scanner_mode": False,
            "last_diagram_mode": "auto",
            "last_date": "",
            "last_clean_printed_date": False,
            "last_page_numbers": False,
            "last_optics": True,
            "last_fatigue": True,
            "last_correction": True,
            "template_sequence_mode": "auto_rl",
            "custom_template_order": [],
            "api_provider": "disabled",
            "api_key": "",
            "api_model": "gemini-2.5-flash",
            "api_base_url": "",
        }
        migrated_plain = False
        if self.config_path.exists():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                defaults.update(loaded)
                if str(loaded.get("api_key", "")).strip():
                    migrated_plain = True
            except Exception:
                pass
        legacy_key = str(defaults.get("api_key", "")).strip()
        defaults["api_key"] = load_api_key(self.cache_dir, fallback_plain=legacy_key)
        if migrated_plain and defaults["api_key"]:
            try:
                to_clean = dict(defaults)
                to_clean["api_key"] = ""
                self.config_path.write_text(json.dumps(to_clean, indent=2), encoding="utf-8")
            except Exception:
                pass
        return defaults

    def save_config(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        save_api_key(self.cache_dir, str(self.config.get("api_key", "")))
        to_write = dict(self.config)
        to_write["api_key"] = ""
        self.config_path.write_text(json.dumps(to_write, indent=2), encoding="utf-8")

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
        exe_name = "uv.exe" if sys.platform == "win32" else "uv"
        for tool_uv in (
            self.cache_dir / "tools" / exe_name,
            self.cache_dir / "uv" / "tools" / exe_name,
        ):
            if tool_uv.exists():
                return tool_uv
        which_uv = shutil.which("uv")
        if which_uv:
            return Path(which_uv)
        local_uv = ORIGINAL_USER_HOME / ".local" / "bin" / exe_name
        if local_uv.exists():
            return local_uv
        return None

    def detect_gpu_hardware(self) -> tuple[bool, bool, str, str]:
        """
        Detect NVIDIA (CUDA), Intel Arc (XPU), Intel integrated, or AMD GPUs cleanly.
        Returns (has_nvidia, has_accel_gpu, display_name, vendor).
        """
        smi_candidates = [shutil.which("nvidia-smi")]
        if sys.platform == "win32":
            smi_candidates.extend([
                os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
                os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
            ])
        for smi in smi_candidates:
            if not smi or not Path(smi).exists():
                continue
            try:
                res = subprocess.run(
                    [str(smi), "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    creationflags=_no_window_flags(),
                )
                if res.returncode == 0 and res.stdout.strip():
                    line = res.stdout.strip().splitlines()[0].strip()
                    if not line.upper().startswith("NVIDIA"):
                        line = f"NVIDIA {line}"
                    return True, True, line, "nvidia"
            except Exception:
                pass

        # Fallback to OS adapter enumeration (catches Intel Arc, AMD Radeon, integrated GPUs, or driverless NVIDIA)
        names: list[str] = []
        if sys.platform == "win32":
            # 1. Instant zero-subprocess Registry lookup of Display Class drivers (works even in locked-down/Win11 hosts)
            try:
                import winreg

                reg_cls = winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
                )
                idx = 0
                while True:
                    try:
                        sub = winreg.EnumKey(reg_cls, idx)
                        idx += 1
                        if not sub.isdigit():
                            continue
                        with winreg.OpenKey(reg_cls, sub) as sk:
                            for valname in ("DriverDesc", "HardwareInformation.AdapterString"):
                                try:
                                    raw_v, _ = winreg.QueryValueEx(sk, valname)
                                    if isinstance(raw_v, bytes):
                                        raw_v = raw_v.decode("utf-16-le", errors="ignore").split("\x00")[0]
                                    if isinstance(raw_v, str) and raw_v.strip():
                                        names.append(raw_v.strip())
                                        break
                                except OSError:
                                    pass
                    except OSError:
                        break
            except Exception:
                pass

            ps = shutil.which("powershell") or shutil.which("pwsh")
            if not ps:
                ps_def = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
                if Path(ps_def).exists():
                    ps = ps_def
            if not names and ps:
                try:
                    res = subprocess.run(
                        [
                            ps,
                            "-NoProfile",
                            "-NonInteractive",
                            "-Command",
                            "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=4,
                        creationflags=_no_window_flags(),
                    )
                    if res.returncode == 0:
                        names.extend(ln.strip() for ln in res.stdout.splitlines() if ln.strip())
                except Exception:
                    pass
            if not names:
                try:
                    res = subprocess.run(
                        ["wmic", "path", "win32_VideoController", "get", "Name"],
                        capture_output=True,
                        text=True,
                        timeout=4,
                        creationflags=_no_window_flags(),
                    )
                    if res.returncode == 0:
                        names.extend(ln.strip() for ln in res.stdout.splitlines() if ln.strip() and ln.strip().lower() != "name")
                except Exception:
                    pass
        else:
            lspci = shutil.which("lspci")
            if lspci:
                try:
                    res = subprocess.run([lspci], capture_output=True, text=True, timeout=4)
                    if res.returncode == 0:
                        for ln in res.stdout.splitlines():
                            low = ln.lower()
                            if any(k in low for k in ("vga compatible", "3d controller", "display controller")):
                                names.append(ln.split(":", 2)[-1].strip())
                except Exception:
                    pass

        filtered = [
            n for n in names
            if not any(skip in n.lower() for skip in ("microsoft basic", "remote display", "virtual", "parsec", "citrix"))
        ]
        if filtered:
            # Prefer discrete/AI-capable adapters if multiple exist
            def _rank(n: str) -> int:
                up = n.upper()
                if "NVIDIA" in up:
                    return 4
                if "ARC" in up:
                    return 3
                if "AMD" in up or "RADEON" in up:
                    return 2
                if "INTEL" in up:
                    return 1
                return 0

            best = max(filtered, key=_rank)
            up = best.upper()
            if "NVIDIA" in up:
                return True, True, f"{best} (CUDA Driver check)", "nvidia"
            if "ARC" in up:
                return False, True, f"{best} (Intel XPU)", "intel_arc"
            if "AMD" in up or "RADEON" in up:
                return False, False, f"{best} (CPU fallback)", "amd"
            if "INTEL" in up:
                return False, False, f"{best} (Integrated)", "intel_igpu"
            return False, False, best, "other"

        return False, False, "CPU Only (No discrete GPU detected)", "cpu"

    def detect_nvidia_gpu(self) -> tuple[bool, str]:
        has_nv, _has_acc, label, _vendor = self.detect_gpu_hardware()
        return has_nv, label

    def compute_disk_usage(self) -> DiskUsageInfo:
        info = DiskUsageInfo()
        venv_py = self.find_venv_python()
        sp = _site_packages_dir(venv_py) if venv_py else None
        if sp and sp.exists():
            try:
                for entry in sp.iterdir():
                    low = entry.name.lower()
                    if any(low.startswith(p) for p in OPTION_B_SITE_PREFIXES):
                        info.option_b_pkgs_bytes += _dir_size_bytes(entry)
                    elif any(low.startswith(p) for p in OPTION_A_SITE_PREFIXES):
                        info.option_a_pkgs_bytes += _dir_size_bytes(entry)
            except Exception:
                pass

        info.option_a_data_bytes = _dir_size_bytes(self.workspace / "data" / "user_glyphs")

        dp_dir = self.workspace / "DiffusionPen"
        for sub in ("diffusionpen_iam_model_path", "stable-diffusion-v1-5", "style_models", "finetuned_diffusionpen"):
            info.option_b_weights_bytes += _dir_size_bytes(dp_dir / sub)
        ws_hf_root = self.cache_dir / "huggingface" / "hub"
        for mname in APP_HF_MODEL_DIRS:
            info.option_b_weights_bytes += _dir_size_bytes(ws_hf_root / mname)
        info.option_b_weights_bytes += (
            _dir_size_bytes(self.cache_dir / "paddle")
            + _dir_size_bytes(self.cache_dir / "paddlex")
            + _dir_size_bytes(self.cache_dir / "torch")
            + _dir_size_bytes(self.cache_dir / "timm")
        )

        # Workspace-contained uv/pip package caches count toward the installed stack
        uv_pip_bytes = _dir_size_bytes(self.cache_dir / "uv") + _dir_size_bytes(self.cache_dir / "pip")
        if info.option_b_pkgs_bytes > 0 or info.option_b_weights_bytes > 0:
            info.option_b_pkgs_bytes += uv_pip_bytes
        else:
            info.option_a_pkgs_bytes += uv_pip_bytes

        info.option_b_data_bytes = (
            _dir_size_bytes(self.workspace / "data" / "processed_dataset")
            + _dir_size_bytes(self.workspace / "data" / "raw_assignments")
        )
        info.templates_outputs_bytes = (
            _dir_size_bytes(self.workspace / "data" / "blank_templates")
            + _dir_size_bytes(self.workspace / "input_pdfs")
            + _dir_size_bytes(self.workspace / "output_pages")
        )

        c_info = self.detect_c_drive_caches()
        info.c_drive_cache_bytes = int(c_info.get("total_bytes", 0))
        info.c_drive_hf_bytes = int(c_info.get("hf_bytes", 0))
        info.c_drive_tools_bytes = int(c_info.get("tools_bytes", 0))
        info.free_drive_bytes = self.get_free_drive_bytes(self.workspace)

        self._cached_disk = info
        return info

    def refresh_hardware_async(self, on_done: Optional[Callable[[], None]] = None, with_disk: bool = False):
        def worker():
            has_nv, has_accel, gpu_label, gpu_vendor = self.detect_gpu_hardware()
            torch_cuda = False
            torch_xpu = False
            venv_py = self.find_venv_python()
            if venv_py and venv_py.exists():
                mods = _fast_check_modules(venv_py, {"torch": "torch"})
                if mods.get("torch"):
                    sp = _site_packages_dir(venv_py)
                    try:
                        res = subprocess.run(
                            [
                                str(venv_py),
                                "-c",
                                "import torch; c=int(torch.cuda.is_available()); x=int(bool(getattr(torch,'xpu',None) and torch.xpu.is_available())); print(f'{c},{x}')",
                            ],
                            capture_output=True,
                            text=True,
                            timeout=12,
                            creationflags=_no_window_flags(),
                        )
                        if res.returncode == 0 and "," in res.stdout:
                            parts = res.stdout.strip().splitlines()[-1].split(",")
                            torch_cuda = parts[0].strip() == "1"
                            torch_xpu = parts[1].strip() == "1"
                    except Exception:
                        pass
                    if not torch_cuda and sp and any(sp.glob("torch-*+cu*.dist-info")) and has_nv:
                        torch_cuda = True
                    if not torch_xpu and sp and any(sp.glob("torch-*+xpu*.dist-info")) and gpu_vendor == "intel_arc":
                        torch_xpu = True

            if with_disk:
                self.compute_disk_usage()

            self._gpu_probed = True
            self._cached_has_gpu = has_nv
            self._cached_has_accel = has_accel
            self._cached_gpu_vendor = gpu_vendor
            self._cached_gpu_name = gpu_label
            self._cached_torch_cuda = torch_cuda
            self._cached_torch_xpu = torch_xpu
            self.config["_cached_has_gpu"] = has_nv
            self.config["_cached_has_accel"] = has_accel
            self.config["_cached_gpu_vendor"] = gpu_vendor
            self.config["_cached_gpu_name"] = gpu_label
            self.config["_cached_torch_cuda"] = torch_cuda
            self.config["_cached_torch_xpu"] = torch_xpu
            self.save_config()
            if on_done:
                on_done()

        threading.Thread(target=worker, daemon=True).start()

    def refresh_disk_async(self, on_done: Optional[Callable[[], None]] = None):
        def worker():
            self.compute_disk_usage()
            if on_done:
                on_done()

        threading.Thread(target=worker, daemon=True).start()

    def probe_environment(self) -> EnvStatus:
        status = EnvStatus(workspace=self.workspace)
        status.repo_present = (self.workspace / "3_render_on_template.py").exists() and (
            self.workspace / "setup_glyphs.py"
        ).exists()
        status.venv_python = self.find_venv_python()
        status.uv_path = self.find_uv()
        sys_py = shutil.which("python") or shutil.which("python3")
        status.system_python = Path(sys_py) if sys_py else None

        status.has_nvidia_gpu = self._cached_has_gpu
        status.has_accel_gpu = self._cached_has_accel
        status.gpu_vendor = self._cached_gpu_vendor
        status.gpu_name = self._cached_gpu_name
        status.torch_cuda_ready = self._cached_torch_cuda
        status.torch_xpu_ready = self._cached_torch_xpu

        status.option_a_modules = _fast_check_modules(status.venv_python, OPTION_A_IMPORTS)
        status.option_b_modules = _fast_check_modules(status.venv_python, OPTION_B_IMPORTS)

        dp_dir = self.workspace / "DiffusionPen"
        status.weight_diffusionpen = (
            (dp_dir / "diffusionpen_iam_model_path" / "models" / "ckpt.pt").exists()
            and (dp_dir / "style_models" / "iam_style_diffusionpen.pth").exists()
        )
        sd_vae = dp_dir / "stable-diffusion-v1-5" / "vae"
        status.weight_sd15 = sd_vae.exists() and any(sd_vae.iterdir())

        hf_roots = [self.cache_dir / "huggingface" / "hub", ORIGINAL_USER_HOME / ".cache" / "huggingface" / "hub"]
        status.weight_canine = any((r / "models--google--canine-c").exists() for r in hf_roots)
        status.weight_trocr = any((r / "models--microsoft--trocr-large-handwritten").exists() for r in hf_roots)
        status.c_drive_cache_bytes = int(self._cached_c_caches.get("total_bytes", 0))
        status.free_drive_bytes = self.get_free_drive_bytes(self.workspace)

        ug = self.workspace / "data" / "user_glyphs"
        status.glyph_counts = {
            sub: sum(1 for _ in (ug / sub).glob("*.png")) if (ug / sub).exists() else 0
            for sub in ("upper", "lower", "digits", "symbols")
        }
        status.custom_word_count = sum(1 for _ in (ug / "words").glob("*.png")) if (ug / "words").exists() else 0
        status.raw_assignments_count = len(self.list_raw_assignment_files())
        words_dir = self.workspace / "data" / "processed_dataset" / "words"
        status.processed_words_count = sum(1 for _ in words_dir.glob("*.png")) if words_dir.exists() else 0
        status.finetuned_ckpt_ready = (dp_dir / "finetuned_diffusionpen" / "models" / "ckpt.pt").exists()
        status.templates_count = len(self.list_template_files())
        status.input_docs_count = len(self.list_input_documents())
        status.output_pdfs_count = len(self.list_output_pdfs())

        # Determine active visibility modes strictly: hide unselected option until user downloads it
        active = list(self.config.get("active_options", []))
        if not active:
            sel = str(self.config.get("selected_option", "A")).upper()
            active = ["A", "B"] if sel == "BOTH" else ([sel] if sel in ("A", "B") else ["A"])
        status.active_options = active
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

    @staticmethod
    def _strip_conflicting_template_prefix(filename: str, new_prefix: str) -> str:
        """Strips existing left_/right_/cover_ prefixes when importing into Blank Templates."""
        role_prefixes = ("cover_page_", "first_page_", "cover_", "page1_", "p1_", "left_", "right_")
        if new_prefix.lower() not in role_prefixes:
            return filename
        p = Path(filename)
        stem = p.stem
        changed = True
        while changed:
            changed = False
            low = stem.lower()
            for rp in role_prefixes:
                if low.startswith(rp) and len(stem) > len(rp):
                    stem = stem[len(rp):]
                    changed = True
                    break
        if stem.lower() in ("left", "right", "cover", "cover_page", "p1", "page1"):
            stem = "page"
        return f"{new_prefix}{stem}{p.suffix}"

    def import_files_to(self, files: List[str], dest_subdir: str, prefix: str = "", unique: bool = False) -> List[Path]:
        dest = self.workspace / dest_subdir
        dest.mkdir(parents=True, exist_ok=True)
        imported = []
        for f in files:
            src = Path(f)
            if not src.exists():
                continue
            if prefix:
                target_name = self._strip_conflicting_template_prefix(src.name, prefix)
            else:
                target_name = src.name
            target = dest / target_name
            if unique and target.exists() and src.resolve() != target.resolve():
                idx = 2
                while (dest / f"{Path(target_name).stem}_{idx}{src.suffix}").exists():
                    idx += 1
                target = dest / f"{Path(target_name).stem}_{idx}{src.suffix}"
            if src.resolve() != target.resolve():
                shutil.copy2(src, target)
            imported.append(target)
        return imported

    # ==================================================================
    #  Custom Character & Whole-Word Variations (User-Extensible)
    # ==================================================================

    @staticmethod
    def _char_location(ch: str) -> Tuple[str, str]:
        punct_map = {
            ".": "dot", ",": "comma", "!": "exclam", "?": "question",
            ":": "colon", ";": "semicolon", "-": "minus", "+": "plus",
            "=": "equal", "/": "slash", "(": "lparen", ")": "rparen",
            "%": "percent", "$": "dollar", '"': "quote", "'": "squote",
            "#": "hashtag", "@": "at",
        }
        if ch in punct_map:
            return "symbols", punct_map[ch]
        if ch.isupper():
            return "upper", ch
        if ch.isdigit():
            return "digits", ch
        return "lower", ch.lower()

    @staticmethod
    def extract_ink_qimage(src_image, return_bbox: bool = False):
        """Strip white/light paper background from a QImage (photo or drawing canvas) -> tight RGBA ink."""
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QImage

        img = src_image.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = img.width(), img.height()
        # Check if image already uses transparent background (e.g. from interactive drawing canvas)
        transparent_cnt = 0
        sample_step = max(1, (w * h) // 400)
        for idx in range(0, w * h, sample_step):
            if img.pixelColor(idx % w, idx // w).alpha() < 20:
                transparent_cnt += 1
        already_transparent = transparent_cnt > 40

        if not already_transparent:
            # Strip paper brightness using corner/percentile paper estimate
            bg_samples = []
            for sx in range(0, w, max(1, w // 20)):
                for sy in (0, max(0, h - 1)):
                    c = img.pixelColor(sx, sy)
                    bg_samples.append(0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue())
            paper_lum = sorted(bg_samples)[int(len(bg_samples) * 0.8)] if bg_samples else 245.0
            for y in range(h):
                for x in range(w):
                    c = img.pixelColor(x, y)
                    lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
                    diff = paper_lum - lum
                    alpha = int(max(0, min(255, (diff - 28.0) / 68.0 * 255.0)))
                    if alpha < 24:
                        alpha = 0
                    c.setAlpha(alpha)
                    img.setPixelColor(x, y, c)

        # Tight bounding box around non-transparent ink pixels
        min_x, min_y, max_x, max_y = w, h, -1, -1
        for y in range(h):
            for x in range(w):
                if img.pixelColor(x, y).alpha() > 20:
                    if x < min_x:
                        min_x = x
                    if y < min_y:
                        min_y = y
                    if x > max_x:
                        max_x = x
                    if y > max_y:
                        max_y = y

        if max_x < min_x or max_y < min_y:
            raise ValueError("No ink strokes found in the drawing or uploaded image.")

        x1 = max(0, min_x - 3)
        y1 = max(0, min_y - 3)
        x2 = min(w - 1, max_x + 3)
        y2 = min(h - 1, max_y + 3)
        cropped = img.copy(x1, y1, (x2 - x1 + 1), (y2 - y1 + 1))
        if return_bbox:
            return cropped, (int(x1), int(y1), int(x2), int(y2))
        return cropped

    @staticmethod
    def _load_qimage_exif(qimg_or_path):
        from PySide6.QtGui import QImage, QImageReader

        if isinstance(qimg_or_path, (str, Path)):
            reader = QImageReader(str(qimg_or_path))
            reader.setAutoTransform(True)
            im = reader.read()
            return im if not im.isNull() else QImage(str(qimg_or_path))
        return qimg_or_path

    def save_char_variation(self, ch: str, qimg_or_path) -> Path:
        if not ch or len(ch.strip()) != 1:
            raise ValueError("Enter exactly 1 character for a character variation.")
        ch = ch.strip()
        sub, stem = self._char_location(ch)
        out_dir = self.workspace / "data" / "user_glyphs" / sub
        out_dir.mkdir(parents=True, exist_ok=True)

        img = self._load_qimage_exif(qimg_or_path)
        tight = self.extract_ink_qimage(img)

        idx = 1
        while (out_dir / f"{stem}_var{idx}.png").exists():
            idx += 1
        out_path = out_dir / f"{stem}_var{idx}.png"
        tight.save(str(out_path), "PNG")
        return out_path

    def save_base_glyph(self, sub: str, stem: str, qimg_or_path, pad_baseline_fraction: float = 0.0) -> Path:
        """Overwrites a specific core calibration glyph file directly (Cell-by-Cell Glyph Inspector)."""
        ug_dir = self.workspace / "data" / "user_glyphs"
        out_dir = ug_dir / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        img = self._load_qimage_exif(qimg_or_path)
        src_h = max(1, img.height())
        tight, bbox = self.extract_ink_qimage(img, return_bbox=True)
        out_path = out_dir / f"{stem}.png"
        tight.save(str(out_path), "PNG")

        if pad_baseline_fraction > 0.0 and bbox is not None:
            _x1, y1, _x2, y2 = bbox
            ink_h = max(1, y2 - y1 + 1)
            base_y = float(src_h) * float(pad_baseline_fraction)
            base_ratio = (base_y - float(y1)) / float(ink_h)
            if 0.22 <= base_ratio <= 1.45:
                metrics_p = ug_dir / "glyph_metrics.json"
                gm = {}
                if metrics_p.exists():
                    try:
                        gm = json.loads(metrics_p.read_text(encoding="utf-8"))
                    except Exception:
                        gm = {}
                if not isinstance(gm, dict):
                    gm = {}
                gm[f"{sub}/{stem}"] = {
                    "baseline_ratio": round(float(base_ratio), 4),
                    "ink_h": int(ink_h),
                    "ink_w": int(tight.width()),
                }
                metrics_p.write_text(json.dumps(gm, indent=2), encoding="utf-8")
        return out_path

    def delete_base_glyph(self, sub: str, stem: str):
        p = self.workspace / "data" / "user_glyphs" / sub / f"{stem}.png"
        if p.exists():
            p.unlink(missing_ok=True)

    def read_style_profile(self) -> dict:
        prof_p = self.workspace / "data" / "user_glyphs" / "style_profile.json"
        if prof_p.exists():
            try:
                return json.loads(prof_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def read_option_b_eval(self) -> dict:
        """Load cached Option B evaluation summary from .cache/option_b_eval.json."""
        ep = self.cache_dir / "option_b_eval.json"
        if ep.exists():
            try:
                return json.loads(ep.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def read_option_b_metrics(self, save_name: str = "finetuned_diffusionpen") -> dict:
        """Load Stage 1 (style_metrics.json) and Stage 2 (training_metrics.json) histories."""
        dp_dir = self.workspace / "DiffusionPen"
        out = {"diffusion_epochs": [], "style_epochs": []}
        diff_p = dp_dir / save_name / "training_metrics.json"
        if diff_p.exists():
            try:
                data = json.loads(diff_p.read_text(encoding="utf-8"))
                out["diffusion_epochs"] = list(data.get("diffusion_epochs") or [])
            except Exception:
                pass
        st_p = dp_dir / "style_models" / "style_metrics.json"
        if st_p.exists():
            try:
                data = json.loads(st_p.read_text(encoding="utf-8"))
                out["style_epochs"] = list(data.get("style_epochs") or [])
            except Exception:
                pass
        return out

    def list_option_b_epoch_images(self, save_name: str = "finetuned_diffusionpen") -> List[Path]:
        """List generated epoch sample grids (e.g. 0_ema.jpg, 10_ema.jpg, ...) sorted numerically."""
        img_dir = self.workspace / "DiffusionPen" / save_name / "images"
        if not img_dir.exists():
            return []

        def _epoch_num(p: Path) -> tuple[int, str]:
            stem = p.stem.split("_")[0]
            return (int(stem), p.name) if stem.isdigit() else (-1, p.name)

        files = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS]
        return sorted(files, key=_epoch_num)

    def list_base_glyph_cells(self) -> List[Tuple[str, str, str, Path, bool]]:
        """Returns all 79 calibration cells [(display_char, sub, stem, path, exists), ...]."""
        ug = self.workspace / "data" / "user_glyphs"
        cells = []
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            p = ug / "upper" / f"{ch}.png"
            cells.append((ch, "upper", ch, p, p.exists()))
        for ch in "abcdefghijklmnopqrstuvwxyz":
            p = ug / "lower" / f"{ch}.png"
            cells.append((ch, "lower", ch, p, p.exists()))
        for d in "0123456789":
            p = ug / "digits" / f"{d}.png"
            cells.append((d, "digits", d, p, p.exists()))
        for disp, stem in [
            ("+", "plus"), ("-", "minus"), ("=", "equal"), ("/", "slash"),
            ("(", "lparen"), (")", "rparen"), ("%", "percent"), ("$", "dollar"),
            ("#", "hashtag"), (".", "dot"), (",", "comma"), ("!", "exclam"),
            ("?", "question"), (":", "colon"), (";", "semicolon"),
            ('"', "quote"), ("'", "squote"),
        ]:
            p = ug / "symbols" / f"{stem}.png"
            cells.append((disp, "symbols", stem, p, p.exists()))
        return cells

    def inspect_glyph_quality(self) -> Dict[str, str]:
        """
        Inspects all 79 core calibration cells and returns a mapping of 'sub/stem' -> warning reason
        for missing, corrupt, faint/low-opacity, tiny speck, or multi-letter bleed cells.
        """
        from PySide6.QtGui import QImage

        cells = self.list_base_glyph_cells()
        warnings: Dict[str, str] = {}
        letter_heights: List[int] = []
        stats_cache: List[Tuple[str, str, str, int, int, int, int]] = []

        for disp, sub, stem, p, exists in cells:
            key = f"{sub}/{stem}"
            if not exists:
                warnings[key] = f"Missing '{disp}' — draw or upload it below"
                continue
            qim = QImage(str(p))
            if qim.isNull() or qim.width() < 2 or qim.height() < 2:
                warnings[key] = f"Corrupt image for '{disp}' — replace below"
                continue
            qim = qim.convertToFormat(QImage.Format.Format_RGBA8888)
            w, h = qim.width(), qim.height()
            ptr = qim.constBits()
            raw = bytes(ptr[: w * h * 4])
            alphas = raw[3::4]
            ink_px = sum(1 for a in alphas if a > 45)
            strong_px = sum(1 for a in alphas if a > 125)
            max_a = max(alphas) if alphas else 0
            if sub in ("upper", "lower", "digits") and ink_px >= 16:
                letter_heights.append(h)
            stats_cache.append((key, disp, sub, w, h, ink_px, max(max_a, 255 if strong_px >= 10 else max_a)))

        med_h = sorted(letter_heights)[len(letter_heights) // 2] if len(letter_heights) >= 8 else 48
        small_punct = {"symbols/dot", "symbols/comma", "symbols/minus", "symbols/squote", "symbols/quote", "symbols/colon"}

        for key, disp, sub, w, h, ink_px, peak_a in stats_cache:
            if ink_px < 12 or peak_a < 95:
                warnings[key] = "Faint or washed-out ink stroke — redraw darker"
                continue
            if sub in ("upper", "lower", "digits"):
                if h < max(10, int(med_h * 0.30)) or w < 3:
                    warnings[key] = "Tiny speck — redraw at normal letter size"
                    continue
                if (w / float(max(1, h))) > 2.45 and w > int(med_h * 1.4):
                    warnings[key] = "Unusually wide (possible multi-letter bleed) — redraw single character"
                    continue
                if h > max(260, int(med_h * 3.5)) and med_h >= 24:
                    warnings[key] = "Outlier height (possible border bleed) — redraw cleanly"
                    continue
            elif key not in small_punct and (w / float(max(1, h))) > 3.8 and key != "symbols/equal":
                warnings[key] = "Unusually wide symbol crop — verify or redraw"

        return warnings

    def save_word_variation(self, word: str, qimg_or_path, baseline_ratio: float = 0.78) -> Path:
        import re
        from PySide6.QtGui import QImage

        word = word.strip()
        if not word or " " in word:
            raise ValueError("Enter a single word without spaces (e.g. 'the' or 'Algorithm').")
        words_dir = self.workspace / "data" / "user_glyphs" / "words"
        words_dir.mkdir(parents=True, exist_ok=True)

        img = self._load_qimage_exif(qimg_or_path)
        tight = self.extract_ink_qimage(img)

        safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", word) or "word"
        idx = 1
        while (words_dir / f"{safe_stem}__var{idx}.png").exists():
            idx += 1
        fname = f"{safe_stem}__var{idx}.png"
        out_path = words_dir / fname
        tight.save(str(out_path), "PNG")

        manifest_p = words_dir / "manifest.json"
        manifest = {}
        if manifest_p.exists():
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        manifest.setdefault(word, []).append({
            "file": fname,
            "baseline_ratio": float(baseline_ratio),
            "cap_ratio": 0.65,
        })
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out_path

    def list_custom_variations(self) -> List[Tuple[str, str, Path]]:
        """Returns list of (display_label, kind_tag, file_path) for custom char variants and word variants."""
        ug = self.workspace / "data" / "user_glyphs"
        items: List[Tuple[str, str, Path]] = []
        for sub in ("upper", "lower", "digits", "symbols"):
            d = ug / sub
            if d.exists():
                for p in sorted(d.glob("*_*.png")):
                    items.append((f"Char '{p.stem.split('_')[0]}' ({p.name})", "char", p))

        words_dir = ug / "words"
        if words_dir.exists():
            manifest_p = words_dir / "manifest.json"
            seen = set()
            if manifest_p.exists():
                try:
                    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                    for w_key, entries in manifest.items():
                        for ent in entries:
                            fp = words_dir / ent.get("file", "")
                            if fp.exists():
                                seen.add(fp.name)
                                items.append((f"Word \"{w_key}\" ({fp.name})", "word", fp))
                except Exception:
                    pass
            for p in sorted(words_dir.glob("*.png")):
                if p.name not in seen:
                    items.append((f"Word \"{p.stem.split('__')[0]}\" ({p.name})", "word", p))
        return items

    def delete_custom_variation(self, path: Path):
        p = Path(path)
        if p.exists():
            p.unlink(missing_ok=True)
        words_dir = self.workspace / "data" / "user_glyphs" / "words"
        manifest_p = words_dir / "manifest.json"
        if manifest_p.exists():
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                changed = False
                for k in list(manifest.keys()):
                    orig = manifest[k]
                    kept = [e for e in orig if e.get("file") != p.name]
                    if len(kept) != len(orig):
                        changed = True
                    if kept:
                        manifest[k] = kept
                    else:
                        manifest.pop(k, None)
                if changed:
                    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            except Exception:
                pass

    # ==================================================================
    #  Template Classification, Visual Margin Overrides & Geometry Probe
    # ==================================================================

    @staticmethod
    def classify_template_role(path: Path) -> str:
        """Pure-stdlib prefix-first template role classifier ('cover', 'left', 'right', 'generic')."""
        stem = Path(path).stem.lower()
        if stem.startswith(("cover", "p1_", "page1", "first_page")):
            return "cover"
        if stem.startswith("left"):
            return "left"
        if stem.startswith("right"):
            return "right"
        if any(k in stem for k in ("cover", "first_page")):
            return "cover"
        has_l = "left" in stem
        has_r = "right" in stem
        if has_l and not has_r:
            return "left"
        if has_r and not has_l:
            return "right"
        return "generic"

    def get_template_margin_overrides(self) -> Dict[str, dict]:
        cfg_p = self.workspace / "data" / "blank_templates" / "template_margins.json"
        if not cfg_p.exists():
            return {}
        try:
            data = json.loads(cfg_p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def save_template_margins(
        self,
        template_name: str,
        left_pct: float,
        right_pct: float,
        skip_top_lines: int = 0,
    ) -> Path:
        t_dir = self.workspace / "data" / "blank_templates"
        t_dir.mkdir(parents=True, exist_ok=True)
        data = self.get_template_margin_overrides()
        l_clamped = round(max(1.0, min(48.0, float(left_pct))), 2)
        r_clamped = round(max(l_clamped + 20.0, min(99.0, float(right_pct))), 2)
        data[str(template_name)] = {
            "left_pct": l_clamped,
            "right_pct": r_clamped,
            "skip_top_lines": max(0, min(15, int(skip_top_lines))),
        }
        cfg_p = t_dir / "template_margins.json"
        cfg_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return cfg_p

    def reset_template_margins(self, template_name: str) -> None:
        t_dir = self.workspace / "data" / "blank_templates"
        cfg_p = t_dir / "template_margins.json"
        if not cfg_p.exists():
            return
        data = self.get_template_margin_overrides()
        if str(template_name) in data:
            data.pop(str(template_name), None)
            cfg_p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def inspect_template_geometry(self, template_path: Path) -> dict:
        """
        Analyzes a blank template's ruled lines, auto-detected spiral/red-line margins, and saved
        overrides. Runs directly in-process when cv2/scipy are available or via workspace .venv
        inside the standalone 26MB GUI executable, with a pure-Qt fallback.
        """
        p = Path(template_path).resolve()
        role = self.classify_template_role(p)
        req_side = "right" if role == "right" else "left"

        try:
            if str(self.workspace) not in sys.path:
                sys.path.insert(0, str(self.workspace))
            from engine.template_analyzer import analyze_template_profile
            prof = analyze_template_profile(p, page_side=req_side, apply_overrides=True)
            return {
                "width": prof.image_width,
                "height": prof.image_height,
                "side": prof.side,
                "line_spacing": prof.line_spacing,
                "ruled_lines": list(prof.ruled_lines),
                "line_curves": [
                    [[int(x) for x in xs], [int(y) for y in ys]]
                    for xs, ys in prof.line_curves
                ],
                "left_margin": prof.left_margin,
                "right_margin": prof.right_margin,
                "auto_left_margin": prof.auto_left_margin,
                "auto_right_margin": prof.auto_right_margin,
                "red_left_x": prof.red_left_x,
                "red_right_x": prof.red_right_x,
                "skip_top_lines": prof.skip_top_lines,
                "header_rule_y": prof.header_rule_y,
                "has_override": prof.has_margin_override,
            }
        except Exception:
            pass

        vpy = self.find_venv_python()
        if vpy and vpy.exists():
            probe_code = (
                "import json, sys; from pathlib import Path\n"
                f"sys.path.insert(0, {str(self.workspace)!r})\n"
                "from engine.template_analyzer import analyze_template_profile\n"
                f"prof = analyze_template_profile(Path({str(p)!r}), page_side={req_side!r}, apply_overrides=True)\n"
                "print(json.dumps({\n"
                "  'width': prof.image_width, 'height': prof.image_height, 'side': prof.side,\n"
                "  'line_spacing': prof.line_spacing, 'ruled_lines': list(prof.ruled_lines),\n"
                "  'line_curves': [[[int(x) for x in xs], [int(y) for y in ys]] for xs, ys in prof.line_curves],\n"
                "  'left_margin': prof.left_margin, 'right_margin': prof.right_margin,\n"
                "  'auto_left_margin': prof.auto_left_margin, 'auto_right_margin': prof.auto_right_margin,\n"
                "  'red_left_x': prof.red_left_x, 'red_right_x': prof.red_right_x,\n"
                "  'skip_top_lines': prof.skip_top_lines, 'header_rule_y': prof.header_rule_y,\n"
                "  'has_override': prof.has_margin_override,\n"
                "}))\n"
            )
            try:
                res = subprocess.run(
                    [str(vpy), "-c", probe_code],
                    cwd=str(self.workspace),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                    creationflags=_no_window_flags(),
                )
                if res.returncode == 0 and res.stdout.strip():
                    last_ln = res.stdout.strip().splitlines()[-1]
                    return json.loads(last_ln)
            except Exception:
                pass

        # Pure-Qt fallback when Option A .venv hasn't been installed yet
        qim = self._load_qimage_exif(p)
        w = max(100, qim.width())
        h = max(100, qim.height())
        auto_l = int(w * (0.17 if req_side == "right" else 0.08))
        auto_r = int(w * (0.92 if req_side == "right" else 0.84))
        ov = self.get_template_margin_overrides().get(p.name, {})
        left_m = int(round(w * float(ov.get("left_pct", auto_l * 100.0 / w)) / 100.0))
        right_m = int(round(w * float(ov.get("right_pct", auto_r * 100.0 / w)) / 100.0))
        skip_top = int(ov.get("skip_top_lines", 0))
        spacing = max(24, h // 30)
        ys = list(range(int(h * 0.14), int(h * 0.92), spacing))
        return {
            "width": w,
            "height": h,
            "side": req_side,
            "line_spacing": spacing,
            "ruled_lines": ys,
            "line_curves": [[[left_m, right_m], [y, y]] for y in ys],
            "left_margin": left_m,
            "right_margin": right_m,
            "auto_left_margin": auto_l,
            "auto_right_margin": auto_r,
            "red_left_x": None,
            "red_right_x": None,
            "skip_top_lines": skip_top,
            "header_rule_y": int(h * 0.095),
            "has_override": bool(ov),
        }

    # ==================================================================
    #  Digital Ruled Blank Templates Fallback
    # ==================================================================

    def generate_clean_ruled_templates(self) -> List[Path]:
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

            painter.setPen(QPen(QColor(214, 152, 160), 3))
            painter.drawLine(margin_x, 0, margin_x, h)

            painter.setPen(QPen(QColor(158, 170, 192), 3))
            painter.drawLine(40, 345, w - 40, 345)
            painter.setPen(QPen(QColor(158, 170, 192), 2))
            painter.drawLine(40, 355, w - 40, 355)

            painter.setPen(QPen(QColor(176, 188, 206), 3))
            for y in range(460, 3060, 108):
                jitter = rng.randint(-1, 1)
                painter.drawLine(30, y + jitter, w - 30, y + jitter)

            painter.setPen(QPen(QColor(185, 182, 175), 2))
            painter.setBrush(QColor(48, 50, 58))
            for hy in range(140, h - 100, 125):
                painter.drawEllipse(hole_x - 22, hy - 22, 44, 44)

            painter.end()
            out_path = tpl_dir / fname
            img.save(str(out_path), "JPG", 94)
            created.append(out_path)
        return created

    # ==================================================================
    #  Cross-Platform Bootstrapping & Setup Installer
    # ==================================================================

    def ensure_repo_source(self, log: Callable[[str], None], include_option_b: Optional[bool] = None) -> bool:
        core_ok = (
            (self.workspace / "3_render_on_template.py").exists()
            and (self.workspace / "setup_glyphs.py").exists()
            and (self.workspace / "engine" / "__init__.py").exists()
        )
        if include_option_b is None:
            want_opt_b = (
                "B" in self.config.get("active_options", [])
                or (self.workspace / "DiffusionPen" / "diffusionpen_iam_model_path").exists()
                or (self.workspace / "DiffusionPen" / "finetuned_diffusionpen").exists()
            )
        else:
            want_opt_b = bool(include_option_b)

        # 1. Offline Zero-Download Bundle embedded inside PyInstaller binary.
        # Only provisions Option B / DiffusionPen files when Option B is enabled or being installed.
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / "bundled_repo"
            if (bundled / "3_render_on_template.py").exists():
                if (self.workspace / ".git").exists() and core_ok:
                    return True
                copied = 0
                updated = 0
                for src in bundled.rglob("*"):
                    if not src.is_file():
                        continue
                    rel = src.relative_to(bundled)
                    if not want_opt_b:
                        if rel.parts[0] == "DiffusionPen" or rel.as_posix() in OPTION_B_ROOT_FILES:
                            continue
                    dest = self.workspace / rel
                    existed = dest.exists()
                    try:
                        need_write = (not existed) or (src.read_bytes() != dest.read_bytes())
                    except Exception:
                        need_write = True
                    if not need_write:
                        continue
                    try:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if existed:
                            try:
                                os.chmod(dest, 0o666)
                            except Exception:
                                pass
                        shutil.copy2(src, dest)
                        if existed:
                            updated += 1
                        else:
                            copied += 1
                    except Exception as exc:
                        log(f"[Warning] Could not update script {rel}: {exc}")
                if copied or updated:
                    log(
                        f"[Offline Setup] Synced {copied} new and {updated} updated core script(s) (v{APP_VERSION})."
                    )
                return True

        if core_ok:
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
        if uv_exe is None:
            tools_dir = self.cache_dir / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                log("[Bootstrap] Downloading standalone uv for Windows...")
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
                except Exception as exc:
                    log(f"[Warning] Portable uv download failed: {exc}")
            else:
                arch = platform.machine().lower()
                uv_url = UV_LINUX_ARM_TAR_URL if ("aarch64" in arch or "arm64" in arch) else UV_LINUX_X64_TAR_URL
                log(f"[Bootstrap] Downloading standalone uv for Linux ({arch})...")
                uv_tgz = tools_dir / "uv.tar.gz"
                try:
                    urllib.request.urlretrieve(uv_url, str(uv_tgz))
                    with tarfile.open(uv_tgz, "r:gz") as tf:
                        for m in tf.getmembers():
                            if m.isfile() and os.path.basename(m.name) == "uv":
                                target = tools_dir / "uv"
                                with tf.extractfile(m) as src, open(target, "wb") as out:
                                    shutil.copyfileobj(src, out)
                                target.chmod(0o755)
                                uv_exe = target
                                break
                except Exception as exc:
                    log(f"[Warning] Portable uv download failed: {exc}")

        if uv_exe and uv_exe.exists():
            log("[Env] Creating relocatable .venv (Python 3.11 inside workspace .cache)...")
            code = self._run_command_streaming(
                [str(uv_exe), "venv", ".venv", "--python", "3.11", "--relocatable", "--managed-python"],
                self.workspace,
                log,
            )
            if code != 0:
                code = self._run_command_streaming(
                    [str(uv_exe), "venv", ".venv", "--python", "3.11", "--relocatable"],
                    self.workspace,
                    log,
                )
            if code != 0:
                code = self._run_command_streaming([str(uv_exe), "venv", ".venv", "--relocatable"], self.workspace, log)
            if code == 0 and venv_py.exists():
                return venv_py

        sys_py = shutil.which("python3") or shutil.which("python")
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
            rc = self._run_command_streaming(cmd, self.workspace, log)
            if rc != 0 and not self._cancel_requested:
                log("[Env] Retrying interrupted download once cleanly (cached packages are reused)...")
                rc = self._run_command_streaming(cmd, self.workspace, log)
            return rc
        cmd = [str(venv_py), "-m", "pip", "install", "--timeout", "300", "--retries", "5", *pkg_args]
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
        opt = option.upper()
        active_set = set(self.config.get("active_options", []))
        if not self.config.get("setup_completed", False):
            active_set = set()
        need_opt_b = opt in ("B", "BOTH") or ("B" in active_set)
        if not self.ensure_repo_source(log, include_option_b=need_opt_b):
            return 1

        venv_py = self.ensure_uv_and_venv(log)
        if not venv_py:
            return 1

        if opt in ("A", "BOTH"):
            req_a = self.workspace / "requirements_option_a.txt"
            if req_a.exists() and install_packages:
                log("\n=== Installing Option A Lightweight Engine Dependencies ===")
                rc = self._pip_install(venv_py, ["-r", str(req_a)], log)
                if rc != 0:
                    return rc
                log("[Success] Option A dependencies installed.")
            active_set.add("A")

        if opt in ("B", "BOTH"):
            if install_packages:
                log("\n=== Installing Option B: PyTorch & Deep Learning Stack ===")
                if pytorch_variant == "cuda124":
                    rc = self._pip_install(
                        venv_py,
                        ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu124"],
                        log,
                    )
                elif pytorch_variant == "xpu":
                    rc = self._pip_install(
                        venv_py,
                        ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/xpu"],
                        log,
                    )
                elif pytorch_variant == "cpu":
                    rc = self._pip_install(
                        venv_py,
                        ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"],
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
            active_set.add("B")

        if not active_set:
            active_set.add("A")

        self.config["setup_completed"] = True
        self.config["selected_option"] = "both" if active_set == {"A", "B"} else ("B" if "B" in active_set else "A")
        self.config["active_options"] = sorted(active_set)
        self.config["pytorch_variant"] = pytorch_variant
        self.save_config()
        self.refresh_hardware_async(with_disk=True)
        return 0

    def run_script(self, script_name: str, args: List[str], log: Callable[[str], None]) -> int:
        self._cancel_requested = False
        self.ensure_repo_source(log)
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
        self.ensure_repo_source(log)
        venv_py = self.find_venv_python()
        if not venv_py or not venv_py.exists():
            log("[Error] Virtual environment (.venv) not set up yet.")
            return 1
        return self._run_command_streaming([str(venv_py), "-u", "-c", code], self.workspace, log)

    def set_progress_callback(self, cb: Optional[Callable[[int, str], None]]) -> None:
        self._progress_cb = cb

    def shutdown_preview_daemon(self) -> None:
        self._preview_client.shutdown()

    def render_preview_strip(
        self,
        preview_line: str,
        preview_out: Path,
        pen_color: str = "original",
        heading_pen_color: str = "",
        cap_scale: float = 1.0,
        word_spacing_scale: float = 1.0,
        ink_opacity: float = 1.0,
        slant_offset: float = 0.0,
        scanner_mode: bool = False,
        r_style: str = "mix",
        engine_mode: str = "glyph",
        ckpt_mode: str = "auto",
    ) -> Optional[Path]:
        """
        Renders a live 2-line preview strip via a persistent, isolated `--preview_daemon` process.
        Never touches self._active_proc or self._cancel_requested so active background tasks and
        Cancel Task continue working uninterrupted.
        """
        venv_py = self.find_venv_python()
        if not venv_py or not venv_py.exists():
            return None
        env = build_contained_env(self.workspace, os.environ)
        payload = {
            "preview_line": preview_line,
            "preview_out": str(preview_out),
            "templates_dir": str(self.workspace / "data" / "blank_templates"),
            "pen_color": pen_color,
            "heading_pen_color": heading_pen_color,
            "cap_scale": float(cap_scale),
            "word_spacing_scale": float(word_spacing_scale),
            "ink_opacity": float(ink_opacity),
            "slant_offset": float(slant_offset),
            "scanner_mode": bool(scanner_mode),
            "r_style": r_style,
            "engine": engine_mode,
            "ckpt_mode": ckpt_mode,
        }
        return self._preview_client.render(venv_py, self.workspace, env, payload)

    def _run_command_streaming(self, cmd: List[str], cwd: Path, log: Callable[[str], None]) -> int:
        env = build_contained_env(self.workspace, os.environ)

        def _reg(proc: Optional[subprocess.Popen]):
            with self._lock:
                self._active_proc = proc

        return run_command_streaming(
            cmd=cmd,
            cwd=cwd,
            env=env,
            log=log,
            register_proc=_reg,
            on_progress=self._progress_cb,
        )

    def cancel_active_task(self) -> bool:
        self._cancel_requested = True
        with self._lock:
            proc = self._active_proc
        return kill_process_tree(proc)

    @staticmethod
    def parse_semver(tag: str) -> Tuple[int, ...]:
        cleaned = (tag or "").strip().lstrip("vV")
        parts = []
        for seg in cleaned.split("."):
            digits = "".join(c for c in seg if c.isdigit())
            parts.append(int(digits) if digits else 0)
        return tuple(parts or [0])

    def check_latest_release(self) -> Tuple[bool, str, str, str]:
        """Check GitHub Releases API asynchronously for a newer version than APP_VERSION."""
        try:
            req = urllib.request.Request(
                GITHUB_RELEASES_API,
                headers={"User-Agent": f"HandwritingAutomator/{APP_VERSION}", "Accept": "application/vnd.github+json"},
            )
            with urllib.request.urlopen(req, timeout=7) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            tag = str(data.get("tag_name") or "").strip()
            html_url = str(data.get("html_url") or GITHUB_RELEASES_URL)
            if not tag:
                return False, APP_VERSION, GITHUB_RELEASES_URL, "Could not parse latest release tag."
            has_newer = self.parse_semver(tag) > self.parse_semver(APP_VERSION)
            if has_newer:
                return True, tag, html_url, f"New release available: {tag} (current: v{APP_VERSION})."
            return False, tag, html_url, f"You are up to date (v{APP_VERSION}; latest: {tag})."
        except Exception as exc:
            return False, f"v{APP_VERSION}", GITHUB_RELEASES_URL, f"Update check offline / unreachable: {exc}"

    # ==================================================================
    #  Storage Relocation & Complete C-Drive Cache Migration
    # ==================================================================

    @staticmethod
    def _copy_hf_model_dir(src_model: Path, dst_model: Path):
        """Copy an HF hub models--* directory without duplicating symlinked blobs (NTFS hardlink when possible)."""
        src_model = Path(src_model).resolve()
        dst_model = Path(dst_model)
        dst_model.mkdir(parents=True, exist_ok=True)

        # 1. Copy refs, blobs, .no_exist and direct regular files first
        blobs_src = src_model / "blobs"
        blobs_dst = dst_model / "blobs"
        if blobs_src.exists():
            blobs_dst.mkdir(parents=True, exist_ok=True)
            for root, dirs, files in os.walk(blobs_src):
                rel_dir = Path(root).relative_to(blobs_src)
                (blobs_dst / rel_dir).mkdir(parents=True, exist_ok=True)
                for dname in dirs:
                    (blobs_dst / rel_dir / dname).mkdir(parents=True, exist_ok=True)
                for fn in files:
                    sf = Path(root) / fn
                    df = blobs_dst / rel_dir / fn
                    if not df.exists() or df.stat().st_size != sf.stat().st_size:
                        shutil.copy2(sf, df)

        # 2. Copy everything else, linking snapshot files back to dst blobs/ to avoid 2x space
        for root, dirs, files in os.walk(src_model):
            rel_dir = Path(root).relative_to(src_model)
            if rel_dir.parts and rel_dir.parts[0] == "blobs":
                continue
            (dst_model / rel_dir).mkdir(parents=True, exist_ok=True)
            for dname in dirs:
                if dname != "blobs" or rel_dir != Path("."):
                    (dst_model / rel_dir / dname).mkdir(parents=True, exist_ok=True)
            for fn in files:
                sf = Path(root) / fn
                df = dst_model / rel_dir / fn
                if df.exists():
                    continue
                if sf.is_symlink():
                    try:
                        resolved = sf.resolve()
                        if blobs_src.exists() and resolved.is_relative_to(blobs_src):
                            blob_target = blobs_dst / resolved.relative_to(blobs_src)
                            if blob_target.exists():
                                try:
                                    os.link(blob_target, df)
                                    continue
                                except OSError:
                                    pass
                        if resolved.exists():
                            shutil.copy2(resolved, df)
                    except Exception:
                        pass
                else:
                    shutil.copy2(sf, df)

    @staticmethod
    def _copy_dir_contents(src_dir: Path, dst_dir: Path, skip_names: Tuple[str, ...] = ("__pycache__",)):
        src_dir = Path(src_dir)
        dst_dir = Path(dst_dir)
        if not src_dir.exists():
            return
        dst_dir.mkdir(parents=True, exist_ok=True)
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = [d for d in dirs if d not in skip_names]
            rel_dir = Path(root).relative_to(src_dir)
            (dst_dir / rel_dir).mkdir(parents=True, exist_ok=True)
            for fn in files:
                if fn.endswith((".pyc", ".pyo")):
                    continue
                sf = Path(root) / fn
                df = dst_dir / rel_dir / fn
                try:
                    real_sf = sf.resolve() if sf.is_symlink() else sf
                    if real_sf.is_file():
                        if not df.exists() or df.stat().st_size != real_sf.stat().st_size:
                            shutil.copy2(real_sf, df)
                except Exception:
                    pass

    def _relocate_or_contain_venv(
        self,
        src_ws: Path,
        dst_ws: Path,
        log: Callable[[str], None],
    ) -> Optional[Path]:
        """Copy/contain .venv so Python runtime & scripts stay self-contained inside dst_ws."""
        is_win = sys.platform == "win32"
        src_venv = src_ws / ".venv"
        dst_venv = dst_ws / ".venv"
        if not src_venv.exists():
            return None

        if src_venv.resolve() != dst_venv.resolve():
            log(f"[Transfer] Copying Python environment (.venv) -> {dst_venv}...")
            self._copy_dir_contents(src_venv, dst_venv)

        # Contain external Python interpreter (e.g. C:\Users\<user>\AppData\Roaming\uv\python\cpython-3.11...)
        cfg_p = dst_venv / "pyvenv.cfg"
        contained_py_home: Optional[Path] = None
        if cfg_p.exists():
            try:
                lines = cfg_p.read_text(encoding="utf-8", errors="ignore").splitlines()
                new_lines = []
                for line in lines:
                    if line.lower().startswith("home") and "=" in line:
                        old_home_str = line.split("=", 1)[1].strip()
                        old_home_p = Path(old_home_str)
                        in_roaming_uv = False
                        try:
                            in_roaming_uv = old_home_p.resolve().is_relative_to(ORIGINAL_ROAMING_APPDATA / "uv")
                        except Exception:
                            pass
                        on_c_user = False
                        try:
                            on_c_user = old_home_p.resolve().is_relative_to(ORIGINAL_USER_HOME)
                        except Exception:
                            pass
                        need_contain = (not old_home_p.is_relative_to(dst_ws)) and (in_roaming_uv or on_c_user)
                        fallback_contained = dst_ws / ".cache" / "uv" / "python" / old_home_p.name
                        if need_contain and old_home_p.exists():
                            target_py_dir = fallback_contained
                            log(f"[Contain] Moving Python runtime ({old_home_p.name}) off C: -> {target_py_dir}...")
                            self._copy_dir_contents(old_home_p, target_py_dir)
                            contained_py_home = target_py_dir
                            new_lines.append(f"home = {target_py_dir}")
                            continue
                        if fallback_contained.exists():
                            contained_py_home = fallback_contained
                            if not old_home_p.exists() or old_home_p.resolve() != fallback_contained.resolve():
                                new_lines.append(f"home = {fallback_contained}")
                                continue
                    new_lines.append(line)
                cfg_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            except Exception as exc:
                log(f"[Warning] Could not update pyvenv.cfg: {exc}")

        # Rebind text scripts (activate, activate.bat, activate.ps1, .pth, Linux bin scripts)
        scripts_dir = dst_venv / ("Scripts" if is_win else "bin")
        old_venv_str = str(src_venv.resolve())
        new_venv_str = str(dst_venv.resolve())
        old_ws_str = str(src_ws.resolve())
        new_ws_str = str(dst_ws.resolve())
        if scripts_dir.exists():
            for fp in scripts_dir.iterdir():
                if not fp.is_file():
                    continue
                if is_win and fp.suffix.lower() in (".exe", ".dll", ".pyd"):
                    continue
                try:
                    raw = fp.read_text(encoding="utf-8", errors="ignore")
                    updated = raw.replace(old_venv_str, new_venv_str).replace(old_ws_str, new_ws_str)
                    if updated != raw:
                        fp.write_text(updated, encoding="utf-8")
                except Exception:
                    pass

        sp = _site_packages_dir(dst_venv / ("Scripts/python.exe" if is_win else "bin/python"))
        if sp and sp.exists():
            for pth in list(sp.glob("*.pth")) + list(sp.glob("*.egg-link")):
                try:
                    txt = pth.read_text(encoding="utf-8", errors="ignore")
                    upd = txt.replace(old_venv_str, new_venv_str).replace(old_ws_str, new_ws_str)
                    if upd != txt:
                        pth.write_text(upd, encoding="utf-8")
                except Exception:
                    pass

        # On Linux/macOS ensure bin/python symlink points into contained_py_home if moved
        if not is_win and contained_py_home is not None:
            for cand_name in ("python3", "python"):
                src_bin = contained_py_home / "bin" / cand_name
                if src_bin.exists():
                    for link_name in ("python", "python3", "python3.11"):
                        lp = scripts_dir / link_name
                        try:
                            if lp.exists() or lp.is_symlink():
                                lp.unlink()
                            lp.symlink_to(src_bin)
                        except Exception:
                            pass
                    break

        # Rebind venv launcher trampolines (especially Windows uv Scripts\python.exe) without touching site-packages
        target_base_py: Optional[Path] = None
        if contained_py_home is not None:
            cand = contained_py_home / ("python.exe" if is_win else "bin/python3")
            if cand.exists():
                target_base_py = cand
        elif cfg_p.exists():
            try:
                for ln in cfg_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.lower().startswith("home") and "=" in ln:
                        cand_dir = Path(ln.split("=", 1)[1].strip())
                        cand = cand_dir / ("python.exe" if is_win else "bin/python3")
                        if cand.exists():
                            target_base_py = cand
                        break
            except Exception:
                pass

        if target_base_py and target_base_py.exists():
            rebound = False
            uv_exe = self.find_uv()
            if uv_exe and uv_exe.exists():
                try:
                    rr = subprocess.run(
                        [
                            str(uv_exe),
                            "venv",
                            str(dst_venv),
                            "--python",
                            str(target_base_py),
                            "--allow-existing",
                            "--relocatable",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        env=build_contained_env(dst_ws, os.environ),
                        creationflags=_no_window_flags(),
                    )
                    rebound = (rr.returncode == 0)
                except Exception:
                    rebound = False
            if not rebound:
                try:
                    rr2 = subprocess.run(
                        [str(target_base_py), "-m", "venv", "--upgrade", str(dst_venv)],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        env=build_contained_env(dst_ws, os.environ),
                        creationflags=_no_window_flags(),
                    )
                    rebound = (rr2.returncode == 0)
                except Exception:
                    pass

        dst_py = scripts_dir / ("python.exe" if is_win else "python")
        if dst_py.exists():
            try:
                res = subprocess.run(
                    [str(dst_py), "-c", "import sys; print('VENV_OK', sys.prefix)"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    env=build_contained_env(dst_ws, os.environ),
                    creationflags=_no_window_flags(),
                )
                if res.returncode == 0 and "VENV_OK" in res.stdout:
                    log(f"[Verified] Self-contained Python verified at: {dst_py}")
                else:
                    log(f"[Warning] Python verification returned ({res.returncode}): {res.stderr.strip()}")
            except Exception as exc:
                log(f"[Warning] Could not verify relocated Python: {exc}")
        return dst_py

    def transfer_c_caches_into_workspace(
        self,
        target_workspace: Optional[Path] = None,
        clean_tool_caches: bool = True,
        log: Callable[[str], None] = print,
    ) -> int:
        """Move Handwriting Automator caches (HF models, Paddle, Torch, uv/pip) from C: into target workspace."""
        dst_ws = Path(target_workspace or self.workspace).expanduser().resolve()
        dst_cache = dst_ws / ".cache"
        dst_hub = dst_cache / "huggingface" / "hub"
        dst_hub.mkdir(parents=True, exist_ok=True)

        # Ensure current .venv Python is also contained inside dst_ws/.cache/uv/python before removing C: uv\python
        self._relocate_or_contain_venv(self.workspace, dst_ws, log)

        c_info = self.detect_c_drive_caches()
        freed_bytes = 0

        # 1. Move app-specific HF models safely (never touching unrelated HF models)
        for mname, src_mp, sz in c_info["hf_models"]:
            dst_mp = dst_hub / mname
            log(f"[Migrate C:] Moving Hugging Face model {mname} ({format_bytes(sz)}) -> {dst_mp}...")
            try:
                self._copy_hf_model_dir(src_mp, dst_mp)
                if dst_mp.exists():
                    shutil.rmtree(src_mp, ignore_errors=False)
                    freed_bytes += sz
            except Exception as exc:
                log(f"[Warning] Could not remove C: copy of {mname} after transfer: {exc}")

        # 2. Move PaddleOCR / PaddleX / Torch / Timm / Matplotlib user caches
        for label, src_p, sz in c_info["paddle_dirs"] + c_info["torch_dirs"]:
            sub_name = label.lstrip(".").replace(" cache", "").strip()
            dst_p = dst_cache / sub_name
            log(f"[Migrate C:] Moving {label} ({format_bytes(sz)}) -> {dst_p}...")
            try:
                self._copy_dir_contents(src_p, dst_p)
                shutil.rmtree(src_p, ignore_errors=True)
                freed_bytes += sz
            except Exception as exc:
                log(f"[Warning] {label} migration issue: {exc}")

        # 3. Remove C: uv / pip caches if opted in (Python runtime already copied cleanly above)
        if clean_tool_caches:
            for label, src_td, sz in c_info["tool_dirs"]:
                log(f"[Clean C:] Reclaiming {label} ({format_bytes(sz)}) from {src_td}...")
                try:
                    shutil.rmtree(src_td, ignore_errors=True)
                    freed_bytes += sz
                except Exception as exc:
                    log(f"[Warning] Partial cleanup of {src_td}: {exc}")

        log(f"[Success] Migrated & freed {format_bytes(freed_bytes)} on OS/C: drive into {dst_ws}.")
        self.refresh_disk_async()
        return 0

    def transfer_workspace(
        self,
        target_dir: Path,
        migrate_c_caches: bool = True,
        clean_c_tool_caches: bool = True,
        remove_old_heavy: bool = True,
        include_venv: bool = True,
        log: Callable[[str], None] = print,
    ) -> int:
        """Relocate complete Handwriting Automator storage (.venv, weights, glyphs, templates, caches) to another drive."""
        src_ws = self.workspace.resolve()
        dst_ws = Path(target_dir).expanduser().resolve()

        if dst_ws == src_ws:
            log("[Transfer] Destination equals current workspace; migrating C:-drive caches here cleanly...")
            return self.transfer_c_caches_into_workspace(dst_ws, clean_tool_caches=clean_c_tool_caches, log=log)

        if dst_ws.is_relative_to(src_ws) or src_ws.is_relative_to(dst_ws):
            log("[Error] Destination folder cannot be inside or wrap the current workspace folder.")
            return 1

        try:
            dst_ws.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            log(f"[Error] Cannot create destination folder {dst_ws}: {exc}")
            return 1

        # Space check
        c_info = self.detect_c_drive_caches()
        est_ws = (
            _dir_size_bytes(src_ws / ".venv")
            + _dir_size_bytes(src_ws / "DiffusionPen")
            + _dir_size_bytes(src_ws / "data")
            + _dir_size_bytes(src_ws / "input_pdfs")
            + _dir_size_bytes(src_ws / "output_pages")
            + _dir_size_bytes(src_ws / ".cache")
        )
        est_need = est_ws + (c_info["hf_bytes"] if migrate_c_caches else 0)
        free_dst = self.get_free_drive_bytes(dst_ws)
        log(f"[Check Space] Estimated transfer: {format_bytes(est_need)} | Free on destination drive: {format_bytes(free_dst)}")
        if free_dst > 0 and est_need > free_dst - 200 * 1024 * 1024:
            log(f"[Error] Not enough free space on destination ({format_bytes(free_dst)} free, need ~{format_bytes(est_need)}).")
            return 1

        # 1. Core scripts & requirement manifests
        script_files = [
            "1_prepare_dataset.py", "2_finetune_model.py", "3_render_on_template.py",
            "diffusionpen_infer.py", "evaluate_option_b.py", "setup_glyphs.py", "dsa_diagram_renderer.py",
            "download_weights.py", "generate_specimen_pdf.py",
            "requirements.txt", "requirements_option_a.txt", "LICENSE",
        ]
        for fn in script_files:
            sf = src_ws / fn
            if sf.exists() and sf.is_file():
                shutil.copy2(sf, dst_ws / fn)

        # 2. Core packages, data, inputs, outputs, DiffusionPen weights & existing workspace .cache
        for folder_name in ("engine", "gui", "data", "input_pdfs", "output_pages", "DiffusionPen"):
            sf = src_ws / folder_name
            if sf.exists():
                log(f"[Transfer] Copying {folder_name}/ -> {dst_ws / folder_name}...")
                self._copy_dir_contents(sf, dst_ws / folder_name)

        src_cache = src_ws / ".cache"
        dst_cache = dst_ws / ".cache"
        dst_cache.mkdir(parents=True, exist_ok=True)
        if src_cache.exists():
            log(f"[Transfer] Copying .cache/ (configs & local caches) -> {dst_cache}...")
            for entry in src_cache.iterdir():
                if entry.name in ("tmp", "pycache", "home"):
                    continue
                if entry.name == "huggingface" and (entry / "hub").exists():
                    (dst_cache / "huggingface" / "hub").mkdir(parents=True, exist_ok=True)
                    for m_entry in (entry / "hub").iterdir():
                        if m_entry.is_dir() and m_entry.name.startswith("models--"):
                            self._copy_hf_model_dir(m_entry, dst_cache / "huggingface" / "hub" / m_entry.name)
                elif entry.is_dir():
                    self._copy_dir_contents(entry, dst_cache / entry.name)
                elif entry.is_file():
                    shutil.copy2(entry, dst_cache / entry.name)

        # 3. Relocate & self-contain .venv
        if include_venv and (src_ws / ".venv").exists():
            self._relocate_or_contain_venv(src_ws, dst_ws, log)

        # 4. Migrate C-drive caches into dst_ws (after .venv copied any needed uv python runtime)
        if migrate_c_caches or clean_c_tool_caches:
            # Temporarily suppress double venv check if already copied cleanly above
            hub_dst = dst_cache / "huggingface" / "hub"
            hub_dst.mkdir(parents=True, exist_ok=True)
            if migrate_c_caches:
                for mname, src_mp, sz in c_info["hf_models"]:
                    dst_mp = hub_dst / mname
                    log(f"[Migrate C:] Moving {mname} ({format_bytes(sz)}) -> {dst_mp}...")
                    self._copy_hf_model_dir(src_mp, dst_mp)
                    if dst_mp.exists():
                        shutil.rmtree(src_mp, ignore_errors=True)
                for label, src_p, sz in c_info["paddle_dirs"] + c_info["torch_dirs"]:
                    sub_name = label.lstrip(".").replace(" cache", "").strip()
                    dst_p = dst_cache / sub_name
                    log(f"[Migrate C:] Moving {label} ({format_bytes(sz)}) -> {dst_p}...")
                    self._copy_dir_contents(src_p, dst_p)
                    shutil.rmtree(src_p, ignore_errors=True)
            if clean_c_tool_caches:
                for label, src_td, sz in c_info["tool_dirs"]:
                    log(f"[Clean C:] Reclaiming {label} ({format_bytes(sz)}) from {src_td}...")
                    shutil.rmtree(src_td, ignore_errors=True)

        # 5. Persist pointer in app folder (install_location.json) & switch active workspace
        pf = save_workspace_pointer(dst_ws, app_root=self.app_root)
        log(f"[Config] Saved storage location pointer -> {pf}")
        self.switch_workspace(dst_ws, persist_pointer=True, contain_env=True)

        # Ensure bundled scripts exist cleanly even if source workspace only had partial files
        self.ensure_repo_source(log)

        # 6. Clean heavy items in source workspace AFTER verified transfer
        if remove_old_heavy:
            is_git_repo = (src_ws / ".git").exists()
            log(f"[Cleanup] Removing old heavy copies from {src_ws}...")
            # Heavy DiffusionPen checkpoints (not tracked source files)
            for heavy_sub in (
                "diffusionpen_iam_model_path", "stable-diffusion-v1-5",
                "style_models", "finetuned_diffusionpen",
            ):
                hp = src_ws / "DiffusionPen" / heavy_sub
                if hp.exists():
                    if heavy_sub == "style_models" and is_git_repo:
                        for wf in hp.glob("*.pth"):
                            wf.unlink(missing_ok=True)
                    else:
                        shutil.rmtree(hp, ignore_errors=True)

            # Old .cache (safe to delete cleanly after pointer was saved inside app_root/install_location.json)
            if (src_ws / ".cache").exists():
                shutil.rmtree(src_ws / ".cache", ignore_errors=True)

            # Old .venv (skip ONLY if current running GUI Python binary itself lives inside src_ws/.venv!)
            old_venv = src_ws / ".venv"
            if old_venv.exists():
                try:
                    cur_py = Path(sys.executable).resolve()
                    py_inside_old_venv = (not getattr(sys, "frozen", False)) and cur_py.is_relative_to(old_venv.resolve())
                except Exception:
                    py_inside_old_venv = False
                if py_inside_old_venv:
                    log(f"[Note] Running GUI is currently using {old_venv}; next launch will use {dst_ws / '.venv'}. You may delete old .venv after closing.")
                else:
                    shutil.rmtree(old_venv, ignore_errors=True)

            # User data folders (preserve .gitkeep in git repos)
            for data_rel in (
                "data/raw_assignments", "data/processed_dataset",
                "data/user_glyphs", "data/blank_templates",
                "input_pdfs", "output_pages",
            ):
                dp = src_ws / data_rel
                if dp.exists():
                    if is_git_repo:
                        for child in dp.iterdir():
                            if child.name == ".gitkeep":
                                continue
                            if child.is_dir():
                                shutil.rmtree(child, ignore_errors=True)
                            else:
                                child.unlink(missing_ok=True)
                    else:
                        shutil.rmtree(dp, ignore_errors=True)

        log(f"[Success] All files, AI models, and caches transferred cleanly to: {dst_ws}")
        self.refresh_hardware_async(with_disk=True)
        return 0

    def install_linux_desktop_shortcut(self, home_dir: Optional[Path] = None) -> Tuple[bool, str]:
        """Create a standard Freedesktop .desktop launcher & icon inside ~/.local/share/."""
        base_home = Path(home_dir) if home_dir else ORIGINAL_USER_HOME
        apps_dir = base_home / ".local" / "share" / "applications"
        icons_dir = base_home / ".local" / "share" / "icons" / "hicolor" / "256x256" / "apps"
        apps_dir.mkdir(parents=True, exist_ok=True)
        icons_dir.mkdir(parents=True, exist_ok=True)

        icon_dest = icons_dir / "handwriting-automator.png"
        base_res = Path(getattr(sys, "_MEIPASS", self.workspace))
        for cand in (
            base_res / "assets" / "app_icon.png",
            self.workspace / "assets" / "app_icon.png",
        ):
            if cand.exists():
                shutil.copy2(cand, icon_dest)
                break

        appimage = os.environ.get("APPIMAGE", "").strip()
        if appimage:
            exec_cmd = f'"{appimage}"'
        elif getattr(sys, "frozen", False):
            exec_cmd = f'"{sys.executable}"'
        else:
            exec_cmd = f'"{sys.executable}" "{self.workspace / "app.py"}"'

        desktop_file = apps_dir / "handwriting-automator.desktop"
        desktop_file.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Version=1.0\n"
            "Name=Handwriting Automator\n"
            "Comment=Convert Typed Documents & Graphs into Authentic Handwriting\n"
            f"Exec={exec_cmd}\n"
            f"Icon={icon_dest if icon_dest.exists() else 'handwriting-automator'}\n"
            "Categories=Utility;Office;Education;\n"
            "Terminal=false\n",
            encoding="utf-8",
        )
        try:
            desktop_file.chmod(0o755)
        except Exception:
            pass
        return True, str(desktop_file)
