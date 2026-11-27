"""
Builds the lightweight standalone HandwritingAutomator.exe (Dracula Studio + Bootstrapper)
using an isolated minimal PyInstaller environment in build/.build_venv so heavy ML
dependencies (PyTorch, CUDA, PaddleOCR) are NOT baked into the executable.
"""

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
BUILD_VENV = BUILD_DIR / ".build_venv"


def generate_dracula_icon(ico_path: Path):
    """Render a crisp Dracula-themed pen-nib emblem ICO at multi-resolution sizes."""
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Rounded dark square badge (#282A36 with #BD93F9 border)
    d.rounded_rectangle([18, 18, size - 18, size - 18], radius=104, fill=(40, 42, 54, 255), outline=(189, 147, 249, 255), width=16)

    # Stylized notebook ruled lines accent
    for ry in (150, 225, 300, 375):
        d.line([(88, ry), (size - 88, ry)], fill=(68, 71, 90, 255), width=6)

    # Fountain / ballpoint pen nib silhouette in Dracula Pink & Cyan
    nib = [(380, 96), (420, 136), (255, 355), (170, 382), (196, 296)]
    d.polygon(nib, fill=(255, 121, 198, 255))
    d.line([(208, 344), (275, 258)], fill=(40, 42, 54, 255), width=12)
    d.ellipse([264, 246, 290, 272], fill=(139, 233, 253, 255))

    # Handwritten signature swash in Cyan -> Green
    d.arc([95, 330, 330, 425], start=15, end=175, fill=(80, 250, 123, 255), width=14)

    img.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"[Icon] Generated Dracula app icon: {ico_path}")


def run(cmd: list[str]):
    print("$", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    ico_path = ASSETS_DIR / "app_icon.ico"
    generate_dracula_icon(ico_path)

    uv = shutil.which("uv")
    if not uv:
        print("[Error] uv not found on PATH. Install uv or run PyInstaller in a clean venv.")
        sys.exit(1)

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    py_exe = BUILD_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    pyinstaller_exe = BUILD_VENV / ("Scripts/pyinstaller.exe" if sys.platform == "win32" else "bin/pyinstaller")
    if not py_exe.exists():
        run([uv, "venv", str(BUILD_VENV), "--python", "3.11"])
    if not pyinstaller_exe.exists():
        run([uv, "pip", "install", "--python", str(py_exe), "pillow", "pyinstaller"])

    sep = ";" if sys.platform == "win32" else ":"
    run([
        str(pyinstaller_exe),
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name", "HandwritingAutomator",
        "--paths", str(ROOT),
        "--icon", str(ico_path),
        "--add-data", f"{ico_path}{sep}assets",
        "--hidden-import", "PIL._tkinter_finder",
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_DIR / "work"),
        "--specpath", str(BUILD_DIR),
        "app.py",
    ])

    built_exe = DIST_DIR / "HandwritingAutomator.exe"
    root_exe = ROOT / "HandwritingAutomator.exe"
    if built_exe.exists():
        shutil.copy2(built_exe, root_exe)
        size_mb = root_exe.stat().st_size / (1024 * 1024)
        print(f"[Success] Built standalone executable: {root_exe} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
