"""
Builds the fast, slim standalone HandwritingAutomator.exe (PySide6 native UI + Bootstrapper)
using an isolated build venv (build/.build_venv) and stripping unused Qt DLLs/plugins so the
executable launches quickly and stays compact.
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

PRUNE_DLL_PREFIXES = (
    "opengl32sw",
    "qt6quick",
    "qt6qml",
    "qt6pdf",
    "qt6network",
    "qt6sql",
    "qt6test",
    "qt6opengl",
    "qt6virtualkeyboard",
    "qt6printsupport",
    "qt6concurrent",
    "qt6dbus",
    "qt6designer",
    "qminimal",
    "qoffscreen",
    "qdirect2d",
    "qsvgicon",  # we only use QtSvg widget/renderer
)

SPEC_TEMPLATE = r'''# -*- mode: python ; coding: utf-8 -*-
import os

a = Analysis(
    [r"{app_py}"],
    pathex=[r"{root}"],
    binaries=[],
    datas=[(r"{ico_path}", "assets"), (r"{chev_path}", "assets")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=[
        "tkinter", "_tkinter", "unittest", "pydoc", "doctest", "pdb", "bdb",
        "matplotlib", "numpy", "scipy", "cv2", "PIL", "fitz", "torch",
        "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick",
        "PySide6.QtQuickWidgets", "PySide6.QtSql", "PySide6.QtTest",
        "PySide6.QtXml", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets",
        "PySide6.QtPrintSupport", "PySide6.QtConcurrent", "PySide6.QtDBus",
        "PySide6.QtPdf",
    ],
    noarchive=False,
    optimize=1,
)

# Prune heavy unused Qt DLLs & translations for ultra-fast single-file startup
PRUNE = {prune_tuple}
a.binaries = [
    b for b in a.binaries
    if not any(os.path.basename(b[0]).lower().startswith(p) for p in PRUNE)
]
a.datas = [
    d for d in a.datas
    if "translations" not in os.path.normpath(d[0]).lower().split(os.sep)
    and not d[0].lower().endswith(".qm")
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="HandwritingAutomator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=r"{ico_path}",
)
'''


def generate_app_icon(ico_path: Path):
    """Render crisp multi-resolution studio pen-nib emblem ICO."""
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    d.rounded_rectangle(
        [18, 18, size - 18, size - 18],
        radius=116,
        fill=(40, 42, 54, 255),
        outline=(189, 147, 249, 255),
        width=16,
    )
    for ry in (150, 225, 300, 375):
        d.line([(88, ry), (size - 88, ry)], fill=(68, 71, 90, 255), width=6)

    nib = [(380, 96), (420, 136), (255, 355), (170, 382), (196, 296)]
    d.polygon(nib, fill=(255, 121, 198, 255))
    d.line([(208, 344), (275, 258)], fill=(40, 42, 54, 255), width=12)
    d.ellipse([264, 246, 290, 272], fill=(139, 233, 253, 255))
    d.arc([95, 330, 330, 425], start=15, end=175, fill=(80, 250, 123, 255), width=14)

    img.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"[Icon] Generated app icon: {ico_path}")


def run(cmd: list[str]):
    print("$", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    ico_path = ASSETS_DIR / "app_icon.ico"
    generate_app_icon(ico_path)

    uv = shutil.which("uv")
    if not uv:
        print("[Error] uv not found on PATH.")
        sys.exit(1)

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    py_exe = BUILD_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    pyinstaller_exe = BUILD_VENV / ("Scripts/pyinstaller.exe" if sys.platform == "win32" else "bin/pyinstaller")
    pyside_check = BUILD_VENV / "Lib/site-packages/PySide6"
    if not py_exe.exists():
        run([uv, "venv", str(BUILD_VENV), "--python", "3.11"])
    if not pyinstaller_exe.exists() or not pyside_check.exists():
        run([uv, "pip", "install", "--python", str(py_exe), "pillow", "pyinstaller", "PySide6-Essentials"])

    spec_file = BUILD_DIR / "HandwritingAutomator.spec"
    chev_path = ASSETS_DIR / "chevron_down.svg"
    spec_content = SPEC_TEMPLATE.format(
        app_py=str(ROOT / "app.py"),
        root=str(ROOT),
        ico_path=str(ico_path),
        chev_path=str(chev_path),
        prune_tuple=repr(PRUNE_DLL_PREFIXES),
    )
    spec_file.write_text(spec_content, encoding="utf-8")

    run([
        str(pyinstaller_exe),
        "--noconfirm",
        "--clean",
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_DIR / "work"),
        str(spec_file),
    ])

    built_exe = DIST_DIR / "HandwritingAutomator.exe"
    root_exe = ROOT / "HandwritingAutomator.exe"
    if built_exe.exists():
        shutil.copy2(built_exe, root_exe)
        size_mb = root_exe.stat().st_size / (1024 * 1024)
        print(f"[Success] Built fast standalone executable: {root_exe} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
