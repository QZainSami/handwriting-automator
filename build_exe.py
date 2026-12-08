"""
Cross-platform builder for Handwriting Automator (Windows .exe + Universal Linux AppDir / tar.gz):
- Windows: fast single-file HandwritingAutomator.exe (~26 MB) with pruned unused Qt DLLs
- Linux: universal x86_64/arm64 bundle preserving XCB + Wayland + DBus/OpenGL libs so it works
  across Ubuntu, Debian, Fedora, Arch, openSUSE, and derivatives (and packages neatly into AppImage).
"""

import argparse
import os
import platform
import shutil
import stat
import subprocess
import tarfile
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
BUILD_VENV = BUILD_DIR / ".build_venv"

WIN_PRUNE_DLL_PREFIXES = (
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
    "qsvgicon",
)

# On Linux, Qt xcb & wayland plugins depend on Qt6DBus, Qt6OpenGL, and Wayland client libs.
LINUX_PRUNE_SO_PREFIXES = (
    "libqt6quick",
    "libqt6qml",
    "libqt6pdf",
    "libqt6sql",
    "libqt6test",
    "libqt6virtualkeyboard",
    "libqt6printsupport",
    "libqt6concurrent",
    "libqt6designer",
)

WIN_SPEC_TEMPLATE = r'''# -*- mode: python ; coding: utf-8 -*-
import os

a = Analysis(
    [r"{app_py}"],
    pathex=[r"{root}"],
    binaries=[],
    datas=[(r"{ico_path}", "assets"), (r"{png_path}", "assets"), (r"{chev_path}", "assets"), (r"{bundled_repo}", "bundled_repo")],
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

LINUX_SPEC_TEMPLATE = r'''# -*- mode: python ; coding: utf-8 -*-
import os

a = Analysis(
    [r"{app_py}"],
    pathex=[r"{root}"],
    binaries=[],
    datas=[(r"{png_path}", "assets"), (r"{chev_path}", "assets"), (r"{bundled_repo}", "bundled_repo")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=[
        "tkinter", "_tkinter", "unittest", "pydoc", "doctest", "pdb", "bdb",
        "matplotlib", "numpy", "scipy", "cv2", "PIL", "fitz", "torch",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets",
        "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtXml",
        "PySide6.QtPrintSupport", "PySide6.QtConcurrent", "PySide6.QtPdf",
    ],
    noarchive=False,
    optimize=1,
)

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
    [],
    exclude_binaries=True,
    name="HandwritingAutomator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="HandwritingAutomator-Linux",
)
'''


def generate_app_icons(ico_path: Path, png_path: Path):
    """Render crisp multi-resolution studio pen-nib emblems (.ico + .png)."""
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
    img.resize((256, 256), Image.Resampling.LANCZOS).save(png_path, format="PNG")
    print(f"[Icon] Generated app icons: {ico_path.name}, {png_path.name}")


def run(cmd: list[str]):
    print("$", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)


def _ensure_build_venv(target: str) -> tuple[Path, Path]:
    uv = shutil.which("uv")
    if not uv:
        print("[Error] uv not found on PATH.")
        sys.exit(1)

    # Keep uv caches/python strictly inside ROOT/.cache/uv
    os.environ.setdefault("UV_CACHE_DIR", str(ROOT / ".cache" / "uv" / "cache"))
    os.environ.setdefault("UV_PYTHON_INSTALL_DIR", str(ROOT / ".cache" / "uv" / "python"))

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    is_win = (target == "windows")
    py_exe = BUILD_VENV / ("Scripts/python.exe" if is_win else "bin/python")
    pyinstaller_exe = BUILD_VENV / ("Scripts/pyinstaller.exe" if is_win else "bin/pyinstaller")
    local_py_cands = list((ROOT / ".cache" / "uv" / "python").glob("cpython-*/python.exe" if is_win else "cpython-*/bin/python3"))
    py_arg = str(local_py_cands[0]) if local_py_cands else "3.11"
    if not py_exe.exists():
        run([uv, "venv", str(BUILD_VENV), "--python", py_arg, "--relocatable"])
    elif local_py_cands:
        probe = subprocess.run([str(py_exe), "-c", "import sys"], capture_output=True)
        if probe.returncode != 0:
            run([uv, "venv", str(BUILD_VENV), "--python", py_arg, "--allow-existing", "--relocatable"])
    if not pyinstaller_exe.exists():
        run([uv, "pip", "install", "--python", str(py_exe), "pillow", "pyinstaller", "PySide6-Essentials"])
    return py_exe, pyinstaller_exe


def _make_executable(path: Path):
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def package_linux_bundle(png_path: Path):
    """Assemble both a universal AppDir (for appimagetool) and a standalone .tar.gz archive."""
    bundle_src = DIST_DIR / "HandwritingAutomator-Linux"
    if not bundle_src.exists():
        raise FileNotFoundError(f"Expected Linux dist folder missing: {bundle_src}")

    # Copy user-facing scripts alongside so offline/portable tar users already have every script
    portable_files = [
        "1_prepare_dataset.py", "2_finetune_model.py", "3_render_on_template.py",
        "diffusionpen_infer.py", "evaluate_option_b.py", "setup_glyphs.py", "dsa_diagram_renderer.py",
        "download_weights.py", "generate_specimen_pdf.py",
        "requirements.txt", "requirements_option_a.txt", "LICENSE",
    ]
    tar_stage = BUILD_DIR / "HandwritingAutomator-Linux-x86_64"
    if tar_stage.exists():
        shutil.rmtree(tar_stage)
    tar_stage.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle_src, tar_stage / "bin")
    for fname in portable_files:
        src = ROOT / fname
        if src.exists():
            shutil.copy2(src, tar_stage / fname)
    for rel_extra in (
        "engine/__init__.py",
        "engine/image_io.py",
        "engine/doc_parser.py",
        "engine/template_analyzer.py",
        "engine/page_effects.py",
        "gui/__init__.py",
        "gui/api_helper.py",
        "gui/secret_store.py",
    ):
        src_e = ROOT / rel_extra
        if src_e.exists():
            dst_e = tar_stage / rel_extra
            dst_e.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_e, dst_e)
    for dname in ("data/raw_assignments", "data/blank_templates", "data/processed_dataset", "data/user_glyphs", "input_pdfs", "output_pages"):
        (tar_stage / dname).mkdir(parents=True, exist_ok=True)

    run_sh = tar_stage / "HandwritingAutomator"
    run_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland;xcb}"\n'
        'exec "$HERE/bin/HandwritingAutomator" "$@"\n',
        encoding="utf-8",
    )
    _make_executable(run_sh)

    arch = platform.machine() or "x86_64"
    tar_out = DIST_DIR / f"HandwritingAutomator-Linux-{arch}.tar.gz"
    with tarfile.open(tar_out, "w:gz") as tf:
        tf.add(tar_stage, arcname=tar_stage.name)
    print(f"[Success] Created portable Linux archive: {tar_out} ({tar_out.stat().st_size / (1024*1024):.2f} MB)")

    # Build standard AppDir layout for appimagetool
    appdir = BUILD_DIR / "AppDir"
    if appdir.exists():
        shutil.rmtree(appdir)
    usr_bin = appdir / "usr" / "bin"
    usr_bin.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle_src, usr_bin)

    desktop_txt = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Handwriting Automator\n"
        "Comment=Convert Typed Documents & Graphs into Authentic Handwriting\n"
        "Exec=HandwritingAutomator\n"
        "Icon=handwriting-automator\n"
        "Categories=Utility;Office;\n"
        "Terminal=false\n"
    )
    (appdir / "handwriting-automator.desktop").write_text(desktop_txt, encoding="utf-8")
    shutil.copy2(png_path, appdir / "handwriting-automator.png")
    shutil.copy2(png_path, appdir / ".DirIcon")

    apprun = appdir / "AppRun"
    apprun.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'HERE="$(dirname "$(readlink -f "${0}")")"\n'
        'export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland;xcb}"\n'
        'exec "$HERE/usr/bin/HandwritingAutomator" "$@"\n',
        encoding="utf-8",
    )
    _make_executable(apprun)
    print(f"[AppImage] Prepared AppDir at: {appdir}")


def _stage_bundled_repo() -> Path:
    """Gather core Option A + DiffusionPen Python scripts cleanly for offline standalone binaries (<300 KB)."""
    stage = BUILD_DIR / "bundled_repo"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    root_files = [
        "1_prepare_dataset.py", "2_finetune_model.py", "3_render_on_template.py",
        "diffusionpen_infer.py", "evaluate_option_b.py", "setup_glyphs.py", "dsa_diagram_renderer.py",
        "download_weights.py", "generate_specimen_pdf.py",
        "requirements.txt", "requirements_option_a.txt", "LICENSE",
        "gui/__init__.py", "gui/api_helper.py", "gui/secret_store.py",
    ]
    for fn in root_files:
        src = ROOT / fn
        if src.exists():
            dest = stage / fn
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

    eng_src = ROOT / "engine"
    if eng_src.exists():
        for fp in eng_src.glob("*.py"):
            dest = stage / "engine" / fp.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dest)

    dp_src = ROOT / "DiffusionPen"
    if dp_src.exists():
        for ext in ("*.py", "*.json", "*.txt"):
            for fp in dp_src.rglob(ext):
                rel = fp.relative_to(ROOT)
                rel_low = [p.lower() for p in rel.parts]
                # Skip large downloaded weights, checkpoints, or cached outputs
                if any(bad in rel_low for bad in ("finetuned_diffusionpen", "diffusionpen_iam_model_path", "stable-diffusion-v1-5", "style_models", "iam_data", "__pycache__")):
                    continue
                if fp.stat().st_size > 500_000:
                    continue
                dest = stage / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fp, dest)
    return stage


def main():
    parser = argparse.ArgumentParser(description="Build standalone Handwriting Automator binary")
    parser.add_argument("--target", choices=["auto", "windows", "linux"], default="auto")
    parser.add_argument("--package-linux", action="store_true", help="Assemble AppDir and .tar.gz after Linux build")
    args = parser.parse_args()

    target = args.target
    if target == "auto":
        target = "windows" if sys.platform == "win32" else "linux"

    ico_path = ASSETS_DIR / "app_icon.ico"
    png_path = ASSETS_DIR / "app_icon.png"
    generate_app_icons(ico_path, png_path)

    _, pyinstaller_exe = _ensure_build_venv(target)
    chev_path = ASSETS_DIR / "chevron_down.svg"
    bundled_repo_dir = _stage_bundled_repo()
    spec_file = BUILD_DIR / "HandwritingAutomator.spec"

    if target == "windows":
        spec_content = WIN_SPEC_TEMPLATE.format(
            app_py=str(ROOT / "app.py"),
            root=str(ROOT),
            ico_path=str(ico_path),
            png_path=str(png_path),
            chev_path=str(chev_path),
            bundled_repo=str(bundled_repo_dir),
            prune_tuple=repr(WIN_PRUNE_DLL_PREFIXES),
        )
    else:
        spec_content = LINUX_SPEC_TEMPLATE.format(
            app_py=str(ROOT / "app.py"),
            root=str(ROOT),
            png_path=str(png_path),
            chev_path=str(chev_path),
            bundled_repo=str(bundled_repo_dir),
            prune_tuple=repr(LINUX_PRUNE_SO_PREFIXES),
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

    if target == "windows":
        built_exe = DIST_DIR / "HandwritingAutomator.exe"
        root_exe = ROOT / "HandwritingAutomator.exe"
        if built_exe.exists():
            try:
                shutil.copy2(built_exe, root_exe)
                size_mb = root_exe.stat().st_size / (1024 * 1024)
                print(f"[Success] Built fast standalone executable: {root_exe} ({size_mb:.2f} MB)")
            except PermissionError as exc:
                print(f"[Warning] Built {built_exe}, but root {root_exe.name} is currently open/locked ({exc}). Close it and re-copy if needed.")
    else:
        if args.package_linux:
            package_linux_bundle(png_path)
        else:
            print(f"[Success] Built Linux directory bundle at: {DIST_DIR / 'HandwritingAutomator-Linux'}")


if __name__ == "__main__":
    main()
