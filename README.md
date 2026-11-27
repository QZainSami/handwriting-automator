# Handwriting Automator

An end-to-end AI handwriting synthesis and physical notebook compositing pipeline. It transforms digital documents (`.docx`, `.pdf`, `.txt`, `.md`) into authentic, photorealistic handwritten notebook pages composited onto real photos of your physical spiral or ruled paper.

It supports dual-page Left $\leftrightarrow$ Right notebook pagination, authentic ink-paper Multiply blending (letting paper texture and ruled lines show naturally through the ink), multi-variant character sampling (including 3 variations of lowercase `r` and natural alternate forms), organic margin drift, progressive hand fatigue, and DSA tree/graph/table diagram synthesis.

---

## Table of Contents
- [Quick Start: Desktop Studio App (One-Click GUI)](#quick-start-desktop-studio-app-one-click-gui)
- [Privacy & Git Hygiene](#privacy--git-hygiene)
- [Prerequisites & Installation](#prerequisites--installation)
- [Step 1: Collect Handwriting Data & Train Your Model](#step-1-collect-handwriting-data--train-your-model)
  - [How Much Data Do You Need?](#how-much-data-do-you-need)
  - [Option A: Fast Personal Glyph Calibration (Recommended — 1 Page)](#option-a-fast-personal-glyph-calibration-recommended--1-page)
  - [Option B: Neural DiffusionPen Fine-Tuning (5–10 Pages, GPU)](#option-b-neural-diffusionpen-fine-tuning-510-pages-gpu)
- [Step 2: Add Blank Notebook Templates](#step-2-add-blank-notebook-templates)
- [Step 3: Add Your Document to Write Out](#step-3-add-your-document-to-write-out)
- [Step 4: Run the App](#step-4-run-the-app)
- [CLI Options & Features](#cli-options--features)
- [DSA Diagrams (Trees, Graphs & Tables)](#dsa-diagrams-trees-graphs--tables)
- [Project Folder Structure](#project-folder-structure)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Quick Start: Desktop Studio App (One-Click GUI)

Prefer a sleek **dark-mode desktop application** with rounded surfaces and guided steps instead of running terminal commands?

1. **Double-click `HandwritingAutomator.exe`** on Windows (or run `Launch_App.bat` / `python app.py` on Windows & Linux).
2. **Engine Setup Wizard:** On first launch, choose **Option A** (fast lightweight glyph engine, ~180 MB), **Option B** (neural DiffusionPen + TrOCR + PaddleOCR GPU stack & weights), or **Both**. The app automatically sets up `.venv` and downloads everything required for your selection—and you can always download the other option later in **Settings**.
3. **Guided Step-by-Step Studio:**
   - **Step 1 — Handwriting & PDFs:** Generates the 100-box `A–Z`, `a–z`, `0–9`, symbols & alternate letter sheet, guides you to photograph it cleanly, extracts your glyphs with zoomable preview, and lets you upload PDFs/photos of your handwritten pages for DiffusionPen training.
   - **Step 2 — Blank Templates (Optional):** Upload photos of your blank notebook pages (`left_*`, `right_*`, optional `cover_page`), or generate clean digital ruled paper in one click.
   - **Step 3 — Render Assignment:** Pick `.docx`, `.pdf`, `.txt`, or `.md` files (or compose an inline note with DSA tags right inside the app), toggle realism options, and browse rendered pages in the built-in viewer.
   - **Step 4 — DSA Diagrams:** Interactively preview & export handwritten Trees, Graphs, Tables, and 1D Arrays, plus generate the 2-page visual DSA copy reference PDF.

*(Want to rebuild `HandwritingAutomator.exe` from source? Run `python build_exe.py`.)*

---

## Privacy & Git Hygiene

All personal folders are excluded in `.gitignore` (`data/raw_assignments/`, `data/blank_templates/`, `data/processed_dataset/`, `data/user_glyphs/`, `input_pdfs/`, `output_pages/`, and trained DiffusionPen checkpoints). Only empty folder placeholders (`.gitkeep`) are committed, so **your personal handwriting photos, glyph crops, documents, and outputs are never uploaded to GitHub**.

---

## Prerequisites & Installation

### System Requirements
- **OS**: Windows 10/11 (64-bit) or Linux (Ubuntu 20.04+, Debian 11+, Arch, Fedora)
- **Python**: `3.10`, `3.11`, or `3.12`
- **Hardware**:
  - **CPU-only**: Fully supported for calibration (`setup_glyphs.py`) and fast notebook page rendering (`3_render_on_template.py`).
  - **NVIDIA GPU (CUDA, 8GB–24GB VRAM)**: Recommended if running TrOCR transcription (`1_prepare_dataset.py`) and DiffusionPen neural fine-tuning (`2_finetune_model.py`).

### Linux Setup
```bash
# 1. System libraries required by OpenCV / PyMuPDF
sudo apt update && sudo apt install -y git python3 python3-venv python3-pip libgl1-mesa-glx libglib2.0-0

# 2. Clone the repository
git clone https://github.com/QZainSami/handwriting-automator.git
cd handwriting-automator

# 3. Create & activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 4. Install PyTorch (CUDA 12.4 recommended, or omit --index-url for CPU-only)
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 5. Install project dependencies
pip install -r requirements.txt
```

### Windows Setup (PowerShell)
```powershell
# 1. Clone the repository
git clone https://github.com/QZainSami/handwriting-automator.git
cd handwriting-automator

# 2. Create & activate a virtual environment
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1

# 3. Install PyTorch (CUDA 12.4 recommended, or omit --index-url for CPU-only)
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install project dependencies
pip install -r requirements.txt
```

---

## Step 1: Collect Handwriting Data & Train Your Model

Before generating pages, you need to capture your personal handwriting style. Start with **Option A** (required by the main page renderer `3_render_on_template.py`), and optionally run **Option B** if you also want to fine-tune the DiffusionPen neural model on unconstrained writing samples.

### How Much Data Do You Need?

| Approach | Required Samples | Target Folder | Output Location |
| :--- | :--- | :--- | :--- |
| **Option A: Personal Glyph Bank (Recommended)** | **1 single A4 calibration sheet** (100 character boxes: `A–Z`, `a–z`, `0–9`, punctuation, plus optional extra letter variants & 3 `r` styles) | Photo saved in `data/raw_assignments/` | `data/user_glyphs/` |
| **Option B: DiffusionPen Neural Fine-Tuning** | **5–10 handwritten pages** (`.jpg`/`.png` photos or a scanned multi-page `.pdf`), yielding roughly **250–500+ words** | `data/raw_assignments/` | `DiffusionPen/finetuned_diffusionpen/` & `DiffusionPen/style_models/` |

---

### Option A: Fast Personal Glyph Calibration (Recommended — 1 Page)

This builds the high-resolution authentic glyph library used directly by `3_render_on_template.py`.

1. **Generate the printable calibration sheet:**
   ```bash
   python setup_glyphs.py --create_sheet
   ```
   This creates `output_pages/Handwriting_Calibration_Sheet.pdf`.

2. **Fill out & photograph the sheet:**
   - Print the PDF and write cleanly inside each labeled box using your normal blue or black ballpoint pen.
   - Take **1 flat overhead photo** in even desk lighting, making sure all **4 black corner squares** are visible.
   - Save the photo to `data/raw_assignments/glyph_sheet.jpg`.

3. **Extract your personal glyph bank automatically:**
   ```bash
   python setup_glyphs.py --extract data/raw_assignments/glyph_sheet.jpg
   ```
   - Automatically detects the 4 black corner markers, corrects camera tilt, strips paper & guide lines, and saves transparent RGBA glyphs to `data/user_glyphs/` (`upper/`, `lower/`, `digits/`, `symbols/`).
   - Optional ink mode: pass `--ink original` (default, keeps your pen's exact ink color), `--ink blue`, or `--ink black`.
   - Open `output_pages/extracted_glyphs_preview.png` to inspect all extracted characters visually.

> **Tip on Variations (`a`, `e`, `o`, `r`, `s`, `t`, `w`):** Filling the last row's alternate boxes (`r (print)`, `r (hook)`, `r (cursive)`, `a (alt)`, etc.) activates the multi-variant engine so repeated letters (`oo`, `ee`, `tt`, `ss`) and `r` styles vary naturally just like real human handwriting.

---

### Option B: Neural DiffusionPen Fine-Tuning (5–10 Pages, GPU)

If you want to prepare a labeled word dataset from unconstrained handwritten assignments and fine-tune the MobileNetV2 Style Encoder + DiffusionPen Latent UNet:

1. **Collect handwriting samples (`5–10 pages`):**
   - Gather **5 to 10 clear photos** (`.jpg`, `.png`) or **1 multi-page scanned `.pdf`** of your natural handwriting (**~250–500+ words** recommended; avoid heavy glare or shadows).
   - Place them inside:
     ```
     data/raw_assignments/
     ```

2. **Download base AI model weights:**
   ```bash
   python download_weights.py
   ```
   Pulls pretrained `konnik/DiffusionPen` weights, `stable-diffusion-v1-5` VAE/scheduler, `google/canine-c`, and `microsoft/trocr-large-handwritten`.

3. **Auto-crop & transcribe your words (`1_prepare_dataset.py`):**
   ```bash
   python 1_prepare_dataset.py
   ```
   - Runs PaddleOCR word detection, strips ruled notebook lines with OpenCV, transcribes words via Microsoft TrOCR, and saves clean crops + `labels.txt` inside `data/processed_dataset/`.

4. **Fine-tune the Style Encoder & Diffusion UNet (`2_finetune_model.py`):**
   ```bash
   python 2_finetune_model.py --diffusion_epochs 150 --batch_size 16
   ```
   - Stage 1 fine-tunes the `mobilenetv2_100` Style Encoder on `writer_0`.
   - Stage 2 fine-tunes DiffusionPen UNet weights for 150 epochs and saves checkpoints to `DiffusionPen/finetuned_diffusionpen/`. *(If you run out of VRAM, lower `--batch_size` to `8` or `4`.)*

---

## Step 2: Add Blank Notebook Templates

1. Take clear, flat, top-down photos of blank pages from the notebook you want the AI to write on.
2. Put `left` or `right` in the filenames so the renderer automatically respects spiral ring clearance and outer margins:
   ```
   data/blank_templates/left_page.jpg
   data/blank_templates/right_page.jpg
   ```
   *(You can also add multiple variants such as `left_page2.jpg`, `right_page2.jpg`.)*

### Optional: Custom Pre-Written Cover Page (Page 1 Header)
If you want to physically handwrite your own large Subject title, Name, Class, and Enrollment at the top of Page 1:
1. Write lines 1–3 on real notebook paper, photograph it, and save as `data/blank_templates/cover_page.jpg`.
2. Pass `--cover_template data/blank_templates/cover_page.jpg --start_line_p1 4` (or let `detect_prewritten_lines` auto-detect where your ink ends). Page 1 will keep your real header intact and begin AI writing immediately beneath it.

---

## Step 3: Add Your Document to Write Out

Place any digital assignment or notes document (`.docx`, `.pdf`, `.txt`, or `.md`) into:
```
input_pdfs/
```
For example:
```
input_pdfs/my_assignment.docx
```

---

## Step 4: Run the App

Run the notebook page renderer:
```bash
python 3_render_on_template.py
```
Or specify an explicit input file and custom output PDF name:
```bash
python 3_render_on_template.py --pdf input_pdfs/my_assignment.docx --output output_pages/my_assignment_handwritten.pdf
```

Your rendered notebook pages will be saved in `output_pages/`:
- **Compiled Multi-Page PDF**: `output_pages/final_handwritten.pdf` (or your `--output` path)
- **Individual High-Res PNGs**: `output_pages/page_001.png`, `page_002.png`, ...

---

## CLI Options & Features

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--pdf` / `--input_file` | Auto-detects in `input_pdfs/` | Input `.docx`, `.pdf`, `.txt`, or `.md` file to write out. |
| `--templates_dir` | `data/blank_templates` | Folder containing `left_*` and `right_*` blank notebook photos. |
| `--output` | `output_pages/final_handwritten.pdf` | Destination path for the compiled multi-page PDF. |
| `--r_style` | `mix` | Lowercase `r` style: `mix` (natural variation), `print`, `hook`, or `cursive`. |
| `--cover_template` | `None` (auto-detects `*cover*`) | Optional custom Page 1 photo containing physically written name/subject lines. |
| `--start_line_p1` | `None` (auto-detects) | 0-indexed starting ruled line for Page 1 when using a cover template. |
| `--date` | `None` (omitted) | Optional handwritten date string to write on the notebook Date header. |
| `--clean_printed_date` | `False` | Cleanly erase factory-printed `Date ____` label from blank notebook pages. |
| `--page_numbers` | `False` (disabled) | Enable tiny handwritten corner page numbers (`Page 1`, `Page 2`, ...). |
| `--no_optics` | `False` | Disable subtle camera vignette & spiral binding contact shadow. |
| `--no_fatigue` | `False` | Disable progressive forward slant & word-spacing relaxation across pages. |
| `--no_correction` | `False` | Disable single-stroke natural typo slip + pen correction behavior. |

### Built-In Realism Pipeline
- **Physical Multiply Ink Blending**: Translucent ink blends optically over paper grain and ruled lines without artificial white boxes.
- **True Cursive Stroke Connectors & Micro-Variation**: Bridges common cursive pairs (`th`, `he`, `in`, `er`, `re`, etc.) with subtle ballpoint curves, plus word-level baseline micro-arcs and per-word cap-height rhythm jitter.
- **2D Ruled-Line Curve Tracking**: Samples horizontal ruled lines column-by-column using `scipy.signal.find_peaks` + interpolation so words follow real page curvature.
- **Native Word (`.docx`) Tables & Lists + Inline DSA Diagrams**: Preserves `.docx` bullets (`•`), lettered questions, numbered steps, AND automatically renders embedded `.docx` tables or Markdown/inline `[TREE: ...]`, `[GRAPH: ...]`, `[TABLE: ...]`, `[ARRAY: ...]` blocks directly onto the notebook lines.
- **Multi-Line Heading Underlines**: Freehand ballpoint underlines with natural pressure taper automatically span wrapped multi-line titles and headings.

---

## DSA Diagrams (Trees, Graphs & Tables)

You can also generate freehand ballpoint Data Structures & Algorithms diagrams (`dsa_diagram_renderer.py`) using your extracted handwriting glyphs:

```bash
# Generate demo BST tree, directed graph, DP table, and 1D array
python dsa_diagram_renderer.py --type all

# Blend a binary search tree directly onto a notebook template photo
python dsa_diagram_renderer.py --type tree --template data/blank_templates/right_page.jpg --x 1100 --y 1300
```

Need custom handwritten diagram training data? Generate the 2-page visual DSA reference sheet:
```bash
python generate_specimen_pdf.py
```

---

## Project Folder Structure

```plaintext
handwriting-automator/
├── data/
│   ├── raw_assignments/              # INPUT (gitignored): Photos/PDFs of your handwriting samples
│   ├── processed_dataset/            # AUTO-GENERATED (gitignored): Word crops & labels.txt
│   ├── user_glyphs/                  # AUTO-GENERATED (gitignored): Clean character PNGs (upper, lower, digits, symbols)
│   └── blank_templates/              # INPUT (gitignored): Blank left_*.jpg & right_*.jpg notebook photos
├── input_pdfs/                       # INPUT (gitignored): Assignments/documents (.docx, .pdf, .txt) to write
├── output_pages/                     # OUTPUT (gitignored): Generated page PNGs & compiled PDFs
├── DiffusionPen/                     # DiffusionPen architecture, encoders & checkpoints
├── gui/                              # Rounded PySide6 desktop GUI modules (views, theme, backend)
├── assets/app_icon.ico               # Desktop app icon
├── app.py                            # Desktop GUI entry point (`python app.py`)
├── Launch_App.bat                    # One-click Windows launcher
├── HandwritingAutomator.exe          # Standalone Windows single-file GUI executable
├── build_exe.py                      # Rebuilds HandwritingAutomator.exe via isolated PyInstaller venv
├── setup_glyphs.py                   # 1-page Calibration Sheet PDF generator & perspective glyph extractor
├── download_weights.py               # Downloads base DiffusionPen, SD VAE, Canine & TrOCR weights
├── 1_prepare_dataset.py              # Crops words, strips ruled lines, & transcribes via TrOCR
├── 2_finetune_model.py               # Fine-tunes Style Encoder & DiffusionPen UNet
├── 3_render_on_template.py           # Main dual-page handwriting renderer & PDF compiler
├── dsa_diagram_renderer.py           # Freehand BST tree, graph, table, & array diagram generator
├── generate_specimen_pdf.py          # Generates 2-page DSA diagram training reference PDF
├── requirements_option_a.txt         # Lightweight Option A dependencies only
├── requirements.txt                  # Full Option A + Option B dependencies
└── README.md
```

---

## Troubleshooting

- **`No personal handwriting glyphs found in data/user_glyphs/`:**
  Run `python setup_glyphs.py --create_sheet`, write each character inside its box, photograph the page, and extract with `python setup_glyphs.py --extract data/raw_assignments/glyph_sheet.jpg`.
- **Corner fiducial alignment warning in `setup_glyphs.py`:**
  Make sure all 4 solid black corner squares are inside the photo frame against a reasonably light background with no fingers covering them.
- **CUDA Out of Memory during DiffusionPen training (`2_finetune_model.py`):**
  Lower batch size: `python 2_finetune_model.py --batch_size 8` (or `--batch_size 4`).
- **Text overlaps spiral ring holes:**
  Ensure blank template filenames in `data/blank_templates/` contain `left` (spiral on right) or `right` (spiral on left).
- **PaddleOCR fails on Linux (`libGL.so.1` missing):**
  Install OpenGL packages: `sudo apt install -y libgl1-mesa-glx libglib2.0-0`.

---

## License

This project uses the MIT License (see `LICENSE`) and builds on components from [DiffusionPen](https://github.com/konnik/DiffusionPen) (Apache-2.0 License) and Stable Diffusion v1.5 (`DiffusionPen/LICENSE`).
