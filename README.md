<div align="center">

# ✍️ Handwriting Automator

**Turn digital documents (`.docx`, `.pdf`, `.txt`, `.md`)—including graphs and tables—into photorealistic handwritten notebook pages in your own handwriting.**

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-BD93F9?style=for-the-badge)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-50FA7B?style=for-the-badge)](LICENSE)
[![OS: Windows & Linux](https://img.shields.io/badge/OS-Windows%20|%20Linux-8BE9FD?style=for-the-badge)](#quick-start-one-click-desktop-app)

</div>

---

## What It Does

**Handwriting Automator** learns how *you* write—down to your pen ink color, letter variations, cursive pairs, natural slant drift, and margin rhythm—and writes entire assignments or study notes onto real photos of your spiral or lined notebook pages (or auto-generated digital ruled sheets).

### ✨ Key Highlights
- **One-Click Desktop App (`HandwritingAutomator.exe`)**: Fast, modern dark-mode desktop studio with rounded cards, live previews, zoom lightbox, and zero terminal setup required.
- **Two Flexible Engines (Pick What Fits Your PC)**:
  - **Option A — Fast Personal Glyph Engine (Recommended)**: Needs just **1 calibration photo** (`A–Z`, `a–z`, `0–9`, punctuation), runs on any CPU in seconds per page, and delivers razor-sharp pen strokes.
  - **Option B — Neural DiffusionPen Fine-Tuning (Optional GPU)**: Downloads PyTorch + PaddleOCR + TrOCR + DiffusionPen weights (`download_weights.py`) to auto-transcribe **5–10 handwritten pages** and fine-tune generative diffusion checkpoints.
- **Graphs & Tables Built Right In**: Renders freehand **directed/undirected weighted graphs**, **binary trees**, **multi-column tables**, and **1D arrays** directly inline from Word (`.docx`) tables, Markdown pipe tables, or simple tags (`[GRAPH: ...]`, `[TABLE: ...]`, `[TREE: ...]`, `[ARRAY: ...]`).
- **Photorealistic Paper & Ink Physics**:
  - **Multiply Ink Blending**: Paper fibers and ruled lines naturally show through translucent ballpoint ink.
  - **2D Ruled-Line Curve Tracking**: Follows natural camera curve and perspective line-by-line across every page.
  - **Human Realism Controls**: Connected cursive stroke pairs (`th`, `he`, `in`, `re`, ...), multi-variant characters (3 lowercase `r` forms + alternate letters), multi-line heading underlines, subtle camera lens vignette, spiral binding shadow, progressive hand fatigue, and realistic single-stroke typo corrections.
- **Your Data Stays Private**: All handwriting samples, extracted glyphs, blank templates, input documents, and output PDFs are excluded in `.gitignore`.

---

## Desktop App Screenshots

### 1. First-Launch Engine Setup Wizard
Pick **Option A** (lightweight & instant on CPU), **Option B** (full GPU Deep Learning stack + weights), or **Both** right at startup. You can always install the other option later in **Settings**.

![Engine Setup Wizard](assets/screenshots/01_setup_wizard.png)

### 2. Step 1 — Handwriting Calibration & Writing Samples
Print the 100-box calibration sheet (`A–Z`, `a–z`, `0–9`, symbols & alternate letter variants), snap one overhead photo with all 4 corner markers visible, and preview your extracted glyph bank—plus manage any handwritten PDFs or photos for Option B training.

![Collect Handwriting](assets/screenshots/02_collect_handwriting.png)

### 3. Step 2 — Blank Notebook Templates *(Optional)*
Upload overhead photos of your own spiral or ruled notebook (`left_*`, `right_*`, or a pre-written `cover_page` with your handwritten Name/Title at the top)—or generate clean cream digital ruled paper in one click.

![Blank Notebook Templates](assets/screenshots/03_blank_templates.png)

### 4. Step 3 — Assignment Render Studio
Select any `.docx`, `.pdf`, `.txt`, or `.md` document (or compose a Markdown note right inside the studio), customize realism switches, and inspect every generated page with click-to-zoom preview.

![Assignment Render Studio](assets/screenshots/04_render_studio.png)

### 5. Step 4 — Graphs & Tables Studio
Interactively generate and preview hand-drawn weighted graphs, tables, trees, and 1D arrays in your own handwriting—ready to paste inline or composite onto any notebook page.

![Graphs and Tables Studio](assets/screenshots/05_graphs_and_tables.png)

### 6. Settings & Option Downloader
Check live GPU/CUDA diagnostics, inspect installed packages and cached checkpoints, or download **Option A / Option B** components later anytime.

![Settings and Downloads](assets/screenshots/06_settings_downloads.png)

---

## Quick Start (One-Click Desktop App)

1. Download or clone this repository:
   ```bash
   git clone https://github.com/QZainSami/handwriting-automator.git
   cd handwriting-automator
   ```
2. Launch **`HandwritingAutomator.exe`** on Windows (or run `Launch_App.bat` / `python app.py` on Windows & Linux).
3. On first launch, choose **Option A** (recommended), **Option B**, or **Both**—the app automatically sets up `.venv` and downloads everything needed.
4. Follow Steps **1 → 2 → 3** in the left sidebar to capture your handwriting, pick your notebook pages (optional), and render your first handwritten PDF!

*(Want to rebuild `HandwritingAutomator.exe` from source? Run `python build_exe.py`.)*

---

## Which Option Should You Choose?

| Feature | **Option A: Personal Glyph Engine** *(Recommended)* | **Option B: DiffusionPen Neural Fine-Tuning** |
| :--- | :--- | :--- |
| **Data Needed** | **1 single A4 calibration sheet** (`A–Z`, `a–z`, `0–9`, punctuation) | **5–10 handwritten pages** (`.pdf` or photos, ~250–500+ words) |
| **Download Size** | **~180 MB** lightweight packages | **~4.5+ GB** pretrained weights + PyTorch / CUDA stack |
| **Hardware** | Runs fast on **any CPU** | **NVIDIA GPU (8GB–24GB VRAM)** recommended |
| **Output Location** | `data/user_glyphs/` | `DiffusionPen/finetuned_diffusionpen/` & `style_models/` |

> **Tip:** Start with **Option A**—you'll be rendering full multi-page notebook assignments in under 5 minutes. You can always open **Settings** inside the app later to download **Option B**.

---

## Command-Line Usage (Optional Advanced Workflow)

Prefer running steps directly in a terminal? Here is the full CLI pipeline.

### 1. Environment Installation
<details>
<summary><b>Windows (PowerShell) & Linux Setup Commands</b></summary>

**Windows (PowerShell):**
```powershell
git clone https://github.com/QZainSami/handwriting-automator.git
cd handwriting-automator
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# For Option A only (CPU, fast & lightweight):
pip install -r requirements_option_a.txt

# Or for Full Option A + Option B (PyTorch CUDA 12.4 + DiffusionPen):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Linux:**
```bash
sudo apt update && sudo apt install -y git python3 python3-venv python3-pip libgl1-mesa-glx libglib2.0-0
git clone https://github.com/QZainSami/handwriting-automator.git
cd handwriting-automator
python3 -m venv .venv && source .venv/bin/activate

pip install -r requirements_option_a.txt
# Or add PyTorch + requirements.txt for Option B
```
</details>

### 2. Step 1 — Calibrate Handwriting (Option A) or Fine-Tune (Option B)

**Option A (1 Page Calibration Sheet):**
```bash
# 1. Generate output_pages/Handwriting_Calibration_Sheet.pdf (100 boxes)
python setup_glyphs.py --create_sheet

# 2. Print, write inside boxes with your normal pen, take 1 flat photo (all 4 corner squares visible), then extract:
python setup_glyphs.py --extract data/raw_assignments/glyph_sheet.jpg --ink original
```
- Optional `--ink` choices: `original`, `blue`, or `black`.
- Visually inspect `output_pages/extracted_glyphs_preview.png`.

**Option B (5–10 Pages DiffusionPen Training):**
```bash
# Put 5-10 handwriting photos or a scanned PDF into data/raw_assignments/
python download_weights.py
python 1_prepare_dataset.py
python 2_finetune_model.py --diffusion_epochs 150 --batch_size 16
```

### 3. Step 2 — Add Blank Notebook Templates *(Optional)*
Save clear overhead photos of blank notebook pages in `data/blank_templates/` with `left` or `right` in the filename (`left_page.jpg`, `right_page.jpg`). Or open the desktop GUI and click **Generate Digital Ruled Paper** in one click!

- *Optional Custom Cover Page:* Photograph a sheet with your own handwritten Subject/Name on lines 1–3 as `cover_page.jpg` and pass `--cover_template data/blank_templates/cover_page.jpg --start_line_p1 4`.

### 4. Step 3 — Render Your Document
Drop your `.docx`, `.pdf`, `.txt`, or `.md` file inside `input_pdfs/` and run:
```bash
python 3_render_on_template.py --pdf input_pdfs/my_assignment.docx --output output_pages/my_assignment_handwritten.pdf
```
All compiled multi-page PDFs and individual PNG pages are saved in `output_pages/`.

---

## Graphs & Tables Generation

Documents can automatically embed **hand-drawn graphs, tables, trees, and 1D arrays** rendered with your extracted glyphs and ballpoint line strokes:

1. **Native Word Tables:** Regular Word tables inside `.docx` files are extracted and drawn cleanly onto notebook lines.
2. **Markdown Pipe Tables:** Standard Markdown tables (`| Col 1 | Col 2 |`) are converted into handwritten ruled tables.
3. **Inline Visual Tags:** Drop tags directly into `.md`, `.txt`, or `.docx` documents:
   ```text
   [GRAPH: A -> B (4), A -> C (2), B -> D (5), C -> D (1)]
   [TREE: [50, [30, [20, None, None], [40, None, None]], [70, None, [85, None, None]]]]
   [ARRAY: 12, 45, 67, 89, 90]
   ```
4. **Standalone CLI Rendering:**
   ```bash
   # Generate sample graph, tree, table, and array images
   python dsa_diagram_renderer.py --type all

   # Composite a graph directly onto a blank notebook template
   python dsa_diagram_renderer.py --type graph --template data/blank_templates/right_page.jpg --x 1100 --y 1300
   ```
   Need extra visual copy practice? Run `python generate_specimen_pdf.py` to create a 2-page visual reference sheet with graphs, tables, trees, and arrays to copy by hand.

---

## CLI Options Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--pdf` / `--input` / `--file` | Auto-detects in `input_pdfs/` | Input `.docx`, `.pdf`, `.txt`, or `.md` file to handwrite. |
| `--templates_dir` | `data/blank_templates` | Folder containing `left_*` and `right_*` notebook photos. |
| `--output` | `output_pages/final_handwritten.pdf` | Destination path for the compiled multi-page PDF. |
| `--r_style` | `mix` | Lowercase `r` variation (`mix`, `print`, `hook`, or `cursive`). |
| `--cover_template` | Auto-detects `*cover*` | Optional Page 1 photo with physically pre-written header lines. |
| `--start_line_p1` | Auto-detects ink end | 0-indexed starting ruled line for Page 1 with a cover template. |
| `--date` | `None` *(omitted)* | Optional handwritten date header string. |
| `--clean_printed_date` | `False` | Cleanly erase factory-printed `Date ____` labels from paper headers. |
| `--page_numbers` | `False` *(disabled)* | Enable tiny handwritten corner page numbers (`Page 1`, `Page 2`...). |
| `--no_optics` | `False` | Disable subtle camera vignette & spiral binding shadow. |
| `--no_fatigue` | `False` | Disable progressive forward slant & word-spacing relaxation. |
| `--no_correction` | `False` | Disable single-stroke natural typo slip + strike-through correction. |

---

## Project Structure

```plaintext
handwriting-automator/
├── data/
│   ├── raw_assignments/              # INPUT (gitignored): Calibration sheet & handwriting PDFs/photos
│   ├── processed_dataset/            # AUTO-GENERATED (gitignored): Word crops & labels.txt
│   ├── user_glyphs/                  # AUTO-GENERATED (gitignored): Extracted PNG glyphs (upper, lower, digits, symbols)
│   └── blank_templates/              # INPUT (gitignored): Blank left_*.jpg & right_*.jpg notebook pages
├── input_pdfs/                       # INPUT (gitignored): Documents (.docx, .pdf, .txt, .md) to handwrite
├── output_pages/                     # OUTPUT (gitignored): Rendered page PNGs & compiled PDFs
├── assets/                           # App icon, UI icons & README screenshots
├── gui/                              # Rounded PySide6 desktop app modules (backend, views, widgets, theme)
├── DiffusionPen/                     # DiffusionPen architecture, encoders & checkpoints (weights gitignored)
├── HandwritingAutomator.exe          # Standalone Windows single-file desktop app & setup bootstrapper
├── Launch_App.bat                    # One-click Windows launcher
├── app.py                            # Desktop GUI entry point (`python app.py`)
├── build_exe.py                      # Rebuilds HandwritingAutomator.exe cleanly
├── setup_glyphs.py                   # 100-box calibration sheet PDF generator & perspective glyph extractor
├── download_weights.py               # Downloads DiffusionPen, SD v1.5 VAE, Canine & TrOCR weights
├── 1_prepare_dataset.py              # Crops words, removes ruled lines & transcribes via TrOCR
├── 2_finetune_model.py               # Fine-tunes Style Encoder & DiffusionPen UNet
├── 3_render_on_template.py           # Main dual-page handwriting renderer & PDF compiler
├── dsa_diagram_renderer.py           # Freehand graph, tree, table & array renderer
├── generate_specimen_pdf.py          # Generates 2-page visual handwriting, graph & table copy guide PDF
├── requirements_option_a.txt         # Lightweight Option A dependencies
├── requirements.txt                  # Full Option A + Option B dependencies
└── README.md
```

---

## Troubleshooting

- **`No personal handwriting glyphs found in data/user_glyphs/`:** Run `python setup_glyphs.py --create_sheet` (or Step 1 in the desktop app), write inside the boxes, photograph all 4 black corner squares, and run extraction.
- **Corner alignment warning in calibration:** Ensure all 4 black corner squares are completely inside the frame against a clean background with no fingers overlapping them.
- **CUDA Out of Memory during DiffusionPen fine-tuning:** Lower batch size via `--batch_size 8` or `--batch_size 4`.
- **Text overlaps spiral rings:** Keep `left` in filenames where spiral rings sit on the right, and `right` where spiral rings sit on the left.
- **Linux OpenCV / Qt display errors:** Install `sudo apt install -y libgl1-mesa-glx libglib2.0-0`.

---

## License

MIT License (see [LICENSE](LICENSE)). Incorporates components from [DiffusionPen](https://github.com/konnik/DiffusionPen) (Apache-2.0 License) and Stable Diffusion v1.5 (`DiffusionPen/LICENSE`).
