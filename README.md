<div align="center">

# ✍️ Handwriting Automator

**Turn digital documents (`.docx`, `.pdf`, `.txt`, `.md`)—including hand-drawn graphs, tables, trees, and arrays—into photorealistic notebook pages in your own handwriting.**

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-BD93F9?style=for-the-badge)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-50FA7B?style=for-the-badge)](LICENSE)
[![Releases: Windows & Linux](https://img.shields.io/badge/Releases-Windows%20|%20Linux%20AppImage-8BE9FD?style=for-the-badge)](#quick-start-windows--universal-linux)

</div>

---

## What Makes It Different

**Handwriting Automator** captures how *you* actually write—your letter shapes, custom word signatures, pen ink color, natural slant drift, and page margins—and composes complete assignments onto photos of your real spiral/lined notebook pages or generated digital paper.

### ✨ Highlights
- **Cross-Platform Desktop App (Windows `.exe` + Universal Linux)**: Built with a modern PySide6 workspace featuring live **Dark Mode**, **Dracula**, and **Light Mode** themes, KPI dashboard cards, smooth retractable sidebar & terminal drawer, lightbox zoom preview, drag-and-drop file importing, zero-download offline Option A script bundling inside releases, in-app update checking, Linux `.desktop` integration, and automatic `.venv` setup. Linux builds target `glibc 2.35` with X11 + Wayland support across **Fedora, Arch, Ubuntu, Debian, openSUSE, EndeavourOS, and Pop!_OS**.
- **2-Page Calibration, 79-Cell Inspector & Page 2 Word Extractor**:
  - **Page 1**: 79 clean core boxes (`A–Z`, `a–z`, `0–9`, 17 symbols) extracted with local illumination/shadow normalization, plus an interactive **79-Cell Glyph Inspector** to inspect, redraw, or replace any single character directly.
  - **Page 2**: Structured training sentences and **2 full paragraphs**, plus one-click **Page 2 Word Extraction** into whole-word handwriting variations.
- **Custom Letter & Whole-Word Variations Studio**: Use the interactive **Sketch Pad** or upload ink crops to save multiple variations for **any single character** OR **any whole word** (e.g., `the`, `and`, `algorithm`).
- **Single or Dual-Pen Ink Colors + Bold Double-Stroke Realism**: Use one unified pen color or enable separate **Heading vs. Body** pen colors (`Royal Blue, Deep Navy, Gel Blue, Jet Black, Red, Green, Violet`, or custom `#RRGGBB`), with double-stroke pressure on Markdown `**bold**`, `.docx` bold runs, and headings.
- **Math Sub/Superscripts, Code Blocks & Extra Symbols**: Renders formulas like `x^2`, `2^{k+1}`, `H_2O`, fenced ```` ```...``` ```` code blocks with indented margin bars, and academic symbols (`< > <= >= != -> <- [ ] { } × ÷`).
- **Optional Work PDF & Photo Booster for Option A**: Option A only *needs* one calibration sheet photo (`79` glyph boxes), and you can also drop in PDFs and photos of your real handwritten work so Option A harvests extra letter variations, whole words, slant angle, and spacing rhythm (`--harvest_work`).
- **Live 1-Line Preview Strip, Fine-Tuning Sliders & Batch Queue**: Preview size, word spacing, ink darkness, slant tilt, dual pens, or **Scanner Clean White-Paper PDF Mode** instantly on your blank paper before batch-converting multiple docs.
- **Both Option A (Personal Glyphs) & Option B (DiffusionPen AI) + Quality Benchmark**: Choose Option A for fast razor-sharp CPU pages, or train Option B and inspect its **OCR Readability (%)**, **Style Similarity (%)**, held-out **Validation MSE** loss curve, and epoch sample timelines (`evaluate_option_b.py` / **Evaluate Model Quality...**).
- **Multiple Left / Right Templates & Page Ordering**: Upload multiple different Left and Right notebook photos without overwriting, then either loop **Right → Left → Right → Left** automatically, **Left → Right**, or arrange an exact custom template sequence.
- **Unified Render Studio + Smart PDF Graph, Tree & Table Recognition**: No separate diagram tab needed—drop any `.pdf`, `.docx`, `.txt`, or `.md` into **Render Studio**, pick **`Auto-Detect`**, **`Has Graphs / Tables`**, or **`Text Only`** (`--diagram_mode`), and the app automatically recognizes PDF tables (`find_tables()`), Word tables, Markdown tables, graph edge lists (`A -> B (4)`), nested trees, and embedded PDF figures—drawing them in matching pen ink, or launching the built-in **Diagram & Table Builder** dialog from Render Studio.
- **Optional AI API Helper (Gemini / OpenAI / Ollama)**: Plug in your own API key in **Settings** to tidy messy notes into structured notebook formatting or convert whiteboard/table photos straight into `[GRAPH]` / `[TABLE]` specs. Works **100% offline** when omitted.
- **Zero-C-Cache Portable Storage & One-Click Drive Transfer**: Pick any drive or custom install folder before setup (e.g. `D:\HandwritingAutomator`), or click **Transfer / Move Everything...** / **Transfer C: Caches Here** in Setup or Settings to relocate `.venv`, Python runtime, DiffusionPen weights, glyphs, outputs, and app caches (`HuggingFace`, `Torch`, `Paddle`, `uv`, `pip`, `tmp`) completely off `C:` into your chosen folder.
- **Disk Usage Inspector & Clean Single-Engine UI**: Track exact disk space used by **Option A**, **Option B**, Templates/Outputs, and any leftover `C:` caches, and keep whichever option you aren't using hidden everywhere until you choose to install it in Settings.
- **Private by Design**: Personal glyphs, handwriting photos, templates, input docs, API keys, and outputs are ignored in `.gitignore`.

---

## Desktop App Tour

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/screenshots/01_setup_wizard.png" width="280" alt="Engine Setup Wizard"/><br/>
      <b>Setup Wizard</b><br/><sub>Pick Option A or Option B with clear scenario guidance</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/02_collect_handwriting.png" width="280" alt="Calibration & Variations Studio"/><br/>
      <b>1. Calibration &amp; Custom Variations</b><br/><sub>79-box sheet + Sketch Pad for any letter or word</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/03_blank_templates.png" width="280" alt="Multi-Template Page Order"/><br/>
      <b>2. Blank Templates &amp; Sequence</b><br/><sub>Multiple Left/Right sheets &amp; R→L / Custom ordering</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <img src="assets/screenshots/04_render_studio.png" width="280" alt="Assignment Render Studio"/><br/>
      <b>3. Render Studio</b><br/><sub>Pen ink swatches, realism controls &amp; live PDF preview</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/05_graphs_and_tables.png" width="280" alt="Graphs and Tables Studio"/><br/>
      <b>4. Graphs &amp; Tables Studio</b><br/><sub>Interactive Trees, Graphs, Tables &amp; AI Photo→Tag</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/06_settings_downloads.png" width="280" alt="Settings, Disk Usage & API"/><br/>
      <b>Settings, Themes &amp; Disk Space</b><br/><sub>Dark / Dracula / Light themes, disk breakdown &amp; API setup</sub>
    </td>
  </tr>
</table>

---

## Option A vs. Option B — Which Gives Better Output?

| Scenario & Tradeoffs | **Option A: Personal Glyph Engine** | **Option B: DiffusionPen AI (Deep Learning)** |
| :--- | :--- | :--- |
| **Best Results When...** | **You want quick, razor-sharp, readable assignments right away** on any laptop or CPU. | **You are willing to gather many handwritten pages and train heavily on an NVIDIA GPU.** |
| **Output Characteristics** | Crisp high-DPI ink strokes, exact glyph fidelity, zero neural blur, instant multi-page layout in seconds. | Natural organic multi-word stroke flow once heavily fine-tuned (~150+ epochs); under-trained runs can look blurry. |
| **Training Input Needed** | **1 photo** of Page 1 (79 cells) + optional Sketch Pad letter/word variations. | **5–15+ pages** (`250–800+` handwritten words) in `data/raw_assignments/`. |
| **Download Footprint** | **~180 MB** lightweight packages. | **~4.5+ GB** PyTorch + TrOCR + PaddleOCR + DiffusionPen weights. |
| **Clean UI** | Hides all Option B cards/training menus while you only use Option A. | Unlockable anytime later inside **Settings**. |

> **Rule of thumb:** Choose **Option A** for fast, consistent, assignment-ready output on any computer. Add **Option B** in **Settings** only when you have a capable GPU and want to run multi-epoch neural fine-tuning across large handwriting datasets.

---

## Quick Start (Windows & Universal Linux)

### Download Prebuilt Releases (Recommended)
Grab the ready-to-run build for your OS from [**GitHub Releases**](https://github.com/QZainSami/handwriting-automator/releases):

- **Windows (x64):** Download **`HandwritingAutomator-Windows-x64.exe`** and double-click to launch.
- **Linux (Fedora, Arch, Ubuntu, Debian, openSUSE, EndeavourOS, Pop!_OS — x86\_64):**
  - **Option 1 — Single-file AppImage:**
    ```bash
    chmod +x HandwritingAutomator-Linux-x86_64.AppImage
    ./HandwritingAutomator-Linux-x86_64.AppImage
    # If your distro lacks FUSE2 (e.g. minimal Arch/Ubuntu 24.04), run:
    APPIMAGE_EXTRACT_AND_RUN=1 ./HandwritingAutomator-Linux-x86_64.AppImage
    ```
  - **Option 2 — Portable `.tar.gz` Archive (No FUSE needed):**
    ```bash
    tar -xzf HandwritingAutomator-Linux-x86_64.tar.gz
    cd HandwritingAutomator-Linux-x86_64
    ./HandwritingAutomator
    ```

### Or Run / Build from Source
```bash
git clone https://github.com/QZainSami/handwriting-automator.git
cd handwriting-automator

# Windows:
Launch_App.bat

# Linux (Fedora / Arch / Ubuntu / Debian — Wayland & X11):
chmod +x launch_linux.sh
./launch_linux.sh

# Build standalone binaries locally:
python build_exe.py --target windows
python build_exe.py --target linux --package-linux
```

---

## Step-by-Step Desktop App Walkthrough (What to Click)

When you open `HandwritingAutomator` for the first time, pick a folder with enough free space (for example `D:\HandwritingAutomator`) using **`Browse Drive / Folder...`** so packages, weights, and caches stay off your `C:` drive.

### Path A: Fast Personal Handwriting (Option A — Recommended for Most Users)
Use **Option A** if you want sharp, readable assignments in seconds on any PC or laptop.

1. **Install Option A (`Engine Setup`)**
   - Select **Option A: Personal Glyph Engine** and click **`Download & Set Up Selected Option`** (~180 MB, runs offline after setup).
2. **Capture Your Letters (`Handwriting & PDFs`)**
   - Click **`1. Create Calibration PDF`** -> **`Open Sheet PDF`**.
   - Fill **Page 1** (`79` boxes) either on printed paper (take a flat overhead photo keeping all 4 solid black corner squares visible) **or** on a digital writing pad/tablet (draw each letter resting near the dashed line inside its box and avoid palm dots).
   - Click **`Browse...`**, pick your filled Page 1 photo/image, choose ink preset (`original`, `blue`, or `black`), and click **`3. Extract 79 Glyphs`**.
   - Click **`Fix Cells (79)`** (or **`Preview Grid`**) to inspect every extracted letter—if any single letter looks faint, clipped, or uneven, click its tile and redraw or upload a clean replacement right there.
   - *(Optional)* Use the **Sketch Pad** on the right card -> **`Save Drawn Variation`** (or **`Upload Ink Image...`**) to add natural alternate shapes for common letters or whole words.
   - *(Optional)* Under **Your Handwritten PDFs & Work Photos**, click **`Add Work PDFs / Photos...`** -> **`Harvest Style & Variants Into Option A`** to measure your natural slant and word spacing. *(Tip: if extra assignment crops ever look mismatched or messy, click **`Clear Work Variants`** to revert cleanly to your calibrated glyphs.)*
3. **Choose Notebook Paper (`Blank Templates`)**
   - Keep the built-in spiral notebook templates, click **`Generate Digital Paper`**, or import your own blank lined page photos using **`+ Add Left Photo(s)`** / **`+ Add Right Photo(s)`** (and optional **`+ Add Cover (P1)`**).
   - Click **`Inspect Lines`** to verify detected ruled lines and margins.
4. **Render Your Assignment (`Render Studio`)**
   - Drop a `.docx`, `.pdf`, `.txt`, or `.md` file onto **Input Document** (or click **`Browse...`**).
   - Leave **Document Graphs, Trees & Tables** on **`Auto-Detect`** (or build custom diagrams with **`Diagram & Table Builder...`**).
   - Pick Pen Ink Color, Paper Finish (`Scanner Clean White-Paper Mode` or `Mobile Optics`), and adjust sliders -> click **`Preview`** on the **Live 1-Line Style Strip**.
   - Click **`Generate Handwritten PDF`**, zoom directly in **Page Preview** with your mouse wheel, and click **`Open PDF`**.

### Path B: DiffusionPen AI Synthesis (Option B — GPU Deep Learning)
Use **Option B** only if you have a supported GPU (`NVIDIA CUDA` or `Intel Arc XPU`) and want to upload real handwritten notebook pages for neural word generation.

1. **Install Option B (`Engine Setup` or `Settings`)**
   - In **`Engine Setup`** (or **`Settings` -> Option B**), pick your GPU build (**NVIDIA CUDA 12.4**, **Intel Arc (XPU)**, or **CPU Only**) and click **`Download & Enable Full Option B`** (~4.5+ GB).
2. **Complete Page 1 Glyphs First (`Handwriting & PDFs`)**
   - Extract the `79` calibration cells via **`3. Extract 79 Glyphs`** as well—Option B still uses Option A for symbols, punctuation, math notation, diagrams, and fallbacks.
3. **Upload Handwritten Work Pages & Train (`Handwriting & PDFs`)**
   - Copy out **Page 2** of the calibration PDF onto unboxed lined paper (plus `5–15+` pages of real handwritten assignments, aiming for `200–800+` clean words) and add photos/PDFs via **`Add Work PDFs / Photos...`**.
   - Under **Option B Training**, pick a preset:
     - **`Fast Style Only (~1 min)`** *(best with `<10` pages or Intel Arc/laptops—uses Base IAM spelling in your ink style)*,
     - **`Balanced (~8 min)`** *(auto-skips UNet unless `>=180` clean words exist)*, or
     - **`Deep (~25 min)`** *(for `10–15+` handwritten pages on NVIDIA GPU)*.
   - Keep **`Re-extract clean words first`** enabled and click **`Prepare & Train AI (1-Click)`**.
   - Click **`Evaluate Quality...`** after training to check **OCR Readability (%)**, **Style Similarity (%)**, and the held-out **Validation MSE** curve.
4. **Render with DiffusionPen (`Render Studio`)**
   - Set **Option B Weights** to **`Auto Best`** *(recommended—uses crisp Base IAM + your style automatically unless a fine-tuned UNet passes quality checks)*, **`Base IAM + Style`**, or **`Fine-Tuned`**. *(If both engines are enabled, pick `Option B: DiffusionPen AI` under **Word Synthesis Engine**.)*
   - Check **`Preview`** in the **Live 1-Line Style Strip**, then click **`Generate Handwritten PDF`** -> **`Open PDF`**.

> **Writing Pad & Clean Output Tips:** When filling Page 1 on a digital tablet/writing pad, write letters cleanly inside each box without stray palm dots and check **`Fix Cells (79)`** before rendering. If an existing workspace had messy old work-harvested letter variants (`*_work*.png`), click **`Clear Work Variants`** in **`Handwriting & PDFs`**.

---

## Command-Line Pipeline Reference

<details>
<summary><b>Step-by-step CLI usage &amp; flags for scripting</b></summary>

### 1. Environment Setup
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux:   source .venv/bin/activate

# Option A only (CPU, fast):
pip install -r requirements_option_a.txt

# Option A + Option B (NVIDIA CUDA 12.4 + DiffusionPen):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Step 1 — 2-Page Calibration PDF & Extraction
```bash
# Generates 2-page output_pages/Handwriting_Calibration_Sheet.pdf:
#   Page 1: 79 boxes (A-Z, a-z, 0-9, 17 symbols) + 4 corner markers
#   Page 2: Practice sentences + 2 full training paragraphs
python setup_glyphs.py --create_sheet

# Extract Page 1 photo into data/user_glyphs/
python setup_glyphs.py --extract data/raw_assignments/glyph_sheet.jpg --ink original
```
Optional `--ink` extraction modes: `original`, `blue`, `black`.

### 3. Option B Dataset Prep & Fine-Tuning *(Optional)*
```bash
python download_weights.py
python 1_prepare_dataset.py
python 2_finetune_model.py --diffusion_epochs 150 --batch_size 16
```

### 4. Step 3 — Render Handwritten Document PDF
```bash
python 3_render_on_template.py \
  --pdf input_pdfs/my_assignment.docx \
  --output output_pages/my_assignment_handwritten.pdf \
  --pen_color navy \
  --page_sequence auto_rl
```

### CLI Options
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--pdf` / `--input` / `--file` | Auto in `input_pdfs/` | Input `.docx`, `.pdf`, `.txt`, or `.md` file to handwrite. |
| `--templates_dir` | `data/blank_templates` | Folder containing `left_*` and `right_*` notebook photos. |
| `--output` | `output_pages/final_handwritten.pdf` | Destination path for compiled PDF and `page_*.png` pages. |
| `--pen_color` | `original` | Body ink preset (`original`, `blue`, `navy`, `gel_blue`, `black`, `red`, `green`, `purple`) or `#RRGGBB`. |
| `--heading_pen_color` | `""` *(unified)* | Optional separate heading ink color preset or `#RRGGBB` hex. |
| `--engine` | `glyph` | Word synthesis engine: `glyph` (Option A), `diffusion` (Option B DiffusionPen), or `auto`. |
| `--cap_scale` / `--word_spacing_scale` / `--ink_opacity` / `--slant_offset` | `1.0` / `0.0` | Fine-tune letter height, word gap, ink opacity, and slant angle (`deg`). |
| `--diagram_mode` | `auto` | Graphs/Trees/Tables mode: `auto` (detect if present), `force` (deep scan PDF/figures/columns), or `off` (text only). |
| `--scanner_mode` | `False` | Flat white scanned-PDF mode normalizing uneven shadows cleanly. |
| `--page_sequence` | `auto_rl` | `auto_rl` (`Right→Left`), `auto_lr` (`Left→Right`), or comma-separated template filenames. |
| `--r_style` | `mix` | Glyph variation selector (`mix`, `print`, `hook`, or `cursive`). |
| `--cover_template` | Auto `*cover*` | Optional Page 1 photo with physically pre-written header lines. |
| `--start_line_p1` | Auto-detect | 0-indexed starting ruled line for Page 1 with a cover template. |
| `--date` | `None` *(omitted)* | Optional handwritten date header string. |
| `--clean_printed_date` | `False` | Erase factory-printed `Date ____` text from template headers. |
| `--page_numbers` | `False` | Enable tiny handwritten corner page numbers (`Page 1`, `Page 2`...). |
| `--no_optics` / `--no_fatigue` / `--no_correction` | `False` | Toggle lens vignette + spiral shadow, fatigue drift, or strike-throughs. |

### Standalone Graphs, Tables, Trees & Arrays
```bash
python dsa_diagram_renderer.py --type all --pen_color navy
python dsa_diagram_renderer.py --type graph --pen_color blue --template data/blank_templates/right_page.jpg --x 1100 --y 1300
python generate_specimen_pdf.py
```

</details>

---

## Project Structure

```plaintext
handwriting-automator/
├── .github/workflows/release.yml    # Automated Windows .exe + Linux AppImage/tar.gz GitHub Releases
├── assets/                          # App icons (.ico + .png), UI SVGs & README screenshots
├── gui/                             # Native PySide6 studio modules
│   ├── api_helper.py                # Optional stdlib client for Gemini / OpenAI / Ollama
│   ├── backend.py                   # Cross-platform uv bootstrapping, disk profiler & variations API
│   ├── theme.py & widgets.py        # Rounded controls, Sketch Pad, Pen Color swatches & animations
│   └── views_*.py                   # Setup, Calibration+Variations, Templates, Render, Graphs & Settings
├── data/                            # Inputs & glyphs (all personal data gitignored via .gitkeep)
├── input_pdfs/                      # Source .docx / .pdf / .txt / .md documents (gitignored)
├── output_pages/                    # Rendered notebook PNGs & compiled PDFs (gitignored)
├── app.py                           # Desktop studio entry point (`python app.py`)
├── build_exe.py                     # Windows .exe + universal Linux AppDir/tar.gz builder
├── launch_linux.sh & Launch_App.bat # One-click source launchers for Linux & Windows
├── setup_glyphs.py                  # 2-Page Calibration PDF (79 boxes + paragraphs) & extractor
├── 3_render_on_template.py          # Dual-page compositor with DiffusionPen hook, dual-pen, math, code & scanner mode
├── diffusionpen_infer.py            # Option B DiffusionPen lazy word synthesizer & disk cache
├── dsa_diagram_renderer.py          # Hand-drawn graphs, tables, binary trees & array synthesizer
├── 1_prepare_dataset.py & 2_finetune_model.py & download_weights.py  # Option B DiffusionPen pipeline
├── requirements_option_a.txt & requirements.txt
└── README.md
```

---

## License

MIT License (see [LICENSE](LICENSE)). Incorporates components from [DiffusionPen](https://github.com/konnik/DiffusionPen) (Apache-2.0 License) and Stable Diffusion v1.5 (`DiffusionPen/LICENSE`).
