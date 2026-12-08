#!/usr/bin/env python3
"""
evaluate_option_b.py

Quantitative & Visual Evaluation Suite for Option B (DiffusionPen AI + Style Encoder):
1. Measures OCR Readability (Character Accuracy %, Exact Word Match %, and CER via TrOCR)
   on generated word images vs. held-out words from data/processed_dataset/labels.txt.
2. Measures Handwriting Style Similarity (cosine similarity via ImageEncoder mobilenetv2_100)
   between your real word crops and generated samples, plus Inter-Sample Variation diversity.
3. Reads Stage 1 (style_metrics.json) & Stage 2 (training_metrics.json) logs to inspect
   Train MSE vs. Held-out Validation MSE and plot output_pages/option_b_loss_curve.png.
4. Generates a visual Word Comparison Sheet (output_pages/option_b_eval_report.png)
   showing Real Crop | Option B Output | TrOCR Readback | Char Acc % | Style Sim %,
   and saves structured metrics to .cache/option_b_eval.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

_BASE_WS = Path(os.environ.get("HANDWRITING_WORKSPACE") or Path(__file__).resolve().parent).resolve()
_CACHE_DIR = _BASE_WS / ".cache"
for _sub in (
    _CACHE_DIR / "huggingface" / "hub",
    _CACHE_DIR / "torch",
    _CACHE_DIR / "timm",
    _CACHE_DIR / "matplotlib",
    _CACHE_DIR / "home",
):
    _sub.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(_CACHE_DIR / "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_CACHE_DIR / "huggingface" / "hub"))
os.environ.setdefault("TORCH_HOME", str(_CACHE_DIR / "torch"))
os.environ.setdefault("TIMM_CACHE_DIR", str(_CACHE_DIR / "timm"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR / "matplotlib"))
os.environ.setdefault("USERPROFILE", str(_CACHE_DIR / "home"))
os.environ.setdefault("HOME", str(_CACHE_DIR / "home"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_BENCHMARK_WORDS = [
    "handwriting", "algorithm", "matrix", "system",
    "velocity", "network", "notebook", "result",
]


def compute_cer(pred: str, target: str) -> float:
    """Compute Levenshtein Character Error Rate (0.0 = exact match)."""
    p = (pred or "").strip()
    t = (target or "").strip()
    if not t:
        return 0.0 if not p else 1.0
    m, n = len(p), len(t)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if p[i - 1] == t[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n] / float(n)


def compute_ocr_readability(pred: str, target: str) -> tuple[float, bool]:
    """Return (character_accuracy_pct [0..100], exact_word_match_ci)."""
    p_ci = (pred or "").strip().lower()
    t_ci = (target or "").strip().lower()
    if not t_ci:
        return 0.0, False
    cer = compute_cer(p_ci, t_ci)
    acc = max(0.0, (1.0 - min(1.0, cer)) * 100.0)
    return round(acc, 2), (p_ci == t_ci)


def _cosine_sim_pct(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Normalized cosine similarity mapped cleanly into [0.0, 100.0]."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    cos = float(np.dot(a, b) / (na * nb))
    return round(max(0.0, min(100.0, cos * 100.0)), 2)


def load_eval_samples(workspace: Path, sample_count: int = 8) -> tuple[list[tuple[str, Optional[Path]]], int]:
    """Select held-out test words & ground-truth crops from data/processed_dataset/labels.txt."""
    ws = Path(workspace).resolve()
    ds_dir = ws / "data" / "processed_dataset"
    labels_p = ds_dir / "labels.txt"
    words_dir = ds_dir / "words"

    entries: list[tuple[str, Path]] = []
    seen_ci: set[str] = set()
    if labels_p.exists():
        raw_lines = [ln.strip() for ln in labels_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        for ln in reversed(raw_lines):
            parts = ln.split(",", 2)
            if len(parts) < 3:
                continue
            fname, _wid, word = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if not word or len(word) < 2 or " " in word:
                continue
            wp = words_dir / fname
            if wp.exists() and word.lower() not in seen_ci:
                seen_ci.add(word.lower())
                entries.append((word, wp))

    total_count = 0
    if words_dir.exists():
        total_count = sum(1 for _ in words_dir.glob("*.png"))

    samples: list[tuple[str, Optional[Path]]] = []
    if entries:
        # Spread deterministically across held-out tail entries
        entries = list(reversed(entries[-max(sample_count * 2, sample_count):]))
        step = max(1, len(entries) // max(1, sample_count))
        for word, wp in entries[::step]:
            samples.append((word, wp))
            if len(samples) >= sample_count:
                break

    for fallback_w in DEFAULT_BENCHMARK_WORDS:
        if len(samples) >= sample_count:
            break
        if fallback_w.lower() not in seen_ci:
            seen_ci.add(fallback_w.lower())
            samples.append((fallback_w, None))

    return samples, total_count


def score_grade(
    ocr_acc_pct: float,
    style_sim_pct: Optional[float],
    processed_words: int,
    finetuned_ready: bool,
) -> tuple[str, str]:
    """Return human-readable grade & actionable diagnostic summary."""
    if not finetuned_ready:
        return (
            "Base Pretrained (Not Fine-Tuned)",
            "Using pretrained IAM DiffusionPen weights. Train on 250+ processed words for personalized output.",
        )
    composite = ocr_acc_pct if style_sim_pct is None else (0.58 * ocr_acc_pct + 0.42 * style_sim_pct)
    if composite >= 82.0 and processed_words >= 150:
        return (
            "A (Excellent)",
            "Generated words are crisp, legible, and closely match your handwriting style.",
        )
    if composite >= 68.0:
        hint = "Add more handwritten pages (target 250+ words) for even tighter style fidelity." if processed_words < 200 else "Ready for assignment rendering."
        return ("B (Good)", hint)
    if composite >= 50.0:
        return (
            "C (Fair)",
            "Partial adaptation — train additional UNet epochs (~150 total) or verify labels.txt transcriptions.",
        )
    return (
        "D (Needs Training)",
        "Output is still blurry or off-style. Clean noisy word crops, verify TrOCR labels, and run more epochs.",
    )


def _rgba_to_paper_strip(word_rgba: Image.Image, target_w: int = 196, target_h: int = 52) -> Image.Image:
    """Place transparent generated RGBA word cleanly onto a clean paper swatch for OCR & visual inspection."""
    canvas = Image.new("RGB", (target_w, target_h), (250, 249, 245))
    if word_rgba is None:
        return canvas
    im = word_rgba.convert("RGBA")
    pad = 8
    max_w = max(8, target_w - 2 * pad)
    max_h = max(8, target_h - 2 * pad)
    sc = min(max_w / max(1, im.width), max_h / max(1, im.height))
    nw = max(4, int(round(im.width * sc)))
    nh = max(4, int(round(im.height * sc)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas.paste(resized.convert("RGB"), (ox, oy), resized.split()[3])
    return canvas


def _fit_crop_swatch(crop_path: Optional[Path], target_w: int = 196, target_h: int = 52) -> Image.Image:
    canvas = Image.new("RGB", (target_w, target_h), (242, 243, 248))
    if not crop_path or not crop_path.exists():
        d = ImageDraw.Draw(canvas)
        d.text((14, 18), "(No real ref crop)", fill=(120, 126, 145))
        return canvas
    try:
        im = Image.open(crop_path).convert("RGB")
        im = ImageOps.contain(im, (target_w - 12, target_h - 10), Image.Resampling.LANCZOS)
        ox = (target_w - im.width) // 2
        oy = (target_h - im.height) // 2
        canvas.paste(im, (ox, oy))
    except Exception:
        pass
    return canvas


def render_loss_curve_chart(
    diff_metrics: dict,
    style_metrics: dict,
    out_path: Path,
) -> Optional[Path]:
    """Render training_metrics.json + style_metrics.json into a dark-theme dual-panel PNG chart."""
    diff_epochs = list(diff_metrics.get("diffusion_epochs") or [])
    style_epochs = list(style_metrics.get("style_epochs") or [])
    if not diff_epochs and not style_epochs:
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (1 if diff_epochs else 0) + (1 if style_epochs else 0)
    fig, axes = plt.subplots(1, panels, figsize=(5.8 * panels, 3.8), dpi=140)
    if panels == 1:
        axes = [axes]
    fig.patch.set_facecolor("#12141E")

    idx = 0
    if diff_epochs:
        ax = axes[idx]
        idx += 1
        ax.set_facecolor("#191C2B")
        xs = [int(r.get("epoch", i)) + 1 for i, r in enumerate(diff_epochs)]
        ys = [float(r.get("train_mse", 0.0)) for r in diff_epochs]
        ax.plot(xs, ys, color="#8BE9FD", linewidth=2.0, label="Train MSE")

        val_pts = [(int(r["epoch"]) + 1, float(r["val_mse"])) for r in diff_epochs if r.get("val_mse") is not None]
        if val_pts:
            vx, vy = zip(*val_pts)
            ax.plot(vx, vy, color="#50FA7B", marker="o", markersize=4.5, linewidth=2.0, label="Held-Out Val MSE")

        ax.set_title("Stage 2: DiffusionPen UNet MSE", color="#F8FAFC", fontsize=11, pad=8)
        ax.set_xlabel("Epoch", color="#94A3B8", fontsize=9)
        ax.set_ylabel("Noise MSE Loss", color="#94A3B8", fontsize=9)
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        ax.grid(color="#2D3348", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.legend(facecolor="#1E2235", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5)

    if style_epochs:
        ax = axes[idx]
        ax.set_facecolor("#191C2B")
        xs = [int(r.get("epoch", i)) + 1 for i, r in enumerate(style_epochs)]
        tr_l = [float(r.get("train_loss", 0.0)) for r in style_epochs]
        va_l = [float(r.get("val_loss", 0.0)) for r in style_epochs]
        ax.plot(xs, tr_l, color="#BD93F9", linewidth=2.0, label="Style Train Loss")
        ax.plot(xs, va_l, color="#FFB86C", marker="o", markersize=3.5, linewidth=2.0, label="Style Val Loss")
        ax.set_title("Stage 1: Style Encoder Loss", color="#F8FAFC", fontsize=11, pad=8)
        ax.set_xlabel("Epoch", color="#94A3B8", fontsize=9)
        ax.set_ylabel("Classification + Triplet", color="#94A3B8", fontsize=9)
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        ax.grid(color="#2D3348", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.legend(facecolor="#1E2235", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5)

    plt.tight_layout(pad=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor(), dpi=140)
    plt.close(fig)
    return out_path


def render_comparison_sheet(rows: list[dict], summary: dict, out_path: Path) -> Path:
    """Build crisp side-by-side PIL comparison sheet: Target | Real Crop | Option B Output | TrOCR | Metrics."""
    row_h = 64
    hdr_h = 74
    col_hdr_h = 34
    w = 960
    h = hdr_h + col_hdr_h + max(1, len(rows)) * row_h + 18

    img = Image.new("RGB", (w, h), (18, 20, 30))
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Header bar
    d.rectangle([0, 0, w, hdr_h], fill=(27, 30, 44))
    d.line([(0, hdr_h), (w, hdr_h)], fill=(65, 72, 104), width=2)
    title = f"Option B Quality Benchmark  |  Grade: {summary.get('grade', 'N/A')}  |  Checkpoint: {summary.get('checkpoint', 'N/A')}"
    d.text((18, 14), title, fill=(248, 250, 252), font=font)

    sim_s = f"{summary['style_similarity_pct']:.1f}%" if summary.get("style_similarity_pct") is not None else "N/A"
    sub = (
        f"OCR Readability: {summary.get('ocr_char_accuracy_pct', 0.0):.1f}%  "
        f"(Exact Words: {summary.get('exact_word_matches', 0)}/{summary.get('total_words', 0)})  |  "
        f"Style Match: {sim_s}  |  "
        f"Dataset Words: {summary.get('processed_words_count', 0)}"
    )
    d.text((18, 42), sub, fill=(139, 233, 253), font=font)

    # Column headers
    y_ch = hdr_h + 8
    cols = [(16, "Target Word"), (145, "Your Real Crop"), (360, "Option B Output"), (575, "TrOCR Readback"), (755, "Char Acc / Style")]
    for cx, ctitle in cols:
        d.text((cx, y_ch), ctitle, fill=(148, 163, 184), font=font)
    d.line([(12, hdr_h + col_hdr_h - 2), (w - 12, hdr_h + col_hdr_h - 2)], fill=(45, 51, 72), width=1)

    for idx, row in enumerate(rows):
        ry = hdr_h + col_hdr_h + idx * row_h
        if idx % 2 == 1:
            d.rectangle([8, ry + 2, w - 8, ry + row_h - 2], fill=(24, 27, 40))

        d.text((16, ry + 24), str(row.get("target", ""))[:18], fill=(241, 245, 249), font=font)

        real_sw = row.get("_real_swatch")
        gen_sw = row.get("_gen_swatch")
        if real_sw is not None:
            img.paste(real_sw, (145, ry + 6))
        if gen_sw is not None:
            img.paste(gen_sw, (360, ry + 6))

        ocr_txt = str(row.get("ocr_pred") or "-")[:22]
        acc = float(row.get("ocr_char_accuracy_pct", 0.0))
        acc_col = (80, 250, 123) if acc >= 80.0 else ((255, 184, 108) if acc >= 55.0 else (255, 107, 107))
        d.text((575, ry + 24), ocr_txt, fill=acc_col, font=font)

        ssim = row.get("style_similarity_pct")
        metric_txt = f"{acc:.0f}% OCR" + (f" | {ssim:.0f}% Sty" if ssim is not None else "")
        d.text((755, ry + 24), metric_txt, fill=(203, 213, 225), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), "PNG")
    return out_path


def _extract_style_vec(extractor, torch_mod, device: str, pil_rgb: Image.Image) -> Optional[np.ndarray]:
    if extractor is None:
        return None
    from torchvision import transforms

    im = pil_rgb.convert("RGB")
    iw, ih = im.size
    im = im.resize((max(8, int(iw * 64 / max(1, ih))), 64), Image.Resampling.LANCZOS)
    if im.width < 256:
        im = ImageOps.pad(im, size=(256, 64), color="white")
    else:
        im = im.resize((256, 64), Image.Resampling.LANCZOS)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    ten = tf(im).unsqueeze(0).to(device)
    with torch_mod.no_grad():
        feat = extractor(ten)
    if isinstance(feat, tuple):
        feat = feat[-1]
    return feat.detach().cpu().numpy().reshape(-1)


def _compute_heldout_unet_mse(synth, samples: list[tuple[str, Optional[Path]]]) -> Optional[float]:
    """Quick seeded forward noise-prediction MSE across available held-out word crops."""
    if not getattr(synth, "_loaded", False) or getattr(synth, "_unet", None) is None or getattr(synth, "_vae", None) is None:
        return None
    real_pairs = [(w, p) for w, p in samples if p is not None and p.exists()]
    if not real_pairs:
        return None
    try:
        import torch
        import torch.nn.functional as F
        from torchvision import transforms

        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        mses = []
        try:
            gen = torch.Generator(device=synth._device).manual_seed(1234)
            gen_dev = synth._device
        except Exception:
            gen = torch.Generator(device="cpu").manual_seed(1234)
            gen_dev = "cpu"
        with torch.no_grad():
            for word, wp in real_pairs[:8]:
                im = ImageOps.exif_transpose(Image.open(wp)).convert("RGB")
                im = im.resize((max(8, int(im.width * 64 / max(1, im.height))), 64), Image.Resampling.LANCZOS)
                im = ImageOps.pad(im, size=(256, 64), color="white") if im.width < 256 else im.resize((256, 64), Image.Resampling.LANCZOS)
                ten = tf(im).unsqueeze(0).to(synth._device).to(torch.float32)
                lat = synth._vae.encode(ten).latent_dist.mean * 0.18215
                toks = synth._tokenizer([word], padding="max_length", truncation=True, return_tensors="pt", max_length=40).to(synth._device)
                labels = torch.zeros((1,), dtype=torch.long, device=synth._device)
                noise = torch.randn(lat.shape, generator=gen, device=gen_dev).to(synth._device)
                t = torch.randint(0, 1000, (1,), generator=gen, device=gen_dev).long().to(synth._device)
                noisy = synth._ddim.add_noise(lat, noise, t)
                pred = synth._unet(
                    noisy, t, toks, labels,
                    original_images=synth._style_images, mix_rate=None,
                    style_extractor=synth._style_features,
                )
                mses.append(float(F.mse_loss(noise, pred).item()))
        return round(float(np.mean(mses)), 6) if mses else None
    except Exception:
        return None


def _build_default_trocr_ocr(workspace: Path, device: str) -> tuple[Optional[Callable[[Image.Image], str]], str]:
    """Load TrOCR processor & model from local HF cache for generated word legibility scoring."""
    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        dev = device
        has_cuda = torch.cuda.is_available()
        has_xpu = bool(getattr(torch, "xpu", None) and torch.xpu.is_available())
        if dev == "auto":
            dev = "cuda:0" if has_cuda else ("xpu:0" if has_xpu else "cpu")
        elif dev.startswith("cuda") and not has_cuda:
            dev = "xpu:0" if has_xpu else "cpu"
        elif dev.startswith("xpu") and not has_xpu:
            dev = "cuda:0" if has_cuda else "cpu"

        hub_dir = Path(workspace).resolve() / ".cache" / "huggingface" / "hub" / "models--microsoft--trocr-large-handwritten"
        local_only = hub_dir.exists()
        proc = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten", local_files_only=local_only)
        model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten", local_files_only=local_only).to(dev).eval()

        def _read_word(pil_img: Image.Image) -> str:
            pv = proc(images=pil_img.convert("RGB"), return_tensors="pt").pixel_values.to(dev)
            with torch.no_grad():
                ids = model.generate(pv, max_new_tokens=24)
            return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

        return _read_word, "ok"
    except Exception as exc:
        return None, str(exc)


def evaluate_workspace(
    workspace: Path,
    sample_count: int = 8,
    device: str = "auto",
    steps: int = 35,
    save_name: str = "finetuned_diffusionpen",
    synthesizer=None,
    ocr_fn: Optional[Callable[[Image.Image], str]] = None,
    style_vec_fn: Optional[Callable[[Image.Image], Optional[np.ndarray]]] = None,
) -> dict:
    """Evaluate Option B model readability, style similarity, diversity, and loss history."""
    ws = Path(workspace).resolve()
    out_dir = ws / "output_pages"
    cache_dir = ws / ".cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load Stage 1 & Stage 2 training metrics if saved
    dp_dir = ws / "DiffusionPen"
    save_dir = dp_dir / save_name
    diff_metrics: dict = {}
    if (save_dir / "training_metrics.json").exists():
        try:
            diff_metrics = json.loads((save_dir / "training_metrics.json").read_text(encoding="utf-8"))
        except Exception:
            diff_metrics = {}
    style_metrics: dict = {}
    if (dp_dir / "style_models" / "style_metrics.json").exists():
        try:
            style_metrics = json.loads((dp_dir / "style_models" / "style_metrics.json").read_text(encoding="utf-8"))
        except Exception:
            style_metrics = {}

    chart_path = render_loss_curve_chart(diff_metrics, style_metrics, out_dir / "option_b_loss_curve.png")

    if synthesizer is None:
        from diffusionpen_infer import DiffusionPenWordSynthesizer
        synthesizer = DiffusionPenWordSynthesizer(ws, device=device, steps=steps)
        if not synthesizer._ensure_loaded():
            raise RuntimeError(getattr(synthesizer, "_load_error", None) or "Option B weights are not ready.")

    ckpt_name = "custom"
    finetuned_ready = (save_dir / "models" / "ckpt.pt").exists()
    if hasattr(synthesizer, "resolve_weights"):
        winfo = synthesizer.resolve_weights(ws)
        if winfo.get("unet_ckpt"):
            u_p = Path(winfo["unet_ckpt"])
            ckpt_name = f"{u_p.parent.parent.name}/{u_p.name}"
            finetuned_ready = finetuned_ready or ("finetuned" in u_p.parent.parent.name.lower())

    samples, total_words = load_eval_samples(ws, sample_count=sample_count)

    # Load TrOCR legibility reader if not injected
    ocr_err = ""
    if ocr_fn is None:
        ocr_fn, ocr_err = _build_default_trocr_ocr(ws, device=device)

    # Default style vector extractor via synth._style_extractor if available
    if style_vec_fn is None and getattr(synthesizer, "_style_extractor", None) is not None:
        import torch
        style_vec_fn = lambda im: _extract_style_vec(synthesizer._style_extractor, torch, synthesizer._device, im)

    # Compute user handwriting centroid from real crops
    centroid_vec: Optional[np.ndarray] = None
    if style_vec_fn is not None:
        real_vecs = []
        for _w, wp in samples:
            if wp is not None and wp.exists():
                try:
                    v = style_vec_fn(Image.open(wp).convert("RGB"))
                    if v is not None:
                        real_vecs.append(v)
                except Exception:
                    pass
        if real_vecs:
            centroid_vec = np.mean(np.stack(real_vecs, axis=0), axis=0)

    rows = []
    ocr_accs = []
    real_ocr_accs = []
    style_sims = []
    exact_matches = 0
    diversity_sims = []

    for idx, (word, real_p) in enumerate(samples):
        real_sw = _fit_crop_swatch(real_p)
        res = synthesizer.synthesize_word(word, ink_rgb=(18, 22, 28), target_cap_height=34, variant_slots=1)
        if res is None:
            gen_im = Image.new("RGBA", (180, 48), (255, 255, 255, 0))
        else:
            gen_im, _base = res
        gen_sw = _rgba_to_paper_strip(gen_im)

        ocr_pred = ocr_fn(gen_sw) if ocr_fn is not None else ""
        if ocr_fn is not None:
            char_acc, exact = compute_ocr_readability(ocr_pred, word)
        else:
            char_acc, exact = 0.0, False
        ocr_accs.append(char_acc)
        if exact:
            exact_matches += 1

        if ocr_fn is not None and real_p is not None and real_p.exists():
            try:
                r_pred = ocr_fn(Image.open(real_p).convert("RGB"))
                r_acc, _ = compute_ocr_readability(r_pred, word)
                real_ocr_accs.append(r_acc)
            except Exception:
                pass

        style_sim = None
        if style_vec_fn is not None and centroid_vec is not None:
            try:
                gv = style_vec_fn(gen_sw)
                if gv is not None:
                    style_sim = _cosine_sim_pct(gv, centroid_vec)
                    style_sims.append(style_sim)
                    # Check diversity on first 2 words across a second noise draw
                    if idx < 2:
                        res2 = synthesizer.synthesize_word(word, ink_rgb=(18, 22, 28), target_cap_height=34, variant_slots=2)
                        if res2 is not None:
                            gv2 = style_vec_fn(_rgba_to_paper_strip(res2[0]))
                            if gv2 is not None:
                                diversity_sims.append(_cosine_sim_pct(gv, gv2))
            except Exception:
                style_sim = None

        rows.append({
            "target": word,
            "has_real_ref": bool(real_p and real_p.exists()),
            "ocr_pred": ocr_pred if ocr_fn is not None else "(TrOCR unavailable)",
            "ocr_char_accuracy_pct": char_acc,
            "exact_match": exact,
            "style_similarity_pct": style_sim,
            "_real_swatch": real_sw,
            "_gen_swatch": gen_sw,
        })

    avg_ocr = round(float(np.mean(ocr_accs)), 2) if ocr_accs else 0.0
    avg_real_ocr = round(float(np.mean(real_ocr_accs)), 2) if real_ocr_accs else None
    avg_style = round(float(np.mean(style_sims)), 2) if style_sims else None
    diversity_score = round(max(0.0, 100.0 - float(np.mean(diversity_sims))), 2) if diversity_sims else None
    live_val_mse = _compute_heldout_unet_mse(synthesizer, samples)

    diff_epochs = list(diff_metrics.get("diffusion_epochs") or [])
    latest_train_mse = float(diff_epochs[-1]["train_mse"]) if diff_epochs and "train_mse" in diff_epochs[-1] else None
    val_entries = [float(r["val_mse"]) for r in diff_epochs if r.get("val_mse") is not None]
    latest_val_mse = live_val_mse if live_val_mse is not None else (val_entries[-1] if val_entries else None)

    style_epochs = list(style_metrics.get("style_epochs") or [])
    best_style_val = min((float(r["val_loss"]) for r in style_epochs), default=None)

    grade, verdict = score_grade(avg_ocr, avg_style, total_words, finetuned_ready)

    summary = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "checkpoint": ckpt_name,
        "finetuned_ready": finetuned_ready,
        "processed_words_count": total_words,
        "total_words": len(rows),
        "exact_word_matches": exact_matches,
        "ocr_char_accuracy_pct": avg_ocr,
        "real_crop_ocr_accuracy_pct": avg_real_ocr,
        "style_similarity_pct": avg_style,
        "sample_diversity_pct": diversity_score,
        "epochs_trained": len(diff_epochs),
        "latest_train_mse": latest_train_mse,
        "latest_val_mse": latest_val_mse,
        "best_style_val_loss": best_style_val,
        "grade": grade,
        "verdict": verdict,
        "ocr_warning": ocr_err if ocr_fn is None else "",
        "report_image": str((out_dir / "option_b_eval_report.png").resolve()),
        "loss_curve_image": str(chart_path.resolve()) if chart_path else "",
        "words": [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in rows
        ],
    }

    render_comparison_sheet(rows, summary, out_dir / "option_b_eval_report.png")
    eval_json = cache_dir / "option_b_eval.json"
    eval_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate Option B (DiffusionPen AI) fine-tuning quality.")
    parser.add_argument("--workspace", type=str, default=str(_BASE_WS), help="Workspace root directory")
    parser.add_argument("--sample_count", type=int, default=8, help="Number of words to benchmark (default: 8)")
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto, cuda:0, cpu)")
    parser.add_argument("--steps", type=int, default=35, help="DDIM denoising steps")
    parser.add_argument("--save_path", type=str, default="finetuned_diffusionpen", help="Fine-tuned save folder name")
    parser.add_argument("--out_json", type=str, default="", help="Optional custom output JSON path")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print(" Option B Quality Benchmark (OCR Readability + Style Similarity)")
    print("=" * 65)
    summary = evaluate_workspace(
        workspace=Path(args.workspace),
        sample_count=max(2, int(args.sample_count)),
        device=args.device,
        steps=max(15, int(args.steps)),
        save_name=args.save_path,
    )
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Checkpoint        : {summary['checkpoint']}")
    print(f"Grade             : {summary['grade']}")
    print(f"OCR Readability   : {summary['ocr_char_accuracy_pct']:.1f}% ({summary['exact_word_matches']}/{summary['total_words']} exact words)")
    if summary.get("style_similarity_pct") is not None:
        print(f"Style Similarity  : {summary['style_similarity_pct']:.1f}%")
    if summary.get("latest_val_mse") is not None:
        print(f"Held-out Val MSE  : {summary['latest_val_mse']:.6f}")
    print(f"Comparison Sheet  : {summary['report_image']}")
    if summary.get("loss_curve_image"):
        print(f"Loss Curve Chart  : {summary['loss_curve_image']}")
    print(f"Verdict           : {summary['verdict']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
