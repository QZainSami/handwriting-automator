"""
Option B Neural Handwriting Inference Bridge (DiffusionPen)
Lazy-loads the user's fine-tuned (or pretrained IAM) DiffusionPen UNet + MobileNetV2 Style Encoder + Canine + SD VAE
and synthesizes variable-width RGBA word cutouts with clean transparent paper removal.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps


def _has_border_frame(arr_rgb_or_gray: np.ndarray) -> bool:
    """Detect rectangular calibration cell outlines or heavy horizontal ruled stripes in a word crop."""
    if arr_rgb_or_gray is None or arr_rgb_or_gray.size == 0:
        return True
    gray = cv2.cvtColor(arr_rgb_or_gray, cv2.COLOR_RGB2GRAY) if arr_rgb_or_gray.ndim == 3 else arr_rgb_or_gray
    h, w = gray.shape[:2]
    if h < 10 or w < 12:
        return True
    dark = gray < 150
    top_band = dark[: min(3, h), :].mean(axis=0)
    bot_band = dark[max(0, h - 3):, :].mean(axis=0)
    if (top_band > 0.45).mean() > 0.62 or (bot_band > 0.45).mean() > 0.62:
        return True
    left_band = dark[:, : min(3, w)].mean(axis=1)
    right_band = dark[:, max(0, w - 3):].mean(axis=1)
    if (left_band > 0.45).mean() > 0.65 and (right_band > 0.45).mean() > 0.65:
        return True
    return False


class DiffusionPenWordSynthesizer:
    """Thread-lazy word synthesizer backed by DiffusionPen checkpoint weights."""

    def __init__(self, workspace: Path, device: str = "auto", steps: int = 45, ckpt_mode: str = "auto"):
        self.workspace = Path(workspace).resolve()
        self.requested_device = device
        self.steps = max(15, min(60, int(steps)))
        raw_mode = (ckpt_mode or os.environ.get("OPTION_B_CKPT_MODE", "auto") or "auto").strip().lower()
        self.ckpt_mode = raw_mode if raw_mode in ("auto", "iam", "finetuned") else "auto"
        self.cache_dir = self.workspace / ".cache" / "diffusion_word_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._loaded = False
        self._load_error: Optional[str] = None
        self._ckpt_sig = "none"
        self.active_ckpt_label = "none"
        self._ckpt_note = ""
        self._device = "cpu"
        self._unet = None
        self._vae = None
        self._tokenizer = None
        self._style_extractor = None
        self._ddim = None
        self._style_images = None
        self._style_features = None
        self._mem_cache: dict[tuple[str, int], tuple[Image.Image, float, float]] = {}

    @staticmethod
    def _first_existing_ckpt(base_dir: Path) -> Optional[Path]:
        for name in ("ema_ckpt.pt", "ckpt.pt"):
            cand = base_dir / "models" / name
            if cand.exists() and cand.stat().st_size > 10_000:
                return cand
        return None

    @staticmethod
    def _check_finetuned_health(ws: Path, ft_ckpt: Optional[Path], has_iam: bool) -> tuple[bool, str]:
        """Verify fine-tuned checkpoint isn't collapsed on tiny/noisy crops before trusting it over IAM."""
        if not ft_ckpt or not ft_ckpt.exists():
            return False, "No fine-tuned checkpoint present."
        if not has_iam:
            return True, "Using fine-tuned checkpoint (IAM base absent)."

        # 1. Respect explicit prior TrOCR evaluation benchmark if already recorded
        eval_json = ws / ".cache" / "option_b_eval.json"
        if eval_json.exists():
            try:
                ev = json.loads(eval_json.read_text(encoding="utf-8"))
                ckpt_ev = str(ev.get("checkpoint", "")).lower()
                grade = str(ev.get("grade", ""))
                acc = ev.get("ocr_accuracy_pct")
                if "finetuned" in ckpt_ev and (
                    grade.startswith("D") or (acc is not None and float(acc) < 52.0)
                ):
                    return (
                        False,
                        f"Fine-tuned checkpoint scored {acc}% OCR legibility (Grade {grade.split()[0]}); "
                        "using Base IAM + Your 5-Shot Style for crisp readable words.",
                    )
                if "finetuned" in ckpt_ev and acc is not None and float(acc) >= 55.0:
                    return True, f"Fine-tuned checkpoint verified ({acc}% OCR legibility)."
            except Exception:
                pass

        # 2. Check processed dataset size/cleanliness — DiffusionPen UNet + Canine collapse if <250 clean words
        labels_p = ws / "data" / "processed_dataset" / "labels.txt"
        clean_words = 0
        total_rows = 0
        if labels_p.exists():
            try:
                for line in labels_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = [p.strip() for p in line.split(",", 2)]
                    if len(parts) == 3 and parts[2]:
                        total_rows += 1
                        txt = parts[2]
                        if txt.isalpha() and len(txt) >= 4:
                            clean_words += 1
            except Exception:
                pass
        if clean_words < 220:
            return (
                False,
                f"Fine-tuned checkpoint had only {clean_words} clean multi-letter words ({total_rows} total crops); "
                "using Base IAM + Your 5-Shot Style for clean readable output.",
            )
        return True, "Fine-tuned checkpoint selected."

    @staticmethod
    def _select_clean_style_crops(ws: Path, limit: int = 40) -> list[Path]:
        """Select clean border-free handwriting word crops for 5-shot MobileNetV2 style conditioning."""
        labels_map: dict[str, str] = {}
        labels_p = ws / "data" / "processed_dataset" / "labels.txt"
        if labels_p.exists():
            try:
                for line in labels_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = [p.strip() for p in line.split(",", 2)]
                    if len(parts) == 3:
                        labels_map[parts[0]] = parts[2]
            except Exception:
                pass

        ranked: list[tuple[int, Path]] = []
        fallback: list[Path] = []
        for folder in (
            ws / "data" / "processed_dataset" / "words",
            ws / "data" / "user_glyphs" / "words",
        ):
            if not folder.exists():
                continue
            for p in sorted(folder.glob("*.png")):
                if p.stat().st_size <= 160:
                    continue
                fallback.append(p)
                try:
                    im = Image.open(p).convert("L")
                    w, h = im.size
                    if w < 20 or h < 12:
                        continue
                    arr = np.array(im)
                    if _has_border_frame(arr):
                        continue
                    dark_ratio = float(np.mean(arr < 155))
                    if not (0.02 <= dark_ratio <= 0.46):
                        continue
                    score = 0
                    txt = labels_map.get(p.name, "")
                    if txt.isalpha() and len(txt) >= 4:
                        score += 50 + min(20, len(txt) * 2)
                    aspect = w / float(max(1, h))
                    if 1.5 <= aspect <= 8.0:
                        score += 20
                    ranked.append((score, p))
                except Exception:
                    continue
            if ranked or fallback:
                break

        if ranked:
            ranked.sort(key=lambda it: (-it[0], it[1].name))
            return [p for _, p in ranked[:limit]]
        return fallback[:limit]

    @classmethod
    def resolve_weights(cls, workspace: Path, ckpt_mode: str = "auto") -> dict:
        """Locate DiffusionPen checkpoints, style encoder, SD VAE, and clean reference word crops."""
        ws = Path(workspace).resolve()
        dp_dir = ws / "DiffusionPen"
        sd_dir = dp_dir / "stable-diffusion-v1-5"

        ft_ckpt = cls._first_existing_ckpt(dp_dir / "finetuned_diffusionpen")
        iam_ckpt = cls._first_existing_ckpt(dp_dir / "diffusionpen_iam_model_path")

        mode = (ckpt_mode or "auto").strip().lower()
        note = ""
        if mode == "iam":
            unet_ckpt = iam_ckpt or ft_ckpt
            note = "Forced Base IAM + Your 5-Shot Style checkpoint."
        elif mode == "finetuned":
            unet_ckpt = ft_ckpt or iam_ckpt
            note = "Forced Fine-Tuned Custom checkpoint."
        else:
            ft_ok, ft_reason = cls._check_finetuned_health(ws, ft_ckpt, has_iam=bool(iam_ckpt))
            unet_ckpt = ft_ckpt if ft_ok else (iam_ckpt or ft_ckpt)
            note = ft_reason

        style_ckpt = None
        for cand in (
            dp_dir / "finetuned_diffusionpen" / "style_models" / "style_diffusionpen.pth",
            dp_dir / "style_models" / "iam_style_diffusionpen.pth",
        ):
            if cand.exists() and cand.stat().st_size > 10_000:
                style_ckpt = cand
                break

        return {
            "dp_dir": dp_dir,
            "sd_dir": sd_dir,
            "unet_ckpt": unet_ckpt,
            "ft_ckpt": ft_ckpt,
            "iam_ckpt": iam_ckpt,
            "ckpt_note": note,
            "style_ckpt": style_ckpt,
            "style_crops": cls._select_clean_style_crops(ws, limit=40),
        }

    @classmethod
    def probe(cls, workspace: Path, ckpt_mode: str = "auto") -> tuple[bool, str]:
        """Check whether Option B inference weights and torch dependencies are usable."""
        try:
            import torch  # noqa: F401
            import diffusers  # noqa: F401
            import transformers  # noqa: F401
            import timm  # noqa: F401
        except Exception as exc:
            return False, f"Option B Python packages unavailable: {exc}"

        info = cls.resolve_weights(workspace, ckpt_mode=ckpt_mode)
        if not info["unet_ckpt"]:
            return False, "No DiffusionPen checkpoint (ema_ckpt.pt / ckpt.pt) found."
        if not info["sd_dir"].exists():
            return False, "Stable Diffusion v1.5 VAE folder missing inside DiffusionPen/."
        if not info["style_ckpt"]:
            return False, "Style encoder .pth missing inside DiffusionPen/style_models/."
        return True, f"Ready ({info['unet_ckpt'].parent.parent.name}/{info['unet_ckpt'].name})"

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._load_error is None
        self._loaded = True

        ok, msg = self.probe(self.workspace, ckpt_mode=self.ckpt_mode)
        if not ok:
            self._load_error = msg
            return False

        _ws_cache = self.workspace / ".cache"
        (_ws_cache / "huggingface" / "hub").mkdir(parents=True, exist_ok=True)
        (_ws_cache / "torch").mkdir(parents=True, exist_ok=True)
        (_ws_cache / "timm").mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(_ws_cache / "huggingface"))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_ws_cache / "huggingface" / "hub"))
        os.environ.setdefault("TORCH_HOME", str(_ws_cache / "torch"))
        os.environ.setdefault("TIMM_CACHE_DIR", str(_ws_cache / "timm"))

        import sys
        import torch
        from torchvision import transforms
        from diffusers import AutoencoderKL, DDIMScheduler
        from transformers import CanineModel, CanineTokenizer

        info = self.resolve_weights(self.workspace, ckpt_mode=self.ckpt_mode)
        dp_str = str(info["dp_dir"])
        if dp_str not in sys.path:
            sys.path.insert(0, dp_str)

        from unet import UNetModel
        from feature_extractor import ImageEncoder
        from utils.auxilary_functions import image_resize_PIL, centered_PIL

        has_cuda = torch.cuda.is_available()
        has_xpu = bool(getattr(torch, "xpu", None) and torch.xpu.is_available())
        if self.requested_device == "auto":
            self._device = "cuda:0" if has_cuda else ("xpu:0" if has_xpu else "cpu")
        else:
            self._device = self.requested_device
            if self._device.startswith("cuda") and not has_cuda:
                self._device = "xpu:0" if has_xpu else "cpu"
            elif self._device.startswith("xpu") and not has_xpu:
                self._device = "cuda:0" if has_cuda else "cpu"

        ckpt_path = info["unet_ckpt"]
        self.active_ckpt_label = f"{ckpt_path.parent.parent.name}/{ckpt_path.name}"
        self._ckpt_note = str(info.get("ckpt_note") or "")
        self._ckpt_sig = (
            f"v3_{ckpt_path.parent.parent.name}_{ckpt_path.name}_"
            f"{int(ckpt_path.stat().st_mtime)}_{ckpt_path.stat().st_size}"
        )

        try:
            canine_hub = _ws_cache / "huggingface" / "hub" / "models--google--canine-c"
            prefer_local = canine_hub.exists()
            try:
                self._tokenizer = CanineTokenizer.from_pretrained("google/canine-c", local_files_only=prefer_local)
                text_encoder = CanineModel.from_pretrained("google/canine-c", local_files_only=prefer_local).to(self._device).eval()
            except Exception:
                self._tokenizer = CanineTokenizer.from_pretrained("google/canine-c")
                text_encoder = CanineModel.from_pretrained("google/canine-c").to(self._device).eval()
            text_encoder.requires_grad_(False)

            args = SimpleNamespace(interpolation=False, mix_rate=None)
            unet = UNetModel(
                image_size=(64, 256),
                in_channels=4,
                model_channels=320,
                out_channels=4,
                num_res_blocks=1,
                attention_resolutions=(1, 1),
                channel_mult=(1, 1),
                num_heads=4,
                num_classes=339,
                context_dim=320,
                vocab_size=79,
                text_encoder=text_encoder,
                args=args,
            )

            raw_sd = torch.load(str(ckpt_path), map_location=self._device)
            # Strip both outer DataParallel prefix and inner DataParallel text_encoder.module prefix
            clean_sd = {}
            for k, v in raw_sd.items():
                nk = k[7:] if k.startswith("module.") else k
                nk = nk.replace("text_encoder.module.", "text_encoder.")
                clean_sd[nk] = v
            unet.load_state_dict(clean_sd, strict=False)
            self._unet = unet.to(self._device).eval()
            self._unet.requires_grad_(False)

            vae = AutoencoderKL.from_pretrained(str(info["sd_dir"]), subfolder="vae", local_files_only=True)
            self._vae = vae.to(self._device).eval()
            self._vae.requires_grad_(False)

            self._ddim = DDIMScheduler.from_pretrained(str(info["sd_dir"]), subfolder="scheduler", local_files_only=True)

            feat = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=False, trainable=False)
            st_sd = torch.load(str(info["style_ckpt"]), map_location=self._device)
            st_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in st_sd.items()}
            cur_sd = feat.state_dict()
            filtered = {k: v for k, v in st_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
            cur_sd.update(filtered)
            feat.load_state_dict(cur_sd)
            self._style_extractor = feat.to(self._device).eval()

            # Precompute 5-shot user style conditioning from clean border-free word crops when available
            norm_tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            crops = info["style_crops"]
            if crops:
                chosen = [crops[i % len(crops)] for i in range(5)]
                st_tensors = []
                for cp in chosen:
                    im = Image.open(cp).convert("RGB")
                    iw, ih = im.size
                    im = im.resize((max(8, int(iw * 64 / max(1, ih))), 64), Image.LANCZOS)
                    iw, _ = im.size
                    if iw < 256:
                        im = ImageOps.pad(im, size=(256, 64), color="white")
                    else:
                        while im.width > 256:
                            im = image_resize_PIL(im, width=max(16, im.width - 20))
                        im = centered_PIL(im, (64, 256), border_value=255.0)
                    st_tensors.append(norm_tf(im))
                st_batch = torch.stack(st_tensors).to(self._device)
                self._style_images = st_batch
                with torch.no_grad():
                    self._style_features = self._style_extractor(st_batch).to(self._device)

            print(f"[DiffusionPen] Option B ready on {self._device}: {self.active_ckpt_label}")
            if self._ckpt_note:
                print(f"[DiffusionPen] {self._ckpt_note}")
            return True
        except Exception as exc:
            self._load_error = f"Model init failed: {exc}"
            print(f"[DiffusionPen] {self._load_error}")
            return False

    def _raw_to_rgba_word(self, rgb_img: Image.Image) -> Optional[Image.Image]:
        """Strip white paper & stray top/bottom edge artifacts to transparent RGBA keeping crisp strokes."""
        arr = np.array(rgb_img.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=21, sigmaY=21)
        bg = np.maximum(bg, 45.0)
        norm = np.clip((gray.astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)

        # Suppress full-width horizontal border lines near top/bottom edges if any generated
        h, w = norm.shape
        for ry in list(range(min(5, h))) + list(range(max(0, h - 5), h)):
            if float(np.mean(norm[ry, :] < 175)) > 0.65:
                norm[ry, :] = 255

        darkness = 255.0 - norm.astype(np.float32)
        hi = float(np.percentile(darkness, 98.8))
        if hi < 14.0:
            return None

        alpha = np.clip((darkness - 13.0) / max(28.0, hi * 0.60), 0.0, 1.0)
        alpha = np.power(alpha, 0.82)
        alpha_u8 = (alpha * 255.0).astype(np.uint8)

        # Clean isolated dust speckles while retaining thin cursive dots & bridges
        mask_bin = (alpha_u8 > 22).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
        clean_mask = np.zeros_like(mask_bin)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= 4:
                clean_mask[labels == lbl] = 1
        alpha_u8 = np.where(clean_mask > 0, alpha_u8, 0).astype(np.uint8)

        ys, xs = np.where(alpha_u8 > 18)
        if len(xs) < 6:
            return None

        x1, x2 = max(0, int(xs.min()) - 2), min(arr.shape[1], int(xs.max()) + 3)
        y1, y2 = max(0, int(ys.min()) - 2), min(arr.shape[0], int(ys.max()) + 3)

        rgba = np.dstack([arr[y1:y2, x1:x2], alpha_u8[y1:y2, x1:x2]])
        return Image.fromarray(rgba, mode="RGBA")

    def synthesize_word(
        self,
        word: str,
        ink_rgb: tuple[int, int, int],
        target_cap_height: int = 80,
        variant_slots: int = 2,
    ) -> Optional[tuple[Image.Image, int]]:
        """
        Generate (PIL RGBA word image recolored to ink_rgb, baseline_y_px) for the given word.
        Returns None cleanly when weights are unavailable so the caller can fall back smoothly.
        """
        if not word or not self._ensure_loaded():
            return None

        slot = random.randint(0, max(0, variant_slots - 1))
        cache_key = (word, slot)
        raw_img = self._mem_cache.get(cache_key)

        if raw_img is None:
            digest = hashlib.sha1(f"{self._ckpt_sig}|{word}|{slot}".encode("utf-8")).hexdigest()[:16]
            disk_path = self.cache_dir / f"{digest}.png"
            if disk_path.exists():
                try:
                    raw_img = Image.open(disk_path).convert("RGBA")
                except Exception:
                    raw_img = None

        if raw_img is None:
            import torch

            with torch.no_grad():
                toks = self._tokenizer(
                    [word],
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                    max_length=40,
                ).to(self._device)
                labels = torch.zeros((1,), dtype=torch.long, device=self._device)
                x = torch.randn((1, 4, 8, 32), device=self._device)
                self._ddim.set_timesteps(self.steps)
                for ts in self._ddim.timesteps:
                    t = torch.full((1,), int(ts.item()), dtype=torch.long, device=self._device)
                    eps = self._unet(
                        x,
                        t,
                        toks,
                        labels,
                        original_images=self._style_images,
                        mix_rate=None,
                        style_extractor=self._style_features,
                    )
                    x = self._ddim.step(eps, ts, x).prev_sample

                latents = (1.0 / 0.18215) * x
                decoded = self._vae.decode(latents).sample
                decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
                np_img = (decoded[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)

            raw_img = self._raw_to_rgba_word(Image.fromarray(np_img, mode="RGB"))
            if raw_img is None:
                return None
            digest = hashlib.sha1(f"{self._ckpt_sig}|{word}|{slot}".encode("utf-8")).hexdigest()[:16]
            raw_img.save(str(self.cache_dir / f"{digest}.png"))

        if raw_img is None:
            return None
        self._mem_cache[cache_key] = raw_img

        # Scale consistently using true ascender / x-height / descender proportions across all words
        has_asc = any(c in "bdfhkltABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" for c in word)
        has_desc = any(c in "gjpqy" for c in word)
        if has_asc and has_desc:
            cap_ratio, base_ratio = 0.68, 0.74
        elif has_asc:
            cap_ratio, base_ratio = 0.86, 0.92
        elif has_desc:
            cap_ratio, base_ratio = 0.84, 0.68
        else:
            cap_ratio, base_ratio = 1.38, 0.92

        arr = np.array(raw_img).astype(np.float32)
        alpha = arr[:, :, 3]
        ink_px = alpha > 40
        if not np.any(ink_px):
            return None

        # Recolor preserving internal grey-level pressure variations
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        rel = np.clip((lum + 32.0) / 140.0, 0.55, 1.25)
        for c in range(3):
            arr[:, :, c] = np.clip(ink_rgb[c] * rel, 0, 255)
        recolored = Image.fromarray(arr.astype(np.uint8), mode="RGBA")

        cap_px = max(8.0, recolored.height * cap_ratio)
        sc = target_cap_height / cap_px
        nw = max(4, int(round(recolored.width * sc)))
        nh = max(4, int(round(recolored.height * sc)))
        scaled = recolored.resize((nw, nh), Image.LANCZOS)
        baseline_y = int(round(scaled.height * base_ratio))
        return scaled, baseline_y
