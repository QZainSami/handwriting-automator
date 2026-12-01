"""
Option B Neural Handwriting Inference Bridge (DiffusionPen)
Lazy-loads the user's fine-tuned (or pretrained IAM) DiffusionPen UNet + MobileNetV2 Style Encoder + Canine + SD VAE
and synthesizes variable-width RGBA word cutouts with clean transparent paper removal.
"""

from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps


class DiffusionPenWordSynthesizer:
    """Thread-lazy word synthesizer backed by DiffusionPen checkpoint weights."""

    def __init__(self, workspace: Path, device: str = "auto", steps: int = 35):
        self.workspace = Path(workspace).resolve()
        self.requested_device = device
        self.steps = max(15, min(60, int(steps)))
        self.cache_dir = self.workspace / ".cache" / "diffusion_word_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._loaded = False
        self._load_error: Optional[str] = None
        self._ckpt_sig = "none"
        self._device = "cpu"
        self._unet = None
        self._vae = None
        self._tokenizer = None
        self._style_extractor = None
        self._ddim = None
        self._style_images = None
        self._style_features = None
        self._mem_cache: dict[tuple[str, int], tuple[Image.Image, float, float]] = {}

    @classmethod
    def resolve_weights(cls, workspace: Path) -> dict:
        """Locate DiffusionPen checkpoints, style encoder, SD VAE, and reference word crops."""
        ws = Path(workspace).resolve()
        dp_dir = ws / "DiffusionPen"
        sd_dir = dp_dir / "stable-diffusion-v1-5"

        unet_ckpt = None
        for cand in (
            dp_dir / "finetuned_diffusionpen" / "models" / "ema_ckpt.pt",
            dp_dir / "finetuned_diffusionpen" / "models" / "ckpt.pt",
            dp_dir / "diffusionpen_iam_model_path" / "models" / "ema_ckpt.pt",
            dp_dir / "diffusionpen_iam_model_path" / "models" / "ckpt.pt",
        ):
            if cand.exists() and cand.stat().st_size > 10_000:
                unet_ckpt = cand
                break

        style_ckpt = None
        for cand in (
            dp_dir / "finetuned_diffusionpen" / "style_models" / "style_diffusionpen.pth",
            dp_dir / "style_models" / "iam_style_diffusionpen.pth",
        ):
            if cand.exists() and cand.stat().st_size > 10_000:
                style_ckpt = cand
                break

        style_crops: list[Path] = []
        for folder in (
            ws / "data" / "processed_dataset" / "words",
            ws / "data" / "user_glyphs" / "words",
        ):
            if folder.exists():
                found = sorted(p for p in folder.glob("*.png") if p.stat().st_size > 200)
                if found:
                    style_crops.extend(found[:40])
                    break

        return {
            "dp_dir": dp_dir,
            "sd_dir": sd_dir,
            "unet_ckpt": unet_ckpt,
            "style_ckpt": style_ckpt,
            "style_crops": style_crops,
        }

    @classmethod
    def probe(cls, workspace: Path) -> tuple[bool, str]:
        """Check whether Option B inference weights and torch dependencies are usable."""
        try:
            import torch  # noqa: F401
            import diffusers  # noqa: F401
            import transformers  # noqa: F401
            import timm  # noqa: F401
        except Exception as exc:
            return False, f"Option B Python packages unavailable: {exc}"

        info = cls.resolve_weights(workspace)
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

        ok, msg = self.probe(self.workspace)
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

        info = self.resolve_weights(self.workspace)
        dp_str = str(info["dp_dir"])
        if dp_str not in sys.path:
            sys.path.insert(0, dp_str)

        from unet import UNetModel
        from feature_extractor import ImageEncoder
        from utils.auxilary_functions import image_resize_PIL, centered_PIL

        if self.requested_device == "auto":
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.requested_device
            if self._device.startswith("cuda") and not torch.cuda.is_available():
                self._device = "cpu"

        ckpt_path = info["unet_ckpt"]
        self._ckpt_sig = f"{ckpt_path.name}_{int(ckpt_path.stat().st_mtime)}_{ckpt_path.stat().st_size}"

        try:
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
            clean_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}
            unet.load_state_dict(clean_sd, strict=False)
            self._unet = unet.to(self._device).eval()
            self._unet.requires_grad_(False)

            vae = AutoencoderKL.from_pretrained(str(info["sd_dir"]), subfolder="vae")
            self._vae = vae.to(self._device).eval()
            self._vae.requires_grad_(False)

            self._ddim = DDIMScheduler.from_pretrained(str(info["sd_dir"]), subfolder="scheduler")

            feat = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=False, trainable=False)
            st_sd = torch.load(str(info["style_ckpt"]), map_location=self._device)
            st_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in st_sd.items()}
            cur_sd = feat.state_dict()
            filtered = {k: v for k, v in st_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
            cur_sd.update(filtered)
            feat.load_state_dict(cur_sd)
            self._style_extractor = feat.to(self._device).eval()

            # Precompute 5-shot user style conditioning from real processed word crops when available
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

            print(f"[DiffusionPen] Option B inference ready on {self._device} ({ckpt_path.name})")
            return True
        except Exception as exc:
            self._load_error = f"Model init failed: {exc}"
            print(f"[DiffusionPen] {self._load_error}")
            return False

    def _raw_to_rgba_word(self, rgb_img: Image.Image) -> Optional[tuple[Image.Image, float, float]]:
        """Strip white paper background cleanly to transparent RGBA and estimate cap/baseline ratios."""
        arr = np.array(rgb_img.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=19, sigmaY=19)
        bg = np.maximum(bg, 40.0)
        norm = np.clip((gray.astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)

        darkness = 255.0 - norm.astype(np.float32)
        hi = float(np.percentile(darkness, 98.5))
        if hi < 18.0:
            return None

        alpha = np.clip((darkness - 16.0) / max(32.0, hi * 0.65), 0.0, 1.0)
        alpha = np.power(alpha, 0.88)
        alpha_u8 = (alpha * 255.0).astype(np.uint8)

        # Clean speckles
        mask_bin = (alpha_u8 > 24).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
        clean_mask = np.zeros_like(mask_bin)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= 5:
                clean_mask[labels == lbl] = 1
        alpha_u8 = np.where(clean_mask > 0, alpha_u8, 0).astype(np.uint8)

        ys, xs = np.where(alpha_u8 > 20)
        if len(xs) < 6:
            return None

        x1, x2 = max(0, int(xs.min()) - 2), min(arr.shape[1], int(xs.max()) + 3)
        y1, y2 = max(0, int(ys.min()) - 2), min(arr.shape[0], int(ys.max()) + 3)

        rgba = np.dstack([arr[y1:y2, x1:x2], alpha_u8[y1:y2, x1:x2]])
        pil_word = Image.fromarray(rgba, mode="RGBA")
        # Estimate baseline roughly: lower bound when no descenders vs ~74% when descenders exist
        return pil_word, 0.74, 0.62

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
        raw_entry = self._mem_cache.get(cache_key)

        if raw_entry is None:
            digest = hashlib.sha1(f"{self._ckpt_sig}|{word}|{slot}".encode("utf-8")).hexdigest()[:16]
            disk_path = self.cache_dir / f"{digest}.png"
            if disk_path.exists():
                try:
                    cached = Image.open(disk_path).convert("RGBA")
                    raw_entry = (cached, 0.74, 0.62)
                except Exception:
                    raw_entry = None

        if raw_entry is None:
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

            parsed = self._raw_to_rgba_word(Image.fromarray(np_img, mode="RGB"))
            if parsed is None:
                return None
            raw_entry = parsed
            digest = hashlib.sha1(f"{self._ckpt_sig}|{word}|{slot}".encode("utf-8")).hexdigest()[:16]
            raw_entry[0].save(str(self.cache_dir / f"{digest}.png"))

        if raw_entry is None:
            return None
        self._mem_cache[cache_key] = raw_entry

        raw_img, base_ratio, cap_ratio = raw_entry
        # Adjust descender baseline ratio heuristically for crisp alignment on ruled lines
        has_desc = any(c in "gjpqy" for c in word)
        base_ratio = 0.74 if has_desc else 0.90
        cap_ratio = 0.62 if has_desc else 0.80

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
