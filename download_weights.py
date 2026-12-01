import os
import sys
from pathlib import Path

BASE_DIR = Path(os.environ.get("HANDWRITING_WORKSPACE") or Path(__file__).resolve().parent).resolve()
DIFFUSIONPEN_DIR = BASE_DIR / "DiffusionPen"
CACHE_DIR = BASE_DIR / ".cache"

# Force all HuggingFace, Torch & Timm downloads inside workspace/.cache (never C:\Users\...)
for _sub in (
    CACHE_DIR / "huggingface" / "hub",
    CACHE_DIR / "torch",
    CACHE_DIR / "timm",
    CACHE_DIR / "home",
    CACHE_DIR / "tmp",
):
    _sub.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "huggingface" / "hub")
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "huggingface" / "hub")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
os.environ["TIMM_CACHE_DIR"] = str(CACHE_DIR / "timm")
os.environ["XDG_CACHE_HOME"] = str(CACHE_DIR / "xdg_cache")
os.environ["USERPROFILE"] = str(CACHE_DIR / "home")
os.environ["HOME"] = str(CACHE_DIR / "home")
os.environ["TEMP"] = str(CACHE_DIR / "tmp")
os.environ["TMP"] = str(CACHE_DIR / "tmp")

from huggingface_hub import hf_hub_download, snapshot_download

print(f"Base Directory: {BASE_DIR}")
print(f"DiffusionPen Directory: {DIFFUSIONPEN_DIR}")

# 1. Download weights from konnik/DiffusionPen
print("\n=== 1/4: Downloading konnik/DiffusionPen weights ===")
for subpath in [
    "diffusionpen_iam_model_path/models/ckpt.pt",
    "diffusionpen_iam_model_path/models/ema_ckpt.pt",
    "diffusionpen_iam_model_path/models/optim.pt",
    "style_models/iam_style_diffusionpen.pth",
    "style_models/iam_style_diffusionpen_class.pth",
    "style_models/iam_style_diffusionpen_triplet.pth",
    "style_models/gnhk_style_diffusionpen.pth",
]:
    target_file = DIFFUSIONPEN_DIR / subpath
    if not target_file.exists():
        print(f"Downloading {subpath}...")
        hf_hub_download(
            repo_id="konnik/DiffusionPen",
            filename=subpath,
            local_dir=str(DIFFUSIONPEN_DIR),
            local_dir_use_symlinks=False
        )
    else:
        print(f"Already exists: {subpath}")

# 2. Download stable-diffusion-v1-5 vae and scheduler
print("\n=== 2/4: Downloading stable-diffusion-v1-5 (vae & scheduler) ===")
sd_dir = DIFFUSIONPEN_DIR / "stable-diffusion-v1-5"
sd_dir.mkdir(parents=True, exist_ok=True)

patterns = ["vae/*", "scheduler/*"]
print("Downloading vae and scheduler components...")
snapshot_download(
    repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
    allow_patterns=patterns,
    local_dir=str(sd_dir),
    local_dir_use_symlinks=False
)

# 3. Pre-cache google/canine-c
print("\n=== 3/4: Pre-caching google/canine-c ===")
from transformers import CanineTokenizer, CanineModel
CanineTokenizer.from_pretrained("google/canine-c")
CanineModel.from_pretrained("google/canine-c")
print("Canine-c cached successfully.")

# 4. Pre-cache microsoft/trocr-large-handwritten
print("\n=== 4/4: Pre-caching microsoft/trocr-large-handwritten ===")
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")
print("TrOCR cached successfully.")

print("\n=== All weights and models downloaded successfully! ===")
