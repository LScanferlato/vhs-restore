"""
Pre-download all HuggingFace models into the local cache during Docker build.
This enables fully offline inference after the image is built.
"""
import os
import sys
from pathlib import Path

CACHE_DIR = Path("/root/.cache/huggingface")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

MODELS = {
    "Face Enhancement (GFPGAN)": "diontim/GFPGAN",
    "Super-Resolution (Real-ESRGAN)": "nateraw/Real-ESRGAN",
    "Colorization (DeOldify)": "nateraw/DeOldify",
    "Denoising (SWINIR)": "nateraw/SWINIR",
}

success = []
failed = []

for label, model_id in MODELS.items():
    print(f"\n{'='*60}")
    print(f"[DOWNLOAD] {label}")
    print(f"  Model: {model_id}")
    print(f"{'='*60}")
    sys.stdout.flush()

    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=model_id,
            local_files_only=False,
            cache_dir=CACHE_DIR,
        )
        print(f"  [OK] {model_id} downloaded successfully")
        success.append(model_id)
    except Exception as e:
        print(f"  [WARN] snapshot_download failed for {model_id}: {e}", file=sys.stderr)
        try:
            from transformers import pipeline
            pipe = pipeline("image-to-image", model=model_id)
            print(f"  [OK] {model_id} loaded via pipeline")
            success.append(model_id)
        except Exception as e2:
            print(f"  [FAIL] {model_id}: {e2}", file=sys.stderr)
            failed.append(model_id)

    sys.stdout.flush()

print(f"\n{'='*60}")
print(f"DOWNLOAD SUMMARY")
print(f"{'='*60}")
print(f"  Successful: {len(success)}/{len(MODELS)}")
for m in success:
    print(f"    - {m}")
if failed:
    print(f"  Failed: {len(failed)}/{len(MODELS)}")
    for m in failed:
        print(f"    - {m}")
    print("  These models will be downloaded at runtime if internet is available.")
else:
    print("  All models cached. Offline ready!")

CACHE_SIZE = sum(f.stat().st_size for f in CACHE_DIR.rglob("*") if f.is_file())
print(f"  Cache size: {CACHE_SIZE / 1024**3:.2f} GB")
print(f"\nCache directory: {CACHE_DIR}")
