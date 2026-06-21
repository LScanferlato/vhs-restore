from pathlib import Path
from typing import Optional

import os
import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.config import PipelineConfig


def _is_offline():
    return os.environ.get("HF_HUB_OFFLINE", "0") == "1" or os.environ.get("TRANSFORMERS_OFFLINE", "0") == "1"


class PhotoRestorer:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.offline = _is_offline()

        self.face_enhancer = None
        self.sr_model = None
        self.colorizer = None
        self.denoiser = None

    def _pipeline_kwargs(self):
        return {"local_files_only": self.offline}

    def _load_face_enhancer(self):
        if self.face_enhancer is not None:
            return
        print(f"[PhotoRestorer] Loading face enhancer: {self.config.face_enhancer_model}")
        from transformers import pipeline
        self.face_enhancer = pipeline(
            "image-to-image",
            model=self.config.face_enhancer_model,
            device_map="auto" if self.device.type == "cuda" else None,
            **self._pipeline_kwargs(),
        )

    def _load_sr_model(self):
        if self.sr_model is not None:
            return
        print(f"[PhotoRestorer] Loading super-resolution: {self.config.super_resolution_model}")
        from transformers import pipeline
        self.sr_model = pipeline(
            "image-to-image",
            model=self.config.super_resolution_model,
            device_map="auto" if self.device.type == "cuda" else None,
            **self._pipeline_kwargs(),
        )

    def _load_colorizer(self):
        if self.colorizer is not None:
            return
        print(f"[PhotoRestorer] Loading colorizer: {self.config.colorization_model}")
        from transformers import pipeline
        self.colorizer = pipeline(
            "image-to-image",
            model=self.config.colorization_model,
            device_map="auto" if self.device.type == "cuda" else None,
            **self._pipeline_kwargs(),
        )

    def _load_denoiser(self):
        if self.denoiser is not None:
            return
        print(f"[PhotoRestorer] Loading denoiser: {self.config.denoise_model}")
        from transformers import pipeline
        self.denoiser = pipeline(
            "image-to-image",
            model=self.config.denoise_model,
            device_map="auto" if self.device.type == "cuda" else None,
            **self._pipeline_kwargs(),
        )

    def _enhance_contrast(self, image: Image.Image) -> Image.Image:
        img_np = np.array(image)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(result)

    def restore(self, image_path: Optional[Path] = None, output_path: Optional[Path] = None, image: Optional[Image.Image] = None) -> Path | Image.Image:
        if image is None:
            img = Image.open(image_path).convert("RGB")
        else:
            img = image.convert("RGB")

        if self.config.do_denoise:
            self._load_denoiser()
            img = self.denoiser(img)["image"] if isinstance(self.denoiser(img), dict) else self.denoiser(img)

        if self.config.do_super_resolution:
            self._load_sr_model()
            img = self.sr_model(img)["image"] if isinstance(self.sr_model(img), dict) else self.sr_model(img)

        if self.config.do_colorization:
            self._load_colorizer()
            img = self.colorizer(img)["image"] if isinstance(self.colorizer(img), dict) else self.colorizer(img)

        if self.config.do_face_enhance:
            self._load_face_enhancer()
            img = self.face_enhancer(img)["image"] if isinstance(self.face_enhancer(img), dict) else self.face_enhancer(img)

        if self.config.do_contrast_enhance:
            img = self._enhance_contrast(img)

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path)
            return output_path
        return img

    def restore_batch(self, file_list: list[Path], output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []
        for fpath in tqdm(file_list, desc="Restoring photos"):
            out = output_dir / f"{fpath.stem}_restored.{self.config.output_format}"
            results.append(self.restore(fpath, out))
        return results
