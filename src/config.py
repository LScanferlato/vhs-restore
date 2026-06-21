from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PipelineConfig:
    input_dir: Path = Path("/app/input")
    output_dir: Path = Path("/app/output")
    temp_dir: Path = Path("/app/temp")

    # Video splitting
    video_chunk_minutes: int = 5
    video_chunk_overlap_seconds: int = 2

    # Device
    device: str = "cuda"

    # Photo restoration models (HuggingFace)
    face_enhancer_model: str = "diontim/GFPGAN"
    super_resolution_model: str = "nateraw/Real-ESRGAN"
    colorization_model: str = "nateraw/DeOldify"
    denoise_model: str = "nateraw/SWINIR"

    # Photo pipeline toggles
    do_face_enhance: bool = True
    do_super_resolution: bool = True
    do_colorization: bool = True
    do_denoise: bool = True
    do_contrast_enhance: bool = True

    # Video frame sampling
    video_target_fps: Optional[float] = None
    video_scale: float = 1.0

    # Batch
    batch_size: int = 4

    output_format: str = "png"
    video_output_codec: str = "libx264"
    video_output_crf: int = 18
