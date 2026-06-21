import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import PipelineConfig
from src.photo_restorer import PhotoRestorer


class VideoRestorer:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.photo_restorer = PhotoRestorer(config)

    def _get_video_info(self, video_path: Path) -> dict:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "json",
            str(video_path),
        ]
        import json
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)["streams"][0]
        num, den = map(int, info["r_frame_rate"].split("/"))
        fps = num / den if den != 0 else 30.0
        return {"width": int(info["width"]), "height": int(info["height"]), "fps": fps}

    def _extract_audio(self, video_path: Path, output_path: Path):
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "copy",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    def restore_chunk(self, chunk_path: Path, output_path: Path):
        info = self._get_video_info(chunk_path)
        fps = self.config.video_target_fps or info["fps"]
        width = int(info["width"] * self.config.video_scale)
        height = int(info["height"] * self.config.video_scale)

        temp_audio = output_path.parent / f"{chunk_path.stem}_audio.aac"
        self._extract_audio(chunk_path, temp_audio)

        cap = cv2.VideoCapture(str(chunk_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        frame_idx = 0
        pbar = tqdm(total=total_frames, desc=f"Restoring {chunk_path.name}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)

            restored_pil = self.photo_restorer.restore(image=pil_img)

            restored_np = np.array(restored_pil)
            restored_bgr = cv2.cvtColor(restored_np, cv2.COLOR_RGB2BGR)

            if width != info["width"] or height != info["height"]:
                restored_bgr = cv2.resize(restored_bgr, (width, height))

            out.write(restored_bgr)
            frame_idx += 1
            pbar.update(1)

        cap.release()
        out.release()
        pbar.close()

        if temp_audio.exists():
            final_output = output_path.parent / f"{output_path.stem}_with_audio.mp4"
            cmd = [
                "ffmpeg", "-y",
                "-i", str(output_path),
                "-i", str(temp_audio),
                "-c:v", self.config.video_output_codec,
                "-crf", str(self.config.video_output_crf),
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-shortest",
                str(final_output),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            output_path.unlink()
            temp_audio.unlink()
            output_path = final_output

        return output_path
