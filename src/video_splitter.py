import subprocess
from pathlib import Path
from src.config import PipelineConfig


class VideoSplitter:
    def __init__(self, config: PipelineConfig):
        self.config = config

    def _get_duration(self, video_path: Path) -> float:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())

    def split(self, video_path: Path, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        duration = self._get_duration(video_path)
        chunk_sec = self.config.video_chunk_minutes * 60
        overlap = self.config.video_chunk_overlap_seconds

        chunks: list[Path] = []
        start = 0.0
        index = 0

        while start < duration:
            out_path = output_dir / f"{video_path.stem}_chunk_{index:04d}.mp4"
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", str(video_path),
                "-t", str(chunk_sec),
                "-c", "copy",
                "-avoid_negative_ts", "1",
                str(out_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            chunks.append(out_path)
            start += chunk_sec - overlap
            index += 1

        print(f"[VideoSplitter] Split into {len(chunks)} chunks")
        return chunks

    def merge(self, chunk_list: list[Path], output_path: Path) -> Path:
        list_file = output_path.parent / "_chunks.txt"
        list_file.write_text("\n".join(f"file '{c.resolve()}'" for c in sorted(chunk_list)) + "\n")

        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        list_file.unlink()
        print(f"[VideoSplitter] Merged into {output_path}")
        return output_path
