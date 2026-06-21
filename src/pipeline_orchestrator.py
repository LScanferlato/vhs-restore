import argparse
import shutil
from pathlib import Path

from src.config import PipelineConfig
from src.photo_restorer import PhotoRestorer
from src.video_restorer import VideoRestorer
from src.video_splitter import VideoSplitter


def detect_media(input_dir: Path) -> tuple[list[Path], list[Path]]:
    image_exts = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".ts"}

    images, videos = [], []
    for f in input_dir.rglob("*"):
        if f.is_file():
            ext = f.suffix.lower()
            if ext in image_exts:
                images.append(f)
            elif ext in video_exts:
                videos.append(f)
    return sorted(images), sorted(videos)


def main():
    parser = argparse.ArgumentParser(description="VHS Restoration Pipeline")
    parser.add_argument("--input", type=str, default=None, help="Input file or directory")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--skip-faces", action="store_true", help="Skip face enhancement")
    parser.add_argument("--skip-sr", action="store_true", help="Skip super-resolution")
    parser.add_argument("--skip-color", action="store_true", help="Skip colorization")
    parser.add_argument("--skip-denoise", action="store_true", help="Skip denoising")
    parser.add_argument("--skip-contrast", action="store_true", help="Skip contrast enhancement")
    parser.add_argument("--chunk-minutes", type=int, default=5, help="Video chunk duration in minutes")
    parser.add_argument("--only-photos", action="store_true", help="Only process photos")
    parser.add_argument("--only-videos", action="store_true", help="Only process videos")
    args = parser.parse_args()

    config = PipelineConfig()

    if args.input:
        config.input_dir = Path(args.input)
    if args.output:
        config.output_dir = Path(args.output)
    if args.skip_faces:
        config.do_face_enhance = False
    if args.skip_sr:
        config.do_super_resolution = False
    if args.skip_color:
        config.do_colorization = False
    if args.skip_denoise:
        config.do_denoise = False
    if args.skip_contrast:
        config.do_contrast_enhance = False
    if args.chunk_minutes:
        config.video_chunk_minutes = args.chunk_minutes

    input_path = config.input_dir
    if not input_path.exists():
        print(f"Error: input path '{input_path}' does not exist")
        return

    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.temp_dir.mkdir(parents=True, exist_ok=True)

    images, videos = detect_media(input_path if input_path.is_dir() else input_path.parent)

    if input_path.is_file():
        ext = input_path.suffix.lower()
        image_exts = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".ts"}
        if ext in image_exts:
            images = [input_path]
            videos = []
        elif ext in video_exts:
            images = []
            videos = [input_path]

    print(f"Found {len(images)} images and {len(videos)} videos")

    if not args.only_videos and images:
        print("\n=== PHOTO RESTORATION ===")
        restorer = PhotoRestorer(config)
        photo_out = config.output_dir / "photos"
        results = restorer.restore_batch(images, photo_out)
        print(f"Restored {len(results)} photos -> {photo_out}")

    if not args.only_photos and videos:
        print("\n=== VIDEO RESTORATION ===")
        splitter = VideoSplitter(config)
        video_restorer = VideoRestorer(config)

        for v in videos:
            print(f"\nProcessing video: {v.name}")
            video_out = config.output_dir / "videos" / v.stem
            video_out.mkdir(parents=True, exist_ok=True)

            chunks_dir = config.temp_dir / "chunks" / v.stem
            chunks = splitter.split(v, chunks_dir)

            restored_chunks = []
            for i, chunk in enumerate(chunks):
                chunk_out = config.temp_dir / "restored_chunks" / v.stem / chunk.name
                chunk_out.parent.mkdir(parents=True, exist_ok=True)
                result = video_restorer.restore_chunk(chunk, chunk_out)
                restored_chunks.append(result)

            final_video = video_out / f"{v.stem}_restored.mp4"
            splitter.merge(restored_chunks, final_video)

            shutil.rmtree(chunks_dir.parent, ignore_errors=True)
            print(f"Restored video -> {final_video}")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
