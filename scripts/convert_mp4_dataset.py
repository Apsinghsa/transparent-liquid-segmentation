"""Convert the current MP4 captures to the repository's pouring-video layout.

By default, reads ``data/datasets/Colored`` and
``data/datasets/Transparent (water)`` and writes 1280 px wide frames to
``data/datasets/pouring_training_videos/{opaque,transparent}/video_N``.
The first 50 decoded frames of each recording are also saved as empty-cup
references. This assumes each recording starts with an empty glass.
Run TransLab on the extracted frames to create cup masks before using
``prepare_dataset.py`` for background-subtraction labels.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import cv2


VIDEO_CLASSES = (
    ("Colored", "opaque"),
    ("Transparent (water)", "transparent"),
)
VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg"}


def resized(frame, width):
    if width == 0 or frame.shape[1] == width:
        return frame
    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    interpolation = cv2.INTER_AREA if width < frame.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, height), interpolation=interpolation)


def write_jpeg(path, frame, quality):
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError("Could not write image: {}".format(path))


def convert_video(source, destination, args):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("OpenCV could not open video: {}".format(source))

    video_frames = 0
    saved_frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            output = resized(frame, args.width)
            if video_frames < args.empty_frame_count:
                write_jpeg(
                    destination / "empty_cup_{}.jpg".format(video_frames),
                    output,
                    args.jpeg_quality,
                )

            if video_frames % args.frame_step == 0:
                write_jpeg(
                    destination / "rgb_{}.jpg".format(saved_frames),
                    output,
                    args.jpeg_quality,
                )
                saved_frames += 1
            video_frames += 1
    finally:
        capture.release()

    if video_frames == 0:
        raise ValueError("Video contains no readable frames: {}".format(source))
    return video_frames, saved_frames, min(video_frames, args.empty_frame_count)


def convert(input_dir, output_dir, args):
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if not input_dir.is_dir():
        raise ValueError("Input directory does not exist: {}".format(input_dir))
    if output_dir.exists():
        raise FileExistsError(
            "Output already exists; move it aside before converting again: {}".format(output_dir)
        )

    sources = []
    for folder, split in VIDEO_CLASSES:
        class_dir = input_dir / folder
        if not class_dir.is_dir():
            raise ValueError("Expected input folder: {}".format(class_dir))
        videos = sorted(
            (path for path in class_dir.iterdir()
             if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES),
            key=lambda path: path.name.lower(),
        )
        if not videos:
            raise ValueError("No supported video files found in {}".format(class_dir))
        sources.append((split, videos))

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".pouring-training-videos-", dir=str(output_dir.parent)))
    summary = []
    try:
        for split, videos in sources:
            split_dir = staging / split
            split_dir.mkdir()
            for index, video in enumerate(videos):
                video_dir = split_dir / "video_{}".format(index)
                video_dir.mkdir()
                decoded, saved, empty = convert_video(video, video_dir, args)
                summary.append((split, video.name, decoded, saved, empty))

        os.replace(str(staging), str(output_dir))
    except Exception:
        shutil.rmtree(str(staging), ignore_errors=True)
        raise

    for split, name, decoded, saved, empty in summary:
        print("{} / {}: {} decoded, {} RGB, {} empty-cup frames".format(
            split, name, decoded, saved, empty
        ))
    print("Converted {} videos to {}".format(len(summary), output_dir))


def main():
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=project_dir / "data/datasets",
        help="Directory containing Colored/ and Transparent (water)/ folders",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=project_dir / "data/datasets/pouring_training_videos",
        help="New output directory (must not already exist)",
    )
    parser.add_argument(
        "--frame-step", type=int, default=2,
        help="Save every Nth decoded frame as rgb_N.jpg (default: 2)",
    )
    parser.add_argument(
        "--empty-frame-count", type=int, default=50,
        help="Save this many initial decoded frames as empty_cup_N.jpg (default: 50)",
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Output width; preserve source size when set to 0 (default: 1280)",
    )
    parser.add_argument(
        "--jpeg-quality", type=int, default=95,
        help="JPEG output quality from 0 to 100 (default: 95)",
    )
    args = parser.parse_args()
    if args.frame_step < 1:
        parser.error("--frame-step must be at least 1")
    if args.empty_frame_count < 0:
        parser.error("--empty-frame-count cannot be negative")
    if args.width < 0:
        parser.error("--width cannot be negative")
    if not 0 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 0 and 100")

    try:
        convert(args.input_dir, args.output_dir, args)
    except (OSError, ValueError) as exc:
        parser.exit(1, "{}\n".format(exc))


if __name__ == "__main__":
    main()
