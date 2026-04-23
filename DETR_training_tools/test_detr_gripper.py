#!/usr/bin/env python3
"""
Run the fine-tuned dual-gripper DETR model on images or videos.

Examples:
    python3 test_detr_gripper.py \
      --input /path/to/image.png

    python3 test_detr_gripper.py \
      --input /path/to/test_images \
      --recursive

    python3 test_detr_gripper.py \
      --input /path/to/episode_000123.mp4 \
      --video-stride 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from detr_gripper_utils import (
    DEFAULT_MODEL_PATH,
    DualGripperDETR,
    TemporalDetectionSmoother,
    draw_prediction,
    resolve_device,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def parse_args():
    parser = argparse.ArgumentParser(description="Test dual-gripper DETR on images or videos.")
    parser.add_argument("--input", type=str, required=True, help="Image/video path, or a directory containing them.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for visualizations and predictions.")
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to a saved DETR checkpoint.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold for post-processing.")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA GPU index when --device is not set.")
    parser.add_argument("--device", type=str, default=None, help="Explicit device string, e.g. cpu or cuda:1.")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan directories for inputs.")
    parser.add_argument("--video-stride", type=int, default=1, help="Process every Nth frame in videos.")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap on number of input files.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frames per video.")
    parser.add_argument("--draw-all", action="store_true", help="Also draw lower-confidence detections.")
    parser.add_argument("--disable-temporal-smooth", action="store_true", help="Disable temporal smoothing for videos.")
    parser.add_argument("--temporal-alpha", type=float, default=0.30, help="EMA weight for accepted detections.")
    parser.add_argument("--temporal-max-jump-ratio", type=float, default=0.12, help="Max normalized jump before rejecting a candidate.")
    parser.add_argument("--temporal-high-conf-override", type=float, default=0.90, help="Allow large jumps when detection confidence exceeds this threshold.")
    parser.add_argument("--temporal-hold-frames", type=int, default=3, help="Hold previous box for this many missing/rejected frames.")
    parser.add_argument("--temporal-reacquire-score", type=float, default=0.75, help="Minimum score to reacquire after repeated misses.")
    return parser.parse_args()


def collect_inputs(input_path: Path, recursive: bool) -> tuple[list[Path], list[Path], Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            return [input_path], [], input_path.parent
        if suffix in VIDEO_EXTENSIONS:
            return [], [input_path], input_path.parent
        raise ValueError(f"Unsupported input file type: {input_path}")

    pattern = "**/*" if recursive else "*"
    image_paths = sorted(
        path for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    video_paths = sorted(
        path for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not image_paths and not video_paths:
        raise ValueError(f"No supported image/video files found under: {input_path}")

    return image_paths, video_paths, input_path


def relative_output_path(path: Path, root: Path) -> Path:
    try:
        return path.relative_to(root)
    except ValueError:
        return Path(path.name)


def process_image(detector: DualGripperDETR, image_path: Path, save_path: Path, threshold: float, draw_all: bool):
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    prediction = detector.predict(frame, threshold=threshold)
    vis_frame = draw_prediction(frame, prediction, draw_all=draw_all)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), vis_frame)

    return {
        "type": "image",
        "source": str(image_path),
        "visualization": str(save_path),
        "prediction": prediction,
    }


def process_video(
    detector: DualGripperDETR,
    video_path: Path,
    save_path: Path,
    threshold: float,
    draw_all: bool,
    video_stride: int,
    max_frames: int | None,
    temporal_smoother: TemporalDetectionSmoother | None,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(save_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(fps / max(video_stride, 1), 1.0),
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to create output video: {save_path}")

    frames = []
    processed_frames = 0
    frame_idx = 0

    try:
        if temporal_smoother is not None:
            temporal_smoother.reset()

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % video_stride != 0:
                frame_idx += 1
                continue

            raw_prediction = detector.predict(frame, threshold=threshold)
            prediction = raw_prediction if temporal_smoother is None else temporal_smoother.update(raw_prediction)
            vis_frame = draw_prediction(frame, prediction, draw_all=draw_all)
            writer.write(vis_frame)

            frames.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp_sec": frame_idx / fps,
                    "prediction": prediction,
                }
            )

            processed_frames += 1
            frame_idx += 1

            if max_frames is not None and processed_frames >= max_frames:
                break
        return {
            "type": "video",
            "source": str(video_path),
            "visualization": str(save_path),
            "video_meta": {
                "fps": fps,
                "width": width,
                "height": height,
                "frame_count": frame_count,
                "video_stride": video_stride,
                "processed_frames": processed_frames,
            },
            "temporal_smoothing": (
                None if temporal_smoother is None else temporal_smoother.get_config()
            ),
            "frames": frames,
        }
    finally:
        cap.release()
        writer.release()


def main():
    args = parse_args()

    input_path = Path(args.input).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        ROOT_DIR / "DETR_training_tools" / "test_outputs"
    )

    image_paths, video_paths, root = collect_inputs(input_path, args.recursive)
    if args.max_items is not None:
        image_paths = image_paths[:args.max_items]
        video_paths = video_paths[:args.max_items]

    device = resolve_device(device=args.device, gpu=args.gpu)
    print(f"[INFO] Loading model from: {model_path}")
    print(f"[INFO] Using device: {device}")
    detector = DualGripperDETR(model_path=model_path, device=device)
    temporal_smoother = None
    if not args.disable_temporal_smooth:
        temporal_smoother = TemporalDetectionSmoother(
            class_names=detector.class_names,
            alpha=args.temporal_alpha,
            max_jump_ratio=args.temporal_max_jump_ratio,
            high_conf_override=args.temporal_high_conf_override,
            hold_frames=args.temporal_hold_frames,
            reacquire_score=args.temporal_reacquire_score,
        )

    results = {
        "model_path": str(model_path),
        "device": str(device),
        "threshold": args.threshold,
        "input_root": str(input_path),
        "temporal_smoothing": {
            "enabled": temporal_smoother is not None,
            "config": None if temporal_smoother is None else temporal_smoother.get_config(),
        },
        "images": [],
        "videos": [],
    }

    for image_path in image_paths:
        relative_path = relative_output_path(image_path, root)
        save_path = output_dir / "images" / relative_path
        print(f"[IMAGE] {image_path}")
        results["images"].append(
            process_image(
                detector=detector,
                image_path=image_path,
                save_path=save_path,
                threshold=args.threshold,
                draw_all=args.draw_all,
            )
        )

    for video_path in video_paths:
        relative_path = relative_output_path(video_path, root)
        save_path = output_dir / "videos" / relative_path.with_suffix(".mp4")
        print(f"[VIDEO] {video_path}")
        results["videos"].append(
            process_video(
                detector=detector,
                video_path=video_path,
                save_path=save_path,
                threshold=args.threshold,
                draw_all=args.draw_all,
                video_stride=max(1, args.video_stride),
                max_frames=args.max_frames,
                temporal_smoother=temporal_smoother,
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.json"
    predictions_path.write_text(json.dumps(results, indent=2))

    print("[INFO] Done.")
    print(f"[INFO] Visualizations saved to: {output_dir}")
    print(f"[INFO] Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()
