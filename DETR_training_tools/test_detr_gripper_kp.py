#!/usr/bin/env python3
"""
带关键点预测的 DETR 推理脚本（含时序平滑）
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

from detr_gripper_utils_kp import (
    DEFAULT_MODEL_PATH,
    DualGripperDETR,
    TemporalDetectionSmoother,
    draw_prediction,
    resolve_device,
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--video-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--draw-all", action="store_true")
    parser.add_argument("--disable-temporal-smooth", action="store_true")
    parser.add_argument("--temporal-alpha", type=float, default=0.30)
    parser.add_argument("--temporal-max-jump-ratio", type=float, default=0.12)
    parser.add_argument("--temporal-high-conf-override", type=float, default=0.90)
    parser.add_argument("--temporal-hold-frames", type=int, default=3)
    parser.add_argument("--temporal-reacquire-score", type=float, default=0.75)
    return parser.parse_args()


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

            frames.append({
                "frame_idx": frame_idx,
                "timestamp_sec": frame_idx / fps,
                "prediction": prediction,
            })

            processed_frames += 1
            if processed_frames % 100 == 0:
                print(f"  Processed {processed_frames} frames")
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
        "videos": [],
    }

    video_path = input_path
    relative_path = video_path.name
    save_path = output_dir / "videos" / relative_path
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
