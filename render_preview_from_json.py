#!/usr/bin/env python3
"""
Render preview frames and video from existing SAM2 JSON output.
Does not require SAM2 to be installed.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
    (255, 0, 255), (0, 165, 255), (255, 255, 0), (128, 0, 255),
]


def iter_video_frames(video_path: str, step: int = 1, max_frames: int | None = None):
    cap = cv2.VideoCapture(video_path)
    fid = 0
    yielded = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fid % step == 0:
            yield fid, frame.copy()
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break
        fid += 1
    cap.release()


def render_frame(frame, fid, tracks, obj_color):
    vis = frame.copy()
    for obj_name, color in obj_color.items():
        for tp in tracks.get(obj_name, []):
            if tp["frame"] == fid:
                cx, cy = int(tp["cx"]), int(tp["cy"])
                cv2.circle(vis, (cx, cy), 8, color, -1)
                cv2.circle(vis, (cx, cy), 8, (255, 255, 255), 2)
                cv2.putText(vis, obj_name, (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, obj_name, (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam2-json", required=True)
    parser.add_argument("--preview-frames", type=int, default=20)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    with open(args.sam2_json) as f:
        data = json.load(f)

    video_path = data["video"]
    sample_step = data["sample_step"]
    max_frames = data["max_frames"]
    tracks = data["tracks"]
    obj_names = data["objects"]
    obj_color = {name: COLORS[i % len(COLORS)] for i, name in enumerate(obj_names)}

    print(f"Loading video: {video_path}")
    print(f"Sample step: {sample_step}, Max frames: {max_frames}")
    print(f"Objects: {obj_names}")

    frames = []
    frame_ids = []
    for fid, frame in iter_video_frames(video_path, step=sample_step, max_frames=max_frames):
        frames.append(frame)
        frame_ids.append(fid)

    print(f"Loaded {len(frames)} frames")

    # Generate video from all frames
    video_out = Path(args.sam2_json).parent / f"{Path(args.sam2_json).stem}_preview.mp4"
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_out), fourcc, args.fps, (w, h))

    for idx, (fid, frame) in enumerate(zip(frame_ids, frames)):
        vis = render_frame(frame, fid, tracks, obj_color)
        writer.write(vis)

    writer.release()
    print(f"Saved preview video to {video_out}")


if __name__ == "__main__":
    main()
