"""
Gripper Annotation Tool for DETR Training
==========================================
Samples frames from episodes and saves gripper centroid annotations.
Outputs COCO-format JSON for DETR training.

Usage:
    python3 annotate_gripper.py --episodes 0 1 2 ... --frames-per-ep 5
    python3 annotate_gripper.py --auto-sample --n-episodes 30

Auto-sample mode: uses right wrist camera + HSV to find frames where
gripper is visible and active (mid-pick or mid-place segments).

Output:
    annotations/gripper_annotations.json  (COCO format)
    annotations/images/                   (sampled frames as PNG)
"""

import os
import json
import argparse
import random
import numpy as np
import cv2
from pathlib import Path

DATASET_ROOT = Path("/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS")
ANN_DIR      = Path("/mnt/vepfs01/output/klayzhou/data_preparation/annotations")
FPS          = 30


def get_video_frame(episode_idx: int, frame_idx: int,
                    camera: str = "cam_high") -> np.ndarray | None:
    chunk = episode_idx // 1000
    video_path = (DATASET_ROOT / "videos" /
                  f"chunk-{chunk:03d}" / camera /
                  f"episode_{episode_idx:06d}.mp4")
    if not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def get_episode_length(episode_idx: int) -> int:
    import pandas as pd
    chunk = episode_idx // 1000
    parquet = (DATASET_ROOT / "data" / f"chunk-{chunk:03d}" /
               f"episode_{episode_idx:06d}.parquet")
    df = pd.read_parquet(parquet, columns=["rightarm_state_cart_pos"])
    return len(df)


def load_episodes_meta() -> list[dict]:
    episodes = []
    with open(DATASET_ROOT / "meta" / "episodes.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(json.loads(line))
    return episodes


def sample_frames_from_episode(episode_idx: int, n_frames: int = 5) -> list[int]:
    """Sample n_frames evenly from episode, skipping first/last 10%."""
    length = get_episode_length(episode_idx)
    start  = int(length * 0.1)
    end    = int(length * 0.9)
    if end <= start:
        return []
    step = max(1, (end - start) // n_frames)
    frames = list(range(start, end, step))[:n_frames]
    return frames


def detect_gripper_hsv(frame_bgr: np.ndarray) -> tuple[int, int] | None:
    """
    Rough HSV-based gripper detection for auto-annotation seeding.
    The gripper is typically a dark metallic/gray object.
    Returns (cx, cy) centroid or None.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Dark gray / metallic range
    mask = cv2.inRange(hsv,
                       np.array([0, 0, 30], dtype=np.uint8),
                       np.array([180, 60, 160], dtype=np.uint8))
    # Focus on lower-center region (where gripper typically is)
    h, w = mask.shape
    roi_mask = np.zeros_like(mask)
    roi_mask[h//3:, w//4:3*w//4] = mask[h//3:, w//4:3*w//4]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 500:
        return None
    x, y, bw, bh = cv2.boundingRect(largest)
    return (x + bw // 2, y + bh // 2)


def interactive_annotate(image_path: str, frame_bgr: np.ndarray,
                          seed_cx: int | None = None,
                          seed_cy: int | None = None) -> dict | None:
    """
    Show frame in window, let user click gripper centroid.
    Returns {"cx": int, "cy": int, "w": int, "h": int} or None if skipped.

    Controls:
        Left click  — set gripper center
        's'         — save annotation
        'n'         — skip this frame
        'q'         — quit annotation session
    """
    display = frame_bgr.copy()
    h, w = display.shape[:2]
    annotation = {"cx": seed_cx, "cy": seed_cy, "w": 40, "h": 40}

    if seed_cx is not None:
        cv2.circle(display, (seed_cx, seed_cy), 8, (0, 255, 0), 2)
        cv2.putText(display, "Auto-seed (click to adjust)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(display, "Click gripper | s=save | n=skip | q=quit",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    result = [None]
    clicked = [annotation["cx"], annotation["cy"]]

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked[0], clicked[1] = mx, my
            img = frame_bgr.copy()
            cv2.circle(img, (mx, my), 8, (0, 0, 255), 2)
            cv2.rectangle(img, (mx - 20, my - 20), (mx + 20, my + 20), (0, 0, 255), 2)
            cv2.putText(img, f"({mx},{my})",
                        (mx + 10, my - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(img, "Click gripper | s=save | n=skip | q=quit",
                        (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow("Annotate Gripper", img)

    cv2.namedWindow("Annotate Gripper", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Annotate Gripper", min(w, 1280), min(h, 720))
    cv2.setMouseCallback("Annotate Gripper", on_mouse)
    cv2.imshow("Annotate Gripper", display)

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('s'):
            if clicked[0] is not None:
                result[0] = {"cx": clicked[0], "cy": clicked[1], "w": 40, "h": 40}
            break
        elif key == ord('n'):
            result[0] = None
            break
        elif key == ord('q'):
            result[0] = "quit"
            break

    cv2.destroyAllWindows()
    return result[0]


def auto_annotate_mode(n_episodes: int = 30, frames_per_ep: int = 5,
                        camera: str = "cam_high") -> list[dict]:
    """
    Fully automatic annotation using HSV gripper detection.
    Saves frames + auto-detected centroids (for review/correction later).
    """
    all_meta = load_episodes_meta()
    selected = random.sample(all_meta, min(n_episodes, len(all_meta)))

    img_dir = ANN_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    annotations = []
    image_id    = 0
    ann_id      = 0

    for ep_meta in selected:
        ep_idx = ep_meta["episode_index"]
        frames = sample_frames_from_episode(ep_idx, frames_per_ep)
        print(f"  Episode {ep_idx}: sampling {len(frames)} frames")

        for fid in frames:
            frame = get_video_frame(ep_idx, fid, camera=camera)
            if frame is None:
                continue

            centroid = detect_gripper_hsv(frame)
            if centroid is None:
                continue

            cx, cy = centroid
            fname  = f"ep{ep_idx:06d}_f{fid:06d}.png"
            fpath  = img_dir / fname
            cv2.imwrite(str(fpath), frame)

            h, w = frame.shape[:2]
            annotations.append({
                "image_id":    image_id,
                "id":          ann_id,
                "file_name":   fname,
                "width":       w,
                "height":      h,
                "episode_idx": ep_idx,
                "frame_idx":   fid,
                "bbox":        [cx - 80, cy - 80, 160, 160],  # [x, y, w, h] COCO format
                "centroid":    [cx, cy],
                "auto":        True,
            })
            image_id += 1
            ann_id   += 1

    print(f"  Auto-annotated {len(annotations)} frames")
    return annotations


def build_coco_json(annotations: list[dict]) -> dict:
    """Convert flat annotation list to COCO format."""
    images = []
    coco_anns = []

    for ann in annotations:
        images.append({
            "id":        ann["image_id"],
            "file_name": ann["file_name"],
            "width":     ann["width"],
            "height":    ann["height"],
        })
        x, y, bw, bh = ann["bbox"]
        coco_anns.append({
            "id":          ann["id"],
            "image_id":    ann["image_id"],
            "category_id": 1,
            "bbox":        [x, y, bw, bh],
            "area":        bw * bh,
            "iscrowd":     0,
            "centroid":    ann["centroid"],
        })

    return {
        "info":        {"description": "Gripper detection dataset for Sort_out_toy_UDAS"},
        "categories":  [{"id": 1, "name": "gripper", "supercategory": "robot"}],
        "images":      images,
        "annotations": coco_anns,
    }


def main():
    parser = argparse.ArgumentParser(description="Annotate gripper positions for DETR training")
    parser.add_argument("--auto-sample", action="store_true",
                        help="Auto-sample and annotate using HSV (no GUI)")
    parser.add_argument("--n-episodes", type=int, default=30,
                        help="Number of episodes to sample from (auto mode)")
    parser.add_argument("--frames-per-ep", type=int, default=5,
                        help="Frames to sample per episode")
    parser.add_argument("--camera", type=str, default="cam_high",
                        choices=["cam_high", "cam_right_wrist", "cam_left_wrist"])
    parser.add_argument("--episodes", type=int, nargs="+", default=None,
                        help="Specific episode indices (interactive mode)")
    args = parser.parse_args()

    ANN_DIR.mkdir(parents=True, exist_ok=True)
    out_json = ANN_DIR / "gripper_annotations.json"

    # Load existing annotations if any
    existing = []
    if out_json.exists():
        with open(out_json) as f:
            existing_coco = json.load(f)
        print(f"[INFO] Loaded {len(existing_coco['annotations'])} existing annotations")

    if args.auto_sample:
        print(f"[INFO] Auto-sampling {args.n_episodes} episodes × {args.frames_per_ep} frames")
        annotations = auto_annotate_mode(args.n_episodes, args.frames_per_ep, args.camera)
    else:
        # Interactive mode
        all_meta = load_episodes_meta()
        if args.episodes:
            ep_set  = set(args.episodes)
            all_meta = [e for e in all_meta if e["episode_index"] in ep_set]
        else:
            all_meta = random.sample(all_meta, min(20, len(all_meta)))

        img_dir = ANN_DIR / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        annotations = []
        image_id = 0
        ann_id   = 0

        for ep_meta in all_meta:
            ep_idx = ep_meta["episode_index"]
            frames = sample_frames_from_episode(ep_idx, args.frames_per_ep)
            print(f"\nEpisode {ep_idx}: {len(frames)} frames to annotate")

            for fid in frames:
                frame = get_video_frame(ep_idx, fid, args.camera)
                if frame is None:
                    continue

                seed = detect_gripper_hsv(frame)
                seed_cx = seed[0] if seed else None
                seed_cy = seed[1] if seed else None

                fname = f"ep{ep_idx:06d}_f{fid:06d}.png"
                fpath = img_dir / fname
                cv2.imwrite(str(fpath), frame)

                result = interactive_annotate(str(fpath), frame, seed_cx, seed_cy)

                if result == "quit":
                    print("[INFO] Annotation session ended by user")
                    break
                elif result is None:
                    print(f"  Skipped frame {fid}")
                    continue
                else:
                    h, w = frame.shape[:2]
                    cx, cy = result["cx"], result["cy"]
                    annotations.append({
                        "image_id":    image_id,
                        "id":          ann_id,
                        "file_name":   fname,
                        "width":       w,
                        "height":      h,
                        "episode_idx": ep_idx,
                        "frame_idx":   fid,
                        "bbox":        [cx - 80, cy - 80, 160, 160],
                        "centroid":    [cx, cy],
                        "auto":        False,
                    })
                    image_id += 1
                    ann_id   += 1
                    print(f"  Saved annotation: ({cx}, {cy})")
            else:
                continue
            break  # quit was pressed

    coco = build_coco_json(annotations)
    with open(out_json, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"\n[DONE] Saved {len(annotations)} annotations → {out_json}")
    print(f"       Images → {ANN_DIR / 'images'}/")


if __name__ == "__main__":
    main()
