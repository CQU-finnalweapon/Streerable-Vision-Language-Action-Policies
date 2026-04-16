#!/usr/bin/env python3
"""
Simple manual gripper annotation tool.
Click on gripper center, press 's' to save, 'n' to skip.

Usage:
    python3 manual_annotate.py 0 1 2 3 4              # append to existing
    python3 manual_annotate.py --clear 0 1 2 3 4      # clear and restart
"""
import json
import cv2
import numpy as np
import sys
from pathlib import Path

ANN_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/annotations")
IMG_DIR = ANN_DIR / "images"
JSON_PATH = ANN_DIR / "gripper_annotations.json"

# Parse args
clear_mode = '--clear' in sys.argv
if clear_mode:
    sys.argv.remove('--clear')

# Load existing annotations
if JSON_PATH.exists() and not clear_mode:
    with open(JSON_PATH) as f:
        coco = json.load(f)
    print(f"Loaded {len(coco['images'])} existing annotations (appending)")
    image_id = max([img["id"] for img in coco["images"]], default=0) + 1
    ann_id = max([ann["id"] for ann in coco["annotations"]], default=0) + 1
else:
    if clear_mode:
        print("Clearing existing annotations and starting fresh")
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "gripper"}]}
    image_id = 1
    ann_id = 1

# Get video frames
from annotate_gripper import get_video_frame, get_episode_length

def sample_frames(ep_idx, n_frames=20):
    """Sample frames from episode."""
    length = get_episode_length(ep_idx)
    start = int(length * 0.1)
    end = int(length * 0.9)
    step = max(1, (end - start) // n_frames)
    return list(range(start, end, step))[:n_frames]

# Global state
current_point = None
current_frame = None

def mouse_callback(event, x, y, flags, param):
    global current_point
    if event == cv2.EVENT_LBUTTONDOWN:
        current_point = (x, y)

def annotate_episode(ep_idx, n_frames=20):
    global current_point, current_frame, image_id, ann_id

    frames = sample_frames(ep_idx, n_frames)
    print(f"\nAnnotating episode {ep_idx}: {len(frames)} frames")
    print("Controls:")
    print("  Left click - Mark gripper center")
    print("  's' - Save annotation")
    print("  'n' - Skip frame")
    print("  'q' - Quit episode")

    cv2.namedWindow("Annotate Gripper")
    cv2.setMouseCallback("Annotate Gripper", mouse_callback)

    for fid in frames:
        frame = get_video_frame(ep_idx, fid, camera="wrist")
        if frame is None:
            continue

        current_frame = frame.copy()
        current_point = None

        while True:
            display = current_frame.copy()

            # Draw crosshair at mouse position
            if current_point:
                cx, cy = current_point
                cv2.circle(display, (cx, cy), 5, (0, 0, 255), -1)
                cv2.rectangle(display, (cx-20, cy-20), (cx+20, cy+20), (0, 255, 0), 2)
                cv2.putText(display, f"({cx}, {cy})", (cx+25, cy),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.putText(display, f"Ep {ep_idx} Frame {fid}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, "Click gripper center | 's'=save | 'n'=skip | 'q'=quit",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Annotate Gripper", display)
            key = cv2.waitKey(30) & 0xFF

            if key == ord('s') and current_point:
                # Save annotation
                cx, cy = current_point
                fname = f"ep{ep_idx:06d}_f{fid:06d}.png"
                fpath = IMG_DIR / fname
                IMG_DIR.mkdir(exist_ok=True)
                cv2.imwrite(str(fpath), current_frame)

                h, w = current_frame.shape[:2]
                coco["images"].append({
                    "id": image_id,
                    "file_name": fname,
                    "width": w,
                    "height": h,
                })
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [cx - 20, cy - 20, 40, 40],
                    "area": 1600,
                    "iscrowd": 0,
                    "centroid": [cx, cy],
                })
                image_id += 1
                ann_id += 1
                print(f"  ✓ Saved frame {fid}")
                break
            elif key == ord('n'):
                print(f"  ⊘ Skipped frame {fid}")
                break
            elif key == ord('q'):
                cv2.destroyAllWindows()
                return False

    cv2.destroyAllWindows()
    return True

# Main
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 manual_annotate.py <episode_ids...>")
        print("Example: python3 manual_annotate.py 0 1 2 3 4")
        sys.exit(1)

    episode_ids = [int(x) for x in sys.argv[1:]]

    for ep_idx in episode_ids:
        if not annotate_episode(ep_idx, n_frames=20):
            break

    # Save final JSON
    with open(JSON_PATH, 'w') as f:
        json.dump(coco, f, indent=2)

    print(f"\n✓ Saved {len(coco['images'])} annotations to {JSON_PATH}")
