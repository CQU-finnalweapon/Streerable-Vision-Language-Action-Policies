"""
Hierarchical Label Extraction for Sort_out_toy_UDAS
=====================================================
Produces 6-level hierarchical labels for every frame in every episode.

Level 1 - Task:           Single instruction covering the entire episode
Level 2 - Subtask:        Per annotation segment, color-specific pick/place labels
Level 3 - Gripper trace:  Per subtask segment, 2D pixel start/end + gripper open/close
Level 4 - Points:         Per subtask segment, action anchored to object positions
Level 5 - Atomic motions: Fixed 1-second windows, dominant per-arm movement direction
Level 6 - Combinations:   Per subtask, blends start position + direction + object point

Detection backends (in priority order):
  1. Vision cache (vision_pipeline.py output) — Molmo+SAM2+DETR 2D pixel coords
  2. HSV fallback — pure OpenCV, no GPU needed

Output (per episode JSON):
{
  "episode_index": 0, "length": 3196, "fps": 30,
  "levels": {
    "task":           [{"instruction": "...", "start_frame": 0, "end_frame": 3196}],
    "subtask":        [{"instruction": "...", "start_frame": N, "end_frame": M}, ...],
    "gripper_trace":  [{"instruction": "...", "start_frame": N, "end_frame": M}, ...],
    "points":         [{"instruction": "...", "start_frame": N, "end_frame": M}, ...],
    "atomic_motions": [{"instruction": "...", "start_frame": N, "end_frame": M}, ...],
    "combinations":   [{"instruction": "...", "start_frame": N, "end_frame": M}, ...]
  }
}
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Optional

# ─── Config ──────────────────────────────────────────────────────────────────

DATASET_ROOT  = Path("/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS")
OUTPUT_DIR    = Path("/mnt/vepfs01/output/klayzhou/data_preparation/output_labels")
VISION_CACHE  = Path("/mnt/vepfs01/output/klayzhou/data_preparation/vision_cache")
FPS           = 30

# Gripper thresholds
GRIPPER_OPEN_THRESH  = 0.07
GRIPPER_CLOSE_THRESH = 0.04

# Minimum blob area (pixels²) to consider as an object
MIN_BLOB_AREA = 800

# ─── HSV Color Ranges ────────────────────────────────────────────────────────
# Each entry: list of (lower_hsv, upper_hsv) tuples
# Hue: 0-179, Sat/Val: 0-255

COLOR_HSV_RANGES = {
    "red":        [((0,  100, 80), (10, 255, 255)),
                   ((165,100, 80), (180,255, 255))],
    "orange":     [((10, 120, 100),(25, 255, 255))],
    "yellow":     [((22, 100, 100),(35, 255, 255))],
    "lime":       [((35, 100, 80), (50, 255, 255))],
    "green":      [((50,  80, 60), (85, 255, 255))],
    "teal":       [((85,  80, 60),(100, 255, 255))],
    "blue":       [((100, 80, 60),(125, 255, 255))],
    "dark blue":  [((110,100, 40),(135, 255, 200))],
    "purple":     [((125, 60, 60),(150, 255, 255))],
    "deep purple":[((130, 80, 40),(148, 255, 200))],
    "pink":       [((150, 60, 80),(175, 255, 255))],
    "amber":      [((18, 120, 100),(23, 255, 255))],
    "gray":       [((0,   0, 80), (180, 50, 200))],
}

# ─── Vision Cache (Molmo + SAM2 + DETR results) ──────────────────────────────

def load_vision_cache(episode_idx: int) -> Optional[dict]:
    """
    Load pre-computed vision pipeline results for an episode.
    Returns None if cache doesn't exist (falls back to HSV).
    """
    cache_path = VISION_CACHE / f"episode_{episode_idx:06d}.json"
    if not cache_path.exists():
        return None
    with open(cache_path) as f:
        return json.load(f)


def get_gripper_2d_at_frame(vision_cache: dict, frame_idx: int,
                              search_radius: int = 5) -> Optional[tuple[float, float]]:
    """
    Look up 2D gripper centroid from DETR results near a given frame.
    Searches within ±search_radius frames for the closest detection.
    Returns (cx, cy) in pixel space, or None.
    """
    trace = vision_cache.get("gripper_trace_2d", [])
    if not trace:
        return None
    best = min(trace, key=lambda d: abs(d["frame"] - frame_idx))
    if abs(best["frame"] - frame_idx) <= search_radius:
        return (best["cx"], best["cy"])
    return None


def get_object_2d_at_frame(vision_cache: dict, object_name: str,
                             frame_idx: int,
                             search_radius: int = 5) -> Optional[tuple[float, float]]:
    """
    Look up 2D object centroid from SAM2 tracks near a given frame.
    object_name: e.g. "red toy", "blue plate"
    Returns (cx, cy) in pixel space, or None.
    """
    tracks = vision_cache.get("object_tracks", {})
    if object_name not in tracks:
        return None
    track = tracks[object_name]
    if not track:
        return None
    best = min(track, key=lambda d: abs(d["frame"] - frame_idx))
    if abs(best["frame"] - frame_idx) <= search_radius:
        return (best["cx"], best["cy"])
    return None


def pixel_to_loc_token(cx: float, cy: float, img_w: int, img_h: int) -> str:
    """
    Convert pixel coordinates to PaliGemma <loc> token format.
    Coordinates are normalized to [0, 1000] range (paper convention).
    Format: <loc0523> where 0523 = y*1000/H padded to 4 digits,
            followed by <loc0312> for x.
    We use a simplified human-readable format: (x_norm, y_norm).
    """
    x_norm = int(cx / img_w * 1000)
    y_norm = int(cy / img_h * 1000)
    return f"<loc{y_norm:04d}><loc{x_norm:04d}>"


# ─── Video utilities ─────────────────────────────────────────────────────────

def get_video_frame(episode_idx: int, frame_idx: int,
                    camera: str = "cam_high") -> Optional[np.ndarray]:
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
    if not ret:
        return None
    return frame  # BGR


# ─── HSV Color Detection ─────────────────────────────────────────────────────

_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def _color_mask(hsv: np.ndarray, color_name: str) -> np.ndarray:
    ranges = COLOR_HSV_RANGES.get(color_name, [])
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8),
                                 np.array(hi, dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  _MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
    return mask


def _blobs(mask: np.ndarray, min_area: int = MIN_BLOB_AREA,
           max_area_frac: float = 0.15) -> list[dict]:
    """Find blobs; skip blobs larger than max_area_frac of total image (background)."""
    total = mask.shape[0] * mask.shape[1]
    max_area = int(total * max_area_frac)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        blobs.append({"cx": x + w // 2, "cy": y + h // 2,
                       "x": x, "y": y, "w": w, "h": h, "area": int(area)})
    return blobs


def detect_objects_hsv(frame_bgr: np.ndarray,
                        img_w: Optional[int] = None,
                        img_h: Optional[int] = None,
                        exclude_colors: tuple = ("gray",)) -> list[dict]:
    """
    Detect colored blobs in frame. Returns list of:
    {"color": str, "cx": int, "cy": int, "x":int, "y":int, "w":int, "h":int}
    Sorted by area descending.
    """
    if img_w is None:
        img_h, img_w = frame_bgr.shape[:2]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    results = []
    for color_name in COLOR_HSV_RANGES:
        if color_name in exclude_colors:
            continue
        mask  = _color_mask(hsv, color_name)
        blobs = _blobs(mask)
        for b in blobs:
            b["color"] = color_name
            results.append(b)

    # Sort by area desc, deduplicate spatially overlapping blobs
    results.sort(key=lambda x: -x["area"])
    deduplicated = []
    for r in results:
        cx, cy = r["cx"], r["cy"]
        if not any(abs(cx - d["cx"]) < 40 and abs(cy - d["cy"]) < 40
                   for d in deduplicated):
            deduplicated.append(r)

    return deduplicated


def position_description(cx: int, cy: int, img_w: int, img_h: int) -> str:
    """Convert pixel center to human-readable position."""
    lr = "left" if cx < img_w / 3 else ("right" if cx > 2 * img_w / 3 else "center")
    fb = "near" if cy > 2 * img_h / 3 else ("far" if cy < img_h / 3 else "mid")
    return f"{lr}-{fb}"


def identify_dominant_color(frame_bgr: np.ndarray,
                              roi: Optional[tuple] = None) -> str:
    """
    Return the dominant HSV color name in the frame (or ROI).
    roi: (x, y, w, h)
    """
    if roi is not None:
        x, y, w, h = roi
        frame_bgr = frame_bgr[y:y+h, x:x+w]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    best_color, best_area = "unknown", 0
    for color_name in COLOR_HSV_RANGES:
        mask  = _color_mask(hsv, color_name)
        area  = int(np.sum(mask > 0))
        if area > best_area:
            best_area  = area
            best_color = color_name
    return best_color


# ─── Toy Color Detection (at pick-up frame) ───────────────────────────────────

# ─── Toy Color Detection (wrist camera + HSV voting) ─────────────────────────

# Hue range → color name mapping
_H_TO_COLOR = [
    ((0,   8),  "red"),
    ((8,  22),  "orange"),
    ((22, 30),  "yellow"),
    ((30, 52),  "lime"),
    ((52, 85),  "green"),
    ((85,100),  "teal"),
    ((100,130), "blue"),
    ((130,155), "purple"),
    ((155,175), "pink"),
    ((175,180), "red"),
]


def _hue_to_color_name(h_val: float) -> str:
    for (lo, hi), name in _H_TO_COLOR:
        if lo <= h_val < hi:
            return name
    return "unknown"


def detect_pick_color(episode_idx: int, start_frame: int,
                       end_frame: int) -> str:
    """
    Identify toy color during a 'Pick up' segment.
    Uses the right wrist camera (closest view of the toy in the gripper).
    Samples 4 frames across the segment, votes on dominant saturated hue.
    Falls back to cam_high if wrist camera unavailable.
    """
    from collections import Counter

    seg_len = end_frame - start_frame
    # Sample at 30%, 50%, 65%, 80% into the segment
    offsets = [int(seg_len * r) for r in (0.30, 0.50, 0.65, 0.80)]

    color_votes: Counter = Counter()

    for camera in ("cam_right_wrist", "cam_high"):
        for offset in offsets:
            fid = min(start_frame + offset, end_frame - 1)
            frame = get_video_frame(episode_idx, fid, camera=camera)
            if frame is None:
                continue

            h, w = frame.shape[:2]
            # Center crop (where toy is most likely)
            crop = frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            # Only well-saturated, bright pixels (actual toy surface)
            sat_mask = (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 60)
            sat_h = hsv[:, :, 0][sat_mask]

            if len(sat_h) < 200:
                continue

            hist, _ = np.histogram(sat_h, bins=18, range=(0, 180))
            dom_bin = np.argmax(hist)
            h_val   = dom_bin * 10 + 5
            color   = _hue_to_color_name(h_val)
            count   = int(hist[dom_bin])
            color_votes[color] += count

        if color_votes:
            break  # got results from wrist cam, no need for high cam

    if not color_votes or color_votes.most_common(1)[0][0] == "unknown":
        return "unknown"
    return color_votes.most_common(1)[0][0]


# ─── Points Detection ─────────────────────────────────────────────────────────

def detect_action_point(episode_idx: int, start_frame: int, end_frame: int,
                         action: str, toy_color: str,
                         df: pd.DataFrame,
                         vision_cache: Optional[dict] = None,
                         img_w: int = 640, img_h: int = 480) -> str:
    """
    Returns a position-based action description for Level 4 (Points).
    Pick up:  "Grasp at the {color} toy at {position}"
    Place:    "Place at the {color} plate at {position}"
    Other:    "N/A"

    With vision cache: uses SAM2 object tracks for precise 2D positions.
    Without vision cache: falls back to HSV detection.
    """
    if action not in ("Pick up a toy",) and "Place" not in action:
        return "N/A"
    if toy_color == "unknown":
        return "N/A"

    # Find gripper event frame within this segment
    gripper = np.array(df["rightarm_gripper_state_pos"].tolist()).flatten()
    seg_gripper = gripper[start_frame:end_frame]
    events = extract_gripper_events(seg_gripper)

    key_frame = None
    if "Pick" in action:
        closes = [e for e in events if e["event"].split("→")[-1] == "closed"]
        if closes:
            key_frame = start_frame + closes[0]["frame"]
    else:
        opens = [e for e in events if e["event"].split("→")[-1] == "open"]
        if opens:
            key_frame = start_frame + opens[0]["frame"]

    if key_frame is None:
        key_frame = (start_frame + end_frame) // 2

    # ── Try SAM2 tracks first ──
    if vision_cache is not None:
        obj_key = f"{toy_color} toy" if "Pick" in action else f"{toy_color} plate"
        pt = get_object_2d_at_frame(vision_cache, obj_key, key_frame)
        if pt is not None:
            loc = pixel_to_loc_token(pt[0], pt[1], img_w, img_h)
            if "Pick" in action:
                return f"Grasp at the {toy_color} toy at {loc}"
            else:
                return f"Place at the {toy_color} plate at {loc}"

    # ── HSV fallback ──
    frame = get_video_frame(episode_idx, key_frame, camera="cam_high")
    if frame is None:
        return "N/A"

    h, w = frame.shape[:2]
    objects = detect_objects_hsv(frame, img_w=w, img_h=h, exclude_colors=("gray",))
    targets = [o for o in objects if o["color"] == toy_color]

    if not targets:
        return f"{'Grasp' if 'Pick' in action else 'Place'} at the {toy_color} object"

    best = max(targets, key=lambda o: o["area"])
    pos  = position_description(best["cx"], best["cy"], w, h)

    if "Pick" in action:
        return f"Grasp at the {toy_color} toy at {pos}"
    else:
        return f"Place at the {toy_color} plate at {pos}"


# ─── Gripper State ────────────────────────────────────────────────────────────

def extract_gripper_events(gripper: np.ndarray) -> list[dict]:
    events = []
    prev = "open" if gripper[0] > GRIPPER_OPEN_THRESH else "closed"
    for t in range(1, len(gripper)):
        if gripper[t] > GRIPPER_OPEN_THRESH:
            cur = "open"
        elif gripper[t] < GRIPPER_CLOSE_THRESH:
            cur = "closed"
        else:
            cur = prev
        if cur != prev:
            events.append({"frame": t, "event": f"{prev}→{cur}"})
            prev = cur
    return events


def build_gripper_trace_text(df: pd.DataFrame,
                              start_frame: int, end_frame: int,
                              vision_cache: Optional[dict] = None,
                              img_w: int = 640, img_h: int = 480) -> str:
    """
    Build a natural-language instruction describing arm movement and gripper events.

    With vision cache (DETR 2D):
      "right gripper moves from <loc0312><loc0523> to <loc0401><loc0612>; closes at t=1.2s"

    Without vision cache (3D fallback):
      "left arm moves from [x,y,z] to [x,y,z]; right gripper closes at t=1.2s"
    """
    if start_frame >= end_frame:
        return "No motion data."

    parts = []

    # ── Gripper trace: 2D pixel coords (DETR) or 3D fallback ──
    if vision_cache is not None:
        start_pt = get_gripper_2d_at_frame(vision_cache, start_frame)
        end_pt   = get_gripper_2d_at_frame(vision_cache, end_frame - 1)
        if start_pt and end_pt:
            s_loc = pixel_to_loc_token(start_pt[0], start_pt[1], img_w, img_h)
            e_loc = pixel_to_loc_token(end_pt[0],   end_pt[1],   img_w, img_h)
            parts.append(f"right gripper moves from {s_loc} to {e_loc}")
        else:
            # Partial fallback: use 3D for arms, 2D where available
            def fmt(arr):
                return f"[{arr[0]:.3f},{arr[1]:.3f},{arr[2]:.3f}]"
            for arm, label in (("leftarm", "left arm"), ("rightarm", "right arm")):
                cart      = np.array(df[f"{arm}_state_cart_pos"].tolist())
                start_xyz = cart[start_frame, :3]
                end_xyz   = cart[min(end_frame - 1, len(cart) - 1), :3]
                parts.append(f"{label} moves from {fmt(start_xyz)} to {fmt(end_xyz)}")
    else:
        def fmt(arr):
            return f"[{arr[0]:.3f},{arr[1]:.3f},{arr[2]:.3f}]"
        for arm, label in (("leftarm", "left arm"), ("rightarm", "right arm")):
            cart      = np.array(df[f"{arm}_state_cart_pos"].tolist())
            start_xyz = cart[start_frame, :3]
            end_xyz   = cart[min(end_frame - 1, len(cart) - 1), :3]
            parts.append(f"{label} moves from {fmt(start_xyz)} to {fmt(end_xyz)}")

    # ── Gripper open/close events (always from proprioception) ──
    for arm, label in (("leftarm", "left gripper"), ("rightarm", "right gripper")):
        gripper = np.array(df[f"{arm}_gripper_state_pos"].tolist()).flatten()
        seg_g   = gripper[start_frame:end_frame]
        events  = extract_gripper_events(seg_g)
        for e in events:
            t      = e["frame"] / FPS
            target = e["event"].split("→")[-1]
            action = "closes" if target == "closed" else "opens"
            parts.append(f"{label} {action} at t={t:.1f}s")

    return "; ".join(parts)


# ─── Atomic Motions ───────────────────────────────────────────────────────────

# Movement threshold (meters) below which motion is considered "hold"
_MOVE_THRESH = 0.012
# Window size in frames for atomic motion segmentation
_ATOMIC_WIN  = 30  # 1 second at 30 fps


def _dominant_direction(delta: np.ndarray) -> str:
    """
    Map a 3D displacement vector to a cardinal direction string.
    Coordinate convention (robot frame):
      x: lateral  — positive = right,    negative = left
      y: depth    — positive = forward,  negative = backward
      z: vertical — positive = up,       negative = down
    """
    ax = abs(delta[0])
    ay = abs(delta[1])
    az = abs(delta[2])
    if max(ax, ay, az) < _MOVE_THRESH:
        return "hold"
    if az >= ax and az >= ay:
        return "up"   if delta[2] > 0 else "down"
    if ax >= ay:
        return "right" if delta[0] > 0 else "left"
    return "forward" if delta[1] > 0 else "backward"


def build_atomic_motions(df: pd.DataFrame, episode_length: int) -> list[dict]:
    """
    Split the episode into fixed 1-second (30-frame) windows.
    For each window describe the dominant arm movement and any gripper events.
    Covers every frame — no gaps.
    """
    left_cart  = np.array(df["leftarm_state_cart_pos"].tolist())
    right_cart = np.array(df["rightarm_state_cart_pos"].tolist())
    left_grip  = np.array(df["leftarm_gripper_state_pos"].tolist()).flatten()
    right_grip = np.array(df["rightarm_gripper_state_pos"].tolist()).flatten()

    results = []
    sf = 0
    while sf < episode_length:
        ef = min(sf + _ATOMIC_WIN, episode_length)

        parts = []

        # Per-arm movement direction
        for cart, label in ((left_cart, "left arm"), (right_cart, "right arm")):
            start_xyz = cart[sf, :3]
            end_xyz   = cart[min(ef - 1, len(cart) - 1), :3]
            delta     = end_xyz - start_xyz
            direction = _dominant_direction(delta)
            if direction != "hold":
                parts.append(f"move {label} {direction}")

        # Gripper events in this window
        for grip, label in ((left_grip, "left gripper"), (right_grip, "right gripper")):
            seg_g  = grip[sf:ef]
            events = extract_gripper_events(seg_g)
            for e in events:
                target = e["event"].split("→")[-1]
                action = "close" if target == "closed" else "open"
                parts.append(f"{action} {label}")

        if not parts:
            instruction = "hold position"
        else:
            instruction = "; ".join(parts)

        results.append({
            "instruction": instruction,
            "start_frame": sf,
            "end_frame":   ef,
        })
        sf = ef

    return results


# ─── Combinations ─────────────────────────────────────────────────────────────

def build_combinations(segments: list[dict],
                        subtask_level: list[dict],
                        gripper_level: list[dict],
                        points_level: list[dict],
                        atomic_level: list[dict],
                        df: pd.DataFrame) -> list[dict]:
    """
    Per subtask segment: blend start position + dominant atomic direction
    + object point into one combined instruction.

    Format examples:
      "Move right arm from [x,y,z] forward to grasp the teal toy at center-mid"
      "Move right arm from [x,y,z] down to place the red plate at right-near"
      "Move right arm from [x,y,z] to the sorting area"
    """
    right_cart = np.array(df["rightarm_state_cart_pos"].tolist())

    def fmt(arr):
        return f"[{arr[0]:.3f},{arr[1]:.3f},{arr[2]:.3f}]"

    results = []
    for i, seg in enumerate(segments):
        sf, ef = seg["start_frame"], seg["end_frame"]

        # Start position of right arm
        start_xyz = right_cart[sf, :3]

        # Dominant direction across all atomic windows in this segment
        dir_counts: dict[str, int] = {}
        for a in atomic_level:
            if a["start_frame"] >= sf and a["end_frame"] <= ef:
                for part in a["instruction"].split("; "):
                    for d in ("left", "right", "forward", "backward", "up", "down"):
                        if d in part:
                            dir_counts[d] = dir_counts.get(d, 0) + 1
        dominant_dir = max(dir_counts, key=dir_counts.get) if dir_counts else None

        # Point description (strip "N/A")
        point_text = points_level[i]["instruction"] if i < len(points_level) else "N/A"

        # Build instruction
        base = f"move right arm from {fmt(start_xyz)}"
        if dominant_dir:
            base += f" {dominant_dir}"

        if point_text != "N/A":
            # e.g. "Grasp at the teal toy at center-mid" → lowercase and append
            base += f" to {point_text.lower()}"
        else:
            # Fall back to subtask description
            sub_text = subtask_level[i]["instruction"] if i < len(subtask_level) else ""
            if sub_text and sub_text not in ("Initial or transitional phase.", "N/A"):
                base += f"; {sub_text.lower()}"

        results.append({
            "instruction": base,
            "start_frame": sf,
            "end_frame":   ef,
        })

    return results



def parse_annotation_segments(episode_meta: dict, episode_length: int) -> list[dict]:
    ann_data = episode_meta.get("annotation", {}).get("annotation_data", {})
    raw_segs = ann_data.get("data", [])

    segments = []
    for seg in raw_segs:
        start_f = int(round(seg["start_time"] * FPS))
        end_f   = min(int(round(seg["end_time"] * FPS)), episode_length)
        segments.append({
            "start_frame": start_f,
            "end_frame":   end_f,
            "action":      seg.get("action_english", "unknown"),
        })

    if not segments:
        return [{"start_frame": 0, "end_frame": episode_length, "action": "unknown"}]

    if segments[0]["start_frame"] > 0:
        segments.insert(0, {"start_frame": 0,
                            "end_frame": segments[0]["start_frame"],
                            "action": "unknown"})
    if segments[-1]["end_frame"] < episode_length:
        segments.append({"start_frame": segments[-1]["end_frame"],
                         "end_frame": episode_length,
                         "action": "unknown"})
    return segments


# ─── Level Builders ───────────────────────────────────────────────────────────

def build_task_level(episode_length: int) -> list[dict]:
    return [{
        "instruction": "Sort all toys into the plates with matching colors.",
        "start_frame": 0,
        "end_frame":   episode_length,
    }]


def build_all_levels(segments: list[dict],
                      episode_idx: int,
                      df: pd.DataFrame,
                      episode_length: int,
                      run_detection: bool = True,
                      vision_cache: Optional[dict] = None,
                      img_w: int = 640, img_h: int = 480,
                      ) -> tuple[list, list, list, list, list]:
    subtask_level       = []
    gripper_trace_level = []
    points_level        = []

    toy_color = "unknown"

    for i, seg in enumerate(segments):
        action = seg["action"]
        sf, ef = seg["start_frame"], seg["end_frame"]

        # ── Level 3: Gripper trace ──
        trace_text = build_gripper_trace_text(
            df, sf, ef,
            vision_cache=vision_cache,
            img_w=img_w, img_h=img_h,
        )
        gripper_trace_level.append({
            "instruction": trace_text,
            "start_frame": sf,
            "end_frame":   ef,
        })

        # ── Level 4: Action point ──
        if run_detection:
            points_text = detect_action_point(
                episode_idx, sf, ef, action, toy_color, df,
                vision_cache=vision_cache,
                img_w=img_w, img_h=img_h,
            )
        else:
            points_text = "N/A"

        points_level.append({
            "instruction": points_text,
            "start_frame": sf,
            "end_frame":   ef,
        })

        # ── Level 2: Subtask ──
        if action == "Pick up a toy":
            if run_detection:
                toy_color = detect_pick_color(episode_idx, sf, ef)
                print(f"    seg[{i}] pick → color={toy_color}", flush=True)
            subtask_instruction = f"Pick up the {toy_color} toy."

        elif "Place" in action:
            subtask_instruction = (
                f"Place the {toy_color} toy into the {toy_color} plate."
            )

        elif action == "unknown":
            subtask_instruction = "Initial or transitional phase."

        elif action == "Move on to the table":
            subtask_instruction = "Move to the sorting area."

        elif action == "Move back":
            subtask_instruction = "Return to home position."

        else:
            subtask_instruction = action

        subtask_level.append({
            "instruction": subtask_instruction,
            "start_frame": sf,
            "end_frame":   ef,
        })

    # ── Level 5: Atomic motions (full episode, 1s windows) ──
    atomic_level = build_atomic_motions(df, episode_length)

    # ── Level 6: Combinations (per subtask) ──
    combo_level = build_combinations(
        segments, subtask_level, gripper_trace_level,
        points_level, atomic_level, df
    )

    return subtask_level, gripper_trace_level, points_level, atomic_level, combo_level


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def process_episode(episode_meta: dict,
                    run_detection: bool = True) -> dict:
    ep_idx = episode_meta["episode_index"]
    chunk  = ep_idx // 1000

    parquet_path = (DATASET_ROOT / "data" /
                    f"chunk-{chunk:03d}" /
                    f"episode_{ep_idx:06d}.parquet")
    df = pd.read_parquet(parquet_path)
    T  = len(df)

    # Load vision cache (Molmo+SAM2+DETR results) if available
    vision_cache = load_vision_cache(ep_idx)
    if vision_cache:
        print(f"  [vision cache] loaded for episode {ep_idx}")
    else:
        print(f"  [vision cache] not found — using HSV fallback")

    # Get image dimensions from first frame
    img_w, img_h = 640, 480
    first_frame = get_video_frame(ep_idx, 0, camera="cam_high")
    if first_frame is not None:
        img_h, img_w = first_frame.shape[:2]

    segments   = parse_annotation_segments(episode_meta, T)
    task_level = build_task_level(T)
    subtask_level, gripper_level, points_level, atomic_level, combo_level = build_all_levels(
        segments, ep_idx, df, T,
        run_detection=run_detection,
        vision_cache=vision_cache,
        img_w=img_w, img_h=img_h,
    )

    return {
        "episode_index": ep_idx,
        "length":        T,
        "fps":           FPS,
        "vision_cache":  vision_cache is not None,
        "levels": {
            "task":           task_level,
            "subtask":        subtask_level,
            "gripper_trace":  gripper_level,
            "points":         points_level,
            "atomic_motions": atomic_level,
            "combinations":   combo_level,
        }
    }


def load_episodes_meta() -> list[dict]:
    episodes = []
    with open(DATASET_ROOT / "meta" / "episodes.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(json.loads(line))
    return episodes


def main():
    parser = argparse.ArgumentParser(
        description="Build 4-level hierarchical labels for Sort_out_toy_UDAS (HSV-based)"
    )
    parser.add_argument("--episodes", type=int, nargs="+", default=None,
                        help="Episode indices to process (default: all)")
    parser.add_argument("--no-detection", action="store_true",
                        help="Skip object/color detection (gripper trace only)")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_episodes = load_episodes_meta()
    if args.episodes is not None:
        ep_set = set(args.episodes)
        all_episodes = [e for e in all_episodes if e["episode_index"] in ep_set]

    print(f"[INFO] Processing {len(all_episodes)} episodes → {out_dir}")

    for i, ep_meta in enumerate(all_episodes):
        ep_idx   = ep_meta["episode_index"]
        out_path = out_dir / f"episode_{ep_idx:06d}.json"

        if out_path.exists():
            print(f"[SKIP] episode {ep_idx}")
            continue

        print(f"[{i+1}/{len(all_episodes)}] episode {ep_idx} ...", flush=True)
        try:
            result = process_episode(ep_meta, run_detection=not args.no_detection)
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            n_sub = len(result["levels"]["subtask"])
            print(f"  → {n_sub} subtasks, saved {out_path.name}")
        except Exception as e:
            import traceback
            print(f"  [ERROR] episode {ep_idx}: {e}", file=sys.stderr)
            traceback.print_exc()

    print("[DONE]")


if __name__ == "__main__":
    main()
