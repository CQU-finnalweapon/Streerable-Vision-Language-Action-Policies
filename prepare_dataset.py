"""
Data Preparation Pipeline for BlockSorting Dataset
====================================================
Extracts:
  1. Motion language labels (rule-based from robot state)
  2. Object bounding boxes + center points (Qwen2.5-VL, offline)
  3. Gripper trajectory (from cart_pos)
  4. Gripper open/close events (from gripper_state_pos)

Object detection backend (--detector):
  qwen25vl  — Qwen/Qwen2.5-VL-3B-Instruct  (default, offline-capable)
  gdino     — IDEA-Research/grounding-dino-tiny  (needs network or local cache)

Output: one JSON file per episode in output_dir/
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

# ─── Config ──────────────────────────────────────────────────────────────────

DATASET_ROOT = Path("/mnt/vepfs01/output/klayzhou/datasets/20260330_BlockSorting_UDAS")
OUTPUT_DIR   = Path("/mnt/vepfs01/output/klayzhou/data_preparation/output")
FPS          = 30

# Gripper: values near max = open, near min = closed
# Empirically: ~0.10 = fully open, ~0.015 = fully closed
GRIPPER_OPEN_THRESH  = 0.07   # above this → open
GRIPPER_CLOSE_THRESH = 0.04   # below this → closed

# Motion language: velocity thresholds (m/s in cart space)
MOVE_THRESH = 0.005   # below this → "hold still"

# Object detection
DETECTION_OBJECTS = ["block", "plate", "gripper"]
DETECTION_SAMPLE_INTERVAL = 30   # sample every N frames for detection

# Local model paths (shared NAS cache)
HF_CACHE     = "/mnt/vepfs01/output/cache/huggingface/hub"
QWEN25VL_ID  = "Qwen/Qwen2.5-VL-3B-Instruct"
GDINO_ID     = "IDEA-Research/grounding-dino-tiny"

# ─── Motion Language (Rule-based) ────────────────────────────────────────────

def extract_motion_language(df: pd.DataFrame, arm: str = "rightarm") -> list[dict]:
    """
    Derive motion primitives from cart_pos velocity.
    Returns list of {start_frame, end_frame, motion, gripper_event}
    """
    cart = np.array(df[f"{arm}_state_cart_pos"].tolist())   # (T, 6)
    gripper = np.array(df[f"{arm}_gripper_state_pos"].tolist()).flatten()  # (T,)

    xyz = cart[:, :3]
    vel = np.diff(xyz, axis=0) * FPS   # m/s
    speed = np.linalg.norm(vel, axis=1)

    segments = []
    T = len(df)

    # ── gripper events ──
    gripper_events = []
    prev_state = "open" if gripper[0] > GRIPPER_OPEN_THRESH else "closed"
    for t in range(1, T):
        cur_state = "open" if gripper[t] > GRIPPER_OPEN_THRESH else (
                    "closed" if gripper[t] < GRIPPER_CLOSE_THRESH else prev_state)
        if cur_state != prev_state:
            gripper_events.append({"frame": t, "event": f"{prev_state}→{cur_state}"})
            prev_state = cur_state

    # ── motion segments ──
    # Simple state machine: moving / still
    states = np.where(speed > MOVE_THRESH, "move", "still")
    # Smooth with a small window to remove noise
    from scipy.ndimage import uniform_filter1d
    smooth_speed = uniform_filter1d(speed, size=5)
    states = np.where(smooth_speed > MOVE_THRESH, "move", "still")

    seg_start = 0
    cur = states[0]
    for i in range(1, len(states)):
        if states[i] != cur:
            seg = _classify_segment(xyz, seg_start, i, cur, gripper, gripper_events)
            segments.append(seg)
            seg_start = i
            cur = states[i]
    # last segment
    segments.append(_classify_segment(xyz, seg_start, len(states), cur, gripper, gripper_events))

    return segments


def _classify_segment(xyz, start, end, motion_type, gripper, gripper_events):
    """Classify direction and attach gripper events within the segment."""
    seg = {"start_frame": int(start), "end_frame": int(end), "motion": motion_type}

    if motion_type == "move" and end > start:
        delta = xyz[min(end, len(xyz)-1)] - xyz[start]
        dx, dy, dz = delta
        # Dominant axis
        abs_d = np.abs(delta)
        axis = ["x", "y", "z"][np.argmax(abs_d)]
        direction = {
            "x": "forward" if dx > 0 else "backward",
            "y": "left"    if dy > 0 else "right",
            "z": "up"      if dz > 0 else "down",
        }[axis]
        seg["motion"] = f"move_{direction}"

    # Attach gripper events that fall in this segment
    seg["gripper_events"] = [
        e for e in gripper_events if start <= e["frame"] < end
    ]
    return seg


def gripper_trajectory(df: pd.DataFrame, arm: str = "rightarm") -> np.ndarray:
    """Return (T, 3) xyz trajectory of the gripper (end-effector)."""
    cart = np.array(df[f"{arm}_state_cart_pos"].tolist())
    return cart[:, :3]


# ─── Object Detection backends ───────────────────────────────────────────────

_det_model     = None
_det_processor = None
_det_backend   = None   # "qwen25vl" | "gdino"


def _hf_model_path(model_id: str) -> str:
    """Return local snapshot path if cached, else return model_id (online)."""
    slug = "models--" + model_id.replace("/", "--")
    snap_dir = Path(HF_CACHE) / slug / "snapshots"
    if snap_dir.exists():
        snaps = sorted(snap_dir.iterdir())
        if snaps:
            return str(snaps[-1])
    return model_id  # fall back to HF hub


def load_detector(backend: str = "qwen25vl"):
    global _det_model, _det_processor, _det_backend
    if _det_model is not None and _det_backend == backend:
        return _det_processor, _det_model

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if backend == "qwen25vl":
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        path = _hf_model_path(QWEN25VL_ID)
        print(f"[INFO] Loading Qwen2.5-VL from {path} ...")
        _det_processor = AutoProcessor.from_pretrained(path)
        _det_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.float16, device_map=device
        )
        _det_model.eval()

    elif backend == "gdino":
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        path = _hf_model_path(GDINO_ID)
        print(f"[INFO] Loading Grounding DINO from {path} ...")
        _det_processor = AutoProcessor.from_pretrained(path)
        _det_model = AutoModelForZeroShotObjectDetection.from_pretrained(path)
        _det_model = _det_model.to(device)
        _det_model.eval()

    else:
        raise ValueError(f"Unknown detector backend: {backend}")

    _det_backend = backend
    print(f"[INFO] {backend} loaded on {device}")
    return _det_processor, _det_model


# ── Qwen2.5-VL detection ──────────────────────────────────────────────────────

_QWEN_DETECT_PROMPT = (
    "Detect all visible objects from this list: {labels}. "
    "For each object found, output a JSON array of objects with fields: "
    "\"label\" (string), \"box\" ([x1,y1,x2,y2] in pixels), "
    "\"center\" ([cx,cy] in pixels). "
    "Output ONLY valid JSON, no explanation."
)


def _detect_qwen25vl(frame_rgb: np.ndarray, labels: list[str]) -> list[dict]:
    import torch, re
    from PIL import Image

    processor, model = _det_processor, _det_model
    image = Image.fromarray(frame_rgb)
    W, H = image.size

    prompt = _QWEN_DETECT_PROMPT.format(labels=", ".join(labels))
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    output_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(output_ids, skip_special_tokens=True)[0]

    # Parse JSON from model response
    try:
        # Try to extract JSON array even if surrounded by text
        match = re.search(r'\[.*\]', response, re.DOTALL)
        if match:
            dets = json.loads(match.group())
        else:
            dets = json.loads(response)
    except Exception:
        return []

    results = []
    for d in dets:
        try:
            box  = [float(v) for v in d["box"]]
            cx   = (box[0] + box[2]) / 2
            cy   = (box[1] + box[3]) / 2
            results.append({
                "label":  str(d.get("label", "unknown")),
                "box":    [round(v, 1) for v in box],
                "center": [round(cx, 1), round(cy, 1)],
                "score":  round(float(d.get("score", 1.0)), 4),
            })
        except Exception:
            continue
    return results


# ── Grounding DINO detection ──────────────────────────────────────────────────

def _detect_gdino(frame_rgb: np.ndarray, text_prompt: str,
                  box_threshold: float = 0.3,
                  text_threshold: float = 0.25) -> list[dict]:
    import torch
    from PIL import Image

    processor, model = _det_processor, _det_model
    device = next(model.parameters()).device
    image = Image.fromarray(frame_rgb)
    inputs = processor(images=image, text=text_prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]],
    )[0]

    detections = []
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        x1, y1, x2, y2 = box.tolist()
        detections.append({
            "label": label,
            "score": round(float(score), 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "center": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)],
        })
    return detections


def detect_objects_in_frame(frame_rgb: np.ndarray,
                             labels: Optional[list[str]] = None,
                             text_prompt: Optional[str] = None) -> list[dict]:
    """Dispatch to the loaded backend."""
    if labels is None:
        labels = DETECTION_OBJECTS
    if _det_backend == "qwen25vl":
        return _detect_qwen25vl(frame_rgb, labels)
    elif _det_backend == "gdino":
        prompt = text_prompt or (". ".join(labels) + ".")
        return _detect_gdino(frame_rgb, prompt)
    else:
        raise RuntimeError("No detector loaded; call load_detector() first.")


def extract_frames_from_video(video_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Extract specific frames from an mp4 using cv2."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    frames = {}
    frame_set = set(frame_indices)
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx in frame_set:
            frames[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if len(frames) == len(frame_set):
                break
        idx += 1
    cap.release()
    return frames


def detect_objects_for_episode(episode_idx: int, episode_length: int,
                                camera: str = "cam_high",
                                labels: Optional[list[str]] = None,
                                text_prompt: Optional[str] = None) -> list[dict]:
    """
    Sample frames from the episode video and run object detection.
    Returns list of {frame_index, detections:[...]}
    """
    if labels is None:
        labels = DETECTION_OBJECTS

    chunk = episode_idx // 1000
    video_path = (DATASET_ROOT / "videos" /
                  f"chunk-{chunk:03d}" / camera /
                  f"episode_{episode_idx:06d}.mp4")

    if not video_path.exists():
        print(f"[WARN] Video not found: {video_path}")
        return []

    sample_frames = list(range(0, episode_length, DETECTION_SAMPLE_INTERVAL))
    frames = extract_frames_from_video(video_path, sample_frames)

    results = []
    for fidx, frame_rgb in sorted(frames.items()):
        dets = detect_objects_in_frame(frame_rgb, labels=labels, text_prompt=text_prompt)
        results.append({"frame_index": fidx, "detections": dets})

    return results


# ─── Annotation Parsing ───────────────────────────────────────────────────────

def parse_episode_annotations(episode_meta: dict) -> list[dict]:
    """Extract task-level annotation segments from episode metadata."""
    segments = []
    ann_data = (episode_meta.get("annotation") or {}).get("annotation_data") or {}
    for seg in ann_data.get("data", []):
        action_en = seg.get("action_english", "").strip()
        if not action_en or action_en.lower() in ("", "unknown"):
            continue
        segments.append({
            "start_time": seg["start_time"],
            "end_time":   seg["end_time"],
            "action":     action_en,
            "action_zh":  seg.get("action", ""),
        })
    return segments


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def process_episode(episode_meta: dict, run_detection: bool = True,
                    camera: str = "cam_high",
                    labels: Optional[list[str]] = None,
                    text_prompt: Optional[str] = None) -> dict:
    ep_idx = episode_meta["episode_index"]
    chunk  = ep_idx // 1000

    parquet_path = (DATASET_ROOT / "data" /
                    f"chunk-{chunk:03d}" /
                    f"episode_{ep_idx:06d}.parquet")

    df = pd.read_parquet(parquet_path)
    T  = len(df)

    # 1. Task-level annotations
    task_annotations = parse_episode_annotations(episode_meta)

    # 2. Motion language (both arms)
    motion_right = extract_motion_language(df, arm="rightarm")
    motion_left  = extract_motion_language(df, arm="leftarm")

    # 3. Gripper trajectories (xyz only, sampled every 5 frames to save space)
    traj_right = gripper_trajectory(df, "rightarm")[::5].tolist()
    traj_left  = gripper_trajectory(df, "leftarm")[::5].tolist()

    # 4. Object detection on cam_high
    object_detections = []
    if run_detection:
        object_detections = detect_objects_for_episode(
            ep_idx, T, camera=camera, labels=labels, text_prompt=text_prompt
        )

    result = {
        "episode_index":      ep_idx,
        "length":             T,
        "fps":                FPS,
        "task_annotations":   task_annotations,
        "motion_right":       motion_right,
        "motion_left":        motion_left,
        "gripper_traj_right": traj_right,
        "gripper_traj_left":  traj_left,
        "object_detections":  object_detections,
    }
    return result


def load_episodes_meta() -> list[dict]:
    episodes = []
    with open(DATASET_ROOT / "meta" / "episodes.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(json.loads(line))
    return episodes


def main():
    parser = argparse.ArgumentParser(description="BlockSorting data preparation pipeline")
    parser.add_argument("--episodes", type=int, nargs="+", default=None,
                        help="Episode indices to process (default: all)")
    parser.add_argument("--no-detection", action="store_true",
                        help="Skip object detection (faster, motion only)")
    parser.add_argument("--detector", type=str, default="qwen25vl",
                        choices=["qwen25vl", "gdino"],
                        help="Detection backend (default: qwen25vl, offline-capable)")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--camera", type=str, default="cam_high",
                        choices=["cam_high", "cam_high_extra",
                                 "cam_left_wrist", "cam_right_wrist"])
    parser.add_argument("--labels", type=str, nargs="+", default=None,
                        help="Object labels to detect (default: block plate gripper)")
    parser.add_argument("--text-prompt", type=str, default=None,
                        help="Raw text prompt for gdino backend, e.g. 'block. plate.'")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_episodes = load_episodes_meta()
    if args.episodes is not None:
        ep_set = set(args.episodes)
        all_episodes = [e for e in all_episodes if e["episode_index"] in ep_set]

    print(f"[INFO] Processing {len(all_episodes)} episodes → {out_dir}")

    if not args.no_detection:
        load_detector(args.detector)

    for i, ep_meta in enumerate(all_episodes):
        ep_idx = ep_meta["episode_index"]
        out_path = out_dir / f"episode_{ep_idx:06d}.json"

        if out_path.exists():
            print(f"[SKIP] episode {ep_idx} already processed")
            continue

        print(f"[{i+1}/{len(all_episodes)}] episode {ep_idx} ...", flush=True)
        try:
            result = process_episode(
                ep_meta,
                run_detection=not args.no_detection,
                camera=args.camera,
                labels=args.labels,
                text_prompt=args.text_prompt,
            )
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)
            print(f"  → saved {out_path.name}")
        except Exception as e:
            print(f"  [ERROR] episode {ep_idx}: {e}", file=sys.stderr)

    print("[DONE]")


if __name__ == "__main__":
    main()
