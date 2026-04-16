"""
Subtask Decomposition Pipeline
================================
End-to-end: raw dataset → motion + object detection → VLM subtask decomposition.

  subtasks = VLM(prompt_with_motion + objects + instruction)

Usage:
  python subtask_decompose.py [--episodes 0 1 2] [--dry-run] [--no-detection]
"""

import os, re, sys, json, ast, argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_ROOT = Path("/mnt/vepfs01/output/klayzhou/datasets/20260330_BlockSorting_UDAS")
OUTPUT_DIR   = Path("/mnt/vepfs01/output/klayzhou/data_preparation/output_subtasks")
HF_CACHE     = "/mnt/vepfs01/output/cache/huggingface/hub"
QWEN25VL_ID  = "Qwen/Qwen3-VL-4B-Instruct"

FPS                      = 30
DETECTION_OBJECTS        = ["block", "plate", "gripper"]
DETECTION_SAMPLE_INTERVAL = 30   # sample every N frames
GRIPPER_OPEN_THRESH      = 0.07
GRIPPER_CLOSE_THRESH     = 0.04
MOVE_THRESH              = 0.005

# ─── Prompt Template ──────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """\
I am trying to break robot demonstration trajectories into a list of subtasks. For example:
- If the task is "put the mushroom in the pot," the subtasks might be "reach for the mushroom, grasp the mushroom, lift the mushroom, move the mushroom above the pot, and release the mushroom into the pot."
- If the task is "wipe the table with the cloth," the subtasks might be "move to the cloth, slide the cloth to the left along the table, slide the cloth to the right along the table, slide the cloth to the left along the table, release the cloth."
- If the task is "open the cabinet door," the subtasks might be "move to the cabinet door handle, grasp the handle, pull the door open, swing the arm to the left to open the door, reposition arm to right of door, push cabinet door fully open to the left."
- If the task is "pour the cup into the bowl," the subtasks might be "move to the cup, grasp the cup, move above the bowl, rotate to pour the cup."

I will provide you with a list of motions (e.g., "move left," "rotate up," "close gripper") and their corresponding timestamps. I have removed consecutive duplicate language motions. I want you to come up with a list of subtasks and then group all the timestamps into those categories. Make sure the subtasks are specific and specify the name of the object that is likely being interacted with. Please reason about the subtask steps first, then give the final answer as a Python dictionary mapping from the subtasks as strings to a list of timestamps corresponding to that task.
Additionally, make sure that subtasks are in order: Later subtasks should only contain timestamps after the ones in earlier ones. The only code should be this dictionary. All timestamps should be mapped to subtasks.

The task is described with the following instruction: "{instruction}"

Additionally, an object detector found the following non-comprehensive list of {num_objects} items: {object_list}.

The motions are as follows:
{motion_steps}
"""

# ─── Motion Extraction ────────────────────────────────────────────────────────

# Direction label from dominant-axis delta
def _direction_label(delta: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(delta)))
    return [
        "move_forward" if delta[0] > 0 else "move_backward",
        "move_left"    if delta[1] > 0 else "move_right",
        "move_up"      if delta[2] > 0 else "move_down",
    ][axis]


def extract_motion_language(df: pd.DataFrame, arm: str = "rightarm",
                             direction_window: int = 15,
                             direction_change_thresh: float = 0.6) -> list[dict]:
    """
    Segment arm motion into fine-grained primitives.

    Split points are triggered by:
      1. move ↔ still transitions (speed threshold)
      2. gripper open/close events
      3. direction changes: cosine similarity between consecutive local-window
         displacement vectors drops below direction_change_thresh
    """
    from scipy.ndimage import uniform_filter1d

    cart    = np.array(df[f"{arm}_state_cart_pos"].tolist())
    gripper = np.array(df[f"{arm}_gripper_state_pos"].tolist()).flatten()
    xyz     = cart[:, :3]
    T       = len(df)

    # ── speed & move/still state ──────────────────────────────────────────────
    vel          = np.diff(xyz, axis=0) * FPS          # (T-1, 3)
    speed        = np.linalg.norm(vel, axis=1)          # (T-1,)
    smooth_speed = uniform_filter1d(speed, size=5)
    is_moving    = smooth_speed > MOVE_THRESH           # (T-1,)

    # ── gripper events ────────────────────────────────────────────────────────
    gripper_events = []
    prev_g = "open" if gripper[0] > GRIPPER_OPEN_THRESH else "closed"
    for t in range(1, T):
        cur_g = ("open"   if gripper[t] > GRIPPER_OPEN_THRESH  else
                 "closed" if gripper[t] < GRIPPER_CLOSE_THRESH else prev_g)
        if cur_g != prev_g:
            gripper_events.append({"frame": t, "event": f"{prev_g}→{cur_g}"})
            prev_g = cur_g
    gripper_cut_frames = {e["frame"] for e in gripper_events}

    # ── local direction vector per frame (sliding window) ────────────────────
    # displacement over [t, t+window] smoothed to reduce noise
    half = direction_window // 2
    local_dir = np.zeros((T, 3))
    for t in range(T):
        lo = max(0, t - half)
        hi = min(T - 1, t + half)
        local_dir[t] = xyz[hi] - xyz[lo]

    # ── collect all split points ──────────────────────────────────────────────
    split_frames = set()

    prev_moving = is_moving[0]
    prev_dir    = local_dir[0]

    for i in range(1, T - 1):
        cur_moving = is_moving[min(i, len(is_moving) - 1)]

        # 1. move ↔ still
        if cur_moving != prev_moving:
            split_frames.add(i)
            prev_moving = cur_moving
            prev_dir    = local_dir[i]
            continue

        # 2. gripper event
        if i in gripper_cut_frames:
            split_frames.add(i)
            prev_dir = local_dir[i]
            continue

        # 3. direction change (only while moving)
        if cur_moving:
            cur_dir = local_dir[i]
            norm_prev = np.linalg.norm(prev_dir)
            norm_cur  = np.linalg.norm(cur_dir)
            if norm_prev > 1e-6 and norm_cur > 1e-6:
                cos_sim = np.dot(prev_dir, cur_dir) / (norm_prev * norm_cur)
                if cos_sim < direction_change_thresh:
                    split_frames.add(i)
                    prev_dir = cur_dir

    # ── build segments from split points ─────────────────────────────────────
    boundaries = sorted([0] + list(split_frames) + [T])
    segments   = []
    for k in range(len(boundaries) - 1):
        start, end = boundaries[k], boundaries[k + 1]
        if end <= start:
            continue
        mid_moving = bool(np.mean(is_moving[start:min(end, len(is_moving))]) > 0.5)
        if mid_moving:
            delta  = xyz[min(end, T-1)] - xyz[start]
            motion = _direction_label(delta) if np.linalg.norm(delta) > 1e-6 else "move"
        else:
            motion = "still"
        ge = [e for e in gripper_events if start <= e["frame"] < end]
        segments.append({"start_frame": int(start), "end_frame": int(end),
                          "motion": motion, "gripper_events": ge})

    # ── merge tiny segments (< MIN_SEG_FRAMES) into neighbours ───────────────
    MIN_SEG_FRAMES = 5
    merged = []
    for seg in segments:
        if merged and (seg["end_frame"] - seg["start_frame"]) < MIN_SEG_FRAMES:
            # absorb into previous
            prev = merged[-1]
            prev["end_frame"] = seg["end_frame"]
            prev["gripper_events"].extend(seg["gripper_events"])
        else:
            merged.append(seg)

    return merged


def format_motion_steps(motion_segments: list[dict], max_steps: int = 60) -> str:
    """
    Flatten segments + gripper events → deduplicated numbered steps.
    Gripper events are always kept; motion steps are downsampled if too many.
    """
    # Collect gripper events (always keep these — they mark key actions)
    gripper_steps = []
    for seg in motion_segments:
        for ge in seg.get("gripper_events", []):
            target = ge["event"].split("→")[-1]
            action = "close gripper" if target == "closed" else "open gripper"
            gripper_steps.append({"frame": ge["frame"], "motion": ge["event"], "desc": action})

    gripper_frames = {s["frame"] for s in gripper_steps}

    # Collect motion steps, dedup consecutive same direction
    motion_steps = []
    prev_motion = None
    for seg in sorted(motion_segments, key=lambda s: s["start_frame"]):
        m = seg["motion"]
        if m != prev_motion:
            motion_steps.append({"frame": seg["start_frame"], "motion": m,
                                  "desc": m.replace("_", " ")})
            prev_motion = m

    # Downsample motion steps if still too many (keep evenly spaced)
    budget = max_steps - len(gripper_steps)
    if len(motion_steps) > budget > 0:
        indices = [round(i * (len(motion_steps) - 1) / (budget - 1))
                   for i in range(budget)]
        motion_steps = [motion_steps[i] for i in sorted(set(indices))]

    # Merge and sort
    all_steps = motion_steps + gripper_steps
    all_steps.sort(key=lambda x: x["frame"])

    # Final dedup of consecutive identical motions after merge
    deduped, prev = [], None
    for s in all_steps:
        if s["motion"] != prev:
            deduped.append(s)
            prev = s["motion"]

    return "\n".join(f"{i}: {s['desc']} (timestamp: {s['frame']})"
                     for i, s in enumerate(deduped, 1))


# ─── Object Detection ─────────────────────────────────────────────────────────

_det_model = _det_processor = None


def _hf_model_path(model_id: str) -> str:
    slug    = "models--" + model_id.replace("/", "--")
    snap_dir = Path(HF_CACHE) / slug / "snapshots"
    if snap_dir.exists():
        snaps = sorted(snap_dir.iterdir())
        if snaps:
            return str(snaps[-1])
    return model_id


def load_detector():
    global _det_model, _det_processor
    if _det_model is not None:
        return
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    path = _hf_model_path(QWEN25VL_ID)
    print(f"[INFO] Loading detector (Qwen3-VL) from {path} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _det_processor = AutoProcessor.from_pretrained(path)
    _det_model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.float16, device_map=device)
    _det_model.eval()
    print(f"[INFO] Detector loaded on {device}")


_DETECT_PROMPT = (
    "Detect all visible objects from this list: {labels}. "
    "For each found, output a JSON array with fields: "
    "\"label\" (string), \"box\" ([x1,y1,x2,y2] pixels), \"center\" ([cx,cy] pixels). "
    "Output ONLY valid JSON, no explanation."
)


def detect_frame(frame_rgb: np.ndarray, labels: list[str]) -> list[dict]:
    import torch, re
    from PIL import Image
    image  = Image.fromarray(frame_rgb)
    prompt = _DETECT_PROMPT.format(labels=", ".join(labels))
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": prompt},
    ]}]
    text   = _det_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _det_processor(text=[text], images=[image], return_tensors="pt")
    device = next(_det_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = _det_model.generate(**inputs, max_new_tokens=512, do_sample=False)
    out = out[:, inputs["input_ids"].shape[1]:]
    response = _det_processor.batch_decode(out, skip_special_tokens=True)[0]
    try:
        m = re.search(r'\[.*\]', response, re.DOTALL)
        dets = json.loads(m.group() if m else response)
    except Exception:
        return []
    results = []
    for d in dets:
        try:
            box = [float(v) for v in d["box"]]
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            results.append({"label": str(d.get("label","?")),
                            "box": [round(v,1) for v in box],
                            "center": [round(cx,1), round(cy,1)],
                            "score": round(float(d.get("score",1.0)),4)})
        except Exception:
            continue
    return results


def detect_objects_for_episode(ep_idx: int, ep_length: int,
                                camera: str = "cam_high") -> list[dict]:
    import cv2
    chunk      = ep_idx // 1000
    video_path = (DATASET_ROOT / "videos" / f"chunk-{chunk:03d}" / camera /
                  f"episode_{ep_idx:06d}.mp4")
    if not video_path.exists():
        print(f"[WARN] Video not found: {video_path}")
        return []

    sample_frames = set(range(0, ep_length, DETECTION_SAMPLE_INTERVAL))
    cap    = cv2.VideoCapture(str(video_path))
    frames = {}
    idx    = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx in sample_frames:
            frames[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        idx += 1
    cap.release()

    results = []
    for fidx, frame_rgb in sorted(frames.items()):
        dets = detect_frame(frame_rgb, DETECTION_OBJECTS)
        results.append({"frame_index": fidx, "detections": dets})
    return results


def extract_unique_objects(object_detections: list[dict]) -> list[str]:
    seen = set()
    for fd in object_detections:
        for d in fd.get("detections", []):
            label = d.get("label","").strip().lower()
            if label:
                seen.add(label)
    return sorted(seen)


# ─── VLM for Subtask Decomposition ───────────────────────────────────────────

_vlm_model = _vlm_processor = None


def load_vlm():
    global _vlm_model, _vlm_processor
    # Reuse detector model if already loaded (same Qwen3-VL)
    if _det_model is not None:
        _vlm_model     = _det_model
        _vlm_processor = _det_processor
        return
    if _vlm_model is not None:
        return
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    path   = _hf_model_path(QWEN25VL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading VLM from {path} ...")
    _vlm_processor = AutoProcessor.from_pretrained(path)
    _vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.float16, device_map=device)
    _vlm_model.eval()
    print(f"[INFO] VLM loaded on {device}")


def call_vlm(prompt: str, max_new_tokens: int = 8192) -> str:
    import torch
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text   = _vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _vlm_processor(text=[text], return_tensors="pt")
    device = next(_vlm_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = _vlm_model.generate(**inputs, max_new_tokens=max_new_tokens,
                                   do_sample=False, temperature=None, top_p=None)
    out = out[:, inputs["input_ids"].shape[1]:]
    return _vlm_processor.batch_decode(out, skip_special_tokens=True)[0]


def parse_subtask_dict(response: str) -> Optional[dict]:
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', response, re.DOTALL))):
        try:
            r = ast.literal_eval(m.group())
            if isinstance(r, dict):
                return r
        except Exception:
            continue
    try:
        return ast.literal_eval(response.strip())
    except Exception:
        return None


# ─── Annotation Parsing ───────────────────────────────────────────────────────

def parse_instruction(episode_meta: dict) -> str:
    ann = (episode_meta.get("annotation") or {}).get("annotation_data") or {}
    for seg in ann.get("data", []):
        action = seg.get("action_english", "").strip()
        if action and action.lower() != "unknown":
            return action
    # fallback: tasks field
    tasks = episode_meta.get("tasks", [])
    if tasks:
        return tasks[0] if isinstance(tasks[0], str) else str(tasks[0])
    return "perform the robot task"


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def process_episode(ep_meta: dict, run_detection: bool = True,
                    dry_run: bool = False) -> dict:
    ep_idx = ep_meta["episode_index"]
    chunk  = ep_idx // 1000
    parquet_path = (DATASET_ROOT / "data" / f"chunk-{chunk:03d}" /
                    f"episode_{ep_idx:06d}.parquet")

    df          = pd.read_parquet(parquet_path)
    T           = len(df)
    instruction = parse_instruction(ep_meta)

    # Motion
    motion_segs  = extract_motion_language(df, arm="rightarm")
    motion_steps = format_motion_steps(motion_segs)

    # Object detection
    object_detections = []
    if run_detection:
        object_detections = detect_objects_for_episode(ep_idx, T)
    objects = extract_unique_objects(object_detections)
    if not objects:
        objects = ["unknown objects"]

    # Build prompt
    prompt = PROMPT_TEMPLATE.format(
        instruction=instruction,
        num_objects=len(objects),
        object_list=", ".join(objects),
        motion_steps=motion_steps,
    )

    if dry_run:
        print(f"\n{'='*60}\nEpisode {ep_idx} | {instruction}\n{'='*60}")
        print(prompt)
        return {}

    # VLM call
    raw_response = call_vlm(prompt)
    subtasks     = parse_subtask_dict(raw_response)

    return {
        "episode_index":      ep_idx,
        "length":             T,
        "instruction":        instruction,
        "objects_detected":   objects,
        "object_detections":  object_detections,
        "motion_segments":    motion_segs,
        "subtasks":           subtasks,
        "vlm_raw_response":   raw_response,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes",     type=int, nargs="+", default=None)
    parser.add_argument("--output-dir",   type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--no-detection", action="store_true")
    parser.add_argument("--dry-run",      action="store_true",
                        help="Print prompt only, skip VLM call")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_episodes = load_episodes_meta()
    if args.episodes is not None:
        ep_set       = set(args.episodes)
        all_episodes = [e for e in all_episodes if e["episode_index"] in ep_set]

    print(f"[INFO] {len(all_episodes)} episodes → {out_dir}")

    run_detection = not args.no_detection
    if not args.dry_run:
        if run_detection:
            load_detector()
        load_vlm()

    for i, ep_meta in enumerate(all_episodes):
        ep_idx   = ep_meta["episode_index"]
        out_path = out_dir / f"episode_{ep_idx:06d}.json"
        if out_path.exists() and not args.dry_run:
            print(f"[SKIP] episode {ep_idx}")
            continue

        print(f"[{i+1}/{len(all_episodes)}] episode {ep_idx} ...", flush=True)
        try:
            result = process_episode(ep_meta, run_detection=run_detection,
                                     dry_run=args.dry_run)
            if not args.dry_run:
                with open(out_path, "w") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                keys = list(result["subtasks"].keys()) if result.get("subtasks") else []
                print(f"  → {len(keys)} subtasks: {keys}")
        except Exception as e:
            print(f"  [ERROR] episode {ep_idx}: {e}", file=sys.stderr)
            import traceback; traceback.print_exc()

    print("[DONE]")


if __name__ == "__main__":
    main()
