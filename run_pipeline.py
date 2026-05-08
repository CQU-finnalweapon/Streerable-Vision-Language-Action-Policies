#!/usr/bin/env python3
"""
Unified pipeline: Molmo object discovery + SAM2 tracking + video generation.

Reads task descriptions from parquet files and tasks.jsonl, then runs the full pipeline.

Usage:
    python run_pipeline.py --video /path/to/video.mp4 --dataset-root /path/to/dataset
    python run_pipeline.py --video /path/to/video.mp4 --task "Pick up the block"
"""

import argparse
import json
import re
import sys
import types
import importlib
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image
from transformers import AutoTokenizer, GenerationConfig, GenerationMixin

MOLMO_MODEL_PATH = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models/Molmo-7B-D-0924")


def import_local_package(package_name: str, package_dir: Path):
    pkg = sys.modules.get(package_name)
    if pkg is None:
        pkg = types.ModuleType(package_name)
        pkg.__path__ = [str(package_dir)]
        sys.modules[package_name] = pkg
    return pkg


def get_first_frame(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read first frame from {video_path}")
    return frame


def load_tasks_from_dataset(video_path: str, dataset_root: str) -> str:
    """
    Load task descriptions from parquet file and tasks.jsonl.

    Args:
        video_path: Path to video file (e.g., .../chunk-001/cam_high/episode_001000.mp4)
        dataset_root: Root directory of dataset

    Returns:
        Combined task description string
    """
    video_path = Path(video_path)
    dataset_root = Path(dataset_root)

    # Extract episode info from video path
    # e.g., chunk-001/cam_high/episode_001000.mp4 -> chunk-001, episode_001000
    episode_stem = video_path.stem  # episode_001000
    chunk_dir = video_path.parent.parent.name  # chunk-001

    # Find parquet file
    parquet_path = dataset_root / "data" / chunk_dir / f"{episode_stem}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    # Load tasks.jsonl
    tasks_jsonl = dataset_root / "meta" / "tasks.jsonl"
    if not tasks_jsonl.exists():
        raise FileNotFoundError(f"tasks.jsonl not found: {tasks_jsonl}")

    task_map: Dict[int, str] = {}
    with open(tasks_jsonl) as f:
        for line in f:
            t = json.loads(line)
            task_map[t["task_index"]] = t["task"]

    # Read unique task_indices from parquet, in order of first appearance
    df = pd.read_parquet(parquet_path, columns=["task_index"])
    seen = set()
    ordered_indices = []
    for idx in df["task_index"]:
        if idx not in seen:
            seen.add(idx)
            ordered_indices.append(int(idx))

    # Build task description from unique tasks (deduplicated by text)
    seen_tasks = set()
    task_parts = []
    for idx in ordered_indices:
        task_text = task_map.get(idx, "")
        if task_text and task_text != "unknown" and task_text not in seen_tasks:
            seen_tasks.add(task_text)
            task_parts.append(task_text)

    if not task_parts:
        raise ValueError(f"No valid tasks found in {parquet_path}")

    return ". ".join(task_parts)


def move_inputs_to_device(inputs, device, model):
    moved = {}
    model_dtype = next(model.parameters()).dtype
    for key, value in inputs.items():
        if torch.is_tensor(value):
            value = value.unsqueeze(0).to(device)
            if key == "images" and torch.is_floating_point(value):
                value = value.to(model_dtype)
            moved[key] = value
        else:
            moved[key] = value
    return moved


class MolmoRunner:
    def __init__(self, device: torch.device):
        self.device = device
        import_local_package("molmo_local_pkg", MOLMO_MODEL_PATH)
        preprocessing = importlib.import_module("molmo_local_pkg.preprocessing_molmo")
        image_preprocessing = importlib.import_module("molmo_local_pkg.image_preprocessing_molmo")
        config_module = importlib.import_module("molmo_local_pkg.config_molmo")
        modeling_module = importlib.import_module("molmo_local_pkg.modeling_molmo")

        self.image_processor = image_preprocessing.MolmoImageProcessor.from_pretrained(
            str(MOLMO_MODEL_PATH), local_files_only=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MOLMO_MODEL_PATH), local_files_only=True, trust_remote_code=False
        )
        self.processor = preprocessing.MolmoProcessor(
            image_processor=self.image_processor, tokenizer=self.tokenizer
        )
        config = config_module.MolmoConfig.from_pretrained(str(MOLMO_MODEL_PATH), local_files_only=True)
        config.eos_token_id = self.tokenizer.eos_token_id
        config.pad_token_id = self.tokenizer.pad_token_id

        if not hasattr(modeling_module.MolmoForCausalLM, "all_tied_weights_keys"):
            tied_keys = getattr(modeling_module.MolmoForCausalLM, "_tied_weights_keys", None) or []
            modeling_module.MolmoForCausalLM.all_tied_weights_keys = {k: k for k in tied_keys}

        if not issubclass(modeling_module.MolmoForCausalLM, GenerationMixin):
            modeling_module.MolmoForCausalLM.__bases__ = (
                modeling_module.MolmoForCausalLM.__bases__[0],
                GenerationMixin,
            )

        model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.model = modeling_module.MolmoForCausalLM.from_pretrained(
            str(MOLMO_MODEL_PATH),
            config=config,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=model_dtype,
        )
        self.model.to(device)
        self.model.eval()

    def generate_text(self, frame_bgr: np.ndarray, prompt: str, max_new_tokens: int = 200) -> str:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        inputs = self.processor.process(images=[pil_img], text=prompt)
        inputs = move_inputs_to_device(inputs, self.device, self.model)

        with torch.inference_mode():
            output = self.model.generate_from_batch(
                inputs,
                GenerationConfig(
                    max_new_tokens=max_new_tokens,
                    stop_strings="<|endoftext|>",
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    do_sample=False,
                ),
                tokenizer=self.tokenizer,
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

    def discover_objects(self, frame_bgr: np.ndarray, task_description: str) -> Tuple[List[str], str]:
        # Extract object names explicitly mentioned in the task
        task_objects = re.findall(r'\bthe\s+([a-z][a-z\s]+?)(?:\s+(?:on|in|inside|with|from|to|into|onto)\b)', task_description.lower())
        task_objects = [o.strip() for o in task_objects if len(o.strip()) > 2]
        task_obj_hint = ""
        if task_objects:
            task_obj_hint = f"Key objects from the task: {', '.join(set(task_objects))}. "

        prompt = (
            f"Task: {task_description}\n"
            f"{task_obj_hint}"
            f"What objects ON THE TABLE OR IN THE WORKSPACE are relevant to this task? "
            f"Focus especially on the objects mentioned in the task description above. "
            f"IMPORTANT: Ignore the robot arm, gripper, and any robotic equipment. Only list manipulable objects on the table. "
            f"If there are multiple instances of the same object type, list EACH ONE separately with its position (e.g., 'left', 'right', 'center'). "
            f"List ONLY the objects, one per line, with color or descriptive prefix. "
            f"Do not include any explanation. "
            f"Format: 'color/type object' or 'color/type object (position)' "
            f"(e.g., 'red block', 'blue plate (left)', 'canned tea', 'glass cup (right)')."
        )
        response = self.generate_text(frame_bgr, prompt, max_new_tokens=400)

        objects = []
        object_counts = {}
        base_name_counts = {}  # 限制同一基础名称（去掉位置信息）的最大数量
        for line in response.split("\n"):
            line = line.strip().lower()
            line = re.sub(r"^.*?assistant:\s*", "", line)
            line = line.lstrip("0123456789.-) ")
            if not line or line.startswith("task:") or line.startswith("user") or line.startswith("key objects"):
                continue
            if len(line) > 64:
                continue
            line = re.sub(r"[^a-z0-9 ()_-]", "", line).strip()
            words = [w for w in line.split() if w not in ('(', ')')]
            if len(words) > 6:
                continue
            if line:
                # Extract base name (strip position suffix like "(left)", "(right)", "(center)")
                base_line = re.sub(r'\s*\([^)]+\)\s*$', '', line).strip()
                if base_line not in object_counts:
                    object_counts[base_line] = 0
                # Limit: same base name can appear at most 3 times
                if object_counts[base_line] >= 3:
                    continue
                object_counts[base_line] += 1
                if object_counts[base_line] == 1:
                    objects.append(line)
                else:
                    objects.append(f"{line} #{object_counts[base_line]}")
        return objects, response

    def localize_objects(self, frame_bgr: np.ndarray, object_names: List[str]) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, str]]:
        h, w = frame_bgr.shape[:2]
        points = {}
        raw_outputs = {}

        # Group by base name to handle multiple instances together
        base_name_groups: Dict[str, List[str]] = {}
        for obj_name in object_names:
            base_name = re.sub(r'\s*#\d+$', '', obj_name)
            base_name = re.sub(r'\s*\([^)]*\)$', '', base_name).strip()
            if base_name not in base_name_groups:
                base_name_groups[base_name] = []
            base_name_groups[base_name].append(obj_name)

        for base_name, obj_list in base_name_groups.items():
            if len(obj_list) == 1:
                prompt = f"Point to the exact visual center of the {base_name} object. The point must be directly on the object itself, not on the table or background. Be precise."
            else:
                prompt = f"Point to the exact visual center of each {base_name} object. Each point must be directly on the object itself, not on the table or background. Provide coordinates for each one. Be precise."

            response = self.generate_text(frame_bgr, prompt)

            matches = re.findall(r'x="([\d.]+)".*?y="([\d.]+)"', response)
            if not matches:
                matches = re.findall(r'x=([\d.]+)\s+y=([\d.]+)', response)
            if not matches:
                x_matches = re.findall(r'x\d+="([\d.]+)"', response)
                y_matches = re.findall(r'y\d+="([\d.]+)"', response)
                if x_matches and y_matches and len(x_matches) == len(y_matches):
                    matches = list(zip(x_matches, y_matches))

            for idx, obj_name in enumerate(obj_list):
                raw_outputs[obj_name] = response
                if idx < len(matches):
                    xp, yp = float(matches[idx][0]), float(matches[idx][1])
                    points[obj_name] = (xp / 100.0 * w, yp / 100.0 * h)

        return points, raw_outputs


BACKGROUND_KEYWORDS = {
    "table", "floor", "ceiling", "wall", "walls", "window", "windows",
    "sky", "tree", "trees", "road", "car", "cars", "door", "doors",
    "chair", "chairs", "shelf", "shelves", "cabinet", "background",
    "mat", "robot", "arm", "gripper", "shoe", "shoes", "light", "lights",
    "desk", "monitor", "screen", "curtain", "curtains", "pipe", "pipes",
}

COLOR_ONLY_WORDS = {
    "red", "blue", "green", "yellow", "white", "black", "gray", "grey",
    "brown", "orange", "pink", "purple", "beige", "silver", "gold",
    "dark", "light", "transparent", "clear",
}


def filter_background(objects: List[str]) -> List[str]:
    filtered = []
    for obj in objects:
        tokens = set(obj.split())
        if tokens & BACKGROUND_KEYWORDS:
            continue
        if "(background)" in obj:
            continue
        if tokens and tokens <= COLOR_ONLY_WORDS:
            continue
        filtered.append(obj)
    return filtered


def deduplicate_seed_points(seed_points: Dict[str, Tuple[float, float]], min_distance: float = 15.0) -> Dict[str, Tuple[float, float]]:
    if not seed_points:
        return seed_points

    deduped = {}
    for obj_name, (x, y) in seed_points.items():
        base_name = re.sub(r'\s*#\d+$', '', obj_name)
        is_duplicate = False
        for existing_name, (ex, ey) in deduped.items():
            existing_base = re.sub(r'\s*#\d+$', '', existing_name)
            if base_name == existing_base and ('#' in obj_name or '#' in existing_name):
                continue
            distance = ((x - ex) ** 2 + (y - ey) ** 2) ** 0.5
            if distance < min_distance:
                is_duplicate = True
                break
        if not is_duplicate:
            deduped[obj_name] = (x, y)
    return deduped


def run_sam2_tracking(video_path: str, seed_points: Dict[str, Tuple[float, float]], sample_step: int = 5, max_frames: int = 200):
    """Run SAM2 video tracking."""
    from sam2.build_sam import build_sam2_video_predictor
    import tempfile
    from tqdm import tqdm

    SAM2_MODEL_PATH = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models/sam2-hiera-large")
    predictor = build_sam2_video_predictor(
        config_file="configs/sam2.1/sam2.1_hiera_l.yaml",
        ckpt_path=str(SAM2_MODEL_PATH / "sam2.1_hiera_large_official.pt"),
    )

    cap = cv2.VideoCapture(video_path)
    frame_ids = []
    frames_bgr = []
    fid = 0
    while len(frames_bgr) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if fid % sample_step == 0:
            frame_ids.append(fid)
            frames_bgr.append(frame.copy())
        fid += 1
    cap.release()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)
        for i, (fid, frame) in enumerate(zip(frame_ids, frames_bgr)):
            cv2.imwrite(str(tmp_dir / f"{i:05d}.jpg"), frame)

        obj_names = list(seed_points.keys())
        tracks = {name: [] for name in obj_names}
        frame_masks: Dict[int, Dict[str, np.ndarray]] = {}

        with torch.inference_mode():
            inference_state = predictor.init_state(video_path=str(tmp_dir))
            for obj_idx, obj_name in enumerate(obj_names):
                cx, cy = seed_points[obj_name]
                point = np.array([[cx, cy]], dtype=np.float32)
                label = np.array([1], dtype=np.int32)
                predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=0,
                    obj_id=obj_idx,
                    points=point,
                    labels=label,
                )

            for frame_idx, obj_ids, masks in tqdm(predictor.propagate_in_video(inference_state), total=len(frames_bgr), desc="SAM2 tracking"):
                fid = frame_ids[frame_idx]
                frame_masks[frame_idx] = {}
                for obj_id, mask in zip(obj_ids, masks):
                    obj_name = obj_names[obj_id]
                    m = mask[0].detach().cpu().numpy() > 0.0
                    frame_masks[frame_idx][obj_name] = m
                    if m.sum() > 0:
                        ys, xs = np.where(m)
                        tracks[obj_name].append({
                            "frame": int(fid),
                            "cx": float(xs.mean()),
                            "cy": float(ys.mean()),
                            "area": int(m.sum()),
                        })

    return tracks, frame_ids, frames_bgr, frame_masks


def save_preview_video(frames_bgr, frame_ids, frame_masks, tracks, out_path: Path, fps: int = 10):
    colors = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
        (255, 0, 255), (0, 165, 255), (255, 255, 0), (128, 0, 255),
    ]
    obj_names = list(tracks.keys())
    obj_color = {name: colors[i % len(colors)] for i, name in enumerate(obj_names)}

    if not frames_bgr:
        return

    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    for frame_idx, (fid, frame) in enumerate(zip(frame_ids, frames_bgr)):
        vis = frame.copy()
        overlay = vis.copy()

        masks_this_frame = frame_masks.get(frame_idx, {})
        for obj_name, m in masks_this_frame.items():
            color = obj_color[obj_name]
            overlay[m] = (overlay[m] * 0.5 + np.array(color, dtype=np.float32) * 0.5).astype(np.uint8)

        vis = overlay

        for obj_name in obj_names:
            color = obj_color[obj_name]
            for track_point in tracks[obj_name]:
                if track_point["frame"] == fid:
                    cx, cy = int(track_point["cx"]), int(track_point["cy"])
                    cv2.circle(vis, (cx, cy), 6, color, -1)
                    cv2.circle(vis, (cx, cy), 6, (255, 255, 255), 1)
                    cv2.putText(vis, obj_name, (cx + 8, cy - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(vis, obj_name, (cx + 8, cy - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        writer.write(vis)

    writer.release()


def visualize_seed_points(video_path: str, seed_points: Dict, output_path: str):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return

    colors = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
        (255, 0, 255), (0, 165, 255), (255, 255, 0), (128, 0, 255),
    ]
    vis = frame.copy()
    for i, (obj_name, coords) in enumerate(seed_points.items()):
        cx, cy = int(coords[0]), int(coords[1])
        color = colors[i % len(colors)]
        cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 20, 2)
        cv2.circle(vis, (cx, cy), 8, color, 2)
        cv2.putText(vis, obj_name, (cx + 12, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.imwrite(output_path, vis)


def main():
    parser = argparse.ArgumentParser(description="Unified Molmo + SAM2 pipeline")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--dataset-root", default=None, help="Dataset root directory (for auto task loading)")
    parser.add_argument("--task", default=None, help="Manual task description (overrides auto loading)")
    parser.add_argument("--sample-step", type=int, default=5, help="Frame sampling step for SAM2")
    parser.add_argument("--max-frames", type=int, default=200, help="Max frames to process")
    parser.add_argument("--output-dir", default="viz_output", help="Output directory")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    args = parser.parse_args()

    # Determine task description
    if args.task:
        task_description = args.task
        print(f"Using manual task: {task_description}")
    elif args.dataset_root:
        task_description = load_tasks_from_dataset(args.video, args.dataset_root)
        print(f"Loaded task from dataset: {task_description}")
    else:
        raise ValueError("Must provide either --task or --dataset-root")

    # Setup output paths
    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_json = output_dir / f"{video_path.stem}_result.json"
    output_viz = output_dir / f"{video_path.stem}_molmo_viz.png"
    output_video = output_dir / f"{video_path.stem}_tracking.mp4"

    # Run Molmo
    print("\n=== Stage 1: Molmo Object Discovery ===")
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    frame0 = get_first_frame(args.video)
    
    molmo = MolmoRunner(device)
    discovered_objects, discovery_response = molmo.discover_objects(frame0, task_description)
    print(f"Discovered {len(discovered_objects)} objects: {discovered_objects}")
    
    filtered_objects = filter_background(discovered_objects)
    print(f"After filtering: {len(filtered_objects)} objects")
    
    seed_points, localization_responses = molmo.localize_objects(frame0, filtered_objects)
    print(f"Localized {len(seed_points)} objects")
    
    seed_points = deduplicate_seed_points(seed_points, min_distance=15.0)
    print(f"After deduplication: {len(seed_points)} objects")
    
    visualize_seed_points(args.video, seed_points, str(output_viz))
    print(f"Saved Molmo visualization to {output_viz}")

    if not seed_points:
        print("No objects to track. Exiting.")
        return

    # Run SAM2
    print("\n=== Stage 2: SAM2 Video Tracking ===")
    tracks, frame_ids, frames_bgr, frame_masks = run_sam2_tracking(
        args.video, seed_points, 
        sample_step=args.sample_step, 
        max_frames=args.max_frames
    )
    
    total_detections = sum(len(v) for v in tracks.values())
    print(f"Tracked {total_detections} detections across {len(tracks)} objects")

    # Save results
    result = {
        "video": args.video,
        "task_description": task_description,
        "frame_index": 0,
        "frame_size": [int(frame0.shape[1]), int(frame0.shape[0])],
        "sample_step": args.sample_step,
        "max_frames": args.max_frames,
        "discovered_objects": discovered_objects,
        "filtered_objects": filtered_objects,
        "seed_points": {k: [float(v[0]), float(v[1])] for k, v in seed_points.items()},
        "tracks": tracks,
        "objects": list(seed_points.keys()),
        "raw_molmo": {
            "discovery": discovery_response,
            "localization": localization_responses,
        },
    }
    
    with open(output_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved results to {output_json}")

    # Generate preview video
    print("\n=== Stage 3: Generating Preview Video ===")
    save_preview_video(frames_bgr, frame_ids, frame_masks, tracks, output_video, fps=10)
    print(f"Saved preview video to {output_video}")
    
    print("\n=== Pipeline Complete ===")
    print(f"Results: {output_json}")
    print(f"Molmo viz: {output_viz}")
    print(f"Tracking video: {output_video}")


if __name__ == "__main__":
    main()
