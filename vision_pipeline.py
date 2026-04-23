"""
Vision Pipeline: Molmo-7B + SAM2 + DETR
=========================================
Replaces HSV-based detection with model-based approach:

  1. Molmo-7B-D-0924  — predicts 2D pixel coords of objects in first frame
  2. SAM 2            — propagates object masks temporally across all frames
  3. DETR             — detects both grippers (left + right) in every frame

Output per episode:
  {
    "episode_index": int,
    "gripper_trace_2d": {
      "left":  [{"frame": int, "cx": float, "cy": float}, ...],
      "right": [{"frame": int, "cx": float, "cy": float}, ...]
    },
    "object_tracks": {
      "color_name": [{"frame": int, "cx": float, "cy": float, "mask_rle": ...}, ...]
    }
  }

Usage:
    # Single episode
    python3 vision_pipeline.py --episode 0 --gpu 0

    # Batch (multi-GPU)
    python3 vision_pipeline.py --all --gpu 0 1 2 3

    # Skip already processed
    python3 vision_pipeline.py --all --gpu 0 --skip-existing
"""

import os
import json
import argparse
import numpy as np
import cv2
import torch
from pathlib import Path
from typing import Optional
from transformers import GenerationConfig

from detr_gripper_utils import DualGripperDETR, TemporalDetectionSmoother

DATASET_ROOT  = Path("/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS")
OUTPUT_DIR    = Path("/mnt/vepfs01/output/klayzhou/data_preparation/vision_cache")
DETR_MODEL    = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models/detr_gripper/best")
MOLMO_MODEL   = "allenai/Molmo-7B-D-0924"
SAM2_MODEL    = "facebook/sam2-hiera-large"
FPS           = 30

# Confidence threshold for DETR gripper detection
DETR_CONF_THRESH = 0.5

# Colors to track (must match task description vocabulary)
TRACK_COLORS = ["red", "green", "blue", "yellow", "teal", "orange", "purple", "pink"]


# ─── Video utilities ──────────────────────────────────────────────────────────

def iter_video_frames(episode_idx: int, camera: str = "cam_high",
                       step: int = 1):
    """Yield (frame_idx, bgr_frame) for every `step` frames."""
    chunk = episode_idx // 1000
    video_path = (DATASET_ROOT / "videos" /
                  f"chunk-{chunk:03d}" / camera /
                  f"episode_{episode_idx:06d}.mp4")
    if not video_path.exists():
        return
    cap = cv2.VideoCapture(str(video_path))
    fid = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fid % step == 0:
            yield fid, frame
        fid += 1
    cap.release()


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


# ─── Step 1: Molmo-7B Object Localization ────────────────────────────────────

class MolmoLocalizer:
    """
    Uses Molmo-7B-D-0924 to predict 2D pixel coordinates of objects
    in the first frame of each trajectory.

    Molmo outputs coordinates in <point x="..." y="..."> format
    where x, y are percentages of image width/height.

    Paper's approach: Use Molmo to discover task-relevant objects,
    then localize them for SAM2 seed points.
    """

    def __init__(self, device: str = "cuda:0"):
        from transformers import AutoModelForCausalLM, AutoProcessor
        print(f"[Molmo] Loading {MOLMO_MODEL} on {device}...")
        self.processor = AutoProcessor.from_pretrained(
            MOLMO_MODEL,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MOLMO_MODEL,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
        self.model.eval()
        self.device = device
        print("[Molmo] Ready.")

    def discover_objects(self, frame_bgr: np.ndarray,
                         task_description: str) -> list[str]:
        """
        Paper's approach: Ask Molmo to identify task-relevant objects.

        Given task description, ask Molmo what objects are visible
        that are relevant to the task. Returns list of object names.
        """
        from PIL import Image
        import re

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)

        # Ask Molmo to enumerate relevant objects
        prompt = (
            f"Task: {task_description}\n"
            f"What objects in this image are relevant to this task? "
            f"List each object with its color, one per line. "
            f"Format: 'color object' (e.g., 'red toy', 'blue plate')."
        )

        inputs = self.processor.process(
            images=[pil_img],
            text=prompt
        )
        inputs = {k: v.to(self.device).unsqueeze(0) if isinstance(v, torch.Tensor)
                  else v for k, v in inputs.items()}

        with torch.inference_mode():
            output = self.model.generate_from_batch(
                inputs,
                GenerationConfig(max_new_tokens=200, stop_strings="<|endoftext|>"),
                tokenizer=self.processor.tokenizer
            )

        response = self.processor.tokenizer.decode(output[0], skip_special_tokens=True)

        # Parse object names from response
        # Expected format: lines like "red toy", "blue plate", etc.
        objects = []
        for line in response.split('\n'):
            line = line.strip().lower()
            # Match "color object" pattern
            match = re.match(r'^([a-z]+)\s+(toy|plate|object)s?$', line)
            if match:
                color, obj_type = match.groups()
                objects.append(f"{color} {obj_type}")

        return objects

    def localize(self, frame_bgr: np.ndarray,
                  object_names: list[str]) -> dict[str, tuple[float, float]]:
        """
        For each object name, ask Molmo to point to it.
        Returns {name: (cx_px, cy_px)} for found objects.
        """
        from PIL import Image
        import re

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img   = Image.fromarray(frame_rgb)
        h, w      = frame_bgr.shape[:2]

        results = {}
        for obj_name in object_names:
            prompt = f"Point to the {obj_name}."
            inputs = self.processor.process(
                images=[pil_img],
                text=prompt,
            )
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v
                      for k, v in inputs.items()}

            with torch.no_grad():
                output = self.model.generate_from_batch(
                    inputs,
                    generation_config={"max_new_tokens": 200, "stop_strings": "<|endoftext|>"},
                    tokenizer=self.processor.tokenizer,
                )

            generated = self.processor.tokenizer.decode(
                output[0], skip_special_tokens=True)

            # Parse <point x="..." y="..."> — coordinates are 0-100 percentages
            matches = re.findall(r'x="([\d.]+)".*?y="([\d.]+)"', generated)
            if not matches:
                # Try alternate format: x=N y=N
                matches = re.findall(r'x=([\d.]+)\s+y=([\d.]+)', generated)

            if matches:
                xp, yp = float(matches[0][0]), float(matches[0][1])
                cx = xp / 100.0 * w
                cy = yp / 100.0 * h
                results[obj_name] = (cx, cy)

        return results


# ─── Step 2: SAM 2 Temporal Tracking ─────────────────────────────────────────

class SAM2Tracker:
    """
    Uses SAM 2 to propagate object masks from first-frame seed points
    across all frames of the video.
    """

    def __init__(self, device: str = "cuda:0"):
        from transformers import Sam2Processor, Sam2VideoPredictor
        print(f"[SAM2] Loading {SAM2_MODEL} on {device}...")
        self.processor = Sam2Processor.from_pretrained(SAM2_MODEL)
        self.predictor = Sam2VideoPredictor.from_pretrained(
            SAM2_MODEL,
            device_map=device,
        )
        self.device = device
        print("[SAM2] Ready.")

    def track_objects(self, episode_idx: int,
                       seed_points: dict[str, tuple[float, float]],
                       camera: str = "cam_high",
                       sample_step: int = 3
                       ) -> dict[str, list[dict]]:
        """
        Track objects across video frames.

        Args:
            seed_points: {object_name: (cx, cy)} from Molmo (first frame)
            sample_step: process every Nth frame (3 = 10fps from 30fps video)

        Returns:
            {object_name: [{"frame": int, "cx": float, "cy": float}, ...]}
        """
        if not seed_points:
            return {}

        # Collect frames
        frames_bgr = []
        frame_ids  = []
        for fid, frame in iter_video_frames(episode_idx, camera, step=sample_step):
            frames_bgr.append(frame)
            frame_ids.append(fid)

        if not frames_bgr:
            return {}

        frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        from PIL import Image
        pil_frames = [Image.fromarray(f) for f in frames_rgb]

        # Prepare seed inputs for SAM2
        # SAM2 video predictor takes: list of frames + point prompts on frame 0
        obj_names  = list(seed_points.keys())
        points     = np.array([[seed_points[n][0], seed_points[n][1]]
                                for n in obj_names], dtype=np.float32)
        labels     = np.ones(len(obj_names), dtype=np.int32)  # 1 = foreground

        # Run SAM2 video prediction
        inputs = self.processor(
            images=pil_frames,
            input_points=[points.tolist()],
            input_labels=[labels.tolist()],
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v
                  for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.predictor(**inputs)

        # outputs.pred_masks: [n_frames, n_objects, H, W]
        pred_masks = outputs.pred_masks.cpu().numpy()  # (T, N, H, W)

        tracks: dict[str, list[dict]] = {n: [] for n in obj_names}

        for t_idx, fid in enumerate(frame_ids):
            if t_idx >= pred_masks.shape[0]:
                break
            for obj_idx, obj_name in enumerate(obj_names):
                if obj_idx >= pred_masks.shape[1]:
                    break
                mask = pred_masks[t_idx, obj_idx] > 0.5  # binary mask
                if mask.sum() == 0:
                    continue
                # Compute centroid from mask
                ys, xs = np.where(mask)
                cx = float(xs.mean())
                cy = float(ys.mean())
                tracks[obj_name].append({
                    "frame": fid,
                    "cx":    cx,
                    "cy":    cy,
                })

        return tracks


# ─── Step 3: DETR Gripper Detection ──────────────────────────────────────────

class DETRGripperDetector:
    """
    Uses fine-tuned DETR to detect both gripper centroids (left + right) in 2D pixel space.
    The model is trained with 2 classes: 1=left_gripper, 2=right_gripper.
    Falls back to HSV-based detection if DETR model not yet trained.
    """

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.detector = None
        self.temporal_smoother = None

        if DETR_MODEL.exists():
            print(f"[DETR] Loading fine-tuned model from {DETR_MODEL}...")
            self.detector = DualGripperDETR(model_path=DETR_MODEL, device=device)
            self.temporal_smoother = TemporalDetectionSmoother(class_names=self.detector.class_names)
            print("[DETR] Ready.")
        else:
            print("[DETR] No trained model found — using HSV fallback.")
            print(f"       Train with: python3 train_detr_gripper.py")

    def detect(self, frame_bgr: np.ndarray, use_temporal: bool = False) -> dict[str, Optional[tuple[float, float]]]:
        """
        Returns {"left": (cx, cy) or None, "right": (cx, cy) or None}
        """
        if self.detector is not None:
            return self._detect_detr(frame_bgr, use_temporal=use_temporal)
        return self._detect_hsv(frame_bgr)

    def _detect_detr(self, frame_bgr: np.ndarray, use_temporal: bool = False) -> dict[str, Optional[tuple[float, float]]]:
        detections = {"left": None, "right": None}

        prediction = self.detector.predict(frame_bgr, threshold=DETR_CONF_THRESH)
        if use_temporal and self.temporal_smoother is not None:
            prediction = self.temporal_smoother.update(prediction)

        for class_name, arm in (("left_gripper", "left"), ("right_gripper", "right")):
            best_detection = prediction["best_by_class"].get(class_name)
            if best_detection is None:
                continue
            cx, cy = best_detection["center_xy"]
            detections[arm] = (float(cx), float(cy))

        return detections

    def _detect_hsv(self, frame_bgr: np.ndarray) -> dict[str, Optional[tuple[float, float]]]:
        """
        HSV fallback: detect up to 2 largest gray blobs as left/right gripper.
        Left/right is assigned by x-coordinate (smaller x = left in image).
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,
                           np.array([0, 0, 30], dtype=np.uint8),
                           np.array([180, 60, 160], dtype=np.uint8))
        h, w = mask.shape
        roi  = np.zeros_like(mask)
        roi[h//3:, w//4:3*w//4] = mask[h//3:, w//4:3*w//4]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel)
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = {"left": None, "right": None}
        valid = [c for c in contours if cv2.contourArea(c) >= 500]
        if not valid:
            return detections

        # Sort by area descending, take top 2
        valid = sorted(valid, key=cv2.contourArea, reverse=True)[:2]
        centroids = []
        for c in valid:
            x, y, bw, bh = cv2.boundingRect(c)
            centroids.append((float(x + bw / 2), float(y + bh / 2)))

        # Assign left/right by x-coordinate
        centroids.sort(key=lambda p: p[0])
        if len(centroids) >= 1:
            detections["left"] = centroids[0]
        if len(centroids) >= 2:
            detections["right"] = centroids[1]

        return detections

    def detect_episode(self, episode_idx: int,
                        camera: str = "cam_high",
                        sample_step: int = 1
                        ) -> dict[str, list[dict]]:
        """
        Run dual-gripper detection on every frame of an episode.
        Returns {
          "left":  [{"frame": int, "cx": float, "cy": float}, ...],
          "right": [{"frame": int, "cx": float, "cy": float}, ...]
        }
        """
        results: dict[str, list[dict]] = {"left": [], "right": []}
        if self.temporal_smoother is not None:
            self.temporal_smoother.reset()

        for fid, frame in iter_video_frames(episode_idx, camera, step=sample_step):
            detections = self.detect(frame, use_temporal=True)
            for arm in ("left", "right"):
                if detections[arm] is not None:
                    results[arm].append({
                        "frame": fid,
                        "cx":    detections[arm][0],
                        "cy":    detections[arm][1],
                    })
        return results


# ─── Full Episode Pipeline ────────────────────────────────────────────────────

def process_episode(episode_idx: int,
                     molmo: MolmoLocalizer,
                     sam2: SAM2Tracker,
                     detr: DETRGripperDetector,
                     task_description: str = "Sort all toys into the plates with matching colors.",
                     camera: str = "cam_high") -> dict:
    """
    Run full vision pipeline for one episode.
    Returns structured cache dict.
    """
    print(f"  [Episode {episode_idx}] Step 1: Molmo object localization...")
    first_frame = get_video_frame(episode_idx, 0, camera=camera)
    if first_frame is None:
        raise RuntimeError(f"Cannot read first frame of episode {episode_idx}")

    # Paper's approach: Use Molmo to discover task-relevant objects
    print(f"    Discovering objects from task: '{task_description}'")
    objects_to_find = molmo.discover_objects(first_frame, task_description)
    print(f"    Molmo discovered {len(objects_to_find)} objects: {objects_to_find}")

    # If discovery returns nothing, fall back to common objects
    if not objects_to_find:
        print("    Warning: No objects discovered, using fallback list")
        objects_to_find = ["red toy", "blue toy", "green toy", "yellow toy",
                          "red plate", "blue plate", "green plate", "yellow plate"]

    seed_points = molmo.localize(first_frame, objects_to_find)
    print(f"    Localized {len(seed_points)} objects: {list(seed_points.keys())}")

    print(f"  [Episode {episode_idx}] Step 2: SAM2 temporal tracking...")
    object_tracks = sam2.track_objects(episode_idx, seed_points, camera=camera)
    print(f"    Tracked {sum(len(v) for v in object_tracks.values())} detections")

    print(f"  [Episode {episode_idx}] Step 3: DETR dual-gripper detection...")
    gripper_trace = detr.detect_episode(episode_idx, camera=camera)
    left_count  = len(gripper_trace["left"])
    right_count = len(gripper_trace["right"])
    print(f"    Left gripper: {left_count} frames, Right gripper: {right_count} frames")

    return {
        "episode_index":   episode_idx,
        "task":            task_description,
        "seed_points":     {k: list(v) for k, v in seed_points.items()},
        "object_tracks":   object_tracks,
        "gripper_trace_2d": gripper_trace,  # {"left": [...], "right": [...]}
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run Molmo+SAM2+DETR vision pipeline")
    parser.add_argument("--episode",  type=int, default=None,
                        help="Single episode index")
    parser.add_argument("--all",      action="store_true",
                        help="Process all episodes")
    parser.add_argument("--episodes", type=int, nargs="+", default=None,
                        help="Specific episode indices")
    parser.add_argument("--gpu",      type=int, nargs="+", default=[0],
                        help="GPU device(s) to use")
    parser.add_argument("--camera",   type=str, default="cam_high")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--molmo-only", action="store_true",
                        help="Only run Molmo (skip SAM2 and DETR)")
    parser.add_argument("--detr-only", action="store_true",
                        help="Only run DETR gripper detection")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{args.gpu[0]}"

    # Determine episodes to process
    if args.episode is not None:
        ep_indices = [args.episode]
    elif args.episodes:
        ep_indices = args.episodes
    elif args.all:
        all_meta   = load_episodes_meta()
        ep_indices = [e["episode_index"] for e in all_meta]
    else:
        parser.error("Specify --episode, --episodes, or --all")

    # Load models
    if args.detr_only:
        molmo = None
        sam2  = None
        detr  = DETRGripperDetector(device=device)
    elif args.molmo_only:
        molmo = MolmoLocalizer(device=device)
        sam2  = None
        detr  = None
    else:
        molmo = MolmoLocalizer(device=device)
        sam2  = SAM2Tracker(device=device)
        detr  = DETRGripperDetector(device=device)

    all_meta_map = {e["episode_index"]: e for e in load_episodes_meta()}

    for i, ep_idx in enumerate(ep_indices):
        out_path = OUTPUT_DIR / f"episode_{ep_idx:06d}.json"
        if args.skip_existing and out_path.exists():
            print(f"[SKIP] episode {ep_idx}")
            continue

        print(f"\n[{i+1}/{len(ep_indices)}] Processing episode {ep_idx}...")
        ep_meta = all_meta_map.get(ep_idx, {})
        task    = "Sort all toys into the plates with matching colors."

        try:
            if args.detr_only:
                gripper_trace = detr.detect_episode(ep_idx, args.camera)
                result = {
                    "episode_index":    ep_idx,
                    "gripper_trace_2d": gripper_trace,
                }
            elif args.molmo_only:
                first_frame = get_video_frame(ep_idx, 0, args.camera)
                objects_to_find = [f"{c} toy" for c in TRACK_COLORS] + \
                                  [f"{c} plate" for c in TRACK_COLORS]
                seed_points = molmo.localize(first_frame, objects_to_find)
                result = {
                    "episode_index": ep_idx,
                    "seed_points":   {k: list(v) for k, v in seed_points.items()},
                }
            else:
                result = process_episode(ep_idx, molmo, sam2, detr,
                                          task_description=task,
                                          camera=args.camera)

            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)
            print(f"  → Saved {out_path.name}")

        except Exception as e:
            import traceback
            print(f"  [ERROR] episode {ep_idx}: {e}")
            traceback.print_exc()

    print("\n[DONE]")


if __name__ == "__main__":
    main()
