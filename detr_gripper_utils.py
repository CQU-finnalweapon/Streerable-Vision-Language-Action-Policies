#!/usr/bin/env python3
"""
Utilities for running the fine-tuned dual-gripper DETR model.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors_file
from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor

DEFAULT_MODEL_PATH = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models/detr_gripper/best")
DEFAULT_THRESHOLD = 0.5
CLASS_NAMES = ("left_gripper", "right_gripper")
DRAW_COLORS_BGR = {
    "left_gripper": (255, 120, 0),
    "right_gripper": (0, 80, 255),
}


def resolve_device(device: str | None = None, gpu: int = 0) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def _load_model_state_dict(model_path: Path) -> dict[str, torch.Tensor]:
    safetensors_path = model_path / "model.safetensors"
    if safetensors_path.exists():
        return load_safetensors_file(str(safetensors_path))

    pytorch_bin_path = model_path / "pytorch_model.bin"
    if pytorch_bin_path.exists():
        return torch.load(pytorch_bin_path, map_location="cpu")

    raise FileNotFoundError(f"No model weights found under {model_path}")


def _build_compatible_config(model_path: Path) -> DetrConfig:
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    config_dict = json.loads(config_path.read_text())
    saved_backbone = config_dict.get("backbone")

    if not saved_backbone:
        backbone_config = config_dict.get("backbone_config")
        if isinstance(backbone_config, dict):
            saved_backbone = backbone_config.get("backbone")

    config_dict["backbone_config"] = None
    config_dict["backbone"] = saved_backbone or "resnet50"
    config_dict["use_timm_backbone"] = True
    config_dict["use_pretrained_backbone"] = False

    return DetrConfig(**config_dict)


def _normalize_id2label(id2label: dict[Any, Any]) -> dict[int, str]:
    normalized: dict[int, str] = {}
    for key, value in id2label.items():
        normalized[int(key)] = str(value)
    return normalized


def _bbox_xyxy_to_cxcywh(bbox_xyxy: list[float]) -> list[float]:
    x1, y1, x2, y2 = bbox_xyxy
    width = max(x2 - x1, 1e-6)
    height = max(y2 - y1, 1e-6)
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height]


def _bbox_cxcywh_to_xyxy(bbox_cxcywh: list[float]) -> list[float]:
    cx, cy, width, height = bbox_cxcywh
    half_width = width / 2.0
    half_height = height / 2.0
    return [cx - half_width, cy - half_height, cx + half_width, cy + half_height]


def _clip_bbox_xyxy(bbox_xyxy: list[float], image_width: float, image_height: float) -> list[float]:
    x1, y1, x2, y2 = bbox_xyxy
    x1 = min(max(x1, 0.0), image_width)
    x2 = min(max(x2, 0.0), image_width)
    y1 = min(max(y1, 0.0), image_height)
    y2 = min(max(y2, 0.0), image_height)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


class TemporalDetectionSmoother:
    def __init__(
        self,
        class_names: tuple[str, ...] | list[str] = CLASS_NAMES,
        alpha: float = 0.30,
        max_jump_ratio: float = 0.12,
        high_conf_override: float = 0.90,
        hold_frames: int = 3,
        reacquire_score: float = 0.75,
        dist_weight: float = 0.80,
        size_weight: float = 0.20,
        hold_score_decay: float = 0.95,
        max_missing_reset: int = 8,
    ):
        self.class_names = tuple(class_names)
        self.alpha = alpha
        self.max_jump_ratio = max_jump_ratio
        self.high_conf_override = high_conf_override
        self.hold_frames = hold_frames
        self.reacquire_score = reacquire_score
        self.dist_weight = dist_weight
        self.size_weight = size_weight
        self.hold_score_decay = hold_score_decay
        self.max_missing_reset = max_missing_reset
        self.reset()

    def reset(self):
        self.states = {
            class_name: {
                "bbox_cxcywh": None,
                "output_detection": None,
                "misses": 0,
            }
            for class_name in self.class_names
        }

    def update(self, prediction: dict[str, Any]) -> dict[str, Any]:
        image_width = float(prediction["image_size"]["width"])
        image_height = float(prediction["image_size"]["height"])
        image_diag = max(math.hypot(image_width, image_height), 1.0)

        smoothed_best_by_class: dict[str, dict[str, Any] | None] = {}
        temporal_meta: dict[str, dict[str, Any]] = {}

        for class_name in self.class_names:
            state = self.states[class_name]
            candidates = [
                detection for detection in prediction["detections"]
                if detection["label_name"] == class_name
            ]

            selected_detection, selection_meta = self._select_candidate(
                candidates=candidates,
                state=state,
                image_diag=image_diag,
            )

            if selected_detection is not None:
                smoothed_detection = self._accept_detection(
                    selected_detection=selected_detection,
                    selection_meta=selection_meta,
                    state=state,
                    image_width=image_width,
                    image_height=image_height,
                )
            else:
                smoothed_detection = self._handle_missing_detection(state)

            smoothed_best_by_class[class_name] = smoothed_detection
            temporal_meta[class_name] = selection_meta
            temporal_meta[class_name]["output_source"] = (
                None if smoothed_detection is None else smoothed_detection.get("temporal_source")
            )

        return {
            "image_size": prediction["image_size"],
            "detections": prediction["detections"],
            "raw_best_by_class": prediction["best_by_class"],
            "best_by_class": smoothed_best_by_class,
            "temporal_meta": temporal_meta,
        }

    def _select_candidate(
        self,
        candidates: list[dict[str, Any]],
        state: dict[str, Any],
        image_diag: float,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        selection_meta = {
            "candidate_count": len(candidates),
            "misses_before_update": state["misses"],
        }

        if not candidates:
            selection_meta["decision"] = "no_candidate"
            return None, selection_meta

        prev_bbox = state["bbox_cxcywh"]
        if prev_bbox is None:
            best_raw = max(candidates, key=lambda item: item["score"])
            selection_meta["decision"] = "cold_start"
            selection_meta["selected_score"] = best_raw["score"]
            return best_raw, selection_meta

        allowed_jump = self.max_jump_ratio * (1.0 + 0.35 * min(state["misses"], 4))
        selection_meta["allowed_jump_ratio"] = allowed_jump

        best_candidate = None
        best_candidate_meta = None

        prev_center = prev_bbox[:2]
        prev_area = max(prev_bbox[2] * prev_bbox[3], 1.0)

        for detection in candidates:
            current_bbox = _bbox_xyxy_to_cxcywh(detection["bbox_xyxy"])
            current_center = current_bbox[:2]
            current_area = max(current_bbox[2] * current_bbox[3], 1.0)

            center_distance = math.dist(current_center, prev_center)
            distance_norm = center_distance / image_diag
            size_change = abs(math.log(current_area / prev_area))
            temporal_score = detection["score"] - self.dist_weight * distance_norm - self.size_weight * size_change
            passes_gate = distance_norm <= allowed_jump or detection["score"] >= self.high_conf_override

            if not passes_gate:
                continue

            if best_candidate_meta is None or temporal_score > best_candidate_meta["temporal_score"]:
                best_candidate = detection
                best_candidate_meta = {
                    "decision": "tracked",
                    "selected_score": detection["score"],
                    "temporal_score": temporal_score,
                    "distance_from_prev_norm": distance_norm,
                    "size_change": size_change,
                }

        if best_candidate is not None:
            return best_candidate, {**selection_meta, **best_candidate_meta}

        if state["misses"] >= self.hold_frames:
            best_raw = max(candidates, key=lambda item: item["score"])
            if best_raw["score"] >= self.reacquire_score:
                current_bbox = _bbox_xyxy_to_cxcywh(best_raw["bbox_xyxy"])
                distance_norm = math.dist(current_bbox[:2], prev_center) / image_diag
                selection_meta["decision"] = "reacquired"
                selection_meta["selected_score"] = best_raw["score"]
                selection_meta["distance_from_prev_norm"] = distance_norm
                return best_raw, selection_meta

        selection_meta["decision"] = "rejected"
        return None, selection_meta

    def _accept_detection(
        self,
        selected_detection: dict[str, Any],
        selection_meta: dict[str, Any],
        state: dict[str, Any],
        image_width: float,
        image_height: float,
    ) -> dict[str, Any]:
        current_bbox = _bbox_xyxy_to_cxcywh(selected_detection["bbox_xyxy"])
        prev_bbox = state["bbox_cxcywh"]

        if prev_bbox is None:
            smoothed_bbox = current_bbox
            temporal_source = "raw"
        elif selection_meta["decision"] == "reacquired":
            smoothed_bbox = current_bbox
            temporal_source = "reacquired"
        else:
            smoothed_bbox = [
                self.alpha * current_value + (1.0 - self.alpha) * prev_value
                for current_value, prev_value in zip(current_bbox, prev_bbox)
            ]
            temporal_source = "smoothed"

        smoothed_xyxy = _clip_bbox_xyxy(
            _bbox_cxcywh_to_xyxy(smoothed_bbox),
            image_width=image_width,
            image_height=image_height,
        )
        smoothed_bbox = _bbox_xyxy_to_cxcywh(smoothed_xyxy)

        smoothed_detection = deepcopy(selected_detection)
        smoothed_detection["raw_bbox_xyxy"] = list(selected_detection["bbox_xyxy"])
        smoothed_detection["raw_center_xy"] = list(selected_detection["center_xy"])
        smoothed_detection["bbox_xyxy"] = smoothed_xyxy
        smoothed_detection["center_xy"] = smoothed_bbox[:2]
        smoothed_detection["bbox_cxcywh"] = smoothed_bbox
        smoothed_detection["temporal_source"] = temporal_source
        if "distance_from_prev_norm" in selection_meta:
            smoothed_detection["distance_from_prev_norm"] = selection_meta["distance_from_prev_norm"]
        if "temporal_score" in selection_meta:
            smoothed_detection["temporal_score"] = selection_meta["temporal_score"]

        state["bbox_cxcywh"] = smoothed_bbox
        state["output_detection"] = deepcopy(smoothed_detection)
        state["misses"] = 0
        return smoothed_detection

    def _handle_missing_detection(self, state: dict[str, Any]) -> dict[str, Any] | None:
        state["misses"] += 1

        last_output = state["output_detection"]
        if last_output is None:
            if state["misses"] > self.max_missing_reset:
                state["bbox_cxcywh"] = None
            return None

        if state["misses"] <= self.hold_frames:
            held_detection = deepcopy(last_output)
            held_detection["score"] = held_detection["score"] * (self.hold_score_decay ** state["misses"])
            held_detection["temporal_source"] = "held"
            held_detection["hold_frame_count"] = state["misses"]
            state["output_detection"] = deepcopy(held_detection)
            return held_detection

        if state["misses"] > self.max_missing_reset:
            state["bbox_cxcywh"] = None
            state["output_detection"] = None

        return None

    def get_config(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "max_jump_ratio": self.max_jump_ratio,
            "high_conf_override": self.high_conf_override,
            "hold_frames": self.hold_frames,
            "reacquire_score": self.reacquire_score,
            "dist_weight": self.dist_weight,
            "size_weight": self.size_weight,
            "hold_score_decay": self.hold_score_decay,
            "max_missing_reset": self.max_missing_reset,
        }


class DualGripperDETR:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, device: str | torch.device = "cpu"):
        self.model_path = Path(model_path)
        self.device = torch.device(device)

        self.processor = DetrImageProcessor.from_pretrained(str(self.model_path))
        config = _build_compatible_config(self.model_path)
        self.model = DetrForObjectDetection(config)

        state_dict = _load_model_state_dict(self.model_path)
        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        if missing_keys or unexpected_keys:
            raise RuntimeError(
                "Checkpoint load mismatch. "
                f"missing_keys={missing_keys}, unexpected_keys={unexpected_keys}"
            )

        self.model.to(self.device)
        self.model.eval()

        self.id2label = _normalize_id2label(self.model.config.id2label)
        self.class_names = [self.id2label[idx] for idx in sorted(self.id2label)]

    def predict(self, frame_bgr, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        height, width = frame_bgr.shape[:2]

        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([[height, width]], device=self.device)
        raw_results = self.processor.post_process_object_detection(
            outputs,
            threshold=threshold,
            target_sizes=target_sizes,
        )[0]

        detections = []
        for box, score, label_id in zip(raw_results["boxes"], raw_results["scores"], raw_results["labels"]):
            x1, y1, x2, y2 = [float(value) for value in box.detach().cpu().tolist()]
            label_idx = int(label_id.detach().cpu().item())
            label_name = self.id2label.get(label_idx, f"class_{label_idx}")
            detections.append(
                {
                    "label_id": label_idx,
                    "label_name": label_name,
                    "score": float(score.detach().cpu().item()),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "center_xy": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                }
            )

        detections.sort(key=lambda item: item["score"], reverse=True)

        best_by_class: dict[str, dict[str, Any] | None] = {name: None for name in self.class_names}
        for detection in detections:
            label_name = detection["label_name"]
            if label_name not in best_by_class or best_by_class[label_name] is None:
                best_by_class[label_name] = detection

        return {
            "image_size": {"width": width, "height": height},
            "detections": detections,
            "best_by_class": best_by_class,
        }


def draw_prediction(frame_bgr, prediction: dict[str, Any], draw_all: bool = False):
    canvas = frame_bgr.copy()

    if draw_all:
        for detection in prediction["detections"]:
            _draw_detection(canvas, detection, thickness=1, show_center=False)

    for label_name in CLASS_NAMES:
        detection = prediction["best_by_class"].get(label_name)
        if detection is not None:
            _draw_detection(canvas, detection, thickness=3, show_center=True)

    status_parts = []
    for label_name in CLASS_NAMES:
        detection = prediction["best_by_class"].get(label_name)
        short_name = "left" if label_name == "left_gripper" else "right"
        if detection is None:
            status_parts.append(f"{short_name}: none")
        else:
            source = detection.get("temporal_source")
            suffix = "" if not source or source == "raw" else f" {source}"
            status_parts.append(f"{short_name}: {detection['score']:.2f}{suffix}")

    cv2.putText(
        canvas,
        " | ".join(status_parts),
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _draw_detection(frame_bgr, detection: dict[str, Any], thickness: int, show_center: bool):
    label_name = detection["label_name"]
    color = DRAW_COLORS_BGR.get(label_name, (0, 255, 0))
    x1, y1, x2, y2 = [int(round(value)) for value in detection["bbox_xyxy"]]
    cx, cy = [int(round(value)) for value in detection["center_xy"]]

    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, thickness)
    if show_center:
        cv2.circle(frame_bgr, (cx, cy), 4, color, -1)

    source = detection.get("temporal_source")
    suffix = "" if not source or source == "raw" else f" {source}"
    text = f"{label_name} {detection['score']:.2f}{suffix}"
    text_y = max(24, y1 - 8)
    cv2.putText(
        frame_bgr,
        text,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
