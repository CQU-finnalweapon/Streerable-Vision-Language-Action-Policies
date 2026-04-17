#!/usr/bin/env python3
"""
可视化测试脚本:Molmo + SAM2 on Sort_out_toy_UDAS episode 0
输出带标注的图片到 viz_output/ 目录

Usage:
    python3 test_vision_viz.py --gpu 0
    python3 test_vision_viz.py --gpu 0 --molmo-only
    python3 test_vision_viz.py --gpu 0 --sam-only
"""

import os
import re
import json
import sys
import types
import importlib
import argparse
import numpy as np
import cv2
import torch
from pathlib import Path
from PIL import Image
from transformers import AutoTokenizer

DATASET_ROOT = Path("/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS")
VIZ_DIR      = Path("/mnt/vepfs01/output/klayzhou/data_preparation/viz_output")
MODEL_ROOT   = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models")
MOLMO_MODEL  = MODEL_ROOT / "Molmo-7B-D-0924"
SAM2_MODEL   = MODEL_ROOT / "sam2-hiera-large"

TRACK_COLORS = ["red", "green", "blue", "yellow", "teal", "orange", "purple", "pink"]

# 可视化颜色 (BGR)
VIZ_PALETTE = {
    "red":    (0,   0,   255),
    "green":  (0,   255, 0  ),
    "blue":   (255, 0,   0  ),
    "yellow": (0,   255, 255),
    "teal":   (255, 255, 0  ),
    "orange": (0,   165, 255),
    "purple": (255, 0,   255),
    "pink":   (180, 105, 255),
}

EPISODE_IDX = 0
CAMERA      = "cam_high"


def resolve_device(gpu_idx: int) -> torch.device:
    if torch.cuda.is_available():
        if gpu_idx >= torch.cuda.device_count():
            raise ValueError(
                f"请求的 GPU {gpu_idx} 不存在，当前只有 {torch.cuda.device_count()} 张卡"
            )
        return torch.device(f"cuda:{gpu_idx}")
    print("[Warn] CUDA 不可用，回退到 CPU。Molmo 7B 在 CPU 上会非常慢，并可能因内存不足失败。")
    return torch.device("cpu")


def ensure_local_model(model_path: Path, model_name: str):
    if not model_path.exists():
        raise FileNotFoundError(f"{model_name} 本地模型不存在: {model_path}")


def import_local_package(package_name: str, package_dir: Path):
    pkg = sys.modules.get(package_name)
    if pkg is None:
        pkg = types.ModuleType(package_name)
        pkg.__path__ = [str(package_dir)]
        sys.modules[package_name] = pkg
    return pkg


def load_molmo_components(device: torch.device):
    ensure_local_model(MOLMO_MODEL, "Molmo")
    import_local_package("molmo_local_pkg", MOLMO_MODEL)

    preprocessing = importlib.import_module("molmo_local_pkg.preprocessing_molmo")
    image_preprocessing = importlib.import_module("molmo_local_pkg.image_preprocessing_molmo")
    config_module = importlib.import_module("molmo_local_pkg.config_molmo")
    modeling_module = importlib.import_module("molmo_local_pkg.modeling_molmo")

    image_processor = image_preprocessing.MolmoImageProcessor.from_pretrained(
        str(MOLMO_MODEL),
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(MOLMO_MODEL),
        local_files_only=True,
        trust_remote_code=False,
    )
    processor = preprocessing.MolmoProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
    )

    config = config_module.MolmoConfig.from_pretrained(
        str(MOLMO_MODEL),
        local_files_only=True,
    )
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = modeling_module.MolmoForCausalLM.from_pretrained(
        str(MOLMO_MODEL),
        config=config,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=model_dtype,
    )
    model.to(device)
    model.eval()
    return processor, model


def get_video_frame(episode_idx: int, frame_idx: int, camera: str = "cam_high"):
    chunk = episode_idx // 1000
    video_path = (DATASET_ROOT / "videos" /
                  f"chunk-{chunk:03d}" / camera /
                  f"episode_{episode_idx:06d}.mp4")
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def iter_video_frames(episode_idx: int, camera: str = "cam_high", step: int = 1):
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


def draw_point(img, cx, cy, color, label, radius=12):
    cx, cy = int(cx), int(cy)
    cv2.circle(img, (cx, cy), radius, color, -1)
    cv2.circle(img, (cx, cy), radius + 2, (255, 255, 255), 2)
    cv2.putText(img, label, (cx + radius + 4, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def draw_mask_overlay(img, mask, color, alpha=0.4):
    """将 mask 以半透明颜色覆盖在图像上"""
    overlay = img.copy()
    overlay[mask] = color
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    # 画轮廓
    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, 2)
    return img


# ─── Step 1: Molmo ────────────────────────────────────────────────────────────

def run_molmo(device: str):
    print(f"\n[Molmo] 加载模型 {MOLMO_MODEL} on {device}...")
    processor, model = load_molmo_components(device)
    model.eval()
    print("[Molmo] 模型加载完成")

    # 读取第一帧
    first_frame = get_video_frame(EPISODE_IDX, 0, CAMERA)
    if first_frame is None:
        raise RuntimeError("无法读取第一帧")
    h, w = first_frame.shape[:2]
    frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
    pil_img   = Image.fromarray(frame_rgb)

    objects_to_find = [f"{c} toy" for c in TRACK_COLORS] + \
                      [f"{c} plate" for c in TRACK_COLORS]

    print(f"[Molmo] 定位 {len(objects_to_find)} 个物体...")
    seed_points = {}

    for obj_name in objects_to_find:
        prompt = f"Point to the {obj_name}."
        inputs = processor.process(images=[pil_img], text=prompt)
        inputs = {k: v.to(device) if hasattr(v, "to") else v
                  for k, v in inputs.items()}

        with torch.no_grad():
            output = model.generate_from_batch(
                inputs,
                generation_config={"max_new_tokens": 200,
                                   "stop_strings": "<|endoftext|>"},
                tokenizer=processor.tokenizer,
            )

        generated = processor.tokenizer.decode(output[0], skip_special_tokens=True)

        matches = re.findall(r'x="([\d.]+)".*?y="([\d.]+)"', generated)
        if not matches:
            matches = re.findall(r'x=([\d.]+)\s+y=([\d.]+)', generated)

        if matches:
            xp, yp = float(matches[0][0]), float(matches[0][1])
            cx = xp / 100.0 * w
            cy = yp / 100.0 * h
            seed_points[obj_name] = (cx, cy)
            print(f"  ✓ {obj_name}: ({cx:.1f}, {cy:.1f})")
        else:
            print(f"  ✗ {obj_name}: 未找到")

    # ── 可视化 Molmo 结果 ──────────────────────────────────────────────────────
    viz = first_frame.copy()
    for obj_name, (cx, cy) in seed_points.items():
        color_name = obj_name.split()[0]
        color_bgr  = VIZ_PALETTE.get(color_name, (200, 200, 200))
        shape_label = "T" if "toy" in obj_name else "P"
        draw_point(viz, cx, cy, color_bgr, f"{color_name[0].upper()}{shape_label}")

    # 添加图例
    legend_y = 30
    for name, (cx, cy) in seed_points.items():
        color_name = name.split()[0]
        color_bgr  = VIZ_PALETTE.get(color_name, (200, 200, 200))
        cv2.putText(viz, f"{name}: ({cx:.0f},{cy:.0f})",
                    (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color_bgr, 1)
        legend_y += 20

    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    out_path = VIZ_DIR / "molmo_ep000000_frame0.png"
    cv2.imwrite(str(out_path), viz)
    print(f"\n[Molmo] 可视化已保存: {out_path}")
    print(f"[Molmo] 找到 {len(seed_points)} 个物体: {list(seed_points.keys())}")

    return seed_points, first_frame


# ─── Step 2: SAM2 ────────────────────────────────────────────────────────────

def run_sam2(seed_points: dict, device: str):
    if not seed_points:
        print("[SAM2] 没有种子点，跳过")
        return {}

    print(f"\n[SAM2] 加载模型 {SAM2_MODEL} on {device}...")
    ensure_local_model(SAM2_MODEL, "SAM2")
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    processor = Sam2VideoProcessor.from_pretrained(str(SAM2_MODEL), local_files_only=True)
    model_dtype = torch.float16 if device.type == "cuda" else torch.float32
    predictor = Sam2VideoModel.from_pretrained(
        str(SAM2_MODEL),
        local_files_only=True,
        torch_dtype=model_dtype,
    )
    predictor.to(device)
    predictor.eval()
    print("[SAM2] 模型加载完成")

    # 采集帧（每3帧采一次，共取前60帧即前6秒）
    print("[SAM2] 读取视频帧...")
    frames_bgr = []
    frame_ids  = []
    MAX_FRAMES = 60  # 限制帧数避免OOM
    for fid, frame in iter_video_frames(EPISODE_IDX, CAMERA, step=3):
        frames_bgr.append(frame)
        frame_ids.append(fid)
        if len(frames_bgr) >= MAX_FRAMES:
            break

    print(f"[SAM2] 共 {len(frames_bgr)} 帧")

    frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
    pil_frames = [Image.fromarray(f) for f in frames_rgb]
    img_h, img_w = frames_bgr[0].shape[:2]

    obj_names = list(seed_points.keys())
    obj_ids = list(range(len(obj_names)))
    points = [[[list(map(float, seed_points[n]))] for n in obj_names]]
    labels = [[[1] for _ in obj_names]]

    print(f"[SAM2] 跟踪 {len(obj_names)} 个物体...")
    inference_session = processor.init_video_session(
        video=pil_frames,
        inference_device=device,
        inference_state_device=device,
        processing_device=device,
        video_storage_device=device,
        dtype=model_dtype,
    )
    processor.add_inputs_to_inference_session(
        inference_session,
        frame_idx=0,
        obj_ids=obj_ids,
        input_points=points,
        input_labels=labels,
        original_size=(img_h, img_w),
    )

    tracks = {n: [] for n in obj_names}
    for t_idx, fid in enumerate(frame_ids):
        with torch.no_grad():
            outputs = predictor(inference_session=inference_session, frame_idx=t_idx)

        masks = processor.post_process_masks(
            [outputs.pred_masks],
            original_sizes=[(img_h, img_w)],
            binarize=True,
        )[0]
        pred_masks = masks.detach().cpu().numpy()

        for obj_idx, obj_name in enumerate(obj_names):
            if obj_idx >= pred_masks.shape[0]:
                break
            mask = pred_masks[obj_idx] > 0
            if mask.sum() == 0:
                continue
            ys, xs = np.where(mask)
            tracks[obj_name].append({
                "frame": fid,
                "cx": float(xs.mean()),
                "cy": float(ys.mean()),
                "mask": mask,  # 仅用于可视化，不存json
            })

    # ── 可视化若干帧的 SAM2 结果 ──────────────────────────────────────────────
    viz_frame_indices = [0, len(frames_bgr)//4, len(frames_bgr)//2,
                         3*len(frames_bgr)//4, -1]

    for vi, fi in enumerate(viz_frame_indices):
        if fi == -1:
            fi = len(frames_bgr) - 1
        if fi >= len(frames_bgr):
            continue

        viz = frames_bgr[fi].copy()
        actual_fid = frame_ids[fi]

        for obj_name in obj_names:
            color_name = obj_name.split()[0]
            color_bgr  = VIZ_PALETTE.get(color_name, (200, 200, 200))

            # 找该帧的 track
            track_entry = next(
                (t for t in tracks[obj_name] if t["frame"] == actual_fid), None)
            if track_entry and "mask" in track_entry:
                draw_mask_overlay(viz, track_entry["mask"], color_bgr)
                draw_point(viz, track_entry["cx"], track_entry["cy"],
                           color_bgr, obj_name.split()[0][0].upper() +
                           ("T" if "toy" in obj_name else "P"))

        cv2.putText(viz, f"Frame {actual_fid}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        out_path = VIZ_DIR / f"sam2_ep000000_frame{actual_fid:04d}.png"
        cv2.imwrite(str(out_path), viz)
        print(f"[SAM2] 可视化已保存: {out_path}")

    # 统计
    total_dets = sum(len(v) for v in tracks.values())
    print(f"\n[SAM2] 总检测数: {total_dets}")
    for name, tlist in tracks.items():
        if tlist:
            print(f"  {name}: {len(tlist)} 帧")

    # 清理 mask（不存 json）
    tracks_clean = {}
    for name, tlist in tracks.items():
        tracks_clean[name] = [{"frame": t["frame"], "cx": t["cx"], "cy": t["cy"]}
                               for t in tlist]
    return tracks_clean


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",       type=int, default=0)
    parser.add_argument("--molmo-only", action="store_true")
    parser.add_argument("--sam-only",   action="store_true",
                        help="只跑SAM2（需要提供seed_points json）")
    parser.add_argument("--seed-json",  type=str, default=None,
                        help="seed_points json文件路径（配合--sam-only使用）")
    args = parser.parse_args()

    device = resolve_device(args.gpu)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    if args.sam_only:
        if not args.seed_json:
            parser.error("--sam-only 需要 --seed-json")
        with open(args.seed_json) as f:
            seed_points_raw = json.load(f)
        seed_points = {k: tuple(v) for k, v in seed_points_raw.items()}
        run_sam2(seed_points, device)
    elif args.molmo_only:
        seed_points, _ = run_molmo(device)
        out = VIZ_DIR / "molmo_seed_points.json"
        with open(out, "w") as f:
            json.dump({k: list(v) for k, v in seed_points.items()}, f, indent=2)
        print(f"seed_points 已保存: {out}")
    else:
        # 完整流程
        seed_points, _ = run_molmo(device)
        out = VIZ_DIR / "molmo_seed_points.json"
        with open(out, "w") as f:
            json.dump({k: list(v) for k, v in seed_points.items()}, f, indent=2)
        tracks = run_sam2(seed_points, device)
        out2 = VIZ_DIR / "sam2_tracks.json"
        with open(out2, "w") as f:
            json.dump(tracks, f, indent=2)
        print(f"\n[完成] 可视化图片保存在: {VIZ_DIR}")
        print(f"  molmo_ep000000_frame0.png  — Molmo 定位结果")
        print(f"  sam2_ep000000_frameXXXX.png — SAM2 各帧跟踪结果")


if __name__ == "__main__":
    main()
