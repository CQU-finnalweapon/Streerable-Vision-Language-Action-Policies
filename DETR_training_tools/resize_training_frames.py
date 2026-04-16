#!/usr/bin/env python3
"""
将 training_frames 中所有图片统一 resize 到 640x480
"""
import cv2
from pathlib import Path
import json

FRAMES_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/training_frames")
TARGET_SIZE = (640, 480)  # (width, height)

def main():
    images = sorted(FRAMES_DIR.glob("dataset*.png"))
    print(f"开始 resize {len(images)} 张图片到 {TARGET_SIZE[0]}x{TARGET_SIZE[1]}...")

    resized_count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"⚠️  无法读取: {img_path.name}")
            continue

        h, w = img.shape[:2]
        if (w, h) != TARGET_SIZE:
            img_resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(img_path), img_resized)
            resized_count += 1
            print(f"✓ {img_path.name}: {w}x{h} → {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")

    print(f"\n完成！共 resize {resized_count} 张图片")
    print(f"所有图片现在统一为 {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")

    # Update metadata
    metadata_path = FRAMES_DIR / "sampling_metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
        metadata["resized_to"] = f"{TARGET_SIZE[0]}x{TARGET_SIZE[1]}"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ 已更新元数据: {metadata_path}")

if __name__ == "__main__":
    main()
