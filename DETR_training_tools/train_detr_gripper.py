"""
DETR Gripper Detector Training
================================
Trains a lightweight DETR (DEtection TRansformer) on manually annotated
gripper images to detect gripper centroids in 2D pixel space.

Architecture: facebook/detr-resnet-50 (pretrained) fine-tuned on our data.
Input:  COCO-format annotations from annotate_gripper.py
Output: Saved model checkpoint at models/detr_gripper/

Usage:
    # In docker container:
    python3 train_detr_gripper.py --epochs 50 --batch-size 4
    python3 train_detr_gripper.py --epochs 50 --batch-size 4 --gpu 0
"""

import os
import json
import argparse
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
from typing import Optional

ANN_DIR   = Path("/mnt/vepfs01/output/klayzhou/data_preparation/annotations")
MODEL_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models/detr_gripper")


# ─── Dataset ─────────────────────────────────────────────────────────────────

class GripperDataset(Dataset):
    def __init__(self, coco_json: dict, img_dir: Path,
                 image_processor, augment: bool = False):
        self.img_dir   = img_dir
        self.processor = image_processor
        self.augment   = augment

        # Build image_id → annotations map
        ann_by_img: dict[int, list] = {}
        for ann in coco_json["annotations"]:
            ann_by_img.setdefault(ann["image_id"], []).append(ann)

        self.samples = []
        for img_info in coco_json["images"]:
            iid  = img_info["id"]
            anns = ann_by_img.get(iid, [])
            if anns:
                self.samples.append((img_info, anns))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_info, anns = self.samples[idx]
        img_path = self.img_dir / img_info["file_name"]
        image    = Image.open(img_path).convert("RGB")

        w, h = image.size

        # Build target in COCO format for DETR processor
        boxes  = []
        labels = []
        for ann in anns:
            x, y, bw, bh = ann["bbox"]
            # Clamp to image bounds
            x  = max(0, x)
            y  = max(0, y)
            bw = min(bw, w - x)
            bh = min(bh, h - y)
            boxes.append([x, y, x + bw, y + bh])  # xyxy
            labels.append(1)  # class 1 = gripper

        target = {
            "image_id": torch.tensor([img_info["id"]]),
            "boxes":    torch.tensor(boxes, dtype=torch.float32),
            "labels":   torch.tensor(labels, dtype=torch.long),
            "orig_size": torch.tensor([h, w]),
        }

        # Simple augmentation
        if self.augment:
            import torchvision.transforms.functional as TF
            if random.random() > 0.5:
                image = TF.hflip(image)
                new_boxes = []
                for box in target["boxes"]:
                    x1, y1, x2, y2 = box
                    new_boxes.append([w - x2, y1, w - x1, y2])
                target["boxes"] = torch.tensor(new_boxes, dtype=torch.float32)

        encoding = self.processor(images=image, annotations=target,
                                   return_tensors="pt")
        # Remove batch dim added by processor
        pixel_values = encoding["pixel_values"].squeeze(0)
        labels_out   = encoding["labels"][0]

        return pixel_values, labels_out


def collate_fn(batch):
    pixel_values = torch.stack([item[0] for item in batch])
    labels       = [item[1] for item in batch]
    return pixel_values, labels


# ─── Training ─────────────────────────────────────────────────────────────────

def train(args):
    from transformers import DetrForObjectDetection, DetrImageProcessor

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Load annotations
    ann_path = ANN_DIR / "gripper_annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotations not found: {ann_path}\n"
                                f"Run annotate_gripper.py first.")
    with open(ann_path) as f:
        coco = json.load(f)

    n_total = len(coco["images"])
    print(f"[INFO] Total annotated images: {n_total}")

    # Train/val split (80/20)
    all_ids = [img["id"] for img in coco["images"]]
    random.shuffle(all_ids)
    split   = int(0.8 * len(all_ids))
    train_ids = set(all_ids[:split])
    val_ids   = set(all_ids[split:])

    def filter_coco(ids):
        imgs = [i for i in coco["images"] if i["id"] in ids]
        anns = [a for a in coco["annotations"] if a["image_id"] in ids]
        return {"images": imgs, "annotations": anns,
                "categories": coco["categories"]}

    train_coco = filter_coco(train_ids)
    val_coco   = filter_coco(val_ids)
    print(f"[INFO] Train: {len(train_coco['images'])}, Val: {len(val_coco['images'])}")

    # Load DETR - initialize from config (no network needed)
    from transformers import DetrConfig

    config = DetrConfig(
        num_labels=2,  # class 1=left_gripper, class 2=right_gripper
        num_queries=100,
        d_model=256,
        encoder_layers=6,
        decoder_layers=6,
        encoder_attention_heads=8,
        decoder_attention_heads=8,
        encoder_ffn_dim=2048,
        decoder_ffn_dim=2048,
        dropout=0.1,
        attention_dropout=0.0,
        activation_function="relu",
        use_pretrained_backbone=True,
        backbone="resnet50",
        dilation=False,
    )

    # Create processor manually
    processor = DetrImageProcessor(
        format="coco_detection",
        do_resize=True,
        size={"shortest_edge": 800, "longest_edge": 1333},
        do_normalize=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )

    model = DetrForObjectDetection(config)
    model.to(device)

    img_dir = ANN_DIR / "images"
    train_ds = GripperDataset(train_coco, img_dir, processor, augment=True)
    val_ds   = GripperDataset(val_coco,   img_dir, processor, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               shuffle=True,  collate_fn=collate_fn, num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                               shuffle=False, collate_fn=collate_fn, num_workers=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for pixel_values, labels in train_loader:
            pixel_values = pixel_values.to(device)
            labels = [{k: v.to(device) for k, v in t.items()} for t in labels]

            outputs = model(pixel_values=pixel_values, labels=labels)
            loss    = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= len(train_loader)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for pixel_values, labels in val_loader:
                pixel_values = pixel_values.to(device)
                labels = [{k: v.to(device) for k, v in t.items()} for t in labels]
                outputs  = model(pixel_values=pixel_values, labels=labels)
                val_loss += outputs.loss.item()
        val_loss /= max(len(val_loader), 1)

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(MODEL_DIR / "best")
            processor.save_pretrained(MODEL_DIR / "best")
            print(f"  → Saved best model (val_loss={val_loss:.4f})")

    # Save final
    model.save_pretrained(MODEL_DIR / "final")
    processor.save_pretrained(MODEL_DIR / "final")
    print(f"\n[DONE] Training complete. Best val_loss={best_val_loss:.4f}")
    print(f"       Model saved → {MODEL_DIR}/best/")


def main():
    parser = argparse.ArgumentParser(description="Train DETR for gripper detection")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch-size", type=int,   default=4)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--gpu",        type=int,   default=0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
