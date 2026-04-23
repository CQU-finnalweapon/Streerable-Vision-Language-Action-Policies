"""
python train_detr_gripper.py \
  --pretrained-path /mnt/vepfs01/output/klayzhou/data_preparation/models/detr-resnet-50 \
  --epochs 200 \
  --batch-size 8 \
  --freeze-backbone
"""


import os
import json
import argparse
import random
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image

ANN_DIR   = Path("/mnt/vepfs01/output/klayzhou/data_preparation/DETR_training_tools/annotations")
MODEL_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models/detr_gripper_v2")


# ─── Dataset ─────────────────────────────────────────────────────────────────

class GripperDataset(Dataset):
    def __init__(self, coco_json, img_dir, processor, augment=False):
        self.img_dir = img_dir
        self.processor = processor
        self.augment = augment

        ann_by_img = {}
        for ann in coco_json["annotations"]:
            ann_by_img.setdefault(ann["image_id"], []).append(ann)

        self.samples = []
        for img in coco_json["images"]:
            anns = ann_by_img.get(img["id"], [])
            if anns:
                self.samples.append((img, anns))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_info, anns = self.samples[idx]
        image = Image.open(self.img_dir / img_info["file_name"]).convert("RGB")

# 1. 组装标准 COCO 格式的 annotations
        formatted_anns = []
        for ann in anns:
            # ⭐ 关键修复：将 COCO 的 ID (1或2) 映射为 DETR 期望的 (0或1)
            # 假设你的原始 category_id 是 1 和 2
            mapped_cat_id = ann["category_id"] - 1 
            
            formatted_anns.append({
                "image_id": img_info["id"],
                "category_id": mapped_cat_id, 
                "isCrowd": 0,
                "area": ann["bbox"][2] * ann["bbox"][3],
                "bbox": ann["bbox"] 
            })

        target = {"image_id": img_info["id"], "annotations": formatted_anns}

        # 2. 让 processor 同时处理 image 和 annotations

        encoding = self.processor(images=image, annotations=target, return_tensors="pt")

        # squeeze(0) 是对的，去掉 batch 维度
        pixel_values = encoding["pixel_values"].squeeze(0) 
        
        # 这里的 labels 也是一个 list，取第一个
        target = encoding["labels"][0]

        return pixel_values, target


def collate_fn(batch):
    pixel_values = torch.stack([b[0] for b in batch])
    labels = [b[1] for b in batch]
    
    # 既然尺寸统一，手动生成一个全为 1 的 Mask
    # 形状为 (Batch_Size, Height, Width)
    bs, _, h, w = pixel_values.shape
    pixel_mask = torch.ones((bs, h, w), dtype=torch.long)
    
    return pixel_values, pixel_mask, labels


# ─── Training ─────────────────────────────────────────────────────────────────

def train(args):
    from transformers import DetrForObjectDetection, DetrConfig, DetrImageProcessor
    import random

    # 固定随机种子，确保小样本划分的稳定性
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # 1. 加载标注（使用新标注的backup文件）
    with open(ANN_DIR / "gripper_annotations_backup.json") as f:
        coco = json.load(f)

    # 2. 划分数据集 (80/20)
    ids = [img["id"] for img in coco["images"]]
    random.shuffle(ids)
    split = int(0.8 * len(ids))

    train_ids = set(ids[:split])
    val_ids   = set(ids[split:])

    def filter_data(target_ids):
        return {
            "images": [i for i in coco["images"] if i["id"] in target_ids],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in target_ids],
            "categories": coco["categories"]
        }

    train_coco = filter_data(train_ids)
    val_coco   = filter_data(val_ids)
    print(f"[INFO] Train: {len(train_coco['images'])}, Val: {len(val_coco['images'])}")

    # 3. 加载模型配置与处理器
    model_path = args.pretrained_path
    processor = DetrImageProcessor.from_pretrained(model_path)
    config = DetrConfig.from_pretrained(model_path)

    # ⭐ 核心修正：类别映射 (0-indexed)
    # DETR 内部会将 num_labels 视为背景类索引
    config.num_labels = 2
    config.id2label = {0: "left_gripper", 1: "right_gripper"}
    config.label2id = {"left_gripper": 0, "right_gripper": 1}

    model = DetrForObjectDetection.from_pretrained(
        model_path,
        config=config,
        ignore_mismatched_sizes=True
    )

    # 4. 冻结 Backbone (可选)
    if args.freeze_backbone:
        for name, param in model.model.backbone.named_parameters():
            param.requires_grad = False
        print("[INFO] Backbone frozen")

    model.to(device)

    # 5. 准备 DataLoaders
    img_dir = ANN_DIR / "images"
    train_ds = GripperDataset(train_coco, img_dir, processor, augment=True)
    val_ds   = GripperDataset(val_coco, img_dir, processor)

    # 注意：这里假设你在 train 外部已经定义好了支持 (x, mask, y) 的 collate_fn
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn, num_workers=2)

    # 6. 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val = 1e9

    # 7. 训练循环
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0

        # ⭐ 解包 3 个值: x(pixel_values), mask(pixel_mask), y(labels)
        for x, mask, y in train_loader:
            x = x.to(device)
            mask = mask.to(device)
            # labels 是一个 list，里面每个 dict 的 tensor 都要转到 GPU
            y = [{k: v.to(device) for k, v in t.items()} for t in y]

            # 前向传播，显式传入 pixel_mask
            out = model(pixel_values=x, pixel_mask=mask, labels=y)
            loss = out.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # 8. 验证环节
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, mask, y in val_loader:
                x = x.to(device)
                mask = mask.to(device)
                y = [{k: v.to(device) for k, v in t.items()} for t in y]
                
                out = model(pixel_values=x, pixel_mask=mask, labels=y)
                val_loss += out.loss.item()

        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch:03d} | train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f}")

        # 9. 保存逻辑：Best 模型
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            save_path = MODEL_DIR / "best"
            model.save_pretrained(save_path)
            processor.save_pretrained(save_path)
            print(f"  → Saved Best Model (Loss: {best_val:.4f})")

        # 10. 保存逻辑：周期性 Checkpoint (每 50 Epoch)
        current_count = epoch + 1
        if current_count % 50 == 0:
            ckpt_path = MODEL_DIR / f"checkpoint-{current_count}"
            model.save_pretrained(ckpt_path)
            processor.save_pretrained(ckpt_path)
            print(f"  → Saved Periodic Checkpoint: {ckpt_path}")

    print("[INFO] Training Complete. Done.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)

    # ⭐ 本地预训练路径
    parser.add_argument("--pretrained-path", type=str, required=True)

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--freeze-backbone", action="store_true")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()