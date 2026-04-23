"""
python train_detr_gripper_kp.py \
  --pretrained-path /mnt/vepfs01/output/klayzhou/data_preparation/models/detr-resnet-50 \
  --epochs 200 \
  --batch-size 8 \
  --freeze-backbone
"""

import json
import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image

ANN_DIR   = Path("/mnt/vepfs01/output/klayzhou/data_preparation/DETR_training_tools/annotations")
MODEL_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/models/detr_gripper_kp")


class GripperDataset(Dataset):
    def __init__(self, coco_json, img_dir, processor):
        self.img_dir = img_dir
        self.processor = processor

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
        W, H = img_info["width"], img_info["height"]

        formatted_anns = []
        centroids = []
        for ann in anns:
            formatted_anns.append({
                "image_id": img_info["id"],
                "category_id": ann["category_id"] - 1,
                "isCrowd": 0,
                "area": ann["bbox"][2] * ann["bbox"][3],
                "bbox": ann["bbox"]
            })
            cx, cy = ann["centroid"]
            centroids.append([cx / W, cy / H])

        target = {"image_id": img_info["id"], "annotations": formatted_anns}
        encoding = self.processor(images=image, annotations=target, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze(0)
        target = encoding["labels"][0]
        centroids_tensor = torch.tensor(centroids, dtype=torch.float32)

        return pixel_values, target, centroids_tensor


def collate_fn(batch):
    pixel_values = torch.stack([b[0] for b in batch])
    labels = [b[1] for b in batch]
    keypoints = [b[2] for b in batch]
    bs, _, h, w = pixel_values.shape
    pixel_mask = torch.ones((bs, h, w), dtype=torch.long)
    return pixel_values, pixel_mask, labels, keypoints


class KeypointHead(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.mlp(x)  # [B, num_queries, 2]


def box_cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], dim=-1)


def box_iou(b1, b2):
    area1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    area2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    ix1 = torch.max(b1[:, None, 0], b2[None, :, 0])
    iy1 = torch.max(b1[:, None, 1], b2[None, :, 1])
    ix2 = torch.min(b1[:, None, 2], b2[None, :, 2])
    iy2 = torch.min(b1[:, None, 3], b2[None, :, 3])
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def keypoint_loss(kp_pred, labels, keypoints, pred_boxes):
    total = torch.tensor(0.0, device=kp_pred.device)
    count = 0
    for i, (gt_lab, gt_kps) in enumerate(zip(labels, keypoints)):
        gt_boxes = gt_lab["boxes"]
        if len(gt_boxes) == 0:
            continue
        gt_kps = gt_kps.to(kp_pred.device)
        iou = box_iou(box_cxcywh_to_xyxy(gt_boxes),
                      box_cxcywh_to_xyxy(pred_boxes[i].detach()))
        best_q = iou.argmax(dim=1)
        total += F.l1_loss(kp_pred[i][best_q], gt_kps)
        count += 1
    return total / max(count, 1)


def train(args):
    from transformers import DetrForObjectDetection, DetrConfig, DetrImageProcessor

    random.seed(42)
    torch.manual_seed(42)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    with open(ANN_DIR / "gripper_annotations.json") as f:
        coco = json.load(f)

    ids = [img["id"] for img in coco["images"]]
    random.shuffle(ids)
    split = int(0.8 * len(ids))
    train_ids, val_ids = set(ids[:split]), set(ids[split:])

    def filter_data(tids):
        return {
            "images":      [i for i in coco["images"]      if i["id"] in tids],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in tids],
            "categories":  coco["categories"],
        }

    train_coco, val_coco = filter_data(train_ids), filter_data(val_ids)
    print(f"[INFO] Train: {len(train_coco['images'])}, Val: {len(val_coco['images'])}")

    model_path = args.pretrained_path
    processor = DetrImageProcessor.from_pretrained(model_path)
    config = DetrConfig.from_pretrained(model_path)
    config.num_labels = 2
    config.id2label = {0: "left_gripper", 1: "right_gripper"}
    config.label2id = {"left_gripper": 0, "right_gripper": 1}

    detr = DetrForObjectDetection.from_pretrained(
        model_path, config=config, ignore_mismatched_sizes=True
    )

    if args.freeze_backbone:
        for p in detr.model.backbone.parameters():
            p.requires_grad = False
        print("[INFO] Backbone frozen")

    kp_head = KeypointHead(d_model=config.d_model).to(device)
    detr.to(device)

    img_dir = ANN_DIR / "images"
    train_loader = DataLoader(
        GripperDataset(train_coco, img_dir, processor),
        batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4
    )
    val_loader = DataLoader(
        GripperDataset(val_coco, img_dir, processor),
        batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2
    )

    optimizer = torch.optim.AdamW(
        list(detr.parameters()) + list(kp_head.parameters()), lr=args.lr
    )
    best_val = 1e9

    for epoch in range(args.epochs):
        detr.train(); kp_head.train()
        total_loss = 0

        for x, mask, y, kps in train_loader:
            x = x.to(device); mask = mask.to(device)
            y = [{k: v.to(device) for k, v in t.items()} for t in y]

            out = detr(pixel_values=x, pixel_mask=mask, labels=y)
            kp_pred = kp_head(out.last_hidden_state)
            kp_l = keypoint_loss(kp_pred, y, kps, out.pred_boxes)
            loss = out.loss + args.kp_weight * kp_l

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()

        detr.eval(); kp_head.eval()
        val_loss = 0
        with torch.no_grad():
            for x, mask, y, kps in val_loader:
                x = x.to(device); mask = mask.to(device)
                y = [{k: v.to(device) for k, v in t.items()} for t in y]
                out = detr(pixel_values=x, pixel_mask=mask, labels=y)
                kp_pred = kp_head(out.last_hidden_state)
                kp_l = keypoint_loss(kp_pred, y, kps, out.pred_boxes)
                val_loss += (out.loss + args.kp_weight * kp_l).item()

        avg_train = total_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)
        print(f"Epoch {epoch+1:03d}/{args.epochs} | train={avg_train:.4f} | val={avg_val:.4f}")

        if avg_val < best_val:
            best_val = avg_val
            save_path = MODEL_DIR / "best"
            save_path.mkdir(parents=True, exist_ok=True)
            detr.save_pretrained(save_path)
            processor.save_pretrained(save_path)
            torch.save(kp_head.state_dict(), save_path / "keypoint_head.pt")
            print(f"  → Best saved (val={best_val:.4f})")

        if (epoch + 1) % 50 == 0:
            ckpt = MODEL_DIR / f"checkpoint-{epoch+1}"
            ckpt.mkdir(parents=True, exist_ok=True)
            detr.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)
            torch.save(kp_head.state_dict(), ckpt / "keypoint_head.pt")
            print(f"  → Checkpoint saved: {ckpt}")

    print("[INFO] Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained-path", type=str, required=True)
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--batch-size", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=1e-5)
    parser.add_argument("--kp-weight",  type=float, default=5.0,
                        help="Weight for keypoint loss relative to detection loss")
    parser.add_argument("--gpu",        type=int,   default=0)
    parser.add_argument("--freeze-backbone", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
