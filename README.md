# Vision-Based Label Hierarchy Pipeline

基于 "Steerable Vision-Language-Action Policies" 论文的视觉处理流程，用于 Sort_out_toy_UDAS 数据集的6层级标签生成。

## 架构概览

采用三模型级联架构：

1. **Molmo-7B-D-0924** - 首帧物体定位（2D像素坐标）
2. **SAM 2** - 时序mask传播（跨帧一致性）
3. **DETR** - Gripper检测器（2D像素坐标）

输出格式：PaliGemma `<loc>` token序列（2D像素坐标）

## 目录结构

```
data_preparation/
├── annotate_gripper.py       # Gripper标注工具
├── train_detr_gripper.py     # DETR训练脚本
├── vision_pipeline.py         # 完整视觉流程（Molmo+SAM2+DETR）
├── label_hierarchy.py         # 6层级标签生成主流程
├── annotations/
│   ├── gripper_annotations.json  # COCO格式标注（150张）
│   └── images/                   # 标注图像
└── models/
    └── detr_gripper/
        └── best/                 # 训练好的DETR模型
```

## 使用流程

### 1. Gripper数据标注

```bash
# 自动采样模式（使用HSV检测自动标注）
python3 annotate_gripper.py --auto-sample --n-episodes 30 --frames-per-ep 5

# 手动标注模式（交互式GUI）
python3 annotate_gripper.py --episodes 0 1 2 --frames-per-ep 5

# 控制说明：
#   左键点击 - 设置gripper中心点
#   's'     - 保存当前标注
#   'n'     - 跳过当前帧
#   'q'     - 退出标注
```

**输出：**
- `annotations/gripper_annotations.json` - COCO格式标注
- `annotations/images/` - 标注图像（PNG格式）

### 2. 训练DETR Gripper检测器

```bash
# 基础训练（50 epochs）
python3 train_detr_gripper.py --epochs 50 --batch-size 4 --gpu 0

# 调整学习率
python3 train_detr_gripper.py --epochs 50 --batch-size 4 --lr 5e-5 --gpu 0
```

**训练配置：**
- 架构：facebook/detr-resnet-50
- 类别数：1（仅gripper）
- 优化器：AdamW (lr=1e-4, weight_decay=1e-4)
- 调度器：CosineAnnealingLR
- 数据划分：80% train / 20% val
- 数据增强：水平翻转

**输出：**
- `models/detr_gripper/best/` - 最佳验证loss模型
- `models/detr_gripper/final/` - 最终epoch模型

### 3. 运行完整视觉流程

```bash
# 单个episode
python3 vision_pipeline.py --episode 0 --gpu 0

# 批量处理（多GPU）
python3 vision_pipeline.py --all --gpu 0 1 2 3

# 跳过已处理
python3 vision_pipeline.py --all --gpu 0 --skip-existing

# 仅运行Molmo（调试用）
python3 vision_pipeline.py --episode 0 --molmo-only --gpu 0

# 仅运行DETR（调试用）
python3 vision_pipeline.py --episode 0 --detr-only --gpu 0
```

**输出格式：**
```json
{
  "episode_index": 0,
  "task": "Sort all toys into the plates with matching colors.",
  "seed_points": {
    "red toy": [320.5, 240.8],
    "red plate": [450.2, 380.1]
  },
  "object_tracks": {
    "red toy": [
      {"frame": 0, "cx": 320.5, "cy": 240.8},
      {"frame": 3, "cx": 322.1, "cy": 242.3}
    ]
  },
  "gripper_trace_2d": [
    {"frame": 0, "cx": 640.0, "cy": 360.0},
    {"frame": 1, "cx": 638.5, "cy": 358.2}
  ]
}
```

保存位置：`vision_cache/episode_XXXXXX.json`

### 4. 生成6层级标签

```bash
# 单个episode
python3 label_hierarchy.py --episode 0

# 批量处理
python3 label_hierarchy.py --all

# 使用视觉缓存（推荐）
python3 label_hierarchy.py --all --use-vision-cache
```

**6层级输出：**
1. **task** - 任务描述
2. **subtask** - 子任务分解
3. **gripper_trace** - Gripper轨迹（2D像素坐标）
4. **points** - 关键动作点
5. **atomic_motions** - 原子动作序列
6. **combinations** - 动作组合

## 模型说明

### Molmo-7B-D-0924
- **功能：** 首帧物体定位
- **输入：** RGB图像 + 文本提示（"Point to the red toy"）
- **输出：** `<point x="..." y="...">` 格式（百分比坐标）
- **模型路径：** `allenai/Molmo-7B-D-0924`

### SAM 2
- **功能：** 时序mask传播
- **输入：** 视频帧序列 + 首帧种子点
- **输出：** 每帧的分割mask（计算质心得到2D坐标）
- **模型路径：** `facebook/sam2-hiera-large`
- **采样率：** 每3帧采样1次（30fps → 10fps）

### DETR
- **功能：** Gripper检测
- **输入：** 单帧RGB图像
- **输出：** 边界框 → 质心坐标
- **置信度阈值：** 0.5
- **Fallback：** HSV颜色检测（当模型未训练时）

## 环境要求

```bash
# Python 3.10+
# PyTorch 2.6.0+cu124
# transformers 5.5.4
# timm 1.0.26

pip install transformers torch torchvision timm pandas opencv-python pillow
```

## 数据集路径

- **视频：** `/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS/videos/`
- **Parquet：** `/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS/data/`
- **元数据：** `/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS/meta/episodes.jsonl`

## 性能优化

### 多GPU并行
```bash
# 8 GPU并行处理
python3 vision_pipeline.py --all --gpu 0 1 2 3 4 5 6 7
```

### 采样率调整
修改 `vision_pipeline.py` 中的采样参数：
```python
# SAM2采样（默认每3帧）
sam2.track_objects(episode_idx, seed_points, sample_step=3)

# DETR采样（默认每帧）
detr.detect_episode(episode_idx, sample_step=1)
```

### 内存优化
- SAM2处理长视频时可能OOM，建议分段处理
- DETR batch_size根据GPU显存调整（4-8）

## 故障排查

### 网络隔离环境
Docker容器无网络访问时，模型已配置为离线模式：
- DETR使用本地配置初始化（无需下载）
- Molmo/SAM2需提前下载到共享缓存：`/mnt/vepfs01/output/cache/huggingface/hub/`

### HSV Fallback
DETR模型未训练时自动使用HSV检测：
```python
# 检测灰色金属gripper
hsv_range = ([0, 0, 30], [180, 60, 160])
roi = frame[h//3:, w//4:3*w//4]  # 下方中心区域
```

### 标注数据不足
建议至少100张标注图像，当前已有150张。如需更多：
```bash
python3 annotate_gripper.py --auto-sample --n-episodes 50 --frames-per-ep 5
```

## 论文参考

基于论文 "Steerable Vision-Language-Action Policies" 的数据生成方法：
- Molmo-7B用于物体定位（替代手工HSV检测）
- SAM2确保时序一致性（避免ID切换）
- DETR轻量化gripper检测（100张标注即可训练）

## 联系方式

问题反馈：klayzhou@example.com
