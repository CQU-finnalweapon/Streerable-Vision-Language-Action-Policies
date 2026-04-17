# Vision-Based Label Hierarchy Pipeline

基于 "Steerable Vision-Language-Action Policies" 论文的视觉处理流程，用于 Sort_out_toy_UDAS 数据集的6层级标签生成。

## 项目结构

```
data_preparation/
├── DETR_training_tools/          # DETR训练工具集
│   ├── sample_training_frames.py    # 从40个数据集采样训练帧
│   ├── resize_training_frames.py    # 统一resize到640x480
│   ├── web_annotate.py              # Web标注工具（拖拽画框）
│   ├── annotate_gripper.py          # 自动HSV标注（不推荐）
│   ├── manual_annotate.py           # CLI标注工具
│   ├── train_detr_gripper.py        # DETR训练脚本
│   └── training_frames/             # 195张训练图片（640x480）
├── annotations/
│   ├── gripper_annotations.json     # COCO格式标注
│   └── images/                      # 标注图像
├── test_vision_viz.py               # Molmo + SAM2可视化测试脚本
├── vision_pipeline.py               # 完整视觉流程（Molmo+SAM2+DETR）
├── label_hierarchy.py               # 6层级标签生成
├── prepare_dataset.py               # 数据集准备工具
├── subtask_decompose.py             # 子任务分解
└── README.md
```

## 架构概览

采用三模型级联架构：

1. **Molmo-7B-D-0924** - 首帧物体定位（2D像素坐标）
2. **SAM 2** - 时序mask传播（跨帧一致性）
3. **DETR** - 双夹爪检测器（左臂 + 右臂，2D像素坐标）

输出格式：PaliGemma `<loc>` token序列（2D像素坐标）

## 训练数据集

DETR训练数据覆盖4种夹爪类型，共40个数据集路径，每个路径随机抽取1段视频的5帧，共195张图片（已统一resize到640x480）。

### 数据采样

```bash
cd DETR_training_tools

# 从40个路径中采样195张图片
python3 sample_training_frames.py

# 统一resize到640x480
python3 resize_training_frames.py
```

输出目录：`DETR_training_tools/training_frames/`
元数据：`DETR_training_tools/training_frames/sampling_metadata.json`

### 数据来源（40个路径）

**旧夹爪（10个）**
- `202510_all_WB/20250918_Snacks_PlaceOnSnackTable_V1_Moz1WB`
- `202510_all_base/20251103_VLN_PushChair_office_V4_Moz1Base_1103`
- `202510_all_base/20251104_VLN_LightUp_Moz1Base_1103`
- `insert/20251217_insert_series_836_840_864_886_893`
- `InsertStrawIntoBottle/20250728_moz1_Y_multi_task_insert_straw_into_bottle_p2`
- `InsertStrawIntoBottle/20250728_moz1_Y_multi_task_insert_straw_into_bottle_p4`
- `Microwave/20251013_Microwave_artificial_dagger_Moz1WB`
- `Microwave/20251027_Microwave_putandtake_v2_Moz1WB_repull`
- `OpenUmbrella/20250827_OpenUmbrella_moz1`
- `OrganizePencilCase/20250902_OrganizePencilCase_PutItemsInCase_Moz1`

**旧夹爪UDAS（10个）**
- `OpenPen/20250827_OpenPen_HRPI2`
- `oldscene/20251212_oldscene_test_exploratory_HRPI`
- `newscene/20251209_newscene_exploratory_HRPI_6k_annotated`
- `InsertFlower/20250826_InsertFlower_HRPI2`
- `insert/20251013to17_insert_HRPI`
- `HeightGenralization/20250901_HeightGenralization_PickPlace hrpi-dc04_hrpi2`
- `HeightGenralization/20250901_HeightGenralization_PickPlace hrpi-dc16_hrpi2`
- `exploratory/20251128_exploratory_HRPI_480p_raw_v1`
- `FoldClothes/20250813_FoldClothes_Adjust_HRPI`（路径异常，已跳过）
- `202510_finetune/20251021to27_insert_HRPI`

**新夹爪（10个）**
- `/mnt/vepfs01/output/klayzhou/datasets/20260330_basketball_NewGripper_Moz1WB`
- `/mnt/vepfs01/output/klayzhou/datasets/DrawerPNP/20260316_DrawerPNP_NewGripper_Moz1WB`
- `/mnt/vepfs01/output/klayzhou/datasets/PickPlaceEverything_Moz1` (chunk-000/001/002)
- `/mnt/vepfs01/output/klayzhou/datasets/PickPlaceONLY_Moz1`
- `/mnt/vepfs01/output/klayzhou/datasets/splitplate4/20260312_splitplate_UDAS`
- `/mnt/vepfs01/output/klayzhou/datasets/PickPlaceONLY_Moz1_cjb`
- `TossToyIntoBox/20251204_TossToyIntoBox_Toss_Moz1WB`
- `ToggleZipLamp/20250807_ToggleZipLamp_moz1_p1`

**新夹爪UDAS（10个）**
- `/mnt/vepfs01/output/klayzhou/datasets/20260330_BlockSorting_UDAS`
- `/mnt/vepfs01/output/klayzhou/datasets/PickPlaceEverything_UDAS` (chunk-000/001)
- `/mnt/vepfs01/output/klayzhou/datasets/SkewerFruit_UDAS`
- `/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS`
- `/mnt/vepfs01/output/klayzhou/datasets/Splitplate_all_UDAS`
- `UDAS_raw/3588_MovePickPlace_filtered`
- `UDAS_raw/Peninpenhold`
- `UDAS_raw/VLNSandbag_world`
- `UDAS_raw/WipeTable_give_z`

## 使用流程

### 1. Gripper数据标注

> **强烈建议使用手动标注（`web_annotate.py`）**
>
> 自动HSV检测准确率极低，夹爪颜色与背景相近无法可靠区分。
> **请勿依赖自动标注结果直接训练DETR。**

#### 推荐：Web手动标注（拖拽画框，双夹爪）

```bash
# 在服务器上启动
cd DETR_training_tools
python3 web_annotate.py

# 本地浏览器通过SSH隧道访问
ssh -L 5000:localhost:5000 <your-server>
# 然后打开 http://localhost:5000
```

**标注流程（每帧）：**
1. 按 `L` 切换到左夹爪模式（蓝色）→ 在图像上**拖拽**画出左夹爪边界框
2. 按 `R` 切换到右夹爪模式（红色）→ 拖拽画出右夹爪边界框
3. 拖动框体可移动位置，拖动角点/边缘可调整大小
4. 按 `S` 保存 | `N` 跳过 | `C` 清除 | `Del` 删除选中框

**COCO类别：**
- `category_id=1` → `left_gripper`（左臂夹爪）
- `category_id=2` → `right_gripper`（右臂夹爪）

**输出：**
- `annotations/gripper_annotations.json` - COCO格式标注
- `annotations/images/` - 标注图像（PNG格式）

#### 备用：自动采样（仅用于快速验证，不推荐用于训练）

```bash
cd DETR_training_tools
# 自动采样 + HSV检测（准确率低，需人工复核）
python3 annotate_gripper.py --auto-sample --n-episodes 30 --frames-per-ep 5
```

### 2. 训练DETR双夹爪检测器

```bash
cd DETR_training_tools

# 基础训练（50 epochs）
python3 train_detr_gripper.py --epochs 50 --batch-size 4 --gpu 0

# 调整学习率
python3 train_detr_gripper.py --epochs 50 --batch-size 4 --lr 5e-5 --gpu 0
```

**训练配置：**
- 架构：DETR + ResNet-50 backbone（本地初始化，无需网络）
- 类别数：**2**（class 1=left_gripper，class 2=right_gripper）
- 优化器：AdamW (lr=1e-4, weight_decay=1e-4)
- 调度器：CosineAnnealingLR
- 数据划分：80% train / 20% val
- 数据增强：水平翻转（同步更新bbox坐标）
- 建议标注量：**每类至少50张**（共100张以上）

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
  "gripper_trace_2d": {
    "left":  [{"frame": 0, "cx": 580.0, "cy": 360.0}, ...],
    "right": [{"frame": 0, "cx": 700.0, "cy": 355.0}, ...]
  }
}
```

保存位置：`vision_cache/episode_XXXXXX.json`

### 4. 运行可视化测试

`test_vision_viz.py` 用于单独验证 Molmo 首帧定位和 SAM2 跟踪效果，并将结果直接保存为 PNG。

```bash
# 仅运行 Molmo 首帧定位
python3 test_vision_viz.py --gpu 0 --molmo-only

# 使用已有 seed points 仅运行 SAM2
python3 test_vision_viz.py --gpu 0 --sam-only --seed-json viz_output/molmo_seed_points.json

# 完整流程
python3 test_vision_viz.py --gpu 0
```

**输出：**
- `viz_output/molmo_ep000000_frame0.png` - Molmo 首帧定位可视化
- `viz_output/molmo_seed_points.json` - Molmo 输出的种子点
- `viz_output/sam2_ep000000_frameXXXX.png` - SAM2 多帧跟踪可视化
- `viz_output/sam2_tracks.json` - SAM2 轨迹结果

**说明：**
- 脚本默认读取本地模型目录 `models/Molmo-7B-D-0924` 和 `models/sam2-hiera-large`
- 若 CUDA 不可用，会自动回退到 CPU；SAM2 可运行，但 Molmo 7B 在 CPU 上会非常慢
- 当前脚本兼容离线环境，不依赖 Hugging Face 在线下载

### 5. 生成6层级标签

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
3. **gripper_trace** - 双夹爪轨迹（left/right各自的2D像素坐标序列）
4. **points** - 关键动作点
5. **atomic_motions** - 原子动作序列
6. **combinations** - 动作组合

## 模型说明

### Molmo-7B-D-0924
- **功能：** 首帧物体定位
- **输入：** RGB图像 + 文本提示（"Point to the red toy"）
- **输出：** `<point x="..." y="...">` 格式（百分比坐标）
- **本地模型路径：** `models/Molmo-7B-D-0924`

### SAM 2
- **功能：** 时序mask传播
- **输入：** 视频帧序列 + 首帧种子点
- **输出：** 每帧的分割mask（计算质心得到2D坐标）
- **本地模型路径：** `models/sam2-hiera-large`
- **采样率：** 每3帧采样1次（30fps → 10fps）

### DETR（双夹爪）
- **功能：** 同时检测左右两个夹爪
- **输入：** 单帧RGB图像
- **输出：** `{"left": (cx, cy), "right": (cx, cy)}`（每帧各自的质心坐标）
- **类别：** class 1=left_gripper，class 2=right_gripper
- **置信度阈值：** 0.5
- **Fallback：** HSV颜色检测（当模型未训练时，按x坐标分配左右）

## 环境要求

```bash
# Python 3.10+
# PyTorch 2.9.1+cu128
# transformers 4.57.6
# timm 1.0.26

pip install transformers torch torchvision timm pandas opencv-python pillow flask
```

## 数据集路径

- **视频：** `/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS/videos/`
- **Parquet：** `/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS/data/`
- **元数据：** `/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS/meta/episodes.jsonl`
- **相机名称：** `cam_high`、`cam_left_wrist`、`cam_right_wrist`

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
- DETR使用本地 `DetrConfig` 初始化（无需下载权重）
- Molmo/SAM2需提前放到本地模型目录：`data_preparation/models/`

### HSV Fallback
DETR模型未训练时自动使用HSV检测（仅供调试，精度低）：
```python
# 检测灰色金属gripper，按x坐标分配左右
hsv_range = ([0, 0, 30], [180, 60, 160])
roi = frame[h//3:, w//4:3*w//4]  # 下方中心区域
# 最大两个blob：x较小的为left，x较大的为right
```

### 标注质量
- **不要使用自动HSV标注结果直接训练**，准确率极低
- 建议通过 `web_annotate.py` 进行全手动标注
- 每个episode至少标注5帧，覆盖pick/place的不同阶段
- 确保左右夹爪都有足够的标注样本（各50张以上）

## 论文参考

基于论文 "Steerable Vision-Language-Action Policies" 的数据生成方法：
- Molmo-7B用于物体定位（替代手工HSV检测）
- SAM2确保时序一致性（避免ID切换）
- DETR轻量化双夹爪检测（手动标注100张即可训练）

## 联系方式

问题反馈：klayzhou@spirit-ai.com
