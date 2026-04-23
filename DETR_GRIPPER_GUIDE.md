# DETR Gripper Detection with Keypoint Prediction

双夹爪检测模型，基于 DETR（Detection Transformer）并扩展了关键点预测功能。

## 功能特性

- **双夹爪检测**：同时检测左右夹爪的 bounding box
- **关键点预测**：预测夹爪的精确中心点（不是 bbox 几何中心）
- **时序平滑**：对视频流中的检测结果进行时序平滑，减少抖动
- **Web 标注工具**：可视化标注工具，支持 bbox 和 centroid 标注

## 环境要求

```bash
pip install torch torchvision transformers opencv-python pillow safetensors
```

## 快速开始

### 1. 数据标注

使用 Web 标注工具标注训练数据：

```bash
cd DETR_training_tools
python3 web_annotate.py
```

**标注流程：**
1. 在浏览器中打开 `http://localhost:5000`
2. 点击图片绘制 bbox（左键拖拽）
3. 按 `C` 键点击设置 centroid（夹爪中心点）
4. 按 `1` 设置为左夹爪，按 `2` 设置为右夹爪
5. 按 `S` 保存当前标注
6. 按 `D` 删除选中的标注

**标注数据格式：**
```json
{
  "images": [...],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, width, height],
      "centroid": [cx, cy],
      "area": 1234,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "left_gripper"},
    {"id": 2, "name": "right_gripper"}
  ]
}
```

### 2. 模型训练

#### 训练带关键点的 DETR 模型

```bash
cd DETR_training_tools

python3 train_detr_gripper_kp.py \
  --pretrained-path /path/to/detr-resnet-50 \
  --epochs 200 \
  --batch-size 8 \
  --lr 1e-5 \
  --kp-weight 5.0 \
  --gpu 0 \
  --freeze-backbone
```

**参数说明：**
- `--pretrained-path`: COCO 预训练的 DETR 模型路径
- `--epochs`: 训练轮数
- `--batch-size`: 批大小（单卡推荐 8）
- `--lr`: 学习率
- `--kp-weight`: 关键点 loss 权重（相对于检测 loss）
- `--freeze-backbone`: 冻结 backbone（小数据集推荐）

**训练输出：**
- Best 模型：`models/detr_gripper_kp/best/`
- Checkpoints：`models/detr_gripper_kp/checkpoint-{50,100,150,200}/`

#### 训练原始 DETR（不带关键点）

如果只需要 bbox 检测，不需要关键点：

```bash
python3 train_detr_gripper.py \
  --pretrained-path /path/to/detr-resnet-50 \
  --epochs 200 \
  --batch-size 8 \
  --lr 1e-5 \
  --gpu 0 \
  --freeze-backbone
```

### 3. 模型推理

#### 带关键点的推理（推荐）

```bash
cd DETR_training_tools

python3 test_detr_gripper_kp.py \
  --model-path ../models/detr_gripper_kp/best \
  --input /path/to/video.mp4 \
  --output-dir test_outputs/my_test \
  --threshold 0.5 \
  --gpu 0
```

**参数说明：**
- `--model-path`: 训练好的模型路径
- `--input`: 输入视频路径
- `--output-dir`: 输出目录
- `--threshold`: 检测置信度阈值
- `--video-stride`: 每 N 帧处理一次（默认 1）
- `--max-frames`: 最大处理帧数（用于快速测试）
- `--disable-temporal-smooth`: 禁用时序平滑

**时序平滑参数（高级）：**
```bash
--temporal-alpha 0.30                # EMA 平滑系数（越小越平滑）
--temporal-max-jump-ratio 0.12       # 最大跳跃比例
--temporal-high-conf-override 0.90   # 高置信度覆盖阈值
--temporal-hold-frames 3             # 丢失后保持帧数
--temporal-reacquire-score 0.75      # 重新捕获阈值
```

**输出文件：**
- 可视化视频：`output-dir/videos/video_name.mp4`
- 预测结果：`output-dir/predictions.json`

#### 原始 DETR 推理（不带关键点）

```bash
python3 test_detr_gripper.py \
  --model-path ../models/detr_gripper/best \
  --input /path/to/video.mp4 \
  --output-dir test_outputs/my_test \
  --threshold 0.5 \
  --gpu 0
```

### 4. Python API 使用

#### 带关键点的检测

```python
import sys
sys.path.append('/path/to/data_preparation')

from detr_gripper_utils_kp import DualGripperDETR, TemporalDetectionSmoother
import cv2

# 加载模型
detector = DualGripperDETR(
    model_path='models/detr_gripper_kp/best',
    device='cuda:0'
)

# 初始化时序平滑器（可选）
smoother = TemporalDetectionSmoother(
    class_names=['left_gripper', 'right_gripper'],
    alpha=0.30
)

# 读取视频
cap = cv2.VideoCapture('video.mp4')
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # 检测
    raw_prediction = detector.predict(frame, threshold=0.5)
    
    # 时序平滑（可选）
    prediction = smoother.update(raw_prediction)
    
    # 获取最佳检测
    left_gripper = prediction['best_by_class']['left_gripper']
    right_gripper = prediction['best_by_class']['right_gripper']
    
    if left_gripper:
        bbox = left_gripper['bbox_xyxy']  # [x1, y1, x2, y2]
        center = left_gripper['center_xy']  # [cx, cy] 关键点预测
        score = left_gripper['score']
        print(f"Left gripper: bbox={bbox}, center={center}, score={score:.3f}")

cap.release()
```

#### 预测结果格式

```python
prediction = {
    'image_size': {'width': 640, 'height': 480},
    'detections': [
        {
            'label_id': 0,
            'label_name': 'left_gripper',
            'score': 0.95,
            'bbox_xyxy': [100, 200, 180, 280],
            'center_xy': [140, 240],  # 关键点预测（不是 bbox 中心）
        },
        ...
    ],
    'best_by_class': {
        'left_gripper': {...},   # 最高分的左夹爪
        'right_gripper': {...},  # 最高分的右夹爪
    }
}
```

## 模型架构

### 关键点预测头

在 DETR 的基础上添加了一个轻量级的关键点预测头：

```
DETR Transformer
    ↓
last_hidden_state [B, num_queries, d_model]
    ↓
KeypointHead (2-layer MLP)
    ↓
keypoints [B, num_queries, 2]  # 归一化坐标 [0, 1]
```

**KeypointHead 结构：**
```python
nn.Sequential(
    nn.Linear(d_model, 256),
    nn.ReLU(),
    nn.Linear(256, 2),
    nn.Sigmoid()  # 输出归一化坐标
)
```

### 训练损失

```python
total_loss = detection_loss + kp_weight * keypoint_loss
```

- `detection_loss`: DETR 原始损失（分类 + bbox 回归）
- `keypoint_loss`: L1 损失，只对匹配的 query 计算
- `kp_weight`: 关键点损失权重（默认 5.0）

### 时序平滑

对视频流中的检测结果进行 EMA（指数移动平均）平滑：

```python
smoothed_bbox = alpha * current_bbox + (1 - alpha) * prev_bbox
smoothed_center = alpha * current_center + (1 - alpha) * prev_center
```

**平滑策略：**
1. **跟踪模式**：当前检测与上一帧距离小于阈值时，进行平滑
2. **重新捕获**：丢失多帧后，高置信度检测可以重新捕获
3. **保持模式**：短暂丢失时，保持上一帧的结果（分数衰减）
4. **拒绝模式**：跳跃过大或置信度过低时，拒绝当前检测

## 文件结构

```
data_preparation/
├── DETR_training_tools/
│   ├── annotations/
│   │   ├── gripper_annotations.json        # 标注数据
│   │   ├── gripper_annotations_backup.json # 备份
│   │   └── images/                         # 训练图片
│   ├── train_detr_gripper_kp.py           # 关键点训练脚本
│   ├── train_detr_gripper.py              # 原始训练脚本
│   ├── test_detr_gripper_kp.py            # 关键点推理脚本
│   ├── test_detr_gripper.py               # 原始推理脚本
│   └── web_annotate.py                    # Web 标注工具
├── detr_gripper_utils_kp.py               # 关键点工具类
├── detr_gripper_utils.py                  # 原始工具类
└── models/
    ├── detr-resnet-50/                    # COCO 预训练模型
    ├── detr_gripper_kp/                   # 关键点模型
    └── detr_gripper/                      # 原始模型
```

## 常见问题

### Q: 关键点在 bbox 外乱飞？
A: 这是推理时 query 索引错误导致的。确保使用最新的 `detr_gripper_utils_kp.py`，它正确实现了 query 索引匹配。

### Q: 检测结果抖动严重？
A: 启用时序平滑（默认开启）。可以调整 `--temporal-alpha` 参数（越小越平滑，但延迟越大）。

### Q: 训练时显存不足？
A: 减小 `--batch-size`（推荐 4-8），或使用 `--freeze-backbone` 冻结 backbone。

### Q: 如何使用自己的预训练模型？
A: 将 COCO 预训练的 DETR 模型下载到本地，然后在 `config.json` 中添加：
```json
{
  "use_pretrained_backbone": false,
  "use_timm_backbone": true
}
```

### Q: 关键点和 bbox 中心有什么区别？
A: bbox 中心是 `(x1+x2)/2, (y1+y2)/2`，是几何中心。关键点是模型预测的夹爪真实中心点，通常更接近夹爪的功能中心（如夹持点）。

## 性能指标

在测试集上的表现（200 epochs，368 张训练图片）：

- **检出率**：~99% (3368/3380 帧)
- **推理速度**：~5 FPS (单卡 GPU，含时序平滑)
- **关键点精度**：平均误差 < 10 像素（640x480 分辨率）

## 引用

基于 Facebook Research 的 DETR 模型：
```
@inproceedings{carion2020end,
  title={End-to-end object detection with transformers},
  author={Carion, Nicolas and Massa, Francisco and Synnaeve, Gabriel and Usunier, Nicolas and Kirillov, Alexander and Zagoruyko, Sergey},
  booktitle={European conference on computer vision},
  pages={213--229},
  year={2020},
  organization={Springer}
}
```

## License

MIT License
