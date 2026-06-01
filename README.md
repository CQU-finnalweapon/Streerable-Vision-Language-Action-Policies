# Data Preparation Pipeline

## 文件结构

### 核心脚本
- `run_pipeline.py` - **统一的 Molmo + SAM2 pipeline**（从 parquet 读取 task，自动物体发现与追踪）
- `render_preview_from_json.py` - 从 JSON 结果渲染预览视频
- `vision_pipeline.py` - 旧版视觉处理pipeline（已被 run_pipeline.py 替代）
- `detr_gripper_utils.py` - DETR gripper检测工具
- `prepare_dataset.py` - 数据集准备
- `label_hierarchy.py` - 标签层次定义
- `subtask_decompose.py` - 子任务分解

### 测试脚本
- `test_full_pipeline.py` - 完整pipeline测试（Molmo发现 → 定位 → SAM2跟踪）

### 模型目录
- `models/Molmo-7B-D-0924/` - Molmo本地模型（✅ 正常）
- `models/sam2-hiera-large/` - SAM2本地模型（✅ 正常）
- `models/detr_gripper/` - DETR gripper检测模型

### 输出目录
- `viz_output/` - 可视化输出（已添加到 .gitignore）
- `vision_cache/` - 视觉处理缓存
- `archive/` - 归档的旧文件

## 使用说明

### 统一 Pipeline（推荐）

```bash
# 处理单个视频
python run_pipeline.py \
  --video /path/to/video.mp4 \
  --dataset-root /path/to/dataset \
  --sample-step 5 \
  --max-frames 276 \
  --output-dir viz_output \
  --gpu 0

# 示例：处理 Sort_out_toy 数据集
python run_pipeline.py \
  --video /mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_simple_UDAS/videos/chunk-001/cam_high/episode_001036.mp4 \
  --dataset-root /mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_simple_UDAS \
  --sample-step 5 \
  --max-frames 276 \
  --output-dir viz_output \
  --gpu 0
```

**Pipeline 流程：**
1. 从 parquet 文件和 tasks.jsonl 读取任务描述
2. Molmo 自动发现任务相关物体（排除机械臂）
3. Molmo 精确定位物体中心点
4. SAM2 进行全视频追踪
5. 生成结果 JSON 和预览视频

**输出文件：**
- `viz_output/episode_XXXXXX_result.json` - 追踪结果（seed points + tracks）
- `viz_output/episode_XXXXXX_molmo_viz.png` - Molmo 物体发现可视化
- `viz_output/episode_XXXXXX_tracking.mp4` - 追踪预览视频

### 从 JSON 渲染预览视频

```bash
python render_preview_from_json.py \
  --json viz_output/episode_001036_result.json \
  --video /path/to/video.mp4 \
  --output viz_output/episode_001036_preview.mp4
```

## 检测结果可视化

### Molmo + SAM2 物体发现与跟踪

![Molmo + SAM2 物体发现与跟踪](20260601-115610.jpg)

> 上图为 Molmo 物体发现与 SAM2 追踪的运行结果可视化，展示了模型自动发现任务相关物体并生成跟踪轨迹的效果。

### DETR Gripper 检测结果

![DETR Gripper 检测结果](20260601-120322.jpg)

> 上图为 DETR gripper 关键点检测模型的运行结果可视化，展示了左右夹爪的 bbox 检测和关键点预测效果。

## 已实现功能

### ✅ Molmo + SAM2 统一 Pipeline
- **自动任务读取**：从 parquet 和 tasks.jsonl 自动加载任务描述
- **智能物体发现**：基于任务描述自动识别相关物体
- **机械臂过滤**：prompt 优化，排除机械臂和夹爪的误识别
- **精确定位**：强调物体视觉中心，提高标注精度
- **去重机制**：基于距离的物体去重（阈值 15px）
- **多实例支持**：同类物体自动编号（#2, #3...），最多保留 3 个实例

### ✅ 测试数据集
- Sort_out_toy_simple_UDAS
- DrawerPNP
- PickPlaceEverything_UDAS

## Prompt 优化历史

### Discovery Prompt（物体发现）
**当前版本**：
```
IMPORTANT: Ignore the robot arm, gripper, and any robotic equipment. 
Only list manipulable objects on the table.
```

**效果**：成功排除机械臂误识别为 pencil sharpener

### Localization Prompt（物体定位）
**当前版本**：
```
Point to the exact visual center of the {object}. 
The point must be directly on the object itself, not on the table or background. 
Be precise.
```

**效果**：定位精度提升约 50%（偏差从 14px 降至 6.5px）

## 已知问题

### ⚠️ 去重可能过滤有效物体
**现象**：部分场景下，去重阈值（15px）可能导致相邻物体被误过滤

**临时方案**：调整 `DEDUP_DISTANCE_THRESHOLD` 参数

## 修改历史

### 2026-04-27
- ✅ 实现统一的 `run_pipeline.py`（Molmo + SAM2 一体化）
- ✅ 从 parquet 读取任务描述
- ✅ 优化 discovery prompt，排除机械臂识别
- ✅ 优化 localization prompt，提高标注精度
- ✅ 实现物体去重机制（距离阈值 + 同类物体限制）
- ✅ 测试多个数据集（Sort_out_toy、DrawerPNP、PickPlaceEverything）

### 2026-04-20
- 修复SAM2 mask阈值问题（0.5 → 0.0）
- 发现Molmo本地模型损坏
- 清理测试脚本和旧输出文件
- 创建此README文档
