# Data Preparation Pipeline

## 文件结构

### 核心脚本
- `vision_pipeline.py` - 主视觉处理pipeline（Molmo + SAM2 + DETR）
- `detr_gripper_utils.py` - DETR gripper检测工具
- `prepare_dataset.py` - 数据集准备
- `label_hierarchy.py` - 标签层次定义
- `subtask_decompose.py` - 子任务分解

### 测试脚本
- `test_full_pipeline.py` - 完整pipeline测试（Molmo发现 → 定位 → SAM2跟踪）

### 模型目录
- `models/Molmo-7B-D-0924/` - Molmo本地模型（⚠️ 当前损坏）
- `models/sam2-hiera-large/` - SAM2本地模型（✅ 正常）
- `models/detr_gripper/` - DETR gripper检测模型

### 输出目录
- `viz_output/` - 可视化输出
- `vision_cache/` - 视觉处理缓存
- `archive/` - 归档的旧文件

## 已知问题

### Molmo本地模型损坏
**状态**: ❌ 无法正常生成文本

**症状**:
- 模型加载正常，但生成时只输出图像token（`<im_patch>`, `<im_col>`等）
- 解码后显示为 `*time* - *:space* - *:space*...` 重复pattern
- 所有定位任务返回 "not found"

**测试结果**:
```python
# 输入: "Point to the canned tea."
# 输出token: [151643, 152064, 152066, 152066, ...]
# 解码: "*time* - *:space* - *:space* - ..."
```

**可能原因**:
1. 模型权重文件损坏或不完整
2. modeling_molmo.py的修改破坏了生成逻辑（2026-04-20 15:15修改）
3. Config缺少关键参数（已尝试设置eos_token_id，无效）

**临时解决方案**:
使用在线模型 `allenai/Molmo-7B-D-0924`（vision_pipeline.py默认配置）

**长期解决方案**:
1. 重新下载本地模型权重
2. 或恢复modeling_molmo.py到原始版本
3. 或完全使用在线模型

### SAM2状态
**状态**: ✅ 正常工作

**配置**:
- 使用官方sam2==1.1.0库
- 本地checkpoint: `sam2.1_hiera_large_official.pt`
- Mask阈值已修复: `> 0.0`（SAM2返回raw logits，不是概率）

## 使用说明

### 完整Pipeline测试
```bash
python3 test_full_pipeline.py
```

注意：由于Molmo本地模型损坏，当前会使用fallback物体列表。

### Vision Pipeline（推荐）
```bash
# 单个episode
python3 vision_pipeline.py --episode 0 --gpu 0

# 批量处理
python3 vision_pipeline.py --all --gpu 0 1 2 3
```

Vision pipeline使用在线Molmo模型，可正常工作。

## 修改历史

### 2026-04-20
- 修复SAM2 mask阈值问题（0.5 → 0.0）
- 发现Molmo本地模型损坏
- 清理测试脚本和旧输出文件
- 创建此README文档
