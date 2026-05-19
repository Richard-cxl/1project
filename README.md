# LED 板叠放计数工具

基于计算机视觉的灯板/PCB板层叠计数工具。通过检测堆叠物品侧面的亮度暗隙，实现自动计数。

## 功能

- **单张图片计数** — 自动或手动选择 ROI，检测堆叠缝隙
- **批量处理** — 遍历文件夹图片，结果导出 CSV
- **GUI 交互** — 三种算法模式：Edge / ML(LR) / YOLO+Edge
- **实时视频** — 调用摄像头实时检测
- **数据集工具** — 标注、伪标签生成、YOLO 训练

## 脚本说明

| 文件 | 说明 |
|---|---|
| `led_counter.py` | 基础版本，支持单张和批量模式 |
| `led_counter_gui.py` | GUI 版，三算法可选，交互微调 |
| `stack_counter.py` | 通用叠放计数工具，多算法（边缘/投影/FFT） |
| `board_counter.py` | PCB/灯板计数（简化版） |
| `board_counter_drag.py` | 拖拽式交互界面 |
| `realtime.py` | 实时视频流检测 |
| `visual_counter.py` | 可视化计数分析 |
| `train_yolo.py` | YOLO 模型训练 |
| `train_full.py` | 完整训练流水线 |
| `prepare_dataset.py` | 数据集准备工具 |
| `gen_pseudo_labels.py` | 伪标签生成（半监督） |
| `review_labels.py` | 标注结果审查 |
| `build_feature_lib.py` | 特征库构建 |

## 快速开始

```bash
# 安装依赖
pip install opencv-python numpy matplotlib scipy scikit-learn

# 单张图片计数
python led_counter.py 图片.jpg

# 批量处理文件夹
python led_counter.py ./images/

# GUI 模式
python led_counter_gui.py

# 实时视频
python realtime.py
```

## 依赖

- Python 3.8+
- opencv-python, numpy, matplotlib, scipy, scikit-learn
- (可选) ultralytics — YOLO 训练

## 算法原理

1. 预处理：灰度化 + 光照归一化（CLAHE）
2. 边缘增强：Sobel / Canny 提取水平边缘
3. 水平投影：统计每行边缘强度，生成投影曲线
4. 波峰检测：自适应阈值 + 最小间距过滤，定位每块板子
5. 后处理：合并/过滤假峰，可视化标注

适用于 PCB、灯板、瓷砖、纸张等平行堆叠物品的自动计数。

---

## 技术路线对比 — RF-DETR 两阶段方案（同事方案）

### 概述

当前方案（手工特征 + 线性回归）精度约 **95%**，在受限场景（固定光照、已知堆叠方向）下可用。

同事提出的 **RF-DETR 两阶段方案** 精度达到 **~99%**，4% 的差距来自手工特征在信息提取中的固有信息损失。

### 架构

```
输入图片
  │
  ▼
┌─────────────────────┐
│ Stage 1: slice-top  │  ← RF-DETR Nano（DINOv2 backbone）
│    定位堆叠顶部区域  │     检测 top 边缘，裁剪 ROI
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Stage 2: slice-piece│  ← RF-DETR SegMedium（DINOv2 backbone）
│    精细分割每块板子  │     语义分割 → 计数
└─────────────────────┘
```

### 为什么选 RF-DETR

| 对比项 | YOLOv11-seg | RF-DETR （Roboflow）|
|---|---|---|
| 架构 | CNN + NMS | DINOv2 backbone + Deformable DETR + NAS |
| 密集物体 | NMS 杀死重叠框 ❌ | 端到端无 NMS ✅ |
| 特征泛化 | 数据驱动，需大量标注 | DINOv2 预训练，**小样本泛化强** |
| 工程落地 | 生态成熟 | Roboflow 训练部署一体 |
| 适用场景 | 通用分割 | **密集层叠计数最优解** |

### 两阶段设计优势

1. **隔离复杂度** — Stage 1 只做「顶部在哪」，Stage 2 只做「每块板的边界在哪」，各用小模型即可
2. **降低标注成本** — Stage 1 只需标注 top 边缘，Stage 2 在裁剪 ROI 上做分割，背景干扰最小化
3. **精度保障** — 先定位再分割，避免全局搜索的假阳性

### 硬件方案

| 部件 | 型号/规格 |
|---|---|
| 相机 | 海康 MV-CH120-UM（黑白，120万像素）|
| 镜头 | 16mm 焦距 |
| 光源 | 850nm 红外背光板（30×30mm）|
| 滤光片 | 850nm 窄带滤光片（镜头前安装）|
| 遮光盒 | L型钣金盒，内贴哑光黑植绒，开 30×6mm 窗口 + φ18mm 相机孔 |
| 支架 | 2020 铝型材 |
| 总成本 | ~¥3100 |

> 红外背光 + 窄带滤光片 = 几乎消除环境光干扰，是 99% 精度的硬件基础。

### 学习与复用

- **大图切 ROI** — 缝隙检测/缺陷检测/细胞计数场景通用技巧
- **两阶段隔离复杂度** — 定位 + 精细检测各自用小模型，不互相干扰
- **端到端 > 手工特征** — DINOv2 自带语义理解，手工只能提取预设特征
- **标注量决定天花板** — 积累 200+ 张数据后，可尝试全模型微调
