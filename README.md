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
