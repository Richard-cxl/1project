#!/usr/bin/env python3
"""
Stack Counter — 紧密排列层叠物体计数工具
======================================
专为以下场景设计:
  - 一叠 A4 纸/名片/纸板计数
  - PCB 板堆叠计数
  - 瓷砖/板材叠放计数
  - 任何平行排列、间隙很薄的层叠物体

核心算法流:
  1. 预处理 (灰度 + 直方图均衡化 + 去噪)
  2. 水平边缘增强 (Sobel / Canny / 形态学梯度)
  3. 水平投影直方图
  4. 自适应波峰检测 (动态阈值 + 最小距离)
  5. 后过滤 (合并相邻峰、去除假峰)

使用:
  python stack_counter.py <image>
  python stack_counter.py <image> --method fft       # FFT 频谱分析法
  python stack_counter.py <image> --roi 100:500,200:800  # 指定 ROI
  python stack_counter.py <image> --save result.png

依赖:
  pip install opencv-python numpy matplotlib scipy
"""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────
#  核心工具函数
# ──────────────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def parse_roi(roi_str: Optional[str], h: int, w: int) -> Tuple[slice, slice]:
    """解析 ROI，支持格式: 'y1:y2,x1:x2' 或 'y1:y2' 或 None"""
    if roi_str is None:
        return slice(0, h), slice(0, w)
    parts = roi_str.split(",")
    y_part = parts[0]
    x_part = parts[1] if len(parts) > 1 else f"0:{w}"

    def _parse(s: str, default_end: int) -> slice:
        if ":" in s:
            a, b = s.split(":", 1)
            start = int(a) if a.strip() else 0
            end = int(b) if b.strip() else default_end
            return slice(start, end)
        return slice(0, default_end)

    return _parse(y_part, h), _parse(x_part, w)


def _imshow_cv(img: np.ndarray, title: str = "Preview", scale: float = 0.8):
    """cv2 弹窗预览 (RGB → BGR)"""
    h, w = img.shape[:2]
    disp = cv2.resize(img, None, fx=scale, fy=scale)
    cv2.imshow(title, cv2.cvtColor(disp, cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


# ──────────────────────────────────────────────────────────────────
#  波峰检测 (自适应)
# ──────────────────────────────────────────────────────────────────

def find_peaks_adaptive(signal: np.ndarray,
                        min_dist: int = 5,
                        prominence_ratio: float = 0.15,
                        min_height_ratio: float = 0.08) -> List[int]:
    """
    自适应 1D 波峰检测:
      - prominence_ratio: 峰相对于局部邻域的突出度 (0~1)
      - min_height_ratio: 峰高相对于全局最大值的比例
    """
    n = len(signal)
    if n < 3:
        return []

    signal = signal.astype(np.float64)
    # 平滑
    kernel_size = max(3, min_dist // 2 * 2 + 1)
    smoothed = cv2.GaussianBlur(signal.reshape(-1, 1), (1, kernel_size), 0).ravel()

    max_val = smoothed.max()
    if max_val == 0:
        return []

    min_height = max_val * min_height_ratio
    candidates: List[Tuple[int, float]] = []

    for i in range(1, n - 1):
        if smoothed[i] > smoothed[i - 1] and smoothed[i] >= smoothed[i + 1]:
            if smoothed[i] >= min_height:
                candidates.append((i, smoothed[i]))

    if not candidates:
        return []

    # 按高度排序，从最高的峰开始做非极大值抑制
    candidates.sort(key=lambda x: -x[1])
    selected: List[int] = []
    for idx, height in candidates:
        # 检查是否离所有已选峰都足够远
        too_close = False
        to_remove: List[int] = []
        for s in selected:
            if abs(idx - s) < min_dist:
                if height > smoothed[s]:
                    to_remove.append(s)
                else:
                    too_close = True
        if too_close:
            continue
        # 移除被替换的峰
        for s in to_remove:
            selected.remove(s)
        selected.append(idx)

    selected.sort()
    return selected


def find_peaks_scipy(signal: np.ndarray,
                     min_dist: int = 5,
                     rel_height: float = 0.3,
                     prominence: Optional[float] = None) -> List[int]:
    """基于 scipy.signal.find_peaks 的波峰检测（回退）"""
    try:
        from scipy.signal import find_peaks
        kw = dict(distance=min_dist, rel_height=rel_height)
        if prominence is not None:
            kw["prominence"] = prominence
        peaks, _ = find_peaks(signal, **kw)
        return list(peaks)
    except ImportError:
        return find_peaks_adaptive(signal, min_dist, rel_height * 0.5)


# ──────────────────────────────────────────────────────────────────
#  方法 1: 边缘检测 + 水平投影 (主力方法)
# ──────────────────────────────────────────────────────────────────

def edge_projection_count(
    img_rgb: np.ndarray,
    # 预处理
    clahe_clip: float = 2.0,
    denoise: bool = True,
    # 边缘检测
    edge_mode: str = "gradient",  # "canny", "gradient", "morph"
    canny_low: int = 30,
    canny_high: int = 100,
    # 投影
    projection_blur: int = 3,
    # 波峰检测
    min_dist: Optional[int] = None,
    prominence_ratio: float = 0.12,
    min_height_ratio: float = 0.05,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    边缘检测 + 水平投影 + 波峰计数 — 专为层叠物体优化

    返回: (count, projection_signal, visualization_image)
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # ── 1. CLAHE 增强对比度 ──
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # ── 2. 去噪 ──
    if denoise:
        enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=30, sigmaSpace=10)

    # ── 3. 边缘检测 ──
    if edge_mode == "canny":
        edges = cv2.Canny(enhanced, canny_low, canny_high)
        # 强调水平边缘
        sobel_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
        horizontal_edges = np.abs(sobel_y).astype(np.uint8)
        _, horizontal_edges = cv2.threshold(horizontal_edges, 30, 255, cv2.THRESH_BINARY)
        # 合并
        edges = cv2.bitwise_or(edges, horizontal_edges)

    elif edge_mode == "gradient":
        # 只检测水平方向的强梯度（即垂直方向上灰度变化明显的线）
        sobel_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.abs(sobel_y).astype(np.uint8)
        # 自适应阈值
        mean_grad = grad.mean()
        std_grad = grad.std()
        thresh_val = max(20, int(mean_grad + 1.5 * std_grad))
        _, edges = cv2.threshold(grad, thresh_val, 255, cv2.THRESH_BINARY)

    elif edge_mode == "morph":
        # 形态学梯度：膨胀-腐蚀 → 突出边缘
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        dilated = cv2.dilate(enhanced, kernel, iterations=1)
        eroded = cv2.erode(enhanced, kernel, iterations=1)
        grad = cv2.subtract(dilated, eroded)
        _, edges = cv2.threshold(grad, 20, 255, cv2.THRESH_BINARY)

    else:
        raise ValueError(f"不支持的 edge_mode: {edge_mode}")

    # ── 4. 形态学操作强化水平线 ──
    # 水平方向的闭运算连接断开的缝隙
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_h, iterations=1)
    # 垂直方向的开运算去除孤立噪点
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_v, iterations=1)

    # ── 5. 水平投影 ──
    projection = edges.sum(axis=1).astype(np.float64)

    # 投影平滑
    if projection_blur > 1 and projection_blur % 2 == 1:
        projection = cv2.GaussianBlur(projection.reshape(-1, 1),
                                      (1, projection_blur), 0).ravel()

    # 归一化到 [0, 100]
    p_min, p_max = projection.min(), projection.max()
    if p_max > p_min:
        projection_norm = (projection - p_min) / (p_max - p_min) * 100
    else:
        projection_norm = projection.copy()

    # ── 6. 自适应波峰检测 ──
    if min_dist is None:
        min_dist = max(3, h // 200)

    peaks = find_peaks_adaptive(
        projection_norm,
        min_dist=min_dist,
        prominence_ratio=prominence_ratio,
        min_height_ratio=min_height_ratio,
    )

    # 也用 scipy 做一次对比（如果可用）
    peaks_scipy = find_peaks_scipy(
        projection_norm,
        min_dist=min_dist,
        rel_height=0.3,
    )

    # 选择峰更多的结果（通常更准确）
    count = max(len(peaks), len(peaks_scipy)) if peaks_scipy else len(peaks)
    # 但 scipy 的峰通常更可靠
    if peaks_scipy and len(peaks_scipy) >= len(peaks):
        final_peaks = peaks_scipy
    else:
        final_peaks = peaks
    count = len(final_peaks)

    # ── 7. 可视化 ──
    vis = _build_visualization(
        img_rgb, gray, enhanced, edges,
        projection_norm, final_peaks, count,
    )

    return count, projection_norm, vis


# ──────────────────────────────────────────────────────────────────
#  方法 2: FFT 频谱分析 (周期性密集排列)
# ──────────────────────────────────────────────────────────────────

def fft_period_count(
    img_rgb: np.ndarray,
    freq_range: Tuple[float, float] = (0.01, 0.5),
    min_dist: int = 3,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    利用 FFT 频谱分析找出周期性 → 推算数量

    适用: 密集且均匀排列的层叠物体，
          当边缘投影的峰难以分离时，FFT 可提供稳健的间距估计

    原理:
      1. 水平投影信号
      2. FFT 频谱
      3. 找到主频 → 换算成间距 → 总高/间距 ≈ 数量
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # 增强
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=30, sigmaSpace=10)

    # 水平边缘
    sobel_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.abs(sobel_y)

    # 水平投影
    projection = grad.sum(axis=1).astype(np.float64)
    projection = (projection - projection.min()) / (projection.max() - projection.min() + 1e-6)

    # 去除直流分量
    signal = projection - projection.mean()

    # 加窗
    window = np.hanning(len(signal))
    signal_windowed = signal * window

    # FFT
    n = len(signal)
    fft_vals = np.fft.rfft(signal_windowed)
    freqs = np.fft.rfftfreq(n)

    # 功率谱
    power = np.abs(fft_vals) ** 2

    # 只关注指定频率范围
    low_idx = max(1, int(freq_range[0] * n))
    high_idx = min(len(power), int(freq_range[1] * n))
    power_segment = power[low_idx:high_idx].copy()
    freqs_segment = freqs[low_idx:high_idx]

    # 找主频
    if power_segment.sum() == 0:
        return 0, power, np.zeros_like(gray)

    # 找前几个峰
    peak_candidates = find_peaks_adaptive(power_segment, min_dist=3,
                                           prominence_ratio=0.2)
    if not peak_candidates:
        return 0, power, np.zeros_like(gray)

    # 按功率排序取前 3 个
    peak_powers = [(i, power_segment[i]) for i in peak_candidates]
    peak_powers.sort(key=lambda x: -x[1])
    top_peaks = peak_powers[:3]

    # 用最强主频估算
    main_peak_idx = top_peaks[0][0]
    main_freq = freqs_segment[main_peak_idx]
    # 间距 (像素) = 1 / 频率
    if main_freq > 0:
        spacing = 1.0 / main_freq
        count_fft = int(round(h / spacing))
    else:
        count_fft = 0

    # 如果用最强 + 次强谐波平均
    if len(top_peaks) >= 2:
        freqs_used = [freqs_segment[p[0]] for p in top_peaks]
        # 检查是否为谐波关系
        main_f = freqs_used[0]
        harmonics = [f / main_f for f in freqs_used]
        base_freqs = [freqs_used[i] / round(harmonics[i])
                      for i in range(len(freqs_used))
                      if abs(round(harmonics[i]) - harmonics[i]) < 0.1]
        if base_freqs:
            avg_freq = np.mean(base_freqs)
            spacing = 1.0 / avg_freq
            count_fft = int(round(h / spacing))

    count = max(1, count_fft)

    # 可视化
    vis = _build_fft_visualization(img_rgb, enhanced, projection,
                                    freqs, power, low_idx, high_idx,
                                    peak_candidates, count)

    return count, power, vis


# ──────────────────────────────────────────────────────────────────
#  可视化构建
# ──────────────────────────────────────────────────────────────────

def _build_visualization(
    img_rgb: np.ndarray,
    gray: np.ndarray,
    enhanced: np.ndarray,
    edges: np.ndarray,
    projection: np.ndarray,
    peaks: List[int],
    count: int,
) -> np.ndarray:
    """拼合 4 面板可视化"""
    vis_h, vis_w = img_rgb.shape[:2]

    # 绘制检测结果图
    result = img_rgb.copy()
    for p in peaks:
        cv2.line(result, (0, p), (vis_w, p), (0, 255, 255), 2)
        cv2.putText(result, f"#{peaks.index(p) + 1}", (vis_w - 80, p - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # 投影图
    proj_h = vis_h
    proj_w = 200
    proj_img = np.zeros((proj_h, proj_w, 3), dtype=np.uint8)

    norm_proj = (projection / (projection.max() + 1e-6) * (proj_w - 20)).astype(int)

    for i in range(proj_h):
        width = min(norm_proj[i], proj_w - 10)
        cv2.line(proj_img, (10, i), (10 + width, i), (0, 255, 0), 1)

    # 标记波峰
    for p in peaks:
        if p < proj_h:
            cv2.circle(proj_img, (10 + norm_proj[p], p), 4, (0, 0, 255), -1)
            cv2.line(proj_img, (0, p), (proj_w, p), (255, 0, 0), 1)

    # 边缘图转彩色
    edge_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # 拼接：上排 [原始, 增强], 下排 [边缘, 结果+投影]
    top_row = np.hstack([
        cv2.resize(img_rgb, (vis_w // 2, vis_h // 2)),
        cv2.resize(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), (vis_w // 2, vis_h // 2)),
    ])
    bottom_row = np.hstack([
        cv2.resize(edge_color, (vis_w // 2, vis_h // 2)),
        cv2.resize(result, (vis_w // 2 - proj_w // 2, vis_h // 2)),
    ])
    # 投影缩小放在右下
    proj_small = cv2.resize(proj_img, (proj_w // 2, vis_h // 2))
    bottom_row = np.hstack([bottom_row, proj_small])

    vis_full = np.vstack([top_row, bottom_row])

    # 添加计数文字
    label = f"Count: {count} | Peaks: {len(peaks)}"
    cv2.putText(vis_full, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    return vis_full


def _build_fft_visualization(
    img_rgb: np.ndarray,
    enhanced: np.ndarray,
    projection: np.ndarray,
    freqs: np.ndarray,
    power: np.ndarray,
    low_idx: int,
    high_idx: int,
    peak_idxs: List[int],
    count: int,
) -> np.ndarray:
    """FFT 可视化"""
    h, w = img_rgb.shape[:2]

    # 固定可视化尺寸
    spec_w = 600
    spec_h = 300

    # 投影图
    proj_vis = np.zeros((h, spec_w, 3), dtype=np.uint8)
    proj_norm = (projection / (projection.max() + 1e-6) * (spec_w - 20)).astype(int)
    for i in range(h):
        cv2.line(proj_vis, (10, i), (10 + proj_norm[i], i), (0, 255, 0), 1)

    # 频谱图
    power_norm = (power / (power.max() + 1e-6) * 200).astype(int)
    spec_vis = np.zeros((spec_h, spec_w, 3), dtype=np.uint8)

    # 只画关注区间
    for i in range(low_idx, min(high_idx, len(freqs))):
        x = int((i - low_idx) / (high_idx - low_idx) * (spec_w - 20)) + 10
        height = min(power_norm[i], spec_h - 20)
        cv2.line(spec_vis, (x, spec_h - 10), (x, spec_h - 10 - height), (0, 255, 255), 1)

    # 标记峰
    for idx in peak_idxs:
        x = int((idx - low_idx) / (high_idx - low_idx) * (spec_w - 20)) + 10
        cv2.circle(spec_vis, (x, spec_h - 10 - power_norm[idx]), 5, (0, 0, 255), -1)
        freq_val = freqs[idx]
        spacing = 1.0 / freq_val if freq_val > 0 else 0
        cv2.putText(spec_vis, f"{spacing:.1f}px", (x - 20, spec_h - 10 - power_norm[idx] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    cv2.putText(spec_vis, f"Freq range: {freqs[low_idx]:.4f} - {freqs[high_idx]:.4f}",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(spec_vis, f"Spacing = 1/freq", (10, spec_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # 原图
    orig_small = cv2.resize(img_rgb, (spec_w, spec_h))

    # 增强图
    enhanced_color = cv2.cvtColor(cv2.resize(enhanced, (spec_w, spec_h)), cv2.COLOR_GRAY2BGR)

    # 拼接
    proj_vis_resized = cv2.resize(proj_vis, (spec_w, spec_h))
    top = np.hstack([orig_small, enhanced_color])
    bottom = np.hstack([proj_vis_resized, spec_vis])
    vis = np.vstack([top, bottom])

    cv2.putText(vis, f"FFT Count: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)

    return vis


# ──────────────────────────────────────────────────────────────────
#  方法 3: 自适应阈值 + 暗色缝隙投影 (板卡叠层专用)
# ──────────────────────────────────────────────────────────────────

def adaptive_board_count(
    img_rgb: np.ndarray,
    block_size: int = 31,
    c_value: int = 5,
    dark_width_pct: float = 0.3,
    min_dist: int = 14,
    min_height_ratio: float = 0.03,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    自适应阈值二值化 → 暗色像素水平投影 → 波峰计数

    专为板卡叠层优化:
      - 板卡间的缝隙是暗色细线
      - 自适应阈值比固定边缘检测更能适应光照不均
      - dark_width_pct 过滤掉表面元件产生的短暗线
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # 自适应阈值 (BINARY_INV: 暗色=255)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, block_size, c_value)

    # 形态学开运算去除噪点
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # 水平投影: 每行暗色像素占比
    proj = binary.sum(axis=1).astype(np.float64) / 255.0  # 绝对暗像素数
    proj_norm = proj / w  # 占比

    # 波峰检测 (只找覆盖足够宽度的暗带)
    width_thresh = w * dark_width_pct
    peaks = find_peaks_adaptive(
        proj_norm * 100,  # 归一化到 0-100
        min_dist=min_dist,
        prominence_ratio=0.05,
        min_height_ratio=min_height_ratio,
    )

    # 过滤: 只保留覆盖足够宽度的暗带
    final_peaks = [p for p in peaks if proj[p] > width_thresh]
    count = len(final_peaks)

    # 可视化
    vis = _build_board_visualization(
        img_rgb, gray, binary, proj_norm, final_peaks, count,
        width_thresh, w,
    )

    return count, proj_norm, vis


def _build_board_visualization(
    img_rgb: np.ndarray,
    gray: np.ndarray,
    binary: np.ndarray,
    proj_norm: np.ndarray,
    peaks: List[int],
    count: int,
    width_thresh: float,
    w: int,
) -> np.ndarray:
    """板卡叠层计数可视化"""
    h, _ = gray.shape

    # 检测结果: 在原始图上画缝隙线
    result = img_rgb.copy()
    for i, p in enumerate(peaks):
        cv2.line(result, (0, p), (w, p), (0, 255, 255), 2)
        cv2.putText(result, str(i + 1), (w - 60, p - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # 投影图
    proj_w = 200
    proj_img = np.zeros((h, proj_w, 3), dtype=np.uint8)
    bar_max = proj_w - 20
    for y in range(h):
        bw = min(int(proj_norm[y] * bar_max), bar_max)
        color = (0, 255, 0) if proj_norm[y] * w > width_thresh else (60, 60, 60)
        cv2.line(proj_img, (10, y), (10 + bw, y), color, 1)

    # 标记缝隙
    for p in peaks:
        bw = min(int(proj_norm[p] * bar_max), bar_max)
        cv2.circle(proj_img, (10 + bw, p), 4, (0, 0, 255), -1)
        cv2.line(proj_img, (0, p), (proj_w, p), (255, 0, 0), 1)

    # 阈值线
    thresh_x = 10 + int(width_thresh / w * bar_max)
    cv2.line(proj_img, (thresh_x, 0), (thresh_x, h), (0, 165, 255), 1)

    # 二值图转彩色
    binary_color = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    # 拼接 — 2x2 网格
    scale = min(1200 / w, 800 / h, 1.0)
    cell_w = int(w * scale) // 2
    cell_h = int(h * scale) // 2

    top = np.hstack([
        cv2.resize(img_rgb, (cell_w, cell_h)),
        cv2.resize(binary_color, (cell_w, cell_h)),
    ])
    proj_small = cv2.resize(proj_img, (cell_w, cell_h))
    result_small = cv2.resize(result, (cell_w, cell_h))
    bottom = np.hstack([result_small, proj_small])

    vis_full = np.vstack([top, bottom])

    vis_full = np.vstack([top, bottom])

    if len(peaks) > 1:
        gap_label = f"dist={peaks[1] - peaks[0]}px"
    else:
        gap_label = ""
    cv2.putText(vis_full, f"Threshold: >{width_thresh / w * 100:.0f}% width  {gap_label}",
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return vis_full


# ──────────────────────────────────────────────────────────────────
#  命令行入口
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stack Counter — 紧密层叠物体计数工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python stack_counter.py paper_stack.jpg
  python stack_counter.py paper_stack.jpg --method fft
  python stack_counter.py stack.png --edge gradient --prominence 0.15
  python stack_counter.py stack.png --roi 50:500,0:800 --clahe 3.0
  python stack_counter.py stack.png --save result.png

典型参数调节:
  --clahe 3.0          提高对比度 (对浅色纸堆效果明显)
  --edge gradient      只检测水平梯度 (推荐)
  --edge canny         通用边缘 (对有明显缝隙的更好)
  --prominence 0.08    降低峰检出灵敏度 (纸很薄时)
  --min-dist 3         最小峰间距 (单位: 像素)
  --method fft         对极密排列使用 FFT 频谱分析
        """,
    )
    parser.add_argument("image", help="输入图像路径 (层叠物体侧视图)")
    parser.add_argument("--method", "-m", default="edge",
                        choices=["edge", "fft", "board"],
                        help="计数方法: edge=边缘投影, fft=频谱分析, board=自适应缝隙检测(板卡叠层专用)")
    parser.add_argument("--save", "-s", help="保存结果图像")
    parser.add_argument("--no-show", action="store_true",
                        help="不显示可视化窗口")

    # 预处理
    parser.add_argument("--roi", help="ROI 区域 y1:y2,x1:x2 (例如 100:500,50:800)")
    parser.add_argument("--clahe", type=float, default=2.0,
                        help="CLAHE 对比度增强强度 (0~5, 默认 2.0)")
    parser.add_argument("--no-denoise", action="store_true",
                        help="关闭去噪")

    # 边缘参数
    parser.add_argument("--edge", default="gradient",
                        choices=["gradient", "canny", "morph"],
                        help="边缘检测模式 (默认: gradient, 只检测水平方向变化)")
    parser.add_argument("--canny-low", type=int, default=30)
    parser.add_argument("--canny-high", type=int, default=100)

    # 投影/波峰
    parser.add_argument("--projection-blur", type=int, default=3,
                        help="投影信号平滑核 (默认 3)")
    parser.add_argument("--min-dist", type=int, default=None,
                        help="最小峰间距 (像素, 默认自动: 图高/200)")
    parser.add_argument("--prominence", type=float, default=0.12,
                        help="峰的突出度阈值 (0~1, 越小越敏感, 默认 0.12)")
    parser.add_argument("--min-height", type=float, default=0.05,
                        help="峰最小高度比 (默认 0.05)")

    # FFT
    parser.add_argument("--freq-low", type=float, default=0.01,
                        help="FFT 最低频率 (默认 0.01)")
    parser.add_argument("--freq-high", type=float, default=0.5,
                        help="FFT 最高频率 (默认 0.5)")

    # Board 模式
    parser.add_argument("--block-size", type=int, default=31,
                        help="自适应阈值块大小 (奇数, 默认 31)")
    parser.add_argument("--c-value", type=int, default=5,
                        help="自适应阈值C值 (默认 5)")
    parser.add_argument("--dark-width", type=float, default=0.2,
                        help="暗带最小宽度占比 (0~1, 默认 0.2, 用于过滤表面纹理)")

    args = parser.parse_args()
    path = Path(args.image)
    if not path.exists():
        print(f"✗ 文件不存在: {path}")
        sys.exit(1)

    print(f"📷 加载: {path}  ({path.stat().st_size / 1024:.1f} KB)")
    img = load_image(str(path))
    h, w = img.shape[:2]
    print(f"   尺寸: {w} x {h}")

    # ROI
    roi_y, roi_x = parse_roi(args.roi, h, w)
    img_roi = img[roi_y, roi_x]
    print(f"   ROI: y={roi_y}, x={roi_x}  → {img_roi.shape[1]}x{img_roi.shape[0]}")

    if args.method == "edge":
        print(f"[edge] 边缘投影法 (edge={args.edge})")
        count, signal, vis = edge_projection_count(
            img_roi,
            clahe_clip=args.clahe,
            denoise=not args.no_denoise,
            edge_mode=args.edge,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
            projection_blur=args.projection_blur,
            min_dist=args.min_dist,
            prominence_ratio=args.prominence,
            min_height_ratio=args.min_height,
        )
    elif args.method == "board":
        print(f"[board] 自适应缝隙检测 (板卡叠层专用)")
        count, signal, vis = adaptive_board_count(
            img_roi,
            block_size=args.block_size,
            c_value=args.c_value,
            dark_width_pct=args.dark_width,
            min_dist=args.min_dist or 15,
            min_height_ratio=args.min_height,
        )
    else:
        print(f"[fft] FFT 频谱分析法")
        count, power, vis = fft_period_count(
            img_roi,
            freq_range=(args.freq_low, args.freq_high),
            min_dist=args.min_dist or 3,
        )

    print(f"\n{'='*45}")
    print(f"  ✅ 计数结果: {count}")
    print(f"{'='*45}")

    if count == 0:
        print("  ⚠ 未检测到物体，尝试调低 --prominence 或 --min-height")

    if args.save:
        cv2.imwrite(args.save, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f"  可视化保存: {args.save}")

    if not args.no_show:
        cv2.namedWindow("Stack Counter", cv2.WINDOW_NORMAL)
        scale = min(1200 / vis.shape[1], 900 / vis.shape[0], 1.0)
        cv2.resizeWindow("Stack Counter", int(vis.shape[1] * scale),
                         int(vis.shape[0] * scale))
        cv2.imshow("Stack Counter", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print("  按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
