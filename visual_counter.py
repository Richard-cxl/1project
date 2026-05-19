#!/usr/bin/env python3
"""
Visual Counter — 视觉计数工具
=======================
支持多种 AI/传统算法进行图像目标计数:
  1. edge_projection — 边缘检测 + 水平/垂直投影 + 波峰计数
  2. contour         — 轮廓检测 + 面积/圆度过滤
  3. blob            — 斑点检测 (SimpleBlobDetector)
  4. color_segment   — 颜色阈值分割 + 连通域标记
  5. yolo            — YOLOv8 目标检测计数 (需 ultralytics)
  6. watershed       — 分水岭算法分离粘连 + 计数
  7. template        — 模板匹配计数
  8. aggregate       — 多算法加权投票

用法:
  python visual_counter.py <image_path>                 (默认 edge_projection)
  python visual_counter.py <image_path> --method contour
  python visual_counter.py <image_path> --method yolo
  python visual_counter.py <image_path> --method aggregate --visualize

依赖:
  pip install opencv-python numpy matplotlib scipy scikit-image
  pip install ultralytics   # YOLO 模式需要
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  工具函数
# ─────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    """读图，转 RGB，灰度两份返回"""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_result(img_rgb: np.ndarray, count: int, method: str,
                vis: Optional[np.ndarray] = None, save: Optional[str] = None):
    """打印计数 + 可选可视化"""
    print(f"\n{'='*50}")
    print(f"  方法: {method}")
    print(f"  计数: {count}")
    print(f"{'='*50}")

    if vis is not None:
        from matplotlib import pyplot as plt
        plt.figure(figsize=(12, 5))
        plt.subplot(121)
        plt.imshow(img_rgb)
        plt.title("原始图像")
        plt.axis("off")

        plt.subplot(122)
        if vis.ndim == 2:
            plt.imshow(vis, cmap="jet")
        else:
            plt.imshow(vis)
        plt.title(f"检测结果 — 计数: {count}")
        plt.axis("off")
        plt.tight_layout()

        if save:
            plt.savefig(save, dpi=150, bbox_inches="tight")
            print(f"  可视化已保存: {save}")
        plt.show()


def _draw_circles(img: np.ndarray, pts: List[Tuple[int, int]],
                  radius: int = 8) -> np.ndarray:
    """在图上标记计数点"""
    out = img.copy()
    for i, (x, y) in enumerate(pts):
        cv2.circle(out, (x, y), radius, (255, 0, 0), 2)
        cv2.putText(out, str(i + 1), (x + 4, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    return out

# ─────────────────────────────────────────────
#  1. 边缘检测 + 水平投影 + 波峰计数
# ─────────────────────────────────────────────

def _find_peaks_1d(signal: np.ndarray, min_dist: int = 10,
                   rel_height: float = 0.3) -> List[int]:
    """1D 波峰检测（基于 scipy 或简单实现）"""
    try:
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(signal, distance=min_dist, rel_height=rel_height)
        return list(peaks)
    except ImportError:
        # 无 scipy 时的简单实现
        peaks: List[int] = []
        n = len(signal)
        smoothed = np.convolve(signal, np.ones(3) / 3, mode="same")
        i = min_dist
        while i < n - min_dist:
            window = smoothed[max(0, i - min_dist): min(n, i + min_dist + 1)]
            if smoothed[i] == window.max() and smoothed[i] > np.mean(signal) * 1.2:
                peaks.append(i)
                i += min_dist
            else:
                i += 1
        return peaks


def edge_projection_count(img_rgb: np.ndarray,
                          edge_method: str = "canny",
                          axis: str = "horizontal",
                          **kwargs) -> Tuple[int, Optional[np.ndarray]]:
    """
    边缘检测 → 投影直方图 → 波峰计数

    参数:
      edge_method: 'canny' | 'sobel' | 'laplacian'
      axis: 'horizontal' — 水平投影 (count rows); 'vertical' — 垂直投影
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # ---- 边缘检测 ----
    if edge_method == "canny":
        low, high = kwargs.get("low", 50), kwargs.get("high", 150)
        edges = cv2.Canny(gray, low, high)
    elif edge_method == "sobel":
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = cv2.magnitude(grad_x, grad_y).astype(np.uint8)
        _, edges = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
    elif edge_method == "laplacian":
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        edges = cv2.convertScaleAbs(lap)
        _, edges = cv2.threshold(edges, 30, 255, cv2.THRESH_BINARY)
    else:
        raise ValueError(f"不支持的边缘检测方法: {edge_method}")

    # ---- 形态学闭运算连接断裂边缘 ----
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ---- 投影 ----
    if axis == "horizontal":
        projection = edges.sum(axis=1)  # 每行非零像素和
        min_dist = kwargs.get("min_dist", max(1, edges.shape[0] // 50))
    else:
        projection = edges.sum(axis=0)  # 每列
        min_dist = kwargs.get("min_dist", max(1, edges.shape[1] // 50))

    # 归一化
    projection = (projection - projection.min()) / (projection.max() - projection.min() + 1e-6) * 100

    # ---- 波峰检测 ----
    peaks = _find_peaks_1d(projection, min_dist=min_dist, rel_height=kwargs.get("rel_height", 0.3))
    count = len(peaks)

    # ---- 可视化 ----
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("原始图像")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(edges, cmap="gray")
    axes[0, 1].set_title(f"边缘检测 ({edge_method})")
    axes[0, 1].axis("off")

    x_axis = np.arange(len(projection))
    if axis == "horizontal":
        axes[1, 0].barh(x_axis, projection, height=1)
        axes[1, 0].invert_yaxis()
        axes[1, 0].set_title("水平投影 (每行边缘密度)")
        axes[1, 0].set_xlabel("密度")
        axes[1, 0].set_ylabel("行")
        for p in peaks:
            axes[1, 0].axhline(y=p, color="r", linestyle="--", alpha=0.5)
        # 在原始图上画水平分割线
        vis = img_rgb.copy()
        for p in peaks:
            cv2.line(vis, (0, p), (vis.shape[1], p), (255, 0, 0), 2)
    else:
        axes[1, 0].plot(x_axis, projection)
        axes[1, 0].fill_between(x_axis, projection, alpha=0.3)
        axes[1, 0].set_title("垂直投影 (每列边缘密度)")
        axes[1, 0].set_xlabel("列")
        axes[1, 0].set_ylabel("密度")
        for p in peaks:
            axes[1, 0].axvline(x=p, color="r", linestyle="--", alpha=0.5)
        vis = img_rgb.copy()
        for p in peaks:
            cv2.line(vis, (p, 0), (p, vis.shape[0]), (255, 0, 0), 2)

    axes[1, 1].imshow(vis)
    axes[1, 1].set_title(f"检测结果 — 波峰数: {count}")
    axes[1, 1].axis("off")
    plt.tight_layout()

    fig.canvas.manager.set_window_title(f"Edge Projection — {count} objects")
    return count, fig


# ─────────────────────────────────────────────
#  2. 轮廓检测计数
# ─────────────────────────────────────────────

def contour_count(img_rgb: np.ndarray,
                  min_area: int = 50, max_area: int = 50000,
                  circularity_low: float = 0.0,
                  circularity_high: float = 1.0,
                  blur_ksize: int = 5,
                  thresh_method: str = "otsu") -> Tuple[int, Optional[np.ndarray]]:
    """
    灰度 → 阈值/自适应 → 轮廓查找 → 过滤 → 计数
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    if thresh_method == "otsu":
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif thresh_method == "adaptive":
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY_INV, 11, 2)
    else:
        _, binary = cv2.threshold(blurred, int(thresh_method), 255, cv2.THRESH_BINARY_INV)

    # 形态学开运算去噪
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_centers: List[Tuple[int, int]] = []
    vis = img_rgb.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        # 圆度过滤
        perimeter = cv2.arcLength(cnt, True)
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity < circularity_low or circularity > circularity_high:
                continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        valid_centers.append((cx, cy))

        cv2.drawContours(vis, [cnt], -1, (0, 255, 0), 2)
        cv2.circle(vis, (cx, cy), 4, (255, 0, 0), -1)
        cv2.putText(vis, str(len(valid_centers)), (cx + 6, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    count = len(valid_centers)

    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("原始图像")
    axes[0].axis("off")
    axes[1].imshow(binary, cmap="gray")
    axes[1].set_title("二值图")
    axes[1].axis("off")
    axes[2].imshow(vis)
    axes[2].set_title(f"轮廓检测 — 计数: {count}")
    axes[2].axis("off")
    plt.tight_layout()
    fig.canvas.manager.set_window_title(f"Contour — {count} objects")
    return count, fig


# ─────────────────────────────────────────────
#  3. 斑点检测 (SimpleBlobDetector)
# ─────────────────────────────────────────────

def blob_count(img_rgb: np.ndarray,
               min_area: int = 20, max_area: int = 5000,
               min_circularity: float = 0.3,
               min_convexity: float = 0.5,
               min_inertia: float = 0.1) -> Tuple[int, Optional[np.ndarray]]:
    """
    OpenCV SimpleBlobDetector 计数
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = min_area
    params.maxArea = max_area
    params.filterByCircularity = True
    params.minCircularity = min_circularity
    params.filterByConvexity = True
    params.minConvexity = min_convexity
    params.filterByInertia = True
    params.minInertiaRatio = min_inertia

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(gray)
    count = len(keypoints)

    vis = cv2.drawKeypoints(img_rgb, keypoints, np.array([]),
                             (0, 0, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("原始图像")
    axes[0].axis("off")
    axes[1].imshow(vis)
    axes[1].set_title(f"斑点检测 — 计数: {count}")
    axes[1].axis("off")
    plt.tight_layout()
    fig.canvas.manager.set_window_title(f"Blob — {count} objects")
    return count, fig


# ─────────────────────────────────────────────
#  4. 颜色分割 + 连通域计数
# ─────────────────────────────────────────────

def color_segment_count(img_rgb: np.ndarray,
                         lower_color: Tuple[int, int, int] = (0, 0, 0),
                         upper_color: Tuple[int, int, int] = (255, 255, 255),
                         color_space: str = "RGB",
                         min_area: int = 30) -> Tuple[int, Optional[np.ndarray]]:
    """
    颜色阈值分割 + connectedComponentsWithStats 计数

    参数:
      lower_color, upper_color: 颜色范围 (RGB 或 HSV)
      color_space: 'RGB' 或 'HSV'
    """
    if color_space.upper() == "HSV":
        converted = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    else:
        converted = img_rgb.copy()

    lower = np.array(lower_color, dtype=np.uint8)
    upper = np.array(upper_color, dtype=np.uint8)
    mask = cv2.inRange(converted, lower, upper)

    # 形态学清理
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    count = 0
    vis = img_rgb.copy()
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            count += 1
            x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                          stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cx, cy = int(centroids[i][0]), int(centroids[i][1])
            cv2.circle(vis, (cx, cy), 3, (255, 0, 0), -1)
            cv2.putText(vis, str(count), (cx + 5, cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("原始图像")
    axes[0].axis("off")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title(f"颜色掩膜 ({color_space})")
    axes[1].axis("off")
    axes[2].imshow(vis)
    axes[2].set_title(f"连通域计数: {count}")
    axes[2].axis("off")
    plt.tight_layout()
    fig.canvas.manager.set_window_title(f"Color Segment — {count} objects")
    return count, fig


# ─────────────────────────────────────────────
#  5. YOLOv8 目标检测计数
# ─────────────────────────────────────────────

def yolo_count(img_rgb: np.ndarray,
               model_path: str = "yolov8n.pt",
               conf: float = 0.25,
               classes: Optional[List[int]] = None) -> Tuple[int, Optional[np.ndarray]]:
    """
    YOLOv8 推理 → 计数指定类别目标
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("  ⚠ 需要安装 ultralytics: pip install ultralytics")
        return 0, None

    model = YOLO(model_path)
    # YOLO 需要 BGR
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    results = model(img_bgr, conf=conf, classes=classes, verbose=False)

    if len(results) == 0:
        return 0, img_rgb.copy()

    result = results[0]
    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0

    vis = result.plot()
    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

    # 打印类别统计
    if boxes is not None and hasattr(boxes, 'cls'):
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        names = result.names
        from collections import Counter
        cls_counts = Counter(cls_ids)
        print(f"\n  类别统计:")
        for cid, cnt in cls_counts.items():
            print(f"    {names[cid]}: {cnt}")

    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("原始图像")
    axes[0].axis("off")
    axes[1].imshow(vis_rgb)
    axes[1].set_title(f"YOLO 检测 — 计数: {count}")
    axes[1].axis("off")
    plt.tight_layout()
    fig.canvas.manager.set_window_title(f"YOLO — {count} objects")
    return count, fig


# ─────────────────────────────────────────────
#  6. 分水岭算法 (粘连分割 + 计数)
# ─────────────────────────────────────────────

def watershed_count(img_rgb: np.ndarray,
                    blur_ksize: int = 5,
                    thresh_block: int = 11,
                    min_dist: int = 20) -> Tuple[int, Optional[np.ndarray]]:
    """
    分水岭算法分离粘连对象后计数
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    # 自适应阈值二值化
    binary = cv2.adaptiveThreshold(blurred, 255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, thresh_block, 2)

    # 形态学去噪
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # 确定前景 — 距离变换
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    # 确定背景
    _, sure_bg = cv2.threshold(binary, 0, 255, cv2.THRESH_BINARY)
    sure_bg = cv2.morphologyEx(sure_bg, cv2.MORPH_DILATE, kernel, iterations=3)

    # 未知区域 = 背景 - 前景
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 标记连通域
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # 分水岭
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    markers = cv2.watershed(img_bgr, markers)

    # 计数: markers == -1 是分水岭边界, 不计
    count = markers.max()
    # 去掉背景标记 (1)
    unique_markers = set(np.unique(markers)) - {1, -1}
    count = len(unique_markers)

    # 可视化
    vis = img_rgb.copy()
    vis[markers == -1] = [255, 0, 0]  # 边界蓝色
    colors = np.random.randint(50, 255, (count + 2, 3), dtype=np.uint8)
    overlay = np.zeros_like(vis, dtype=np.uint8)
    for label in unique_markers:
        overlay[markers == label] = colors[label]
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)

    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("原始图像")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(binary, cmap="gray")
    axes[0, 1].set_title("二值图")
    axes[0, 1].axis("off")
    axes[1, 0].imshow(dist, cmap="jet")
    axes[1, 0].set_title("距离变换")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(vis)
    axes[1, 1].set_title(f"分水岭分割 — 计数: {count}")
    axes[1, 1].axis("off")
    plt.tight_layout()
    fig.canvas.manager.set_window_title(f"Watershed — {count} objects")
    return count, fig


# ─────────────────────────────────────────────
#  7. 模板匹配计数
# ─────────────────────────────────────────────

def template_count(img_rgb: np.ndarray,
                   template_path: str,
                   threshold: float = 0.7,
                   method: int = cv2.TM_CCOEFF_NORMED,
                   min_dist: int = 20) -> Tuple[int, Optional[np.ndarray]]:
    """
    模板匹配遍历全图 → 非极大值抑制 → 计数
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    tpl_img = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if tpl_img is None:
        raise FileNotFoundError(f"无法读取模板: {template_path}")

    h, w = tpl_img.shape
    result = cv2.matchTemplate(gray, tpl_img, method)
    locs = np.where(result >= threshold)

    # NMS 非极大值抑制
    points: List[Tuple[int, int]] = []
    for pt in zip(*locs[::-1]):
        x, y = pt
        too_close = False
        for (ex, ey) in points:
            if abs(x - ex) < min_dist and abs(y - ey) < min_dist:
                too_close = True
                break
        if not too_close:
            points.append((x, y))

    count = len(points)
    vis = img_rgb.copy()
    for x, y in points:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis, f"#{points.index((x, y)) + 1}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("原始图像")
    axes[0].axis("off")
    axes[1].imshow(tpl_img, cmap="gray")
    axes[1].set_title("模板")
    axes[1].axis("off")
    axes[2].imshow(vis)
    axes[2].set_title(f"模板匹配 — 计数: {count}")
    axes[2].axis("off")
    plt.tight_layout()
    fig.canvas.manager.set_window_title(f"Template — {count} objects")
    return count, fig


# ─────────────────────────────────────────────
#  8. 聚合投票 (Aggregate)
# ─────────────────────────────────────────────

def aggregate_count(img_rgb: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
    """
    同时运行 edge_projection, contour, blob, color_segment, watershed
    → 取各算法计数的中位数/众数作为最终结果
    """
    results: Dict[str, int] = {}

    try:
        c, _ = edge_projection_count(img_rgb)
        results["edge_projection"] = c
    except Exception as e:
        print(f"  ⚠ edge_projection 失败: {e}")

    try:
        c, _ = contour_count(img_rgb)
        results["contour"] = c
    except Exception as e:
        print(f"  ⚠ contour 失败: {e}")

    try:
        c, _ = blob_count(img_rgb)
        results["blob"] = c
    except Exception as e:
        print(f"  ⚠ blob 失败: {e}")

    try:
        c, _ = watershed_count(img_rgb)
        results["watershed"] = c
    except Exception as e:
        print(f"  ⚠ watershed 失败: {e}")

    if not results:
        print("  ✗ 所有算法均失败")
        return 0, None

    counts = list(results.values())
    counts.sort()
    median_count = counts[len(counts) // 2]

    print(f"\n  聚合结果:")
    for name, c in results.items():
        print(f"    {name:20s}: {c:4d}")
    print(f"    {'─'*27}")
    print(f"    {'中位数':20s}: {median_count:4d}")

    # 可视化: 显示每个算法的结果
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    vals = list(results.values())
    colors_bar = ["#4CAF50" if v == median_count else "#FF9800" for v in vals]
    bars = ax.barh(names, vals, color=colors_bar)
    ax.axvline(median_count, color="red", linestyle="--", label=f"中位数: {median_count}")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                str(val), va="center")
    ax.set_xlabel("计数")
    ax.set_title("多算法聚合结果")
    ax.legend()
    plt.tight_layout()
    fig.canvas.manager.set_window_title(f"Aggregate — median: {median_count}")
    return median_count, fig


# ─────────────────────────────────────────────
#  主入口
# ─────────────────────────────────────────────

METHODS = {
    "edge_projection": edge_projection_count,
    "contour": contour_count,
    "blob": blob_count,
    "color_segment": color_segment_count,
    "yolo": yolo_count,
    "watershed": watershed_count,
    "template": template_count,
    "aggregate": aggregate_count,
}

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="视觉计数工具 — 支持 8 种 AI/传统算法",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python visual_counter.py coins.jpg
  python visual_counter.py cells.jpg --method watershed
  python visual_counter.py nuts.jpg --method contour --min-area 100 --max-area 5000
  python visual_counter.py image.jpg --method aggregate
  python visual_counter.py crowd.jpg --method yolo --classes 0  # person only
        """)
    parser.add_argument("image", help="输入图像路径")
    parser.add_argument("--method", "-m", default="edge_projection",
                        choices=list(METHODS.keys()),
                        help="计数方法 (默认: edge_projection)")
    parser.add_argument("--save", "-s", help="保存结果图像路径")
    parser.add_argument("--no-vis", action="store_true", help="不显示可视化窗口")

    # 边缘投影
    parser.add_argument("--edge", default="canny", choices=["canny", "sobel", "laplacian"])
    parser.add_argument("--axis", default="horizontal", choices=["horizontal", "vertical"])
    parser.add_argument("--low", type=int, default=50)
    parser.add_argument("--high", type=int, default=150)
    parser.add_argument("--min-dist", type=int, default=10)

    # 轮廓
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--max-area", type=int, default=50000)
    parser.add_argument("--circularity-low", type=float, default=0.0)
    parser.add_argument("--circularity-high", type=float, default=1.0)
    parser.add_argument("--blur", type=int, default=5)
    parser.add_argument("--thresh", type=str, default="otsu")

    # 颜色分割
    parser.add_argument("--lower", type=int, nargs=3, default=[0, 0, 0])
    parser.add_argument("--upper", type=int, nargs=3, default=[255, 255, 255])
    parser.add_argument("--color-space", default="RGB", choices=["RGB", "HSV"])

    # YOLO
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--classes", type=int, nargs="*")

    # 模板
    parser.add_argument("--template", help="模板图像路径 (template 模式)")
    parser.add_argument("--tm-threshold", type=float, default=0.7)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    path = Path(args.image)
    if not path.exists():
        print(f"✗ 文件不存在: {path}")
        sys.exit(1)

    print(f"📷 加载图像: {path}  ({path.stat().st_size / 1024:.1f} KB)")
    img = load_image(str(path))
    print(f"   尺寸: {img.shape[1]} x {img.shape[0]}")

    method_fn = METHODS[args.method]

    # 特定参数
    kwargs = {}
    if args.method == "edge_projection":
        kwargs = dict(edge_method=args.edge, axis=args.axis,
                      low=args.low, high=args.high, min_dist=args.min_dist)
    elif args.method == "contour":
        kwargs = dict(min_area=args.min_area, max_area=args.max_area,
                      circularity_low=args.circularity_low,
                      circularity_high=args.circularity_high,
                      blur_ksize=args.blur, thresh_method=args.thresh)
    elif args.method == "color_segment":
        kwargs = dict(lower_color=tuple(args.lower), upper_color=tuple(args.upper),
                      color_space=args.color_space, min_area=args.min_area)
    elif args.method == "yolo":
        kwargs = dict(model_path=args.model, conf=args.conf, classes=args.classes)
    elif args.method == "template":
        if not args.template:
            print("✗ 模板匹配需要 --template 参数")
            sys.exit(1)
        kwargs = dict(template_path=args.template, threshold=args.tm_threshold)
    elif args.method == "blob":
        kwargs = dict(min_area=args.min_area, max_area=args.max_area)

    count, fig = method_fn(img, **kwargs)

    if args.save and fig is not None:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"  结果已保存: {args.save}")

    if not args.no_vis and fig is not None:
        from matplotlib import pyplot as plt
        plt.show()
    elif args.no_vis:
        print(f"\n✅ 最终计数: {count}")


if __name__ == "__main__":
    main()
