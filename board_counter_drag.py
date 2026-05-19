#!/usr/bin/env python3
"""
板卡叠层计数工具 — 拖拽版
==========================
将图片拖到 exe 上即可自动计数并显示结果。

编译:
  pyinstaller --onefile --console --name 叠层计数 board_counter_drag.py
"""

import sys
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ──────────────────────────────────────
#  字体
# ──────────────────────────────────────

_FONT_CACHE = {}

def get_font(size: int = 16):
    """加载 黑体 (SimHei)"""
    global _FONT_CACHE
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    search = []
    meipass = getattr(sys, '_MEIPASS', None)
    basedir = os.path.dirname(os.path.abspath(__file__))
    for d in filter(None, [meipass, basedir, os.getcwd()]):
        search.append(os.path.join(d, "simhei.ttf"))
    search += [
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/SimHei.ttf",
        "/usr/share/fonts/truetype/simhei/simhei.ttf",
    ]
    for p in search:
        if p and os.path.exists(p):
            _FONT_CACHE[size] = ImageFont.truetype(p, size)
            return _FONT_CACHE[size]
    _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


# ──────────────────────────────────────
#  波峰检测
# ──────────────────────────────────────

def find_peaks_nms(signal, min_dist=15, min_height_ratio=0.02):
    """1D 波峰检测 + 非极大值抑制"""
    n = len(signal)
    if n < 3:
        return []
    signal = signal.astype(np.float64)
    k = min_dist if min_dist % 2 == 1 else min_dist + 1
    k = min(max(3, k), n)
    smoothed = cv2.GaussianBlur(signal.reshape(-1, 1), (1, k), 0).ravel()
    max_val = smoothed.max()
    if max_val == 0:
        return []
    min_h = max_val * min_height_ratio
    candidates = []
    for i in range(1, n - 1):
        if smoothed[i] > smoothed[i - 1] and smoothed[i] >= smoothed[i + 1]:
            if smoothed[i] >= min_h:
                candidates.append((i, smoothed[i]))
    if not candidates:
        return []
    candidates.sort(key=lambda x: -x[1])
    selected = []
    for idx, height in candidates:
        too_close = False
        to_remove = []
        for s in selected:
            if abs(idx - s) < min_dist:
                if height > smoothed[s]:
                    to_remove.append(s)
                else:
                    too_close = True
        if too_close:
            continue
        for s in to_remove:
            selected.remove(s)
        selected.append(idx)
    return sorted(selected)


# ──────────────────────────────────────
#  核心计数
# ──────────────────────────────────────

def auto_roi(gray):
    """基于水平梯度自动定位板卡区域"""
    h, w = gray.shape
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    row_grad = sobel_y.mean(axis=1)
    thresh = row_grad.mean() * 1.2
    high_grad = np.where(row_grad > thresh)[0]

    if len(high_grad) < 10:
        return 0, h, 0, w

    span = high_grad[-1] - high_grad[0]
    margin = max(30, span // 6)
    ys = max(0, high_grad[0] - margin)
    ye = min(h, high_grad[-1] + margin)
    xs, xe = int(w * 0.05), int(w * 0.95)
    return ys, ye, xs, xe


def count_boards(img_path: str):
    """
    自动检测板卡叠层数量
    返回: (count, vis_img_rgb)
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return -1, None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # ── 自动 ROI ──
    roi_y_start, roi_y_end, roi_x_start, roi_x_end = auto_roi(gray)
    roi = gray[roi_y_start:roi_y_end, roi_x_start:roi_x_end] if roi_y_end > roi_y_start else gray
    rh, rw = roi.shape
    if rh < 30 or rw < 30:
        return 0, img_rgb

    # ── 二值化 → 暗缝投影 ──
    binary = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 31, 5)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
    proj = binary.sum(axis=1).astype(np.float64) / 255.0

    # ── 自适应参数 ──
    min_dist = max(5, rh // 80)
    min_dist = min(min_dist, 18)

    # 找所有波峰
    signal = proj / rw * 100
    peaks = find_peaks_nms(signal, min_dist=min_dist, min_height_ratio=0.02)
    if not peaks:
        return 0, img_rgb

    # ── 肘部法自动区分真实缝隙 vs 表面噪点 ──
    widths = np.array([proj[p] / rw for p in peaks])
    widths_sorted = np.sort(widths)
    diffs = np.diff(widths_sorted)
    # 取最大跳变处为肘部
    elbow = int(np.argmax(diffs))
    gap_start = widths_sorted[elbow]
    gap_size = diffs[elbow]
    # 阈值设在肘部间隙的 35% 位置
    cutoff = gap_start + gap_size * 0.35
    final_peaks = [p for p in peaks if proj[p] > rw * cutoff]
    count = len(final_peaks)

    # ── 可视化 ──
    result = img_rgb.copy()
    for i, p in enumerate(final_peaks):
        y = roi_y_start + p
        cv2.line(result, (roi_x_start, y), (roi_x_end, y), (0, 255, 255), 2)
        cv2.circle(result, (roi_x_start + 20, y), 4, (0, 255, 0), -1)

    cv2.rectangle(result, (roi_x_start, roi_y_start),
                  (roi_x_end, roi_y_end), (0, 255, 0), 2)

    # 底栏信息面板
    panel_h = 100
    panel = np.full((panel_h, w, 3), (40, 40, 40), dtype=np.uint8)
    panel_pil = Image.fromarray(panel)
    draw = ImageDraw.Draw(panel_pil)
    draw.text((20, 10), f"计数结果: {count}  片", font=get_font(32), fill=(255, 255, 0))
    draw.text((20, 60), f"  {Path(img_path).name}  |  SPACE: 下一张  |  ESC: 退出",
              font=get_font(18), fill=(180, 180, 180))
    panel = np.array(panel_pil)
    vis = np.vstack([result, panel])

    # 左上角大号计数
    vis_pil = Image.fromarray(vis)
    draw2 = ImageDraw.Draw(vis_pil)
    draw2.text((20, 20), f"x{count}", font=get_font(64), fill=(255, 255, 0))
    vis = np.array(vis_pil)

    # 缩放至屏幕适配
    scale = min(1400 / vis.shape[1], 900 / vis.shape[0], 1.0)
    if scale < 1.0:
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    return count, vis


# ──────────────────────────────────────
#  主入口
# ──────────────────────────────────────

def main():
    files = sys.argv[1:]
    if not files:
        print("板卡叠层计数工具\n将图片拖拽到 exe 上即可自动计数")
        input("\n按 Enter 键退出...")
        return

    results = []
    for idx, fpath in enumerate(files):
        p = Path(fpath)
        if not p.exists():
            print(f"[{idx + 1}/{len(files)}] 跳过: {fpath}")
            continue
        print(f"[{idx + 1}/{len(files)}] 处理: {p.name}")
        count, vis = count_boards(str(p))
        if count < 0:
            print(f"  -> 失败")
            continue
        results.append((p.name, count))
        print(f"  -> 计数: {count}")
        if vis is not None:
            cv2.namedWindow("板卡叠层计数", cv2.WINDOW_NORMAL)
            cv2.imshow("板卡叠层计数", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            print("  SPACE: 下一张  |  ESC: 退出")
            key = cv2.waitKey(0) & 0xFF
            if key == 27:
                cv2.destroyAllWindows()
                break
            cv2.destroyAllWindows()

    print("\n" + "=" * 50)
    print("结果汇总:")
    for name, c in results:
        print(f"  {name:20s}: {c} 片")
    print("=" * 50)
    print(f"共处理 {len(results)} 张图片")


if __name__ == "__main__":
    main()
