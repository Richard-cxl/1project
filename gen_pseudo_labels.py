# -*- coding: utf-8 -*-
"""
Step 1: 生成全部伪标签 + 确认工具
- 对 D:\card_images\images 下全部53张图自动检测
- 生成 YOLOv8-seg 格式伪标签
- 提供快速确认界面
"""

import cv2
import numpy as np
import os
import sys
import csv
import json
from datetime import datetime

# 算法函数
def _gaussian_filter_1d(x, sigma):
    if sigma < 0.5: return x.copy()
    radius = int(4 * sigma + 0.5)
    if radius < 1: return x.copy()
    kernel = np.exp(-np.arange(-radius, radius + 1) ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return np.convolve(x, kernel, mode='same')

def _find_valleys(y, distance=1):
    valleys = []
    n = len(y)
    for i in range(1, n - 1):
        if y[i] <= y[i - 1] and y[i] <= y[i + 1]:
            valleys.append(i)
    if distance > 1 and valleys:
        filtered = [valleys[0]]
        for p in valleys[1:]:
            if p - filtered[-1] >= distance: filtered.append(p)
        valleys = filtered
    return np.array(valleys, dtype=int)

def auto_detect_band(gray):
    h, w = gray.shape
    block_h = max(20, h // 40)
    blocks = []
    for y in range(0, h, block_h):
        y2 = min(h, y + block_h)
        g = np.abs(cv2.Sobel(gray[y:y2,:], cv2.CV_64F, 0, 1, ksize=3)).mean()
        blocks.append({'y': y, 'grad': g})
    gv = np.array([b['grad'] for b in blocks])
    mx, mn, sd = np.max(gv), np.mean(gv), np.std(gv)
    th = max(mn + sd, mx * 0.4)
    ib = [b for b in blocks if b['grad'] >= th]
    if len(ib) < 3: return 0, h
    y1 = max(0, ib[0]['y'] - block_h)
    y2 = min(h, ib[-1]['y'] + block_h * 2)
    if (y2-y1) > h*0.75 or (y2-y1) < 30: return 0, h
    return y1, y2

def detect_valleys(gray):
    """返回检测到的所有暗隙位置(y坐标)"""
    h, w = gray.shape
    row_bright = np.mean(gray, axis=1).astype(np.float64)
    sigma = 3 if 700 < h < 2000 else 2
    smooth = _gaussian_filter_1d(row_bright, sigma)
    distance = max(2, h // 68)
    valleys = _find_valleys(smooth, distance=distance)
    return list(valleys)

def process_image(path):
    """处理单张图片, 返回检测结果"""
    img = cv2.imread(path)
    if img is None: return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 大图自动检测ROI
    if h * w > 3000000:
        y1, y2 = auto_detect_band(gray)
        if (y2 - y1) > h * 0.75 or (y2 - y1) < 30:
            y1, y2 = 0, h
    else:
        y1, y2 = 0, h

    stack = gray[y1:y2, :]
    valleys = detect_valleys(stack)

    return {
        'path': path,
        'filename': os.path.basename(path),
        'w': w, 'h': h,
        'roi_y1': y1, 'roi_y2': y2,
        'valleys': valleys,  # stack坐标系
        'count': len(valleys)
    }


def main():
    folder = r'D:\card_images\images'
    exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
    files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)])
    print(f"[+] Processing {len(files)} images...\n")

    # 输出目录
    out_dir = os.path.join(folder, '_pseudo_labels')
    os.makedirs(out_dir, exist_ok=True)

    all_results = []
    for i, path in enumerate(files):
        name = os.path.basename(path)
        print(f"  [{i+1}/{len(files)}] {name}")

        r = process_image(path)
        if r is None:
            print(f"    FAILED")
            continue

        # 生成伪标签可视化
        img = cv2.imread(path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        y1, y2 = r['roi_y1'], r['roi_y2']
        result = img.copy()
        cv2.rectangle(result, (0, y1), (w, y2), (255, 0, 0), 3)

        # 画检测线
        for v in r['valleys']:
            y = y1 + v
            if y < h:
                cv2.line(result, (0, y), (w-1, y), (0, 255, 0), 2)

        # 保存结果
        base = os.path.splitext(name)[0]
        out_img = os.path.join(out_dir, f"{base}_pred.jpg")
        cv2.imwrite(out_img, result, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # 生成 YOLO-seg 格式伪标签 (class 0, 缝隙线->宽5px矩形)
        label_path = os.path.join(out_dir, f"{base}.txt")
        with open(label_path, 'w') as f:
            for v in r['valleys']:
                y = y1 + v
                # 5px 宽的矩形: 覆盖图像宽度
                h5 = 2  # 半高
                y_top = max(0, y - h5) / h
                y_bot = min(h-1, y + h5) / h
                # 矩形4个角: 左上 右上 右下 左下
                f.write(f"0 0 {y_top} 1 {y_top} 1 {y_bot} 0 {y_bot}\n")

        all_results.append(r)
        print(f"    count={r['count']} valleys={len(r['valleys'])} ROI=y{y1}-{y2}")

    # 汇总
    print(f"\n{'='*60}")
    print("SUMMARY:")
    vals = [r['count'] for r in all_results]
    print(f"  Processed: {len(all_results)} images")
    print(f"  Total boards detected: {sum(vals)}")
    print(f"  Avg: {np.mean(vals):.1f} / image")
    print(f"  Range: {min(vals)} ~ {max(vals)}")

    # 保存结果CSV
    csv_path = os.path.join(out_dir, 'results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['filename', 'count', 'roi_y1', 'roi_y2', 'w', 'h'])
        w.writeheader()
        for r in all_results:
            w.writerow({
                'filename': r['filename'],
                'count': r['count'],
                'roi_y1': r['roi_y1'],
                'roi_y2': r['roi_y2'],
                'w': r['w'],
                'h': r['h']
            })
    print(f"\n[+] Pseudo labels saved to: {out_dir}")
    print(f"[+] CSV: {csv_path}")
    print(f"\nNext step: Review images in {out_dir}/*_pred.jpg")
    print("  - Open them one by one")
    print("  - Check if green lines match actual board gaps")
    print("  - Edit .txt files to fix errors")


if __name__ == '__main__':
    main()
