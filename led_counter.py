# -*- coding: utf-8 -*-
"""
LED Board Counter v1.0
独立灯板堆叠计数工具

功能:
  - 单张图片快速计数
  - 自动检测堆叠区域 (大图先选ROI)
  - 亮度暗隙检测算法
  - 可视化结果 + 微调
  - 批量模式 + CSV导出

用法:
  python led_counter.py <图片路径>      单张模式
  python led_counter.py <图片文件夹>     批量模式

按键:
  SPACE  确认计数
  +/-    微调
  ESC    跳过/退出
  R      重选ROI (大图模式)
"""

import cv2
import numpy as np
import os
import sys
import csv
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

VERSION = "1.0"


def log(msg):
    try:
        print(msg)
    except UnicodeEncodeError:
        s = msg.encode('ascii', 'replace').decode('ascii')
        print(s)


def auto_detect_band(gray):
    """自动检测灯板堆叠区域 (基于水平梯度密度)"""
    h, w = gray.shape
    block_h = max(20, h // 40)
    blocks = []
    for y in range(0, h, block_h):
        y2 = min(h, y + block_h)
        g = np.abs(cv2.Sobel(gray[y:y2, :], cv2.CV_64F, 0, 1, ksize=3)).mean()
        blocks.append({'y': y, 'grad': g})

    gv = np.array([b['grad'] for b in blocks])
    mx, mn, sd = np.max(gv), np.mean(gv), np.std(gv)
    th = max(mn + sd, mx * 0.4)
    ib = [b for b in blocks if b['grad'] >= th]

    if len(ib) < 3:
        return 0, h

    y1 = max(0, ib[0]['y'] - block_h)
    y2 = min(h, ib[-1]['y'] + block_h * 2)

    if (y2 - y1) > h * 0.75 or (y2 - y1) < 30:
        return 0, h
    return y1, y2


def count_boards(gray):
    """
    核心计数算法
    原理: 亮度行剖面 → 自适应平滑 → 暗隙检测
    关键参数: distance = h / 68 (经过标定优化)
    """
    h, w = gray.shape
    if h < 20:
        return 0, gray, "too small"

    # 亮度行剖面
    row_bright = np.mean(gray, axis=1).astype(np.float64)

    # 自适应sigma: 700-2000px图像用sigma=3, 其他用sigma=2
    if 700 < h < 2000:
        sigma = 3
    else:
        sigma = 2

    bright_smooth = gaussian_filter1d(row_bright, sigma=sigma)

    # 暗隙检测 (距离 = h/68, 经4张标定图验证最优)
    distance = max(2, h // 68)
    valleys, _ = find_peaks(-bright_smooth, distance=distance)
    valley_count = len(valleys)

    if valley_count == 0:
        valley_count = 1

    # 可视化: 在图上画绿线标记
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for y in valleys:
        if y < h:
            cv2.line(result, (0, y), (w - 1, y), (0, 255, 0), 1)

    cv2.putText(result, f"Count: {valley_count}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    return valley_count, result, "ok"


def select_roi(gray, prompt="Select stack area, SPACE to confirm"):
    """交互式ROI选择"""
    h, w = gray.shape
    sf = min(1000 / w, 800 / h)
    disp = cv2.resize(gray, (int(w * sf), int(h * sf)))
    disp_c = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
    cv2.putText(disp_c, prompt, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.namedWindow("ROI Select", cv2.WINDOW_NORMAL)
    cv2.imshow("ROI Select", disp_c)
    roi = cv2.selectROI("ROI Select", disp_c, False)
    cv2.destroyWindow("ROI Select")

    if roi[2] > 0 and roi[3] > 0:
        x, y, rw, rh = [int(v / sf) for v in roi]
        return max(0, y), min(h, y + rh)
    return 0, h


def process_image(path):
    """处理单张图片"""
    img = cv2.imread(path)
    if img is None:
        log(f"  [!] Cannot read: {path}")
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    name = os.path.basename(path)

    # 大图需要ROI
    roi_y1, roi_y2 = 0, h
    if h * w > 3000000:
        roi_y1, roi_y2 = auto_detect_band(gray)
        if (roi_y2 - roi_y1) > h * 0.75 or (roi_y2 - roi_y1) < 30:
            roi_y1, roi_y2 = select_roi(gray)
        log(f"  Stack region: y={roi_y1}~{roi_y2} ({roi_y2-roi_y1}px)")

    # 裁剪堆叠区
    stack = gray[roi_y1:roi_y2, :]
    stack_h = roi_y2 - roi_y1

    if stack_h < 20:
        log(f"  Region too small, using full image")
        stack = gray
        roi_y1, roi_y2 = 0, h

    # 计数
    count, marked, info = count_boards(stack)
    log(f"  Result: {count} boards ({info})")

    # 如果选了ROI, 在原图上标记ROI范围
    if roi_y1 > 0 or roi_y2 < h:
        full = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(full, (0, roi_y1), (w, roi_y2), (255, 0, 0), 3)
        # 把计数结果叠加上去
        stack_result = marked
        full[roi_y1:roi_y2, :] = cv2.resize(stack_result, (w, roi_y2 - roi_y1))
        display = full
    else:
        display = marked

    # 缩放显示
    dh, dw = display.shape[:2]
    sf = min(1200 / dw, 800 / dh, 2.0)
    if sf < 1.0 or dw > 1200:
        display = cv2.resize(display, (int(dw * sf), int(dh * sf)))

    cv2.putText(display, "SPACE=ok  +/-=adj  ESC=exit  R=reselect ROI", 
                (10, display.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.namedWindow("Board Counter", cv2.WINDOW_NORMAL)
    cv2.imshow("Board Counter", display)

    # 交互
    adj = count
    confirmed = False
    reselect = False
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == 27:
            adj = None
            confirmed = True
            log(f"  -> Skipped")
            break
        elif key in (32, 13):
            confirmed = True
            log(f"  -> Confirmed: {adj}")
            break
        elif key in (ord('='), ord('+')):
            adj += 1
        elif key in (ord('-'), ord('_')):
            adj = max(0, adj - 1)
        elif key == ord('r'):
            reselect = True
            break

        if key in (ord('='), ord('+'), ord('-'), ord('_')):
            ov = display.copy()
            cv2.putText(ov, f"Count: {adj} (adjusting)", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            cv2.imshow("Board Counter", ov)

    cv2.destroyWindow("Board Counter")

    if reselect:
        # 重新选ROI后递归处理
        y1, y2 = select_roi(gray, "Select stack region again")
        if y2 - y1 > 20:
            roi_y1, roi_y2 = y1, y2
            stack = gray[roi_y1:roi_y2, :]
            count, marked, info = count_boards(stack)
            log(f"  Retry with new ROI: {count} boards")
            # 重新进入交互
            return process_image(path)

    return {
        'filename': name,
        'count': adj,
        'roi_y1': roi_y1,
        'roi_y2': roi_y2,
        'image_size': f"{w}x{h}"
    }


def main():
    if len(sys.argv) < 2:
        log(f"LED Board Counter v{VERSION}")
        log(f"")
        log(f"Usage:")
        log(f"  python {os.path.basename(__file__)} <image_path>")
        log(f"  python {os.path.basename(__file__)} <folder_path>")
        return

    target = sys.argv[1].strip('"').strip("'")

    if os.path.isfile(target):
        log(f"\n{'='*55}")
        log(f"[Single] {os.path.basename(target)}")
        result = process_image(target)
        if result:
            c = result['count']
            log(f"\n>>> Result: {c if c is not None else 'SKIPPED'} boards")
        else:
            log("\n>>> Failed")

    elif os.path.isdir(target):
        exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
        files = sorted([os.path.join(target, f) for f in os.listdir(target)
                       if f.lower().endswith(exts)])
        if not files:
            log(f"[!] No images found in {target}")
            return

        log(f"\nBatch: {len(files)} images")
        results = []

        for i, path in enumerate(files):
            log(f"\n{'='*55}")
            log(f"[{i+1}/{len(files)}] {os.path.basename(path)}")
            r = process_image(path)
            if r:
                results.append(r)

        log(f"\n{'='*55}")
        log("SUMMARY:")
        vals = []
        for r in results:
            c = r['count']
            if isinstance(c, int):
                vals.append(c)
                log(f"  {r['filename']:<35} {c:>5}")
            else:
                log(f"  {r['filename']:<35}  skip")

        if vals:
            log(f"\n  Total: {sum(vals)}")
            log(f"  Avg: {np.mean(vals):.1f}")
            log(f"  Range: {min(vals)} ~ {max(vals)}")

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        out = os.path.join(target, f"board_count_{ts}.csv")
        with open(out, 'w', newline='', encoding='utf-8-sig') as f:
            fn = ['filename', 'count', 'roi_y1', 'roi_y2', 'image_size']
            w = csv.DictWriter(f, fieldnames=fn)
            w.writeheader()
            for r in results:
                w.writerow({k: r.get(k, '') for k in fn})
        log(f"\nExported: {out}")

    else:
        log(f"[!] Not found: {target}")


if __name__ == '__main__':
    main()
