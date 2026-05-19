# -*- coding: utf-8 -*-
"""
灯板堆叠计数工具 v4
原理: 亮度暗隙检测 (降采样+自适应)
用法: python board_counter.py <cut_images文件夹>

按键: SPACE=确认  +/-=微调  ESC=跳过
"""

import cv2, numpy as np, os, sys, csv
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def _p(m):
    try:
        print(m)
    except UnicodeEncodeError:
        print(m.encode('ascii', 'replace').decode('ascii'))


def load_images(folder):
    exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
    files = sorted([f for f in os.listdir(folder) if f.lower().endswith(exts)])
    if not files:
        _p("No images found")
        return []
    return [os.path.join(folder, f) for f in files]


def count_boards(gray):
    """返回 (count, marked_image, info)"""
    h, w = gray.shape
    if h < 20:
        return 0, gray, {}

    # 降采样到~300px高度 (去噪, 保留板间隙主特征)
    target_h = 300
    if h > target_h:
        factor = h // target_h
        sh = h // factor
        sw = max(1, w // factor)
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = gray.copy()

    sh = small.shape[0]
    row_bright = np.mean(small, axis=1).astype(np.float64)
    bright_smooth = gaussian_filter1d(row_bright, sigma=2)

    # 暗隙检测
    valleys, _ = find_peaks(-bright_smooth, distance=2)
    vc = len(valleys)

    if vc == 0:
        return 0, gray, {}

    # 缩放回的原始坐标
    factor = h // target_h if h > target_h else 1
    valley_orig = [v * factor for v in valleys]

    # 可视化 (原始图上标记)
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for y in valley_orig:
        if y < h:
            cv2.line(result, (0, y), (w - 1, y), (0, 255, 0), 1)

    cv2.putText(result, f"Count: {vc}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    info = {'count': vc, 'valleys': vc, 'scaled_h': sh, 'factor': factor}
    return vc, result, info


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else input("Folder: ").strip()
    if not os.path.isdir(folder):
        _p(f"Invalid: {folder}")
        return

    images = load_images(folder)
    if not images:
        return

    results = []
    for path in images:
        _p(f"\n{'='*55}")
        name = os.path.basename(path)
        _p(name)

        img = cv2.imread(path)
        if img is None:
            _p("  Cannot read")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        _p(f"  Size: {w}x{h}")

        count, marked, info = count_boards(gray)
        _p(f"  Detected: {count} boards")

        # 显示
        disp = cv2.resize(marked, None, fx=0.5, fy=0.5) if max(w, h) > 1500 else marked
        dh, dw = disp.shape[:2]
        sf = min(1200/dw, 800/dh, 2.0)
        disp = cv2.resize(disp, (int(dw*sf), int(dh*sf)))
        ah, aw = disp.shape[:2]
        cv2.putText(disp, "SPACE=ok +/-=adj ESC=skip", (10, ah-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
        cv2.imshow("Result", disp)

        adj = count
        done = False
        while not done:
            key = cv2.waitKey(0) & 0xFF
            if key == 27:
                adj = None
                done = True
                _p("  Skip")
            elif key in (32, 13):
                done = True
            elif key in (ord('='), ord('+')):
                adj += 1
            elif key in (ord('-'), ord('_')):
                adj = max(0, adj-1)

            if done:
                _p(f"  Confirmed: {adj}")
            elif key in (ord('='), ord('+'), ord('-'), ord('_')):
                ov = disp.copy()
                cv2.putText(ov, f"Count: {adj}", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                cv2.imshow("Result", ov)

        cv2.destroyWindow("Result")
        results.append({
            'filename': name,
            'count': adj if adj is not None else ''
        })

    # 汇总
    _p(f"\n{'='*55}")
    _p("SUMMARY:")
    vals = []
    for r in results:
        c = r['count']
        if isinstance(c, int):
            vals.append(c)
            _p(f"  {r['filename']:<35} {c:>5}")
        else:
            _p(f"  {r['filename']:<35}  skip")
    if vals:
        _p(f"\n  Total: {sum(vals)}  Avg: {np.mean(vals):.1f}  Range: {min(vals)}-{max(vals)}")

    out = os.path.join(folder, f"board_count_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    _p(f"\nExported: {out}")


if __name__ == '__main__':
    main()
