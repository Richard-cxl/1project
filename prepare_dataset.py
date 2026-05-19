# -*- coding: utf-8 -*-
"""
Step 2: 准备 YOLOv8-seg 训练数据集
将确认后的缝隙标签转换为板子分割标签

输出:
  dataset/
    images/train/  (42张)
    images/val/    (11张)
    labels/train/  (yolo seg格式)
    labels/val/
    data.yaml
"""

import cv2
import numpy as np
import os
import json
import random
import shutil
import yaml

IMAGE_DIR = r'D:\card_images\images'
LABEL_DIR = r'D:\card_images\images\_pseudo_labels'
OUTPUT_DIR = r'D:\card_images\dataset_yolo'
STATE_FILE = os.path.join(LABEL_DIR, '_review_state.json')


def gf1d(x, sigma):
    if sigma < 0.5: return x.copy()
    r = int(4*sigma+0.5)
    if r < 1: return x.copy()
    k = np.exp(-np.arange(-r,r+1)**2/(2*sigma**2))
    return np.convolve(x, k/k.sum(), mode='same')

def fv(y, d=1):
    v = [i for i in range(1,len(y)-1) if y[i]<=y[i-1] and y[i]<=y[i+1]]
    if d>1 and v:
        f = [v[0]]
        for p in v[1:]:
            if p - f[-1] >= d: f.append(p)
        v = f
    return np.array(v, dtype=int)


def detect_valleys(gray):
    h, w = gray.shape
    rb = np.mean(gray, axis=1).astype(np.float64)
    sigma = 3 if 700 < h < 2000 else 2
    smooth = gf1d(rb, sigma)
    dist = max(2, h//68)
    return list(fv(smooth, d=dist))


def auto_detect_band(gray):
    h, w = gray.shape
    bh = max(20, h//40)
    blk = []
    for y in range(0, h, bh):
        y2 = min(h, y+bh)
        g = np.abs(cv2.Sobel(gray[y:y2,:], cv2.CV_64F, 0, 1, ksize=3)).mean()
        blk.append({'y':y,'grad':g})
    gv = np.array([b['grad'] for b in blk])
    mx, mn, sd = np.max(gv), np.mean(gv), np.std(gv)
    th = max(mn+sd, mx*0.4)
    ib = [b for b in blk if b['grad'] >= th]
    if len(ib) < 3: return 0, h
    y1 = max(0, ib[0]['y']-bh)
    y2 = min(h, ib[-1]['y']+bh*2)
    if (y2-y1) > h*0.75 or (y2-y1) < 30: return 0, h
    return y1, y2


def gaps_to_board_masks(h, w, gap_ys):
    """
    将缝隙y坐标转换为板子分割多边形
    每块板由上下两个缝隙边界定义
    """
    if not gap_ys:
        return []

    masks = []
    # 第一块板: 从顶部到第一个缝隙
    # 然后每块板: 从上一条缝隙到下一条缝隙
    prev_y = 0
    for gy in gap_ys:
        if gy > prev_y + 3:  # 至少3px厚
            # 板子区域: y从prev_y到gy
            y_top = prev_y / h
            y_bot = gy / h
            # 多边形: 左上->右上->右下->左下
            poly = [0, y_top, 1, y_top, 1, y_bot, 0, y_bot]
            masks.append(poly)
        prev_y = gy
    # 最后一块板: 从最后一个缝隙到底部
    if h - prev_y > 3:
        y_top = prev_y / h
        y_bot = 1.0
        masks.append([0, y_top, 1, y_top, 1, y_bot, 0, y_bot])

    return masks


def main():
    # 加载确认后的状态
    with open(STATE_FILE, 'r') as f:
        state = json.load(f)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'images', 'val'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels', 'train'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels', 'val'), exist_ok=True)

    # 获取所有已确认的图片
    items = []
    for base_name, confirmed_count in state.items():
        if not isinstance(confirmed_count, int) or confirmed_count <= 0:
            continue

        # 找原图
        orig_path = None
        for ext in ['.jpg', '.jpeg', '.png']:
            p = os.path.join(IMAGE_DIR, base_name + ext)
            if os.path.exists(p):
                orig_path = p
                break

        if orig_path is None:
            # 尝试直接匹配
            for f in os.listdir(IMAGE_DIR):
                if f.startswith(base_name):
                    orig_path = os.path.join(IMAGE_DIR, f)
                    break

        if orig_path is None:
            print(f"  [!] No image for {base_name}")
            continue

        img = cv2.imread(orig_path)
        if img is None:
            continue

        items.append((base_name, orig_path, confirmed_count, img))

    print(f"[+] Found {len(items)} confirmed images")

    # 对每张图检测缝隙位置
    dataset = []
    for base_name, orig_path, confirmed_count, img in items:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # 检测ROI和缝隙
        y1, y2 = auto_detect_band(gray)
        if (y2-y1) > h*0.75 or (y2-y1) < 30:
            y1, y2 = 0, h

        stack = gray[y1:y2, :]
        valleys = detect_valleys(stack)

        # 数量修正到确认值: 取最接近确认数的valleys
        # 如果检测数 > 确认数, 去掉最弱的
        # 如果检测数 < 确认数, 等分
        if len(valleys) != confirmed_count and confirmed_count > 1:
            if len(valleys) > confirmed_count:
                # 等分保留最强的confirmed_count个
                indices = np.linspace(0, len(valleys)-1, confirmed_count).astype(int)
                valleys = [valleys[i] for i in indices]
            else:
                # 等间距插入额外缝隙
                extra = confirmed_count - len(valleys)
                for _ in range(extra):
                    max_gap_idx = np.argmax(np.diff([0] + valleys + [stack.shape[0]]))
                    if max_gap_idx == 0:
                        new_v = valleys[0] // 2 if valleys[0] > 5 else valleys[0] + 1
                    elif max_gap_idx == len(valleys):
                        new_v = (valleys[-1] + stack.shape[0]) // 2
                    else:
                        new_v = (valleys[max_gap_idx-1] + valleys[max_gap_idx]) // 2
                    valleys.insert(max_gap_idx, new_v)

        # 转换为原图坐标
        valleys_full = [y1 + v for v in valleys]

        # 生成板子分割mask
        board_masks = gaps_to_board_masks(h, w, valleys_full)

        if not board_masks:
            print(f"  [!] No masks for {base_name}")
            continue

        dataset.append({
            'name': base_name,
            'path': orig_path,
            'img': img,
            'h': h, 'w': w,
            'masks': board_masks,
            'count': len(board_masks)
        })

    print(f"[+] Generated masks for {len(dataset)} images")

    # 分割: 80% train, 20% val
    random.seed(42)
    random.shuffle(dataset)
    n_val = max(1, len(dataset) // 5)
    val_set = dataset[:n_val]
    train_set = dataset[n_val:]

    print(f"  Train: {len(train_set)}  Val: {len(val_set)}")

    # 写入文件
    for item in train_set:
        base = item['name']
        h, w = item['h'], item['w']

        # 复制原图
        src = item['path']
        dst = os.path.join(OUTPUT_DIR, 'images', 'train', f"{base}.jpg")
        shutil.copy2(src, dst)

        # 写入标签
        label_path = os.path.join(OUTPUT_DIR, 'labels', 'train', f"{base}.txt")
        with open(label_path, 'w') as f:
            for poly in item['masks']:
                coords = ' '.join(f"{v:.6f}" for v in poly)
                f.write(f"0 {coords}\n")

    for item in val_set:
        base = item['name']
        h, w = item['h'], item['w']

        src = item['path']
        dst = os.path.join(OUTPUT_DIR, 'images', 'val', f"{base}.jpg")
        shutil.copy2(src, dst)

        label_path = os.path.join(OUTPUT_DIR, 'labels', 'val', f"{base}.txt")
        with open(label_path, 'w') as f:
            for poly in item['masks']:
                coords = ' '.join(f"{v:.6f}" for v in poly)
                f.write(f"0 {coords}\n")

    # 写入 data.yaml
    yaml_content = {
        'path': OUTPUT_DIR.replace('\\', '/'),
        'train': 'images/train',
        'val': 'images/val',
        'names': {
            0: 'board'
        }
    }
    with open(os.path.join(OUTPUT_DIR, 'data.yaml'), 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    # 统计
    train_masks = sum(len(item['masks']) for item in train_set)
    val_masks = sum(len(item['masks']) for item in val_set)
    print(f"\n{'='*50}")
    print("DATASET READY")
    print(f"  Train: {len(train_set)} images, {train_masks} board masks")
    print(f"  Val: {len(val_set)} images, {val_masks} board masks")
    print(f"  Total boards in dataset: {train_masks + val_masks}")
    print(f"\n  Config: {os.path.join(OUTPUT_DIR, 'data.yaml')}")
    print(f"\n  To train:")
    print(f"    yolo segment train model=yolov8n-seg.pt data={os.path.join(OUTPUT_DIR, 'data.yaml')} epochs=100 imgsz=640")


if __name__ == '__main__':
    main()
