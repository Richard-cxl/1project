# -*- coding: utf-8 -*-
"""
伪标签快速确认工具
逐张浏览预测结果, +/- 调整, 保存确认后的标签
"""

import cv2
import numpy as np
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import json

LABEL_DIR = r'D:\card_images\images\_pseudo_labels'
IMAGE_DIR = r'D:\card_images\images'
CONFIG_FILE = os.path.join(LABEL_DIR, '_review_state.json')


class LabelReviewer:
    def __init__(self, root):
        self.root = root
        self.root.title("Pseudo Label Reviewer")
        self.root.geometry("1400x900")

        # 加载文件列表
        self.files = sorted([f for f in os.listdir(LABEL_DIR) if f.endswith('_pred.jpg')])
        self.idx = 0
        self.counts = {}

        # 加载已有状态
        self.state = self._load_state()

        self._build_ui()
        self._load_image()

    def _build_ui(self):
        # 工具栏
        toolbar = tk.Frame(self.root, bg='#2b2b2b', height=50)
        toolbar.pack(fill=tk.X, side=tk.TOP)

        tk.Button(toolbar, text="<- Prev", command=self.prev_img,
                  bg='#3c3c3c', fg='white', padx=12, font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=5, pady=8)
        tk.Button(toolbar, text="Next ->", command=self.next_img,
                  bg='#3c3c3c', fg='white', padx=12, font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=5, pady=8)

        tk.Button(toolbar, text="+1", command=lambda: self.adjust(1),
                  bg='#2d5a2d', fg='white', padx=8, font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=20, pady=8)
        tk.Button(toolbar, text="-1", command=lambda: self.adjust(-1),
                  bg='#5a2d2d', fg='white', padx=8, font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=5, pady=8)

        tk.Button(toolbar, text="Recalc ROI", command=self.recalc_roi,
                  bg='#3c3c5a', fg='white', padx=8, font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=20, pady=8)

        self.info_label = tk.Label(toolbar, text="", bg='#2b2b2b', fg='#aaaaaa',
                                    font=('Segoe UI', 10))
        self.info_label.pack(side=tk.LEFT, padx=20, pady=8)

        self.count_label = tk.Label(toolbar, text="Count: 0", bg='#2b2b2b', fg='#00ff88',
                                     font=('Segoe UI', 20, 'bold'))
        self.count_label.pack(side=tk.RIGHT, padx=20, pady=8)

        # 进度条
        self.progress = ttk.Progressbar(toolbar, orient='horizontal', length=200, mode='determinate')
        self.progress.pack(side=tk.RIGHT, padx=10, pady=8)

        # 图片+标注手选区域
        main_frame = tk.Frame(self.root, bg='#1e1e1e')
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Canvas
        self.canvas = tk.Canvas(main_frame, bg='#1e1e1e', highlightthickness=0, cursor='cross')
        self.canvas.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)

        # 右侧面板
        right_panel = tk.Frame(main_frame, bg='#2b2b2b', width=280)
        right_panel.pack(fill=tk.Y, side=tk.RIGHT)
        right_panel.pack_propagate(False)

        tk.Label(right_panel, text="Manual Labels", bg='#2b2b2b', fg='white',
                 font=('Segoe UI', 12, 'bold')).pack(pady=10)

        # 修改标签显示
        self.label_frame = tk.Frame(right_panel, bg='#2b2b2b')
        self.label_frame.pack(fill=tk.BOTH, expand=True, padx=10)

        tk.Label(right_panel, text="Click on image to add a line", bg='#2b2b2b',
                 fg='#888', font=('Segoe UI', 9)).pack(pady=5)

        tk.Button(right_panel, text="Clear Added", command=self.clear_added,
                  bg='#5a2d2d', fg='white', padx=10, font=('Segoe UI', 9)).pack(pady=5)

        # 绑定事件
        self.canvas.bind("<Button-1>", self.canvas_click)
        self.root.bind("<Left>", lambda e: self.prev_img())
        self.root.bind("<Right>", lambda e: self.next_img())
        self.root.bind("<Up>", lambda e: self.adjust(1))
        self.root.bind("<Down>", lambda e: self.adjust(-1))
        self.root.bind("<space>", lambda e: self.accept_and_next())

        # 状态变量
        self.tk_img = None
        self.orig_img_cv = None
        self.base_name = ""
        self.manual_lines = []
        self.detected_lines = []
        self.roi_y1, self.roi_y2 = 0, 0
        self.scale = 1.0
        self.offset_x, self.offset_y = 0, 0

    def _load_state(self):
        try:
            if os.path.exists(CONFIG_FILE):
                with open(CONFIG_FILE, 'r') as f:
                    return json.load(f)
        except: pass
        return {}

    def _save_state(self):
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(self.state, f)
        except: pass

    def _get_label_file(self):
        base = self.base_name.replace('_pred.jpg', '')
        return os.path.join(LABEL_DIR, f"{base}.txt")

    def _load_image(self):
        if self.idx < 0 or self.idx >= len(self.files):
            self.idx = 0
            return

        pred_path = os.path.join(LABEL_DIR, self.files[self.idx])
        self.base_name = self.files[self.idx]

        # 加载预测结果图
        self.orig_img_cv = cv2.imread(pred_path)
        if self.orig_img_cv is None:
            messagebox.showerror("Error", f"Cannot read: {pred_path}")
            return

        h, w = self.orig_img_cv.shape[:2]
        self.manual_lines = []

        # 从state恢复已确认的count
        key = self.base_name.replace('_pred.jpg', '')
        self.count = self.state.get(key, None)
        if self.count is None:
            # 从txt文件读标签
            label_file = self._get_label_file()
            if os.path.exists(label_file):
                with open(label_file) as f:
                    lines = f.readlines()
                self.count = len(lines)
            else:
                self.count = self._parse_count_from_image()

        # 更新信息
        total = len(self.files)
        self.info_label.config(text=f"{self.idx+1}/{total}  |  {key}")
        self.progress['value'] = (self.idx + 1) / total * 100

        # 显示
        self._draw_and_show()

    def _parse_count_from_image(self):
        """从图片上的文字解析Count数"""
        import re
        result_path = os.path.join(LABEL_DIR, self.files[self.idx])
        # 用OpenCV读取并在标注上找"Count:"文字
        # 实际上我们可以从文件名对应的result_csv获取
        return 0

    def _draw_and_show(self):
        if self.orig_img_cv is None:
            return

        img = self.orig_img_cv.copy()
        h, w = img.shape[:2]

        # 画手动添加的线
        for y in self.manual_lines:
            cv2.line(img, (0, y), (w-1, y), (255, 255, 0), 3)

        # 缩放显示
        cw = self.canvas.winfo_width() if self.canvas.winfo_width() > 10 else 1000
        ch = self.canvas.winfo_height() if self.canvas.winfo_height() > 10 else 700
        scale = min(cw / w, ch / h, 1.5)
        self.scale = scale

        new_w, new_h = int(w * scale), int(h * scale)
        disp = cv2.resize(img, (new_w, new_h))
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)

        self.tk_img = ImageTk.PhotoImage(Image.fromarray(disp_rgb))
        self.canvas.delete("all")
        self.offset_x = (cw - new_w) // 2
        self.offset_y = (ch - new_h) // 2
        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=self.tk_img)

        # 更新计数显示
        total_count = len(self.manual_lines) if self.manual_lines else self.count
        self.count_label.config(text=f"Count: {total_count}")

        # 更新右侧标签列表
        for wg in self.label_frame.winfo_children():
            wg.destroy()
        # 只显示手动添加的
        if self.manual_lines:
            for i, y in enumerate(self.manual_lines):
                tk.Label(self.label_frame, text=f"Line {i+1}: y={y}",
                         bg='#3c3c3c', fg='#ffff00', font=('Consolas', 9),
                         anchor=tk.W).pack(fill=tk.X, pady=1)
        tk.Label(self.label_frame, text=f"\nDetected in image: {self.count}",
                 bg='#2b2b2b', fg='#00ff88', font=('Segoe UI', 10)).pack(fill=tk.X, pady=5)

    def canvas_click(self, event):
        """点击添加/删除线"""
        if self.orig_img_cv is None:
            return

        # 映射到原图坐标
        x_img = int((event.x - self.offset_x) / self.scale)
        y_img = int((event.y - self.offset_y) / self.scale)

        if y_img < 0 or y_img >= self.orig_img_cv.shape[0]:
            return

        # 查找附近10px范围内有没有已添加的线，有则删除
        nearby = [i for i, y in enumerate(self.manual_lines) if abs(y - y_img) < 10]
        if nearby:
            self.manual_lines.pop(nearby[0])
        else:
            self.manual_lines.append(y_img)
            self.manual_lines.sort()

        self._draw_and_show()

    def clear_added(self):
        self.manual_lines = []
        self._draw_and_show()

    def adjust(self, delta):
        self.count = max(0, self.count + delta)
        self._save_current()
        self._draw_and_show()

    @staticmethod
    def _gf1d(x, sigma):
        if sigma < 0.5: return x.copy()
        r = int(4*sigma+0.5)
        if r < 1: return x.copy()
        k = np.exp(-np.arange(-r,r+1)**2/(2*sigma**2))
        return np.convolve(x, k/k.sum(), mode='same')

    @staticmethod
    def _fv(y, d=1):
        v = [i for i in range(1,len(y)-1) if y[i]<=y[i-1] and y[i]<=y[i+1]]
        if d>1 and v:
            f = [v[0]]
            for p in v[1:]:
                if p - f[-1] >= d: f.append(p)
            v = f
        return np.array(v, dtype=int)

    @staticmethod
    def _adb(gray):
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

    def recalc_roi(self):
        """重新运行算法"""

        # 原图路径
        base = self.base_name.replace('_pred.jpg', '')
        orig_path = os.path.join(IMAGE_DIR, base + '.jpg')
        if not os.path.exists(orig_path):
            alt = [f for f in os.listdir(IMAGE_DIR) if f.startswith(base)]
            if alt:
                orig_path = os.path.join(IMAGE_DIR, alt[0])
            else:
                return

        img = cv2.imread(orig_path)
        if img is None: return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # 自动ROI
        y1, y2 = self._adb(gray)
        if (y2-y1) > h*0.75 or (y2-y1) < 30:
            y1, y2 = 0, h

        stack = gray[y1:y2, :]
        row_bright = np.mean(stack, axis=1).astype(np.float64)
        sigma = 3 if 700 < stack.shape[0] < 2000 else 2
        smooth = self._gf1d(row_bright, sigma)
        distance = max(2, stack.shape[0] // 68)
        valleys = self._fv(smooth, distance=distance)

        self.count = len(valleys)
        self.roi_y1, self.roi_y2 = y1, y2

        # 重建预测图
        result = img.copy()
        cv2.rectangle(result, (0, y1), (w, y2), (255, 0, 0), 3)
        for v in valleys:
            cv2.line(result, (0, y1+v), (w-1, y1+v), (0, 255, 0), 2)

        cv2.imwrite(os.path.join(LABEL_DIR, self.files[self.idx]), result,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.orig_img_cv = result
        self.manual_lines = []
        self._draw_and_show()

    def _save_current(self):
        """保存当前标签"""
        base = self.base_name.replace('_pred.jpg', '')
        key = base
        total = len(self.manual_lines) if self.manual_lines else self.count
        self.state[key] = total

        # 保存标签文件
        # 实际训练用的时候再决定格式, 先保存确认后的数值
        self._save_state()

    def accept_and_next(self):
        self._save_current()
        self.next_img()

    def next_img(self):
        self._save_current()
        if self.idx < len(self.files) - 1:
            self.idx += 1
            self._load_image()

    def prev_img(self):
        self._save_current()
        if self.idx > 0:
            self.idx -= 1
            self._load_image()


def main():
    if not os.path.exists(LABEL_DIR):
        print(f"[!] Run gen_pseudo_labels.py first: {LABEL_DIR} not found")
        return

    root = tk.Tk()
    app = LabelReviewer(root)
    root.mainloop()

    # 退出时输出汇总
    print("\nFinal confirmed counts:")
    vals = [(k, v) for k, v in app.state.items()]
    vals.sort()
    total = 0
    for name, count in vals:
        ci = count if isinstance(count, int) else 0
        total += ci
        print(f"  {name:<40} {ci:>3}")
    print(f"\n  Total: {total}")


if __name__ == '__main__':
    main()
