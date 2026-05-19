# -*- coding: utf-8 -*-
"""
YOLOv8-seg 灯板计数训练脚本
用法: python train_yolo.py

训练结果保存在 D:\card_images\dataset_yolo\yolo_run1
"""

import os
from ultralytics import YOLO

DATASET_PATH = r'D:\card_images\dataset_yolo\data.yaml'
MODEL_DIR = r'D:\card_images\dataset_yolo\yolo_run1'


def train():
    if os.path.exists(os.path.join(MODEL_DIR, 'weights', 'best.pt')):
        print(f"[!] Model already exists: {MODEL_DIR}\\weights\\best.pt")
        print("    Delete it or rename directory to retrain")
        return

    print("YOLOv8-seg Board Counter Training")
    print(f"Dataset: {DATASET_PATH}")
    print()

    model = YOLO('yolov8n-seg.pt')

    results = model.train(
        data=DATASET_PATH,
        epochs=100,
        imgsz=640,
        batch=8,           # CPU用4, GPU可用16+
        device='cpu',      # 有GPU改 '0'
        patience=20,
        save=True,
        project=os.path.dirname(MODEL_DIR),
        name=os.path.basename(MODEL_DIR),
        exist_ok=True,
        pretrained=True,
        optimizer='AdamW',
        lr0=0.001,
        augment=True,
    )

    print(f"\nTraining complete!")
    print(f"Best model: {results.save_dir}/weights/best.pt")

    best_path = os.path.join(results.save_dir, 'weights', 'best.pt')
    if os.path.exists(best_path):
        model = YOLO(best_path)
        model.export(format='onnx', imgsz=640)
        onnx_path = best_path.replace('.pt', '.onnx')
        print(f"Exported ONNX: {onnx_path}")


if __name__ == '__main__':
    train()
