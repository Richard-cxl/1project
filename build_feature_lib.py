"""
DL特征匹配: YOLOv8 P3特征 → 特征库
61张图 → 特征向量 → 每类取平均 → 存为模板
"""
import cv2, numpy as np, os, torch, torch.nn as nn
from ultralytics import YOLO

DATA_DIRS = [r'D:\card_images\dataset_yolo\Data', r'D:\card_images\dataset_yolo\testdata']
MODEL_PATH = r'D:\card_images\dataset_yolo\yolo_run1\weights\best.pt'
SAVE_PATH = r'D:\card_images\dataset_yolo\feature_lib.npz'

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Backbone: P3 (layer 0-4)
model = YOLO(MODEL_PATH)
backbone = nn.Sequential(*model.model.model[:5])
backbone.eval().to(device)
print(f'Backbone loaded ({device})')

# 提取特征
features = {}  # count -> [features]
for d in DATA_DIRS:
    for f in os.listdir(d):
        if not f.endswith('.bmp'): continue
        c = int(f.split('_')[1]) if '_' in f else int(f.replace('.bmp',''))
        
        img = cv2.imread(os.path.join(d, f))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        
        # letterbox resize to 640
        target = 640
        h, w = img.shape[:2]
        scale = target / max(h, w)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw, nh))
        padded = np.pad(resized, ((0,target-nh),(0,target-nw),(0,0)),
                       mode='constant', constant_values=0.447)
        
        tensor = torch.from_numpy(padded.transpose(2,0,1)).float().unsqueeze(0).to(device)
        
        with torch.no_grad():
            feat = backbone(tensor)  # (1, 64, 80, 80)
            feat = feat.mean(dim=[2,3]).cpu().numpy().flatten()  # (64,)
        
        features.setdefault(c, []).append(feat)
        print(f'  {f}: count={c}')

# 平均每类
print('\nFeature library:')
lib_counts = []
lib_features = []
for c in sorted(features.keys()):
    mean_feat = np.mean(features[c], axis=0)
    lib_counts.append(c)
    lib_features.append(mean_feat)
    print(f'  Count {c:2d}: {len(features[c])} samples')

lib_counts = np.array(lib_counts)
lib_features = np.array(lib_features)

# 保存
np.savez(SAVE_PATH, counts=lib_counts, features=lib_features)
print(f'\nSaved: {SAVE_PATH}')
print(f'Library: {len(lib_counts)} classes, {lib_features.shape[1]}-dim features')

# 自测精度
print('\nSelf-test:')
correct = 0
for c in sorted(features.keys()):
    for feat in features[c]:
        sims = lib_features @ feat / (np.linalg.norm(lib_features,axis=1) * np.linalg.norm(feat) + 1e-8)
        pred = lib_counts[np.argmax(sims)]
        ok = '✓' if pred == c else '✗'
        if ok == '✓': correct += 1
        print(f'  True={c:2d} Pred={pred:2d} sim={sims.max():.4f} {ok}')

print(f'\nSelf-test accuracy: {correct}/{sum(len(v) for v in features.values())} ({100*correct/sum(len(v) for v in features.values()):.1f}%)')
