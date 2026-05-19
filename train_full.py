"""
全模型微调训练脚本
在 Ubuntu 上用 GPU 跑：python3 train_full.py

数据路径: /home/ai/workspace/led/data
训练好的模型: /home/ai/workspace/led/best_full.pt
"""
import os, cv2, numpy as np, torch, torch.nn as nn
from ultralytics import YOLO

# 配置
DATA_DIR = '/home/ai/workspace/led/data'
MODEL_PATH = '/home/ai/workspace/led/best.pt'  # 从Windows拷来的原始模型
SAVE_PATH = '/home/ai/workspace/led/best_full.pt'
EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f'Device: {DEVICE}')
if DEVICE == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')

# 收集数据
files = sorted(os.listdir(DATA_DIR))
samples = []
for f in files:
    if not f.endswith('.bmp'): continue
    c = int(f.split('_')[1]) if '_' in f else int(f.replace('.bmp', ''))
    samples.append((os.path.join(DATA_DIR, f), c))

print(f'Total samples: {len(samples)}')
counts = [s[1] for s in samples]
print(f'Count range: {min(counts)} ~ {max(counts)}')

# 加载模型 (全模型, 不是只取backbone)
model = YOLO(MODEL_PATH)
m = model.model

# 替换检测头为回归头
in_features = m.model[4].cv2.conv.in_channels  # 取P3特征通道

class CountHead(nn.Module):
    def __init__(self, in_c=64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_c, 1)
    def forward(self, x):
        return self.fc(self.pool(x).flatten(1))

# 替换Segment头
head = CountHead()
# 这里简化处理: 冻结backbone之前部分, 加回归层
# 实际上更好的做法是修改ultralytics模型定义
# 简单做法: 用backbone特征 + 新head做训练

# 构建训练用模型: backbone + new head
backbone = nn.Sequential(*m.model[:5])  # P3: 64x80x80
backbone.train()  # 放开训练!

class FullModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head
    def forward(self, x):
        f = self.backbone(x)
        return self.head(f).squeeze(-1)

full = FullModel(backbone, head).to(DEVICE)
print(f'Params: {sum(p.numel() for p in full.parameters()):,}')

# 数据加载器
class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples
        counts = [s[1] for s in samples]
        self.mean, self.std = np.mean(counts), max(np.std(counts), 1)
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, c = self.samples[idx]
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        h, w = g.shape
        t = 640; s = t/max(h,w)
        r = cv2.resize(g, (int(w*s), int(h*s)))
        p = np.pad(r, ((0,t-int(h*s)), (0,t-int(w*s))), mode='constant')
        p = np.stack([p]*3, axis=0)  # 3ch
        return torch.from_numpy(p).float(), torch.tensor((c-self.mean)/self.std).float()

# 分割
np.random.seed(42)
np.random.shuffle(samples)
n_val = max(1, len(samples) // 5)
tr_ds = SimpleDataset(samples[n_val:])
va_ds = SimpleDataset(samples[:n_val])

tr_ld = torch.utils.data.DataLoader(tr_ds, BATCH_SIZE, True, num_workers=2)
va_ld = torch.utils.data.DataLoader(va_ds, BATCH_SIZE, num_workers=2)

print(f'Train: {len(tr_ds)}, Val: {len(va_ds)}')

# 训练
opt = torch.optim.AdamW(full.parameters(), lr=LR, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

best = float('inf')
for ep in range(EPOCHS):
    full.train()
    tl = 0
    for im, tg in tr_ld:
        im, tg = im.to(DEVICE), tg.to(DEVICE)
        pr = full(im)
        lo = nn.MSELoss()(pr, tg)
        opt.zero_grad(); lo.backward()
        torch.nn.utils.clip_grad_norm_(full.parameters(), 5.0)
        opt.step(); tl += lo.item()
    
    full.eval()
    va_err = []
    with torch.no_grad():
        for im, tg in va_ld:
            im, tg = im.to(DEVICE), tg.to(DEVICE)
            pr = full(im)
            for i in range(len(tg)):
                p = pr[i].item() * va_ds.std + va_ds.mean
                va_err.append(abs(p - (samples[:n_val][i][1] if i < n_val else 0)))
    
    tl /= len(tr_ld)
    ae = np.mean(va_err)
    sch.step()
    print(f'Epoch {ep+1:3d} | loss={tl:.4f} | val_MAE={ae:.2f} lr={opt.param_groups[0]["lr"]:.2e}')
    
    if ae < best:
        best = ae
        torch.save(full.state_dict(), SAVE_PATH)
        print(f'  -> Saved (MAE={ae:.2f})')

print(f'\nDone! Best val MAE: {best:.2f}')
print(f'Saved to: {SAVE_PATH}')
