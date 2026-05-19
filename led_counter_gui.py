# -*- coding: utf-8 -*-
"""
LED Board Counter v2.0 - 三模式：Edge / ML(LR) / YOLO+Edge
"""
import cv2, numpy as np, os, sys, tkinter as tk, json
from tkinter import filedialog, messagebox
from threading import Thread

# ─── 预处理：Retinex + CLAHE ───────────────────────

def _preprocess(gray):
    """光照归一化: Z-score + 温和CLAHE (不糊缝隙)"""
    v = gray.astype(np.float32)
    mean_v = np.mean(v)
    std_v = np.std(v)
    v_norm = (v - mean_v) / (std_v + 1e-6)
    v_norm = ((v_norm - v_norm.min()) / (v_norm.max() - v_norm.min() + 1e-6) * 255)
    v = v_norm.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(16, 16))
    return clahe.apply(v)

def _gauss1d(x, s):
    if s<0.5: return x.copy()
    r=int(4*s+0.5)
    if r<1: return x.copy()
    k=np.exp(-np.arange(-r,r+1)**2/(2*s**2))
    return np.convolve(x,k/k.sum(),mode='same')

def _valleys(y,d=1):
    v=[i for i in range(1,len(y)-1) if y[i]<=y[i-1] and y[i]<=y[i+1]]
    if d>1 and v:
        f=[v[0]]; [f.append(p) for p in v[1:] if p-f[-1]>=d]; v=f
    return np.array(v,dtype=int)

def auto_band(gray):
    h,w=gray.shape
    # 自动检测堆叠方向
    e_h=np.abs(cv2.Sobel(gray.astype(float),cv2.CV_64F,0,1,ksize=3)).mean()
    e_v=np.abs(cv2.Sobel(gray.astype(float),cv2.CV_64F,1,0,ksize=3)).mean()
    vertical_gaps = e_v > e_h * 1.3  # 垂直缝隙更强 = 板子竖着并排放
    
    bh=max(20,h//40) if not vertical_gaps else max(20,w//40)
    blk=[]
    if not vertical_gaps:
        for y in range(0,h,bh):
            y2=min(h,y+bh)
            g=np.abs(cv2.Sobel(gray[y:y2,:],cv2.CV_64F,0,1,ksize=3)).mean()
            blk.append({'pos':y,'grad':g})
    else:
        for x in range(0,w,bh):
            x2=min(w,x+bh)
            g=np.abs(cv2.Sobel(gray[:,x:x2],cv2.CV_64F,1,0,ksize=3)).mean()
            blk.append({'pos':x,'grad':g})
    gv=np.array([b['grad'] for b in blk])
    mx,mn,sd=np.max(gv),np.mean(gv),np.std(gv)
    th=max(mn+sd,mx*0.4); ib=[b for b in blk if b['grad']>=th]
    if len(ib)<3: return (0,(h if not vertical_gaps else w)), vertical_gaps
    p1=max(0,ib[0]['pos']-bh); p2=min((h if not vertical_gaps else w),ib[-1]['pos']+bh*2)
    if (p2-p1)>(h*0.75 if not vertical_gaps else w*0.75) or (p2-p1)<30:
        return (0,(h if not vertical_gaps else w)), vertical_gaps
    return (p1,p2), vertical_gaps


def count_boards(gray, sigma=2, div=75):
    """自动检测堆叠方向并计数"""
    h,w=gray.shape
    if h<20: return 0,[],'h'
    e_h=np.abs(cv2.Sobel(gray.astype(float),cv2.CV_64F,0,1,ksize=3)).mean()
    e_v=np.abs(cv2.Sobel(gray.astype(float),cv2.CV_64F,1,0,ksize=3)).mean()
    vert = e_v > e_h * 1.3  # 垂直缝隙更强
    if vert:
        e=np.abs(cv2.Sobel(gray.astype(float),cv2.CV_64F,1,0,ksize=3))
        p=e.mean(axis=0); s=_gauss1d(p,sigma)
        d=max(2,w//div); v=_valleys(s,d=d)
        return max(1,len(v)),list(v),'v'
    else:
        e=np.abs(cv2.Sobel(gray.astype(float),cv2.CV_64F,0,1,ksize=3))
        p=e.mean(axis=1); s=_gauss1d(p,sigma)
        d=max(2,h//div); v=_valleys(s,d=d)
        return max(1,len(v)),list(v),'h'

# ─── 线性回归模型 ───────────────────────────────────

_LRW = None
def lr_load():
    global _LRW
    if _LRW is not None: return True
    p=r'D:\card_images\dataset_yolo\lr_weights.npy'
    if not os.path.exists(p): return False
    try: _LRW=np.load(p); return True
    except: return False

def lr_count(gray):
    if not lr_load(): return 0
    h,w=gray.shape
    if h<20: return 0
    e=np.abs(cv2.Sobel(gray.astype(np.float32),cv2.CV_64F,0,1,ksize=3))
    ep=e.mean(axis=1); e64=np.zeros(64,np.float32)
    for i in range(64):
        s=int(i*h/64); e2=int((i+1)*h/64); e64[i]=ep[s:e2].mean()
    return max(1,int(round((np.concatenate([e64,[1.0]]).astype(np.float32)@_LRW))))


# ─── DL特征匹配 ────────────────────────────────────

_DL_LIB = None
_DL_BACKBONE = None

def _dl_load():
    global _DL_LIB, _DL_BACKBONE
    if _DL_LIB is not None:
        return True
    lib_path = r'D:\card_images\dataset_yolo\feature_lib.npz'
    if not os.path.exists(lib_path):
        return False
    try:
        _DL_LIB = np.load(lib_path)
        import torch.nn as nn
        from ultralytics import YOLO
        model = YOLO(r'D:\card_images\dataset_yolo\yolo_run1\weights\best.pt')
        _DL_BACKBONE = nn.Sequential(*model.model.model[:5])
        _DL_BACKBONE.eval()
        return True
    except Exception as e:
        print(f'DL load error: {e}')
        return False


def _dl_extract(gray):
    """提取P3特征 (64维)"""
    import torch
    import torch.nn.functional as F
    # 保证2D灰度图
    if len(gray.shape) == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    target = 640
    h, w = gray.shape
    scale = target / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(gray, (nw, nh)).astype(np.float32) / 255.0
    padded = np.pad(resized, ((0,target-nh),(0,target-nw)), mode='constant', constant_values=0.447)
    # 重复3通道
    tensor = torch.from_numpy(np.stack([padded]*3, axis=0)).float().unsqueeze(0)
    with torch.no_grad():
        feat = _DL_BACKBONE(tensor)
        feat = feat.mean(dim=[2,3]).numpy().flatten()
    return feat


def dl_count(gray):
    """DL特征匹配: 找最近邻"""
    if not _dl_load():
        return 0
    feat = _dl_extract(gray)
    lib_feats = _DL_LIB['features']
    lib_counts = _DL_LIB['counts']
    sims = lib_feats @ feat / (np.linalg.norm(lib_feats,axis=1) * np.linalg.norm(feat) + 1e-8)
    best = int(lib_counts[np.argmax(sims)])
    return best

# ─── YOLO区域检测 ──────────────────────────────────

class YOLOROI:
    def __init__(self):
        self.s=None; self.ok=False; self.nm=''
        try: import onnxruntime; self.ok=True
        except: pass
    def load(self):
        if self.s: return True
        if not self.ok: return False
        p=r'D:\card_images\dataset_yolo\yolo_run1\weights\best.onnx'
        if not os.path.exists(p): return False
        try:
            import onnxruntime as ort
            o=ort.SessionOptions(); o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            o.intra_op_num_threads=4
            self.s=ort.InferenceSession(p,sess_options=o,providers=['CPUExecutionProvider'])
            self.nm=self.s.get_inputs()[0].name; return True
        except: self.s=None; return False
    def regions(self,gray):
        if not self.load(): return []
        h,w=gray.shape[:2]
        if w/h>2 or h/w>2: return []
        g=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        T=640; sc=T/max(h,w); nw,nh=int(w*sc),int(h*sc)
        r=cv2.resize(g,(nw,nh)); pw,ph=T-nw,T-nh
        p=cv2.copyMakeBorder(r,0,ph,0,pw,cv2.BORDER_CONSTANT,value=(114,114,114))
        b=p.astype(np.float32)/255; b=b.transpose(2,0,1)[np.newaxis,...]
        proto=self.s.run(['output1'],{self.nm:b})[0][0]
        mp=proto.mean(axis=0)
        n=((mp-mp.min())/max(mp.max()-mp.min(),1e-6)*255).astype(np.uint8)
        _,th=cv2.threshold(n,0,1,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        m=cv2.resize(th,(w,h)).astype(np.uint8)
        if m.sum()/(h*w)>0.6: return []
        k=np.ones((20,20),np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,k)
        yp=m.sum(axis=1)>(w*0.05); yw=np.where(yp)[0]
        if len(yw)==0: return []
        reg=[]; st=yw[0]; gp=max(20,h//50)
        for i in range(1,len(yw)):
            if yw[i]-yw[i-1]>gp:
                if yw[i-1]-st>10: reg.append((int(st),int(yw[i-1])))
                st=yw[i]
        if yw[-1]-st>10: reg.append((int(st),int(yw[-1])))
        return [(y1,y2) for y1,y2 in reg if (y2-y1)>h*0.03 and (y2-y1)<h*0.95]

# ─── 配置 ───────────────────────────────────────────

CP=os.path.join(os.path.dirname(os.path.abspath(__file__)),'led_counter_config.json')
def lc():
    d={'last_folder':'','window_size':'1200x800','sigma':2,'dist_div':75,'mode':'edge'}
    try:
        if os.path.exists(CP):
            with open(CP) as f: return {**d,**json.load(f)}
    except: pass
    return d
def sc(cfg):
    try:
        with open(CP,'w') as f: json.dump(cfg,f)
    except: pass

# ─── GUI ────────────────────────────────────────────

class App:
    def __init__(self,root):
        self.root=root; self.c=lc()
        self.root.title("LED Board Counter v2.0")
        self.root.geometry(self.c.get('window_size','1200x800'))
        self.img_path=None; self.orig=None; self.proc=None
        self._cnt=0; self._adj=0; self._view='result'
        self.yolo=YOLOROI()
        self.yo=self.yolo.ok and os.path.exists(r'D:\card_images\dataset_yolo\yolo_run1\weights\best.onnx')
        self.lr_ok=os.path.exists(r'D:\card_images\dataset_yolo\lr_weights.npy')
        self.dl_ok=os.path.exists(r'D:\card_images\dataset_yolo\feature_lib.npz')
        self.mode=tk.StringVar(value=self.c.get('mode','dl' if self.dl_ok else 'edge'))
        self.sigma=tk.DoubleVar(value=self.c.get('sigma',2))
        self.div=tk.IntVar(value=self.c.get('dist_div',75))
        self._build()
    
    def _build(self):
        tb=tk.Frame(self.root,bg='#2b2b2b',height=48); tb.pack(fill=tk.X,side=tk.TOP)
        b={'bg':'#3c3c3c','fg':'white','padx':10,'pady':3,'font':('Segoe UI',10),'relief':tk.FLAT}
        tk.Button(tb,text="Open",command=self.open,**b).pack(side=tk.LEFT,padx=(6,2),pady=6)
        tk.Button(tb,text="Save",command=self.save,**b).pack(side=tk.LEFT,padx=2,pady=6)
        self.tgb=tk.Button(tb,text="Orig",command=self.toggle,state=tk.DISABLED,**b)
        self.tgb.pack(side=tk.LEFT,padx=2,pady=6)
        
        # 模式
        ms=[("Edge","edge"),("ML","lr"),("Y+E","yolo")]
        for t,v in ms:
            if v=='lr' and not self.lr_ok: continue
            if v=='yolo' and not self.yo: continue
            if v=='dl' and not self.dl_ok: continue
            tk.Radiobutton(tb,text=t,variable=self.mode,value=v,
                command=self._recount,bg='#2b2b2b',fg='#aaa',
                selectcolor='#444',activebackground='#2b2b2b',
                font=('Segoe UI',9)).pack(side=tk.LEFT,padx=(3,0))
        
        # σ滑条
        tk.Label(tb,text="S",bg='#2b2b2b',fg='#ccc',font=('Segoe UI',9)).pack(side=tk.LEFT,padx=(10,2))
        self.ss=tk.Scale(tb,from_=1,to=8,resolution=0.5,orient=tk.HORIZONTAL,length=80,
            variable=self.sigma,bg='#333',fg='white',troughcolor='#555',highlightthickness=0,
            command=lambda _: self._recount())
        self.ss.pack(side=tk.LEFT,pady=2)
        
        tk.Label(tb,text="G",bg='#2b2b2b',fg='#ccc',font=('Segoe UI',9)).pack(side=tk.LEFT,padx=(5,2))
        self.ds=tk.Scale(tb,from_=40,to=150,resolution=5,orient=tk.HORIZONTAL,length=80,
            variable=self.div,bg='#333',fg='white',troughcolor='#555',highlightthickness=0,
            command=lambda _: self._recount())
        self.ds.pack(side=tk.LEFT,pady=2)
        
        # +/-
        tk.Button(tb,text="-",command=lambda:self._adj(-1),bg='#555',fg='white',
            font=('Segoe UI',14,'bold'),padx=8,pady=0,relief=tk.FLAT,width=2
            ).pack(side=tk.RIGHT,padx=(0,2),pady=6)
        tk.Button(tb,text="+",command=lambda:self._adj(1),bg='#555',fg='white',
            font=('Segoe UI',14,'bold'),padx=8,pady=0,relief=tk.FLAT,width=2
            ).pack(side=tk.RIGHT,padx=(0,8),pady=6)
        
        self.cl=tk.Label(tb,text="",bg='#2b2b2b',fg='#0f8',font=('Segoe UI',22,'bold'))
        self.cl.pack(side=tk.RIGHT,padx=8,pady=4)
        self.sl=tk.Label(tb,text="Ready",bg='#2b2b2b',fg='#aaa',font=('Segoe UI',9))
        self.sl.pack(side=tk.RIGHT,padx=5,pady=6)
        
        self.cv=tk.Canvas(self.root,bg='#1e1e1e',highlightthickness=0)
        self.cv.pack(fill=tk.BOTH,expand=True)
        self.cv.bind("<Configure>",lambda e:self._ph())
        self.cv.bind("<ButtonPress-1>",lambda e:self.open()if self.proc is None else None)
        self.root.protocol("WM_DELETE_WINDOW",self._close)
    
    def _ph(self,ev=None):
        self.cv.delete("all")
        cw,ch=self.cv.winfo_width(),self.cv.winfo_height()
        if cw>10 and ch>10:
            self.cv.create_text(cw//2,ch//2,text="Drop image or click Open",fill='#555',font=('Segoe UI',16))
    
    def open(self):
        p=filedialog.askopenfilename(title="Select Image",
            filetypes=[("Images","*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),("All","*.*")],
            initialdir=self.c.get('last_folder',''))
        if p: self._load(p)
    
    def _load(self,p):
        img=cv2.imread(p)
        if img is None: messagebox.showerror("Error",f"Can't read:\n{p}"); return
        self.img_path=p; self.c['last_folder']=os.path.dirname(p); sc(self.c)
        self.orig=img.copy(); self._adj=0; self._view='result'; self.tgb.config(state=tk.NORMAL)
        Thread(target=self._proc,daemon=True).start()
    
    def _proc(self):
        try:
            img=self.orig.copy(); g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            h,w=g.shape; mode=self.mode.get()
            
            # 滑条状态
            st=tk.NORMAL if mode not in ('lr','dl') else tk.DISABLED
            self.ss.config(state=st); self.ds.config(state=st)
            
            if mode=='lr':
                cnt=lr_count(g)
                r=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
                cv2.putText(r,f"Count: {cnt}",(10,35),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),2)
                cv2.putText(r,"ML (Linear Regression)",(10,65),cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,200,200),1)
                self._cnt=cnt; self.proc=r; self._upd(); self.root.after(0,lambda:self._show(r))
                return
            
            s=self.sigma.get(); d=self.div.get()
            reg=[]
            if mode=='yolo': reg=self.yolo.regions(g)
            if reg:
                y1,y2=reg[0]; vert=False
                stk=g[y1:y2,:]
                cnt,vals,dr=count_boards(stk,s,d)
            else:
                (p1,p2),vert=auto_band(g)
                if vert:
                    x1,x2=p1,p2
                    if (x2-x1)>w*0.75 or (x2-x1)<30: x1,x2=0,w
                    stk=g[:,x1:x2]; cnt,vals,dr=count_boards(stk,s,d)
                else:
                    y1,y2=p1,p2
                    if (y2-y1)>h*0.75 or (y2-y1)<30: y1,y2=0,h
                    stk=g[y1:y2,:]; cnt,vals,dr=count_boards(stk,s,d)
            
            r=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
            if vert:
                if x1>0 or x2<w: cv2.rectangle(r,(x1,0),(x2,h),(255,128,0),3)
                for v in vals: cv2.line(r,(x1+v,0),(x1+v,h-1),(0,0,255),2)
            else:
                if y1>0 or y2<h: cv2.rectangle(r,(0,y1),(w,y2),(255,128,0),3)
                for v in vals: cv2.line(r,(0,y1+v),(w-1,y1+v),(0,0,255),2)
            
            mt={"yolo":"YOLO+Edge","edge":"Edge"}.get(mode,"Edge")
            dd="V" if dr=='v' else "H"
            cv2.putText(r,f"Count: {cnt}",(10,35),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),2)
            cv2.putText(r,f"{mt}({dd}) | s={s} g=h/{d}",(10,65),cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,200,200),1)
            self._cnt=cnt; self.proc=r; self._upd(); self.root.after(0,lambda:self._show(r))
        except Exception as e:
            import traceback; traceback.print_exc()
            self.root.after(0,lambda:messagebox.showerror("Error",str(e)))
    
    def _show(self,img):
        if img is None: return
        h,w=img.shape[:2]; cw,ch=self.cv.winfo_width(),self.cv.winfo_height()
        if cw<10: cw,ch=1100,700
        sc = min(cw/w,ch/h,2.0)
        nw,nh=int(w*sc),int(h*sc)
        d=cv2.resize(img,(nw,nh)); d=cv2.cvtColor(d,cv2.COLOR_BGR2RGB)
        from PIL import Image,ImageTk
        self.tk=ImageTk.PhotoImage(Image.fromarray(d))
        self.cv.delete("all"); self.cv.create_image((cw-nw)//2,(ch-nh)//2,anchor=tk.NW,image=self.tk)
    
    def _upd(self):
        self.cl.config(text=f"Count: {max(1,self._cnt+self._adj)}")
    
    def _adj(self,delta):
        self._adj+=delta
        if self._cnt+self._adj<1: self._adj=1-self._cnt
        self._upd()
    
    def _recount(self,*_):
        if self.orig is not None: Thread(target=self._proc,daemon=True).start()
    
    def toggle(self):
        if self._view=='result':
            self._view='original'; self.tgb.config(text="Result")
            if self.orig is not None: self._show(self.orig)
        else:
            self._view='result'; self.tgb.config(text="Orig")
            if self.proc is not None: self._show(self.proc)
    
    def save(self):
        if self.proc is None: return
        p=filedialog.asksaveasfilename(defaultextension=".jpg",
            filetypes=[("JPEG","*.jpg"),("PNG","*.png")])
        if p:
            out=self.proc.copy()
            cv2.putText(out,f"Count: {max(1,self._cnt+self._adj)}",(10,35),
                cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),2)
            cv2.imwrite(p,out); self.sl.config(text=f"Saved: {os.path.basename(p)}")
    
    def _close(self):
        c=lc(); c['window_size']=self.root.geometry(); c['mode']=self.mode.get()
        c['sigma']=self.sigma.get(); c['dist_div']=self.div.get(); sc(c); self.root.destroy()

def main():
    root=tk.Tk(); a=App(root)
    if len(sys.argv)>1:
        p=sys.argv[1]
        if os.path.isfile(p): root.after(500,lambda:a._load(p))
    root.mainloop()

if __name__=='__main__': main()
