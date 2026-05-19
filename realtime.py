#!/usr/bin/env python3
"""LED Counter - Realtime MV-CH120-UC"""
import cv2, numpy as np, os, sys, time, ctypes, threading
sys.path.insert(0, '/opt/MVS/Samples/64/Python')
from MvImport.MvCameraControl_class import *
from MvImport.CameraParams_header import *

MODEL = '/home/ai/workspace/led/lr_weights.npy'
LR = np.load(MODEL) if os.path.exists(MODEL) else None

def pp(g):
    v = g.astype(np.float32)
    mn, sd = np.mean(v), np.std(v)
    v = (v - mn) / (sd + 1e-6)
    v = (v - v.min()) / (v.max() - v.min() + 1e-6) * 255
    return cv2.createCLAHE(clipLimit=1.0, tileGridSize=(16,16)).apply(v.astype(np.uint8))

def pred(gray):
    if LR is None: return 0, 0
    g = pp(gray)
    h, w = g.shape
    e = np.abs(cv2.Sobel(g.astype(np.float32), cv2.CV_64F, 0, 1, ksize=3))
    ep = e.mean(axis=1)
    e64 = np.zeros(64)
    for i in range(64):
        s = int(i*h/64); e2 = int((i+1)*h/64); e64[i] = ep[s:e2].mean()
    x = np.concatenate([e64, [1.0]]).astype(np.float32)
    r = float(x @ LR)
    return max(1, round(r)), r

class Cam:
    def __init__(self):
        self.cam = None; self.running = False
    
    def open(self, idx=0):
        dl = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, dl)
        if ret != 0 or dl.nDeviceNum == 0: return False
        print(f"[+] {dl.nDeviceNum} camera(s)")
        
        self.cam = MvCamera()
        dev = cast(dl.pDeviceInfo[idx], POINTER(MV_CC_DEVICE_INFO)).contents
        self.cam.MV_CC_CreateHandle(dev)
        self.cam.MV_CC_OpenDevice()
        
        # 设为Mono8格式 (最简单的格式，免去Bayer解码)
        self.cam.MV_CC_SetEnumValue("PixelFormat", 0x01080001)  # Mono8
        
        self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
        self.cam.MV_CC_SetEnumValue("GainAuto", 0)
        self.cam.MV_CC_SetFloatValue("ExposureTime", 5000.0)
        self.cam.MV_CC_SetFloatValue("Gain", 0.0)
        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        self.cam.MV_CC_StartGrabbing()
        self.running = True
        print("[+] Camera ready (Mono8)")
        return True
    
    def grab(self, timeout=1000):
        if not self.running: return None
        stOut = MV_FRAME_OUT()
        memset(byref(stOut), 0, sizeof(stOut))
        ret = self.cam.MV_CC_GetImageBuffer(stOut, timeout)
        if ret == 0:
            w, h = stOut.stFrameInfo.nWidth, stOut.stFrameInfo.nHeight
            pf = stOut.stFrameInfo.enPixelType
            pBuf = cast(stOut.pBufAddr, POINTER(c_ubyte))
            raw = np.ctypeslib.as_array(pBuf, shape=(stOut.stFrameInfo.nFrameLen,)).copy()
            self.cam.MV_CC_FreeImageBuffer(stOut)
            
            # Mono8直接reshape
            if pf == 0x01080001:  # Mono8
                img = raw[:w*h].reshape(h, w)
                return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            # 其他格式转:先试通道数
            n_chan = 1 if stOut.stFrameInfo.nFrameLen == w * h else 3
            if n_chan == 1:
                img = raw[:w*h].reshape(h, w)
                return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                img = raw[:w*h*3].reshape(h, w, 3)
                return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return None
    
    def set_exp(self, us):
        if self.cam:
            self.cam.MV_CC_SetFloatValue("ExposureTime", float(us))
    
    def close(self):
        if self.cam:
            try:
                self.cam.MV_CC_StopGrabbing()
                self.cam.MV_CC_CloseDevice()
                self.cam.MV_CC_DestroyHandle()
            except: pass

# 主循环
cv2.namedWindow("LED Counter", cv2.WINDOW_NORMAL)
cv2.resizeWindow("LED Counter", 1280, 720)

cam = Cam()
if not cam.open():
    print("[!] Camera failed"); exit()

print("Keys: +/- exp  SPACE=save  ESC=exit")

exp = 5000
cnt_hist = []
fps_t = []
while True:
    t0 = time.time()
    frame = cam.grab()
    if frame is None: continue
    
    cnt, raw = pred(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    
    # 时序平滑
    cnt_hist.append(cnt)
    if len(cnt_hist) > 5: cnt_hist.pop(0)
    smoothed = int(np.median(cnt_hist))
    
    result = frame.copy()
    cv2.putText(result, f"Count: {smoothed}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.putText(result, f"Score: {raw:.2f}  F:{len(fps_t)}", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
    
    fps_t.append(time.time()-t0)
    if len(fps_t) > 30: fps_t.pop(0)
    if sum(fps_t) > 0:
        cv2.putText(result, f"FPS: {len(fps_t)/sum(fps_t):.1f}", 
                    (20, result.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 1)
    
    cv2.imshow("LED Counter", result)
    k = cv2.waitKey(1) & 0xFF
    if k == 27: break
    elif k == 32:
        ts = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f"/home/ai/workspace/led/capture_{ts}_{cnt}.bmp", result)
        print(f"[+] Saved capture_{ts}_{cnt}.bmp")
    elif k == ord('+') or k == ord('='):
        exp = min(100000, exp + 500)
        cam.set_exp(exp)
        print(f"  Exposure: {exp}us")
    elif k == ord('-'):
        exp = max(100, exp - 500)
        cam.set_exp(exp)
        print(f"  Exposure: {exp}us")

cam.close()
cv2.destroyAllWindows()
