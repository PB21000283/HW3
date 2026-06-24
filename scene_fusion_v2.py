#!/usr/bin/env python3
"""
场景融合 v2: 快速版 — 跳过昂贵 GrabCut，使用简单阈值 + 边缘检测。
三个物体插入 Garden 背景:
  A: 真实3DGS苹果照片, B: Zero123苹果渲染, C: DreamFusion甜甜圈
"""

import os, cv2
import numpy as np
from pathlib import Path

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT_DIR = BASE / "fusion_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUT_DIR / "roaming_v2.mp4"
FPS = 24
DURATION = 12
WIDTH, HEIGHT = 1280, 720

GARDEN_IMAGES = BASE / "360_v2" / "garden" / "images_4"
OBJECT_A_IMAGES = BASE / "object_a_recon" / "images"
ZERO123_APPLE_VIDEO = BASE / "threestudio/outputs/zero123-apple-fast/apple_[64, 128]_fast@20260622-084047/save/it100-val.mp4"
DONUT_SAVES = BASE / "threestudio/outputs/dreamfusion-sd/a_glazed_donut@20260618-143942/save"


def load_images(path, max_n=None, pre_resize=None):
    p = Path(path)
    files = sorted(p.glob("*"))
    imgs = []
    for f in files:
        if f.suffix.lower() in ('.png', '.jpg', '.jpeg'):
            img = cv2.imread(str(f))
            if img is not None:
                if pre_resize:
                    img = cv2.resize(img, pre_resize)
                imgs.append(img)
                if max_n and len(imgs) >= max_n:
                    break
    return imgs


def extract_zero123_views(video_path):
    """提取 view 2 (columns 256-384) from Zero123 val video"""
    frames = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        view = frame[:, 256:384]
        frames.append(view)
    cap.release()
    return frames


def fast_mask(img, edge_margin=0.08, blur=7):
    """快速前景分割：用图像边缘+中心区域估计前景"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 基于边缘检测的简单前景估计
    edges = cv2.Canny(gray, 30, 100)
    edges = cv2.dilate(edges, np.ones((5,5), np.uint8), iterations=2)
    
    # 创建中心区域 mask（假设物体居中）
    mh, mw = int(h * edge_margin), int(w * edge_margin)
    mask = np.ones((h, w), dtype=np.uint8) * 255
    mask[:mh, :] = 0
    mask[-mh:, :] = 0
    mask[:, :mw] = 0
    mask[:, -mw:] = 0
    
    # 对边缘区域：如果边缘密度低（背景），则mask掉
    # 简化：直接用中心区域 + flood fill
    cx, cy = w//2, h//2
    
    # 简单方法：用颜色距离判断背景
    # 采样四个角作为背景色
    corners = [
        gray[0, 0], gray[0, -1],
        gray[-1, 0], gray[-1, -1]
    ]
    bg_color = np.mean(corners)
    
    # 与背景色差异
    diff = np.abs(gray.astype(float) - bg_color)
    alpha = (diff > 20).astype(np.uint8) * 255
    
    # 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel, iterations=2)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel, iterations=1)
    alpha = cv2.GaussianBlur(alpha, (blur, blur), blur/2)
    
    return alpha.astype(np.float32) / 255.0


def white_bg_mask(img, thresh=200, blur=7):
    """白底渲染图 → alpha mask"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.GaussianBlur(mask, (blur, blur), 2.0)
    return mask.astype(np.float32) / 255.0


def blend(bg, obj, x, y, w, h, alpha):
    obj_rs = cv2.resize(obj, (w, h)).astype(np.float32)
    a_rs = cv2.resize(alpha, (w, h))
    if len(a_rs.shape) == 2:
        a_rs = a_rs[:, :, np.newaxis]
    y1, y2 = max(0, y), min(bg.shape[0], y + h)
    x1, x2 = max(0, x), min(bg.shape[1], x + w)
    if y2 <= y1 or x2 <= x1:
        return bg
    oy1, ox1 = max(0, -y), max(0, -x)
    oy2, ox2 = oy1 + (y2 - y1), ox1 + (x2 - x1)
    roi = bg[y1:y2, x1:x2].astype(np.float32)
    a_p = a_rs[oy1:oy2, ox1:ox2]
    o_p = obj_rs[oy1:oy2, ox1:ox2]
    bg[y1:y2, x1:x2] = (roi * (1 - a_p) + o_p * a_p).astype(np.uint8)
    return bg


def shadow(bg, x, y, w, h, s=0.3):
    sx, sy = x + w//10, y + int(h * 0.88)
    sw, sh = int(w * 0.8), max(int(h * 0.10), 5)
    if sw < 1 or sh < 1:
        return bg
    shd = np.zeros((sh, sw), dtype=np.float32)
    cx, cy = sw//2, sh//2
    for i in range(sh):
        for j in range(sw):
            dx = (j - cx) / (sw * 0.45)
            dy = (i - cy) / (sh * 0.4)
            shd[i,j] = max(0, 1 - min(np.sqrt(dx**2+dy**2), 1.0)) * s
    sy1, sy2 = max(0, sy), min(bg.shape[0], sy + sh)
    sx1, sx2 = max(0, sx), min(bg.shape[1], sx + sw)
    if sy2 <= sy1 or sx2 <= sx1:
        return bg
    for c in range(3):
        bg[sy1:sy2, sx1:sx2, c] = (bg[sy1:sy2, sx1:sx2, c].astype(np.float32) *
                                     (1 - shd[:sy2-sy1, :sx2-sx1])).astype(np.uint8)
    return bg


def label(bg, text, x, y, color, size=0.4):
    cv2.putText(bg, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0,0,0), 3)
    cv2.putText(bg, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1)


def main():
    print("=" * 60)
    print("Fast Scene Fusion: A + B + C in Garden")
    print("=" * 60)
    
    # Load assets
    print("[1/4] Loading...")
    garden = load_images(GARDEN_IMAGES, max_n=100, pre_resize=(WIDTH, HEIGHT))
    print(f"  Garden: {len(garden)} images")
    
    obj_a = load_images(OBJECT_A_IMAGES, max_n=40, pre_resize=(512, 512))
    print(f"  Object A: {len(obj_a)} photos")
    
    obj_b = extract_zero123_views(ZERO123_APPLE_VIDEO)
    print(f"  Object B: {len(obj_b)} views")
    
    obj_c = load_images(DONUT_SAVES)
    print(f"  Object C: {len(obj_c)} renders")
    
    if not garden:
        print("ERROR: No garden!")
        return
    
    # Masks
    print("[2/4] Computing masks...")
    a_masks = []
    for i, img in enumerate(obj_a):
        if (i+1) % 10 == 0:
            print(f"  A mask {i+1}/{len(obj_a)}")
        a_masks.append(fast_mask(img))
    
    b_masks = [white_bg_mask(f) for f in obj_b]
    c_masks = [white_bg_mask(f) for f in obj_c]
    
    # Layout
    print("[3/4] Rendering...")
    M = 40  # margin
    A_W, A_H = 200, 200
    A_X, A_Y = M + 10, HEIGHT - A_H - M
    
    B_W, B_H = 180, 180
    B_X, B_Y = (WIDTH - B_W)//2, HEIGHT - B_H - M
    
    C_W, C_H = 240, 240
    C_X, C_Y = WIDTH - C_W - M - 10, HEIGHT - C_H - M
    
    n_frames = FPS * DURATION
    frame_files = []
    
    for i in range(n_frames):
        t = i / n_frames
        bg_idx = int(t * 0.5 * len(garden)) % len(garden)
        bg = garden[bg_idx].copy()
        
        # Object A
        ai = int((i * 3.5) % len(obj_a))
        dy_a = int(np.sin(i * 0.045) * 8)
        shadow(bg, A_X, A_Y + dy_a + A_H - 10, A_W, 15)
        blend(bg, obj_a[ai], A_X, A_Y + dy_a, A_W, A_H, a_masks[ai])
        label(bg, "A: COLMAP + 3DGS", A_X, A_Y - 8, (100,255,100))
        
        # Object B
        bi = int((i * 2) % len(obj_b))
        dy_b = int(np.cos(i * 0.05 + 1.5) * 10)
        sc = 1.0 + 0.05 * np.sin(i * 0.12)
        bw, bh = int(B_W*sc), int(B_H*sc)
        bx, by = B_X - (bw-B_W)//2, B_Y + dy_b - (bh-B_H)//2
        shadow(bg, bx, by + bh - 10, bw, 15)
        blend(bg, obj_b[bi], bx, by, bw, bh, b_masks[bi])
        label(bg, "B: Zero123", B_X, B_Y - 8, (150,200,255))
        
        # Object C
        ci = int((i * 2.5) % len(obj_c))
        dy_c = int(np.sin(i * 0.04 + 0.8) * 6)
        shadow(bg, C_X, C_Y + dy_c + C_H - 12, C_W, 15)
        blend(bg, obj_c[ci], C_X, C_Y + dy_c, C_W, C_H, c_masks[ci])
        label(bg, "C: DreamFusion", C_X + 10, C_Y - 8, (255,200,100))
        
        # HUD
        title = "3D Scene Fusion — Mip-NeRF 360 Garden"
        cv2.putText(bg, title, (WIDTH//2-280, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 3)
        cv2.putText(bg, title, (WIDTH//2-280, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 1)
        
        # Legend
        ly = HEIGHT - 18
        for j, (txt, col) in enumerate([
            ("A: Real 3DGS", (100,255,100)),
            ("B: Zero123 (Img→3D)", (150,200,255)),
            ("C: DreamFusion (Text→3D)", (255,200,100))
        ]):
            lx = 15 + j * 280
            cv2.putText(bg, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0,0,0), 2)
            cv2.putText(bg, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1)
        
        # Progress
        bx_, by_ = WIDTH - 160, 14
        cv2.rectangle(bg, (bx_, by_), (bx_+140, by_+5), (60,60,60), -1)
        cv2.rectangle(bg, (bx_, by_), (bx_+int(140*t), by_+5), (80,200,80), -1)
        
        fp = str(OUT_DIR / f"v2_{i:04d}.png")
        cv2.imwrite(fp, bg)
        frame_files.append(fp)
        
        if (i+1) % 30 == 0:
            print(f"  {i+1}/{n_frames}")
    
    # Encode
    print("[4/4] Encoding...")
    ok = False
    try:
        import subprocess, imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-framerate", str(FPS),
            "-i", str(OUT_DIR/"v2_%04d.png"), "-c:v", "libx264",
            "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
            str(OUTPUT_VIDEO)], capture_output=True, timeout=120)
        ok = OUTPUT_VIDEO.exists()
    except:
        pass
    
    if not ok:
        try:
            import imageio.v2 as iio
            w = iio.get_writer(str(OUTPUT_VIDEO), fps=FPS, quality=8)
            for f in frame_files:
                w.append_data(iio.imread(f))
            w.close()
            ok = True
        except:
            pass
    
    for f in frame_files:
        try: os.remove(f)
        except: pass
    
    print(f"\n{'DONE!' if ok else 'FAILED!'}")
    if ok:
        print(f"Video: {OUTPUT_VIDEO} ({OUTPUT_VIDEO.stat().st_size/1024/1024:.1f} MB)")

if __name__ == "__main__":
    main()
