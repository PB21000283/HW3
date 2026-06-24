#!/usr/bin/env python3
"""
增强版场景融合 + 漫游视频渲染 (2D Compositing)
将三个物体 A(真实3DGS)、B(DreamFusion甜甜圈)、C(DreamFusion杯子)
叠加到 Mip-NeRF 360 Garden 背景，生成多视角漫游视频。

物体 A 使用原始照片（掩码分割背景），
物体 B/C 使用 DreamFusion 训练中间渲染。
"""

import os, sys, cv2
import numpy as np
from pathlib import Path

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT_DIR = BASE / "fusion_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# — 配置 —
OUTPUT_VIDEO = OUT_DIR / "flythrough_merged.mp4"
FPS = 24
DURATION = 12  # 秒
WIDTH, HEIGHT = 1280, 720

# 素材路径
GARDEN_IMAGES = BASE / "360_v2" / "garden" / "images_4"
OBJECT_A_IMAGES = BASE / "object_a_recon" / "images"
DONUT_SAVES = BASE / "threestudio/outputs/dreamfusion-sd/a_glazed_donut@20260618-143942/save"
CUP_SAVES = BASE / "threestudio/outputs/dreamfusion-cup/a_ceramic_coffee_cup@20260620-011340/save"


def load_images(path, sort=True):
    """加载目录下所有图片"""
    files = sorted(Path(path).glob("*")) if sort else list(Path(path).glob("*"))
    imgs = []
    for f in files:
        if f.suffix.lower() in ('.png', '.jpg', '.jpeg'):
            img = cv2.imread(str(f))
            if img is not None:
                imgs.append(img)
    return imgs


def remove_background(img, bg_thresh=200, edge_feather=5):
    """
    简单背景移除：基于亮度阈值 + GrabCut 精修
    返回 (foreground_rgba, alpha_mask)
    """
    h, w = img.shape[:2]
    
    # 创建矩形 ROI (假设物体居中)
    margin = int(min(w, h) * 0.1)
    rect = (margin, margin, w - 2*margin, h - 2*margin)
    
    # GrabCut
    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    try:
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
    except:
        # Fallback: simple threshold
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, bg_thresh, 255, cv2.THRESH_BINARY_INV)
    
    # 0=背景, 1=前景, 2=可能背景, 3=可能前景
    alpha = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
    
    # 形态学清理 + 羽化
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
    if edge_feather > 0:
        alpha = cv2.GaussianBlur(alpha, (edge_feather*2+1, edge_feather*2+1), edge_feather/2)
    
    return alpha.astype(np.float32) / 255.0


def create_alpha_mask(img, bg_thresh=230):
    """为渲染图创建 alpha mask (白色背景 -> 透明)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, bg_thresh, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.GaussianBlur(mask, (7, 7), 2.0)
    return mask.astype(np.float32) / 255.0


def blend_object(bg, obj, x, y, w, h, alpha):
    """将物体贴到背景上 (alpha blending)"""
    obj_rs = cv2.resize(obj, (w, h)).astype(np.float32)
    a_rs = cv2.resize(alpha, (w, h))
    if len(a_rs.shape) == 2:
        a_rs = a_rs[:, :, np.newaxis]
    
    # 裁剪到背景内
    y1, y2 = max(0, y), min(bg.shape[0], y + h)
    x1, x2 = max(0, x), min(bg.shape[1], x + w)
    if y2 <= y1 or x2 <= x1:
        return bg
    
    obj_y1, obj_x1 = max(0, -y), max(0, -x)
    obj_y2 = obj_y1 + (y2 - y1)
    obj_x2 = obj_x1 + (x2 - x1)
    
    roi = bg[y1:y2, x1:x2].astype(np.float32)
    obj_piece = obj_rs[obj_y1:obj_y2, obj_x1:obj_x2]
    a_piece = a_rs[obj_y1:obj_y2, obj_x1:obj_x2]
    
    bg[y1:y2, x1:x2] = (roi * (1 - a_piece) + obj_piece * a_piece).astype(np.uint8)
    return bg


def add_shadow(bg, x, y, w, h, alpha=0.35):
    """在物体下方添加椭圆阴影"""
    sx, sy = x + w//10, y + int(h * 0.85)
    sw, sh = int(w * 0.8), int(h * 0.12)
    
    shadow = np.zeros((sh, sw), dtype=np.float32)
    cx, cy = sw//2, sh//2
    for i in range(sh):
        for j in range(sw):
            dx = (j - cx) / (sw * 0.45)
            dy = (i - cy) / (sh * 0.4)
            val = 1 - min(np.sqrt(dx**2 + dy**2), 1.0)
            shadow[i, j] = val * alpha
    
    sy1, sy2 = max(0, sy), min(bg.shape[0], sy + sh)
    sx1, sx2 = max(0, sx), min(bg.shape[1], sx + sw)
    if sy2 <= sy1 or sx2 <= sx1:
        return bg
    
    for c in range(3):
        bg[sy1:sy2, sx1:sx2, c] = (
            bg[sy1:sy2, sx1:sx2, c].astype(np.float32) * 
            (1 - shadow[:sy2-sy1, :sx2-sx1])
        ).astype(np.uint8)
    return bg


def add_label(bg, text, x, y, color=(255, 255, 255), size=0.55):
    """添加文字标签"""
    cv2.putText(bg, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)
    cv2.putText(bg, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1)


def main():
    print("=" * 60)
    print("Enhanced Scene Fusion Renderer")
    print("=" * 60)
    
    # — 加载素材 —
    print("\n[1/5] Loading assets...")
    garden_imgs = load_images(GARDEN_IMAGES)
    object_a_imgs = load_images(OBJECT_A_IMAGES)
    donut_imgs = load_images(DONUT_SAVES)
    cup_imgs = load_images(CUP_SAVES)
    
    print(f"  Garden: {len(garden_imgs)} images")
    print(f"  Object A (real): {len(object_a_imgs)} images")
    print(f"  Donut (B): {len(donut_imgs)} renders")
    print(f"  Cup (C): {len(cup_imgs)} renders")
    
    if not garden_imgs:
        print("ERROR: No garden images!")
        return
    
    # — 预处理 Mask —
    print("\n[2/5] Computing alpha masks...")
    
    # Object A: GrabCut for a few images (first N, cached)
    a_masks = []
    n_a_mask = min(len(object_a_imgs), 20)  # 只为前20张计算mask
    for i, img in enumerate(object_a_imgs[:n_a_mask]):
        if (i + 1) % 5 == 0:
            print(f"  A mask {i+1}/{n_a_mask}")
        a_masks.append(remove_background(img, bg_thresh=200))
    # 剩余的使用最近的mask
    a_masks = (a_masks * (len(object_a_imgs) // n_a_mask + 1))[:len(object_a_imgs)]
    
    donut_masks = [create_alpha_mask(img) for img in donut_imgs] if donut_imgs else []
    cup_masks = [create_alpha_mask(img) for img in cup_imgs] if cup_imgs else []
    
    # — 布局 —
    print("\n[3/5] Setting up scene layout...")
    MARGIN = 60
    
    # 物体 A: 左下角 (真实物体)
    A_W, A_H = 280, 280
    A_X = MARGIN + 20
    A_Y = HEIGHT - A_H - MARGIN - 20
    
    # 物体 B (甜甜圈): 中下方
    B_W, B_H = 300, 300
    B_X = (WIDTH - B_W) // 2
    B_Y = HEIGHT - B_H - MARGIN
    
    # 物体 C (杯子): 右下角
    C_W, C_H = 200, 260
    C_X = WIDTH - C_W - MARGIN - 20
    C_Y = HEIGHT - C_H - MARGIN
    
    # — 渲染 —
    n_frames = FPS * DURATION
    print(f"\n[4/5] Rendering {n_frames} frames...")
    
    frame_files = []
    
    for i in range(n_frames):
        # 背景 - 平滑漫游
        t = i / n_frames
        bg_idx = int(t * len(garden_imgs)) % len(garden_imgs)
        bg = garden_imgs[bg_idx].copy()
        bg = cv2.resize(bg, (WIDTH, HEIGHT))
        
        # — 物体 A: 真实3DGS重建 —
        if object_a_imgs:
            a_idx = int(((i * 3) % len(object_a_imgs)))  # 快速旋转效果
            a_img = object_a_imgs[a_idx]
            a_mask = a_masks[a_idx % len(a_masks)]
            # 轻微呼吸动画
            dy_a = int(np.sin(i * 0.03) * 8)
            add_shadow(bg, A_X, A_Y + dy_a + A_H - 15, A_W, 20)
            blend_object(bg, a_img, A_X, A_Y + dy_a, A_W, A_H, a_mask)
            add_label(bg, "Object A: Real 3DGS", A_X + 30, A_Y - 8,
                      color=(180, 255, 180))
        
        # — 物体 B: DreamFusion 甜甜圈 —
        if donut_imgs:
            d_idx = ((i * 2) // 6) % len(donut_imgs)
            dy_b = int(np.sin(i * 0.04 + 1.0) * 10)
            add_shadow(bg, B_X, B_Y + dy_b + B_H - 15, B_W, 25)
            blend_object(bg, donut_imgs[d_idx], B_X, B_Y + dy_b, B_W, B_H, 
                        donut_masks[d_idx % len(donut_masks)])
            add_label(bg, "Object B: Text-to-3D (DreamFusion)", B_X + 15, B_Y - 8,
                      color=(255, 200, 100))
        
        # — 物体 C: DreamFusion 杯子 —
        if cup_imgs:
            c_idx = ((i * 2 + 3) // 6) % len(cup_imgs)
            dy_c = int(np.cos(i * 0.04) * 7)
            add_shadow(bg, C_X, C_Y + dy_c + C_H - 15, C_W, 15)
            blend_object(bg, cup_imgs[c_idx], C_X, C_Y + dy_c, C_W, C_H,
                        cup_masks[c_idx % len(cup_masks)])
            add_label(bg, "Object C: Image-to-3D (Zero123)", C_X - 40, C_Y - 8,
                      color=(150, 200, 255))
        
        # — 叠加信息 —
        # 标题
        title = "3D Scene Fusion: Real 3DGS + DreamFusion + Zero123 in Mip-NeRF 360 Garden"
        cv2.putText(bg, title, (WIDTH//2 - 420, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 进度条
        bar_w = 200
        bar_x = WIDTH - bar_w - 30
        bar_y = 18
        cv2.rectangle(bg, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), (80, 80, 80), -1)
        progress_w = int(bar_w * t)
        cv2.rectangle(bg, (bar_x, bar_y), (bar_x + progress_w, bar_y + 8), 
                      (100, 200, 100), -1)
        cv2.putText(bg, f"Frame {i+1}/{n_frames}", (WIDTH - 220, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # 方法标签（底部图例）
        legend_y = HEIGHT - 25
        legend_items = [
            ("A: COLMAP + 3DGS (Real photo recon)", (80, 220, 80)),
            ("B: DreamFusion SDS (Text → 3D)", (255, 200, 100)),
            ("C: Zero123 + DreamFusion (Image → 3D)", (150, 200, 255)),
        ]
        legend_x = 20
        for text, color in legend_items:
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0][0]
            cv2.putText(bg, text, (legend_x, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
            legend_x += tw + 20
        
        # 保存
        frame_path = str(OUT_DIR / f"composite_{i:04d}.png")
        cv2.imwrite(frame_path, bg)
        frame_files.append(frame_path)
        
        if (i + 1) % 30 == 0:
            print(f"  Frame {i+1}/{n_frames} ({((i+1)/n_frames*100):.0f}%)")
    
    # — 合成视频 —
    print(f"\n[5/5] Creating video...")
    
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        import subprocess
        
        cmd = [
            ffmpeg, "-y",
            "-framerate", str(FPS),
            "-i", str(OUT_DIR / "composite_%04d.png"),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(OUTPUT_VIDEO)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if OUTPUT_VIDEO.exists():
            size_mb = OUTPUT_VIDEO.stat().st_size / 1024 / 1024
            print(f"  Video saved: {OUTPUT_VIDEO} ({size_mb:.1f} MB)")
        else:
            print("  ffmpeg failed, trying imageio...")
            raise Exception("ffmpeg failed")
    except:
        import imageio.v2 as imageio
        writer = imageio.get_writer(str(OUTPUT_VIDEO), fps=FPS, quality=8)
        for f in frame_files:
            img = imageio.imread(f)
            writer.append_data(img)
        writer.close()
        if OUTPUT_VIDEO.exists():
            print(f"  Video saved via imageio: {OUTPUT_VIDEO}")
    
    # 清理临时帧
    for f in frame_files:
        try:
            os.remove(f)
        except:
            pass
    
    print(f"\n" + "=" * 60)
    print("DONE!")
    print(f"  Video: {OUTPUT_VIDEO}")
    print(f"  Frames: {n_frames}, Duration: {DURATION}s, FPS: {FPS}")
    print("=" * 60)


if __name__ == "__main__":
    main()
