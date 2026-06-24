#!/usr/bin/env python3
"""
场景融合 + 漫游渲染 (2D compositing 方案)
将 DreamFusion 的中间渲染结果叠加到 Mip-NeRF 360 garden 背景上，
生成漫游视频。

运行: python3 scene_fusion.py
"""
import os, sys, numpy as np
from pathlib import Path
import cv2

BASE       = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3"
OUT_DIR    = f"{BASE}/fusion_output"
VIDEO_OUT  = f"{OUT_DIR}/roaming.mp4"
FPS        = 24
DURATION   = 10  # 秒
WIDTH, HEIGHT = 1280, 720

GARDEN_IMAGES = f"{BASE}/360_v2/garden/images_4"

DONUT_SAVES = f"{BASE}/threestudio/outputs/dreamfusion-sd/a_glazed_donut@20260618-143942/save"
CUP_SAVES   = f"{BASE}/threestudio/outputs/dreamfusion-cup/a_ceramic_coffee_cup@20260620-011340/save"


def load_images(path, sort=True):
    """加载目录下所有图片"""
    import cv2
    files = sorted(Path(path).glob("*")) if sort else list(Path(path).glob("*"))
    imgs = []
    for f in files:
        if f.suffix.lower() in ('.png', '.jpg', '.jpeg'):
            img = cv2.imread(str(f))
            if img is not None:
                imgs.append(img)
    return imgs


def create_alpha_mask(img, bg_thresh=230):
    """为渲染图创建 alpha mask (白色背景 -> 透明)"""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 反向: 白色区域 mask=0 (透明), 物体 mask=1 (不透明)
    _, mask = cv2.threshold(gray, bg_thresh, 255, cv2.THRESH_BINARY_INV)
    # 轻微 feathering
    mask = cv2.GaussianBlur(mask, (5, 5), 1.0)
    return mask.astype(float) / 255.0


def blend_object(bg, obj, x, y, w, h, mask=None):
    """将物体贴到背景上"""
    obj_resized = cv2.resize(obj, (w, h))
    
    if mask is not None:
        mask_resized = cv2.resize(mask, (w, h))
        if len(mask_resized.shape) == 2:
            mask_resized = mask_resized[:, :, np.newaxis]
    else:
        mask_resized = np.ones((h, w, 1), dtype=np.float32)
    
    # 确保边界内
    y1, y2 = max(0, y), min(bg.shape[0], y + h)
    x1, x2 = max(0, x), min(bg.shape[1], x + w)
    obj_y1 = max(0, -y)
    obj_x1 = max(0, -x)
    obj_y2 = obj_y1 + (y2 - y1)
    obj_x2 = obj_x1 + (x2 - x1)
    
    if obj_y2 <= obj_y1 or obj_x2 <= obj_x1:
        return bg
    
    roi = bg[y1:y2, x1:x2].astype(np.float32)
    obj_piece = obj_resized[obj_y1:obj_y2, obj_x1:obj_x2].astype(np.float32)
    m = mask_resized[obj_y1:obj_y2, obj_x1:obj_x2]
    
    blended = roi * (1 - m) + obj_piece * m
    bg[y1:y2, x1:x2] = blended.astype(np.uint8)
    return bg


def create_vignette(img, strength=0.3):
    """添加暗角"""
    import cv2
    h, w = img.shape[:2]
    X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    R = np.sqrt(X**2 + Y**2)
    vignette = 1 - R * strength
    vignette = np.clip(vignette, 0, 1)
    img_v = (img.astype(np.float32) * vignette[:,:,np.newaxis]).astype(np.uint8)
    return img_v


def add_shadow(bg, x, y, w, h, alpha=0.3):
    """在物体下方添加简单椭圆阴影"""
    import cv2
    shadow = np.zeros((h//3, w), dtype=np.float32)
    cx, cy = w//2, h//6
    for i in range(shadow.shape[0]):
        for j in range(shadow.shape[1]):
            dx = (j - cx) / (w * 0.45)
            dy = (i - cy) / (h * 0.15)
            val = 1 - min(np.sqrt(dx**2 + dy**2), 1.0)
            shadow[i, j] = val * alpha
    
    sy, sx = y + int(h * 0.8), x
    sy1, sy2 = max(0, sy), min(bg.shape[0], sy + shadow.shape[0])
    sx1, sx2 = max(0, sx), min(bg.shape[1], sx + shadow.shape[1])
    sh_y1 = max(0, -sy)
    sh_x1 = max(0, -sx)
    sh_y2 = sh_y1 + (sy2 - sy1)
    sh_x2 = sh_x1 + (sx2 - sx1)
    
    if sh_y2 > sh_y1 and sh_x2 > sh_x1:
        for c in range(3):
            bg[sy1:sy2, sx1:sx2, c] = (bg[sy1:sy2, sx1:sx2, c].astype(np.float32) * 
                                         (1 - shadow[sh_y1:sh_y2, sh_x1:sh_x2])).astype(np.uint8)
    return bg


def main():
    import cv2
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("Scene Fusion + Roaming Render (2D Compositing)")
    print("=" * 60)
    
    # 加载素材
    print("Loading assets...")
    garden_imgs = load_images(GARDEN_IMAGES)
    donut_imgs  = load_images(DONUT_SAVES)
    cup_imgs    = load_images(CUP_SAVES)
    
    print(f"  Garden background: {len(garden_imgs)} images")
    print(f"  Donut renders: {len(donut_imgs)} images")
    print(f"  Cup renders: {len(cup_imgs)} images")
    
    if not garden_imgs:
        print("ERROR: No garden images found!")
        return
    
    # 为每个渲染图预计算 mask
    donut_masks = [create_alpha_mask(img) for img in donut_imgs] if donut_imgs else []
    cup_masks   = [create_alpha_mask(img) for img in cup_imgs] if cup_imgs else []
    
    n_frames = FPS * DURATION
    frame_files = []
    
    # 甜甜圈位置 (左下)
    donut_x, donut_y = 80, HEIGHT - 350
    donut_w, donut_h = 300, 300
    
    # 杯子位置 (右下)
    cup_x, cup_y = WIDTH - 300, HEIGHT - 380
    cup_w, cup_h = 220, 280
    
    print(f"Rendering {n_frames} frames...")
    
    for i in range(n_frames):
        # 背景图 - 按相机运动序列取
        bg_idx = int((i / n_frames) * len(garden_imgs)) % len(garden_imgs)
        bg = garden_imgs[bg_idx].copy()
        bg = cv2.resize(bg, (WIDTH, HEIGHT))
        
        # 添加标题文字
        title = "DreamFusion Objects in Mip-NeRF 360 Garden Scene"
        cv2.putText(bg, title, (WIDTH//2 - 350, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(bg, f"Frame {i+1}/{n_frames}  |  Garden View {bg_idx+1}/{len(garden_imgs)}", 
                    (WIDTH//2 - 250, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # 添加甜甜圈
        if donut_imgs and donut_masks:
            d_idx = (i // 8) % len(donut_imgs)  # 每8帧换一次
            # 轻微上下浮动
            dy = int(np.sin(i * 0.05) * 10)
            bg = add_shadow(bg, donut_x, donut_y + dy + donut_h - 20, donut_w, 40)
            bg = blend_object(bg, donut_imgs[d_idx], donut_x, donut_y + dy, 
                            donut_w, donut_h, donut_masks[d_idx])
            # 标签
            cv2.putText(bg, "Donut (step ~1281)", (donut_x + 40, donut_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 150), 2)
        
        # 添加杯子
        if cup_imgs and cup_masks:
            c_idx = ((i + 4) // 8) % len(cup_imgs)
            cy = int(np.cos(i * 0.05) * 8)
            bg = add_shadow(bg, cup_x, cup_y + cy + cup_h - 20, cup_w, 40)
            bg = blend_object(bg, cup_imgs[c_idx], cup_x, cup_y + cy,
                            cup_w, cup_h, cup_masks[c_idx])
            cv2.putText(bg, "Cup (step ~531)", (cup_x + 30, cup_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 240), 2)
        
        # 暗角效果
        bg = create_vignette(bg, 0.25)
        
        # 保存
        frame_path = f"{OUT_DIR}/frame_{i:04d}.png"
        cv2.imwrite(frame_path, bg)
        frame_files.append(frame_path)
        
        if (i + 1) % 30 == 0:
            print(f"  Frame {i+1}/{n_frames} ({((i+1)/n_frames*100):.0f}%)")
    
    print(f"Rendered {n_frames} frames")
    
    # 生成视频
    print(f"Creating video: {VIDEO_OUT}")
    import imageio
    writer = imageio.get_writer(VIDEO_OUT, fps=FPS, quality=8, macro_block_size=None)
    for f in frame_files:
        img = imageio.imread(f)
        writer.append_data(img)
    writer.close()
    
    # 清理中间帧 (可选)
    # for f in frame_files:
    #     os.remove(f)
    
    print(f"\n✅ Done! Video saved: {VIDEO_OUT}")
    print(f"   Frames saved in: {OUT_DIR}/")

if __name__ == "__main__":
    main()
