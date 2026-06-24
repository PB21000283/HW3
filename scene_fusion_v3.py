#!/usr/bin/env python3
"""
场景融合 v3: 修复所有可见性问题
- Donut: 正确裁剪512x512单视图 (View 0)
- Zero123: 放大+增亮 128→256
- Garden: 增亮1.3x
- 物体尺寸: 放大约2x
"""

import os, cv2, sys
import numpy as np
from pathlib import Path

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT_DIR = BASE / "fusion_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUT_DIR / "roaming_v3.mp4"
FPS = 24
DURATION = 12
WIDTH, HEIGHT = 1280, 720

# ── Asset paths ──────────────────────────────────────────────
GARDEN_DIR    = BASE / "360_v2" / "garden" / "images_4"
OBJA_IMG_DIR  = BASE / "object_a_recon" / "images"
ZERO123_VIDEO = BASE / "threestudio/outputs/zero123-apple-fast/apple_[64, 128]_fast@20260622-084047/save/it100-val.mp4"
DONUT_SAVE    = BASE / "threestudio/outputs/dreamfusion-sd/a_glazed_donut@20260618-143942/save"

# ── Helpers ──────────────────────────────────────────────────

def load_images_uint8(path, max_n=None, target_size=None):
    """Load images from directory, optionally resize."""
    p = Path(path)
    imgs = []
    for f in sorted(p.glob("*")):
        if f.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        if target_size:
            img = cv2.resize(img, target_size)
        imgs.append(img)
        if max_n and len(imgs) >= max_n:
            break
    return imgs


def load_donut_views(path, max_n=20):
    """Load DreamFusion donut renders, extracting View 0 from 512x1536 grids."""
    p = Path(path)
    views = []
    for f in sorted(p.glob("it*-0.png")):  # it200-0.png, it400-0.png, ...
        if f.name.endswith('_donut.png') or f.name.endswith('_test.png'):
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        # Grid is 3 views of 512x512 → extract View 0
        if img.shape[1] >= 1536:
            img = img[:, 0:512]  # View 0: first 512 columns
        # Resize to decent size
        img = cv2.resize(img, (320, 320))
        views.append(img)
        if len(views) >= max_n:
            break
    return views


def load_zero123_views(video_path, max_n=30):
    """Extract Zero123 apple renders from val video (View 2 of 128x4 grid)."""
    frames = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  WARNING: Cannot open {video_path}")
        return frames
    while len(frames) < max_n:
        ret, frame = cap.read()
        if not ret:
            break
        # Frame is 128x512 = 4 views of 128x128 side by side
        # View 2 (cols 256:384) is the rendered apple
        view = frame[:, 256:384].copy()  # 128x128
        # Upscale and brighten
        view = cv2.resize(view, (256, 256), interpolation=cv2.INTER_CUBIC)
        # Brighten: scale by 1.5x then gamma correct
        view_f = view.astype(np.float32)
        view_f = np.clip(view_f * 1.8, 0, 255)
        # Add slight contrast
        mean_val = view_f.mean()
        view_f = np.clip((view_f - mean_val) * 1.3 + mean_val, 0, 255)
        frames.append(view_f.astype(np.uint8))
    cap.release()
    return frames


def grabcut_mask(img, iterations=3):
    """GrabCut foreground segmentation for Object A photos."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Define foreground rect: center region (80% of image)
    margin = 0.10
    rect = (int(w * margin), int(h * margin),
            int(w * (1 - 2*margin)), int(h * (1 - 2*margin)))
    
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    
    try:
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 
                    iterations, cv2.GC_INIT_WITH_RECT)
    except:
        # Fallback: center-weighted mask
        yy, xx = np.ogrid[:h, :w]
        cx, cy = w // 2, h // 2
        dist = np.sqrt(((xx - cx) / (w * 0.4)) ** 2 + ((yy - cy) / (h * 0.4)) ** 2)
        mask = (dist < 1.0).astype(np.uint8) * 3  # GC_FGD
    
    # Extract alpha
    alpha = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    
    # Smooth edges
    alpha = cv2.GaussianBlur(alpha, (15, 15), 5)
    return alpha.astype(np.float32) / 255.0


def white_bg_alpha(img, thresh=180, blur=11):
    """Alpha from white/light background."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
    fg = cv2.GaussianBlur(fg, (blur, blur), 4)
    return fg.astype(np.float32) / 255.0


def composite(bg, fg, x, y, w, h, alpha):
    """Alpha-blend foreground onto background."""
    fg_rs = cv2.resize(fg, (w, h)).astype(np.float32)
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
    f_p = fg_rs[oy1:oy2, ox1:ox2]
    
    bg[y1:y2, x1:x2] = (roi * (1 - a_p) + f_p * a_p).astype(np.uint8)
    return bg


def draw_shadow(bg, x, y, w, h, strength=0.25):
    """Draw elliptical shadow under object."""
    sx = x + int(w * 0.05)
    sy = y + int(h * 0.90)
    sw = int(w * 0.90)
    sh = max(int(h * 0.08), 4)
    
    if sw < 3 or sh < 3:
        return bg
    
    # Build elliptical shadow
    yy, xx = np.ogrid[:sh, :sw]
    cx, cy = sw / 2, 0
    rx, ry = sw * 0.45, sh * 1.5
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    shadow = np.clip((1.0 - dist) * strength, 0, strength)
    
    sy1 = max(0, sy)
    sy2 = min(bg.shape[0], sy + sh)
    sx1 = max(0, sx)
    sx2 = min(bg.shape[1], sx + sw)
    if sy2 <= sy1 or sx2 <= sx1:
        return bg
    
    roi = bg[sy1:sy2, sx1:sx2].astype(np.float32)
    s_part = shadow[:sy2-sy1, :sx2-sx1]
    
    for c in range(3):
        roi[:, :, c] = roi[:, :, c] * (1 - s_part)
    
    bg[sy1:sy2, sx1:sx2] = roi.astype(np.uint8)
    return bg


def draw_label(bg, text, x, y, color, font_scale=0.45):
    """Draw text label with dark outline."""
    cv2.putText(bg, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(bg, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, color, 1, cv2.LINE_AA)


# ── Main ─────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Scene Fusion v3: Fixed Compositing")
    print("=" * 60)
    
    # ── Load assets ──
    print("\n[1/5] Loading assets...")
    
    garden = load_images_uint8(GARDEN_DIR, max_n=80, target_size=(WIDTH, HEIGHT))
    print(f"  Garden: {len(garden)} images ({WIDTH}x{HEIGHT})")
    
    obj_a_raw = load_images_uint8(OBJA_IMG_DIR, max_n=30, target_size=(512, 512))
    print(f"  Object A: {len(obj_a_raw)} photos (512x512)")
    
    obj_b = load_zero123_views(ZERO123_VIDEO, max_n=10)
    print(f"  Object B (Zero123): {len(obj_b)} renders")
    
    obj_c = load_donut_views(DONUT_SAVE, max_n=20)
    print(f"  Object C (DreamFusion): {len(obj_c)} renders")
    
    if not garden:
        print("ERROR: No garden images!")
        sys.exit(1)
    if not obj_a_raw:
        print("ERROR: No Object A photos!")
        sys.exit(1)
    
    # ── Prepare masks ──
    print("\n[2/5] Computing masks...")
    
    # Object A: GrabCut on downscaled version for speed
    a_masked = []
    for i, img in enumerate(obj_a_raw):
        if (i + 1) % 10 == 0:
            print(f"  A mask {i+1}/{len(obj_a_raw)}")
        # Downscale for GrabCut speed
        small = cv2.resize(img, (256, 256))
        alpha_small = grabcut_mask(small, iterations=3)
        alpha = cv2.resize(alpha_small, (512, 512))
        a_masked.append(alpha)
    
    # Object B: white background alpha
    b_masks = [white_bg_alpha(f) for f in obj_b]
    
    # Object C: white background alpha  
    c_masks = [white_bg_alpha(f) for f in obj_c]
    
    # ── Layout ──
    print("\n[3/5] Setting up layout...")
    
    # Larger objects for visibility
    M = 30  # margin from edges
    
    # Object A: Left side, larger
    A_W, A_H = 320, 320
    A_X = M + 30
    A_Y = HEIGHT - A_H - M
    
    # Object B: Center, large
    B_W, B_H = 280, 280
    B_X = (WIDTH - B_W) // 2
    B_Y = HEIGHT - B_H - M - 10
    
    # Object C: Right side, larger
    C_W, C_H = 320, 320
    C_X = WIDTH - C_W - M - 30
    C_Y = HEIGHT - C_H - M
    
    # ── Brighten garden ──
    print("\n[4/5] Rendering frames...")
    garden_bright = []
    for g in garden:
        gb = g.astype(np.float32)
        gb = np.clip(gb * 1.35, 0, 255).astype(np.uint8)
        garden_bright.append(gb)
    
    n_frames = FPS * DURATION
    frame_files = []
    
    for i in range(n_frames):
        t = i / n_frames
        
        # Cycle through garden backgrounds
        bg_idx = (i * 3) % len(garden_bright)
        bg = garden_bright[bg_idx].copy()
        
        # ── Object A: COLMAP + 3DGS Apple ──
        ai = int((i * 3.5) % len(a_masked))
        bounce = int(np.sin(i * 0.04) * 12)
        draw_shadow(bg, A_X, A_Y + bounce + A_H - 15, A_W, 12)
        composite(bg, obj_a_raw[ai], A_X, A_Y + bounce, A_W, A_H, a_masked[ai])
        draw_label(bg, "A: COLMAP + 3DGS", A_X + 5, A_Y - 10, (80, 220, 80))
        
        # ── Object B: Zero123 Apple (rotating) ──
        bi = int((i * 2.0) % len(obj_b))
        scale_b = 1.0 + 0.06 * np.sin(i * 0.10)
        bw, bh = int(B_W * scale_b), int(B_H * scale_b)
        bx = B_X - (bw - B_W) // 2
        by = B_Y + int(np.cos(i * 0.045) * 8) - (bh - B_H) // 2
        draw_shadow(bg, bx, by + bh - 15, bw, 12)
        composite(bg, obj_b[bi], bx, by, bw, bh, b_masks[bi])
        draw_label(bg, "B: Zero123 (Img→3D)", bx + 5, by - 10, (150, 200, 255))
        
        # ── Object C: DreamFusion Donut (rotating) ──
        ci = int((i * 2.5) % len(obj_c))
        rot_c = int(np.sin(i * 0.05) * 8)
        draw_shadow(bg, C_X, C_Y + rot_c + C_H - 15, C_W, 12)
        composite(bg, obj_c[ci], C_X, C_Y + rot_c, C_W, C_H, c_masks[ci])
        draw_label(bg, "C: DreamFusion (Text→3D)", C_X + 5, C_Y - 10, (255, 190, 60))
        
        # ── HUD ──
        # Title bar background
        cv2.rectangle(bg, (0, 0), (WIDTH, 38), (0, 0, 0), -1)
        cv2.rectangle(bg, (0, 0), (WIDTH, 38), (40, 40, 40), -1)
        
        title = "3D AI Fusion Scene — Mip-NeRF 360 Garden"
        draw_label(bg, title, WIDTH//2 - 220, 28, (255, 255, 255), 0.55)
        
        # Legend at bottom
        cv2.rectangle(bg, (0, HEIGHT - 25), (WIDTH, HEIGHT), (0, 0, 0), -1)
        cv2.rectangle(bg, (0, HEIGHT - 25), (WIDTH, HEIGHT), (30, 30, 30), -1)
        
        legends = [
            ("A: Real 3DGS  (Multi-view)", (80, 220, 80)),
            ("B: Zero123     (Image-to-3D)", (150, 200, 255)),
            ("C: DreamFusion (Text-to-3D)", (255, 190, 60)),
        ]
        for j, (txt, col) in enumerate(legends):
            lx = 15 + j * 420
            draw_label(bg, txt, lx, HEIGHT - 8, col, 0.32)
        
        # Progress bar
        bar_x, bar_y = WIDTH - 180, 10
        bar_w, bar_h = 160, 6
        cv2.rectangle(bg, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
        cv2.rectangle(bg, (bar_x, bar_y), 
                     (bar_x + int(bar_w * t), bar_y + bar_h), 
                     (80, 200, 80), -1)
        cv2.rectangle(bg, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)
        
        # Frame indicator
        frame_text = f"Frame {i+1}/{n_frames}"
        draw_label(bg, frame_text, WIDTH - 180, 36, (200, 200, 200), 0.28)
        
        # Save frame
        fp = str(OUT_DIR / f"v3_{i:04d}.png")
        cv2.imwrite(fp, bg)
        frame_files.append(fp)
        
        if (i + 1) % 36 == 0:
            print(f"  {i+1}/{n_frames} frames rendered")
    
    # ── Encode video ──
    print("\n[5/5] Encoding video...")
    ok = False
    
    # Try ffmpeg first
    try:
        import imageio_ffmpeg, subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        result = subprocess.run([
            ff, "-y", "-framerate", str(FPS),
            "-i", str(OUT_DIR / "v3_%04d.png"),
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p",
            str(OUTPUT_VIDEO)
        ], capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and OUTPUT_VIDEO.exists():
            ok = True
            print("  ffmpeg: OK")
        else:
            print(f"  ffmpeg error: {result.stderr[:200]}")
    except Exception as e:
        print(f"  ffmpeg exception: {e}")
    
    # Fallback: imageio
    if not ok:
        try:
            import imageio.v2 as iio
            w = iio.get_writer(str(OUTPUT_VIDEO), fps=FPS, quality=8,
                              macro_block_size=1)
            for f in frame_files:
                w.append_data(iio.imread(f))
            w.close()
            if OUTPUT_VIDEO.exists():
                ok = True
                print("  imageio: OK")
        except Exception as e:
            print(f"  imageio exception: {e}")
    
    # Cleanup frames
    for f in frame_files:
        try:
            os.remove(f)
        except:
            pass
    
    if ok:
        size_mb = OUTPUT_VIDEO.stat().st_size / (1024 * 1024)
        print(f"\n✅ DONE! Video: {OUTPUT_VIDEO}")
        print(f"   Size: {size_mb:.1f} MB, {n_frames} frames, {FPS} fps, {WIDTH}x{HEIGHT}")
        
        # Quick validation
        cap = cv2.VideoCapture(str(OUTPUT_VIDEO))
        ret, frame = cap.read()
        if ret:
            print(f"   Frame check: mean={frame.mean():.1f}, max={frame.max()}")
        cap.release()
    else:
        print("\n❌ FAILED to encode video!")


if __name__ == "__main__":
    main()
