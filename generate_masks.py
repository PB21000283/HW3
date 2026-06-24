#!/usr/bin/env python3
"""
为 Object A 训练图像生成中心加权椭圆掩码。
360度物体拍摄 → 物体始终在画面中心 → 椭圆掩码即可分离前景。
"""
import os, struct, numpy as np
from pathlib import Path
import cv2

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
IMG_DIR = BASE / "object_a_recon_v2/images"
MASK_DIR = BASE / "object_a_recon_v2/masks"
MASK_DIR.mkdir(exist_ok=True)

def read_next_bytes(fid, n, fmt):
    return np.array(struct.unpack('<' + fmt, fid.read(n)))

# Read COLMAP data to get image names
sparse = BASE / "object_a_recon_v2/colmap_sparse/1"
images = {}
with open(sparse / 'images.bin', 'rb') as f:
    n = read_next_bytes(f, 8, 'Q')[0]
    print(f"COLMAP registered images: {n}")
    for _ in range(n):
        props = read_next_bytes(f, 64, 'idddddddi')
        image_id = int(props[0])
        qvec = np.array(props[1:5])
        tvec = np.array(props[5:8])
        camera_id = int(props[8])
        name = b''
        while True:
            ch = f.read(1)
            if ch == b'\x00' or not ch: break
            name += ch
        name_str = name.decode('ascii', errors='replace')
        n_pts = int(read_next_bytes(f, 8, 'Q')[0])
        f.seek(n_pts * 24, 1)
        images[image_id] = name_str

print(f"Generating masks for {len(images)} images...")
count = 0
for img_id, name in images.items():
    img_path = IMG_DIR / name
    if not img_path.exists():
        # Try with .png extension
        alt = IMG_DIR / (name.rsplit('.', 1)[0] + '.png')
        if alt.exists():
            img_path = alt
        else:
            print(f"  WARNING: {name} not found")
            continue
    
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  WARNING: cannot read {name}")
        continue
    
    h, w = img.shape[:2]
    
    # Create elliptical mask centered in image
    # Object typically occupies the center 40-60% of the image
    # Use a soft Gaussian falloff from center
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    cx, cy = w / 2, h / 2
    
    # Elliptical radii (cover ~60% of image)
    rx, ry = w * 0.30, h * 0.35
    
    # Distance from center in elliptical coordinates
    dx = (xx - cx) / rx
    dy = (yy - cy) / ry
    dist = np.sqrt(dx**2 + dy**2)
    
    # Soft mask: full weight up to 0.5 radius, then falloff to 0 at 1.0
    # Using sigmoid-like smoothstep
    mask = 1.0 - np.clip((dist - 0.3) / 0.7, 0, 1)
    # Smooth the edges
    mask = mask ** 2  # Sharper falloff
    
    # Save mask
    mask_name = name.rsplit('.', 1)[0] + '_mask.png'
    mask_uint8 = (mask * 255).astype(np.uint8)
    cv2.imwrite(str(MASK_DIR / mask_name), mask_uint8)
    count += 1

print(f"  ✓ Generated {count} masks → {MASK_DIR}/")
