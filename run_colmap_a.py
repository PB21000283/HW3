#!/usr/bin/env python3
"""
物体A Pipeline: 多视角照片 → COLMAP SfM → 3DGS gsplat 重建
"""
import os
import sys
import shutil
import subprocess
import numpy as np
from pathlib import Path

# === 配置 ===
BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
BOTOM_DIR = BASE / "botom"
WORK_DIR = BASE / "object_a_recon"
IMAGE_DIR = WORK_DIR / "images"
COLMAP_DIR = WORK_DIR / "colmap_sparse"
COLMAP_DB = WORK_DIR / "database.db"

# 清理并创建目录
if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
COLMAP_DIR.mkdir(parents=True, exist_ok=True)

# === Step 1: 提取视频帧 ===
print("=" * 50)
print("Step 1: 提取视频帧")
print("=" * 50)

video_path = BOTOM_DIR / "fb5b9eb685c4c0d7f367df2b70975f7b.mp4"
import imageio_ffmpeg
import imageio.v3 as iio

reader = iio.imiter(video_path, plugin="FFMPEG")
frame_count = 0
for idx, frame in enumerate(reader):
    if idx % 2 == 0:  # 每2帧取1帧避免冗余
        out_path = IMAGE_DIR / f"frame_{idx:04d}.jpg"
        iio.imwrite(out_path, frame)
        frame_count += 1
        print(f"  提取帧 {idx} → {out_path.name}")
print(f"共提取 {frame_count} 帧")

# === Step 2: 复制照片 ===
print("\n" + "=" * 50)
print("Step 2: 复制 JPG 照片")
print("=" * 50)

for jpg_file in sorted(BOTOM_DIR.glob("*.jpg")):
    dest = IMAGE_DIR / jpg_file.name
    shutil.copy2(jpg_file, dest)
    print(f"  {jpg_file.name} → images/")

total_images = len(list(IMAGE_DIR.glob("*")))
print(f"总计 {total_images} 张图片")

# === Step 3: 检查图片尺寸 ===
print("\n" + "=" * 50)
print("Step 3: 检查图片信息")
print("=" * 50)

from PIL import Image
sizes = set()
for img_path in sorted(IMAGE_DIR.glob("*")):
    with Image.open(img_path) as img:
        sizes.add(img.size)
        print(f"  {img_path.name}: {img.size[0]}x{img.size[1]}")
print(f"图片尺寸集合: {sizes}")

# === Step 4: 提取特征 (pycolmap SfM) ===
print("\n" + "=" * 50)
print("Step 4: pycolmap SfM 特征提取与匹配")
print("=" * 50)

import pycolmap

# 设置 COLMAP 选项
output_path = str(COLMAP_DIR)
image_dir = str(IMAGE_DIR)

# 重建选项
options = {
    "ba_global_function_tolerance": 0.0,
    "ba_global_max_num_iterations": 50,
    "ba_global_max_refinements": 5,
    "ba_local_max_num_iterations": 25,
    "ba_local_num_images": 6,
}

try:
    # 运行自动重建 (包含特征提取、匹配、稀疏重建)
    reconstruction = pycolmap.automatic_reconstruction(
        image_dir,
        workspace_path=str(WORK_DIR),
        image_names=None,
        quality="low",  # low/medium/high/extreme
        single_camera=False,
        camera_model="SIMPLE_RADIAL",
        verbose=True,
    )
    print(f"\n重建完成! 共 {len(reconstruction.images)} 个注册图像")
    print(f"相机数量: {len(reconstruction.cameras)}")
    
    # 保存结果
    reconstruction.write(str(COLMAP_DIR))
    print(f"稀疏模型已保存到: {COLMAP_DIR}")
    
except Exception as e:
    print(f"\n自动重建失败: {e}")
    print("尝试手动步骤...")
    
    # 手动执行
    # 特征提取
    print("  提取特征...")
    sift_options = pycolmap.SiftExtractionOptions()
    sift_options.max_image_size = 2000
    sift_options.max_num_features = 8192
    
    device = pycolmap.extract_features_to_database(str(COLMAP_DB), image_dir, sift_options)
    print(f"  使用设备: {device}")
    
    # 特征匹配
    print("  特征匹配...")
    matcher_options = pycolmap.SiftMatchingOptions()
    matcher_options.max_num_matches = 32768
    matcher_options.max_error = 4.0
    
    pycolmap.match_exhaustive(str(COLMAP_DB), sift_options, matcher_options)
    
    # 稀疏重建
    print("  增量式重建...")
    mapper_options = pycolmap.IncrementalPipelineOptions()
    mapper_options.min_num_matches = 5
    mapper_options.ba_global_max_num_iterations = 50
    mapper_options.ba_local_max_num_iterations = 25
    
    reconstruction = pycolmap.incremental_mapping(
        str(COLMAP_DB), image_dir, str(COLMAP_DIR), options=mapper_options
    )
    
    if len(reconstruction) > 0:
        rec = reconstruction[0]
        print(f"  重建完成! {len(rec.images)} 图像, {len(rec.points3D)} 三维点")
        rec.write(str(COLMAP_DIR))
    else:
        print("  重建失败 - 没有足够的匹配")
        sys.exit(1)

print("\n✅ COLMAP 完成!")
print(f"输出目录: {WORK_DIR}")
