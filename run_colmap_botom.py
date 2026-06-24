#!/usr/bin/env python3
"""
物体A COLMAP 改进版重建 (pycolmap 4.0.4)
- HIGH quality: 更多特征点 (16384)，更精细匹配
- 输出到 object_a_recon_v2/
"""
import os, sys, shutil
import numpy as np
from pathlib import Path
import pycolmap

# === 配置 ===
BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
BOTOM_DIR = BASE / "botom"
WORK_DIR = BASE / "object_a_recon_v2"
IMAGE_DIR = WORK_DIR / "images"
COLMAP_OUT = WORK_DIR / "colmap_sparse"
DATABASE_PATH = str(WORK_DIR / "database.db")

# 清理
if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
COLMAP_OUT.mkdir(parents=True, exist_ok=True)

# === Step 1: 从视频提取帧 ===
print("=" * 60)
print("Step 1: 提取视频帧 (每2帧取1帧)")
print("=" * 60)

import imageio_ffmpeg
import imageio.v3 as iio

video_path = BOTOM_DIR / "fb5b9eb685c4c0d7f367df2b70975f7b.mp4"
reader = iio.imiter(video_path, plugin="FFMPEG")
frame_count = 0
for idx, frame in enumerate(reader):
    if idx % 2 == 0:
        out_path = IMAGE_DIR / f"frame_{idx:04d}.jpg"
        iio.imwrite(out_path, frame)
        frame_count += 1
print(f"  共提取 {frame_count} 帧")

# === Step 2: 复制手机照片 ===
print("\n" + "=" * 60)
print("Step 2: 复制 JPG 照片 (4张高质量)")
print("=" * 60)
for jpg_file in sorted(BOTOM_DIR.glob("*.jpg")):
    dest = IMAGE_DIR / jpg_file.name
    shutil.copy2(jpg_file, dest)
    print(f"  {jpg_file.name} → images/")

total = len(list(IMAGE_DIR.glob("*")))
print(f"  总计 {total} 张图片")

# === Step 3: 特征提取 (HIGH quality) ===
print("\n" + "=" * 60)
print("Step 3: SIFT 特征提取 (16384 特征点/图)")
print("=" * 60)

# ImageReaderOptions: 每张图片独立相机 SIMPLE_RADIAL
reader_options = pycolmap.ImageReaderOptions()
reader_options.camera_model = "SIMPLE_RADIAL"

# FeatureExtractionOptions: 更多特征点
extraction_options = pycolmap.FeatureExtractionOptions()
extraction_options.max_image_size = 3200
extraction_options.sift.max_num_features = 16384  # HIGH: 比默认8192多一倍
extraction_options.sift.first_octave = 0

pycolmap.extract_features(
    database_path=DATABASE_PATH,
    image_path=str(IMAGE_DIR),
    camera_mode=pycolmap.CameraMode.AUTO,  # 视频帧和照片可能不同相机
    reader_options=reader_options,
    extraction_options=extraction_options,
    device=pycolmap.Device.auto,
)
print("  特征提取完成!")

# === Step 4: 特征匹配 (Exhaustive + guided) ===
print("\n" + "=" * 60)
print("Step 4: 穷举特征匹配 (guided matching)")
print("=" * 60)

# FeatureMatchingOptions
matching_options = pycolmap.FeatureMatchingOptions()
matching_options.max_num_matches = 32768
matching_options.guided_matching = True  # guided matching for better quality

print(f"  匹配图片对: {total*(total-1)//2} 对")
pycolmap.match_exhaustive(
    database_path=DATABASE_PATH,
    matching_options=matching_options,
    device=pycolmap.Device.auto,
)
print("  特征匹配完成!")

# === Step 5: 稀疏重建 ===
print("\n" + "=" * 60)
print("Step 5: 增量式稀疏重建")
print("=" * 60)

# IncrementalPipelineOptions
pipeline_options = pycolmap.IncrementalPipelineOptions()
pipeline_options.min_num_matches = 15
pipeline_options.multiple_models = True
pipeline_options.max_num_models = 50
pipeline_options.max_model_overlap = 20
pipeline_options.min_model_size = 10
pipeline_options.num_threads = -1  # 使用所有CPU核心

# 运行增量式重建
reconstructions = pycolmap.incremental_mapping(
    database_path=DATABASE_PATH,
    image_path=str(IMAGE_DIR),
    output_path=str(COLMAP_OUT),
    options=pipeline_options,
)

if len(reconstructions) > 0:
    # 选最佳模型 (最多注册图像)
    best = reconstructions[0]
    for r in reconstructions:
        if len(r.images) > len(best.images):
            best = r
    
    print(f"\n✅ 重建成功!")
    print(f"  总模型数: {len(reconstructions)}")
    print(f"  最佳模型:")
    print(f"    注册图像: {len(best.images)}")
    print(f"    三维点: {len(best.points3D)}")
    print(f"    相机: {len(best.cameras)}")
    
    # 保存最佳模型
    best.write(str(COLMAP_OUT))
    print(f"\n稀疏模型已保存到: {COLMAP_OUT}")
else:
    print("❌ 重建失败 - 没有足够的匹配")
    sys.exit(1)

# === Step 6: 评估 ===
print("\n" + "=" * 60)
print("Step 6: 重建质量评估")
print("=" * 60)

ratio = len(best.images) / total * 100
print(f"  注册率: {len(best.images)}/{total} ({ratio:.1f}%)")

# 显示图片尺度
print(f"  图像分辨率: {IMAGE_DIR}")

print(f"\n输出目录: {WORK_DIR}")
