#!/usr/bin/env python3
"""
物体A Pipeline v2: COLMAP SfM → 3DGS gsplat 重建
使用 pycolmap 4.0.4 API
"""
import os, sys, shutil
from pathlib import Path
import pycolmap
import numpy as np
from PIL import Image

# === 配置 ===
BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
BOTOM_DIR = BASE / "botom"
WORK_DIR = BASE / "object_a_recon"
IMAGE_DIR = WORK_DIR / "images"
COLMAP_DIR = WORK_DIR / "colmap_sparse"
DB_PATH = str(WORK_DIR / "database.db")
IMAGE_DIR_STR = str(IMAGE_DIR)
COLMAP_DIR_STR = str(COLMAP_DIR)

# 清理并创建目录
if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
COLMAP_DIR.mkdir(parents=True, exist_ok=True)

# === Step 1: 从视频提取帧 ===
print("=" * 50)
print("Step 1: 提取视频帧")
import imageio_ffmpeg
import imageio.v3 as iio

video_path = BOTOM_DIR / "fb5b9eb685c4c0d7f367df2b70975f7b.mp4"
reader = iio.imiter(str(video_path), plugin="FFMPEG")
frame_count = 0
for idx, frame in enumerate(reader):
    if idx % 2 == 0:
        out_path = IMAGE_DIR / f"frame_{idx:04d}.jpg"
        iio.imwrite(str(out_path), frame)
        frame_count += 1
print(f"提取 {frame_count} 帧")

# === Step 2: 复制照片 ===
print("\nStep 2: 复制照片")
for jpg_file in sorted(BOTOM_DIR.glob("*.jpg")):
    shutil.copy2(jpg_file, IMAGE_DIR / jpg_file.name)
total = len(list(IMAGE_DIR.glob("*")))
print(f"总计 {total} 张图片")

# === Step 3: 图片统一尺寸 ===
print("\nStep 3: 统一图片尺寸")
for img_path in IMAGE_DIR.glob("*.jpg"):
    with Image.open(img_path) as img:
        if img.size != (3072, 4096):
            # 缩放到一致尺寸
            pass  # 保留原始尺寸，COLMAP 可处理不同分辨率
print("保持原始分辨率（COLMAP支持混合分辨率）")

# === Step 4: COLMAP SfM ===
print("\n" + "=" * 50)
print("Step 4: COLMAP SfM")

# 4a. 提取 SIFT 特征
print("  4a. 提取SIFT特征...")
feat_opt = pycolmap.FeatureExtractionOptions()
feat_opt.max_image_size = 2000
feat_opt.num_threads = 8
feat_opt.sift.max_num_features = 8192
feat_opt.sift.first_octave = 0
feat_opt.sift.num_octaves = 4
pycolmap.extract_features(DB_PATH, IMAGE_DIR_STR, extraction_options=feat_opt)
print("  特征提取完成!")

# 4b. 特征匹配
print("  4b. 特征匹配(exhaustive)...")
match_opt = pycolmap.FeatureMatchingOptions()
match_opt.sift.max_ratio = 0.8
match_opt.sift.max_distance = 0.7
match_opt.sift.cross_check = True
pycolmap.match_exhaustive(DB_PATH, matching_options=match_opt)
print("  特征匹配完成!")

# 4c. 增量式 SfM 重建
print("  4c. 增量式重建...")
mapper_opt = pycolmap.IncrementalPipelineOptions()
mapper_opt.min_num_matches = 15
mapper_opt.min_model_size = 3
reconstructions = pycolmap.incremental_mapping(
    DB_PATH, IMAGE_DIR_STR, COLMAP_DIR_STR, options=mapper_opt
)

if len(reconstructions) == 0:
    print("  重建失败! 尝试降低匹配阈值...")
    mapper_opt.min_num_matches = 8
    reconstructions = pycolmap.incremental_mapping(
        DB_PATH, IMAGE_DIR_STR, COLMAP_DIR_STR, options=mapper_opt
    )

if len(reconstructions) > 0:
    rec = reconstructions[0]
    print(f"\n✅ 重建成功!")
    print(f"  注册图像: {len(rec.images)}")
    print(f"  三维点: {len(rec.points3D)}")
    print(f"  相机: {len(rec.cameras)}")
    rec.write(COLMAP_DIR_STR)
else:
    print("❌ 重建失败 - 没有足够的匹配")
    sys.exit(1)

print(f"\n输出目录: {WORK_DIR}")
