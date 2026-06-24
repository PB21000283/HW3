#!/usr/bin/env python3
"""
物体A (苹果) Pipeline: 从视频 → COLMAP SfM
使用 pycolmap 4.0.4 API
"""
import os, sys, shutil
from pathlib import Path
import pycolmap
import numpy as np
from PIL import Image

# === 配置 ===
BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
VIDEO_PATH = BASE / "apple_video" / "d9ffd2629943ec49457c3cf6964915eb.mp4"
WORK_DIR = BASE / "object_a_apple_recon"
IMAGE_DIR = WORK_DIR / "images"
COLMAP_DIR = WORK_DIR / "colmap_sparse"
DB_PATH = str(WORK_DIR / "database.db")
IMAGE_DIR_STR = str(IMAGE_DIR)
COLMAP_DIR_STR = str(COLMAP_DIR)

# 采样参数: 视频 30fps, 506 帧, 每5帧取1帧 → ~101 张
SAMPLE_INTERVAL = 5 

# 清理并创建目录
import subprocess
if WORK_DIR.exists():
    subprocess.run(["rm", "-rf", str(WORK_DIR)], check=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
COLMAP_DIR.mkdir(parents=True, exist_ok=True)

# === Step 1: 从视频提取帧 ===
print("=" * 50)
print("Step 1: 从视频提取帧")
print(f"  视频: {VIDEO_PATH}")
import imageio_ffmpeg
import imageio.v3 as iio

reader = iio.imiter(str(VIDEO_PATH), plugin="FFMPEG")
frame_count = 0
total_frames = 0
for idx, frame in enumerate(reader):
    total_frames += 1
    if idx % SAMPLE_INTERVAL == 0:
        out_path = IMAGE_DIR / f"frame_{idx:04d}.jpg"
        iio.imwrite(str(out_path), frame)
        frame_count += 1

print(f"  视频总帧数: {total_frames}")
print(f"  每 {SAMPLE_INTERVAL} 帧提取1帧, 共提取 {frame_count} 帧")
print(f"  图像分辨率: {frame.shape[1]}x{frame.shape[0]}")

# === Step 2: COLMAP SfM ===
print("\n" + "=" * 50)
print("Step 2: COLMAP SfM")

# 2a. 提取 SIFT 特征
print("  2a. 提取SIFT特征...")
feat_opt = pycolmap.FeatureExtractionOptions()
feat_opt.max_image_size = 2000
feat_opt.num_threads = 8
feat_opt.sift.max_num_features = 8192
feat_opt.sift.first_octave = 0
feat_opt.sift.num_octaves = 4
pycolmap.extract_features(DB_PATH, IMAGE_DIR_STR, extraction_options=feat_opt)
print("  特征提取完成!")

# 2b. 特征匹配
print("  2b. 特征匹配 (exhaustive)...")
match_opt = pycolmap.FeatureMatchingOptions()
match_opt.sift.max_ratio = 0.8
match_opt.sift.max_distance = 0.7
match_opt.sift.cross_check = True
pycolmap.match_exhaustive(DB_PATH, matching_options=match_opt)
print("  特征匹配完成!")

# 2c. 增量式 SfM 重建
print("  2c. 增量式重建...")
mapper_opt = pycolmap.IncrementalPipelineOptions()
mapper_opt.min_num_matches = 15
mapper_opt.min_model_size = 3
reconstructions = pycolmap.incremental_mapping(
    DB_PATH, IMAGE_DIR_STR, COLMAP_DIR_STR, options=mapper_opt
)

if len(reconstructions) == 0:
    print("  首次重建失败! 尝试降低匹配阈值...")
    mapper_opt.min_num_matches = 8
    mapper_opt.min_model_size = 3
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
print(f"COLMAP输出: {COLMAP_DIR}")
print(f"准备进入3DGS训练阶段!")
