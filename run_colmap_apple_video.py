#!/usr/bin/env python3
"""
Apple 视频 COLMAP SfM: 针对视频帧优化
- 增加帧间重叠(减小采样间隔)
- 宽松匹配参数
- 多次尝试不同min_matches
"""
import os, sys, sqlite3, shutil
from pathlib import Path
import pycolmap
import numpy as np
import imageio.v3 as iio

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
VIDEO_PATH = BASE / "apple_video" / "d9ffd2629943ec49457c3cf6964915eb.mp4"
WORK_DIR = BASE / "object_a_apple_recon"
IMAGE_DIR = str(WORK_DIR / "images")
COLMAP_DIR = str(WORK_DIR / "colmap_sparse")
DB_PATH = str(WORK_DIR / "database.db")

# 清理
if Path(IMAGE_DIR).exists():
    for f in Path(IMAGE_DIR).glob("*"):
        f.unlink()

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(COLMAP_DIR, exist_ok=True)

# ============================================
# Step 1: 提取更多帧 (每 1-2 帧取一个)
# ============================================
print("="*50)
print("Step 1: 从视频提取帧 (高重叠率)")

SAMPLE_INTERVAL = 2  # 每2帧取1帧 (30fps → 15fps，帧间重叠大)
reader = iio.imiter(str(VIDEO_PATH), plugin="FFMPEG")
frame_count = 0
for idx, frame in enumerate(reader):
    if idx % SAMPLE_INTERVAL == 0:
        out_path = os.path.join(IMAGE_DIR, f"frame_{idx:04d}.jpg")
        iio.imwrite(out_path, frame)
        frame_count += 1
    if frame_count >= 150:  # 最多150帧
        break

print(f"  提取了 {frame_count} 帧 ({frame.shape[1]}x{frame.shape[0]})")

# ============================================
# Step 2: 特征提取
# ============================================
print("\n" + "="*50)
print("Step 2: 提取 SIFT 特征")

feat_opt = pycolmap.FeatureExtractionOptions()
feat_opt.max_image_size = 2000
feat_opt.num_threads = 8
feat_opt.sift.max_num_features = 8192
feat_opt.sift.first_octave = -1  # 放大图像
feat_opt.sift.num_octaves = 6
pycolmap.extract_features(DB_PATH, IMAGE_DIR, extraction_options=feat_opt)

conn = sqlite3.connect(DB_PATH)
n_kps = conn.execute("SELECT COUNT(*) FROM keypoints").fetchone()[0]
conn.close()
print(f"  特征点总数: {n_kps}")

# ============================================
# Step 3: 特征匹配 (sequential 更好)
# ============================================
print("\n" + "="*50)
print("Step 3: 特征匹配")

# 使用顺序匹配 (更适用于视频帧)
match_opt = pycolmap.FeatureMatchingOptions()
match_opt.sift.max_ratio = 0.9
match_opt.sift.max_distance = 0.9
match_opt.sift.cross_check = False
match_opt.max_num_matches = 32768

# 先尝试顺序匹配
pycolmap.match_sequential(DB_PATH, overlap=10, matching_options=match_opt)

conn = sqlite3.connect(DB_PATH)
n_matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
n_twoview = conn.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
conn.close()
print(f"  匹配对: {n_matches}, 两视图几何: {n_twoview}")

if n_matches < 100:
    print("  匹配太少，尝试穷举匹配...")
    pycolmap.match_exhaustive(DB_PATH, matching_options=match_opt)
    conn = sqlite3.connect(DB_PATH)
    n_matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    conn.close()
    print(f"  穷举匹配对: {n_matches}")

# ============================================
# Step 4: SfM 重建
# ============================================
print("\n" + "="*50)
print("Step 4: SfM 重建")

for min_matches in [15, 10, 5, 3, 1]:
    print(f"\n  尝试 min_num_matches={min_matches}...")
    
    mapper_opt = pycolmap.IncrementalPipelineOptions()
    mapper_opt.min_num_matches = min_matches
    mapper_opt.min_model_size = 3
    mapper_opt.multiple_models = False
    mapper_opt.init_num_trials = 500
    mapper_opt.mapper.init_min_num_inliers = max(10, min_matches * 2)
    mapper_opt.mapper.abs_pose_min_num_inliers = max(8, min_matches * 2)
    mapper_opt.mapper.abs_pose_min_inlier_ratio = 0.1
    mapper_opt.mapper.ba_local_num_images = 5
    mapper_opt.mapper.max_num_models = 1
    
    reconstructions = pycolmap.incremental_mapping(
        DB_PATH, IMAGE_DIR, COLMAP_DIR, options=mapper_opt
    )
    
    if len(reconstructions) > 0:
        rec = reconstructions[0]
        n_imgs = len(rec.images)
        n_pts = len(rec.points3D)
        
        if n_imgs >= 5 and n_pts >= 50:
            print(f"\n  ✅ 重建成功!")
            print(f"     注册图像: {n_imgs}")
            print(f"     三维点:   {n_pts}")
            print(f"     相机:     {len(rec.cameras)}")
            rec.write(COLMAP_DIR)
            break
        else:
            print(f"  ⚠️ 点数太少 ({n_imgs} img, {n_pts} pts)")
    else:
        print(f"  ❌ 失败")

if len(reconstructions) == 0 or len(reconstructions[0].images) < 5:
    print("\n❌ COLMAP 重建不足，但保存已有结果供尝试...")
    if len(reconstructions) > 0:
        reconstructions[0].write(COLMAP_DIR)

print(f"\n输出: {COLMAP_DIR}")
print("准备 3DGS 训练...")
