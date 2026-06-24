#!/usr/bin/env python3
"""
物体A (苹果) Pipeline v2: 3 张照片 → pycolmap SfM
尝试宽松参数处理少量视角
"""
import os, sys, shutil
from pathlib import Path
import pycolmap
import numpy as np

# === 配置 ===
BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
WORK_DIR = BASE / "object_a_apple_recon"
IMAGE_DIR = WORK_DIR / "images"
COLMAP_DIR = WORK_DIR / "colmap_sparse"
DB_PATH = str(WORK_DIR / "database.db")
IMAGE_DIR_STR = str(IMAGE_DIR)
COLMAP_DIR_STR = str(COLMAP_DIR)

# 清理并创建目录
import subprocess
if WORK_DIR.exists():
    subprocess.run(["rm", "-rf", str(WORK_DIR)], check=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
COLMAP_DIR.mkdir(parents=True, exist_ok=True)

# 复制 3 张苹果照片
print("Step 1: 复制苹果照片")
apple_imgs = ["apple.png", "apple2.png", "apple3.png"]
for img_name in apple_imgs:
    src = BASE / img_name
    if src.exists():
        # 转为 jpg (pycolmap 对 jpg 支持更好)
        from PIL import Image
        img = Image.open(src).convert('RGB')
        dst = IMAGE_DIR / (Path(img_name).stem + ".jpg")
        img.save(str(dst), quality=95)
        print(f"  {img_name} -> {dst.name} ({img.size[0]}x{img.size[1]})")
    else:
        print(f"  ERROR: {img_name} not found!")

total = len(list(IMAGE_DIR.glob("*")))
print(f"总计 {total} 张图片")

# 统一尺寸（可选，帮助匹配）
print("\nStep 2: 统一图片尺寸")
max_w, max_h = 800, 800
for img_path in IMAGE_DIR.glob("*.jpg"):
    from PIL import Image
    with Image.open(img_path) as img:
        if img.size[0] > max_w or img.size[1] > max_h:
            ratio = min(max_w/img.size[0], max_h/img.size[1])
            new_size = (int(img.size[0]*ratio), int(img.size[1]*ratio))
            img = img.resize(new_size, Image.LANCZOS)
            img.save(str(img_path), quality=95)
            print(f"  Resized {img_path.name}: {img.size}")

# COLMAP SfM (极度宽松参数)
print("\n" + "=" * 50)
print("Step 3: COLMAP SfM (宽松参数)")

# 提取 SIFT 特征
print("  3a. 提取SIFT特征...")
feat_opt = pycolmap.FeatureExtractionOptions()
feat_opt.max_image_size = 2000
feat_opt.num_threads = 8
feat_opt.sift.max_num_features = 8192
feat_opt.sift.first_octave = -1  # 更大的图像尺度
feat_opt.sift.num_octaves = 6
feat_opt.sift.octave_resolution = 4  # 更多octave
pycolmap.extract_features(DB_PATH, IMAGE_DIR_STR, extraction_options=feat_opt)
print("  特征提取完成!")

# 特征匹配
print("  3b. 特征匹配 (exhaustive)...")
match_opt = pycolmap.FeatureMatchingOptions()
match_opt.sift.max_ratio = 0.9  # 更宽松
match_opt.sift.max_distance = 0.9  # 更宽松
match_opt.sift.cross_check = False  # 关闭交叉检查
pycolmap.match_exhaustive(DB_PATH, matching_options=match_opt)
print("  特征匹配完成!")

# 增量式 SfM 重建
print("  3c. 增量式重建...")

# 先检查匹配数量
import sqlite3
conn = sqlite3.connect(DB_PATH)
matches_count = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
two_view_count = conn.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
print(f"  数据库匹配对: {matches_count}")
print(f"  两视图几何: {two_view_count}")
conn.close()

if matches_count == 0:
    print("  ❌ 没有匹配！图像可能没有共同特征。")
    sys.exit(1)

# 尝试多次不同参数
for min_matches in [5, 3, 1]:
    print(f"\n  尝试 min_num_matches={min_matches}...")
    mapper_opt = pycolmap.IncrementalPipelineOptions()
    mapper_opt.min_num_matches = min_matches
    mapper_opt.min_model_size = min_matches
    mapper_opt.init_min_num_inliers = max(5, min_matches*2)
    mapper_opt.abs_pose_min_num_inliers = max(5, min_matches*2)
    mapper_opt.ba_global_max_num_iterations = 50
    mapper_opt.ba_local_max_num_iterations = 10
    mapper_opt.ba_global_images_freq = 100
    mapper_opt.ba_global_points_freq = 100
    mapper_opt.ba_global_max_refinements = 2
    mapper_opt.ba_local_max_refinements = 1
    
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
        break
    else:
        print(f"  ❌ 重建失败")

if len(reconstructions) == 0:
    print("\n❌ 所有参数尝试均失败")
    print("建议: 需要重新拍摄清晰的环绕视频 (确保光线充足, 画面不模糊)")
    sys.exit(1)

print(f"\n输出目录: {WORK_DIR}")
print(f"COLMAP输出: {COLMAP_DIR}")
