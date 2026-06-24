#!/usr/bin/env python3
"""物体A (苹果) Pipeline v3: 直接用已有的matching跑SfM"""
import os, sys, sqlite3
from pathlib import Path
import pycolmap

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
WORK_DIR = BASE / "object_a_apple_recon"
IMAGE_DIR = str(WORK_DIR / "images")
COLMAP_DIR = str(WORK_DIR / "colmap_sparse")
DB_PATH = str(WORK_DIR / "database.db")

# 检查匹配
conn = sqlite3.connect(DB_PATH)
matches_count = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
two_view_count = conn.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
print(f"数据库匹配对: {matches_count}, 两视图几何: {two_view_count}")
conn.close()

if matches_count == 0:
    print("没有匹配，请先运行特征提取和匹配")
    sys.exit(1)

# 清理colmap输出
import shutil
if os.path.exists(COLMAP_DIR):
    shutil.rmtree(COLMAP_DIR)
os.makedirs(COLMAP_DIR, exist_ok=True)

for min_matches in [10, 5, 3, 2, 1]:
    print(f"\n尝试 min_num_matches={min_matches}...")
    mapper_opt = pycolmap.IncrementalPipelineOptions()
    mapper_opt.min_num_matches = min_matches
    mapper_opt.min_model_size = min_matches
    mapper_opt.multiple_models = False
    mapper_opt.init_num_trials = 500
    
    # 降低 mapper 内部的阈值
    mapper_opt.mapper.init_min_num_inliers = max(5, min_matches * 3)
    mapper_opt.mapper.abs_pose_min_num_inliers = max(5, min_matches * 3)
    mapper_opt.mapper.abs_pose_min_inlier_ratio = 0.1
    mapper_opt.mapper.ba_local_num_images = 3
    
    reconstructions = pycolmap.incremental_mapping(
        DB_PATH, IMAGE_DIR, COLMAP_DIR, options=mapper_opt
    )
    
    if len(reconstructions) > 0:
        rec = reconstructions[0]
        print(f"\n✅ 重建成功!")
        print(f"  注册图像: {len(rec.images)}")
        print(f"  三维点: {len(rec.points3D)}")
        print(f"  相机: {len(rec.cameras)}")
        rec.write(COLMAP_DIR)
        break
    else:
        print(f"  ❌ 失败")

if len(reconstructions) == 0:
    print("\n❌ 所有参数均失败")
    sys.exit(1)

print(f"\nCOLMAP输出: {COLMAP_DIR}")
print("准备3DGS训练!")
