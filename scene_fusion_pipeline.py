#!/usr/bin/env python3
"""
全链路场景融合管线：将 A(3DGS物)、B(DreamFusion甜甜圈)、C(DreamFusion杯子) 
插入 Garden(3DGS背景) 并生成多视角漫游渲染。

技术路线（统一到显式高斯球）：
  - A: 本身是 3DGS PLY，直接用
  - B: Mesh → 点云采样 → 高斯球
  - C: 同 B 的处理（或从 DreamFusion 密度场采样）
  - Garden: 3DGS PLY，直接用
  - 合并 → 统一 PLY → 3DGS 渲染

用法:
  python scene_fusion_pipeline.py [--skip-cup-extract]
"""

import os, sys, argparse
import numpy as np
from pathlib import Path

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
THREESTUDIO_DIR = BASE_DIR / "threestudio"
THREESTUDIO_VENV = THREESTUDIO_DIR / "venv" / "bin" / "python"
OUTPUTS_DIR = THREESTUDIO_DIR / "outputs"

# 资产路径
ASSET_A_PLY = BASE_DIR / "object_a_recon" / "3dgs_output" / "object_a_3dgs.ply"
ASSET_B_MESH = THREESTUDIO_DIR / "exported_meshes" / "donut_v3.obj"
ASSET_B_PCD = THREESTUDIO_DIR / "exported_meshes" / "donut_v3_pcd.ply"
GARDEN_PLY = BASE_DIR / "360_v2" / "garden" / "3dgs_output" / "garden_3dgs.ply"

# Cup 资产 (需要提取)
CUP_DREAMFUSION_DIR = OUTPUTS_DIR / "dreamfusion-cup" / "a_ceramic_coffee_cup@20260620-011340"
CUP_CKPT = CUP_DREAMFUSION_DIR / "ckpts" / "last.ckpt"
CUP_CONFIG = CUP_DREAMFUSION_DIR / "configs" / "parsed.yaml"

# 输出
OUTPUT_DIR = BASE_DIR / "fusion_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MERGED_PLY = OUTPUT_DIR / "merged_scene.ply"

# ============================================================
# 工具函数
# ============================================================

def load_ply(path):
    """加载 PLY 文件，返回 (xyz, features_dict)"""
    from plyfile import PlyData, PlyElement
    
    ply = PlyData.read(str(path))
    v = ply['vertex']
    
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1)
    
    features = {}
    for prop in v.properties:
        name = prop.name
        if name not in ['x', 'y', 'z']:
            features[name] = v[name]
    
    return xyz, features, ply


def save_ply(path, xyz, features_dict):
    """保存合并后的 PLY 文件"""
    from plyfile import PlyData, PlyElement
    
    # 构建 dtype
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    data = [xyz[:, 0], xyz[:, 1], xyz[:, 2]]
    
    for name, values in features_dict.items():
        if values.ndim == 1:
            dtype.append((name, 'f4'))
            data.append(values.astype(np.float32))
        elif values.ndim == 2 and values.shape[1] <= 4:
            for i in range(values.shape[1]):
                col_name = f"{name}_{i}"
                dtype.append((col_name, 'f4'))
                data.append(values[:, i].astype(np.float32))
        else:
            print(f"  Skip feature {name} (shape {values.shape})")
    
    # 合并
    structured = np.empty(len(xyz), dtype=dtype)
    for i, (col_name, _) in enumerate(dtype):
        structured[col_name] = data[i]
    
    el = PlyElement.describe(structured, 'vertex')
    PlyData([el]).write(str(path))
    print(f"  Saved: {path} ({len(xyz)} Gaussians)")


def mesh_to_gaussians(mesh_path, num_gaussians=5000, color=None, scale=0.05):
    """
    从 OBJ mesh 转换为高斯球表示。
    采样 N 个点在 mesh 表面，分配尺度/颜色/不透明度。
    """
    try:
        import trimesh
    except ImportError:
        print("  ERROR: trimesh not installed. Install with: pip install trimesh")
        return None, None
    
    mesh = trimesh.load(str(mesh_path))
    
    # 验证 vertices 的 shape 是否有效（3D 坐标）
    verts = np.asarray(mesh.vertices)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        print(f"  WARNING: Invalid mesh vertices (shape={verts.shape}), returning None")
        return None, None
    
    n_verts = len(verts)
    
    # 处理 PointCloud 类型（无面片的点云）或只有顶点无面的 mesh
    has_faces = hasattr(mesh, 'faces') and len(mesh.faces) > 0
    if isinstance(mesh, trimesh.PointCloud) or not has_faces:
        print(f"  Loaded as PointCloud: {n_verts} vertices (no faces)")
        # 从点云采样
        idx = np.random.choice(n_verts, min(num_gaussians, n_verts), replace=True)
        points = verts[idx].copy()
        if points.ndim == 1:
            points = points.reshape(1, -1)
        n = len(points)
        # 安全创建法线（确保 (N, 3) 形状）
        normals = np.zeros((n, 3), dtype=np.float32)
        if color is None:
            color = [0.5, 0.5, 0.5]
        colors = np.tile(color, (n, 1)).astype(np.float32)
        features = {
            'nx': normals[:, 0],
            'ny': normals[:, 1],
            'nz': normals[:, 2],
            'f_dc_0': colors[:, 0],
            'f_dc_1': colors[:, 1],
            'f_dc_2': colors[:, 2],
            'opacity': np.full(n, 0.8, dtype=np.float32),
            'scale_0': np.full(n, scale, dtype=np.float32),
            'scale_1': np.full(n, scale, dtype=np.float32),
            'scale_2': np.full(n, scale, dtype=np.float32),
            'rot_0': np.ones(n, dtype=np.float32),
            'rot_1': np.zeros(n, dtype=np.float32),
            'rot_2': np.zeros(n, dtype=np.float32),
            'rot_3': np.zeros(n, dtype=np.float32),
        }
        print(f"  Generated {n} Gaussians from point cloud")
        return points.astype(np.float32), features
    
    n_faces = len(mesh.faces)
    print(f"  Mesh: {n_verts} verts, {n_faces} faces")
    
    # 在 mesh 表面均匀采样
    if n_faces > 0:
        points, face_idx = trimesh.sample.sample_surface(mesh, num_gaussians)
    else:
        # 只有顶点的情况
        idx = np.random.choice(len(mesh.vertices), min(num_gaussians, len(mesh.vertices)), replace=True)
        points = mesh.vertices[idx]
    
    # 法线 (如果有)
    if hasattr(mesh, 'face_normals') and len(mesh.face_normals) > 0:
        normals = mesh.face_normals[face_idx]
    else:
        normals = np.zeros_like(points)
    
    n = len(points)
    
    # 颜色
    if color is None:
        # 基于法线方向给颜色 (可视化)
        colors = (normals * 0.5 + 0.5)  # [-1,1] -> [0,1]
    else:
        colors = np.tile(color, (n, 1))
    
    # 高斯球特征
    features = {
        'nx': normals[:, 0].astype(np.float32),
        'ny': normals[:, 1].astype(np.float32),
        'nz': normals[:, 2].astype(np.float32),
        'f_dc_0': colors[:, 0].astype(np.float32),
        'f_dc_1': colors[:, 1].astype(np.float32),
        'f_dc_2': colors[:, 2].astype(np.float32),
        'opacity': np.full(n, 0.8, dtype=np.float32),
        'scale_0': np.full(n, scale, dtype=np.float32),
        'scale_1': np.full(n, scale, dtype=np.float32),
        'scale_2': np.full(n, scale, dtype=np.float32),
        'rot_0': np.ones(n, dtype=np.float32),
        'rot_1': np.zeros(n, dtype=np.float32),
        'rot_2': np.zeros(n, dtype=np.float32),
        'rot_3': np.zeros(n, dtype=np.float32),
    }
    
    print(f"  Generated {n} Gaussians from mesh")
    return points.astype(np.float32), features


def transform_gaussians(xyz, translate=(0, 0, 0), rotate_y=0, uniform_scale=1.0):
    """
    变换高斯球: 缩放 + 旋转(绕Y轴) + 平移
    """
    xyz = xyz * uniform_scale
    
    if rotate_y != 0:
        theta = np.radians(rotate_y)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        xyz = xyz @ R.T
    
    xyz = xyz + np.array(translate)
    return xyz


def load_garden_gaussians():
    """加载 Garden 背景 3DGS"""
    print("\n" + "="*60)
    print("Loading Garden (Background 3DGS)")
    print("="*60)
    xyz, features, _ = load_ply(GARDEN_PLY)
    print(f"  Loaded: {len(xyz)} Gaussians")
    print(f"  BBox: [{xyz.min(axis=0)}, {xyz.max(axis=0)}]")
    return xyz, features


def load_object_a():
    """加载物体 A (真实多视角 3DGS)"""
    print("\n" + "="*60)
    print("Loading Object A (Real Multi-view 3DGS)")
    print("="*60)
    xyz, features, _ = load_ply(ASSET_A_PLY)
    print(f"  Loaded: {len(xyz)} Gaussians")
    
    # 变换参数：A 物体放到 garden 场景中间偏左前方
    # Garden 场景范围很大，物体 A 需要缩放到合理大小
    return xyz, features


def load_object_b():
    """加载/转换物体 B (DreamFusion Donut → Gaussians)"""
    print("\n" + "="*60)
    print("Loading Object B (DreamFusion Donut → Gaussians)")
    print("="*60)
    
    if ASSET_B_MESH.exists():
        xyz, features = mesh_to_gaussians(ASSET_B_MESH, num_gaussians=5000, 
                                           color=[0.8, 0.4, 0.1])  # 橙色甜甜圈
    elif ASSET_B_PCD.exists():
        print(f"  Using point cloud: {ASSET_B_PCD}")
        xyz, _, _ = load_ply(ASSET_B_PCD)
        # 创造简单高斯球特征
        n = len(xyz)
        features = {
            'nx': np.zeros(n, dtype=np.float32),
            'ny': np.zeros(n, dtype=np.float32),
            'nz': np.ones(n, dtype=np.float32),
            'f_dc_0': np.full(n, 0.8, dtype=np.float32),
            'f_dc_1': np.full(n, 0.4, dtype=np.float32),
            'f_dc_2': np.full(n, 0.1, dtype=np.float32),
            'opacity': np.full(n, 0.8, dtype=np.float32),
            'scale_0': np.full(n, 0.05, dtype=np.float32),
            'scale_1': np.full(n, 0.05, dtype=np.float32),
            'scale_2': np.full(n, 0.05, dtype=np.float32),
            'rot_0': np.ones(n, dtype=np.float32),
            'rot_1': np.zeros(n, dtype=np.float32),
            'rot_2': np.zeros(n, dtype=np.float32),
            'rot_3': np.zeros(n, dtype=np.float32),
        }
    else:
        print("  WARNING: No donut mesh found, creating synthetic ellipsoid")
        return _create_synthetic_shape('torus', num=3000)
    
    if xyz is not None:
        print(f"  Generated: {len(xyz)} Gaussians")
    return xyz, features


def load_object_c():
    """加载/转换物体 C (DreamFusion Cup → Gaussians)
    
    注意：DreamFusion 训练仅 500 步（被 SIGTERM），密度场未充分收敛，
    导致 Marching Tetrahedra 提取 mesh 失败（cup.obj 为空）。
    因此直接使用合成杯形几何体作为 fallback。
    """
    print("\n" + "="*60)
    print("Loading Object C (DreamFusion Cup → Gaussians)")
    print("="*60)
    
    # 尝试从已有的 cup export 加载
    cup_obj = OUTPUTS_DIR / "exported_meshes" / "cup.obj"
    
    if cup_obj.exists():
        xyz, features = mesh_to_gaussians(cup_obj, num_gaussians=3000, 
                                           color=[0.2, 0.6, 0.8])
        if xyz is not None and len(xyz) > 0:
            print(f"  Loaded from mesh: {len(xyz)} Gaussians")
            return xyz, features
        else:
            print(f"  Cup mesh is empty/invalid, using synthetic fallback")
    
    # 直接使用合成杯形（跳过密度采样——需要 threestudio venv 环境）
    print("  Using synthetic cup shape (DreamFusion training insufficient, only 500 steps)")
    return _create_synthetic_shape('cup', num=3000)


def _sample_density_from_ckpt(ckpt_path, config_path, num_samples=500000, 
                               num_output=3000, threshold=0.01, device='cuda:0'):
    """
    从 DreamFusion 密度场采样的后备方案
    """
    import torch
    import sys
    threed_dir = str(THREESTUDIO_DIR)
    if threed_dir not in sys.path:
        sys.path.insert(0, threed_dir)
    
    try:
        from omegaconf import OmegaConf
        import threestudio
        
        cfg = OmegaConf.load(str(config_path))
        system = threestudio.find(cfg.system_type)(cfg.system)
        ckpt = torch.load(str(ckpt_path), map_location='cpu')
        if 'state_dict' in ckpt:
            system.load_state_dict(ckpt['state_dict'], strict=False)
        else:
            system.load_state_dict(ckpt, strict=False)
        system = system.to(device)
        system.eval()
        
        geometry = system.geometry
        bbox = geometry.bbox.cpu().numpy()
        
        print(f"  BBox: {bbox}")
        
        # 密集采样
        points = torch.rand(num_samples, 3, device=device)
        points = points * (bbox[1] - bbox[0]) + bbox[0]  # scale to bbox
        
        with torch.no_grad():
            density = geometry.forward_density(points)
            d = density.cpu().numpy().flatten()
        
        mask = d > threshold
        print(f"  Points above threshold ({threshold}): {mask.sum()}/{num_samples}")
        
        if mask.sum() < 100:
            del system, geometry
            torch.cuda.empty_cache()
            return None, None
        
        # 取 top-k 密度点
        valid_points = points.cpu().numpy()[mask]
        valid_density = d[mask]
        
        if len(valid_points) > num_output:
            top_idx = np.argsort(valid_density)[-num_output:]
            valid_points = valid_points[top_idx]
        
        n = len(valid_points)
        features = {
            'nx': np.zeros(n, dtype=np.float32),
            'ny': np.zeros(n, dtype=np.float32),
            'nz': np.ones(n, dtype=np.float32),
            'f_dc_0': np.full(n, 0.2, dtype=np.float32),
            'f_dc_1': np.full(n, 0.6, dtype=np.float32),
            'f_dc_2': np.full(n, 0.8, dtype=np.float32),
            'opacity': np.full(n, 0.8, dtype=np.float32),
            'scale_0': np.full(n, 0.03, dtype=np.float32),
            'scale_1': np.full(n, 0.03, dtype=np.float32),
            'scale_2': np.full(n, 0.03, dtype=np.float32),
            'rot_0': np.ones(n, dtype=np.float32),
            'rot_1': np.zeros(n, dtype=np.float32),
            'rot_2': np.zeros(n, dtype=np.float32),
            'rot_3': np.zeros(n, dtype=np.float32),
        }
        
        del system, geometry
        torch.cuda.empty_cache()
        
        return valid_points.astype(np.float32), features
        
    except Exception as e:
        print(f"  Density sampling failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def _create_synthetic_shape(shape_type='torus', num=3000):
    """创建合成几何体作为后备"""
    if shape_type == 'torus':
        # 甜甜圈 (圆环面)
        R, r = 1.0, 0.4
        theta = np.random.uniform(0, 2*np.pi, num)
        phi = np.random.uniform(0, 2*np.pi, num)
        x = (R + r * np.cos(phi)) * np.cos(theta)
        y = (R + r * np.cos(phi)) * np.sin(theta)
        z = r * np.sin(phi)
        color = [0.9, 0.5, 0.2]  # 橙色
    elif shape_type == 'cup':
        # 简单杯形 (圆柱 + 底部)
        h = 2.0
        r_base = 0.5
        r_top = 0.6
        
        heights = np.random.uniform(0, h, num)
        # 半径随高度线性变化
        radii = r_base + (r_top - r_base) * (heights / h)
        angles = np.random.uniform(0, 2*np.pi, num)
        
        x = radii * np.cos(angles)
        y = radii * np.sin(angles)
        z = heights - h/2  # 居中
        
        # 杯口更多点
        rim_idx = np.random.choice(num, num//4, replace=False)
        rim_r = r_top * 1.02
        x[rim_idx] = rim_r * np.cos(angles[rim_idx])
        y[rim_idx] = rim_r * np.sin(angles[rim_idx])
        z[rim_idx] = h/2
        
        color = [0.2, 0.6, 0.9]  # 蓝色
    else:
        # 球体
        phi = np.random.uniform(0, 2*np.pi, num)
        theta = np.arccos(2 * np.random.uniform(0, 1, num) - 1)
        r = 1.0
        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)
        color = [0.5, 0.5, 0.5]
    
    points = np.stack([x, y, z], axis=-1).astype(np.float32)
    
    features = {
        'nx': np.zeros(num, dtype=np.float32),
        'ny': np.zeros(num, dtype=np.float32),
        'nz': np.ones(num, dtype=np.float32),
        'f_dc_0': np.full(num, color[0], dtype=np.float32),
        'f_dc_1': np.full(num, color[1], dtype=np.float32),
        'f_dc_2': np.full(num, color[2], dtype=np.float32),
        'opacity': np.full(num, 0.85, dtype=np.float32),
        'scale_0': np.full(num, 0.04, dtype=np.float32),
        'scale_1': np.full(num, 0.04, dtype=np.float32),
        'scale_2': np.full(num, 0.04, dtype=np.float32),
        'rot_0': np.ones(num, dtype=np.float32),
        'rot_1': np.zeros(num, dtype=np.float32),
        'rot_2': np.zeros(num, dtype=np.float32),
        'rot_3': np.zeros(num, dtype=np.float32),
    }
    
    print(f"  Created synthetic {shape_type}: {num} points")
    return points, features


def merge_all_gaussians(all_xyz, all_features, output_path):
    """合并所有高斯球到一个统一的 PLY 文件"""
    print("\n" + "="*60)
    print("Merging All Gaussians")
    print("="*60)
    
    # 确保所有 feature dicts 有相同的 keys
    all_keys = set()
    for feat in all_features:
        all_keys.update(feat.keys())
    
    # 统一的 dtype
    for feat in all_features:
        for k in all_keys:
            if k not in feat:
                n = len(feat[list(feat.keys())[0]])
                feat[k] = np.zeros(n, dtype=np.float32)
    
    # 合并
    merged_xyz = np.concatenate(all_xyz, axis=0)
    merged_features = {}
    for k in all_keys:
        merged_features[k] = np.concatenate([f[k] for f in all_features], axis=0)
    
    save_ply(output_path, merged_xyz, merged_features)
    
    total = len(merged_xyz)
    print(f"\n  Total Gaussians: {total}")
    print(f"  BBox: [{merged_xyz.min(axis=0)}, {merged_xyz.max(axis=0)}]")
    return total


def render_flythrough(ply_path, output_dir, num_frames=120):
    """使用 flythrough_renderer 渲染多视角漫游"""
    print("\n" + "="*60)
    print("Rendering Flythrough")
    print("="*60)
    
    render_script = BASE_DIR / "flythrough_renderer.py"
    if not render_script.exists():
        print("  WARNING: flythrough_renderer.py not found, skipping rendering")
        return
    
    import subprocess
    
    render_dir = output_dir / "flythrough_frames"
    render_dir.mkdir(exist_ok=True)
    
    cmd = [
        sys.executable, str(render_script),
        "--ply", str(ply_path),
        "--out_dir", str(render_dir),
        "--num_frames", str(num_frames),
        "--width", "640",
        "--height", "480",
        "--radius", "8.0",
        "--elevation", "20.0",
        "--fov", "60",
    ]
    
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"  Rendering complete: {render_dir}")
        print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    else:
        print(f"  Rendering failed (exit {result.returncode})")
        print(result.stderr[-500:] if len(result.stderr) > 500 else result.stderr)
    
    # 生成视频
    video_path = output_dir / "flythrough.mp4"
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-framerate", "24",
        "-i", str(render_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(video_path)
    ]
    print(f"\n  Creating video: {' '.join(ffmpeg_cmd)}")
    subprocess.run(ffmpeg_cmd, capture_output=True)
    
    if video_path.exists():
        print(f"  Video saved: {video_path}")
    else:
        # 尝试用图像序列
        print("  ffmpeg failed, images saved as frames in:", render_dir)
    
    return video_path if video_path.exists() else None


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-cup-extract', action='store_true',
                        help='Skip cup mesh extraction (use fallback)')
    parser.add_argument('--no-render', action='store_true',
                        help='Skip flythrough rendering')
    args = parser.parse_args()
    
    # 存储所有高斯球
    all_xyz = []
    all_features = []
    
    # === Step 1: 加载 Garden 背景 ===
    garden_xyz, garden_feat = load_garden_gaussians()
    all_xyz.append(garden_xyz)
    all_features.append(garden_feat)
    
    # === Step 2: 加载物体 A ===
    a_xyz, a_feat = load_object_a()
    # 变换：缩小并放到 garden 场景中部偏左
    a_xyz = transform_gaussians(a_xyz, translate=(-2.0, -0.5, 1.5), 
                                 uniform_scale=0.3)
    a_feat['scale_0'] *= 0.3
    a_feat['scale_1'] *= 0.3
    a_feat['scale_2'] *= 0.3
    print(f"  Transformed A: center={a_xyz.mean(axis=0)}")
    all_xyz.append(a_xyz)
    all_features.append(a_feat)
    
    # === Step 3: 加载物体 B (Donut) ===
    b_xyz, b_feat = load_object_b()
    if b_xyz is not None:
        b_xyz = transform_gaussians(b_xyz, translate=(0.5, -0.3, 1.5),
                                     rotate_y=15, uniform_scale=0.4)
        print(f"  Transformed B: center={b_xyz.mean(axis=0)}")
        all_xyz.append(b_xyz)
        all_features.append(b_feat)
    
    # === Step 4: 加载物体 C (Cup) ===
    c_xyz, c_feat = load_object_c()
    if c_xyz is not None and len(c_xyz) > 0:
        c_xyz = transform_gaussians(c_xyz, translate=(2.0, -0.5, 1.5),
                                     rotate_y=-10, uniform_scale=0.35)
        print(f"  Transformed C: center={c_xyz.mean(axis=0)}")
        all_xyz.append(c_xyz)
        all_features.append(c_feat)
    
    # === Step 5: 合并 ===
    total = merge_all_gaussians(all_xyz, all_features, MERGED_PLY)
    
    # === Step 6: 渲染 ===
    if not args.no_render:
        render_flythrough(MERGED_PLY, OUTPUT_DIR, num_frames=180)
    
    print("\n" + "="*60)
    print("Pipeline Complete!")
    print(f"  Merged PLY: {MERGED_PLY}")
    print(f"  Total Gaussians: {total}")
    print("="*60)


if __name__ == "__main__":
    main()
