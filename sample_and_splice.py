#!/usr/bin/env python3
"""
不规则物体插入方案：模型→密集点云采样→高斯球转换→代码级PLY拼接

流程:
1. 加载clean 3DGS模型 (988 gaussians)
2. 对每个各向异性高斯按协方差采样，生成密集点云
3. 体素滤波+离群点剔除
4. 每个点转成各向同性高斯球 (isotropic scale, identity rotation)
5. 缩放到目标尺寸，定位到花园
6. 直接拼接到garden PLY
7. 渲染验证视频
"""

import os, sys, math, struct
# 确保ninja在PATH中（gsplat CUDA编译需要）
os.environ['PATH'] = os.path.expanduser('~/.local/bin') + ':' + os.environ.get('PATH', '')
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from plyfile import PlyData, PlyElement
import cv2

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

# ── 路径配置 ────────────────────────────────────────────────
CLEAN_MODEL = BASE / "object_a_recon_v2/3dgs_foreground_clean/model.ply"
GARDEN_PLY  = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"  # 20000高斯

RUN_NAME = "sampled_spheres"
SAMPLED_PLY = OUT / f"sampled_{RUN_NAME}.ply"
MERGED_PLY  = OUT / f"merged_{RUN_NAME}.ply"
FRAMES_DIR  = OUT / f"frames_{RUN_NAME}"
VIDEO_OUT   = OUT / f"roaming_{RUN_NAME}.mp4"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

# ── 渲染参数 ────────────────────────────────────────────────
W, H = 1280, 720
FPS = 24
DURATION = 12
NF = FPS * DURATION
DEVICE = torch.device("cuda:1")
BG_COLOR = np.array([0.55, 0.52, 0.38], np.float32)

# ── 采样参数 ────────────────────────────────────────────────
VOXEL_SIZE = 0.02          # 体素滤波尺寸（模型坐标系，归一化后约1单位大小）
TARGET_POINTS = 8000       # 目标点数（采样后保留）
GAUSSIAN_RADIUS = 0.02    # 高斯球半径（各向同性scale = radius * 3）

# ── 物体摆放参数 ────────────────────────────────────────────
OBJ_POS = np.array([0.0, -1.0, -2.1], np.float32)  # 花园坐标
OBJ_SCALE = 3.5  # 物体在场景中的尺寸（3.5单位宽）

LOOKAT = np.array([0.0, 0.0, -2.0], np.float32)

# ============================================================
# 工具函数
# ============================================================

def fibonacci_sphere(n):
    """生成斐波那契球面上的n个均匀分布点（单位向量）"""
    pts = np.zeros((n, 3), np.float32)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (i / float(n - 1)) * 2.0
        radius = np.sqrt(1.0 - y * y)
        theta = phi * i
        pts[i, 0] = np.cos(theta) * radius
        pts[i, 1] = y
        pts[i, 2] = np.sin(theta) * radius
    return pts


def look_at(camera_pos, look_at_point):
    """计算world→camera变换矩阵"""
    forward = look_at_point - camera_pos
    forward = forward / np.linalg.norm(forward)
    right = np.cross(np.array([0, 0, 1]), forward)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        right = np.array([1, 0, 0])
    else:
        right = right / right_norm
    up = np.cross(forward, right)
    w2c = np.eye(4, dtype=np.float32)
    w2c[0, :3] = right
    w2c[1, :3] = up
    w2c[2, :3] = forward
    w2c[0, 3] = -np.dot(right, camera_pos)
    w2c[1, 3] = -np.dot(up, camera_pos)
    w2c[2, 3] = -np.dot(forward, camera_pos)
    return w2c


def load_3dgs_model(path):
    """加载3DGS PLY模型到torch tensor"""
    ply = PlyData.read(str(path))
    v = ply['vertex']
    
    xyz = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEVICE)
    
    # 检查RGB字段名
    has_fdc = 'f_dc_0' in [p.name for p in v.properties]
    if has_fdc:
        rgb = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1), dtype=torch.float32, device=DEVICE)
    elif 'red' in [p.name for p in v.properties]:
        r = np.array(v['red'], np.float32)
        g = np.array(v['green'], np.float32)
        b = np.array(v['blue'], np.float32)
        if r.max() > 1.0:
            r, g, b = r / 255.0, g / 255.0, b / 255.0
        rgb = torch.tensor(np.stack([r, g, b], -1), dtype=torch.float32, device=DEVICE)
    else:
        raise ValueError(f"Cannot find color in PLY: {[p.name for p in v.properties]}")
    
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    sc = torch.tensor(np.stack([v[f'scale_{i}'] for i in range(3)], -1), dtype=torch.float32, device=DEVICE)
    ro = torch.tensor(np.stack([v[f'rot_{i}'] for i in range(4)], -1), dtype=torch.float32, device=DEVICE)
    ro = F.normalize(ro, dim=-1)
    
    n = len(xyz)
    print(f"  Loaded {n} gaussians from {path}")
    xyz_np = xyz.cpu().numpy()
    print(f"    XYZ: [{xyz_np[:,0].min():.3f},{xyz_np[:,0].max():.3f}] "
          f"[{xyz_np[:,1].min():.3f},{xyz_np[:,1].max():.3f}] "
          f"[{xyz_np[:,2].min():.3f},{xyz_np[:,2].max():.3f}]")
    
    return xyz, rgb, op, sc, ro, n


def render_depth_and_rgb(means, quats, scales, opacities, colors, w2c, K, res):
    """渲染单帧depth和RGB。返回 (depth_map, rgb_map) 均为numpy"""
    from gsplat.rendering import rasterization
    
    w2c_t = torch.tensor(w2c, dtype=torch.float32, device=DEVICE)
    K_t = torch.tensor(K, dtype=torch.float32, device=DEVICE)
    
    with torch.no_grad():
        # 渲染RGB
        rc, al, meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=w2c_t[None],
            Ks=K_t[None],
            width=res, height=res,
            packed=False,
            sh_degree=None,
            render_mode="RGB+D",
        )
        rgb = rc[0].cpu().numpy()  # [H, W, 3]
        depth = meta['render_depth'] if isinstance(meta, dict) else None
    
    # 如果meta没有depth，使用alpha作为近似（可用于判断是否渲染到了）
    if depth is None:
        al_cpu = al[0, ..., 0].cpu().numpy()
        # 如果不能直接拿depth，用alpha判断哪些像素有内容
        has_content = al_cpu > 0.01
        if has_content.any():
            print(f"    Warning: depth not available, using projected mean depth")
            # 近似的：使用gaussians mean的投影深度
            # 简单替代：把所有means投影到image space，取最近的
            depth = np.full((res, res), np.inf, np.float32)
            depth[~has_content] = np.inf
        else:
            depth = np.full((res, res), np.inf, np.float32)
    
    return rgb, depth


def unproject_depth(depth, rgb, w2c, K, res):
    """反投影depth map到点云"""
    # 相机内参
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    # 像素坐标
    v, u = np.mgrid[:res, :res]
    
    # 有效深度
    valid = (depth > 0) & np.isfinite(depth) & (depth < 1e6)
    if not valid.any():
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    
    z = depth[valid]
    x = (u[valid] - cx) * z / fx
    y = (v[valid] - cy) * z / fy
    
    # 相机坐标系下的点
    pts_cam = np.stack([x, y, z], -1).astype(np.float32)  # [N, 3]
    
    # 相机→世界
    # w2c: world→camera, 我们取逆
    c2w = np.linalg.inv(w2c)
    pts_cam_h = np.concatenate([pts_cam, np.ones((len(pts_cam), 1), np.float32)], -1)
    pts_world_h = pts_cam_h @ c2w.T
    pts_world = pts_world_h[:, :3]
    
    # 颜色
    colors = rgb[valid].reshape(-1, 3).astype(np.float32)
    
    return pts_world, colors


def voxel_filter(pts, colors, voxel_size):
    """体素网格下采样"""
    if len(pts) == 0:
        return pts, colors
    
    # 量化到体素网格
    voxel_idx = np.floor(pts / voxel_size).astype(np.int32)
    
    # 使用字典去重
    unique_dict = {}
    for i in range(len(pts)):
        key = tuple(voxel_idx[i])
        if key not in unique_dict:
            unique_dict[key] = (pts[i].copy(), colors[i].copy())
    
    pts_f = np.array([v[0] for v in unique_dict.values()], np.float32)
    col_f = np.array([v[1] for v in unique_dict.values()], np.float32)
    
    return pts_f, col_f


def sample_model_to_pointcloud(xyz, rgb, op, sc, ro, n_gaussians):
    """
    对3DGS模型密集采样为点云。
    方法：对每个各向异性高斯，从其3D分布中采样多点。
    
    每个3DGS高斯是一个3D正态分布 N(mean, Σ)，其中 Σ = R S S^T R^T。
    我们按opacity加权采样，高opacity的高斯采样更多点。
    """
    print(f"\n{'='*60}")
    print(f"Stage 1: Dense Sampling 3DGS → Point Cloud (direct Gaussian sampling)")
    print(f"{'='*60}")
    
    xyz_np = xyz.cpu().numpy()
    op_np = op.cpu().numpy()
    sc_np = sc.cpu().numpy()
    ro_np = ro.cpu().numpy()
    rgb_np = rgb.cpu().numpy()
    
    center = xyz_np.mean(0)
    extent = xyz_np.max(0) - xyz_np.min(0)
    print(f"  Object center: {center}")
    print(f"  Object extent: {extent}")
    
    # 每个高斯的采样数：最少5个，按opacity比例增加
    op_sigmoid = 1 / (1 + np.exp(-op_np))  # sigmoid
    # 基础采样数 + 按opacity加权
    base_samples = 10
    extra_samples = (op_sigmoid / op_sigmoid.max() * 30).astype(int)
    samples_per_gauss = base_samples + extra_samples
    total_samples = samples_per_gauss.sum()
    print(f"  Sampling {total_samples} points from {n_gaussians} gaussians")
    print(f"    Per-gaussian: min={samples_per_gauss.min()}, max={samples_per_gauss.max()}, mean={samples_per_gauss.mean():.1f}")
    
    all_pts = []
    all_colors = []
    
    for i in range(n_gaussians):
        n_samples = samples_per_gauss[i]
        if n_samples == 0:
            continue
        
        mu = xyz_np[i]
        
        # 从rotation quaternion构建旋转矩阵
        qw, qx, qy, qz = ro_np[i, 3], ro_np[i, 0], ro_np[i, 1], ro_np[i, 2]
        R = np.array([
            [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw,     2*qx*qz + 2*qy*qw],
            [2*qx*qy + 2*qz*qw,     1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
            [2*qx*qz - 2*qy*qw,     2*qy*qz + 2*qx*qw,     1 - 2*qx**2 - 2*qy**2]
        ])
        
        # 协方差矩阵: Σ = R S S^T R^T
        S = np.diag(sc_np[i])
        cov = R @ S @ S @ R.T
        
        # 从多元正态分布采样
        try:
            samples = np.random.multivariate_normal(mu, cov, size=n_samples)
        except np.linalg.LinAlgError:
            # 如果协方差奇异，用对角近似
            samples = mu + np.random.randn(n_samples, 3) * sc_np[i]
        
        # 颜色
        colors_i = np.tile(rgb_np[i], (n_samples, 1))
        
        all_pts.append(samples.astype(np.float32))
        all_colors.append(colors_i.astype(np.float32))
    
    pts_all = np.concatenate(all_pts, 0)
    cols_all = np.concatenate(all_colors, 0)
    print(f"  Total raw points: {len(pts_all)}")
    
    # 体素滤波
    pts_f, cols_f = voxel_filter(pts_all, cols_all, VOXEL_SIZE)
    print(f"  After voxel filter ({VOXEL_SIZE}): {len(pts_f)} points")
    
    # 如果点数太多，进一步随机采样
    if len(pts_f) > TARGET_POINTS:
        idx = np.random.choice(len(pts_f), TARGET_POINTS, replace=False)
        pts_f = pts_f[idx]
        cols_f = cols_f[idx]
        print(f"  Random subsampled to {TARGET_POINTS} points")
    
    return pts_f, cols_f


def points_to_gaussian_spheres(points, colors, radius=None):
    """
    将点云转换为各向同性高斯球(Gaussian spheres)。
    
    每个点变成一个3DGS高斯：
    - mean = point position
    - color = point color (SH0 only)
    - opacity = 1.0 (sigmoid后≈0.73)
    - scale = [r, r, r] (各向同性)
    - rotation = [0, 0, 0, 1] (无旋转，球对称)
    """
    if radius is None:
        radius = GAUSSIAN_RADIUS
    
    n = len(points)
    
    # 高斯球的scale（3DGS的scale是标准差的3倍范围）
    # scale_0 = scale_1 = scale_2 = radius
    scales = np.full((n, 3), radius, np.float32)
    
    # Identity rotation (w=1, x=y=z=0)
    rotations = np.zeros((n, 4), np.float32)
    rotations[:, 3] = 1.0
    
    # 高opacity使球体不透明
    # sigmoid(opacity) -> 需要先做inverse sigmoid
    # sigmoid(5.0) ≈ 0.993, sigmoid(4.0) ≈ 0.982
    opacities = np.full(n, 3.0, np.float32)  # sigmoid(3.0)≈0.953
    
    # 确保colors在[0,1]
    colors = np.clip(colors, 0, 1)
    
    print(f"  Converted {n} points to isotropic Gaussian spheres")
    print(f"    Radius: {radius}")
    print(f"    Scale: [{radius}, {radius}, {radius}]")
    print(f"    Opacity (raw): {opacities[0]:.1f}, sigmoid: {1/(1+np.exp(-opacities[0])):.3f}")
    
    return points, colors, opacities, scales, rotations


# ============================================================
# PLY I/O
# ============================================================

def save_ply(path, xyz, colors, opacities, scales, rotations, rgb_255=False):
    """保存为标准3DGS PLY格式（与garden兼容）"""
    n = len(xyz)
    
    # 如果colors是[0,1]范围且需要转成uchar
    if not rgb_255 and colors.max() <= 1.0:
        r = (np.clip(colors[:, 0], 0, 1) * 255).astype(np.uint8)
        g = (np.clip(colors[:, 1], 0, 1) * 255).astype(np.uint8)
        b = (np.clip(colors[:, 2], 0, 1) * 255).astype(np.uint8)
    else:
        r = colors[:, 0].astype(np.uint8)
        g = colors[:, 1].astype(np.uint8)
        b = colors[:, 2].astype(np.uint8)
    
    dt = np.empty(n, [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
    ])
    dt['x'] = xyz[:, 0]; dt['y'] = xyz[:, 1]; dt['z'] = xyz[:, 2]
    dt['nx'] = 0; dt['ny'] = 0; dt['nz'] = 0
    dt['red'] = r; dt['green'] = g; dt['blue'] = b
    dt['opacity'] = opacities
    dt['scale_0'] = scales[:, 0]; dt['scale_1'] = scales[:, 1]; dt['scale_2'] = scales[:, 2]
    dt['rot_0'] = rotations[:, 0]; dt['rot_1'] = rotations[:, 1]
    dt['rot_2'] = rotations[:, 2]; dt['rot_3'] = rotations[:, 3]
    
    PlyData([PlyElement.describe(dt, 'vertex')]).write(str(path))
    size_mb = path.stat().st_size / 1024**2 if path.exists() else 0
    print(f"  Saved: {path} ({n} gaussians, {size_mb:.1f} MB)")


def load_ply_to_tensors(path):
    """加载PLY到torch tensor（用于渲染）"""
    ply = PlyData.read(str(path))
    v = ply['vertex']
    
    xyz = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEVICE)
    
    # 检测RGB字段类型
    has_fdc = 'f_dc_0' in [p.name for p in v.properties]
    
    if has_fdc:
        fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1), dtype=torch.float32, device=DEVICE)
    else:
        r = np.array(v['red'], np.float32)
        g = np.array(v['green'], np.float32)
        b = np.array(v['blue'], np.float32)
        if r.max() > 1.0:
            r, g, b = r / 255.0, g / 255.0, b / 255.0
        fdc = torch.tensor(np.stack([r, g, b], -1), dtype=torch.float32, device=DEVICE)
    
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    sc = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1), dtype=torch.float32, device=DEVICE)
    ro = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1), dtype=torch.float32, device=DEVICE)
    ro = F.normalize(ro, dim=-1)
    
    return xyz, fdc, op, sc, ro


def load_garden_for_merge(path):
    """加载garden PLY，返回numpy数组用于拼接"""
    ply = PlyData.read(str(path))
    v = ply['vertex']
    
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    
    # RGB
    r = np.array(v['red'], np.float32)
    g = np.array(v['green'], np.float32)
    b = np.array(v['blue'], np.float32)
    if r.max() <= 1.0:
        r, g, b = r * 255, g * 255, b * 255
    colors = np.stack([r, g, b], -1).astype(np.uint8)
    
    op = np.array(v['opacity'].copy(), np.float32)
    sc = np.stack([v[f'scale_{i}'] for i in range(3)], -1).astype(np.float32)
    ro = np.stack([v[f'rot_{i}'] for i in range(4)], -1).astype(np.float32)
    
    n = len(xyz)
    print(f"  Loaded garden: {n} gaussians")
    
    return xyz, colors, op, sc, ro


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("Irregular Object → Point Cloud → Gaussian Spheres → Garden Splice")
    print("=" * 60)
    
    # ── Step 1: 加载clean 3DGS模型 ──
    print("\n[1] Loading clean 3DGS model...")
    means, fdc, op, sc, ro, n_g = load_3dgs_model(CLEAN_MODEL)
    
    # ── Step 2: 密集采样为点云 ──
    points, point_colors = sample_model_to_pointcloud(means, fdc, op, sc, ro, n_g)
    
    # 保存采样点云（可视化用）
    sampled_pc_path = OUT / f"sampled_pointcloud_{RUN_NAME}.npz"
    np.savez(sampled_pc_path, points=points, colors=point_colors)
    print(f"\n  Point cloud saved: {sampled_pc_path}")
    print(f"  Points: {points.shape}, Colors: {point_colors.shape}")
    
    # 生成点云多视角预览图
    print(f"\n[1.5] Generating point cloud preview...")
    visualize_pointcloud(points, point_colors)
    
    # ── Step 3: 转成高斯球 ──
    print(f"\n[2] Converting point cloud to Gaussian spheres...")
    # 在模型空间：半径由体素大小决定
    model_radius = VOXEL_SIZE * 1.5  # 比体素稍大，确保球之间紧密连接
    
    gs_xyz, gs_colors, gs_op, gs_sc, gs_ro = points_to_gaussian_spheres(
        points, point_colors, radius=model_radius
    )
    
    # 保存单独的高斯球PLY
    save_ply(SAMPLED_PLY, gs_xyz, gs_colors * 255, gs_op, gs_sc, gs_ro, rgb_255=True)
    
    # ── Step 4: 缩放到目标尺寸并定位到花园 ──
    print(f"\n[3] Scaling and positioning for garden...")
    
    # 使用原始模型extent来计算尺寸（采样点可能有离群点）
    model_extent = (means.cpu().numpy().max(0) - means.cpu().numpy().min(0)).max()
    print(f"  Original model extent: {model_extent:.3f}")
    
    # 缩放因子 = 目标尺寸 / 模型尺寸
    scale_factor = OBJ_SCALE / model_extent
    print(f"  Scale factor: {scale_factor:.3f} (target: {OBJ_SCALE})")
    
    obj_center = gs_xyz.mean(axis=0)
    obj_xyz_c = gs_xyz - obj_center
    obj_xyz_scaled = obj_xyz_c * scale_factor + OBJ_POS
    obj_sc_scaled = gs_sc * scale_factor
    
    print(f"  Positioned at: {OBJ_POS}")
    extent_scaled = obj_xyz_scaled.max(axis=0) - obj_xyz_scaled.min(axis=0)
    print(f"  Final extent: {extent_scaled}")
    print(f"  Final sphere radius: {model_radius * scale_factor:.4f}")
    
    # ── Step 5: 加载garden并拼接 ──
    print(f"\n[4] Loading garden and merging...")
    gar_xyz, gar_colors, gar_op, gar_sc, gar_ro = load_garden_for_merge(GARDEN_PLY)
    
    # 拼接
    merged_xyz = np.concatenate([gar_xyz, obj_xyz_scaled], 0)
    merged_colors = np.concatenate([gar_colors, (gs_colors * 255).astype(np.uint8)], 0)
    merged_op = np.concatenate([gar_op, gs_op], 0)
    merged_sc = np.concatenate([gar_sc, obj_sc_scaled], 0)
    merged_ro = np.concatenate([gar_ro, gs_ro], 0)
    
    total_n = len(merged_xyz)
    print(f"  Merged: {len(gar_xyz)} (garden) + {len(obj_xyz_scaled)} (object) = {total_n} gaussians")
    
    save_ply(MERGED_PLY, merged_xyz, merged_colors, merged_op, merged_sc, merged_ro, rgb_255=True)
    
    # ── Step 6: 渲染视频 ──
    print(f"\n[5] Rendering video...")
    render_video(MERGED_PLY)
    
    print("\n" + "=" * 60)
    print("✅ Done!")
    print(f"   Sampled point cloud: {SAMPLED_PLY}")
    print(f"   Merged scene PLY:    {MERGED_PLY}")
    print(f"   Video:               {VIDEO_OUT}")
    print("=" * 60)


def visualize_pointcloud(points, colors):
    """用matplotlib生成点云多视角预览图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(16, 8))
    
    views = [
        ("Front (X-Y)", 0, 90),
        ("Side (Y-Z)", 0, 0),
        ("Top (X-Z)", 90, -90),
        ("Perspective", 30, -60),
    ]
    
    for i, (title, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 4, i+1, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                  c=colors, s=1, alpha=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.view_init(elev=elev, azim=azim)
        # 等比例
        max_range = max(points.max(0) - points.min(0)) / 2.0
        mid = points.mean(0)
        ax.set_xlim(mid[0]-max_range, mid[0]+max_range)
        ax.set_ylim(mid[1]-max_range, mid[1]+max_range)
        ax.set_zlim(mid[2]-max_range, mid[2]+max_range)
    
    # 2D投影视图
    for i, (title, dims) in enumerate([
        ("XY Projection", (0, 1)),
        ("XZ Projection", (0, 2)),
        ("YZ Projection", (1, 2)),
    ]):
        ax = fig.add_subplot(2, 4, i+5)
        ax.scatter(points[:, dims[0]], points[:, dims[1]],
                  c=colors, s=1, alpha=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_aspect('equal')
        ax.set_xlabel(['X', 'Y', 'Z'][dims[0]])
        ax.set_ylabel(['X', 'Y', 'Z'][dims[1]])
    
    # 点数统计
    ax = fig.add_subplot(2, 4, 8)
    ax.axis('off')
    ax.text(0.1, 0.7, f"Sampled Point Cloud", fontsize=14, fontweight='bold')
    ax.text(0.1, 0.5, f"Points: {len(points):,}", fontsize=12)
    ax.text(0.1, 0.3, f"Voxel size: {VOXEL_SIZE}", fontsize=10)
    ax.text(0.1, 0.1, f"Gaussian radius: {GAUSSIAN_RADIUS}", fontsize=10)
    
    plt.tight_layout()
    out_path = OUT / f"pointcloud_preview_{RUN_NAME}.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Preview saved: {out_path}")


def render_video(ply_path):
    """渲染融合场景的环绕漫游视频"""
    from gsplat.rendering import rasterization
    
    means, fdc, op, sc, ro = load_ply_to_tensors(ply_path)
    
    n_total = len(means)
    print(f"  Total gaussians: {n_total}")
    
    # 区分garden和object（根据距离OBJ_POS）
    xyz_np = means.cpu().numpy()
    dist_to_obj = np.linalg.norm(xyz_np - OBJ_POS[None], axis=-1)
    obj_mask = dist_to_obj < OBJ_SCALE * 1.5
    garden_mask = ~obj_mask
    
    g_idx = torch.tensor(garden_mask, device=DEVICE)
    o_idx = torch.tensor(obj_mask, device=DEVICE)
    
    print(f"  Garden: {g_idx.sum().item()}, Object: {o_idx.sum().item()}")
    
    # 相机内参
    fov = 55.0
    focal = 0.5 * H / math.tan(math.radians(fov) / 2)
    K = torch.tensor([
        [focal, 0, W / 2],
        [0, focal, H / 2],
        [0, 0, 1]
    ], dtype=torch.float32, device=DEVICE)
    
    bg_tensor = torch.tensor(BG_COLOR, dtype=torch.float32, device=DEVICE)
    
    print(f"  Rendering {NF} frames ({DURATION}s)...")
    
    for i in range(NF):
        t = i / NF
        
        # 环绕轨道
        angle = 2 * math.pi * t * 1.3
        radius = 4.5 + 1.5 * math.sin(math.pi * t)
        height = 4.0 + 1.5 * math.sin(2 * math.pi * t * 0.3)
        
        cx = LOOKAT[0] + radius * math.cos(angle)
        cy = LOOKAT[1] + 1.5 + radius * math.sin(angle) * 0.4
        cz = LOOKAT[2] + height
        
        cam_pos = np.array([cx, cy, cz], dtype=np.float32)
        w2c = look_at(cam_pos, LOOKAT)
        w2c_t = torch.tensor(w2c, dtype=torch.float32, device=DEVICE)
        
        with torch.no_grad():
            # 渲染garden
            if g_idx.sum() > 0:
                rc_g, al_g, _ = rasterization(
                    means=means[g_idx], quats=ro[g_idx],
                    scales=sc[g_idx], opacities=op[g_idx],
                    colors=fdc[g_idx].clamp(0, 5),
                    viewmats=w2c_t[None], Ks=K[None],
                    width=W, height=H, packed=False, sh_degree=None,
                )
                g_img = rc_g[0].cpu().numpy()
                g_alpha = al_g[0, ..., 0].cpu().numpy()
            else:
                g_img = np.zeros((H, W, 3), np.float32)
                g_alpha = np.zeros((H, W), np.float32)
            
            # 渲染object
            if o_idx.sum() > 0:
                rc_o, al_o, _ = rasterization(
                    means=means[o_idx], quats=ro[o_idx],
                    scales=sc[o_idx], opacities=op[o_idx],
                    colors=fdc[o_idx].clamp(0, 5),
                    viewmats=w2c_t[None], Ks=K[None],
                    width=W, height=H, packed=False, sh_degree=None,
                )
                o_img = rc_o[0].cpu().numpy()
                o_alpha = al_o[0, ..., 0].cpu().numpy()
            else:
                o_img = np.zeros((H, W, 3), np.float32)
                o_alpha = np.zeros((H, W), np.float32)
        
        # 合成：背景→花园→物体
        composite = g_img + BG_COLOR * (1 - g_alpha[..., None])
        composite = o_img + composite * (1 - o_alpha[..., None])
        
        composite = np.clip(composite, 0, 1)
        composite = np.power(composite, 0.75)
        composite = np.clip(composite * 1.06, 0, 1)
        
        img = (composite * 255).astype(np.uint8)[:, :, ::-1].copy()
        
        # HUD
        draw_hud(img, i, NF, cam_pos, o_alpha.max() > 0.01)
        cv2.imwrite(str(FRAMES_DIR / f"frame_{i:04d}.png"), img)
        
        if i % 60 == 0 or i == NF - 1:
            obj_vis = o_alpha.max() > 0.01
            print(f"  [{i+1}/{NF}] θ={math.degrees(angle)%360:.0f}° "
                  f"g_α={g_alpha.mean():.4f} obj_vis={obj_vis} o_α={o_alpha.mean():.4f}")
    
    # 编码视频
    print(f"\n  Encoding video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(VIDEO_OUT), fourcc, FPS, (W, H))
    for i in range(NF):
        frame = cv2.imread(str(FRAMES_DIR / f"frame_{i:04d}.png"))
        if frame is not None:
            writer.write(frame)
    writer.release()
    
    size_mb = VIDEO_OUT.stat().st_size / 1024**2 if VIDEO_OUT.exists() else 0
    print(f"  ✅ Video: {VIDEO_OUT} ({size_mb:.1f} MB)")


def draw_hud(img, fi, total_frames, cam_pos, obj_vis):
    """绘制HUD"""
    cv2.rectangle(img, (0, 0), (W, 38), (30, 30, 30), -1)
    cv2.putText(img, "3DGS PointCloud→GaussianSpheres Insertion | Real Object in Garden",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
    bar_x, bar_y = W - 180, 10
    bar_w, bar_h = 160, 6
    t = fi / total_frames
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + int(bar_w * t), bar_y + bar_h), (80, 200, 80), -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)
    cv2.putText(img, f"{fi+1}/{total_frames}", (W - 180, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 200, 200), 1, cv2.LINE_AA)
    
    cv2.rectangle(img, (0, H - 25), (W, H), (20, 20, 20), -1)
    color = (80, 220, 80) if obj_vis else (200, 120, 80)
    status = "VISIBLE" if obj_vis else "hidden"
    cv2.putText(img, f"Gaussian Spheres | {status} | Cam:({cam_pos[0]:.1f},{cam_pos[1]:.1f},{cam_pos[2]:.1f})",
                (10, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1, cv2.LINE_AA)


if __name__ == "__main__":
    main()
