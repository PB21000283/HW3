#!/usr/bin/env python3
"""
v34: 花园 + 物体A (3DGS采样) + 苹果 (Zero123 PCD) + 甜甜圈 (DreamFusion PCD)
基于v33成功方案，去掉合成杯子，加入真实3DGS物体A

来源:
| 物体    | 来源                              | 高斯数  |
|---------|-----------------------------------|---------|
| 花园    | Mip-NeRF 360 v2 3DGS             | ~20000  |
| 物体A   | COLMAP+3DGS → 采样→高斯球       | ~8000   |
| 苹果    | Zero123 PCD → 高斯球              | 5000    |
| 甜甜圈  | DreamFusion PCD → 高斯球          | 15000   |
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

# ninja PATH for gsplat CUDA
os.environ['PATH'] = os.path.expanduser('~/.local/bin') + ':' + os.environ.get('PATH', '')

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

# ── 源文件 ────────────────────────────────────────────────
GARDEN_PLY      = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"
OBJ_A_MODEL     = BASE / "object_a_recon_v2/3dgs_foreground_clean/model.ply"
APPLE_PCD       = BASE / "threestudio/outputs/exported_meshes/apple_v2_pcd.ply"
DONUT_PCD       = BASE / "threestudio/outputs/exported_meshes/donut_v5_real.ply"

# ── 输出 ──────────────────────────────────────────────────
VERSION = "v34"
MERGED_PLY = OUT / f"merged_{VERSION}.ply"
VIDEO_OUT  = OUT / f"roaming_3dgs_{VERSION}.mp4"
FRAMES_DIR = OUT / f"frames_{VERSION}"

# ── 渲染参数 ──────────────────────────────────────────────
W, H = 1280, 720
NF = 24 * 15                        # 15秒, 24fps
DEVICE_ID = 1
BG_COLOR = np.array([0.55, 0.52, 0.38], np.float32)

# ── 场景布局 ──────────────────────────────────────────────
GROUND_Z = -2.1
OBJ_Y = -1.0
OBJ_SPACING = 2.5                   # 物体间距

OBJ_A_POS = np.array([-OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 左: 物体A
OBJ_B_POS = np.array([0.0,          OBJ_Y, GROUND_Z], np.float32)  # 中: 苹果
OBJ_C_POS = np.array([+OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 右: 甜甜圈

LOOKAT = np.array([0.0, OBJ_Y, GROUND_Z + 0.5], np.float32)


# ============================================================
# 花园: Mip-NeRF 360 v2 3DGS
# ============================================================
def load_garden():
    ply = PlyData.read(str(GARDEN_PLY))
    v = ply['vertex']

    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)

    # RGB (uchar 0-255 → float 0-1)
    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0

    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1).astype(np.float32)

    # 亮度增强
    BRIGHT_R, BRIGHT_G, BRIGHT_B = 1.6, 1.9, 1.4
    fdc_r = np.clip(r * BRIGHT_R, 0, 1)
    fdc_g = np.clip(g * BRIGHT_G, 0, 1)
    fdc_b = np.clip(b * BRIGHT_B, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    # opacity调整
    op = np.clip(op_raw * 4.5, 0, 1)

    # 过滤异常值
    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.0003)

    n = keep.sum()
    print(f"  Garden: {n}/{len(xyz)} gaussians, "
          f"op mean={op[keep].mean():.3f}, "
          f"RGB=({fdc_r[keep].mean():.3f},{fdc_g[keep].mean():.3f},{fdc_b[keep].mean():.3f})")
    return xyz[keep], fdc[keep], op[keep], sc[keep], ro[keep]


# ============================================================
# 物体A: 3DGS模型采样 → 高斯球
# ============================================================
def load_object_a(n_gaussians=8000, voxel_size=0.02, sphere_radius=0.025):
    """从3DGS foreground clean模型采样点云, 转为高斯球"""
    ply = PlyData.read(str(OBJ_A_MODEL))
    v = ply['vertex']

    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)

    # RGB (uchar 0-255 → float)
    if 'red' in [p.name for p in v.properties]:
        r = np.array(v['red'], np.float32) / 255.0
        g = np.array(v['green'], np.float32) / 255.0
        b = np.array(v['blue'], np.float32) / 255.0
    else:
        r = np.array(v['f_dc_0'], np.float32)
        g = np.array(v['f_dc_1'], np.float32)
        b = np.array(v['f_dc_2'], np.float32)

    op_raw = np.array(v['opacity'], np.float32)
    sc_raw = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1).astype(np.float32)
    ro_raw = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1).astype(np.float32)

    n_g = len(xyz)
    print(f"  Object A model: {n_g} gaussians")
    print(f"    XYZ extent: {xyz.max(0)-xyz.min(0)}")

    # 按opacity加权, 从各向异性高斯分布采样
    op_sig = 1 / (1 + np.exp(-op_raw))
    samples_per = np.clip((op_sig / op_sig.max() * 30 + 10).astype(int), 5, 50)
    total_samples = samples_per.sum()
    print(f"    Sampling {total_samples} points...")

    all_pts = []
    all_colors = []
    for i in range(n_g):
        n_s = samples_per[i]
        mu = xyz[i]

        # rotation matrix from quaternion
        qx, qy, qz, qw = ro_raw[i, 0], ro_raw[i, 1], ro_raw[i, 2], ro_raw[i, 3]
        R = np.array([
            [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw,     2*qx*qz + 2*qy*qw],
            [2*qx*qy + 2*qz*qw,     1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
            [2*qx*qz - 2*qy*qw,     2*qy*qz + 2*qx*qw,     1 - 2*qx**2 - 2*qy**2]
        ])
        S = np.diag(sc_raw[i])
        cov = R @ S @ S @ R.T

        try:
            samples = np.random.multivariate_normal(mu, cov, size=n_s)
        except np.linalg.LinAlgError:
            samples = mu + np.random.randn(n_s, 3) * sc_raw[i]

        all_pts.append(samples.astype(np.float32))
        all_colors.append(np.tile([r[i], g[i], b[i]], (n_s, 1)).astype(np.float32))

    pts = np.concatenate(all_pts, 0)
    cols = np.concatenate(all_colors, 0)
    print(f"    Raw points: {len(pts)}")

    # Voxel filter
    vox_idx = np.floor(pts / voxel_size).astype(np.int32)
    uniq = {}
    for i in range(len(pts)):
        k = tuple(vox_idx[i])
        if k not in uniq:
            uniq[k] = (pts[i], cols[i])
    pts_f = np.array([v[0] for v in uniq.values()], np.float32)
    cols_f = np.array([v[1] for v in uniq.values()], np.float32)
    print(f"    After voxel filter ({voxel_size}): {len(pts_f)}")

    if len(pts_f) > n_gaussians:
        idx = np.random.choice(len(pts_f), n_gaussians, replace=False)
        pts_f, cols_f = pts_f[idx], cols_f[idx]
        print(f"    Subsampled to {n_gaussians}")

    n = len(pts_f)
    # 高斯球: 各向同性scale, identity rotation
    op = np.full(n, 0.92, np.float32)
    sc = np.full((n, 3), sphere_radius, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0  # w=1 quaternion

    print(f"  Object A final: {n} gaussians, RGB=({cols_f[:,0].mean():.3f},{cols_f[:,1].mean():.3f},{cols_f[:,2].mean():.3f})")
    return pts_f, cols_f, op, sc, ro


# ============================================================
# 苹果: 从 Zero123 PCD → 高斯球
# ============================================================
def load_apple(n_gaussians=5000):
    """从 Zero123 marching cubes PCD 加载真实苹果形状"""
    ply = PlyData.read(str(APPLE_PCD))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    n_full = len(xyz)

    r_vals = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2 + xyz[:,2]**2)
    zx_ratio = (xyz[:,2].max()-xyz[:,2].min()) / (xyz[:,0].max()-xyz[:,0].min() + 1e-6)

    print(f"  Apple (Zero123 PCD): {n_full} points")
    print(f"    X: [{xyz[:,0].min():.3f}, {xyz[:,0].max():.3f}]")
    print(f"    Y: [{xyz[:,1].min():.3f}, {xyz[:,1].max():.3f}]")
    print(f"    Z: [{xyz[:,2].min():.3f}, {xyz[:,2].max():.3f}]")
    print(f"    R std={r_vals.std():.3f}, Z/X={zx_ratio:.3f} "
          f"{'✓ 非球形' if r_vals.std()>0.01 and zx_ratio>0.8 else '⚠'}")

    if n_full > n_gaussians:
        idx = np.random.RandomState(42).choice(n_full, n_gaussians, replace=False)
        xyz = xyz[idx]
    n = len(xyz)

    # 苹果颜色: 主体红色, 顶部黄绿渐变
    z = xyz[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    top_blend = np.clip((z_norm - 0.55) / 0.45, 0, 1)

    r = np.random.uniform(0.75, 0.95, n) * (1 - top_blend*0.4) + np.random.uniform(0.55, 0.75, n) * top_blend*0.4
    g = np.random.uniform(0.05, 0.15, n) * (1 - top_blend*0.5) + np.random.uniform(0.35, 0.55, n) * top_blend*0.5
    b = np.random.uniform(0.02, 0.08, n) * (1 - top_blend*0.5) + np.random.uniform(0.05, 0.15, n) * top_blend*0.5

    bottom = z_norm < 0.2
    r[bottom] *= 0.9; g[bottom] *= 0.9; b[bottom] *= 0.9

    fdc = np.stack([np.clip(r,0,1), np.clip(g,0,1), np.clip(b,0,1)], -1).astype(np.float32)
    op = np.full(n, 0.92, np.float32)
    sc = np.full((n, 3), 0.025, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0

    print(f"  Apple final: {n} gaussians, RGB=({fdc[:,0].mean():.3f},{fdc[:,1].mean():.3f},{fdc[:,2].mean():.3f})")
    return xyz, fdc, op, sc, ro


# ============================================================
# 甜甜圈: 从 DreamFusion PCD → 高斯球
# ============================================================
def load_donut(n_gaussians=15000):
    """从 DreamFusion opacity ray-tracing PCD 加载真实甜甜圈形状"""
    ply = PlyData.read(str(DONUT_PCD))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    n_full = len(xyz)

    r_vals = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2 + xyz[:,2]**2)
    xy_r = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2)

    print(f"  Donut (DreamFusion PCD): {n_full} points")
    print(f"    X: [{xyz[:,0].min():.3f}, {xyz[:,0].max():.3f}]")
    print(f"    Y: [{xyz[:,1].min():.3f}, {xyz[:,1].max():.3f}]")
    print(f"    Z: [{xyz[:,2].min():.3f}, {xyz[:,2].max():.3f}]")
    print(f"    R min={r_vals.min():.3f} max={r_vals.max():.3f} std={r_vals.std():.3f}")
    print(f"    XY_r: [{xy_r.min():.3f}, {xy_r.max():.3f}], "
          f"洞内径(p5)={np.percentile(xy_r,5):.3f}, 外缘(p95)={np.percentile(xy_r,95):.3f}")
    print(f"    {'✓ 甜甜圈 (非球形, 有洞!)' if r_vals.std()>0.05 else '⚠ 球形'}")

    # 清除洞内填充物
    hole_thresh = 0.14
    n_hole = (xy_r < hole_thresh).sum()
    keep = xy_r >= hole_thresh
    xyz = xyz[keep]; xy_r = xy_r[keep]
    print(f"    ★ 清除洞内填充物 {n_hole} 点 (r_xy<{hole_thresh})")

    # 清除Z离群点
    z_thresh = 0.35
    n_z = (np.abs(xyz[:,2]) > z_thresh).sum()
    keep_z = np.abs(xyz[:,2]) <= z_thresh
    xyz = xyz[keep_z]; xy_r = xy_r[keep_z]
    print(f"    ★ 清除Z离群点 {n_z} 点 (|z|>{z_thresh}), 保留 {len(xyz)} 点")

    if len(xyz) > n_gaussians:
        idx = np.random.RandomState(42).choice(len(xyz), n_gaussians, replace=False)
        xyz = xyz[idx]
    n = len(xyz)
    print(f"    最终 {n} 个高斯球")

    # 均匀金棕色
    r_c = np.clip(np.full(n, 0.72) + np.random.uniform(-0.05, 0.05, n), 0, 1)
    g_c = np.clip(np.full(n, 0.40) + np.random.uniform(-0.04, 0.04, n), 0, 1)
    b_c = np.clip(np.full(n, 0.14) + np.random.uniform(-0.03, 0.03, n), 0, 1)

    fdc = np.stack([r_c, g_c, b_c], -1).astype(np.float32)
    op = np.full(n, 0.82, np.float32)
    sc = np.full((n, 3), 0.006, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0

    xy_r_f = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2)
    print(f"  Donut final: {n} gaussians, scale=0.006, opacity=0.82, "
          f"RGB=({fdc[:,0].mean():.3f},{fdc[:,1].mean():.3f},{fdc[:,2].mean():.3f})")
    print(f"    XY_r: [{xy_r_f.min():.3f}, {xy_r_f.max():.3f}], "
          f"洞(p1)={np.percentile(xy_r_f,1):.3f}, 外(p99)={np.percentile(xy_r_f,99):.3f}")
    return xyz, fdc, op, sc, ro


# ============================================================
# 工具函数
# ============================================================
def pos_object(xyz, fdc, op, sc, ro, target_pos):
    """居中→缩放→定位到场景中"""
    xyz_c = xyz - xyz.mean(0)
    current_size = max(np.max(np.abs(xyz_c)), 1e-6)
    scale_factor = 1.1 / current_size
    xyz_f = xyz_c * scale_factor + target_pos[None]
    sc_f = sc * scale_factor
    return xyz_f, fdc, op, sc_f, ro


def save_ply(path, parts):
    """保存多物体合并PLY (f_dc_* float格式, 兼容v33渲染器)"""
    ax = np.concatenate([p[0] for p in parts], 0)
    af = np.concatenate([p[1] for p in parts], 0)
    ao = np.concatenate([p[2] for p in parts], 0)
    asc = np.concatenate([p[3] for p in parts], 0)
    ar = np.concatenate([p[4] for p in parts], 0)

    dt = np.empty(len(ax), [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
    ])
    dt['x'] = ax[:, 0]; dt['y'] = ax[:, 1]; dt['z'] = ax[:, 2]
    dt['f_dc_0'] = af[:, 0]; dt['f_dc_1'] = af[:, 1]; dt['f_dc_2'] = af[:, 2]
    dt['opacity'] = ao
    dt['scale_0'] = asc[:, 0]; dt['scale_1'] = asc[:, 1]; dt['scale_2'] = asc[:, 2]
    dt['rot_0'] = ar[:, 0]; dt['rot_1'] = ar[:, 1]; dt['rot_2'] = ar[:, 2]; dt['rot_3'] = ar[:, 3]
    PlyData([PlyElement.describe(dt, 'vertex')]).write(str(path))


def look_at(cam, look):
    """相机 look-at 矩阵"""
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    r = np.cross([0, 0, 1], fwd)
    r /= max(np.linalg.norm(r), 1e-8)
    u = np.cross(fwd, r)
    m = np.eye(4)
    m[0, :3] = r; m[1, :3] = u; m[2, :3] = fwd
    m[0, 3] = -np.dot(r, cam); m[1, 3] = -np.dot(u, cam); m[2, 3] = -np.dot(fwd, cam)
    return m


# ============================================================
# 合并
# ============================================================
def merge():
    print("=" * 60)
    print("v34: 🌿 花园 + 📐 物体A (3DGS采样) + 🍎 苹果 (Zero123) + 🍩 甜甜圈 (DreamFusion)")
    print("=" * 60)

    garden = load_garden()
    obj_a  = load_object_a(8000)
    apple  = load_apple(5000)
    donut  = load_donut(15000)

    obj_a_p = pos_object(*obj_a, OBJ_A_POS)
    apple_p = pos_object(*apple, OBJ_B_POS)
    donut_p = pos_object(*donut, OBJ_C_POS)

    print(f"\n  物体统计:")
    for name, pos, data in [
        ("物体A", OBJ_A_POS, obj_a_p),
        ("苹果",  OBJ_B_POS, apple_p),
        ("甜甜圈", OBJ_C_POS, donut_p),
    ]:
        xy = data[0]
        print(f"  {name}: {len(xy)} gaussians @ {pos}, "
              f"XY=[{xy[:,0].min():.2f},{xy[:,0].max():.2f}], "
              f"Z=[{xy[:,2].min():.2f},{xy[:,2].max():.2f}]")

    parts = [garden, obj_a_p, apple_p, donut_p]
    save_ply(MERGED_PLY, parts)

    total = sum(len(p[0]) for p in parts)
    print(f"\n  合并后总高斯球: {total}")
    print(f"  PLY: {MERGED_PLY}")
    return total


# ============================================================
# 渲染
# ============================================================
def render():
    print("\n" + "=" * 60)
    print(f"Rendering {VERSION} — GPU{DEVICE_ID}")
    print("=" * 60)

    import torch
    import torch.nn.functional as F
    from gsplat.rendering import rasterization
    import cv2

    DEV = torch.device(f"cuda:{DEVICE_ID}")

    # 加载PLY
    ply = PlyData.read(str(MERGED_PLY))
    v = ply['vertex']
    means = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1), dtype=torch.float32, device=DEV)
    qu = F.normalize(qu, dim=-1)

    # 区分物体和花园
    xyz_cpu = means.cpu().numpy()
    d_a = np.linalg.norm(xyz_cpu - OBJ_A_POS[None], axis=-1)
    d_b = np.linalg.norm(xyz_cpu - OBJ_B_POS[None], axis=-1)
    d_c = np.linalg.norm(xyz_cpu - OBJ_C_POS[None], axis=-1)
    min_d = np.minimum(np.minimum(d_a, d_b), d_c)
    obj_mask = min_d < 2.5
    garden_mask = ~obj_mask

    obj_idx = torch.tensor(obj_mask, device=DEV)
    garden_idx = torch.tensor(garden_mask, device=DEV)

    print(f"  Garden: {garden_idx.sum().item()} gaussians")
    print(f"  Objects: {obj_idx.sum().item()} gaussians")

    # 相机内参
    fov = 55.0
    focal = 0.5 * H / math.tan(math.radians(fov) / 2)
    K = torch.tensor([[focal, 0, W/2], [0, focal, H/2], [0, 0, 1]], dtype=torch.float32, device=DEV)

    bg_tensor = torch.tensor(BG_COLOR, dtype=torch.float32, device=DEV)
    FRAMES_DIR.mkdir(exist_ok=True)

    print(f"  Rendering {NF} frames (15s @ 24fps)...")

    for i in range(NF):
        t = i / NF
        angle = 2 * math.pi * t * 1.3
        radius = 4.5 + 1.5 * math.sin(math.pi * t)
        height = 4.5 + 1.0 * math.sin(2 * math.pi * t * 0.3)

        cx = LOOKAT[0] + radius * math.cos(angle)
        cy = LOOKAT[1] + 0.8 + radius * math.sin(angle) * 0.4
        cz = LOOKAT[2] + height

        cam_pos = np.array([cx, cy, cz], np.float32)
        w2c = look_at(cam_pos, LOOKAT)
        w2c_t = torch.tensor(w2c, dtype=torch.float32, device=DEV)

        with torch.no_grad():
            # 渲染花园
            if garden_idx.sum() > 0:
                rc_g, al_g, _ = rasterization(
                    means=means[garden_idx], quats=qu[garden_idx],
                    scales=sc[garden_idx], opacities=op[garden_idx],
                    colors=fdc[garden_idx].clamp(0, 5),
                    viewmats=w2c_t[None], Ks=K[None],
                    width=W, height=H, packed=False, sh_degree=None,
                )
                g_img = rc_g[0].cpu().numpy()
                g_alpha = al_g[0, ..., 0].cpu().numpy()
            else:
                g_img = np.zeros((H, W, 3), np.float32)
                g_alpha = np.zeros((H, W), np.float32)

            # 渲染物体
            if obj_idx.sum() > 0:
                rc_o, al_o, _ = rasterization(
                    means=means[obj_idx], quats=qu[obj_idx],
                    scales=sc[obj_idx], opacities=op[obj_idx],
                    colors=fdc[obj_idx].clamp(0, 5),
                    viewmats=w2c_t[None], Ks=K[None],
                    width=W, height=H, packed=False, sh_degree=None,
                )
                o_img = rc_o[0].cpu().numpy()
                o_alpha = al_o[0, ..., 0].cpu().numpy()
            else:
                o_img = np.zeros((H, W, 3), np.float32)
                o_alpha = np.zeros((H, W), np.float32)

        # 合成
        composite = g_img + BG_COLOR * (1 - g_alpha[..., None])
        composite = o_img + composite * (1 - o_alpha[..., None])
        composite = np.clip(composite, 0, 1)
        composite = np.power(composite, 0.75)
        composite = np.clip(composite * 1.06, 0, 1)
        img = (composite * 255).astype(np.uint8)[:, :, ::-1].copy()

        cv2.imwrite(str(FRAMES_DIR / f"frame_{i:04d}.png"), img)

        if i % 30 == 0 or i == NF - 1:
            print(f"  {i+1}/{NF} θ={math.degrees(angle)%360:.0f}° "
                  f"garden_α={g_alpha.mean():.3f} obj_α={o_alpha.mean():.3f}")

    # 编码视频
    print(f"\n  Encoding video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(VIDEO_OUT), fourcc, 24, (W, H))
    for i in range(NF):
        frame = cv2.imread(str(FRAMES_DIR / f"frame_{i:04d}.png"))
        if frame is not None:
            writer.write(frame)
    writer.release()

    size_mb = VIDEO_OUT.stat().st_size / 1024**2 if VIDEO_OUT.exists() else 0
    print(f"  ✅ Video: {VIDEO_OUT} ({size_mb:.1f} MB)")


# ============================================================
if __name__ == "__main__":
    merge()
    render()
    print("\n✨ Done!")
