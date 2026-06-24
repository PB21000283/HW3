#!/usr/bin/env python3
"""
v35: 花园 + 物体A(紧致采样) + 苹果(Zero123 PCD) + 甜甜圈(DreamFusion PCD)
vs v34: 修复物体A scale过小问题 —— 剔除离群高斯 → 分位数trim采样点 → 紧致归一化
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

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
VERSION = "v35"
MERGED_PLY = OUT / f"merged_{VERSION}.ply"
VIDEO_OUT  = OUT / f"roaming_3dgs_{VERSION}.mp4"
FRAMES_DIR = OUT / f"frames_{VERSION}"

# ── 渲染参数 ──────────────────────────────────────────────
W, H = 1280, 720
NF = 24 * 15
DEVICE_ID = 1
BG_COLOR = np.array([0.55, 0.52, 0.38], np.float32)

# ── 场景布局 ──────────────────────────────────────────────
GROUND_Z = -2.1
OBJ_Y = -1.0
OBJ_SPACING = 2.5

OBJ_A_POS = np.array([-OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 左: 物体A
OBJ_B_POS = np.array([0.0,          OBJ_Y, GROUND_Z], np.float32)  # 中: 苹果
OBJ_C_POS = np.array([+OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 右: 甜甜圈

LOOKAT = np.array([0.0, OBJ_Y, GROUND_Z + 0.5], np.float32)


# ============================================================
# 花园
# ============================================================
def load_garden():
    ply = PlyData.read(str(GARDEN_PLY))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0
    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1).astype(np.float32)

    BRIGHT_R, BRIGHT_G, BRIGHT_B = 1.6, 1.9, 1.4
    fdc_r = np.clip(r * BRIGHT_R, 0, 1)
    fdc_g = np.clip(g * BRIGHT_G, 0, 1)
    fdc_b = np.clip(b * BRIGHT_B, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    op = np.clip(op_raw * 4.5, 0, 1)
    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.0003)
    n = keep.sum()
    print(f"  Garden: {n}/{len(xyz)} gaussians, "
          f"op mean={op[keep].mean():.3f}, "
          f"RGB=({fdc_r[keep].mean():.3f},{fdc_g[keep].mean():.3f},{fdc_b[keep].mean():.3f})")
    return xyz[keep], fdc[keep], op[keep], sc[keep], ro[keep]


# ============================================================
# 物体A: 紧致采样 — fix for v34 scale问题
# ============================================================
def load_object_a(n_gaussians=10000, sphere_radius=0.04):
    """
    从3DGS foreground clean模型采样点云, 转为高斯球.
    v35 fix: 
    1. 先剔除离群高斯 (距中心>2σ的), 避免采样到远距离点
    2. 采样后用分位数trim, 再归一化到紧致范围
    """
    ply = PlyData.read(str(OBJ_A_MODEL))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)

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

    n_g_full = len(xyz)
    print(f"  Object A model: {n_g_full} gaussians")
    print(f"    XYZ raw: [{xyz[:,0].min():.2f},{xyz[:,0].max():.2f}] "
          f"[{xyz[:,1].min():.2f},{xyz[:,1].max():.2f}] "
          f"[{xyz[:,2].min():.2f},{xyz[:,2].max():.2f}]")

    # ── Fix 1: 剔除离群高斯 ──
    # 直接用分位数剔除: 各维度分别取 [p5, p95] 范围内的点
    p_lo = np.percentile(xyz, 5, axis=0)
    p_hi = np.percentile(xyz, 95, axis=0)
    print(f"    p5={p_lo}, p95={p_hi}")
    keep_idx = ((xyz >= p_lo) & (xyz <= p_hi)).all(axis=1)
    n_kept = keep_idx.sum()
    n_outliers = n_g_full - n_kept
    print(f"    ★ 剔除离群高斯(5%-95%分位数): {n_outliers}/{n_g_full}")
    
    if n_kept < 50:
        # fallback: 放宽到p1-p99
        p_lo = np.percentile(xyz, 1, axis=0)
        p_hi = np.percentile(xyz, 99, axis=0)
        keep_idx = ((xyz >= p_lo) & (xyz <= p_hi)).all(axis=1)
        n_kept = keep_idx.sum()
        print(f"    ★ fallback 剔除(p1-p99): {n_g_full - n_kept}/{n_g_full}")
    
    xyz_k, r_k, g_k, b_k = xyz[keep_idx], r[keep_idx], g[keep_idx], b[keep_idx]
    op_k, sc_k, ro_k = op_raw[keep_idx], sc_raw[keep_idx], ro_raw[keep_idx]
    print(f"    保留 {n_kept} 高斯, "
          f"XYZ: [{xyz_k[:,0].min():.2f},{xyz_k[:,0].max():.2f}] "
          f"[{xyz_k[:,2].min():.2f},{xyz_k[:,2].max():.2f}]")

    # ── 采样 ──
    op_sig = 1 / (1 + np.exp(-op_k))
    samples_per = np.clip((op_sig / op_sig.max() * 30 + 10).astype(int), 5, 50)
    total_samples = samples_per.sum()
    print(f"    Sampling {total_samples} points from {n_kept} gaussians...")

    all_pts = []
    all_colors = []
    for i in range(n_kept):
        n_s = samples_per[i]
        mu = xyz_k[i]
        qx, qy, qz, qw = ro_k[i, 0], ro_k[i, 1], ro_k[i, 2], ro_k[i, 3]
        R = np.array([
            [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw,     2*qx*qz + 2*qy*qw],
            [2*qx*qy + 2*qz*qw,     1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
            [2*qx*qz - 2*qy*qw,     2*qy*qz + 2*qx*qw,     1 - 2*qx**2 - 2*qy**2]
        ])
        S = np.diag(sc_k[i])
        cov = R @ S @ S @ R.T
        try:
            samples = np.random.multivariate_normal(mu, cov, size=n_s)
        except np.linalg.LinAlgError:
            samples = mu + np.random.randn(n_s, 3) * sc_k[i]
        all_pts.append(samples.astype(np.float32))
        all_colors.append(np.tile([r_k[i], g_k[i], b_k[i]], (n_s, 1)).astype(np.float32))

    pts = np.concatenate(all_pts, 0)
    cols = np.concatenate(all_colors, 0)
    print(f"    Raw points: {len(pts)}")

    # ── Voxel filter (稍微粗一点，帮助去噪) ──
    voxel_size = 0.03
    vox_idx = np.floor(pts / voxel_size).astype(np.int32)
    uniq = {}
    for i in range(len(pts)):
        k = tuple(vox_idx[i])
        if k not in uniq:
            uniq[k] = (pts[i], cols[i])
    pts_f = np.array([v[0] for v in uniq.values()], np.float32)
    cols_f = np.array([v[1] for v in uniq.values()], np.float32)
    print(f"    After voxel filter ({voxel_size}): {len(pts_f)}")

    # ── Fix 2: 分位数trim — 剔除采样后的离群点 ──
    pts_center = pts_f.mean(0)
    pts_dist = np.linalg.norm(pts_f - pts_center, axis=1)
    p95 = np.percentile(pts_dist, 95)
    keep_trim = pts_dist <= p95
    pts_t = pts_f[keep_trim]
    cols_t = cols_f[keep_trim]
    print(f"    ★ 分位数trim (95%): {pts_t.shape[0]}/{pts_f.shape[0]} 点 (cutoff={p95:.3f})")

    # ── 以trim后范围重新归一化(centering) ──
    pts_ctr = pts_t.mean(0)
    pts_c = pts_t - pts_ctr
    current_size = max(np.max(np.abs(pts_c)), 1e-6)
    print(f"    ★ Trim后 extent: {current_size:.3f} (vs raw extent ~2.1)")

    # 缩放到目标尺寸: 使物体在±1范围内
    scale_to = 0.95  # 让物体稍微留白
    scale_factor = scale_to / max(np.max(np.abs(pts_c)), 1e-6)
    pts_norm = pts_c * scale_factor  # 居中 + 归一化到±0.95
    sc_t = np.full((len(pts_norm), 3), sphere_radius * scale_factor, np.float32)

    print(f"    ★ 归一化: scale_factor={scale_factor:.3f}, sphere_radius={sphere_radius*scale_factor:.4f}")

    # 随机采样到目标数量
    if len(pts_norm) > n_gaussians:
        idx = np.random.choice(len(pts_norm), n_gaussians, replace=False)
        pts_norm, cols_t, sc_t = pts_norm[idx], cols_t[idx], sc_t[idx]
        print(f"    Subsampled to {n_gaussians}")

    n = len(pts_norm)
    op = np.full(n, 0.90, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0

    print(f"  Object A final: {n} gaussians, RGB=({cols_t[:,0].mean():.3f},{cols_t[:,1].mean():.3f},{cols_t[:,2].mean():.3f})")
    print(f"    Final XYZ: [{pts_norm[:,0].min():.2f},{pts_norm[:,0].max():.2f}] "
          f"[{pts_norm[:,1].min():.2f},{pts_norm[:,1].max():.2f}] "
          f"[{pts_norm[:,2].min():.2f},{pts_norm[:,2].max():.2f}]")
    return pts_norm, cols_t, op, sc_t, ro


# ============================================================
# 苹果
# ============================================================
def load_apple(n_gaussians=5000):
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
# 甜甜圈
# ============================================================
def load_donut(n_gaussians=15000):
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
# 工具
# ============================================================
def pos_object(xyz, fdc, op, sc, ro, target_pos):
    """注意: 对于object_a, xyz已经在load_object_a中归一化过了"""
    xyz_f = xyz + target_pos[None]
    return xyz_f, fdc, op, sc, ro


def save_ply(path, parts):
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
    print("v35: 🌿 花园 + 📐 物体A (紧致采样) + 🍎 苹果 (Zero123) + 🍩 甜甜圈 (DreamFusion)")
    print("=" * 60)

    garden = load_garden()
    obj_a  = load_object_a(10000, sphere_radius=0.04)
    apple  = load_apple(5000)
    donut  = load_donut(15000)

    # obj_a 已经在 load_object_a 中归一化到±0.95, 只需平移到目标位置
    obj_a_p = pos_object(*obj_a, OBJ_A_POS)
    apple_p = pos_object(*apple, OBJ_B_POS)   # apple/donut xyz已是centered的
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

    ply = PlyData.read(str(MERGED_PLY))
    v = ply['vertex']
    means = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1), dtype=torch.float32, device=DEV)

    # SH: d_c only
    sh0 = fdc.unsqueeze(1)   # (N, 1, 3)
    sh_rest = torch.zeros(len(means), 24, 3, dtype=torch.float32, device=DEV)
    sh = torch.cat([sh0, sh_rest], dim=1)   # (N, 25, 3)

    n_total = len(means)
    print(f"  Total gaussians: {n_total}")

    bg = torch.tensor(BG_COLOR, dtype=torch.float32, device=DEV)

    import time
    t0 = time.time()
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    radius = 8.5
    center = torch.tensor([0.0, -1.0, -1.5], dtype=torch.float32, device=DEV)
    look = LOOKAT
    look_t = torch.tensor(look, dtype=torch.float32, device=DEV)

    K = torch.tensor([
        [W * 0.7, 0, W / 2],
        [0, W * 0.7, H / 2],
        [0, 0, 1]
    ], dtype=torch.float32, device=DEV)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(str(VIDEO_OUT), fourcc, 24, (W, H))

    print(f"  Frames: {NF}, Radius: {radius}, Resolution: {W}x{H}")

    for fi in range(NF):
        angle = fi / NF * 2 * math.pi
        cam_x = center[0].item() + radius * math.sin(angle)
        cam_y = center[1].item() + 1.0
        cam_z = center[2].item() + radius * math.cos(angle)
        cam_pos = np.array([cam_x, cam_y, cam_z])

        w2c = look_at(cam_pos, look).astype(np.float32)
        c2w = np.linalg.inv(w2c).astype(np.float32)

        w2c_t = torch.tensor(w2c, dtype=torch.float32, device=DEV)
        c2w_t = torch.tensor(c2w, dtype=torch.float32, device=DEV)

        out = rasterization(
            means, qu, sc, op, sh,
            torch.zeros(1, dtype=torch.int32, device=DEV),
            w2c_t.unsqueeze(0), K.unsqueeze(0),
            W, H,
            backgrounds=bg.unsqueeze(0),
            render_mode='RGB+D',
        )
        img = out['render'][0].cpu().numpy()  # (H, W, 4) -> RGBA
        rgb = img[..., :3]
        alpha = img[..., 3:4]

        # 合成背景
        rgb_bg = rgb * alpha + BG_COLOR.reshape(1,1,3) * (1 - alpha)
        rgb_bg = np.clip(rgb_bg * 255, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb_bg, cv2.COLOR_RGB2BGR)
        vw.write(bgr)

        # 检查object alpha
        depth = out['depth'][0].cpu().numpy()  # (H, W, 1)
        obj_mask = depth[..., 0] > 0.01
        obj_alpha = alpha[obj_mask].mean() if obj_mask.sum() > 0 else 0

        if fi % 30 == 0:
            elapsed = time.time() - t0
            eta = (elapsed / (fi + 1)) * (NF - fi - 1)
            print(f"  {fi+1:3d}/{NF} θ={math.degrees(angle):.0f}° "
                  f"garden_α={alpha.mean():.3f} obj_α={obj_alpha:.3f} "
                  f"[{elapsed:.0f}s, ETA {eta:.0f}s]")

    vw.release()
    elapsed = time.time() - t0
    print(f"\n  Done! {elapsed:.0f}s total, saved to {VIDEO_OUT}")


# ============================================================
if __name__ == "__main__":
    merge()
    render()
