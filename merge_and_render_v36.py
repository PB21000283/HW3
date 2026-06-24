#!/usr/bin/env python3
"""
v36: 花园 + 物体A(固定尺度, 高密度) + 苹果(Zero123 PCD) + 甜甜圈(DreamFusion PCD)
vs v35: 1) 物体A固定目标尺寸1.2单位, 20000高斯球, 半径0.05 
        2) 复用v33的正确渲染API (两-pass, packed=False)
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
VERSION = "v36"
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
OBJ_SPACING = 2.1

OBJ_A_POS = np.array([-OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)
OBJ_B_POS = np.array([0.0,          OBJ_Y, GROUND_Z], np.float32)
OBJ_C_POS = np.array([+OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)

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
    print(f"  Garden: {n}/{len(xyz)} gaussians")
    return xyz[keep], fdc[keep], op[keep], sc[keep], ro[keep]


# ============================================================
# 物体A: 密集采样 + 固定目标尺寸 (修复scale过小)
# ============================================================
def load_object_a(n_target=20000, target_size=1.2, sphere_radius=0.05):
    """
    v36: 固定尺寸策略 — 不再归一化到extent, 而是采样后手动缩放到目标大小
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

    n_g = len(xyz)
    print(f"  Object A model: {n_g} gaussians")
    print(f"    XYZ raw extent: {xyz.max(0)-xyz.min(0)}")

    # ── 过滤离群高斯: p5-p95 分位数 ──
    p_lo = np.percentile(xyz, 5, axis=0)
    p_hi = np.percentile(xyz, 95, axis=0)
    keep = ((xyz >= p_lo) & (xyz <= p_hi)).all(axis=1)
    n_kept = keep.sum()
    print(f"    ★ 过滤离群(p5-p95): {n_g-n_kept}/{n_g} removed")

    xyz_k, r_k, g_k, b_k = xyz[keep], r[keep], g[keep], b[keep]
    op_k, sc_k, ro_k = op_raw[keep], sc_raw[keep], ro_raw[keep]

    # ── 密集采样: 每个高斯采样更多点 ──
    op_sig = 1 / (1 + np.exp(-op_k))
    samples_per = np.clip((op_sig / op_sig.max() * 80 + 20).astype(int), 10, 120)
    total = samples_per.sum()
    print(f"    Sampling {total} points from {n_kept} gaussians...")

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
        except:
            samples = mu + np.random.randn(n_s, 3) * sc_k[i]
        all_pts.append(samples.astype(np.float32))
        all_colors.append(np.tile([r_k[i], g_k[i], b_k[i]], (n_s, 1)).astype(np.float32))

    pts = np.concatenate(all_pts, 0)
    cols = np.concatenate(all_colors, 0)
    print(f"    Raw points: {len(pts)}")

    # ── Voxel filter ──
    vox = 0.025
    vox_idx = np.floor(pts / vox).astype(np.int32)
    uniq = {}
    for i in range(len(pts)):
        k = tuple(vox_idx[i])
        if k not in uniq:
            uniq[k] = (pts[i], cols[i])
    pts_f = np.array([v[0] for v in uniq.values()], np.float32)
    cols_f = np.array([v[1] for v in uniq.values()], np.float32)
    print(f"    After voxel filter ({vox}): {len(pts_f)}")

    # ── Trim outliers ──
    pts_ctr = pts_f.mean(0)
    pts_dist = np.linalg.norm(pts_f - pts_ctr, axis=1)
    p95 = np.percentile(pts_dist, 95)
    keep_t = pts_dist <= p95
    pts_t, cols_t = pts_f[keep_t], cols_f[keep_t]
    print(f"    ★ Trim p95: {pts_t.shape[0]}/{pts_f.shape[0]}")

    # ── 居中 ──
    pts_c = pts_t - pts_t.mean(0)
    raw_extent = max(np.max(np.abs(pts_c)), 1e-6)
    print(f"    Raw extent after trim: {raw_extent:.3f}")

    # ── 固定目标尺寸缩放 ──
    scale_factor = (target_size / 2) / raw_extent
    pts_norm = pts_c * scale_factor
    # 球半径独立于坐标缩放: 直接根据目标尺寸和数量计算填充率
    target_volume = target_size ** 3
    fill_ratio = 0.85  # 85% 填充率
    per_sphere_vol = target_volume / max(len(pts_t), n_target) * fill_ratio
    sc_val = (per_sphere_vol * 3 / (4 * np.pi)) ** (1/3)
    sc_val = max(sc_val, 0.015)  # 最小半径保底
    print(f"    ★ Fixed scale: {scale_factor:.3f}x → {target_size:.1f}u, "
          f"sphere={sc_val:.4f} (fill={fill_ratio*100:.0f}%)")

    if len(pts_norm) > n_target:
        idx = np.random.choice(len(pts_norm), n_target, replace=False)
        pts_norm, cols_t = pts_norm[idx], cols_t[idx]
        print(f"    Subsampled to {n_target}")

    n = len(pts_norm)
    op = np.full(n, 0.85, np.float32)
    sc = np.full((n, 3), sc_val, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0

    print(f"  Object A: {n} gaussians, size={target_size}, RGB=({cols_t[:,0].mean():.3f},{cols_t[:,1].mean():.3f},{cols_t[:,2].mean():.3f})")
    return pts_norm, cols_t, op, sc, ro


# ============================================================
# 苹果 (复用v33)
# ============================================================
def load_apple(n_gaussians=5000):
    ply = PlyData.read(str(APPLE_PCD))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    n_full = len(xyz)

    r_vals = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2 + xyz[:,2]**2)
    zx_ratio = (xyz[:,2].max()-xyz[:,2].min()) / (xyz[:,0].max()-xyz[:,0].min() + 1e-6)

    print(f"  Apple (Zero123 PCD): {n_full} points")
    print(f"    Z/X={zx_ratio:.3f} {'✓' if r_vals.std()>0.01 and zx_ratio>0.8 else '⚠'}")

    if n_full > n_gaussians:
        idx = np.random.RandomState(42).choice(n_full, n_gaussians, replace=False)
        xyz = xyz[idx]
    n = len(xyz)

    z = xyz[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    top_blend = np.clip((z_norm - 0.55) / 0.45, 0, 1)
    r_c = np.random.uniform(0.75, 0.95, n) * (1 - top_blend*0.4) + np.random.uniform(0.55, 0.75, n) * top_blend*0.4
    g_c = np.random.uniform(0.05, 0.15, n) * (1 - top_blend*0.5) + np.random.uniform(0.35, 0.55, n) * top_blend*0.5
    b_c = np.random.uniform(0.02, 0.08, n) * (1 - top_blend*0.5) + np.random.uniform(0.05, 0.15, n) * top_blend*0.5
    bottom = z_norm < 0.2
    r_c[bottom] *= 0.9; g_c[bottom] *= 0.9; b_c[bottom] *= 0.9

    fdc = np.stack([np.clip(r_c,0,1), np.clip(g_c,0,1), np.clip(b_c,0,1)], -1).astype(np.float32)
    op = np.full(n, 0.92, np.float32)
    sc = np.full((n, 3), 0.025, np.float32)
    ro = np.zeros((n, 4), np.float32); ro[:, 0] = 1.0

    print(f"  Apple: {n} gaussians, RGB=({fdc[:,0].mean():.3f},{fdc[:,1].mean():.3f},{fdc[:,2].mean():.3f})")
    return xyz, fdc, op, sc, ro


# ============================================================
# 甜甜圈 (复用v33)
# ============================================================
def load_donut(n_gaussians=15000):
    ply = PlyData.read(str(DONUT_PCD))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    n_full = len(xyz)

    r_vals = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2 + xyz[:,2]**2)
    xy_r = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2)

    print(f"  Donut (DreamFusion PCD): {n_full} points")

    hole_thresh = 0.14
    n_hole = (xy_r < hole_thresh).sum()
    keep = xy_r >= hole_thresh
    xyz, xy_r = xyz[keep], xy_r[keep]
    print(f"    ★ 清洞 {n_hole} points")

    z_thresh = 0.35
    keep_z = np.abs(xyz[:,2]) <= z_thresh
    xyz, xy_r = xyz[keep_z], xy_r[keep_z]
    print(f"    ★ 清Z outliers, kept {len(xyz)}")

    if len(xyz) > n_gaussians:
        idx = np.random.RandomState(42).choice(len(xyz), n_gaussians, replace=False)
        xyz = xyz[idx]
    n = len(xyz)

    r_c = np.clip(np.full(n, 0.72) + np.random.uniform(-0.05, 0.05, n), 0, 1)
    g_c = np.clip(np.full(n, 0.40) + np.random.uniform(-0.04, 0.04, n), 0, 1)
    b_c = np.clip(np.full(n, 0.14) + np.random.uniform(-0.03, 0.03, n), 0, 1)

    fdc = np.stack([r_c, g_c, b_c], -1).astype(np.float32)
    op = np.full(n, 0.82, np.float32)
    sc = np.full((n, 3), 0.006, np.float32)
    ro = np.zeros((n, 4), np.float32); ro[:, 0] = 1.0

    xy_r_f = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2)
    print(f"  Donut: {n} gaussians, XY_r hole={np.percentile(xy_r_f,1):.3f} outer={np.percentile(xy_r_f,99):.3f}")
    return xyz, fdc, op, sc, ro


# ============================================================
# 工具
# ============================================================
def pos_object(xyz, fdc, op, sc, ro, target_pos):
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
    for fn, arr in [('x',ax[:,0]),('y',ax[:,1]),('z',ax[:,2]),
                    ('f_dc_0',af[:,0]),('f_dc_1',af[:,1]),('f_dc_2',af[:,2]),
                    ('opacity',ao),
                    ('scale_0',asc[:,0]),('scale_1',asc[:,1]),('scale_2',asc[:,2]),
                    ('rot_0',ar[:,0]),('rot_1',ar[:,1]),('rot_2',ar[:,2]),('rot_3',ar[:,3])]:
        dt[fn] = arr
    PlyData([PlyElement.describe(dt, 'vertex')]).write(str(path))


def look_at(cam, look):
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    r = np.cross([0,0,1], fwd); r /= max(np.linalg.norm(r), 1e-8)
    u = np.cross(fwd, r)
    m = np.eye(4); m[0,:3]=r; m[1,:3]=u; m[2,:3]=fwd
    m[0,3]=-np.dot(r,cam); m[1,3]=-np.dot(u,cam); m[2,3]=-np.dot(fwd,cam)
    return m


# ============================================================
# 合并
# ============================================================
def merge():
    print("=" * 60)
    print("v36: 🌿 花园 + 📐 物体A(固定1.2u) + 🍎 苹果 + 🍩 甜甜圈")
    print("=" * 60)

    garden = load_garden()
    obj_a  = load_object_a(20000, target_size=1.2, sphere_radius=0.05)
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
              f"span XY={np.ptp(xy[:,0]):.2f}, Z={np.ptp(xy[:,2]):.2f}")

    parts = [garden, obj_a_p, apple_p, donut_p]
    save_ply(MERGED_PLY, parts)

    total = sum(len(p[0]) for p in parts)
    print(f"\n  总高斯球: {total}")
    return total


# ============================================================
# 渲染 (复用v33的正确API)
# ============================================================
def render():
    print("\n" + "=" * 60)
    print(f"Rendering {VERSION} — GPU{DEVICE_ID}")
    print("=" * 60)

    import torch
    from gsplat.rendering import rasterization
    import cv2

    DEV = torch.device(f"cuda:{DEVICE_ID}")

    ply = PlyData.read(str(MERGED_PLY)); v = ply['vertex']
    means = torch.tensor(np.stack([v['x'],v['y'],v['z']],-1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']],-1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'],v['scale_1'],v['scale_2']],-1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']],-1), dtype=torch.float32, device=DEV)

    # 分组: 花园 / 物体
    xyz_cpu = means.cpu().numpy()
    d_a = np.linalg.norm(xyz_cpu - OBJ_A_POS[None], axis=-1)
    d_b = np.linalg.norm(xyz_cpu - OBJ_B_POS[None], axis=-1)
    d_c = np.linalg.norm(xyz_cpu - OBJ_C_POS[None], axis=-1)
    min_d = np.minimum(np.minimum(d_a, d_b), d_c)
    obj_mask_np = min_d < 1.8
    garden_mask_np = ~obj_mask_np

    garden_idx = torch.tensor(garden_mask_np, device=DEV)
    obj_idx = torch.tensor(obj_mask_np, device=DEV)

    print(f"  Garden: {garden_idx.sum().item()} gaussians")
    print(f"  Objects: {obj_idx.sum().item()} gaussians")

    fov = 55.0; focal = 0.5*H/math.tan(math.radians(fov)/2)
    K = torch.tensor([[focal,0,W/2],[0,focal,H/2],[0,0,1]], dtype=torch.float32, device=DEV)

    FRAMES_DIR.mkdir(exist_ok=True)

    import time
    t0 = time.time()

    for i in range(NF):
        t = i / NF
        angle = 2*math.pi*t*1.3
        radius = 4.5 + 1.5*math.sin(math.pi*t)
        height = 4.5 + 1.0*math.sin(2*math.pi*t*0.3)

        cx = LOOKAT[0] + radius*math.cos(angle)
        cy = LOOKAT[1] + 0.8 + radius*math.sin(angle)*0.4
        cz = LOOKAT[2] + height

        cam = np.array([cx, cy, cz], np.float32)
        vm = look_at(cam, LOOKAT)
        vm_t = torch.tensor(vm, dtype=torch.float32, device=DEV)

        # Pass 1: 花园
        rc_g, al_g, _ = rasterization(
            means=means[garden_idx], quats=qu[garden_idx],
            scales=sc[garden_idx], opacities=op[garden_idx],
            colors=fdc[garden_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        garden_img = rc_g[0].cpu().numpy()
        garden_mask = al_g[0, ..., 0].cpu().numpy()

        # Pass 2: 物体
        rc_o, al_o, _ = rasterization(
            means=means[obj_idx], quats=qu[obj_idx],
            scales=sc[obj_idx], opacities=op[obj_idx],
            colors=fdc[obj_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        obj_img = rc_o[0].cpu().numpy()
        obj_mask = al_o[0, ..., 0].cpu().numpy()

        # 合成: 物体叠加在花园上
        composite = garden_img * (1 - obj_mask[..., None]) + obj_img * obj_mask[..., None]
        final = np.clip(composite, 0, 1)
        final_bgr = (final[:,:,::-1]*255).astype(np.uint8)

        cv2.imwrite(str(FRAMES_DIR / f"frame_{i:04d}.png"), final_bgr)

        if i % 30 == 0:
            elapsed = time.time() - t0
            eta = (elapsed / (i+1)) * (NF-i-1) if i > 0 else 0
            ga = garden_mask.mean()
            oa = obj_mask.mean()
            print(f"  {i+1:3d}/{NF} θ={math.degrees(angle):.0f}° "
                  f"g_α={ga:.3f} o_α={oa:.3f} [{elapsed:.0f}s, ETA {eta:.0f}s]")

    # 合成视频
    print(f"\n  Encoding video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(str(VIDEO_OUT), fourcc, 24, (W, H))
    for i in range(NF):
        frame = cv2.imread(str(FRAMES_DIR / f"frame_{i:04d}.png"))
        vw.write(frame)
    vw.release()

    elapsed = time.time() - t0
    print(f"  Done! {elapsed:.0f}s total, {VIDEO_OUT}")


if __name__ == "__main__":
    merge()
    render()
