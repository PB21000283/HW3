#!/usr/bin/env python3
"""
v37: 花园 + 物体A(固定尺度, 高密度) + 苹果(Zero123 PCD) + 甜甜圈(DreamFusion PCD)
vs v36: 修复相机轨道 — 地面平行圆形轨道, 稳定高度
        之前: XY半径不对等(椭圆) + Z大幅振荡 → 视角旋转很怪
        现在: XY圆形轨道, Z高度稳定 → 自然环绕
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
VERSION = "v37"
MERGED_PLY = OUT / f"merged_{VERSION}.ply"
# 如果v36已合并过, 直接复用
V36_MERGED = OUT / "merged_v36.ply"
VIDEO_OUT  = OUT / f"roaming_3dgs_{VERSION}.mp4"
FRAMES_DIR = OUT / f"frames_{VERSION}"

# ── 渲染参数 ──────────────────────────────────────────────
W, H = 1280, 720
NF = 24 * 15
DEVICE_ID = 1
BG_COLOR = np.array([0.55, 0.52, 0.38], np.float32)

# ── 场景布局 ──────────────────────────────────────────────
# 注意: look_at 用 [0,0,1] 作为世界up轴 → Z轴朝上, XY是地面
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
    fdc = np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1).astype(np.float32)
    op = v['opacity'].copy().astype(np.float32)
    sc = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1).astype(np.float32)
    rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1).astype(np.float32)
    print(f"  Garden: {len(xyz)} gaussians, X=[{xyz[:,0].min():.1f},{xyz[:,0].max():.1f}], "
          f"Y=[{xyz[:,1].min():.1f},{xyz[:,1].max():.1f}], Z=[{xyz[:,2].min():.1f},{xyz[:,2].max():.1f}]")
    return xyz, fdc, op, sc, rot

def brighten(r, g, b, rr=1.6, rg=1.9, rb=1.4):
    return np.clip(r * rr, 0, 1), np.clip(g * rg, 0, 1), np.clip(b * rb, 0, 1)


# ============================================================
# 物体A: 从3DGS重建模型采样 (固定尺度)
# ============================================================
def load_object_a(target_size=1.2, n_pts=20000):
    """从3DGS重建的model.ply采样固定大小的高斯球"""
    ply = PlyData.read(str(OBJ_A_MODEL))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)

    # 剔除离群点: 各维度 [p5, p95]
    p_lo = np.percentile(xyz, 5, axis=0)
    p_hi = np.percentile(xyz, 95, axis=0)
    keep = np.all((xyz >= p_lo) & (xyz <= p_hi), axis=1)
    xyz = xyz[keep]
    print(f"  Object A trimmed: {keep.sum()}/{len(keep)} gaussians kept")

    # 中心化
    xyz_c = xyz - xyz.mean(0)

    # 固定目标尺寸: 缩放到 target_size
    raw_extent = max(np.ptp(xyz_c[:, 0]), np.ptp(xyz_c[:, 1]))
    scale_factor = (target_size / 2) / max(raw_extent, 1e-6)
    pts_norm = xyz_c * scale_factor

    # 计算球半径: 85%填充率
    volume = target_size ** 3
    vol_per_sphere = volume / n_pts * 0.85
    sphere_r = (vol_per_sphere * 3 / (4 * np.pi)) ** (1/3)
    sphere_r = max(sphere_r, 0.01)

    # 在高斯位置上采样 (概率正比于密度)
    from scipy.spatial import cKDTree
    tree = cKDTree(pts_norm)
    dists, _ = tree.query(pts_norm, k=min(20, len(pts_norm)))
    density = 1.0 / (dists.mean(-1) + 1e-8)
    prob = density / density.sum()
    idx = np.random.choice(len(pts_norm), n_pts, p=prob)

    xyz_s = pts_norm[idx]
    fdc = np.zeros((n_pts, 3), np.float32)
    fdc[:, 0], fdc[:, 1], fdc[:, 2] = brighten(
        np.full(n_pts, 0.20), np.full(n_pts, 0.42), np.full(n_pts, 0.28), rr=1.6, rg=1.9, rb=1.4)
    op = np.full(n_pts, 0.95, np.float32)
    sc = np.full((n_pts, 3), sphere_r, np.float32)
    rot = np.zeros((n_pts, 4), np.float32); rot[:, 0] = 1.0

    print(f"  Object A output: {n_pts} gaussians, target={target_size}, "
          f"sphere_r={sphere_r:.4f}, actual span XY={np.ptp(xyz_s[:,0]):.2f}")

    return xyz_s, fdc, op, sc, rot


# ============================================================
# PCD物体 (苹果/甜甜圈): 从点云生成高斯球
# ============================================================
def load_pcd_object(path, color, n_pts=5000, target_size=1.0, sphere_r=0.08):
    ply = PlyData.read(str(path))
    v = ply['vertex']
    pts = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    pts_c = pts - pts.mean(0)

    # 固定目标尺寸
    raw_extent = max(np.ptp(pts_c[:, 0]), np.ptp(pts_c[:, 1]))
    scale_factor = (target_size / 2) / max(raw_extent, 1e-6)
    pts_c *= scale_factor

    if len(pts_c) > n_pts:
        idx = np.random.choice(len(pts_c), n_pts, replace=False)
        pts_c = pts_c[idx]

    nn = len(pts_c)
    fdc = np.zeros((nn, 3), np.float32)
    fdc[:, 0], fdc[:, 1], fdc[:, 2] = brighten(
        np.full(nn, color[0]), np.full(nn, color[1]), np.full(nn, color[2]))
    op = np.full(nn, 0.95, np.float32)
    sc = np.full((nn, 3), sphere_r, np.float32)
    rot = np.zeros((nn, 4), np.float32); rot[:, 0] = 1.0
    return pts_c, fdc, op, sc, rot


# ============================================================
# 位置偏移
# ============================================================
def pos_object(xyz, fdc, op, sc, rot, target):
    return xyz + target, fdc, op, sc, rot


# ============================================================
# PLY写入
# ============================================================
def write_ply(path, xyz, fdc, opacity, scale, rot):
    n = len(xyz)
    dt = np.dtype([
        ('x', np.float32), ('y', np.float32), ('z', np.float32),
        ('f_dc_0', np.float32), ('f_dc_1', np.float32), ('f_dc_2', np.float32),
        ('opacity', np.float32),
        ('scale_0', np.float32), ('scale_1', np.float32), ('scale_2', np.float32),
        ('rot_0', np.float32), ('rot_1', np.float32), ('rot_2', np.float32), ('rot_3', np.float32),
    ])
    arr = np.zeros(n, dtype=dt)
    arr['x'], arr['y'], arr['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr['f_dc_0'], arr['f_dc_1'], arr['f_dc_2'] = fdc[:, 0], fdc[:, 1], fdc[:, 2]
    arr['opacity'] = opacity
    arr['scale_0'], arr['scale_1'], arr['scale_2'] = scale[:, 0], scale[:, 1], scale[:, 2]
    arr['rot_0'], arr['rot_1'], arr['rot_2'], arr['rot_3'] = rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]
    PlyData([PlyElement.describe(arr, 'vertex')]).write(str(path))


# ============================================================
# 合并
# ============================================================
def merge():
    print("\n" + "=" * 60)
    print(f"Merging {VERSION}")
    print("=" * 60)

    garden = load_garden()
    obj_a = load_object_a()
    apple = load_pcd_object(APPLE_PCD, color=(0.85, 0.15, 0.15), n_pts=5000)
    donut = load_pcd_object(DONUT_PCD, color=(0.90, 0.55, 0.25), n_pts=5000)

    # 摆放到场景
    obj_a_p = pos_object(*obj_a, OBJ_A_POS)
    apple_p = pos_object(*apple, OBJ_B_POS)
    donut_p = pos_object(*donut, OBJ_C_POS)

    all_xyz = np.concatenate([garden[0], obj_a_p[0], apple_p[0], donut_p[0]])
    all_fdc = np.concatenate([garden[1], obj_a_p[1], apple_p[1], donut_p[1]])
    all_op  = np.concatenate([garden[2], obj_a_p[2], apple_p[2], donut_p[2]])
    all_sc  = np.concatenate([garden[3], obj_a_p[3], apple_p[3], donut_p[3]])
    all_rot = np.concatenate([garden[4], obj_a_p[4], apple_p[4], donut_p[4]])

    write_ply(MERGED_PLY, all_xyz, all_fdc, all_op, all_sc, all_rot)

    print(f"\n  Total: {len(all_xyz)} gaussians → {MERGED_PLY}")
    for name, pos, (xy, _, _, _, _) in [
        ("物体A", OBJ_A_POS, obj_a_p), ("苹果", OBJ_B_POS, apple_p), ("甜甜圈", OBJ_C_POS, donut_p)
    ]:
        print(f"  {name}: {len(xy)} gaussians @ {pos}, span XY={np.ptp(xy[:,0]):.2f}, Z={np.ptp(xy[:,2]):.2f}")


# ============================================================
# 渲染
# ============================================================
def look_at(cam, look):
    """世界up=[0,0,1] → Z轴朝上, 地面=XY平面"""
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    r = np.cross([0, 0, 1], fwd); r /= max(np.linalg.norm(r), 1e-8)
    u = np.cross(fwd, r)
    m = np.eye(4); m[0, :3] = r; m[1, :3] = u; m[2, :3] = fwd
    m[0, 3] = -np.dot(r, cam); m[1, 3] = -np.dot(u, cam); m[2, 3] = -np.dot(fwd, cam)
    return m


def render():
    print("\n" + "=" * 60)
    print(f"Rendering {VERSION} — GPU{DEVICE_ID} (地面平行圆形轨道)")
    print("=" * 60)

    import torch
    from gsplat.rendering import rasterization
    import cv2, time

    DEV = torch.device(f"cuda:{DEVICE_ID}")

    # 使用已合并的PLY
    src_ply = MERGED_PLY if MERGED_PLY.exists() else V36_MERGED
    print(f"  Source: {src_ply}")
    ply = PlyData.read(str(src_ply)); v = ply['vertex']

    means = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1), dtype=torch.float32, device=DEV)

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

    fov = 55.0; focal = 0.5 * H / math.tan(math.radians(fov) / 2)
    K = torch.tensor([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]], dtype=torch.float32, device=DEV)

    FRAMES_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    for i in range(NF):
        t = i / NF
        angle = 2 * math.pi * t * 1.3  # 1.3圈

        # ── 地面平行圆形轨道 (v37 fix) ──
        # 世界 Z=up → XY是地面 → 轨道在XY平面内做圆
        radius = 4.5 + 1.5 * math.sin(math.pi * t)         # 半径 3.0~6.0
        height = 5.5 + 0.5 * math.sin(2 * math.pi * t * 0.3)  # 高度 5.0~6.0 (稳定, 仅微小起伏)

        cx = LOOKAT[0] + radius * math.cos(angle)  # X
        cy = LOOKAT[1] + radius * math.sin(angle)  # Y (与X等半径! 圆形)
        cz = LOOKAT[2] + height                     # Z (高度, 稳定)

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
        final_bgr = (final[:, :, ::-1] * 255).astype(np.uint8)

        cv2.imwrite(str(FRAMES_DIR / f"frame_{i:04d}.png"), final_bgr)

        if i % 30 == 0:
            elapsed = time.time() - t0
            eta = (elapsed / (i + 1)) * (NF - i - 1) if i > 0 else 0
            ga = garden_mask.mean()
            oa = obj_mask.mean()
            print(f"  {i + 1:3d}/{NF} θ={math.degrees(angle):.0f}° "
                  f"cam=({cx:.1f},{cy:.1f},{cz:.1f}) g_α={ga:.3f} o_α={oa:.3f} "
                  f"[{elapsed:.0f}s, ETA {eta:.0f}s]")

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
    # 如果v36已合并则跳过merge
    if not V36_MERGED.exists():
        merge()
    else:
        print(f"\n  Skipping merge (reusing {V36_MERGED})")
    render()
