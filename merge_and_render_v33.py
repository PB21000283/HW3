#!/usr/bin/env python3
"""
v33: 苹果用 Zero123 step-200 checkpoint 提取的真实形状
    甜甜圈用 DreamFusion opacity ray-tracing 提取的真实形状

来源:
| 物体 | 来源 | 详情 |
|------|------|------|
| 花园 | Mip-NeRF 360 v2 3DGS | v24参数, 20000高斯 |
| 苹果 | Zero123 step-200 marching cubes | 10610顶点 mesh → 50000点PCD (真实苹果形状) |
| 甜甜圈 | DreamFusion 1400step opacity ray-tracing | 95160表面点 → 50000点PCD (非球形甜甜圈!) |
| 杯子 | 合成杯形 | 圆柱体+把手 |
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"
APPLE_PLY  = BASE / "threestudio/outputs/exported_meshes/apple_v2_pcd.ply"
DONUT_PLY  = BASE / "threestudio/outputs/exported_meshes/donut_v5_real.ply"

MERGED_PLY = OUT / "merged_v33.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v33.mp4"
FRAMES_DIR = OUT / "frames_v33"

W, H = 1280, 720
NF = 24 * 15

GROUND_Z = -2.1
OBJ_SPACING = 2.8
OBJ_Y = -1.0

OBJ_A_POS = np.array([-OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 苹果
OBJ_B_POS = np.array([0.0,         OBJ_Y, GROUND_Z], np.float32)  # 甜甜圈
OBJ_C_POS = np.array([+OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 杯子

LOOKAT = np.array([0.0, OBJ_Y, GROUND_Z + 0.5], np.float32)

# ============================================================
# 苹果: 从 Zero123 step-200 checkpoint 提取的真实形状 PCD
# ============================================================
def load_apple_from_checkpoint(n_gaussians=5000):
    """从 apple_v2_pcd.ply (Zero123 checkpoint marching cubes 采样) 加载真实苹果形状"""
    if APPLE_PLY.exists():
        ply = PlyData.read(str(APPLE_PLY))
        v = ply['vertex']
        xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
        n_full = len(xyz)
        
        # 验证形状不是球体
        r = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2 + xyz[:,2]**2)
        r_std = r.std()
        x_range = xyz[:,0].max() - xyz[:,0].min()
        z_range = xyz[:,2].max() - xyz[:,2].min()
        zx_ratio = z_range / (x_range + 1e-6)
        
        print(f"  Apple (Zero123 ckpt): {n_full} points")
        print(f"    X: [{xyz[:,0].min():.3f}, {xyz[:,0].max():.3f}]")
        print(f"    Y: [{xyz[:,1].min():.3f}, {xyz[:,1].max():.3f}]")
        print(f"    Z: [{xyz[:,2].min():.3f}, {xyz[:,2].max():.3f}]")
        print(f"    R: min={r.min():.3f}, max={r.max():.3f}, std={r_std:.3f}")
        print(f"    Z/X ratio={zx_ratio:.3f} " + ("✓ 非球形" if r_std > 0.01 and zx_ratio > 0.8 else "⚠"))
        
        # 降采样到目标数量
        if n_full > n_gaussians:
            idx = np.random.choice(n_full, n_gaussians, replace=False)
            xyz = xyz[idx]
        n = len(xyz)
    else:
        print(f"  Apple: PCD not found at {APPLE_PLY}, using synthetic fallback")
        xyz = generate_apple_fallback(n_gaussians)
        n = len(xyz)
    
    # 苹果颜色: 主体红色, 顶部黄绿渐变
    z = xyz[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    
    # 顶部区域混入黄绿色
    top_blend = np.clip((z_norm - 0.55) / 0.45, 0, 1)
    
    r = np.random.uniform(0.75, 0.95, n) * (1 - top_blend * 0.4) + np.random.uniform(0.55, 0.75, n) * top_blend * 0.4
    g = np.random.uniform(0.05, 0.15, n) * (1 - top_blend * 0.5) + np.random.uniform(0.35, 0.55, n) * top_blend * 0.5
    b = np.random.uniform(0.02, 0.08, n) * (1 - top_blend * 0.5) + np.random.uniform(0.05, 0.15, n) * top_blend * 0.5
    
    # 底部稍暗
    bottom = z_norm < 0.2
    r[bottom] *= 0.9
    g[bottom] *= 0.9
    b[bottom] *= 0.9
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(n, 0.92, np.float32)
    sc = np.full((n, 3), 0.025, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Apple final: {n} gaussians, RGB=({r.mean():.3f},{g.mean():.3f},{b.mean():.3f})")
    return xyz, fdc, op, sc, ro


def generate_apple_fallback(n_gaussians=4000):
    """合成苹果 (fallback)"""
    n = n_gaussians
    phi = np.arccos(1 - 2 * np.arange(n) / n)
    theta = np.pi * (1 + np.sqrt(5)) * np.arange(n)
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    z_flat = z * 0.75
    top_mask = z > 0.3
    dimple = np.where(top_mask, -(z - 0.3) * 0.25 * np.exp(-((z - 0.3) / 0.7)**2), 0.0)
    z_final = z_flat + dimple
    bottom_mask = z < -0.5
    z_final[bottom_mask] = z_final[bottom_mask] * 0.85
    xyz = np.column_stack([x, y, z_final]).astype(np.float32) * 0.55
    return xyz


# ============================================================
# 甜甜圈: 从 DreamFusion opacity ray-tracing 提取的真实形状
# ============================================================
def load_donut_from_opacity(n_gaussians=8000):
    """从 donut_v5_real.ply (opacity-based surface extraction) 加载真实甜甜圈形状
    ★ 保留PLY曲面斑点(非离群点), 均匀金棕色, 无糖霜/焦边效果"""
    USE_SYNTHETIC = False  # True=合成torus, False=真实PLY甜甜圈
    if (not USE_SYNTHETIC) and DONUT_PLY.exists():
        ply = PlyData.read(str(DONUT_PLY))
        v = ply['vertex']
        xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
        n_full = len(xyz)
        
        # 验证非球形
        r = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2 + xyz[:,2]**2)
        r_std = r.std()
        xy_r = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2)
        
        print(f"  Donut (DreamFusion PLY): {n_full} points")
        print(f"    X: [{xyz[:,0].min():.3f}, {xyz[:,0].max():.3f}]")
        print(f"    Y: [{xyz[:,1].min():.3f}, {xyz[:,1].max():.3f}]")
        print(f"    Z: [{xyz[:,2].min():.3f}, {xyz[:,2].max():.3f}]")
        print(f"    R: min={r.min():.3f}, max={r.max():.3f}, std={r_std:.3f}")
        print(f"    XY radius: min={xy_r.min():.3f}, max={xy_r.max():.3f}, mean={xy_r.mean():.3f}")
        print(f"    洞内径(5%分位)={np.percentile(xy_r,5):.3f}, 环外缘(95%分位)={np.percentile(xy_r,95):.3f}")
        print(f"    " + ("✓ 非球形 (甜甜圈洞检测!)" if r_std > 0.05 else "⚠ 球形"))
        
        # ★ 清除洞内填充物(r_xy<0.14), 保留环面上所有曲面斑点
        xy_r = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2)
        hole_threshold = 0.14  # 洞内径阈值, 更激进清除DreamFusion重建的洞内伪影
        n_hole_removed = np.sum(xy_r < hole_threshold)
        keep_mask = xy_r >= hole_threshold
        xyz = xyz[keep_mask]
        xy_r_keep = xy_r[keep_mask]
        z_keep = xyz[:, 2]
        print(f"    ★ 清除洞内填充物 {n_hole_removed} 点 (r_xy<{hole_threshold})")
        
        # ★ 清除Z方向离群点 (|z|>0.35为重建伪影，像病毒触角)
        z_threshold = 0.35
        n_z_removed = np.sum(np.abs(z_keep) > z_threshold)
        keep_mask_z = np.abs(z_keep) <= z_threshold
        xyz = xyz[keep_mask_z]
        xy_r_keep = xy_r_keep[keep_mask_z]
        z_keep = z_keep[keep_mask_z]
        print(f"    ★ 清除Z离群点 {n_z_removed} 点 (|z|>{z_threshold}), 保留 {len(xyz)} 点")
        
        # 降采样到目标数量
        if len(xyz) > n_gaussians:
            idx = np.random.RandomState(42).choice(len(xyz), n_gaussians, replace=False)
            xyz = xyz[idx]
        n = len(xyz)
        print(f"    最终 {n} 个高斯球 (从{n_full}点清洗)")
    else:
        if USE_SYNTHETIC:
            print(f"  Donut: 使用合成纯净torus")
        else:
            print(f"  Donut: PCD not found at {DONUT_PLY}, using synthetic fallback")
        return generate_torus(n_gaussians)
    
    # ★ 均匀金棕色 — 不做糖霜/焦边/方向性着色
    r_c = np.full(n, 0.72) + np.random.uniform(-0.05, 0.05, n)
    g_c = np.full(n, 0.40) + np.random.uniform(-0.04, 0.04, n)
    b_c = np.full(n, 0.14) + np.random.uniform(-0.03, 0.03, n)
    r_c = np.clip(r_c, 0, 1); g_c = np.clip(g_c, 0, 1); b_c = np.clip(b_c, 0, 1)
    
    fdc = np.stack([r_c, g_c, b_c], -1).astype(np.float32)
    op = np.full(n, 0.82, np.float32)
    sc = np.full((n, 3), 0.006, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    # ★ 不旋转: PLY甜甜圈天然XY平面环, 洞沿Z轴
    # 摄像机已有Y偏移确保俯瞰角, 洞自然可见
    # ★ scale=0.006 (原0.025, 缩小4.2x), 有效投影仅占洞半径5%, 确保洞可见
    
    xy_r_final = np.sqrt(xyz[:,0]**2 + xyz[:,1]**2)
    print(f"  Donut final: {n} gaussians, scale=0.006, opacity=0.82, RGB=({r_c.mean():.3f},{g_c.mean():.3f},{b_c.mean():.3f})")
    print(f"    XY_r: [{xy_r_final.min():.3f}, {xy_r_final.max():.3f}], "
          f"洞内r(1%分位)={np.percentile(xy_r_final,1):.3f}, 外缘(99%)={np.percentile(xy_r_final,99):.3f}")
    return xyz, fdc, op, sc, ro


def generate_torus(n_gaussians=8000):
    """合成圆环(薄管3D torus): R=0.55, r=0.12, 洞=0.43
    ★ 薄管保证各角度都有可视厚度, 但不会填满洞
    ★ 平放XY面(洞朝上), 摄像机永不平视
    ★ 均匀金棕色"""
    R, r = 0.55, 0.12  # thin tube, big hole
    n = n_gaussians
    
    theta = np.random.uniform(0, 2 * np.pi, n)
    phi = np.random.uniform(0, 2 * np.pi, n)
    
    x = (R + r * np.cos(phi)) * np.cos(theta)
    y = (R + r * np.cos(phi)) * np.sin(theta)
    z = r * np.sin(phi)
    
    xyz = np.column_stack([x, y, z]).astype(np.float32)
    
    # 均匀金棕色
    r_c = np.full(n, 0.72) + np.random.uniform(-0.05, 0.05, n)
    g_c = np.full(n, 0.40) + np.random.uniform(-0.04, 0.04, n)
    b_c = np.full(n, 0.14) + np.random.uniform(-0.03, 0.03, n)
    
    r_c = np.clip(r_c, 0, 1); g_c = np.clip(g_c, 0, 1); b_c = np.clip(b_c, 0, 1)
    
    fdc = np.stack([r_c, g_c, b_c], -1).astype(np.float32)
    op = np.full(n, 0.92, np.float32)
    sc = np.full((n, 3), 0.020, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    xy_r = np.sqrt(x**2 + y**2)
    
    print(f"  Donut (thin torus): {n} gaussians, "
          f"R={R}, r={r}, hole={R-r:.3f}, tube_d=2r={2*r:.3f}, "
          f"min_xy_r={xy_r.min():.3f}, max={xy_r.max():.3f}, "
          f"Z=[{z.min():.3f},{z.max():.3f}], "
          f"RGB=({r_c.mean():.3f},{g_c.mean():.3f},{b_c.mean():.3f})")
    return xyz, fdc, op, sc, ro


# ============================================================
# 杯子: 合成杯形
# ============================================================
def generate_cup(n_body=1500, n_handle=350):
    """杯子: 圆柱体 + 半环把手 + 陶瓷白"""
    r_body = 0.35; h_body = 0.9
    
    theta_body = np.random.uniform(0, 2*np.pi, n_body)
    z_body = np.random.uniform(-h_body/2, h_body/2, n_body)
    r_rand = r_body + np.random.normal(0, 0.01, n_body)
    x_body = r_rand * np.cos(theta_body)
    y_body = r_rand * np.sin(theta_body)
    
    n_base = n_body // 4
    theta_b = np.random.uniform(0, 2*np.pi, n_base)
    r_b = np.sqrt(np.random.uniform(0, r_body**2, n_base))
    x_base = r_b * np.cos(theta_b); y_base = r_b * np.sin(theta_b)
    z_base = np.full(n_base, -h_body/2)
    
    n_rim = n_body // 5
    theta_r = np.random.uniform(0, 2*np.pi, n_rim)
    x_rim = r_body * np.cos(theta_r); y_rim = r_body * np.sin(theta_r)
    z_rim = np.full(n_rim, h_body/2)
    
    R_h = r_body + 0.06; r_h = 0.07
    phi_h = np.random.uniform(np.pi * 0.15, np.pi * 0.85, n_handle)
    psi_h = np.random.uniform(0, 2*np.pi, n_handle)
    handle_x = (R_h + r_h * np.cos(psi_h)) * np.cos(phi_h)
    handle_y = (R_h + r_h * np.cos(psi_h)) * np.sin(phi_h)
    handle_z = r_h * np.sin(psi_h)
    handle_x += 0.05
    
    xyz = np.column_stack([
        np.concatenate([x_body, x_base, x_rim, handle_x]),
        np.concatenate([y_body, y_base, y_rim, handle_y]),
        np.concatenate([z_body, z_base, z_rim, handle_z])
    ]).astype(np.float32)
    
    N = len(xyz)
    r = np.random.uniform(0.88, 0.95, N)
    g = np.random.uniform(0.86, 0.93, N)
    b = np.random.uniform(0.82, 0.90, N)
    handle_mask = np.zeros(N, dtype=bool)
    handle_mask[n_body + n_base + n_rim:] = True
    r[handle_mask] *= 0.88; g[handle_mask] *= 0.88; b[handle_mask] *= 0.88
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(N, 0.85, np.float32)
    sc = np.full((N, 3), 0.04, np.float32)
    ro = np.zeros((N, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Cup: {N} gaussians, RGB=({r.mean():.3f},{g.mean():.3f},{b.mean():.3f})")
    return xyz, fdc, op, sc, ro


# ============================================================
# 花园: Mip-NeRF 360 v2 3DGS
# ============================================================
def load_garden():
    ply = PlyData.read(str(GARDEN_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)

    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0

    BRIGHT_R, BRIGHT_G, BRIGHT_B = 1.6, 1.9, 1.4
    fdc_r = np.clip(r * BRIGHT_R, 0, 1)
    fdc_g = np.clip(g * BRIGHT_G, 0, 1)
    fdc_b = np.clip(b * BRIGHT_B, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    op = np.clip(op_raw * 4.5, 0, 1)
    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.0003)

    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians, "
          f"op mean={op[keep].mean():.3f}, "
          f"RGB=({fdc_r[keep].mean():.3f},{fdc_g[keep].mean():.3f},{fdc_b[keep].mean():.3f})")
    return xyz[keep], fdc[keep], op[keep], sc[keep], ro[keep]


# ============================================================
# 工具函数
# ============================================================
def pos_object(xyz, fdc, op, sc, ro, target_pos):
    xyz_c = xyz - xyz.mean(0)
    current_size = max(np.max(np.abs(xyz_c)), 1e-6)
    scale_factor = 1.1 / current_size
    xyz_f = xyz_c * scale_factor + target_pos[None]
    sc_f = sc * scale_factor
    return xyz_f, fdc, op, sc_f, ro

def save_ply(path, parts):
    ax = np.concatenate([p[0] for p in parts], 0)
    af = np.concatenate([p[1] for p in parts], 0)
    ao = np.concatenate([p[2] for p in parts], 0)
    as_ = np.concatenate([p[3] for p in parts], 0)
    ar = np.concatenate([p[4] for p in parts], 0)
    dt = np.empty(len(ax), [('x','f4'),('y','f4'),('z','f4'),
        ('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),
        ('opacity','f4'),('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),
        ('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4')])
    dt['x']=ax[:,0]; dt['y']=ax[:,1]; dt['z']=ax[:,2]
    dt['f_dc_0']=af[:,0]; dt['f_dc_1']=af[:,1]; dt['f_dc_2']=af[:,2]
    dt['opacity']=ao; dt['scale_0']=as_[:,0]; dt['scale_1']=as_[:,1]; dt['scale_2']=as_[:,2]
    dt['rot_0']=ar[:,0]; dt['rot_1']=ar[:,1]; dt['rot_2']=ar[:,2]; dt['rot_3']=ar[:,3]
    PlyData([PlyElement.describe(dt,'vertex')]).write(str(path))

def merge():
    print("="*60)
    print("v33: 🍎 Zero123真实苹果 + 🍩 DreamFusion真实甜甜圈 + ☕ 合成杯子")
    print("="*60)
    
    garden = load_garden()
    apple = pos_object(*load_apple_from_checkpoint(5000), OBJ_A_POS)
    donut = pos_object(*load_donut_from_opacity(40000), OBJ_B_POS)
    cup = pos_object(*generate_cup(1500, 350), OBJ_C_POS)
    
    print(f"\n  物体统计:")
    print(f"  Apple: {apple[0].shape[0]} gaussians, "
          f"XY=[{apple[0][:,0].min():.2f},{apple[0][:,0].max():.2f}], "
          f"Z=[{apple[0][:,2].min():.2f},{apple[0][:,2].max():.2f}]")
    print(f"  Donut: {donut[0].shape[0]} gaussians, "
          f"XY=[{donut[0][:,0].min():.2f},{donut[0][:,0].max():.2f}], "
          f"Z=[{donut[0][:,2].min():.2f},{donut[0][:,2].max():.2f}]")
    print(f"  Cup:   {cup[0].shape[0]} gaussians")
    
    parts = [garden, apple, donut, cup]
    save_ply(MERGED_PLY, parts)
    print(f"\n  合并后总高斯球: {sum(len(p[0]) for p in parts)}")
    print(f"  PLY: {MERGED_PLY}")


def look_at(cam, look):
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    r = np.cross([0,0,1], fwd); r /= np.linalg.norm(r)+1e-8
    u = np.cross(fwd, r)
    m = np.eye(4); m[0,:3]=r; m[1,:3]=u; m[2,:3]=fwd
    m[0,3]=-np.dot(r,cam); m[1,3]=-np.dot(u,cam); m[2,3]=-np.dot(fwd,cam)
    return m


def render():
    print("\n"+"="*60)
    print("Rendering v33 — GPU1")
    print("="*60)
    import torch
    from gsplat.rendering import rasterization
    DEV = torch.device("cuda:1")

    ply = PlyData.read(str(MERGED_PLY)); v = ply['vertex']
    means = torch.tensor(np.stack([v['x'],v['y'],v['z']],-1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']],-1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'],v['scale_1'],v['scale_2']],-1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']],-1), dtype=torch.float32, device=DEV)

    xyz_cpu = means.cpu().numpy()
    d_a = np.linalg.norm(xyz_cpu - OBJ_A_POS[None], axis=-1)
    d_b = np.linalg.norm(xyz_cpu - OBJ_B_POS[None], axis=-1)
    d_c = np.linalg.norm(xyz_cpu - OBJ_C_POS[None], axis=-1)
    min_d = np.minimum(np.minimum(d_a, d_b), d_c)
    obj_mask_np = min_d < 2.0
    garden_mask_np = ~obj_mask_np

    garden_idx = torch.tensor(garden_mask_np, device=DEV)
    obj_idx = torch.tensor(obj_mask_np, device=DEV)

    print(f"  Garden: {garden_idx.sum().item()} gaussians")
    print(f"  Objects: {obj_idx.sum().item()} gaussians")

    fov = 55.0; focal = 0.5*H/math.tan(math.radians(fov)/2)
    K = torch.tensor([[focal,0,W/2],[0,focal,H/2],[0,0,1]], dtype=torch.float32, device=DEV)

    BG_COLOR = np.array([0.55, 0.52, 0.38], np.float32)
    FRAMES_DIR.mkdir(exist_ok=True)

    for i in range(NF):
        t = i / NF
        angle = 2*math.pi*t*1.3
        radius = 4.5 + 1.5*math.sin(math.pi*t)
        height = 4.5 + 1.0*math.sin(2*math.pi*t*0.3)

        cx = LOOKAT[0] + radius*math.cos(angle)
        cy = LOOKAT[1] + 0.8 + radius*math.sin(angle)*0.4  # Y偏移0.8，自然俯瞰
        cz = LOOKAT[2] + height

        cam = np.array([cx, cy, cz], np.float32)
        vm = look_at(cam, LOOKAT)
        vm_t = torch.tensor(vm, dtype=torch.float32, device=DEV)

        rc_g, al_g, _ = rasterization(
            means=means[garden_idx], quats=qu[garden_idx],
            scales=sc[garden_idx], opacities=op[garden_idx],
            colors=fdc[garden_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        garden_img = rc_g[0].cpu().numpy()
        garden_mask = al_g[0, ..., 0].cpu().numpy()

        rc_o, al_o, _ = rasterization(
            means=means[obj_idx], quats=qu[obj_idx],
            scales=sc[obj_idx], opacities=op[obj_idx],
            colors=fdc[obj_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        obj_img = rc_o[0].cpu().numpy()
        obj_mask = al_o[0, ..., 0].cpu().numpy()

        bg_layer = BG_COLOR * (1 - garden_mask[..., None])
        garden_over_bg = garden_img + bg_layer
        composite = obj_img + garden_over_bg * (1 - obj_mask[..., None])

        composite = np.clip(composite, 0, 1)
        composite = np.power(composite, 0.75)
        composite = np.clip(composite * 1.06, 0, 1)

        img = (composite*255).astype(np.uint8)[:,:,::-1]
        import cv2; cv2.imwrite(str(FRAMES_DIR/f"frame_{i:04d}.png"), img)

        if i%30==0:
            print(f"  {i+1}/{NF} θ={math.degrees(angle)%360:.0f}° "
                  f"garden_α={al_g[0].mean():.3f} obj_α={al_o[0].mean():.3f}")

    # 编码视频
    import cv2
    w = cv2.VideoWriter(str(VIDEO_OUT), cv2.VideoWriter_fourcc(*'mp4v'), 24, (W,H))
    for i in range(NF):
        f = cv2.imread(str(FRAMES_DIR/f"frame_{i:04d}.png"))
        if f is not None: w.write(f)
    w.release()
    size_mb = VIDEO_OUT.stat().st_size/1024/1024 if VIDEO_OUT.exists() else 0
    print(f"\n  Video: {VIDEO_OUT} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    merge()
    render()
    print("\nDone!")
