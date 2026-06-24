#!/usr/bin/env python3
"""
v32: 修复苹果和甜甜圈在3DGS roam视频中变球体的问题

根本原因：v31中使用的apple PCD和donut OBJ都是训练初始状态(step 0)的球体。
- 苹果: Zero123 step 0 导出的 PCD 是球体 → 改用合成苹果形状 + Zero123 苹果色
- 甜甜圈: DreamFusion step 0 导出的 OBJ 是球体 → 改用合成圆环体 + 甜甜圈色
         (同时后台GPU1正在从checkpoint提取真实donut mesh)

来源明细:
| 物体 | 来源 | 详情 |
|------|------|------|
| 花园 | 真生成的 | Mip-NeRF 360 v2 3DGS (v24参数, 20000高斯) |
| 苹果 | 合成形状 | 苹果形椭球体 + Zero123风格红苹果色 |
| 甜甜圈 | 合成形状 | 数学圆环(torus) + 金黄/糖霜色 |
| 杯子 | 合成形状 | 圆柱体+半环把手 + 陶瓷白 |
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"

# 尝试使用真实 donut mesh (如果GPU1提取完成)
DONUT_REAL_OBJ = BASE / "threestudio/outputs/exported_meshes/donut_v4.obj"

MERGED_PLY = OUT / "merged_v32.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v32.mp4"
FRAMES_DIR = OUT / "frames_v32"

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
# 物体A: 苹果 — 合成苹果形状 + 红苹果颜色
# ============================================================
def generate_apple(n_gaussians=4000):
    """
    合成苹果形状:
    - 扁平球体 (X/Y 范围 > Z 范围)
    - 顶部轻微凹陷 (dimple)
    - 底部轻微凹陷
    """
    n = n_gaussians
    
    # 均匀采点球面 (Fibonacci sphere)
    phi = np.arccos(1 - 2 * np.arange(n) / n)
    theta = np.pi * (1 + np.sqrt(5)) * np.arange(n)
    
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)  # z in [-1, 1], top at +1
    
    # 压扁 Z 轴 (苹果是扁球体)
    z_flat = z * 0.75
    
    # 顶部凹陷 (z near +1)
    top_mask = z > 0.3
    dimple = np.where(top_mask, 
                      -(z - 0.3) * 0.25 * np.exp(-((z - 0.3) / 0.7)**2),
                      0.0)
    z_final = z_flat + dimple
    
    # 底部也轻微平坦
    bottom_mask = z < -0.5
    z_final[bottom_mask] = z_final[bottom_mask] * 0.85
    
    # 最终形状
    xyz = np.column_stack([x, y, z_final]).astype(np.float32) * 0.55
    
    # 苹果颜色: 主体红色 + 顶部黄绿渐变
    z_norm = (z + 1) / 2  # normalized [0, 1]
    
    # 顶部区域混入黄绿色
    top_blend = np.clip((z_norm - 0.55) / 0.45, 0, 1)
    
    r_base = np.random.uniform(0.75, 0.95, n)
    g_base = np.random.uniform(0.05, 0.15, n)
    b_base = np.random.uniform(0.02, 0.08, n)
    
    r = r_base * (1 - top_blend * 0.5) + np.random.uniform(0.55, 0.75, n) * top_blend * 0.5
    g = g_base * (1 - top_blend * 0.5) + np.random.uniform(0.35, 0.55, n) * top_blend * 0.5
    b = b_base * (1 - top_blend * 0.5) + np.random.uniform(0.05, 0.15, n) * top_blend * 0.5
    
    # 微弱条纹
    stripe = 0.03 * np.sin(theta * 5 + phi * 2)
    r = np.clip(r + stripe, 0, 1)
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(n, 0.92, np.float32)
    sc = np.full((n, 3), 0.028, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Apple (synthetic): {n} gaussians, "
          f"XY range=[{xyz[:,:2].min():.3f},{xyz[:,:2].max():.3f}], "
          f"Z range=[{xyz[:,2].min():.3f},{xyz[:,2].max():.3f}], "
          f"RGB=({r.mean():.3f},{g.mean():.3f},{b.mean():.3f})")
    return xyz, fdc, op, sc, ro

# ============================================================
# 物体B: 甜甜圈 — 优先从checkpoint提取, 否则合成圆环
# ============================================================
def load_donut(n_gaussians=8000):
    """加载甜甜圈: 优先从checkpoint提取的真实mesh, 否则合成圆环"""
    
    if DONUT_REAL_OBJ.exists():
        # 尝试加载真实提取的mesh
        verts = []
        with open(str(DONUT_REAL_OBJ)) as f:
            for line in f:
                if line.startswith('v ') and not line.startswith('vt') and not line.startswith('vn'):
                    parts = line.strip().split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        
        if len(verts) > 100:
            xyz_full = np.array(verts, dtype=np.float32)
            n_full = len(xyz_full)
            
            # 检查是否真的是圆环(非球体)
            xy_range = xyz_full[:, :2].max(0) - xyz_full[:, :2].min(0)
            z_range = xyz_full[:, 2].max() - xyz_full[:, 2].min()
            z_xy_ratio = z_range / max(xy_range)
            
            if z_xy_ratio < 0.7:  # 圆环的 Z 范围远小于 XY 范围
                print(f"  Donut (checkpoint): {n_full} verts, "
                      f"Z/XY ratio={z_xy_ratio:.3f} ✓")
                
                # 降采样
                if n_full > n_gaussians:
                    idx = np.random.choice(n_full, n_gaussians, replace=False)
                    xyz = xyz_full[idx]
                else:
                    xyz = xyz_full
                
                n = len(xyz)
            else:
                print(f"  Donut (checkpoint): looks spherical (Z/XY={z_xy_ratio:.3f}), "
                      f"using synthetic torus instead")
                xyz, fdc, op, sc, ro = generate_torus(n_gaussians)
                return xyz, fdc, op, sc, ro
        else:
            print(f"  Donut OBJ has too few verts ({len(verts)}), using synthetic torus")
            xyz, fdc, op, sc, ro = generate_torus(n_gaussians)
            return xyz, fdc, op, sc, ro
    else:
        print(f"  Donut: no real mesh, using synthetic torus")
        xyz, fdc, op, sc, ro = generate_torus(n_gaussians)
        return xyz, fdc, op, sc, ro
    
    # 甜甜圈颜色: 主体金黄 + 糖霜白 + 焦边
    n = len(xyz)
    z = xyz[:, 2]
    r_xy = np.sqrt(xyz[:, 0]**2 + xyz[:, 1]**2)
    
    r = np.random.uniform(0.60, 0.80, n)
    g = np.random.uniform(0.30, 0.45, n)
    b = np.random.uniform(0.08, 0.22, n)
    
    # 顶部糖霜 (Z > 0 且在外环)
    top = (z > 0.02) & (r_xy > 0.25)
    r[top] = np.clip(r[top] + 0.12, 0, 1)
    g[top] = np.clip(g[top] + 0.12, 0, 1)
    b[top] = np.clip(b[top] + 0.10, 0, 1)
    
    # 外侧边缘焦色
    outer = r_xy > 0.42
    darken = 0.08
    r[outer] = np.clip(r[outer] - darken, 0, 1)
    g[outer] = np.clip(g[outer] - darken * 0.7, 0, 1)
    
    # 内孔边缘稍深
    inner = (r_xy < 0.18) & (r_xy > 0.05)
    r[inner] = np.clip(r[inner] - 0.04, 0, 1)
    g[inner] = np.clip(g[inner] - 0.03, 0, 1)
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(n, 0.88, np.float32)
    sc = np.full((n, 3), 0.022, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Donut (checkpoint mesh): {n} gaussians, "
          f"RGB=({r.mean():.3f},{g.mean():.3f},{b.mean():.3f})")
    return xyz, fdc, op, sc, ro


def generate_torus(n_gaussians=8000):
    """合成圆环(torus)形状 — 数学上精确的甜甜圈"""
    R, r = 0.55, 0.22  # 大半径, 小半径
    n = n_gaussians
    
    theta = np.random.uniform(0, 2 * np.pi, n)
    phi = np.random.uniform(0, 2 * np.pi, n)
    
    x = (R + r * np.cos(phi)) * np.cos(theta)
    y = (R + r * np.cos(phi)) * np.sin(theta)
    z = r * np.sin(phi)
    
    xyz = np.column_stack([x, y, z]).astype(np.float32)
    
    # 甜甜圈颜色
    r_xy = np.sqrt(x**2 + y**2)
    # 顶部(phi near 0, z > 0) 有糖霜
    frosting = z > 0.02
    outer = r_xy > R + r * 0.5
    
    r_c = np.full(n, 0.72)
    g_c = np.full(n, 0.38)
    b_c = np.full(n, 0.12)
    
    # 随机变异性
    r_c += np.random.uniform(-0.06, 0.06, n)
    g_c += np.random.uniform(-0.04, 0.04, n)
    b_c += np.random.uniform(-0.03, 0.03, n)
    
    # 糖霜
    r_c[frosting] += 0.08
    g_c[frosting] += 0.08
    b_c[frosting] += 0.06
    
    # 焦边
    r_c[outer] -= 0.06
    
    r_c = np.clip(r_c, 0, 1)
    g_c = np.clip(g_c, 0, 1)
    b_c = np.clip(b_c, 0, 1)
    
    fdc = np.stack([r_c, g_c, b_c], -1).astype(np.float32)
    op = np.full(n, 0.90, np.float32)
    sc = np.full((n, 3), 0.025, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Donut (synthetic torus): {n} gaussians, "
          f"XY range=[{xyz[:,:2].min():.3f},{xyz[:,:2].max():.3f}], "
          f"Z range=[{xyz[:,2].min():.3f},{xyz[:,2].max():.3f}], "
          f"RGB=({r_c.mean():.3f},{g_c.mean():.3f},{b_c.mean():.3f})")
    return xyz, fdc, op, sc, ro


# ============================================================
# 物体C: 杯子 — 合成杯形
# ============================================================
def generate_cup(n_body=1500, n_handle=350):
    """杯子: 圆柱体 + 半环把手 + 陶瓷白"""
    r_body = 0.35
    h_body = 0.9
    
    theta_body = np.random.uniform(0, 2*np.pi, n_body)
    z_body = np.random.uniform(-h_body/2, h_body/2, n_body)
    r_rand = r_body + np.random.normal(0, 0.01, n_body)
    x_body = r_rand * np.cos(theta_body)
    y_body = r_rand * np.sin(theta_body)
    
    # 杯底
    n_base = n_body // 4
    theta_b = np.random.uniform(0, 2*np.pi, n_base)
    r_b = np.sqrt(np.random.uniform(0, r_body**2, n_base))
    x_base = r_b * np.cos(theta_b)
    y_base = r_b * np.sin(theta_b)
    z_base = np.full(n_base, -h_body/2)
    
    # 杯口
    n_rim = n_body // 5
    theta_r = np.random.uniform(0, 2*np.pi, n_rim)
    x_rim = r_body * np.cos(theta_r)
    y_rim = r_body * np.sin(theta_r)
    z_rim = np.full(n_rim, h_body/2)
    
    # 把手
    R_h = r_body + 0.06
    r_h = 0.07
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
    r[handle_mask] *= 0.88
    g[handle_mask] *= 0.88
    b[handle_mask] *= 0.88
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(N, 0.85, np.float32)
    sc = np.full((N, 3), 0.04, np.float32)
    ro = np.zeros((N, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Cup (synthetic): {N} gaussians, RGB=({r.mean():.3f},{g.mean():.3f},{b.mean():.3f})")
    return xyz, fdc, op, sc, ro

# ============================================================
# Garden: Mip-NeRF 360 v2 — v24参数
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
def pos_object(xyz, fdc, op, sc, ro, target_pos):
    """将物体居中 + 缩放到目标大小 + 平移到目标位置"""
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
    print("v32: 🍎合成苹果 + 🍩真实/合成甜甜圈 + ☕合成杯子")
    print("="*60)
    print("\n检查 donut_v4.obj 是否存在...")
    if DONUT_REAL_OBJ.exists():
        size_kb = DONUT_REAL_OBJ.stat().st_size / 1024
        print(f"  ✓ 找到! {size_kb:.0f} KB — 使用真实 DreamFusion checkpoint mesh")
    else:
        print(f"  ✗ 未找到，使用合成圆环(torus)")
    
    garden = load_garden()
    apple = pos_object(*generate_apple(4000), OBJ_A_POS)
    donut = pos_object(*load_donut(8000), OBJ_B_POS)
    cup = pos_object(*generate_cup(1500, 350), OBJ_C_POS)
    
    print(f"\n  物体统计:")
    print(f"  Apple: {apple[0].shape[0]} gaussians, "
          f"XY=[{apple[0][:,0].min():.2f},{apple[0][:,0].max():.2f}],"
          f"Z=[{apple[0][:,2].min():.2f},{apple[0][:,2].max():.2f}]")
    print(f"  Donut: {donut[0].shape[0]} gaussians, "
          f"XY=[{donut[0][:,0].min():.2f},{donut[0][:,0].max():.2f}],"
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
    print("Rendering v32")
    print("="*60)
    import torch; from gsplat.rendering import rasterization
    DEV = torch.device("cuda:1")  # 使用GPU1渲染，不干扰GPU0训练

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
        height = 3.0 + 2.5*math.sin(2*math.pi*t*0.3)

        cx = LOOKAT[0] + radius*math.cos(angle)
        cy = LOOKAT[1] + radius*math.sin(angle)*0.35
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
            elev = math.degrees(math.atan2(cz-LOOKAT[2], math.sqrt((cx-LOOKAT[0])**2+(cy-LOOKAT[1])**2)))
            print(f"  {i+1}/{NF} θ={math.degrees(angle)%360:.0f}° elev={elev:.0f}° "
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
    merge(); render(); print("\nDone!")
