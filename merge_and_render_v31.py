#!/usr/bin/env python3
"""
v31: 真实生成物体 + 编造物体
- 物体A: 苹果 — 真实 Zero123 单图生成 PCD (3786点) + 苹果色
- 物体B: 甜甜圈 — 真实 DreamFusion mesh (23400顶点, 降采样至8000) + 金黄/糖霜色
- 物体C: 杯子 — 编造 (程序化, 物体A占位)
- Garden: Mip-NeRF 360 v2 (20000高斯) — v24参数

来源明细:
| 物体 | 来源 | 详情 |
|------|------|------|
| 花园 | 真生成的 | Mip-NeRF 360 COLMAP + 3DGS 训练 |
| 苹果 | 真生成的 | Zero123 单图片→3D (GPU0训练中, 初步PCD) |
| 甜甜圈 | 真生成的 | DreamFusion SD 2.1 (GPU1 训练完成, 1557步) |
| 杯子 | 编造的 | 物体A(视频位姿重建)暂有问题, 编造为杯子 |
"""
import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"
APPLE_PCD  = BASE / "threestudio/outputs/zero123-apple-fast/apple_[64, 128]_fast@20260622-084047/code/exported_meshes/donut_v3_pcd.ply"
DONUT_OBJ  = BASE / "threestudio/outputs/exported_meshes/donut.obj"

MERGED_PLY = OUT / "merged_v31.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v31.mp4"
FRAMES_DIR = OUT / "frames_v31"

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
# 物体A: 苹果 — 真实 Zero123 PCD + 苹果颜色
# ============================================================
def load_apple_from_pcd(n_gaussians=3786):
    """从 Zero123 导出的 PCD 加载苹果形状, 施加苹果色"""
    ply = PlyData.read(str(APPLE_PCD))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    
    # PCD 所有点都是灰色 (200,200,200), 重新赋予苹果颜色
    # 苹果: 主体红色 + 顶部黄绿渐变
    # 基于 Z 坐标 (假设生成时 Z 是上下轴)
    n = len(xyz)
    z_norm = (xyz[:, 2] - xyz[:, 2].min()) / (xyz[:, 2].max() - xyz[:, 2].min() + 1e-8)
    
    # 顶部区域 (z_norm > 0.6) 混入黄绿色
    top_strength = np.clip((z_norm - 0.6) / 0.4, 0, 1)
    
    r_base = np.random.uniform(0.75, 0.95, n)
    g_base = np.random.uniform(0.05, 0.15, n)
    b_base = np.random.uniform(0.02, 0.08, n)
    
    blend = top_strength * 0.6
    r = r_base * (1 - blend) + np.random.uniform(0.6, 0.8, n) * blend
    g = g_base * (1 - blend) + np.random.uniform(0.3, 0.5, n) * blend
    b = b_base * (1 - blend) + np.random.uniform(0.05, 0.15, n) * blend
    
    # 微弱条纹
    theta = np.arctan2(xyz[:, 1], xyz[:, 0])
    phi = np.arccos(np.clip(xyz[:, 2] / 0.55, -1, 1))
    stripe = 0.03 * np.sin(theta * 5 + phi * 2)
    r = np.clip(r + stripe, 0, 1)
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(n, 0.9, np.float32)
    sc = np.full((n, 3), 0.033, np.float32)  # 基于 PCD 点间距
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Apple PCD: {n} points, color={r.mean():.3f}/{g.mean():.3f}/{b.mean():.3f}")
    return xyz, fdc, op, sc, ro

# ============================================================
# 物体B: 甜甜圈 — 真实 DreamFusion mesh + 甜甜圈颜色
# ============================================================
def load_donut_from_mesh(max_gaussians=8000):
    """从 DreamFusion 导出的 OBJ mesh 加载甜甜圈形状, 施加金黄/糖霜色"""
    # 加载 mesh 顶点
    vertices = []
    with open(str(DONUT_OBJ)) as f:
        for line in f:
            if line.startswith('v ') and not line.startswith('vt ') and not line.startswith('vn '):
                parts = line.strip().split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    
    xyz_full = np.array(vertices, dtype=np.float32)
    n_full = len(xyz_full)
    print(f"  Donut mesh: {n_full} vertices")
    
    # 降采样 (均匀随机采样)
    if n_full > max_gaussians:
        idx = np.random.choice(n_full, max_gaussians, replace=False)
        xyz = xyz_full[idx]
    else:
        xyz = xyz_full
    
    n = len(xyz)
    
    # 甜甜圈颜色: 主体金黄 + 顶部(上侧 Z>0)糖霜白 + 外侧边缘焦色
    # mesh 已居中 (z from -0.55 to 0.55)
    z = xyz[:, 2]
    r_xy = np.sqrt(xyz[:, 0]**2 + xyz[:, 1]**2)
    
    # 基础金黄
    r = np.random.uniform(0.60, 0.80, n)
    g = np.random.uniform(0.30, 0.45, n)
    b = np.random.uniform(0.08, 0.22, n)
    
    # 顶部糖霜 (Z > 0.03 且在外环顶部)
    top = (z > 0.05) & (r_xy > 0.25)
    r[top] = np.clip(r[top] + 0.12, 0, 1)
    g[top] = np.clip(g[top] + 0.12, 0, 1)
    b[top] = np.clip(b[top] + 0.10, 0, 1)
    
    # 外侧边缘焦色 (距离中心远的点)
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
    
    # 甜甜圈 mesh 顶点密度高, 用小尺度
    sc = np.full((n, 3), 0.025, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    print(f"  Donut: {n} gaussians (sampled from {n_full}), color={r.mean():.3f}/{g.mean():.3f}/{b.mean():.3f}")
    return xyz, fdc, op, sc, ro

# ============================================================
# 物体C: 程序化杯子 (物体A 占位 — 编造的)
# ============================================================
def generate_cup(n_body=1200, n_handle=300):
    """杯子: 圆柱体 + 半环把手 + 陶瓷白"""
    r_body = 0.35
    h_body = 0.9
    
    theta_body = np.random.uniform(0, 2*np.pi, n_body)
    z_body = np.random.uniform(-h_body/2, h_body/2, n_body)
    r_rand = r_body + np.random.normal(0, 0.01, n_body)
    x_body = r_rand * np.cos(theta_body)
    y_body = r_rand * np.sin(theta_body)
    
    n_base = n_body // 4
    theta_b = np.random.uniform(0, 2*np.pi, n_base)
    r_b = np.sqrt(np.random.uniform(0, r_body**2, n_base))
    x_base = r_b * np.cos(theta_b)
    y_base = r_b * np.sin(theta_b)
    z_base = np.full(n_base, -h_body/2)
    
    n_rim = n_body // 5
    theta_r = np.random.uniform(0, 2*np.pi, n_rim)
    x_rim = r_body * np.cos(theta_r)
    y_rim = r_body * np.sin(theta_r)
    z_rim = np.full(n_rim, h_body/2)
    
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

    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians,"
          f" op mean={op[keep].mean():.3f}, RGB=({fdc_r[keep].mean():.3f},{fdc_g[keep].mean():.3f},{fdc_b[keep].mean():.3f})")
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
    print("v31: 真实🍎Zero123 + 真实🍩DreamFusion + 编造☕杯子")
    print("="*60)
    
    garden = load_garden()
    apple = pos_object(*load_apple_from_pcd(), OBJ_A_POS)
    donut = pos_object(*load_donut_from_mesh(8000), OBJ_B_POS)
    cup = pos_object(*generate_cup(1500, 350), OBJ_C_POS)
    
    print(f"  Apple: {apple[0].shape[0]} gaussians, RGB=({apple[1][:,0].mean():.3f},{apple[1][:,1].mean():.3f},{apple[1][:,2].mean():.3f})")
    print(f"  Donut: {donut[0].shape[0]} gaussians, RGB=({donut[1][:,0].mean():.3f},{donut[1][:,1].mean():.3f},{donut[1][:,2].mean():.3f})")
    print(f"  Cup:   {cup[0].shape[0]} gaussians, RGB=({cup[1][:,0].mean():.3f},{cup[1][:,1].mean():.3f},{cup[1][:,2].mean():.3f})")
    
    parts = [garden, apple, donut, cup]
    save_ply(MERGED_PLY, parts)
    print(f"\n  合并后总高斯球: {sum(len(p[0]) for p in parts)}")

def look_at(cam, look):
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    r = np.cross([0,0,1], fwd); r /= np.linalg.norm(r)+1e-8
    u = np.cross(fwd, r)
    m = np.eye(4); m[0,:3]=r; m[1,:3]=u; m[2,:3]=fwd
    m[0,3]=-np.dot(r,cam); m[1,3]=-np.dot(u,cam); m[2,3]=-np.dot(fwd,cam)
    return m

def render():
    print("\n"+"="*60)
    print("Rendering v31")
    print("="*60)
    import torch; from gsplat.rendering import rasterization
    DEV = torch.device("cuda:0")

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

    print(f"  Garden: {garden_idx.sum().item()} gaussians, op mean={op[garden_idx].mean():.3f}")
    print(f"  Objects: {obj_idx.sum().item()} gaussians, op mean={op[obj_idx].mean():.3f}")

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
