#!/usr/bin/env python3
"""
v29: 修复三个物体模型——B/C不再共用同一个donut PCD
- 物体A: COLMAP+3DGS 苹果 (output_apple_fixed/final_model.ply) — 自然苹果色
- 物体B: DreamFusion 甜甜圈 (donut_v3_pcd.ply) — 金黄色
- 物体C: 合成杯形点云 (程序生成圆柱+把手) — 陶瓷白色
- Garden: Mip-NeRF 360 v2 (20000高斯) — v24参数 (opacity×4.5)
"""
import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

# === 模型路径 ===
GARDEN_PLY    = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"
OBJ_A_PLY     = BASE / "output_apple_fixed/final_model.ply"
OBJ_B_PCD     = BASE / "threestudio/exported_meshes/donut_v3_pcd.ply"
# 物体C: 合成杯形(PCD不存在, 程序生成)

MERGED_PLY = OUT / "merged_v29.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v29.mp4"
FRAMES_DIR = OUT / "frames_v29"

W, H = 1280, 720
NF = 24 * 15

# === 场景布局 ===
GROUND_Z = -2.1
OBJ_SPACING = 2.8
OBJ_Y = -1.0

OBJ_A_POS = np.array([-OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)
OBJ_B_POS = np.array([0.0,         OBJ_Y, GROUND_Z], np.float32)
OBJ_C_POS = np.array([+OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)

LOOKAT = np.array([0.0, OBJ_Y, GROUND_Z + 0.5], np.float32)

# ============================================================
# 物体C: 合成杯形点云 (圆柱体 + 把手环)
# ============================================================
def generate_cup_pcd(n_body=800, n_handle=200):
    """生成杯形点云: 圆柱体身体 + torus把手"""
    # 杯身: 圆柱体 (r=0.35, h=0.9)
    r_body = 0.35
    h_body = 0.9
    theta = np.random.uniform(0, 2*np.pi, n_body)
    z = np.random.uniform(-h_body/2, h_body/2, n_body)
    # 稍微随机化半径让表面有纹理
    r = r_body + np.random.normal(0, 0.02, n_body)
    x_body = r * np.cos(theta)
    y_body = r * np.sin(theta)
    z_body = z
    
    # 杯底 (圆盘)
    n_base = n_body // 4
    theta_b = np.random.uniform(0, 2*np.pi, n_base)
    r_b = np.sqrt(np.random.uniform(0, r_body**2, n_base))
    x_base = r_b * np.cos(theta_b)
    y_base = r_b * np.sin(theta_b)
    z_base = np.full(n_base, -h_body/2)
    
    # 把手: 半个torus (r_major=0.35, r_minor=0.08)
    r_major = 0.35
    r_minor = 0.08
    phi_h = np.random.uniform(np.pi*0.2, np.pi*0.8, n_handle)  # 半个环
    psi_h = np.random.uniform(0, 2*np.pi, n_handle)
    # torus: x=(R+r*cos(psi))*cos(phi), y=(R+r*cos(psi))*sin(phi), z=r*sin(psi)
    # 把手在侧面: 移到杯子右侧
    handle_x = (r_major + r_minor * np.cos(psi_h)) * np.cos(phi_h)
    handle_y = (r_major + r_minor * np.cos(psi_h)) * np.sin(phi_h)
    handle_z = r_minor * np.sin(psi_h)
    
    # 把手偏移到杯壁外侧
    handle_x += r_body + 0.05
    
    # 合并
    xyz = np.column_stack([
        np.concatenate([x_body, x_base, handle_x]),
        np.concatenate([y_body, y_base, handle_y]),
        np.concatenate([z_body, z_base, handle_z])
    ]).astype(np.float32)
    
    # 颜色: 陶瓷白 + 微蓝调
    N = len(xyz)
    slight_variation = np.random.normal(0, 0.04, (N, 3))
    rgb = np.clip(np.array([0.92, 0.90, 0.85]) + slight_variation, 0, 1).astype(np.float32)
    
    # 把手稍微深一点
    handle_mask = np.zeros(N, dtype=bool)
    handle_mask[n_body + n_base:] = True
    rgb[handle_mask] = np.clip(rgb[handle_mask] * 0.85, 0, 1)
    
    return xyz, rgb

def load_garden():
    """花园: v24参数"""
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

def load_object_a():
    """物体A: COLMAP+3DGS苹果 — 自然红色 (不过度增强)"""
    ply = PlyData.read(str(OBJ_A_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)

    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0

    # 自然苹果色: 暖红+绿底
    fdc_r = np.clip(r * 1.15 + 0.08, 0, 1)
    fdc_g = np.clip(g * 0.85 + 0.05, 0, 1)
    fdc_b = np.clip(b * 0.55 + 0.03, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    xyz_centered = xyz - xyz.mean(0)
    current_size = np.max(np.abs(xyz_centered))
    scale_factor = 1.2 / max(current_size, 1e-6)
    xyz_final = xyz_centered * scale_factor + OBJ_A_POS[None]

    op = np.clip(op_raw * 25.0, 0, 1)
    sc_scaled = sc * scale_factor

    sn = np.max(sc_scaled, -1)
    keep = (sn < 100) & (op > 0.0003)

    print(f"  Object A (Apple): {keep.sum()}/{len(xyz)} gaussians,"
          f" op mean={op[keep].mean():.3f}, RGB=({fdc_r[keep].mean():.3f},{fdc_g[keep].mean():.3f},{fdc_b[keep].mean():.3f})")
    return xyz_final[keep], fdc[keep], op[keep], sc_scaled[keep], ro[keep]

def load_object_b():
    """物体B: DreamFusion甜甜圈 — 金黄色"""
    ply = PlyData.read(str(OBJ_B_PCD)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)

    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0
    
    # 金黄色甜甜圈
    fdc_r = np.clip(r * 0.95 + 0.12, 0, 1)
    fdc_g = np.clip(g * 0.50 + 0.10, 0, 1)
    fdc_b = np.clip(b * 0.25 + 0.03, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    try:
        alpha = np.array(v['alpha'], np.float32) / 255.0
    except:
        alpha = np.ones(len(xyz), np.float32) * 0.5
    op = np.clip(alpha * 0.8 / alpha.mean(), 0.001, 1.0).astype(np.float32)

    xyz_centered = xyz - xyz.mean(0)
    current_size = max(np.max(np.abs(xyz_centered)), 1e-6)
    scale_factor = 1.2 / current_size
    xyz_final = xyz_centered * scale_factor + OBJ_B_POS[None]

    N = len(xyz_final)
    subset = np.random.choice(N, min(N, 1000), replace=False)
    dists = np.linalg.norm(xyz_centered[subset, None] - xyz_centered[None, subset], axis=-1)
    dists[dists < 1e-6] = 1e6
    nn_dist = dists.min(axis=1).mean() * scale_factor * 3.0
    s_val = np.clip(nn_dist, 0.02, 0.3)
    sc = np.ones((N, 3), np.float32) * s_val
    ro = np.zeros((N, 4), np.float32)
    ro[:, 0] = 1.0

    print(f"  Object B (Donut/金): {N} gaussians, RGB=({fdc_r.mean():.3f},{fdc_g.mean():.3f},{fdc_b.mean():.3f})")
    return xyz_final, fdc, op, sc, ro

def load_object_c():
    """物体C: 合成杯形 — 陶瓷白"""
    xyz, rgb = generate_cup_pcd(1200, 300)
    
    fdc = rgb.astype(np.float32)
    
    # 居中 + 缩放
    xyz_centered = xyz - xyz.mean(0)
    current_size = max(np.max(np.abs(xyz_centered)), 1e-6)
    scale_factor = 1.1 / current_size
    xyz_final = xyz_centered * scale_factor + OBJ_C_POS[None]

    N = len(xyz_final)
    op = np.full(N, 0.85, np.float32)
    
    # 基于密度的scale
    nn_dist = 0.04 * scale_factor
    s_val = np.clip(nn_dist, 0.01, 0.2)
    sc = np.ones((N, 3), np.float32) * s_val
    ro = np.zeros((N, 4), np.float32)
    ro[:, 0] = 1.0

    print(f"  Object C (Cup/合成): {N} gaussians, RGB=({fdc[:,0].mean():.3f},{fdc[:,1].mean():.3f},{fdc[:,2].mean():.3f})")
    return xyz_final, fdc, op, sc, ro

def save_ply(path, parts):
    ax = np.concatenate([p[0] for p in parts], 0)
    af = np.concatenate([p[1] for p in parts], 0)
    ao = np.concatenate([p[2] for p in parts], 0)
    as_ = np.concatenate([p[3] for p in parts], 0)
    ar = np.concatenate([p[4] for p in parts], 0)
    dt = np.empty(len(ax), [('x','f4'),('y','f4'),('z','f4'),('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),
        ('opacity','f4'),('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4')])
    dt['x']=ax[:,0]; dt['y']=ax[:,1]; dt['z']=ax[:,2]
    dt['f_dc_0']=af[:,0]; dt['f_dc_1']=af[:,1]; dt['f_dc_2']=af[:,2]
    dt['opacity']=ao; dt['scale_0']=as_[:,0]; dt['scale_1']=as_[:,1]; dt['scale_2']=as_[:,2]
    dt['rot_0']=ar[:,0]; dt['rot_1']=ar[:,1]; dt['rot_2']=ar[:,2]; dt['rot_3']=ar[:,3]
    PlyData([PlyElement.describe(dt,'vertex')]).write(str(path))

def merge():
    print("="*60)
    print("v29: 三物体模型修复 (A苹果自然/B金黄甜甜圈/C合成白杯)")
    print("="*60)
    parts = [load_garden(), load_object_a(), load_object_b(), load_object_c()]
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
    print("Rendering v29")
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
