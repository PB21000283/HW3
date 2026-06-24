#!/usr/bin/env python3
"""
v26: 使用真实训练模型 + v24亮度 + 正确地面摆放
物体A: COLMAP+3DGS 真实重建 (output_apple_fixed/final_model.ply) - 真实多视角
物体B: DreamFusion 文本→3D (threestudio cup PCD→高斯) - 文字生成
物体C: Zero123 单图→3D (threestudio apple PCD→高斯) - 单图生成
Garden: Mip-NeRF 360 3DGS v2 (20000高斯, 15000步)

修正:
- 物体放置在花园地面(Z≈-2.1), 平行于地面
- 相机环绕物体中心, 俯仰合理
- v24亮度参数 (opacity×4.5, 适度提亮)
"""
import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

# === 真实训练模型路径 ===
GARDEN_PLY    = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"
OBJ_A_PLY     = BASE / "output_apple_fixed/final_model.ply"
OBJ_B_PCD     = BASE / "threestudio/outputs/dreamfusion-cup-fast/a_ceramic_coffee_cup@20260622-074948/code/exported_meshes/donut_v3_pcd.ply"
OBJ_C_PCD     = BASE / "threestudio/outputs/zero123-apple-fast/apple_[64, 128]_fast@20260622-084047/code/exported_meshes/donut_v3_pcd.ply"

MERGED_PLY = OUT / "merged_v28.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v28.mp4"
FRAMES_DIR = OUT / "frames_v28"

W, H = 1280, 720
NF = 24 * 15  # 15秒

# === 场景布局 ===
GROUND_Z = -2.1  # 花园地面高度
# 三个物体沿X排列在地面上
OBJ_SPACING = 2.8
OBJ_Y = -1.0  # 物体Y坐标

OBJ_A_POS = np.array([-OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 左: 物体A
OBJ_B_POS = np.array([0.0,         OBJ_Y, GROUND_Z], np.float32)  # 中: 物体B  
OBJ_C_POS = np.array([+OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)  # 右: 物体C

LOOKAT = np.array([0.0, OBJ_Y, GROUND_Z + 0.5], np.float32)

def load_garden():
    """花园: v24亮度参数 (opacity×4.5 + 适度提亮)"""
    ply = PlyData.read(str(GARDEN_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)

    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0

    # v24参数
    BRIGHT_R, BRIGHT_G, BRIGHT_B = 1.6, 1.9, 1.4
    fdc_r = np.clip(r * BRIGHT_R, 0, 1)
    fdc_g = np.clip(g * BRIGHT_G, 0, 1)
    fdc_b = np.clip(b * BRIGHT_B, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    op = np.clip(op_raw * 4.2, 0, 1)  # 介于v24(4.5)和v27(3.5)之间

    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.0003)

    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians,"
          f" op mean={op[keep].mean():.3f}, RGB mean=({fdc_r[keep].mean():.3f},{fdc_g[keep].mean():.3f},{fdc_b[keep].mean():.3f})")
    return xyz[keep], fdc[keep], op[keep], sc[keep], ro[keep]

def load_object_a():
    """物体A: COLMAP+3DGS真实重建, 居中+缩放+增强"""
    ply = PlyData.read(str(OBJ_A_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)

    # 颜色: 增强红色通道(苹果)
    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0
    # 苹果提红, 压低蓝绿
    fdc_r = np.clip(r * 2.0 + 0.15, 0, 1)
    fdc_g = np.clip(g * 0.6, 0, 1)
    fdc_b = np.clip(b * 0.3, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    # 居中
    xyz_centered = xyz - xyz.mean(0)
    # 缩放到目标大小(直径~1.2)
    current_size = np.max(np.abs(xyz_centered))
    scale_factor = 1.2 / max(current_size, 1e-6)  # 增大到1.2
    xyz_scaled = xyz_centered * scale_factor
    # 移动到目标位置
    xyz_final = xyz_scaled + OBJ_A_POS[None]

    # 大幅提高opacity (原始median=0.034极低)
    op = np.clip(op_raw * 25.0, 0, 1)
    # 调整scale匹配缩放
    sc_scaled = sc * scale_factor

    sn = np.max(sc_scaled, -1)
    keep = (sn < 100) & (op > 0.0003)

    print(f"  Object A (COLMAP+3DGS apple): {keep.sum()}/{len(xyz)} gaussians,"
          f" op mean={op[keep].mean():.3f}, pos=({OBJ_A_POS[0]:.1f},{OBJ_A_POS[1]:.1f},{OBJ_A_POS[2]:.1f})")
    return xyz_final[keep], fdc[keep], op[keep], sc_scaled[keep], ro[keep]

def pcd_to_gaussian(pcd_path, target_pos, target_size=0.6, base_opacity=0.7, color_boost=None):
    """将threestudio点云转换为3D高斯格式"""
    ply = PlyData.read(str(pcd_path)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)

    # 颜色: uint8 -> float
    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0

    if color_boost:
        r = np.clip(r * color_boost[0], 0, 1)
        g = np.clip(g * color_boost[1], 0, 1)
        b = np.clip(b * color_boost[2], 0, 1)

    fdc = np.stack([r, g, b], -1).astype(np.float32)

    # alpha字段作为opacity基础
    try:
        alpha = np.array(v['alpha'], np.float32) / 255.0
    except:
        alpha = np.ones(len(xyz), np.float32) * 0.5
    op = np.clip(alpha * base_opacity / alpha.mean(), 0.001, 1.0).astype(np.float32)

    # 居中 → 缩放 → 移动到目标位置
    xyz_centered = xyz - xyz.mean(0)
    current_size = max(np.max(np.abs(xyz_centered)), 1e-6)
    scale_factor = target_size / current_size
    xyz_final = xyz_centered * scale_factor + target_pos[None]

    # 用最近邻距离估计scale
    N = len(xyz_final)
    if N > 50:
        subset = np.random.choice(N, min(N, 1000), replace=False)
        dists = np.linalg.norm(xyz_centered[subset, None] - xyz_centered[None, subset], axis=-1)
        dists[dists < 1e-6] = 1e6
        nn_dist = dists.min(axis=1).mean() * scale_factor * 3.0
    else:
        nn_dist = 0.05
    s_val = np.clip(nn_dist, 0.02, 0.3)

    sc = np.ones((N, 3), np.float32) * s_val
    ro = np.zeros((N, 4), np.float32)
    ro[:, 0] = 1.0  # identity quaternion

    print(f"  → {N} gaussians, size~{target_size:.1f}, pos=({target_pos[0]:.1f},{target_pos[1]:.1f},{target_pos[2]:.1f}),"
          f" RGB mean=({r.mean():.3f},{g.mean():.3f},{b.mean():.3f})")
    return xyz_final, fdc, op, sc, ro

def load_object_b():
    """物体B: DreamFusion 文本→3D (陶瓷杯)"""
    return pcd_to_gaussian(OBJ_B_PCD, OBJ_B_POS, target_size=1.2, base_opacity=0.8,
                           color_boost=(1.0, 1.0, 1.0))

def load_object_c():
    """物体C: Zero123 单图→3D (苹果)"""
    return pcd_to_gaussian(OBJ_C_PCD, OBJ_C_POS, target_size=1.2, base_opacity=0.8,
                           color_boost=(1.5, 0.6, 0.4))  # 增强红色，增大尺寸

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
    print("v26: 真实训练模型 + v24亮度 + 正确地面摆放")
    print("="*60)
    parts = [load_garden()]
    parts.append(load_object_a())
    parts.append(load_object_b())
    parts.append(load_object_c())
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
    print("Rendering v26 (real models + proper placement)")
    print("="*60)
    import torch; from gsplat.rendering import rasterization
    DEV = torch.device("cuda:0")

    ply = PlyData.read(str(MERGED_PLY)); v = ply['vertex']
    means = torch.tensor(np.stack([v['x'],v['y'],v['z']],-1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']],-1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'],v['scale_1'],v['scale_2']],-1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']],-1), dtype=torch.float32, device=DEV)

    # 距离法分离: 靠近任一物体中心 < 2.0 → object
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
        radius = 4.5 + 1.5*math.sin(math.pi*t)  # 稍大半径让背景更多
        height = 3.0 + 2.5*math.sin(2*math.pi*t*0.3)  # 更高的视角

        cx = LOOKAT[0] + radius*math.cos(angle)
        cy = LOOKAT[1] + radius*math.sin(angle)*0.35
        cz = LOOKAT[2] + height

        cam = np.array([cx, cy, cz], np.float32)
        vm = look_at(cam, LOOKAT)
        vm_t = torch.tensor(vm, dtype=torch.float32, device=DEV)

        # Pass 1: Garden
        rc_g, al_g, _ = rasterization(
            means=means[garden_idx], quats=qu[garden_idx],
            scales=sc[garden_idx], opacities=op[garden_idx],
            colors=fdc[garden_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        garden_img = rc_g[0].cpu().numpy()
        garden_mask = al_g[0, ..., 0].cpu().numpy()

        # Pass 2: Objects
        rc_o, al_o, _ = rasterization(
            means=means[obj_idx], quats=qu[obj_idx],
            scales=sc[obj_idx], opacities=op[obj_idx],
            colors=fdc[obj_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        obj_img = rc_o[0].cpu().numpy()
        obj_mask = al_o[0, ..., 0].cpu().numpy()

        # 合成
        bg_layer = BG_COLOR * (1 - garden_mask[..., None])
        garden_over_bg = garden_img + bg_layer
        composite = obj_img + garden_over_bg * (1 - obj_mask[..., None])

        # v24风格后处理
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
