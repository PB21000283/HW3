#!/usr/bin/env python3
"""
v30: 三个物体全部程序化生成清晰形状
- 物体A: 苹果 — 扁球体 + 苹果色 (红底带绿黄调)
- 物体B: 甜甜圈 — 真实torus环 + 金黄色
- 物体C: 杯子 — 圆柱体+把手 + 陶瓷白
- Garden: Mip-NeRF 360 v2 (20000高斯) — v24参数
"""
import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"
MERGED_PLY = OUT / "merged_v30.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v30.mp4"
FRAMES_DIR = OUT / "frames_v30"

W, H = 1280, 720
NF = 24 * 15

GROUND_Z = -2.1
OBJ_SPACING = 2.8
OBJ_Y = -1.0

OBJ_A_POS = np.array([-OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)
OBJ_B_POS = np.array([0.0,         OBJ_Y, GROUND_Z], np.float32)
OBJ_C_POS = np.array([+OBJ_SPACING, OBJ_Y, GROUND_Z], np.float32)

LOOKAT = np.array([0.0, OBJ_Y, GROUND_Z + 0.5], np.float32)

# ============================================================
# 物体A: 程序化苹果 (扁球体 + 苹果色)
# ============================================================
def generate_apple(n=2500):
    """苹果: 扁球体 + 表面凹凸 + 苹果红/绿/黄渐变"""
    # 扁球体 (slightly squashed Z)
    phi = np.random.uniform(0, np.pi, n)
    theta = np.random.uniform(0, 2*np.pi, n)
    rx, ry, rz = 0.55, 0.55, 0.48  # 略扁
    x = rx * np.sin(phi) * np.cos(theta)
    y = ry * np.sin(phi) * np.sin(theta)
    z = rz * np.cos(phi)
    
    # 顶部凹陷 (苹果特征)
    top_mask = z > 0.3
    z[top_mask] -= 0.06 * ((z[top_mask] - 0.3) / (rz - 0.3)) ** 2
    
    # 底部凹陷
    bot_mask = z < -0.3
    z[bot_mask] += 0.04 * ((z[bot_mask] + 0.3) / (rz - 0.3)) ** 2
    
    xyz = np.stack([x, y, z], -1).astype(np.float32)
    
    # 苹果颜色: 主体红色 + 顶部绿色/黄色渐变
    # 基于纬度: phi=0 是北极(顶部), phi=pi 是南极(底部)
    top_strength = np.clip(1.0 - phi / (np.pi * 0.4), 0, 1)  # 顶部区域
    
    r_base = np.random.uniform(0.75, 0.95, n)
    g_base = np.random.uniform(0.05, 0.15, n)
    b_base = np.random.uniform(0.02, 0.08, n)
    
    # 顶部混入黄绿色
    blend = top_strength * 0.5
    r = r_base * (1 - blend) + np.random.uniform(0.6, 0.8, n) * blend
    g = g_base * (1 - blend) + np.random.uniform(0.3, 0.5, n) * blend
    b = b_base * (1 - blend) + np.random.uniform(0.05, 0.15, n) * blend
    
    # 条纹效果 (微弱的垂直条纹)
    stripe = 0.03 * np.sin(theta * 5 + phi * 2)
    r = np.clip(r + stripe, 0, 1)
    g = np.clip(g + stripe * 0.3, 0, 1)
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(n, 0.9, np.float32)
    sc = np.full((n, 3), 0.05, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    return xyz, fdc, op, sc, ro

# ============================================================
# 物体B: 程序化甜甜圈 (torus)
# ============================================================
def generate_donut(n=3000):
    """甜甜圈: torus 环 (R=0.45, r=0.18) + 金黄色"""
    R, r_tube = 0.45, 0.18  # 主半径, 管半径
    
    u = np.random.uniform(0, 2*np.pi, n)  # 绕大圆
    v = np.random.uniform(0, 2*np.pi, n)  # 绕小管
    
    # Torus: x=(R + r*cos(v))*cos(u), y=(R + r*cos(v))*sin(u), z=r*sin(v)
    x = (R + r_tube * np.cos(v)) * np.cos(u)
    y = (R + r_tube * np.cos(v)) * np.sin(u)
    z = r_tube * np.sin(v)
    
    # 微调管截面为椭圆形 (更像真实甜甜圈)
    z *= 0.75  # 压扁Z
    
    xyz = np.stack([x, y, z], -1).astype(np.float32)
    
    # 金黄色: 主体金黄 + 糖霜白 + 烤焦深色变化
    r = np.random.uniform(0.65, 0.85, n)
    g = np.random.uniform(0.35, 0.50, n)
    b = np.random.uniform(0.10, 0.25, n)
    
    # 顶部 (z > 0) 更亮 (糖霜效果)
    top = z > 0.03
    r[top] = np.clip(r[top] + 0.10, 0, 1)
    g[top] = np.clip(g[top] + 0.10, 0, 1)
    b[top] = np.clip(b[top] + 0.08, 0, 1)
    
    # 外侧边缘稍深 (烤焦效果)
    outer = np.sqrt(x**2 + y**2) > R + r_tube * 0.5
    darken = 0.08
    r[outer] = np.clip(r[outer] - darken, 0, 1)
    g[outer] = np.clip(g[outer] - darken * 0.7, 0, 1)
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    op = np.full(n, 0.9, np.float32)
    sc = np.full((n, 3), 0.04, np.float32)
    ro = np.zeros((n, 4), np.float32)
    ro[:, 0] = 1.0
    
    return xyz, fdc, op, sc, ro

# ============================================================
# 物体C: 程序化杯子 (圆柱体 + 把手)
# ============================================================
def generate_cup(n_body=1200, n_handle=300):
    """杯子: 圆柱体 + 半环把手 + 陶瓷白"""
    r_body = 0.35
    h_body = 0.9
    
    # 杯身圆柱
    theta_body = np.random.uniform(0, 2*np.pi, n_body)
    z_body = np.random.uniform(-h_body/2, h_body/2, n_body)
    r_rand = r_body + np.random.normal(0, 0.01, n_body)
    x_body = r_rand * np.cos(theta_body)
    y_body = r_rand * np.sin(theta_body)
    
    # 杯底圆盘
    n_base = n_body // 4
    theta_b = np.random.uniform(0, 2*np.pi, n_base)
    r_b = np.sqrt(np.random.uniform(0, r_body**2, n_base))
    x_base = r_b * np.cos(theta_b)
    y_base = r_b * np.sin(theta_b)
    z_base = np.full(n_base, -h_body/2)
    
    # 杯口环 (上沿加厚)
    n_rim = n_body // 5
    theta_r = np.random.uniform(0, 2*np.pi, n_rim)
    x_rim = r_body * np.cos(theta_r)
    y_rim = r_body * np.sin(theta_r)
    z_rim = np.full(n_rim, h_body/2)
    
    # 把手: 半环 torus (R_major=r_body, R_minor=0.07)
    R_h = r_body + 0.06
    r_h = 0.07
    phi_h = np.random.uniform(np.pi * 0.15, np.pi * 0.85, n_handle)
    psi_h = np.random.uniform(0, 2*np.pi, n_handle)
    
    handle_x = (R_h + r_h * np.cos(psi_h)) * np.cos(phi_h)
    handle_y = (R_h + r_h * np.cos(psi_h)) * np.sin(phi_h)
    handle_z = r_h * np.sin(psi_h)
    # 移到右侧
    handle_x += 0.05
    
    xyz = np.column_stack([
        np.concatenate([x_body, x_base, x_rim, handle_x]),
        np.concatenate([y_body, y_base, y_rim, handle_y]),
        np.concatenate([z_body, z_base, z_rim, handle_z])
    ]).astype(np.float32)
    
    N = len(xyz)
    # 陶瓷白带微蓝调
    r = np.random.uniform(0.88, 0.95, N)
    g = np.random.uniform(0.86, 0.93, N)
    b = np.random.uniform(0.82, 0.90, N)
    
    # 把手稍深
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
    print("v30: 三物体程序化 — 苹果\U0001f34e + 甜甜圈\U0001f369 + 杯子☕")
    print("="*60)
    
    garden = load_garden()
    apple = pos_object(*generate_apple(2500), OBJ_A_POS)
    donut = pos_object(*generate_donut(3500), OBJ_B_POS)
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
    print("Rendering v30")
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
            print(f"  {i+1}/{NF} \u03b8={math.degrees(angle)%360:.0f}\u00b0 elev={elev:.0f}\u00b0 "
                  f"garden_\u03b1={al_g[0].mean():.3f} obj_\u03b1={al_o[0].mean():.3f}")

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
