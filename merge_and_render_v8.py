#!/usr/bin/env python3
"""
3DGS 场景融合 + 渲染 v8: 修正物体位置（放在garden密集区域Z=-1）+ 近距离摄像机
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
MERGED_PLY  = OUT / "merged_v8.ply"
VIDEO_OUT   = OUT / "roaming_3dgs_v8.mp4"
FRAMES_DIR  = OUT / "frames_v8"

WIDTH, HEIGHT = 1280, 720
FPS = 24
DURATION = 12
NUM_FRAMES = DURATION * FPS
GARDEN_SIGMOID_TEMP = 3.0

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

# ============================================================
# 合成物体
# ============================================================

def make_apple(n_points=2000, radius=0.15):
    """红色苹果 - 球体 + 凹陷"""
    phi = np.random.uniform(0, np.pi, n_points)
    theta = np.random.uniform(0, 2*np.pi, n_points)
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi) * 0.85  # 略扁
    
    # 顶部凹陷
    top_zone = z > radius * 0.4
    z[top_zone] -= 0.02
    
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    
    # 红色
    base_r = np.random.uniform(0.78, 0.95, n_points)
    base_g = np.random.uniform(0.04, 0.18, n_points)
    base_b = np.random.uniform(0.01, 0.08, n_points)
    fdc = np.stack([base_r, base_g, base_b], axis=-1)
    
    top = z > 0.02
    fdc[top] = np.minimum(fdc[top] * 1.25, 1.0)
    
    opacity = np.full(n_points, 0.95, dtype=np.float32)
    scale = np.full((n_points, 3), 0.012, dtype=np.float32)
    rot = np.zeros((n_points, 4), dtype=np.float32)
    rot[:, 0] = 1.0
    return xyz, fdc, opacity, scale, rot

def make_donut(n_points=3000, outer_r=0.18, inner_r=0.07):
    """金色甜甜圈环面"""
    phi = np.random.uniform(0, 2*np.pi, n_points)
    theta = np.random.uniform(0, 2*np.pi, n_points)
    tube_r = (outer_r - inner_r) / 2
    ring_r = (outer_r + inner_r) / 2
    x = (ring_r + tube_r * np.cos(phi)) * np.cos(theta)
    y = (ring_r + tube_r * np.cos(phi)) * np.sin(theta)
    z = tube_r * np.sin(phi)
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    
    base_r = np.random.uniform(0.58, 0.78, n_points)
    base_g = np.random.uniform(0.32, 0.48, n_points)
    base_b = np.random.uniform(0.10, 0.22, n_points)
    
    top = z > tube_r * 0.2
    base_r[top] = np.clip(base_r[top] + 0.15, 0, 1)
    base_g[top] = np.clip(base_g[top] + 0.15, 0, 1)
    
    fdc = np.stack([base_r, base_g, base_b], axis=-1).astype(np.float32)
    opacity = np.full(n_points, 0.92, dtype=np.float32)
    scale = np.full((n_points, 3), 0.01, dtype=np.float32)
    rot = np.zeros((n_points, 4), dtype=np.float32)
    rot[:, 0] = 1.0
    return xyz, fdc, opacity, scale, rot

def make_cup(n_points=2500, height=0.22, radius=0.10):
    """白色陶瓷杯"""
    n_body = int(n_points * 0.55)
    n_bottom = int(n_points * 0.12)
    n_top_rim = int(n_points * 0.12)
    n_handle = n_points - n_body - n_bottom - n_top_rim
    
    theta = np.random.uniform(0, 2*np.pi, n_body)
    body_z = np.random.uniform(0, height, n_body)
    on_surface = np.random.choice([True, False], n_body, p=[0.7, 0.3])
    r = np.where(on_surface, radius, np.random.uniform(0, radius * 0.7, n_body))
    body_x = r * np.cos(theta); body_y = r * np.sin(theta)
    
    theta_b = np.random.uniform(0, 2*np.pi, n_bottom)
    r_b = np.random.uniform(0, radius * 0.9, n_bottom)
    btm_x = r_b * np.cos(theta_b); btm_y = r_b * np.sin(theta_b)
    btm_z = np.full(n_bottom, 0.0)
    
    theta_t = np.random.uniform(0, 2*np.pi, n_top_rim)
    r_t = np.random.uniform(radius * 0.9, radius * 1.02, n_top_rim)
    rim_x = r_t * np.cos(theta_t); rim_y = r_t * np.sin(theta_t)
    rim_z = np.full(n_top_rim, height)
    
    theta_h = np.random.uniform(-np.pi/2, np.pi/2, n_handle)
    handle_x = radius * 1.4 * np.cos(theta_h) + radius * 0.9
    handle_y = np.zeros(n_handle)
    handle_z = np.random.uniform(height * 0.3, height * 0.7, n_handle)
    
    xyz = np.stack([
        np.concatenate([body_x, btm_x, rim_x, handle_x]),
        np.concatenate([body_y, btm_y, rim_y, handle_y]),
        np.concatenate([body_z, btm_z, rim_z, handle_z])
    ], axis=-1).astype(np.float32)
    xyz -= xyz.mean(axis=0)
    
    base_r = np.random.uniform(0.88, 0.98, n_points)
    base_g = np.random.uniform(0.83, 0.93, n_points)
    base_b = np.random.uniform(0.75, 0.88, n_points)
    fdc = np.stack([base_r, base_g, base_b], axis=-1).astype(np.float32)
    
    opacity = np.full(n_points, 0.95, dtype=np.float32)
    scale = np.full((n_points, 3), 0.008, dtype=np.float32)
    rot = np.zeros((n_points, 4), dtype=np.float32)
    rot[:, 0] = 1.0
    return xyz, fdc, opacity, scale, rot


# ============================================================
# Garden
# ============================================================

def load_garden_ply(path):
    ply = PlyData.read(str(path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    fdc_raw = np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1).astype(np.float32)
    opacity = np.array(v['opacity'], dtype=np.float32)
    scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1).astype(np.float32)
    rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1).astype(np.float32)
    
    fdc_final = sigmoid(fdc_raw * GARDEN_SIGMOID_TEMP)
    scale_norm = np.linalg.norm(scale, axis=-1)
    keep = scale_norm < 50
    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians kept")
    return xyz[keep], fdc_final[keep], opacity[keep], scale[keep], rot[keep]


def save_merged_ply(path, parts):
    all_xyz = np.concatenate([p[0] for p in parts], axis=0)
    all_fdc = np.concatenate([p[1] for p in parts], axis=0)
    all_op = np.concatenate([p[2] for p in parts], axis=0)
    all_sc = np.concatenate([p[3] for p in parts], axis=0)
    all_ro = np.concatenate([p[4] for p in parts], axis=0)
    
    total = len(all_xyz)
    dtype = [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
    ]
    data = np.empty(total, dtype=dtype)
    data['x'] = all_xyz[:, 0]; data['y'] = all_xyz[:, 1]; data['z'] = all_xyz[:, 2]
    data['f_dc_0'] = np.clip(all_fdc[:, 0], 0, 1)
    data['f_dc_1'] = np.clip(all_fdc[:, 1], 0, 1)
    data['f_dc_2'] = np.clip(all_fdc[:, 2], 0, 1)
    data['opacity'] = all_op
    data['scale_0'] = all_sc[:, 0]; data['scale_1'] = all_sc[:, 1]; data['scale_2'] = all_sc[:, 2]
    data['rot_0'] = all_ro[:, 0]; data['rot_1'] = all_ro[:, 1]
    data['rot_2'] = all_ro[:, 2]; data['rot_3'] = all_ro[:, 3]
    
    el = PlyElement.describe(data, 'vertex')
    PlyData([el]).write(str(path))
    print(f"\nSaved: {path} ({total} Gaussians, {os.path.getsize(str(path))/1024:.0f} KB)")


def merge_scene():
    print("=" * 70)
    print("Merging Scene v8 — objects at garden dense area Z=-1")
    print("=" * 70)
    
    parts = []
    
    # Garden: dense area is at Z[-5, 5], Y[0, 5], X around 0-10
    print("\n[Garden]")
    parts.append(load_garden_ply(GARDEN_PLY))
    
    # Object center: Z=-1 (ground level), Y=2, X=0
    # This is in the dense garden area
    CENTER = np.array([0.0, 2.0, -1.0], dtype=np.float32)
    
    # Apple (A) - 红色, 左
    print("\n[Apple]")
    axyz, afdc, aop, asc, aro = make_apple(2000, 0.15)
    axyz += CENTER + np.array([-1.5, 0.0, 0.0])
    parts.append((axyz, afdc, aop, asc, aro))
    print(f"  At ({axyz[:,0].mean():.1f}, {axyz[:,1].mean():.1f}, {axyz[:,2].mean():.1f})")
    
    # Donut (B) - 金色, 右
    print("\n[Donut]")
    dxyz, dfdc, dop, dsc, dro = make_donut(3000, 0.18, 0.07)
    dxyz += CENTER + np.array([1.5, 0.0, 0.0])
    parts.append((dxyz, dfdc, dop, dsc, dro))
    print(f"  At ({dxyz[:,0].mean():.1f}, {dxyz[:,1].mean():.1f}, {dxyz[:,2].mean():.1f})")
    
    # Cup (C) - 白色, 中间
    print("\n[Cup]")
    cxyz, cfdc, cop, csc, cro = make_cup(2500, 0.22, 0.10)
    cxyz += CENTER + np.array([0.0, 0.0, 0.0])
    parts.append((cxyz, cfdc, cop, csc, cro))
    print(f"  At ({cxyz[:,0].mean():.1f}, {cxyz[:,1].mean():.1f}, {cxyz[:,2].mean():.1f})")
    
    save_merged_ply(MERGED_PLY, parts)


def look_at_matrix(cam_center, lookat):
    forward = lookat - cam_center
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0, 0, 1], dtype=np.float32)
    right = np.cross(world_up, forward)
    right = right / (np.linalg.norm(right) + 1e-8)
    up = np.cross(forward, right)
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[0,:3]=right; viewmat[1,:3]=up; viewmat[2,:3]=forward
    viewmat[0,3]=-np.dot(right,cam_center); viewmat[1,3]=-np.dot(up,cam_center); viewmat[2,3]=-np.dot(forward,cam_center)
    return viewmat


def render_flythrough():
    print("\n" + "=" * 70)
    print("Rendering Flythrough v8")
    print("=" * 70)
    
    import torch
    from gsplat.rendering import rasterization
    
    DEVICE = torch.device("cuda:0")
    
    ply = PlyData.read(str(MERGED_PLY))
    v = ply['vertex']
    n = len(v['x'])
    
    means3D = torch.tensor(np.stack([v['x'], v['y'], v['z']], axis=-1), dtype=torch.float32, device=DEVICE)
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1), dtype=torch.float32, device=DEVICE)
    opacities = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    scales = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1), dtype=torch.float32, device=DEVICE)
    quats = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1), dtype=torch.float32, device=DEVICE)
    
    colors = fdc.clamp(1e-6, 1)  # 不用gamma，直出
    
    print(f"  Gaussians: {n}")
    
    fov_deg = 60.0
    focal = 0.5 * HEIGHT / math.tan(math.radians(fov_deg)/2)
    K = torch.tensor([[focal,0,WIDTH/2],[0,focal,HEIGHT/2],[0,0,1]], dtype=torch.float32, device=DEVICE)
    
    # 注视三个物体中间
    LOOKAT = np.array([0.0, 2.0, -1.0], dtype=np.float32)
    
    FRAMES_DIR.mkdir(exist_ok=True)
    
    for i in range(NUM_FRAMES):
        t = i / NUM_FRAMES
        
        # 近距离环绕，保持摄像机在场景内
        angle = 2 * math.pi * t * 1.2
        radius = 3.0 + 1.0 * math.sin(math.pi * t * 0.5)  # 2-4m
        height = 1.5 + 1.0 * math.sin(2 * math.pi * t * 0.25)  # 0.5-2.5m above lookat
        
        cam_x = LOOKAT[0] + radius * math.cos(angle)
        cam_y = LOOKAT[1] + radius * math.sin(angle) * 0.7
        cam_z = LOOKAT[2] + height
        
        cam_center = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        viewmat = look_at_matrix(cam_center, LOOKAT)
        viewmat_t = torch.tensor(viewmat, dtype=torch.float32, device=DEVICE)
        
        render_colors, alphas, _ = rasterization(
            means=means3D, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=viewmat_t[None], Ks=K[None],
            width=WIDTH, height=HEIGHT,
            packed=False, sh_degree=None,
        )
        
        img = render_colors[0].cpu().numpy()
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)
        img = img[:, :, ::-1]
        
        frame_path = str(FRAMES_DIR / f"frame_{i:04d}.png")
        import cv2
        cv2.imwrite(frame_path, img)
        
        if i % 24 == 0:
            a = alphas[0].mean().item()
            r = render_colors[0].mean().item()
            print(f"  {i+1}/{NUM_FRAMES} θ={math.degrees(angle)%360:.0f}° α={a:.3f} rgb={r:.3f} "
                  f"cam=({cam_x:.1f},{cam_y:.1f},{cam_z:.1f})")
    
    # 视频
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(VIDEO_OUT), fourcc, FPS, (WIDTH, HEIGHT))
    for i in range(NUM_FRAMES):
        frame = cv2.imread(str(FRAMES_DIR / f"frame_{i:04d}.png"))
        if frame is not None:
            writer.write(frame)
    writer.release()
    
    size_mb = VIDEO_OUT.stat().st_size / 1024 / 1024
    print(f"\n  Video saved: {VIDEO_OUT} ({size_mb:.1f} MB)")
    return True


if __name__ == "__main__":
    merge_scene()
    render_flythrough()
    print("\nDone!")
