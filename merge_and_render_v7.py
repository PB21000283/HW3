#!/usr/bin/env python3
"""
3DGS 场景融合 + 渲染 v7: 合成物体 + 近距离摄像机
- 用合成点云生成三个鲜明物体
- 近距离(3-4m)摄像机确保物体清晰可见
- 高对比度garden渲染
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
MERGED_PLY  = OUT / "merged_v7.ply"
VIDEO_OUT   = OUT / "roaming_3dgs_v7.mp4"
FRAMES_DIR  = OUT / "frames_v7"

WIDTH, HEIGHT = 1280, 720
FPS = 24
DURATION = 12
NUM_FRAMES = DURATION * FPS
GARDEN_SIGMOID_TEMP = 3.0  # 提高对比度

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

# ============================================================
# 合成物体生成
# ============================================================

def make_apple(n_points=2000, radius=0.15):
    """红色苹果球体"""
    # 球体上的点
    phi = np.random.uniform(0, np.pi, n_points)
    theta = np.random.uniform(0, 2*np.pi, n_points)
    
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)  # 从-1到1
    
    # 稍微压扁一点 (苹果形状)
    z = z * 0.85
    
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    
    # 苹果红色带一些变化
    base_r = np.random.uniform(0.75, 0.95, n_points)
    base_g = np.random.uniform(0.05, 0.20, n_points)
    base_b = np.random.uniform(0.02, 0.10, n_points)
    fdc = np.stack([base_r, base_g, base_b], axis=-1).astype(np.float32)
    
    # 顶部（Z>0）更亮（高光）
    top = z > 0
    fdc[top] = np.minimum(fdc[top] * 1.3, 1.0)
    
    opacity = np.full(n_points, 0.95, dtype=np.float32)
    scale = np.full((n_points, 3), 0.012, dtype=np.float32)
    rot = np.zeros((n_points, 4), dtype=np.float32)
    rot[:, 0] = 1.0
    
    return xyz, fdc, opacity, scale, rot

def make_donut(n_points=3000, outer_r=0.18, inner_r=0.07):
    """金色甜甜圈（环面）"""
    # 环面参数: (R + r*cos(phi)) * cos(theta) 等
    n = n_points
    phi = np.random.uniform(0, 2*np.pi, n)
    theta = np.random.uniform(0, 2*np.pi, n)
    
    tube_r = (outer_r - inner_r) / 2  # 管半径
    ring_r = (outer_r + inner_r) / 2   # 环半径
    
    x = (ring_r + tube_r * np.cos(phi)) * np.cos(theta)
    y = (ring_r + tube_r * np.cos(phi)) * np.sin(theta)
    z = tube_r * np.sin(phi)
    
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    
    # 金色/棕色甜甜圈
    base_r = np.random.uniform(0.55, 0.75, n)
    base_g = np.random.uniform(0.30, 0.45, n)
    base_b = np.random.uniform(0.10, 0.22, n)
    
    # 顶部的点更亮（糖霜效果）
    top = z > tube_r * 0.2
    base_r[top] = np.clip(base_r[top] + 0.15, 0, 1)
    base_g[top] = np.clip(base_g[top] + 0.15, 0, 1)
    
    fdc = np.stack([base_r, base_g, base_b], axis=-1).astype(np.float32)
    
    opacity = np.full(n, 0.92, dtype=np.float32)
    scale = np.full((n, 3), 0.01, dtype=np.float32)
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = 1.0
    
    return xyz, fdc, opacity, scale, rot

def make_cup(n_points=2500, height=0.22, radius=0.10):
    """白色陶瓷杯子（圆柱体+把手）"""
    n_body = int(n_points * 0.6)
    n_bottom = int(n_points * 0.15)
    n_top_rim = int(n_points * 0.15)
    n_handle = n_points - n_body - n_bottom - n_top_rim
    
    # 杯身（圆柱体）
    theta = np.random.uniform(0, 2*np.pi, n_body)
    body_z = np.random.uniform(0, height, n_body)
    # 表面和内部都有点
    r_on_surface = np.random.choice([True, False], n_body, p=[0.7, 0.3])
    r = np.where(r_on_surface, radius, np.random.uniform(0, radius * 0.7, n_body))
    body_x = r * np.cos(theta)
    body_y = r * np.sin(theta)
    
    # 杯底
    theta_b = np.random.uniform(0, 2*np.pi, n_bottom)
    r_b = np.random.uniform(0, radius * 0.95, n_bottom)
    btm_x = r_b * np.cos(theta_b)
    btm_y = r_b * np.sin(theta_b)
    btm_z = np.random.uniform(0, 0.01, n_bottom)
    
    # 杯口边缘
    theta_t = np.random.uniform(0, 2*np.pi, n_top_rim)
    r_t = np.random.uniform(radius * 0.9, radius * 1.02, n_top_rim)
    rim_x = r_t * np.cos(theta_t)
    rim_y = r_t * np.sin(theta_t)
    rim_z = np.random.uniform(height - 0.01, height, n_top_rim)
    
    # 把手（简化：一个小环在杯子右侧）
    theta_h = np.random.uniform(-np.pi/2, np.pi/2, n_handle)
    handle_r = radius * 1.4
    handle_x = handle_r * np.cos(theta_h) + radius * 0.9
    handle_y = np.zeros(n_handle)
    handle_z = np.random.uniform(height * 0.3, height * 0.7, n_handle)
    
    x = np.concatenate([body_x, btm_x, rim_x, handle_x])
    y = np.concatenate([body_y, btm_y, rim_y, handle_y])
    z = np.concatenate([body_z, btm_z, rim_z, handle_z])
    
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    # 居中
    xyz = xyz - xyz.mean(axis=0)
    
    # 白色陶瓷：非常浅的米白色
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
# Garden 加载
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
    
    # 过滤太大的高斯球
    scale_norm = np.linalg.norm(scale, axis=-1)
    keep = scale_norm < 50
    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians kept (removed {(~keep).sum()} huge)")
    
    return xyz[keep], fdc_final[keep], opacity[keep], scale[keep], rot[keep]


def save_merged_ply(path, all_parts):
    """保存合并的PLY，每部分用不同颜色标签（可选）"""
    all_xyz = np.concatenate([p[0] for p in all_parts], axis=0)
    all_fdc = np.concatenate([p[1] for p in all_parts], axis=0)
    all_op = np.concatenate([p[2] for p in all_parts], axis=0)
    all_sc = np.concatenate([p[3] for p in all_parts], axis=0)
    all_ro = np.concatenate([p[4] for p in all_parts], axis=0)
    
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
    print("Merging Scene v7 — 合成三物体 + garden背景")
    print("=" * 70)
    
    parts = []
    
    # 1. Garden background
    print("\n[Garden]")
    parts.append(load_garden_ply(GARDEN_PLY))
    
    # 2. Apple (A) — 红色，放在左边
    print("\n[Object A: Apple]")
    axyz, afdc, aop, asc, aro = make_apple(n_points=2000, radius=0.15)
    # 放到garden场景中的地面附近
    offset = np.array([-1.5, -0.5, -15.5], dtype=np.float32)
    axyz += offset
    parts.append((axyz, afdc, aop, asc, aro))
    print(f"  Positioned at {offset}, Z range: [{axyz[:,2].min():.2f}, {axyz[:,2].max():.2f}]")
    
    # 3. Donut (B) — 金色，放在右边
    print("\n[Object B: Donut]")
    dxyz, dfdc, dop, dsc, dro = make_donut(n_points=3000, outer_r=0.18, inner_r=0.07)
    offset = np.array([1.5, -0.5, -15.5], dtype=np.float32)
    dxyz += offset
    parts.append((dxyz, dfdc, dop, dsc, dro))
    print(f"  Positioned at {offset}")
    
    # 4. Cup (C) — 白色，放在中间前面
    print("\n[Object C: Cup]")
    cxyz, cfdc, cop, csc, cro = make_cup(n_points=2500, height=0.22, radius=0.10)
    offset = np.array([0.0, -0.5, -15.3], dtype=np.float32)
    cxyz += offset
    parts.append((cxyz, cfdc, cop, csc, cro))
    print(f"  Positioned at {offset}")
    
    save_merged_ply(MERGED_PLY, parts)
    
    # 打印场景信息
    all_xyz = np.concatenate([p[0] for p in parts], axis=0)
    print(f"\nScene bounds: X[{all_xyz[:,0].min():.1f},{all_xyz[:,0].max():.1f}] "
          f"Y[{all_xyz[:,1].min():.1f},{all_xyz[:,1].max():.1f}] "
          f"Z[{all_xyz[:,2].min():.1f},{all_xyz[:,2].max():.1f}]")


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
    print("Rendering Flythrough v7 — close-up camera")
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
    
    # 微gamma提亮
    colors = torch.pow(fdc.clamp(1e-6, 1), 0.85)
    
    print(f"  Gaussians: {n}")
    print(f"  Colors: R[{colors[:,0].min():.3f},{colors[:,0].max():.3f}] "
          f"G[{colors[:,1].min():.3f},{colors[:,1].max():.3f}] "
          f"B[{colors[:,2].min():.3f},{colors[:,2].max():.3f}]")
    
    fov_deg = 60.0  # 稍宽视野
    focal = 0.5 * HEIGHT / math.tan(math.radians(fov_deg)/2)
    K = torch.tensor([[focal,0,WIDTH/2],[0,focal,HEIGHT/2],[0,0,1]], dtype=torch.float32, device=DEVICE)
    
    # 摄像机注视三个物体的中心
    lookat = np.array([0.0, -0.5, -15.5], dtype=np.float32)
    
    FRAMES_DIR.mkdir(exist_ok=True)
    
    for i in range(NUM_FRAMES):
        t = i / NUM_FRAMES
        
        # 近距离环绕：半径2.5-4m
        angle = 2 * math.pi * t * 1.2  # 绕圈速度
        radius = 2.5 + 1.5 * math.sin(math.pi * t * 0.5)
        height_offset = 1.0 * math.sin(2 * math.pi * t * 0.3)  # 上下浮动
        
        cam_x = lookat[0] + radius * math.cos(angle)
        cam_y = lookat[1] + radius * math.sin(angle) * 0.8
        cam_z = lookat[2] + 1.2 + height_offset  # 略俯视
        
        cam_center = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        viewmat = look_at_matrix(cam_center, lookat)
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
        img = img[:, :, ::-1]  # RGB -> BGR
        
        frame_path = str(FRAMES_DIR / f"frame_{i:04d}.png")
        import cv2
        cv2.imwrite(frame_path, img)
        
        if i % 24 == 0:
            alpha_mean = alphas[0].mean().item()
            rgb_mean = render_colors[0].mean().item()
            print(f"  {i+1}/{NUM_FRAMES} (θ={math.degrees(angle)%360:.0f}°, "
                  f"α={alpha_mean:.3f}, rgb={rgb_mean:.3f}, "
                  f"cam=({cam_x:.1f},{cam_y:.1f},{cam_z:.1f}))")
    
    # 编译视频
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(VIDEO_OUT), fourcc, FPS, (WIDTH, HEIGHT))
    for i in range(NUM_FRAMES):
        frame = cv2.imread(str(FRAMES_DIR / f"frame_{i:04d}.png"))
        # 也可以加入逐帧亮度检查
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
