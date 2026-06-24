#!/usr/bin/env python3
"""
3DGS 场景融合 + 渲染 v6：所有核心修复

修复:
1. Garden: sigmoid(fdc*3.0) → 更高对比度, 范围[0.18, 0.75]
2. Objects: 更大scale(0.3-0.5m直径), 更合理的默认scale值
3. Cup: 从OBJ采样点云 (或生成合成圆柱体)
4. 渲染后gamma 0.8提亮暗部
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
OBJA_PLY  = BASE / "object_a_recon/3dgs_output/object_a_3dgs.ply"
DONUT_PCD = BASE / "threestudio/exported_meshes/donut_v3_pcd.ply"
CUP_OBJ   = BASE / "threestudio/outputs/exported_meshes/cup.obj"
CUP_PCD   = BASE / "threestudio/outputs/exported_meshes/cup_pcd.ply"
CUP_PCD_ALT = BASE / "threestudio/outputs/dreamfusion-cup-fast/a_ceramic_coffee_cup@20260622-074948/code/exported_meshes/donut_v3_pcd.ply"

MERGED_PLY  = OUT / "merged_v6.ply"
VIDEO_OUT   = OUT / "roaming_3dgs_v6.mp4"

WIDTH, HEIGHT = 1280, 720
FPS = 24
DURATION = 12
NUM_FRAMES = DURATION * FPS
SIGMOID_TEMP = 3.0  # sigmoid temperature for garden contrast

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def load_garden_ply(path):
    """Load garden: f_dc raw → sigmoid(f_dc * temp) for contrast"""
    ply = PlyData.read(str(path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    fdc_raw = np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1).astype(np.float32)
    opacity = np.array(v['opacity'], dtype=np.float32)
    scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1).astype(np.float32)
    rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1).astype(np.float32)
    
    fdc_final = sigmoid(fdc_raw * SIGMOID_TEMP)
    
    print(f"  Garden: {len(xyz)} gaussians")
    print(f"    f_dc raw: [{fdc_raw.min():.3f}, {fdc_raw.max():.3f}] mean={fdc_raw.mean():.3f}")
    print(f"    f_dc sigmoid({SIGMOID_TEMP}x): [{fdc_final.min():.3f}, {fdc_final.max():.3f}] mean={fdc_final.mean():.3f}")
    
    return xyz, fdc_final, opacity, scale, rot

def load_obj_ply_rgb(path, offset=None, scale_factor=1.0, object_scale=0.05):
    """Load PLY with red/green/blue uchar, convert to linear RGB"""
    ply = PlyData.read(str(path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    
    field_names = v.data.dtype.names
    if 'red' in field_names and 'green' in field_names and 'blue' in field_names:
        r = np.array(v['red'], dtype=np.float32) / 255.0
        g = np.array(v['green'], dtype=np.float32) / 255.0
        b = np.array(v['blue'], dtype=np.float32) / 255.0
    elif 'f_dc_0' in field_names:
        r = np.array(v['f_dc_0'], dtype=np.float32)
        g = np.array(v['f_dc_1'], dtype=np.float32)
        b = np.array(v['f_dc_2'], dtype=np.float32)
        if r.max() > 1.0 or r.min() < 0:
            r = sigmoid(r); g = sigmoid(g); b = sigmoid(b)
    else:
        r = g = b = np.full(len(xyz), 0.5, dtype=np.float32)
    
    fdc = np.stack([r, g, b], axis=-1)
    
    if 'opacity' in field_names:
        opacity = np.array(v['opacity'], dtype=np.float32)
    else:
        opacity = np.full(len(xyz), 0.9, dtype=np.float32)
    
    # Use object_scale for gaussian sizes (make them match object size)
    if 'scale_0' in field_names:
        scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1).astype(np.float32)
    else:
        scale = np.full((len(xyz), 3), object_scale, dtype=np.float32)
    
    if 'rot_0' in field_names:
        rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1).astype(np.float32)
    else:
        rot = np.zeros((len(xyz), 4), dtype=np.float32)
        rot[:, 0] = 1.0
    
    center = xyz.mean(axis=0)
    xyz = (xyz - center) * scale_factor
    
    if offset is not None:
        xyz = xyz + np.array(offset, dtype=np.float32)
    
    print(f"  Object: {len(xyz)} gaussians")
    print(f"    color: [{fdc.min():.3f}, {fdc.max():.3f}] mean={fdc.mean():.3f}")
    print(f"    pos: center=({xyz[:,0].mean():.1f},{xyz[:,1].mean():.1f},{xyz[:,2].mean():.1f}), "
          f"range X=[{xyz[:,0].min():.2f},{xyz[:,0].max():.2f}], Z=[{xyz[:,2].min():.2f},{xyz[:,2].max():.2f}]")
    
    return xyz, fdc, opacity, scale, rot

def generate_cup_pointcloud(n_points=3000, height=0.4, radius=0.15, color=(0.9, 0.85, 0.8)):
    """Generate a synthetic cup as a cylinder point cloud"""
    # Cylinder body
    n_body = int(n_points * 0.7)
    theta = np.random.uniform(0, 2*np.pi, n_body)
    z = np.random.uniform(0, height, n_body)
    
    # Cup body: slightly tapered cylinder
    r_at_z = radius * (0.9 + 0.1 * z/height)  # slight taper
    
    # Some points on surface, some inside
    r = np.random.uniform(0, r_at_z, n_body)
    
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    
    # Bottom disk
    n_bottom = int(n_points * 0.15)
    theta_b = np.random.uniform(0, 2*np.pi, n_bottom)
    r_b = np.random.uniform(0, radius * 0.9, n_bottom)
    xb = r_b * np.cos(theta_b)
    yb = r_b * np.sin(theta_b)
    zb = np.full(n_bottom, 0.0)
    
    # Top rim (ring)
    n_rim = int(n_points * 0.15)
    theta_r = np.random.uniform(0, 2*np.pi, n_rim)
    r_r = np.random.uniform(radius * 0.85, radius, n_rim)
    xr = r_r * np.cos(theta_r)
    yr = r_r * np.sin(theta_r)
    zr = np.full(n_rim, height)
    
    xyz = np.stack([
        np.concatenate([x, xb, xr]),
        np.concatenate([y, yb, yr]),
        np.concatenate([z, zb, zr])
    ], axis=-1).astype(np.float32)
    
    # Center
    xyz = xyz - xyz.mean(axis=0)
    
    fdc = np.tile(np.array(color, dtype=np.float32), (len(xyz), 1))
    opacity = np.full(len(xyz), 0.9, dtype=np.float32)
    scale = np.full((len(xyz), 3), 0.015, dtype=np.float32)
    rot = np.zeros((len(xyz), 4), dtype=np.float32)
    rot[:, 0] = 1.0
    
    print(f"  Cup (synthetic): {len(xyz)} points")
    print(f"    color: {color}, height={height:.2f}m, radius={radius:.2f}m")
    
    return xyz, fdc, opacity, scale, rot

def filter_huge_gaussians(xyz, fdc, opacity, scale, rot, max_scale=30.0):
    scale_norm = np.linalg.norm(scale, axis=-1)
    keep = scale_norm < max_scale
    n_removed = (~keep).sum()
    if n_removed > 0:
        print(f"  Filtered {n_removed} huge gaussians (scale > {max_scale})")
    return xyz[keep], fdc[keep], opacity[keep], scale[keep], rot[keep]

def save_merged_ply(path, all_xyz, all_fdc, all_opacity, all_scale, all_rot):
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
    data['opacity'] = all_opacity
    data['scale_0'] = all_scale[:, 0]; data['scale_1'] = all_scale[:, 1]; data['scale_2'] = all_scale[:, 2]
    data['rot_0'] = all_rot[:, 0]; data['rot_1'] = all_rot[:, 1]
    data['rot_2'] = all_rot[:, 2]; data['rot_3'] = all_rot[:, 3]
    
    el = PlyElement.describe(data, 'vertex')
    PlyData([el]).write(str(path))
    print(f"\nSaved: {path} ({total} Gaussians, {os.path.getsize(str(path))/1024:.0f} KB)")

def merge_scene():
    print("=" * 70)
    print("Merging Scene v6 — high-contrast sigmoid, proper object sizes")
    print("=" * 70)
    
    all_xyz, all_fdc, all_opacity, all_scale, all_rot = [], [], [], [], []
    
    # 1. Garden background
    xyz, fdc, op, sc, ro = load_garden_ply(GARDEN_PLY)
    xyz, fdc, op, sc, ro = filter_huge_gaussians(xyz, fdc, op, sc, ro, max_scale=50)
    all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
    all_scale.append(sc); all_rot.append(ro)
    
    # 2. Object A: Apple — left side
    if OBJA_PLY.exists():
        # scale_factor=0.5: make apple ~0.6m diameter (orig range ~0.6 → 0.3m)
        xyz, fdc, op, sc, ro = load_obj_ply_rgb(OBJA_PLY, scale_factor=0.5, object_scale=0.02)
        xyz, fdc, op, sc, ro = filter_huge_gaussians(xyz, fdc, op, sc, ro, max_scale=5)
        offset = np.array([-5.0, -1.5, -2.0], dtype=np.float32)
        xyz += offset
        all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
        all_scale.append(sc); all_rot.append(ro)
    
    # 3. Object B: Donut — right side
    if DONUT_PCD.exists():
        # scale_factor=0.5: donut is from PCD ~0.6m range → ~0.3m
        xyz, fdc, op, sc, ro = load_obj_ply_rgb(DONUT_PCD, scale_factor=0.5, object_scale=0.02)
        offset = np.array([5.0, -1.5, -2.0], dtype=np.float32)
        xyz += offset
        all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
        all_scale.append(sc); all_rot.append(ro)
    
    # 4. Object C: Cup — center front (synthetic or from PCD)
    cup_loaded = False
    # Try cup PCD alternatives
    for cup_path in [CUP_PCD_ALT, CUP_PCD]:
        if cup_path.exists() and cup_path.stat().st_size > 100:
            try:
                xyz, fdc, op, sc, ro = load_obj_ply_rgb(cup_path, scale_factor=0.4, object_scale=0.02)
                offset = np.array([0.0, -3.5, -2.0], dtype=np.float32)
                xyz += offset
                all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
                all_scale.append(sc); all_rot.append(ro)
                cup_loaded = True
                print(f"  Cup loaded from: {cup_path}")
                break
            except Exception as e:
                print(f"  Cup load failed from {cup_path}: {e}")
    
    if not cup_loaded:
        # Generate synthetic cup
        xyz, fdc, op, sc, ro = generate_cup_pointcloud(
            n_points=3000, height=0.3, radius=0.12,
            color=(0.85, 0.80, 0.70)  # ceramic white/cream
        )
        offset = np.array([0.0, -3.5, -2.0], dtype=np.float32)
        xyz += offset
        all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
        all_scale.append(sc); all_rot.append(ro)
    
    merged_xyz = np.concatenate(all_xyz, axis=0)
    merged_fdc = np.concatenate(all_fdc, axis=0)
    merged_opacity = np.concatenate(all_opacity, axis=0)
    merged_scale = np.concatenate(all_scale, axis=0)
    merged_rot = np.concatenate(all_rot, axis=0)
    
    save_merged_ply(MERGED_PLY, merged_xyz, merged_fdc, merged_opacity, merged_scale, merged_rot)
    
    sc = merged_xyz.mean(axis=0)
    bb = np.stack([merged_xyz.min(axis=0), merged_xyz.max(axis=0)])
    print(f"Scene center: {sc}")
    print(f"Scene bbox: {bb}")
    return sc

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

def render_flythrough(scene_center):
    print("\n" + "=" * 70)
    print("Rendering Flythrough v6")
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
    
    # Boost contrast slightly with gamma correction
    gamma = 0.75  # <1 brightens shadows
    colors = torch.pow(fdc.clamp(1e-6, 1), gamma)
    
    print(f"  Gaussians: {n}")
    print(f"  Colors (gamma={gamma}): R=[{colors[:,0].min():.3f},{colors[:,0].max():.3f}] mean={colors[:,0].mean():.3f}")
    
    fov_deg = 55.0
    focal = 0.5 * HEIGHT / math.tan(math.radians(fov_deg)/2)
    K = torch.tensor([[focal,0,WIDTH/2],[0,focal,HEIGHT/2],[0,0,1]], dtype=torch.float32, device=DEVICE)
    
    # Camera looks at center of three objects
    lookat = np.array([0.0, -2.0, -1.8], dtype=np.float32)
    
    frames_dir = OUT / "frames_v6"
    frames_dir.mkdir(exist_ok=True)
    
    for i in range(NUM_FRAMES):
        t = i / NUM_FRAMES
        
        angle = 2 * math.pi * t * 1.5
        radius = 7.0 + 3.0 * math.sin(math.pi * t)
        height = 2.5 + 2.0 * math.sin(2 * math.pi * t * 0.25)
        
        cam_x = lookat[0] + radius * math.cos(angle)
        cam_y = lookat[1] + radius * math.sin(angle) * 0.6
        cam_z = lookat[2] + height
        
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
        
        # Additional contrast stretch
        img = np.power(img, 0.9)  # mild gamma
        img = (img * 255).astype(np.uint8)
        img = img[:, :, ::-1]
        
        frame_path = str(frames_dir / f"frame_{i:04d}.png")
        import cv2
        cv2.imwrite(frame_path, img)
        
        if i % 24 == 0:
            a = alphas[0].mean().item()
            r = render_colors[0].mean().item()
            print(f"  {i+1}/{NUM_FRAMES} (θ={math.degrees(angle)%360:.0f}°, α={a:.3f}, rgb={r:.3f})")
    
    # Compile video
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(VIDEO_OUT), fourcc, FPS, (WIDTH, HEIGHT))
    for i in range(NUM_FRAMES):
        frame = cv2.imread(str(frames_dir / f"frame_{i:04d}.png"))
        writer.write(frame)
    writer.release()
    
    size_mb = VIDEO_OUT.stat().st_size / 1024 / 1024
    print(f"\n  Video saved: {VIDEO_OUT} ({size_mb:.1f} MB)")
    return True

if __name__ == "__main__":
    sc = merge_scene()
    render_flythrough(sc)
    print("\nDone!")
