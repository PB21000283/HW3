#!/usr/bin/env python3
"""
3DGS 场景融合 + 渲染 v4：修复颜色丢失 + 过滤伪影
关键修复:
- Object A/Dount/Cup 用 red/green/blue uchar → 正确转换为 f_dc
- 过滤 scale > 30 的异常高斯球
- 近距离相机路径围绕物体密度中心
- 增强亮度和对比度
"""

import os, sys, math, subprocess
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

# ── Paths ─────────────────────────────────────────────────────
BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
OBJA_PLY  = BASE / "object_a_recon/3dgs_output/object_a_3dgs.ply"
DONUT_PCD = BASE / "threestudio/exported_meshes/donut_v3_pcd.ply"
CUP_PCD   = BASE / "threestudio/outputs/exported_meshes/cup_pcd.ply"

MERGED_PLY  = OUT / "merged_v4.ply"
VIDEO_OUT   = OUT / "roaming_3dgs_v4.mp4"

SH_C0 = 0.28209479177387814
WIDTH, HEIGHT = 1280, 720
FPS = 24
DURATION = 12
NUM_FRAMES = DURATION * FPS

# ── Load helpers ───────────────────────────────────────────────

def load_garden_ply(path):
    """Load garden 3DGS PLY (has f_dc_* fields already)"""
    ply = PlyData.read(str(path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    fdc = np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1).astype(np.float32)
    opacity = np.array(v['opacity'], dtype=np.float32)
    scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1).astype(np.float32)
    rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1).astype(np.float32)
    print(f"  Garden: {len(xyz)} gaussians, f_dc mean={fdc.mean():.3f}")
    return xyz, fdc, opacity, scale, rot

def load_obj_ply_rgb(path, offset=None):
    """Load PLY with red/green/blue uchar fields, convert to f_dc"""
    ply = PlyData.read(str(path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    
    # Convert uchar RGB to linear float then to f_dc
    r = np.array(v['red'], dtype=np.float32) / 255.0
    g = np.array(v['green'], dtype=np.float32) / 255.0
    b = np.array(v['blue'], dtype=np.float32) / 255.0
    
    # gsplat computes: rendered_color = SH_C0 * f_dc
    # We want: SH_C0 * f_dc = linear_rgb
    # So: f_dc = linear_rgb / SH_C0
    fdc = np.stack([r, g, b], axis=-1) / SH_C0
    
    # Get other properties
    field_names = v.data.dtype.names
    if 'opacity' in field_names:
        opacity = np.array(v['opacity'], dtype=np.float32)
    else:
        opacity = np.full(len(xyz), 0.8, dtype=np.float32)
    
    if 'scale_0' in field_names:
        scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1).astype(np.float32)
    else:
        scale = np.full((len(xyz), 3), 0.05, dtype=np.float32)
    
    if 'rot_0' in field_names:
        rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1).astype(np.float32)
    else:
        rot = np.zeros((len(xyz), 4), dtype=np.float32)
        rot[:, 0] = 1.0  # identity quaternion
    
    if offset is not None:
        xyz = xyz + np.array(offset, dtype=np.float32)
    
    print(f"  Object: {len(xyz)} gaussians, f_dc mean={fdc.mean():.3f}, "
          f"pos center=({xyz[:,0].mean():.1f},{xyz[:,1].mean():.1f},{xyz[:,2].mean():.1f})")
    
    return xyz, fdc, opacity, scale, rot

def filter_huge_gaussians(xyz, fdc, opacity, scale, rot, max_scale=30.0):
    """Remove gaussians with abnormally large scale"""
    scale_norm = np.linalg.norm(scale, axis=-1)
    keep = scale_norm < max_scale
    n_removed = (~keep).sum()
    if n_removed > 0:
        print(f"  Filtered {n_removed} huge gaussians (scale > {max_scale})")
    return xyz[keep], fdc[keep], opacity[keep], scale[keep], rot[keep]

def save_merged_ply(path, all_xyz, all_fdc, all_opacity, all_scale, all_rot):
    """Save merged scene as PLY with gsplat-compatible fields"""
    total = len(all_xyz)
    
    dtype = [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
    ]
    
    data = np.empty(total, dtype=dtype)
    data['x'] = all_xyz[:, 0]
    data['y'] = all_xyz[:, 1]
    data['z'] = all_xyz[:, 2]
    data['f_dc_0'] = all_fdc[:, 0]
    data['f_dc_1'] = all_fdc[:, 1]
    data['f_dc_2'] = all_fdc[:, 2]
    data['opacity'] = all_opacity
    data['scale_0'] = all_scale[:, 0]
    data['scale_1'] = all_scale[:, 1]
    data['scale_2'] = all_scale[:, 2]
    data['rot_0'] = all_rot[:, 0]
    data['rot_1'] = all_rot[:, 1]
    data['rot_2'] = all_rot[:, 2]
    data['rot_3'] = all_rot[:, 3]
    
    el = PlyElement.describe(data, 'vertex')
    PlyData([el]).write(str(path))
    print(f"Saved: {path} ({total} Gaussians)")

# ── Merge ──────────────────────────────────────────────────────

def merge_scene():
    print("=" * 60)
    print("Merging Scene v4")
    print("=" * 60)
    
    all_xyz, all_fdc, all_opacity, all_scale, all_rot = [], [], [], [], []
    
    # 1. Garden background
    xyz, fdc, op, sc, ro = load_garden_ply(GARDEN_PLY)
    xyz, fdc, op, sc, ro = filter_huge_gaussians(xyz, fdc, op, sc, ro, max_scale=50)
    all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
    all_scale.append(sc); all_rot.append(ro)
    
    # 2. Object A: Apple (3DGS reconstruction) - place on left
    # Original positions: X=[-1.8,12.7], Y=[-0.3,7.2], Z=[-6.6,13.8]
    # Garden ground is around Z=-5 to Z=-3 (looking at the garden scene)
    # Place apple on the ground on the left side of the garden path
    if OBJA_PLY.exists():
        xyz, fdc, op, sc, ro = load_obj_ply_rgb(OBJA_PLY)
        xyz, fdc, op, sc, ro = filter_huge_gaussians(xyz, fdc, op, sc, ro, max_scale=30)
        # Center the apple, scale down, place on ground
        center = xyz.mean(axis=0)
        xyz = (xyz - center) * 0.5  # scale down
        # Place on left side of garden path
        xyz[:, 0] += -8.0  # left side
        xyz[:, 1] += -3.0  # forward
        xyz[:, 2] += -3.0  # on ground
        all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
        all_scale.append(sc); all_rot.append(ro)
    
    # 3. Object B: Donut (DreamFusion mesh → PCD) - place on right
    if DONUT_PCD.exists():
        xyz, fdc, op, sc, ro = load_obj_ply_rgb(DONUT_PCD)
        # Center, scale to visible size, place on right
        center = xyz.mean(axis=0)
        xyz = (xyz - center) * 0.3  # scale down more (donut has 3786 pts over a wider area)
        xyz[:, 0] += 8.0   # right side
        xyz[:, 1] += -3.0  # forward
        xyz[:, 2] += -3.0  # on ground
        all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
        all_scale.append(sc); all_rot.append(ro)
    
    # 4. Object C: Cup (DreamFusion mesh → PCD) - place in center
    if CUP_PCD.exists():
        try:
            xyz, fdc, op, sc, ro = load_obj_ply_rgb(CUP_PCD)
            center = xyz.mean(axis=0)
            xyz = (xyz - center) * 0.3
            xyz[:, 0] += 0.0   # center
            xyz[:, 1] += -5.0  # a bit further forward
            xyz[:, 2] += -3.0  # on ground
            all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
            all_scale.append(sc); all_rot.append(ro)
        except Exception as e:
            print(f"  Cup PCD load failed: {e}")
    
    # Concatenate
    merged_xyz = np.concatenate(all_xyz, axis=0)
    merged_fdc = np.concatenate(all_fdc, axis=0)
    merged_opacity = np.concatenate(all_opacity, axis=0)
    merged_scale = np.concatenate(all_scale, axis=0)
    merged_rot = np.concatenate(all_rot, axis=0)
    
    save_merged_ply(MERGED_PLY, merged_xyz, merged_fdc, merged_opacity, merged_scale, merged_rot)
    
    # Compute scene centroid for camera
    scene_center = merged_xyz.mean(axis=0)
    scene_bbox = np.stack([merged_xyz.min(axis=0), merged_xyz.max(axis=0)])
    print(f"\nScene center: {scene_center}")
    print(f"Scene bbox: {scene_bbox}")
    
    return scene_center

# ── Render ─────────────────────────────────────────────────────

def look_at_matrix(cam_center, lookat):
    """Build 4x4 world-to-camera (view) matrix (OpenGL convention +Z forward)"""
    forward = lookat - cam_center
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(world_up, forward)
    right = right / (np.linalg.norm(right) + 1e-8)
    up = np.cross(forward, right)
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[0, :3] = right
    viewmat[1, :3] = up
    viewmat[2, :3] = forward
    viewmat[0, 3] = -np.dot(right, cam_center)
    viewmat[1, 3] = -np.dot(up, cam_center)
    viewmat[2, 3] = -np.dot(forward, cam_center)
    return viewmat

def render_flythrough(scene_center):
    """Render flythrough using gsplat"""
    print("\n" + "=" * 60)
    print("Rendering Flythrough v4")
    print("=" * 60)
    
    import torch
    from gsplat.rendering import rasterization
    
    DEVICE = torch.device("cuda:0")
    
    # Load merged PLY
    ply = PlyData.read(str(MERGED_PLY))
    v = ply['vertex']
    n = len(v['x'])
    
    means3D = torch.tensor(np.stack([v['x'], v['y'], v['z']], axis=-1), 
                           dtype=torch.float32, device=DEVICE)
    
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1),
                       dtype=torch.float32, device=DEVICE)
    
    opacities = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    
    scales = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1),
                          dtype=torch.float32, device=DEVICE)
    
    quats = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1),
                         dtype=torch.float32, device=DEVICE)
    
    # Boost brightness more aggressively
    INV_SH_C0 = 1.0 / SH_C0
    colors = (fdc * INV_SH_C0 * 2.5).clamp(0.0, 1.0)
    
    print(f"  Gaussians: {n}")
    print(f"  Colors: [{colors.min():.3f}, {colors.max():.3f}] mean={colors.mean():.3f}")
    print(f"  Opacity: [{opacities.min():.3f}, {opacities.max():.3f}] mean={opacities.mean():.3f}")
    print(f"  Scene center: {scene_center}")
    
    # Camera setup
    fov_deg = 55.0
    focal = 0.5 * HEIGHT / math.tan(math.radians(fov_deg) / 2.0)
    
    K = torch.tensor([
        [focal, 0, WIDTH / 2],
        [0, focal, HEIGHT / 2],
        [0, 0, 1],
    ], dtype=torch.float32, device=DEVICE)
    
    # Camera path: orbit around the object cluster (apple, donut, cup)
    lookat = np.array([0.0, -3.0, -2.0], dtype=np.float32)  # focus on the three objects
    
    frames_dir = OUT / "frames_v4"
    frames_dir.mkdir(exist_ok=True)
    
    for i in range(NUM_FRAMES):
        t = i / NUM_FRAMES
        
        # Orbit with varying radius and height
        angle = 2 * math.pi * t
        radius = 10.0 + 3.0 * math.sin(2 * math.pi * t * 0.33)
        elev_rad = math.radians(15 + 10 * math.sin(2 * math.pi * t * 0.25))
        
        cam_x = lookat[0] + radius * math.cos(angle)
        cam_y = lookat[1] + radius * math.sin(angle) * 0.7
        cam_z = lookat[2] + radius * math.sin(elev_rad)
        
        cam_center = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        viewmat = look_at_matrix(cam_center, lookat)
        
        viewmat_t = torch.tensor(viewmat, dtype=torch.float32, device=DEVICE)
        K_t = K
        
        render_colors, alphas, _ = rasterization(
            means=means3D,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat_t[None],
            Ks=K_t[None],
            width=WIDTH,
            height=HEIGHT,
            packed=False,
            sh_degree=None,
        )
        
        img = render_colors[0].cpu().numpy()
        img = np.clip(img, 0, 1)
        
        # Enhanced contrast
        img = np.power(img, 0.8)  # slight gamma boost
        img = (img * 255).astype(np.uint8)
        img = img[:, :, ::-1]  # RGB → BGR for OpenCV
        
        frame_path = str(frames_dir / f"frame_{i:04d}.png")
        import cv2
        cv2.imwrite(frame_path, img)
        
        alpha_mean = alphas[0].mean().item()
        rgb_mean = render_colors[0].mean().item()
        if i % 30 == 0:
            print(f"  {i+1}/{NUM_FRAMES} (r={radius:.1f}, α={alpha_mean:.3f}, rgb={rgb_mean:.3f})")
    
    # Compile video with OpenCV (ffmpeg not available)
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

# ── Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    scene_center = merge_scene()
    render_flythrough(scene_center)
    print("\nDone!")
