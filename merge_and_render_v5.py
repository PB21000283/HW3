#!/usr/bin/env python3
"""
3DGS 场景融合 + 渲染 v5：修正颜色管线 + 物体可见性

关键修复:
1. Garden f_dc是预sigmoid值 → merge时转为final RGB (sigmoid)
2. Object RGB从uchar直接转linear（不再除以SH_C0！）
3. 渲染时sh_degree=None，colors=final RGB无需额外处理
4. 过滤异常大高斯球(scale>30)
5. 物体放在garden地面上的可见位置
6. 多视角环绕路径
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

MERGED_PLY  = OUT / "merged_v5.ply"
VIDEO_OUT   = OUT / "roaming_3dgs_v5.mp4"

WIDTH, HEIGHT = 1280, 720
FPS = 24
DURATION = 12
NUM_FRAMES = DURATION * FPS

def sigmoid(x):
    """Numerically stable sigmoid"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

# ── Load helpers ───────────────────────────────────────────────

def load_garden_ply(path):
    """
    Load garden 3DGS PLY.
    Garden f_dc = pre-sigmoid values (SH_C0 * raw_features).
    Convert to final RGB: color = sigmoid(f_dc).
    """
    ply = PlyData.read(str(path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    fdc_raw = np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1).astype(np.float32)
    opacity = np.array(v['opacity'], dtype=np.float32)
    scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1).astype(np.float32)
    rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1).astype(np.float32)
    
    # Convert to final RGB via sigmoid
    fdc_final = sigmoid(fdc_raw)
    
    print(f"  Garden: {len(xyz)} gaussians")
    print(f"    f_dc raw: [{fdc_raw.min():.3f}, {fdc_raw.max():.3f}] mean={fdc_raw.mean():.3f}")
    print(f"    f_dc final (sigmoid): [{fdc_final.min():.3f}, {fdc_final.max():.3f}] mean={fdc_final.mean():.3f}")
    print(f"    opacity: [{opacity.min():.4f}, {opacity.max():.4f}] mean={opacity.mean():.4f}")
    
    return xyz, fdc_final, opacity, scale, rot

def load_obj_ply_rgb(path, offset=None, scale_factor=1.0):
    """
    Load PLY with red/green/blue uchar fields.
    Convert to final linear RGB [0, 1].
    """
    ply = PlyData.read(str(path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    
    # Convert uchar RGB to linear float [0, 1]
    field_names = v.data.dtype.names
    if 'red' in field_names and 'green' in field_names and 'blue' in field_names:
        r = np.array(v['red'], dtype=np.float32) / 255.0
        g = np.array(v['green'], dtype=np.float32) / 255.0
        b = np.array(v['blue'], dtype=np.float32) / 255.0
        has_rgb = True
    elif 'f_dc_0' in field_names:
        # Already has f_dc fields (e.g., exported from another 3DGS)
        r = np.array(v['f_dc_0'], dtype=np.float32)
        g = np.array(v['f_dc_1'], dtype=np.float32)
        b = np.array(v['f_dc_2'], dtype=np.float32)
        # These might be pre-sigmoid, try sigmoid
        # If values are in [-inf, inf], apply sigmoid; if already [0,1], use as-is
        if r.max() > 1.0 or r.min() < 0:
            r = sigmoid(r)
            g = sigmoid(g)
            b = sigmoid(b)
        else:
            # Already in [0,1], use as-is
            pass
        has_rgb = True
    else:
        # No color info, default to gray
        r = g = b = np.full(len(xyz), 0.5, dtype=np.float32)
        has_rgb = False
    
    fdc = np.stack([r, g, b], axis=-1)
    
    # Get other properties
    if 'opacity' in field_names:
        opacity = np.array(v['opacity'], dtype=np.float32)
    else:
        opacity = np.full(len(xyz), 0.8, dtype=np.float32)
    
    if 'scale_0' in field_names:
        scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1).astype(np.float32)
    else:
        # Default scale based on point cloud density
        scale = np.full((len(xyz), 3), 0.02, dtype=np.float32)
    
    if 'rot_0' in field_names:
        rot = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1).astype(np.float32)
    else:
        rot = np.zeros((len(xyz), 4), dtype=np.float32)
        rot[:, 0] = 1.0  # identity quaternion
    
    # Apply transformations
    center = xyz.mean(axis=0)
    xyz = (xyz - center) * scale_factor
    
    if offset is not None:
        xyz = xyz + np.array(offset, dtype=np.float32)
    
    print(f"  Object: {len(xyz)} gaussians{f' (has_rgb={has_rgb})' if not has_rgb else ''}")
    print(f"    f_dc final: [{fdc.min():.3f}, {fdc.max():.3f}] mean={fdc.mean():.3f}")
    print(f"    pos center=({xyz[:,0].mean():.1f},{xyz[:,1].mean():.1f},{xyz[:,2].mean():.1f})")
    print(f"    pos range X=[{xyz[:,0].min():.1f},{xyz[:,0].max():.1f}], Y=[{xyz[:,1].min():.1f},{xyz[:,1].max():.1f}], Z=[{xyz[:,2].min():.1f},{xyz[:,2].max():.1f}]")
    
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
    data['f_dc_0'] = np.clip(all_fdc[:, 0], 0, 1)
    data['f_dc_1'] = np.clip(all_fdc[:, 1], 0, 1)
    data['f_dc_2'] = np.clip(all_fdc[:, 2], 0, 1)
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
    
    size_mb = os.path.getsize(str(path)) / 1024 / 1024
    print(f"\nSaved: {path} ({total} Gaussians, {size_mb:.1f} MB)")

# ── Merge ──────────────────────────────────────────────────────

def merge_scene():
    print("=" * 70)
    print("Merging Scene v5 — sigmoid-corrected colors")
    print("=" * 70)
    
    all_xyz, all_fdc, all_opacity, all_scale, all_rot = [], [], [], [], []
    
    # 1. Garden background
    xyz, fdc, op, sc, ro = load_garden_ply(GARDEN_PLY)
    xyz, fdc, op, sc, ro = filter_huge_gaussians(xyz, fdc, op, sc, ro, max_scale=50)
    all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
    all_scale.append(sc); all_rot.append(ro)
    
    # Garden ground level: low 10% of Z ≈ -3.8, median Z ≈ 1.5
    # Objects placed on ground: Z ≈ -3 to -2
    
    # 2. Object A: Apple (3DGS reconstruction) — left side
    if OBJA_PLY.exists():
        xyz, fdc, op, sc, ro = load_obj_ply_rgb(OBJA_PLY, scale_factor=0.08)
        xyz, fdc, op, sc, ro = filter_huge_gaussians(xyz, fdc, op, sc, ro, max_scale=5)
        # Place on left side of garden path, on the ground
        offset = np.array([-6.0, -1.0, -2.5], dtype=np.float32)
        xyz += offset
        all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
        all_scale.append(sc); all_rot.append(ro)
        print(f"  Apple placed at: {tuple(offset)}")
    
    # 3. Object B: Donut — right side
    if DONUT_PCD.exists():
        xyz, fdc, op, sc, ro = load_obj_ply_rgb(DONUT_PCD, scale_factor=0.05)
        # Place on right side of garden
        offset = np.array([6.0, -1.0, -2.5], dtype=np.float32)
        xyz += offset
        all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
        all_scale.append(sc); all_rot.append(ro)
        print(f"  Donut placed at: {tuple(offset)}")
    
    # 4. Object C: Cup — center front
    if CUP_PCD.exists():
        try:
            xyz, fdc, op, sc, ro = load_obj_ply_rgb(CUP_PCD, scale_factor=0.05)
            offset = np.array([0.0, -3.0, -2.5], dtype=np.float32)
            xyz += offset
            all_xyz.append(xyz); all_fdc.append(fdc); all_opacity.append(op)
            all_scale.append(sc); all_rot.append(ro)
            print(f"  Cup placed at: {tuple(offset)}")
        except Exception as e:
            print(f"  Cup PCD load failed: {e}")
    
    # Concatenate
    merged_xyz = np.concatenate(all_xyz, axis=0)
    merged_fdc = np.concatenate(all_fdc, axis=0)
    merged_opacity = np.concatenate(all_opacity, axis=0)
    merged_scale = np.concatenate(all_scale, axis=0)
    merged_rot = np.concatenate(all_rot, axis=0)
    
    save_merged_ply(MERGED_PLY, merged_xyz, merged_fdc, merged_opacity, merged_scale, merged_rot)
    
    # Compute stats
    scene_center = merged_xyz.mean(axis=0)
    scene_bbox = np.stack([merged_xyz.min(axis=0), merged_xyz.max(axis=0)])
    print(f"\nScene center: {scene_center}")
    print(f"Scene bbox min: {scene_bbox[0]}")
    print(f"Scene bbox max: {scene_bbox[1]}")
    
    return scene_center

# ── Render ─────────────────────────────────────────────────────

def look_at_matrix(cam_center, lookat):
    """Build 4x4 world-to-camera (view) matrix"""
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
    print("\n" + "=" * 70)
    print("Rendering Flythrough v5")
    print("=" * 70)
    
    import torch
    from gsplat.rendering import rasterization
    
    DEVICE = torch.device("cuda:0")
    
    # Load merged PLY
    ply = PlyData.read(str(MERGED_PLY))
    v = ply['vertex']
    n = len(v['x'])
    
    means3D = torch.tensor(np.stack([v['x'], v['y'], v['z']], axis=-1), 
                           dtype=torch.float32, device=DEVICE)
    
    # f_dc is already final RGB (post-sigmoid), use directly
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1),
                       dtype=torch.float32, device=DEVICE)
    
    opacities = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    
    scales = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1),
                          dtype=torch.float32, device=DEVICE)
    
    quats = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1),
                         dtype=torch.float32, device=DEVICE)
    
    # colors = fdc directly (final RGB, sh_degree=None means no SH eval needed)
    colors = fdc
    
    print(f"  Gaussians: {n}")
    print(f"  Colors: R=[{fdc[:,0].min():.4f}, {fdc[:,0].max():.4f}] mean={fdc[:,0].mean():.4f}")
    print(f"          G=[{fdc[:,1].min():.4f}, {fdc[:,1].max():.4f}] mean={fdc[:,1].mean():.4f}")
    print(f"          B=[{fdc[:,2].min():.4f}, {fdc[:,2].max():.4f}] mean={fdc[:,2].mean():.4f}")
    print(f"  Opacity: [{opacities.min():.4f}, {opacities.max():.4f}] mean={opacities.mean():.4f}")
    
    # Camera setup
    fov_deg = 55.0
    focal = 0.5 * HEIGHT / math.tan(math.radians(fov_deg) / 2.0)
    
    K = torch.tensor([
        [focal, 0, WIDTH / 2],
        [0, focal, HEIGHT / 2],
        [0, 0, 1],
    ], dtype=torch.float32, device=DEVICE)
    
    # Camera path: orbit around the three objects, with some height variation
    # The three objects are at roughly: apple(-6,-1,-2.5), donut(6,-1,-2.5), cup(0,-3,-2.5)
    # Look at the center of the three objects
    lookat = np.array([0.0, -1.5, -2.0], dtype=np.float32)
    
    frames_dir = OUT / "frames_v5"
    frames_dir.mkdir(exist_ok=True)
    
    for i in range(NUM_FRAMES):
        t = i / NUM_FRAMES
        
        # Multi-orbit path with varying radius for dynamic feel
        # Start from far, come closer, go around
        angle = 2 * math.pi * t * 1.5  # 1.5 full orbits
        radius = 8.0 + 4.0 * math.sin(math.pi * t)  # 8m → 12m → 8m
        height = 3.0 + 2.0 * math.cos(2 * math.pi * t * 0.33)  # height variation
        
        cam_x = lookat[0] + radius * math.cos(angle)
        cam_y = lookat[1] + radius * math.sin(angle) * 0.6  # elliptical for more interesting paths
        cam_z = lookat[2] + height
        
        cam_center = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        viewmat = look_at_matrix(cam_center, lookat)
        
        viewmat_t = torch.tensor(viewmat, dtype=torch.float32, device=DEVICE)
        
        render_colors, alphas, _ = rasterization(
            means=means3D,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat_t[None],
            Ks=K[None],
            width=WIDTH,
            height=HEIGHT,
            packed=False,
            sh_degree=None,  # colors are final RGB, no SH evaluation
        )
        
        img = render_colors[0].cpu().numpy()
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)
        img = img[:, :, ::-1]  # RGB → BGR for OpenCV
        
        frame_path = str(frames_dir / f"frame_{i:04d}.png")
        import cv2
        cv2.imwrite(frame_path, img)
        
        alpha_mean = alphas[0].mean().item()
        rgb_mean = render_colors[0].mean().item()
        if i % 24 == 0:
            print(f"  {i+1}/{NUM_FRAMES} (θ={math.degrees(angle)%360:.0f}°, r={radius:.1f}m, "
                  f"α={alpha_mean:.3f}, rgb={rgb_mean:.3f})")
    
    # Compile video with OpenCV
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
