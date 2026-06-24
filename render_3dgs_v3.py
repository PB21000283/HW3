#!/usr/bin/env python3
"""
3DGS 融合场景漫游视频 — 修复版 v3
关键修复: f_dc / SH_C0 补偿 gsplat 内部乘法
"""

import os, sys, math, subprocess
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData
from pathlib import Path
from gsplat.rendering import rasterization

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
PLY_PATH = BASE / "fusion_output" / "merged_scene.ply"
FRAME_DIR = BASE / "fusion_output" / "gsplat_v3_frames"
OUT_VIDEO = BASE / "fusion_output" / "roaming_3dgs_v3.mp4"

DEVICE = "cuda:1"
WIDTH, HEIGHT = 960, 540
NUM_FRAMES = 240
FPS = 24

SH_C0 = 0.28209479177387814
INV_SH_C0 = 1.0 / SH_C0  # ≈ 3.5449


def load_ply(ply_path, device):
    ply = PlyData.read(str(ply_path))
    v = ply['vertex']
    
    means3D = torch.tensor(
        np.stack([v['x'], v['y'], v['z']], axis=-1),
        dtype=torch.float32, device=device
    )
    
    # f_dc values → need to divide by SH_C0 because gsplat internally
    # computes color = SH_C0 * f_dc
    fdc = torch.tensor(
        np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1),
        dtype=torch.float32, device=device
    )
    colors = (fdc * INV_SH_C0 * 1.8).clamp(0.0, 1.0)
    
    opacities = torch.tensor(v['opacity'], dtype=torch.float32, device=device)
    if opacities.dim() == 2:
        opacities = opacities.squeeze(-1)
    
    # Clamp scales to avoid huge gaussians dominating
    scales = torch.tensor(
        np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1),
        dtype=torch.float32, device=device
    )
    scales = torch.clamp(scales, max=10.0)
    
    quats = torch.tensor(
        np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1),
        dtype=torch.float32, device=device
    )
    quats = F.normalize(quats, dim=-1)
    
    return means3D, colors, opacities, scales, quats


def look_at_matrix(cam_center, lookat):
    """Build world-to-camera view matrix."""
    view_dir = lookat - cam_center
    view_dir = view_dir / np.linalg.norm(view_dir)
    
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(view_dir, up)
    right = right / (np.linalg.norm(right) + 1e-8)
    cam_up = np.cross(right, view_dir)
    cam_up = cam_up / (np.linalg.norm(cam_up) + 1e-8)
    
    R = np.stack([right, cam_up, view_dir], axis=1).T
    t = -R @ cam_center
    
    vm = torch.eye(4, dtype=torch.float32, device=DEVICE)
    vm[:3, :3] = torch.tensor(R, dtype=torch.float32, device=DEVICE)
    vm[:3, 3] = torch.tensor(t, dtype=torch.float32, device=DEVICE)
    return vm


def make_intrinsics(fov_deg, W, H):
    focal = 0.5 * W / math.tan(0.5 * math.radians(fov_deg))
    return torch.tensor(
        [[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]],
        dtype=torch.float32, device=DEVICE
    )


def main():
    print("=" * 60)
    print("3DGS Fusion Roaming — Fixed v3")
    print("=" * 60)
    
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    
    # ── Load ──
    print(f"\nLoading: {PLY_PATH}")
    means3D, colors, opacities, scales, quats = load_ply(PLY_PATH, DEVICE)
    centroid = means3D.mean(dim=0).cpu().numpy()
    print(f"  {means3D.shape[0]} Gaussians")
    print(f"  Centroid: [{centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f}]")
    print(f"  Colors (corrected): [{colors.min():.4f}, {colors.max():.4f}] mean={colors.mean():.4f}")
    print(f"  Opacities: [{opacities.min():.4f}, {opacities.max():.4f}]")
    
    # ── Camera path ──
    # Orbit around the density peak of the scene
    lookat = np.array([0.1, -0.3, 1.5])  # density peak from histogram
    K = make_intrinsics(70, WIDTH, HEIGHT)
    
    frame_files = []
    print(f"\nRendering {NUM_FRAMES} frames...")
    
    for i in range(NUM_FRAMES):
        t = i / NUM_FRAMES
        angle = 2 * math.pi * t
        
        # Tight orbit around density peak
        radius = 6.0 + 2.0 * math.sin(2 * math.pi * t * 0.25)
        
        # Moderate elevation variation
        elevation_deg = 20 + 12 * math.sin(2 * math.pi * t * 0.4)
        elev_rad = math.radians(elevation_deg)
        
        cam_x = lookat[0] + radius * math.cos(angle)
        cam_y = lookat[1] + radius * math.sin(angle)
        cam_z = lookat[2] + radius * math.sin(elev_rad) * 0.5
        
        cam_center = np.array([cam_x, cam_y, cam_z])
        viewmat = look_at_matrix(cam_center, lookat)
        
        with torch.no_grad():
            render_colors, alphas, _ = rasterization(
                means=means3D, quats=quats, scales=scales,
                opacities=opacities, colors=colors,
                viewmats=viewmat.unsqueeze(0), Ks=K.unsqueeze(0),
                width=WIDTH, height=HEIGHT,
            )
        
        img = render_colors[0].cpu().numpy()
        img = np.clip(img, 0, 1)
        
        # Apply simple gamma for better perceptual brightness
        # img = np.power(img, 1.0 / 1.8)  # slight gamma
        
        fp = str(FRAME_DIR / f"frame_{i:04d}.png")
        Image.fromarray((img * 255).astype(np.uint8)).save(fp)
        frame_files.append(fp)
        
        if (i + 1) % 40 == 0:
            alpha_mean = alphas[0].cpu().numpy().mean()
            print(f"  {i+1}/{NUM_FRAMES} (r={radius:.1f}, a_mean={alpha_mean:.3f}, "
                  f"rgb_mean={img.mean():.3f})")
    
    # ── Encode ──
    print(f"\nEncoding {OUT_VIDEO}...")
    ok = False
    
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        result = subprocess.run([
            ff, "-y", "-framerate", str(FPS),
            "-i", str(FRAME_DIR / "frame_%04d.png"),
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p",
            str(OUT_VIDEO)
        ], capture_output=True, text=True, timeout=120)
        ok = result.returncode == 0 and OUT_VIDEO.exists()
        if ok:
            print("  ffmpeg: OK")
        else:
            print(f"  ffmpeg: {result.stderr[:200]}")
    except Exception as e:
        print(f"  ffmpeg error: {e}")
    
    if not ok:
        try:
            import imageio.v2 as iio
            w = iio.get_writer(str(OUT_VIDEO), fps=FPS, quality=8, macro_block_size=1)
            for f in frame_files:
                w.append_data(iio.imread(f))
            w.close()
            ok = OUT_VIDEO.exists()
            if ok:
                print("  imageio: OK")
        except Exception as e:
            print(f"  imageio error: {e}")
    
    # Cleanup
    for f in frame_files:
        try:
            os.remove(f)
        except:
            pass
    try:
        FRAME_DIR.rmdir()
    except:
        pass
    
    if ok:
        size_mb = OUT_VIDEO.stat().st_size / 1024**2
        print(f"\n✅ DONE: {OUT_VIDEO}")
        print(f"   {size_mb:.1f} MB, {NUM_FRAMES}f, {WIDTH}x{HEIGHT}@{FPS}fps")
    else:
        print("\n❌ Failed!")


if __name__ == "__main__":
    main()
