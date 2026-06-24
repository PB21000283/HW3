#!/usr/bin/env python3
"""3DGS 融合场景漫游视频渲染 (修复版)"""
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
OUT_DIR = BASE / "fusion_output" / "gsplat_frames"
OUT_VIDEO = BASE / "fusion_output" / "roaming_3dgs_v2.mp4"
DEVICE = "cuda:1"
WIDTH, HEIGHT = 960, 540
NUM_FRAMES = 240
FPS = 24

def load_ply(ply_path, device):
    ply = PlyData.read(str(ply_path))
    v = ply['vertex']
    
    means3D = torch.tensor(np.stack([v['x'], v['y'], v['z']], axis=-1), dtype=torch.float32, device=device)
    N = means3D.shape[0]
    
    # f_dc values: use clamped direct RGB
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1), dtype=torch.float32, device=device)
    colors = fdc.clamp(0.0, 1.0)
    # Boost brightness
    colors = (colors * 1.5).clamp(0.0, 1.0)
    
    opacities = torch.tensor(v['opacity'], dtype=torch.float32, device=device)
    if opacities.dim() == 2:
        opacities = opacities.squeeze(-1)
    
    scales = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1), dtype=torch.float32, device=device)
    scales = torch.clamp(scales, max=10.0)
    
    quats = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1), dtype=torch.float32, device=device)
    quats = F.normalize(quats, dim=-1)
    
    return means3D, colors, opacities, scales, quats, N

def look_at(cam_center, lookat, up=np.array([0, 0, 1])):
    """Build world-to-camera view matrix (CV convention: +Z forward)"""
    view_dir = lookat - cam_center
    view_dir = view_dir / np.linalg.norm(view_dir)
    right = np.cross(view_dir, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, view_dir)
    cam_up = cam_up / np.linalg.norm(cam_up)
    
    R = np.stack([right, cam_up, view_dir], axis=1).T  # world-to-camera rotation
    t = -R @ cam_center
    
    viewmat = torch.eye(4, dtype=torch.float32, device=DEVICE)
    viewmat[:3, :3] = torch.tensor(R, dtype=torch.float32, device=DEVICE)
    viewmat[:3, 3] = torch.tensor(t, dtype=torch.float32, device=DEVICE)
    return viewmat

def make_K(fov_deg, W, H):
    focal = 0.5 * W / np.tan(0.5 * np.radians(fov_deg))
    return torch.tensor([[focal, 0, W/2], [0, focal, H/2], [0, 0, 1]], dtype=torch.float32, device=DEVICE)

def main():
    print("=" * 60)
    print("3DGS Fusion Scene Roaming Renderer")
    print("=" * 60)
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading: {PLY_PATH}")
    means3D, colors, opacities, scales, quats, N = load_ply(PLY_PATH, DEVICE)
    centroid = means3D.mean(dim=0).cpu().numpy()
    print(f"  {N} Gaussians, centroid: {centroid}")
    print(f"  Colors: [{colors.min():.4f}, {colors.max():.4f}]")
    
    lookat = np.array([0.5, 0.5, 1.7])
    K = make_K(70, WIDTH, HEIGHT)
    
    # Multi-orbit camera path
    radius_start = 25.0
    radius_end = 10.0
    elevation = 8.0
    
    frame_files = []
    print(f"\nRendering {NUM_FRAMES} frames...")
    
    for i in range(NUM_FRAMES):
        t = i / NUM_FRAMES
        angle = 2 * np.pi * t
        
        # Varying radius for dynamic flythrough
        radius = radius_start - (radius_start - radius_end) * np.abs(np.sin(np.pi * t))
        
        # Helix path with elevation variation
        elev = elevation + 6 * np.sin(2 * np.pi * t * 0.7)
        elev_rad = np.radians(elev)
        
        cam_x = lookat[0] + radius * np.cos(angle)
        cam_y = lookat[1] + radius * np.sin(angle)
        cam_z = lookat[2] + radius * np.sin(elev_rad)
        
        cam_center = np.array([cam_x, cam_y, cam_z])
        viewmat = look_at(cam_center, lookat)
        
        with torch.no_grad():
            render_colors, alphas, _ = rasterization(
                means=means3D, quats=quats, scales=scales,
                opacities=opacities, colors=colors,
                viewmats=viewmat.unsqueeze(0), Ks=K.unsqueeze(0),
                width=WIDTH, height=HEIGHT,
            )
        img = render_colors[0].cpu().numpy()
        img = np.clip(img, 0, 1)
        
        fp = str(OUT_DIR / f"frame_{i:04d}.png")
        Image.fromarray((img * 255).astype(np.uint8)).save(fp)
        frame_files.append(fp)
        
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{NUM_FRAMES} (r={radius:.1f})")
    
    # Encode video
    print(f"\nEncoding {OUT_VIDEO}...")
    ok = False
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([
            ff, "-y", "-framerate", str(FPS),
            "-i", str(OUT_DIR / "frame_%04d.png"),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", str(OUT_VIDEO)
        ], capture_output=True, timeout=120)
        ok = OUT_VIDEO.exists()
    except Exception as e:
        print(f"  ffmpeg error: {e}")
    
    if not ok:
        try:
            import imageio.v2 as iio
            w = iio.get_writer(str(OUT_VIDEO), fps=FPS, quality=8)
            for f in frame_files:
                w.append_data(iio.imread(f))
            w.close()
            ok = True
        except Exception as e:
            print(f"  imageio error: {e}")
    
    for f in frame_files:
        try: os.remove(f)
        except: pass
    try: os.rmdir(str(OUT_DIR))
    except: pass
    
    if ok:
        print(f"  Done: {OUT_VIDEO} ({OUT_VIDEO.stat().st_size/1024/1024:.1f} MB)")
    else:
        print("  Failed to encode video!")
    
    print("Done!")

if __name__ == "__main__":
    main()
