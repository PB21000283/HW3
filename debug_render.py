#!/usr/bin/env python3
"""3DGS roaming renderer - debug version"""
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
OUT_VIDEO = BASE / "fusion_output" / "roaming_3dgs.mp4"
DEVICE = "cuda:1"
WIDTH, HEIGHT = 960, 540
NUM_FRAMES = 240
FPS = 24

def load_ply(ply_path, device):
    ply = PlyData.read(str(ply_path))
    v = ply['vertex']
    
    means3D = torch.tensor(np.stack([v['x'], v['y'], v['z']], axis=-1), dtype=torch.float32, device=device)
    N = means3D.shape[0]
    
    # f_dc values: check if they're raw SH or post-sigmoid colors
    f0 = np.asarray(v['f_dc_0'])
    f1 = np.asarray(v['f_dc_1'])
    f2 = np.asarray(v['f_dc_2'])
    fdc = torch.tensor(np.stack([f0, f1, f2], axis=-1), dtype=torch.float32, device=device)
    
    # Try direct clamp (these look like direct RGB values based on analysis)
    colors = fdc.clamp(0.0, 1.0)
    print(f"  f_dc raw: [{f0.min():.4f},{f0.max():.4f}] [{f1.mean():.4f}]")
    print(f"  Colors (clamp): [{colors.min():.4f}, {colors.max():.4f}] mean={colors.mean():.4f}")
    
    opacities = torch.tensor(v['opacity'], dtype=torch.float32, device=device)
    if opacities.dim() == 2:
        opacities = opacities.squeeze(-1)
    print(f"  Opacity: [{opacities.min():.4f}, {opacities.max():.4f}] mean={opacities.mean():.4f}")
    
    scales = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1), dtype=torch.float32, device=device)
    scales = torch.clamp(scales, max=10.0)
    print(f"  Scales: [{scales.min():.4f}, {scales.max():.4f}] mean={scales.mean():.4f}")
    
    quats = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1), dtype=torch.float32, device=device)
    quats = F.normalize(quats, dim=-1)
    
    return means3D, colors, opacities, scales, quats, N

def main():
    print("=" * 60)
    print("3DGS Debug Renderer")
    print("=" * 60)
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading: {PLY_PATH}")
    means3D, colors, opacities, scales, quats, N = load_ply(PLY_PATH, DEVICE)
    
    centroid = means3D.mean(dim=0).cpu().numpy()
    print(f"Centroid: {centroid}, N={N}")
    
    # Test: render ONE frame and check output
    lookat = np.array([0.5, 0.5, 1.7])
    cam_center = np.array([10.0, 5.0, 6.0])
    
    view = lookat - cam_center
    view = view / np.linalg.norm(view)
    up = np.array([0, 0, 1])
    right = np.cross(view, up)
    right = right / np.linalg.norm(right)
    new_up = np.cross(right, view)
    new_up = new_up / np.linalg.norm(new_up)
    
    R = np.stack([right, new_up, view], axis=1).T  # +Z = lookat direction (CV convention)
    t = -R @ cam_center
    
    viewmat = torch.eye(4, dtype=torch.float32, device=DEVICE)
    viewmat[:3, :3] = torch.tensor(R, dtype=torch.float32, device=DEVICE)
    viewmat[:3, 3] = torch.tensor(t, dtype=torch.float32, device=DEVICE)
    
    fov = 70
    focal = 0.5 * WIDTH / np.tan(0.5 * np.radians(fov))
    K = torch.tensor([[focal, 0, WIDTH/2], [0, focal, HEIGHT/2], [0, 0, 1]], dtype=torch.float32, device=DEVICE)
    
    print(f"\nTest render: cam={cam_center}, lookat={lookat}, fov={fov}")
    print(f"View matrix:\n{viewmat.cpu().numpy()}")
    
    with torch.no_grad():
        render_colors, alphas, meta = rasterization(
            means=means3D, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=viewmat.unsqueeze(0), Ks=K.unsqueeze(0),
            width=WIDTH, height=HEIGHT,
        )
    img = render_colors[0].cpu().numpy()
    a = alphas[0,0].cpu().numpy()
    print(f"Render: min={img.min():.4f}, max={img.max():.4f}, mean={img.mean():.4f}")
    print(f"Alpha:  min={a.min():.4f}, max={a.max():.4f}, mean={a.mean():.4f}, nonzero={(a>0).mean()*100:.1f}%")
    
    out = str(BASE / "fusion_output" / "debug_render.png")
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(out)
    print(f"Saved: {out}")

if __name__ == "__main__":
    main()
