#!/usr/bin/env python3
"""Test gsplat color handling with SH_C0 correction"""
import torch, numpy as np, math, sys
from plyfile import PlyData
from gsplat.rendering import rasterization
from PIL import Image
import torch.nn.functional as F

hw3 = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3"
merged = f"{hw3}/fusion_output/merged_scene.ply"
device = "cuda:1"

SH_C0 = 0.28209479177387814
INV_SH_C0 = 1.0 / SH_C0

# Load PLY
ply = PlyData.read(merged)
v = ply['vertex']
means3D = torch.tensor(np.stack([v['x'], v['y'], v['z']], axis=-1), dtype=torch.float32, device=device)

fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=-1), dtype=torch.float32, device=device)

# Color variants
color_variants = {
    "1_original": fdc.clamp(0, 1),
    "2_original_boost15": (fdc * 1.5).clamp(0, 1),
    "3_div_SHC0": (fdc * INV_SH_C0).clamp(0, 1),
    "4_div_SHC0_boost": (fdc * INV_SH_C0 * 1.3).clamp(0, 1),
    "5_raw_fdc": fdc,
}

opacities = torch.tensor(v['opacity'], dtype=torch.float32, device=device).squeeze(-1)
scales = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1), dtype=torch.float32, device=device).clamp(max=10.0)
quats = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1), dtype=torch.float32, device=device)
quats = F.normalize(quats, dim=-1)

# Camera
lookat = np.array([0.5, 0.5, 1.7])
fov, W, H = 70, 960, 540
focal = 0.5 * W / math.tan(0.5 * math.radians(fov))
K = torch.tensor([[focal, 0, W/2], [0, focal, H/2], [0, 0, 1]], dtype=torch.float32, device=device)

radius, angle, height = 12, math.radians(45), 5.0
cam_center = np.array([lookat[0] + radius * math.cos(angle),
                        lookat[1] + radius * math.sin(angle),
                        lookat[2] + height])
view_dir = lookat - cam_center
view_dir = view_dir / np.linalg.norm(view_dir)
up = np.array([0, 0, 1])
right = np.cross(view_dir, up)
right = right / np.linalg.norm(right)
cam_up = np.cross(right, view_dir)
cam_up = cam_up / np.linalg.norm(cam_up)
R = np.stack([right, cam_up, view_dir], axis=1).T
t = -R @ cam_center

viewmat = torch.eye(4, dtype=torch.float32, device=device)
viewmat[:3, :3] = torch.tensor(R, dtype=torch.float32, device=device)
viewmat[:3, 3] = torch.tensor(t, dtype=torch.float32, device=device)

# Render all
for name, clrs in color_variants.items():
    with torch.no_grad():
        render, alphas, _ = rasterization(
            means=means3D, quats=quats, scales=scales,
            opacities=opacities, colors=clrs,
            viewmats=viewmat.unsqueeze(0), Ks=K.unsqueeze(0),
            width=W, height=H,
        )
    img = render[0].cpu().numpy()
    img_clamped = np.clip(img, 0, 1)
    alpha = alphas[0].cpu().numpy()
    print(f"\n{name}:")
    print(f"  Raw RGB: [{img.min():.4f}, {img.max():.4f}] mean={img.mean():.4f}")
    print(f"  Clamped: [{img_clamped.min():.4f}, {img_clamped.max():.4f}] mean={img_clamped.mean():.4f}")
    print(f"  Alpha: [{alpha.min():.4f}, {alpha.max():.4f}] mean={alpha.mean():.4f}")
    
    out_path = f"{hw3}/fusion_output/test_{name}.png"
    Image.fromarray((img_clamped * 255).astype(np.uint8)).save(out_path)
    print(f"  → {out_path}")

print("\nDone!")
