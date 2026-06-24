#!/usr/bin/env python3
"""可视化前景模型重建质量：boosted rendering + GT对比（匹配insert脚本参数）"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from PIL import Image
import pycolmap

BASE = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3"
COLMAP_DIR = f"{BASE}/object_a_recon_v2/colmap_sparse/1"
GT_IMAGE_DIR = f"{BASE}/object_a_recon_v2/images"

device = torch.device("cuda:1")

# ============================================================
# Load COLMAP
# ============================================================
print("Loading COLMAP...")
recon = pycolmap.Reconstruction(COLMAP_DIR)
print(f"  {len(recon.images)} images, {len(recon.cameras)} cameras")

cam_list = []
for img_id in sorted(recon.images.keys()):
    img = recon.images[img_id]
    if not img.has_pose:
        continue
    cam_obj = recon.cameras[img.camera_id]
    c2w_34 = img.cam_from_world().matrix()
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :] = c2w_34
    w2c = np.linalg.inv(c2w)

    mn = cam_obj.model_name.upper()
    if 'PINHOLE' in mn or 'OPENCV' in mn:
        fx, fy = cam_obj.focal_length_x, cam_obj.focal_length_y
        cx, cy = cam_obj.principal_point_x, cam_obj.principal_point_y
    elif 'SIMPLE' in mn:
        fx = fy = cam_obj.focal_length
        cx, cy = cam_obj.principal_point_x, cam_obj.principal_point_y
    else:
        fx, fy = cam_obj.focal_length_x, cam_obj.focal_length_y
        cx, cy = cam_obj.principal_point_x, cam_obj.principal_point_y

    cam_list.append({
        'w2c': w2c.astype(np.float32),
        'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
        'W': int(cam_obj.width), 'H': int(cam_obj.height),
        'name': img.name,
    })
print(f"  {len(cam_list)} registered views")

# ============================================================
# Load PLY with boosting (matching insert_object_a.py)
# ============================================================
def load_ply_boosted(path, device, opacity_boost=2.5, rgb_boost=1.3):
    ply = PlyData.read(path)
    verts = ply['vertex']
    N = len(verts.data)
    xyz = np.stack([verts['x'], verts['y'], verts['z']], axis=1).astype(np.float32)
    rgb = np.stack([verts['red'], verts['green'], verts['blue']], axis=1).astype(np.float32) / 255.0
    op = verts['opacity'].copy().astype(np.float32)
    sc = np.stack([verts[f'scale_{i}'] for i in range(3)], axis=1).astype(np.float32)
    ro = np.stack([verts[f'rot_{i}'] for i in range(4)], axis=1).astype(np.float32)
    ro = ro / np.linalg.norm(ro, axis=-1, keepdims=True)

    # Boost (matching insert script)
    op = np.clip(op * opacity_boost, 0, 1)
    rgb = np.clip(rgb * rgb_boost, 0, 1)

    means = torch.tensor(xyz, dtype=torch.float32, device=device)
    colors = torch.tensor(rgb, dtype=torch.float32, device=device)
    opacities = torch.tensor(op, dtype=torch.float32, device=device)
    scales = torch.tensor(sc, dtype=torch.float32, device=device)
    quats = torch.tensor(ro, dtype=torch.float32, device=device)
    quats = F.normalize(quats, dim=-1)
    scales = torch.clamp(scales, max=20.0)
    return means, colors, opacities, scales, quats, N

# ============================================================
# Render
# ============================================================
from gsplat.rendering import rasterization

def render_view(means, quats, scales, opacities, colors, cam, bg):
    w2c = torch.from_numpy(cam['w2c']).float().unsqueeze(0).to(device)
    K = torch.tensor([[cam['fx'], 0, cam['cx']],
                      [0, cam['fy'], cam['cy']],
                      [0, 0, 1]], device=device).float().unsqueeze(0)
    with torch.no_grad():
        render_colors, render_alphas, meta = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=w2c, Ks=K,
            width=cam['W'], height=cam['H'],
            packed=False, absgrad=False,
            backgrounds=bg.unsqueeze(0),
        )
    return render_colors[0].cpu().numpy(), render_alphas[0].cpu().numpy().squeeze(-1)  # (H,W)

# ============================================================
# Main
# ============================================================
models = {
    'fg_p50_boosted': (f"{BASE}/object_a_recon_v2/filtered/fg_p50.ply", 2.5, 1.3),
    'fg_p40_boosted': (f"{BASE}/object_a_recon_v2/filtered/fg_p40.ply", 2.5, 1.3),
    'fg_full_boosted': (f"{BASE}/object_a_recon_v2/3dgs_output/model.ply", 2.5, 1.3),
}

print("\n" + "="*60)
print("Rendering BOOSTED foreground models for quality assessment")
print("="*60)

n_views = len(cam_list)
step = max(1, n_views // 8)
view_indices = list(range(0, n_views, step))[:8]

# Try two backgrounds: white and dark
for bg_name, bg_val in [("white", [1.0, 1.0, 1.0]), ("gray", [0.5, 0.5, 0.5])]:
    bg_color = torch.tensor(bg_val, device=device)
    
    for model_name, (ply_path, op_boost, rgb_boost) in models.items():
        if not os.path.exists(ply_path):
            print(f"  SKIP {model_name}: not found")
            continue
        
        print(f"\n{'='*40}")
        print(f"Model: {model_name} (bg={bg_name})")
        means, colors, opacities, scales, quats, N = load_ply_boosted(ply_path, device, op_boost, rgb_boost)
        print(f"  {N} gaussians, op_boost={op_boost}, rgb_boost={rgb_boost}")
        print(f"  op: min={opacities.min().item():.4f} max={opacities.max().item():.4f} mean={opacities.mean().item():.4f}")
        print(f"  rgb: mean=({colors[:,0].mean().item():.3f},{colors[:,1].mean().item():.3f},{colors[:,2].mean().item():.3f})")
        
        out_dir = f"{BASE}/visualize_foreground/{model_name}_{bg_name}"
        os.makedirs(out_dir, exist_ok=True)
        
        renders = []
        gt_images = []
        
        for vi in view_indices:
            cam = cam_list[vi]
            img_arr, alpha = render_view(means, quats, scales, opacities, colors, cam, bg_color)
            img_arr = (img_arr.clip(0, 1) * 255).astype(np.uint8)
            renders.append(img_arr)
            
            gt_path = os.path.join(GT_IMAGE_DIR, cam['name'])
            if os.path.exists(gt_path):
                gt_img = Image.open(gt_path).convert('RGB')
                gt_img = gt_img.resize((cam['W'], cam['H']), Image.LANCZOS)
                gt_images.append(np.array(gt_img))
            else:
                gt_images.append(None)
            
            # Quick stats
            alpha_binary = (alpha > 0.01)
            if alpha_binary.sum() > 0:
                obj_pixels = img_arr[alpha_binary]  # (N, 3)
                print(f"  View {vi}: visible={alpha_binary.sum()}/{N}, obj_RGB=({obj_pixels[:,0].mean():.0f},{obj_pixels[:,1].mean():.0f},{obj_pixels[:,2].mean():.0f})")
            else:
                print(f"  View {vi}: NO VISIBLE PIXELS!")
            
            Image.fromarray(img_arr).save(f"{out_dir}/render_{vi:02d}.png")
        
        # Comparison grid
        if any(g is not None for g in gt_images):
            max_h = max(r.shape[0] for r in renders)
            max_w = max(r.shape[1] for r in renders)
            grid = np.ones((len(view_indices) * (max_h + 10), 2 * (max_w + 10), 3), dtype=np.uint8) * 200
            for i in range(len(view_indices)):
                y0 = i * (max_h + 10)
                if gt_images[i] is not None:
                    gh, gw = gt_images[i].shape[:2]
                    grid[y0:y0+gh, 0:gw] = gt_images[i]
                rh, rw = renders[i].shape[:2]
                grid[y0:y0+rh, (max_w+10):(max_w+10+rw)] = renders[i]
            Image.fromarray(grid).save(f"{out_dir}/comparison_grid.png")
            print(f"  Saved: {out_dir}/comparison_grid.png")
        
        # Render grid
        n_cols = 4
        n_rows = (len(renders) + n_cols - 1) // n_cols
        max_h = max(r.shape[0] for r in renders)
        max_w = max(r.shape[1] for r in renders)
        rgrid = np.ones((n_rows * max_h, n_cols * max_w, 3), dtype=np.uint8) * 128
        for i, img in enumerate(renders):
            r, c = i // n_cols, i % n_cols
            h, w = img.shape[:2]
            rgrid[r*max_h:r*max_h+h, c*max_w:c*max_w+w] = img
        Image.fromarray(rgrid).save(f"{out_dir}/render_grid.png")
        print(f"  Saved: {out_dir}/render_grid.png")

print("\nDone! Output: visualize_foreground/")
