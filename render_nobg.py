#!/usr/bin/env python3
"""渲染去背景的苹果重建 — 空间密度裁剪 + 正确激活"""
import struct, os, numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
COLMAP_DIR = BASE / "object_a_recon/colmap_sparse/0"
IMAGE_DIR = BASE / "object_a_recon/images"
OUT_DIR = BASE / "output_apple_fixed/visualization_nobg"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === 1. Load checkpoint with correct activations ===
print("Loading checkpoint...")
ckpt = torch.load(str(BASE / "output_apple_fixed/final_model.pt"), map_location="cpu", weights_only=True)

means = ckpt['means']                 # [N, 3] raw
scales_raw = ckpt['scales']           # [N, 3] log
quats_raw = ckpt['quats']             # [N, 4] raw
opacities_raw = ckpt['opacities']     # [N, 1] raw logit
sh_features = ckpt['sh_features']     # [N, 1, 3] raw SH

N_total = means.shape[0]
print(f"Total Gaussians: {N_total}")

# Apply activations
opacities = torch.sigmoid(opacities_raw).squeeze(-1)  # [N]
scales = torch.exp(scales_raw)
colors = torch.sigmoid(sh_features.squeeze(1))
quats = F.normalize(quats_raw)

# === 2. Spatial density-based background removal ===
print("\n=== Background removal ===")
means_np = means.numpy()
opac_np = opacities.numpy()

valid = opac_np > 0.01
m = means_np[valid]

tree = cKDTree(m)
k = 10
dist_k, _ = tree.query(m, k=k+1)
avg_dist = np.mean(dist_k[:, 1:], axis=1)

# Use top 20 densest points to find apple core
densest_idx = np.argsort(avg_dist)[:20]
apple_center = m[densest_idx].mean(axis=0)
# Core radius from these 20 points
core_dists = np.sqrt(np.sum((m[densest_idx] - apple_center)**2, axis=1))
core_radius = np.max(core_dists)

print(f"Apple center: {apple_center}")
print(f"Core radius ({len(densest_idx)} densest pts): {core_radius:.3f}")

# Crop radius = core_radius + tight margin
CROP_R = core_radius + 1.5

all_dists = np.sqrt(np.sum((means_np - apple_center)**2, axis=1))
crop_mask = all_dists < CROP_R

print(f"Crop radius: {CROP_R:.3f}")
print(f"Kept {crop_mask.sum()}/{N_total} gaussians ({100*crop_mask.sum()/N_total:.1f}%)")

cropped = means_np[crop_mask]
if cropped.shape[0] > 0:
    print(f"  X: [{cropped[:,0].min():.2f}, {cropped[:,0].max():.2f}]")
    print(f"  Y: [{cropped[:,1].min():.2f}, {cropped[:,1].max():.2f}]")
    print(f"  Z: [{cropped[:,2].min():.2f}, {cropped[:,2].max():.2f}]")

# Apply crop
means_f = means[crop_mask].to(DEVICE)
scales_f = scales[crop_mask].to(DEVICE)
quats_f = quats[crop_mask].to(DEVICE)
opacities_f = opacities[crop_mask].to(DEVICE)
colors_f = colors[crop_mask].to(DEVICE)

# === 3. Read COLMAP cameras (efficient binary parsing) ===
def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            cid, mid, w, h = struct.unpack("<iiQQ", fid.read(24))
            np_ = {0:4, 1:4, 2:4, 3:5, 4:5, 5:6, 6:6, 7:7, 8:8, 9:9, 10:10, 11:11}[mid]
            params = np.array(struct.unpack("<"+"d"*np_, fid.read(np_*8)))
            cameras[cid] = dict(id=cid, model={0:"SIMPLE_PINHOLE",1:"PINHOLE"}.get(mid,"?"), width=w, height=h, params=params)
    return cameras

def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack("<idddddddi", fid.read(64))
            name = b""
            while True:
                c = fid.read(1)
                if c == b"\x00" or not c:
                    break
                name += c
            name = name.decode("ascii", errors="replace")
            n2d = struct.unpack("<Q", fid.read(8))[0]
            fid.seek(n2d*24, 1)  # skip 2D points
            images[img_id] = dict(id=img_id, qvec=np.array([qw,qx,qy,qz]), tvec=np.array([tx,ty,tz]), camera_id=cam_id, name=name)
    return images

print("\nLoading cameras...")
cameras = read_cameras_binary(str(COLMAP_DIR / "cameras.bin"))
images = read_images_binary(str(COLMAP_DIR / "images.bin"))
print(f"  {len(cameras)} cameras, {len(images)} images")

# Build camera list
cam_list = []
for img_id in sorted(images.keys()):
    img = images[img_id]
    cam = cameras[img['camera_id']]
    qw, qx, qy, qz = img['qvec']
    R = np.array([
        [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
        [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
        [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
    ], dtype=np.float32)
    t = img['tvec'].astype(np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3,:3] = R
    w2c[:3,3] = t
    if cam['model'] in ['PINHOLE','SIMPLE_PINHOLE']:
        fx = float(cam['params'][0])
        fy = float(cam['params'][0]) if cam['model']=='SIMPLE_PINHOLE' else float(cam['params'][1])
        cx = float(cam['params'][1]) if cam['model']=='SIMPLE_PINHOLE' else float(cam['params'][2])
        cy = float(cam['params'][2]) if cam['model']=='SIMPLE_PINHOLE' else float(cam['params'][3])
    else:
        fx = fy = float(cam['params'][0])
        cx, cy = cam['width']/2, cam['height']/2
    cam_list.append(dict(w2c=w2c, fx=fx, fy=fy, cx=cx, cy=cy, W=cam['width'], H=cam['height'], name=img['name']))

print(f"Total views: {len(cam_list)}")

# === 4. Render all views ===
from gsplat.rendering import rasterization
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

renders = []
gt_list = []

print("\nRendering...")
for cam in cam_list:
    W, H = cam['W'], cam['H']
    K = torch.tensor([[cam['fx'], 0, cam['cx']],
                       [0, cam['fy'], cam['cy']],
                       [0, 0, 1]], device=DEVICE)
    w2c = torch.from_numpy(cam['w2c']).to(DEVICE)
    
    with torch.no_grad():
        out, _, _ = rasterization(
            means=means_f, quats=quats_f, scales=scales_f,
            opacities=opacities_f, colors=colors_f,
            viewmats=w2c.unsqueeze(0), Ks=K.unsqueeze(0),
            width=W, height=H, packed=False,
            backgrounds=torch.ones(1, 3, device=DEVICE),
        )
    
    render_np = out.permute(1, 2, 0).cpu().numpy()
    render_np = np.clip(render_np, 0, 1)
    renders.append((cam['name'], render_np))
    
    # Load GT
    gt_path = IMAGE_DIR / cam['name']
    if gt_path.exists():
        gt = np.array(Image.open(gt_path).convert("RGB")) / 255.0
        gt_list.append(gt)

print(f"Rendered {len(renders)} views")

# === 5. Save outputs ===
print("\nSaving images...")

# Individual renders
for i, (name, rend) in enumerate(renders):
    img = Image.fromarray((rend * 255).astype(np.uint8))
    safe = name.replace('/', '_').replace('\\', '_')
    img.save(OUT_DIR / f"nobg_{i:03d}_{safe}")

# Multi-view grid (6 views)
n = len(renders)
step = max(1, n // 6)
selected = [renders[i] for i in range(0, n, step)[:6]]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for ax, (name, rend) in zip(axes.flatten(), selected):
    ax.imshow(rend)
    ax.set_title(name[:30], fontsize=8)
    ax.axis('off')
plt.suptitle("Apple Reconstruction — Background Removed", fontsize=14)
plt.tight_layout()
fig.savefig(OUT_DIR / "nobg_multiview.png", dpi=150, bbox_inches='tight')
plt.close()

# Comparison grid
n_cmp = min(6, len(renders))
step_c = max(1, n // n_cmp)
sel_cmp = [renders[i] for i in range(0, n, step_c)[:n_cmp]]
sel_gt = [gt_list[i] for i in range(0, n, step_c)[:n_cmp]] if len(gt_list) >= n_cmp else []

fig, axes = plt.subplots(2, n_cmp, figsize=(4*n_cmp, 8))
for i in range(n_cmp):
    _, rend = sel_cmp[i]
    axes[0, i].imshow(rend)
    axes[0, i].set_title("No BG", fontsize=9)
    axes[0, i].axis('off')
    
    if i < len(sel_gt):
        axes[1, i].imshow(sel_gt[i])
        axes[1, i].set_title("Original", fontsize=9)
        axes[1, i].axis('off')
plt.suptitle("Comparison: No-Background vs Original", fontsize=14)
plt.tight_layout()
fig.savefig(OUT_DIR / "nobg_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

print(f"\nDone! Output: {OUT_DIR}")
print(f"  - nobg_multiview.png")
print(f"  - nobg_comparison.png")
print(f"  - {len(renders)} individual views")
