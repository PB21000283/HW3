#!/usr/bin/env python3
"""正确渲染：从 PyTorch checkpoint 加载，应用正确的激活函数"""
import struct, os, numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT_DIR = BASE / "output_apple_fixed/visualization"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda")

# ============================================================
# 1. Load PyTorch checkpoint (NOT PLY!)
# ============================================================
print("Loading final_model.pt...")
ckpt = torch.load(str(BASE / "output_apple_fixed/final_model.pt"), map_location="cpu", weights_only=True)

means = ckpt['means'].to(DEVICE)
sh_features = ckpt['sh_features'].to(DEVICE)  # [N, 1, 3] raw SH DC
scales_raw = ckpt['scales'].to(DEVICE)          # log(scales)
quats_raw = ckpt['quats'].to(DEVICE)
opacities_raw = ckpt['opacities'].to(DEVICE)    # logit(opacity)

N = means.shape[0]
print(f"Gaussians: {N}")

# Apply activations (same as training)
scales = torch.exp(scales_raw)
opacities = torch.sigmoid(opacities_raw).squeeze(-1)
quats = F.normalize(quats_raw, dim=-1)

# CRITICAL: colors need sigmoid activation (SH DC)
# sh_features shape: [N, 1, 3] -> sigmoid -> [N, 3]
colors = torch.sigmoid(sh_features[:, 0, :])  # DC component

print(f"Means range: [{means.min().item():.3f}, {means.max().item():.3f}]")
print(f"Colors range (after sigmoid): [{colors.min().item():.4f}, {colors.max().item():.4f}]")
print(f"  Mean per channel: R={colors[:,0].mean():.4f}, G={colors[:,1].mean():.4f}, B={colors[:,2].mean():.4f}")
print(f"Scales range (after exp): [{scales.min().item():.4f}, {scales.max().item():.4f}]")
print(f"  Mean: {scales.mean(dim=0)}")
print(f"Opacities range (after sigmoid): [{opacities.min().item():.4f}, {opacities.max().item():.4f}]")
print(f"  Mean: {opacities.mean().item():.4f}")

# ============================================================
# 2. Load COLMAP cameras
# ============================================================
def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            cid, mid, w, h = struct.unpack("<iiQQ", fid.read(24))
            np_ = {0:3,1:4,2:4,3:5,4:8,5:8}.get(mid,0)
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
                if c == b"\x00" or not c: break
                name += c
            name = name.decode("ascii", errors="replace")
            n2d = struct.unpack("<Q", fid.read(8))[0]
            fid.seek(n2d*24, 1)
            images[img_id] = dict(id=img_id, qvec=np.array([qw,qx,qy,qz]), tvec=np.array([tx,ty,tz]), camera_id=cam_id, name=name)
    return images

COLMAP_DIR = BASE / "object_a_recon/colmap_sparse/0"
cameras = read_cameras_binary(str(COLMAP_DIR / "cameras.bin"))
images = read_images_binary(str(COLMAP_DIR / "images.bin"))
IMAGE_DIR = BASE / "object_a_recon/images"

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
    cam_list.append(dict(w2c=w2c, fx=fx, fy=fy, cx=cx, cy=cy,
                          W=cam['width'], H=cam['height'], name=img['name']))

print(f"Total cameras: {len(cam_list)}")

# ============================================================
# 3. Render comparison
# ============================================================
from gsplat.rendering import rasterization
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SELECTED = [0, 30, 60, 90, 120, 147]
fig, axes = plt.subplots(6, 3, figsize=(18, 36))

for row, cam_idx in enumerate(SELECTED):
    cam = cam_list[cam_idx]
    W, H = cam['W'], cam['H']
    
    K = torch.tensor([[cam['fx'], 0, cam['cx']],
                       [0, cam['fy'], cam['cy']],
                       [0, 0, 1]], device=DEVICE)
    w2c = torch.from_numpy(cam['w2c']).to(DEVICE)
    
    with torch.no_grad():
        out, alpha, _ = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=w2c.unsqueeze(0), Ks=K.unsqueeze(0),
            width=W, height=H, packed=False)

    render = out[0].cpu().numpy()
    render = np.clip(render, 0, 1)
    
    # Load GT
    gt_path = IMAGE_DIR / cam['name']
    if not gt_path.exists():
        for ext in ['.jpg', '.png', '.JPG', '.PNG']:
            alt = IMAGE_DIR / (Path(cam['name']).stem + ext)
            if alt.exists():
                gt_path = alt
                break
    gt = np.array(Image.open(gt_path).convert('RGB')) / 255.0
    
    mse = np.mean((render - gt) ** 2)
    psnr = -10 * np.log10(mse) if mse > 0 else 99
    
    alpha_np = alpha[0,0].cpu().numpy()
    
    print(f"Camera {cam_idx} ({cam['name']}): render_mean={render.mean():.4f}, "
          f"gt_mean={gt.mean():.4f}, alpha_mean={alpha_np.mean():.4f}, PSNR={psnr:.2f}")
    
    axes[row, 0].imshow(gt)
    axes[row, 0].set_title(f'GT: {cam["name"]}')
    axes[row, 1].imshow(render)
    axes[row, 1].set_title(f'Render (PSNR={psnr:.1f})')
    axes[row, 2].imshow(alpha_np, cmap='viridis')
    axes[row, 2].set_title(f'Alpha (mean={alpha_np.mean():.3f})')
    for ax in axes[row]:
        ax.axis('off')

fig.suptitle('CORRECTED Render vs GT (sigmoid on sh_features)', fontsize=16, fontweight='bold')
plt.tight_layout()
cmp_path = str(OUT_DIR / "corrected_comparison.png")
fig.savefig(cmp_path, dpi=100, bbox_inches='tight')
plt.close()
print(f"\nSaved: {cmp_path}")

# ============================================================
# 4. Save best single renders
# ============================================================
print(f"\nSaving individual renders...")
for i, cam_idx in enumerate(SELECTED):
    cam = cam_list[cam_idx]
    W_out, H_out = 640, 640
    scale_x = W_out / cam['W']
    scale_y = H_out / cam['H']
    K_sq = torch.tensor([[cam['fx']*scale_x, 0, cam['cx']*scale_x],
                          [0, cam['fy']*scale_y, cam['cy']*scale_y],
                          [0, 0, 1]], device=DEVICE)
    w2c = torch.from_numpy(cam['w2c']).to(DEVICE)
    
    with torch.no_grad():
        out, _, _ = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=w2c.unsqueeze(0), Ks=K_sq.unsqueeze(0),
            width=W_out, height=H_out, packed=False)
    
    render = out[0].cpu().numpy()
    render = np.clip(render, 0, 1)
    out_path = str(OUT_DIR / f"corrected_view_{i:02d}_{cam['name']}")
    Image.fromarray((render*255).astype(np.uint8)).save(out_path)
    print(f"  {out_path} (mean={render.mean():.4f})")

# ============================================================
# 5. Also save a combined grid (640x640, 2x3)
# ============================================================
print(f"\nCreating combined grid...")
grid = np.zeros((2*640, 3*640, 3), dtype=np.float32)
for i, cam_idx in enumerate(SELECTED):
    cam = cam_list[cam_idx]
    W_out, H_out = 640, 640
    scale_x = W_out / cam['W']
    scale_y = H_out / cam['H']
    K_sq = torch.tensor([[cam['fx']*scale_x, 0, cam['cx']*scale_x],
                          [0, cam['fy']*scale_y, cam['cy']*scale_y],
                          [0, 0, 1]], device=DEVICE)
    w2c = torch.from_numpy(cam['w2c']).to(DEVICE)
    
    with torch.no_grad():
        out, _, _ = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=w2c.unsqueeze(0), Ks=K_sq.unsqueeze(0),
            width=W_out, height=H_out, packed=False)
    
    render = out[0].cpu().numpy()
    render = np.clip(render, 0, 1)
    r, c = i // 3, i % 3
    grid[r*640:(r+1)*640, c*640:(c+1)*640] = render

grid_uint8 = (np.clip(grid, 0, 1) * 255).astype(np.uint8)
grid_path = str(OUT_DIR / "corrected_multiview_grid.png")
Image.fromarray(grid_uint8).save(grid_path)
print(f"  {grid_path}")

print("\n✅ Done! Corrected renders with sigmoid activation.")
