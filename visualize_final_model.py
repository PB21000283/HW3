#!/usr/bin/env python3
"""
可视化 final_model.ply — 多视角渲染 + 3D 点云投影
"""
import os, sys, struct
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
PLY_PATH = BASE / "output_apple_fixed/final_model.ply"
COLMAP_DIR = BASE / "object_a_recon/colmap_sparse/0"  # 148 cameras (used for training)
IMAGE_DIR = BASE / "object_a_recon/images"              # 242 input images
OUT_DIR = BASE / "output_apple_fixed/visualization"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ============================================================
# 1. Load PLY
# ============================================================
print(f"\n{'='*60}")
print(f"Loading PLY: {PLY_PATH}")
ply = PlyData.read(str(PLY_PATH))
verts = ply['vertex']
N = len(verts)
print(f"Gaussians: {N}")

means_np = np.stack([verts['x'], verts['y'], verts['z']], axis=1)
colors_np = np.stack([verts['red'], verts['green'], verts['blue']], axis=1) / 255.0
opacities_np = verts['opacity'].copy()
scales_np = np.stack([verts[f'scale_{i}'].copy() for i in range(3)], axis=1)
quats_np = np.stack([verts[f'rot_{i}'].copy() for i in range(4)], axis=1)

means = torch.tensor(means_np, dtype=torch.float32, device=DEVICE)
colors = torch.tensor(colors_np, dtype=torch.float32, device=DEVICE)
opacities = torch.tensor(opacities_np, dtype=torch.float32, device=DEVICE)
scales = torch.tensor(scales_np, dtype=torch.float32, device=DEVICE)
scales = torch.clamp(scales, max=10.0)
quats = torch.tensor(quats_np, dtype=torch.float32, device=DEVICE)
quats = F.normalize(quats, dim=-1)

center = means.mean(dim=0).cpu().numpy()
print(f"Center: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
print(f"Spatial extent: X[{means_np[:,0].min():.2f}, {means_np[:,0].max():.2f}] "
      f"Y[{means_np[:,1].min():.2f}, {means_np[:,1].max():.2f}] "
      f"Z[{means_np[:,2].min():.2f}, {means_np[:,2].max():.2f}]")

# ============================================================
# 2. Load COLMAP cameras
# ============================================================
def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            cid, mid, w, h = struct.unpack("<iiQQ", fid.read(24))
            md = {0:"SIMPLE_PINHOLE",1:"PINHOLE",2:"SIMPLE_RADIAL",3:"RADIAL",4:"OPENCV",5:"OPENCV_FISHEYE"}
            mname = md.get(mid, "UNKNOWN")
            np_ = {0:3,1:4,2:4,3:5,4:8,5:8}.get(mid,0)
            params = np.array(struct.unpack("<"+"d"*np_, fid.read(np_*8)))
            cameras[cid] = dict(id=cid, model=mname, width=w, height=h, params=params)
    return cameras

def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack("<idddddddi", fid.read(64))
            qvec = np.array([qw, qx, qy, qz])
            tvec = np.array([tx, ty, tz])
            name = b""
            while True:
                c = fid.read(1)
                if c == b"\x00" or not c: break
                name += c
            name = name.decode("ascii", errors="replace")
            n2d = struct.unpack("<Q", fid.read(8))[0]
            xys = np.zeros((n2d,2))
            p3d = np.zeros(n2d, dtype=np.int64)
            for j in range(n2d):
                xys[j,0], xys[j,1], p3d[j] = struct.unpack("<ddq", fid.read(24))
            images[img_id] = dict(id=img_id, qvec=qvec, tvec=tvec, camera_id=cam_id, name=name, xys=xys, point3D_ids=p3d)
    return images

print(f"\nLoading COLMAP cameras from: {COLMAP_DIR}")
cameras = read_cameras_binary(str(COLMAP_DIR / "cameras.bin"))
images = read_images_binary(str(COLMAP_DIR / "images.bin"))
print(f"Cameras: {len(cameras)}, Registered images: {len(images)}")

# Build camera list sorted by image ID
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
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3,:3] = R
    w2c[:3,3] = img['tvec'].astype(np.float32)

    if cam['model'] in ['PINHOLE','SIMPLE_PINHOLE']:
        fx = float(cam['params'][0])
        fy = float(cam['params'][0]) if cam['model']=='SIMPLE_PINHOLE' else float(cam['params'][1])
        cx = float(cam['params'][1]) if cam['model']=='SIMPLE_PINHOLE' else float(cam['params'][2])
        cy = float(cam['params'][2]) if cam['model']=='SIMPLE_PINHOLE' else float(cam['params'][3])
    else:
        fx = fy = float(cam['params'][0])
        cx, cy = float(cam['width'])/2, float(cam['height'])/2

    cam_list.append({
        'w2c': w2c, 'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
        'W': int(cam['width']), 'H': int(cam['height']),
        'name': img['name']
    })

print(f"Camera list: {len(cam_list)} views")

# ============================================================
# 3. Render selected views
# ============================================================
from gsplat.rendering import rasterization

RENDER_W, RENDER_H = 640, 640
# Select 6 evenly-spaced views
N_VIEWS = min(6, len(cam_list))
VIEW_INDICES = [int(i * len(cam_list) / N_VIEWS) for i in range(N_VIEWS)]

print(f"\n{'='*60}")
print(f"Rendering {N_VIEWS} views at {RENDER_W}x{RENDER_H}...")

render_results = []
for idx, vi in enumerate(VIEW_INDICES):
    cam = cam_list[vi]

    # Build 3x3 intrinsic matrix (pixel units) — gsplat 1.5.3
    K_3x3 = torch.tensor([
        [cam['fx'], 0, cam['cx']],
        [0, cam['fy'], cam['cy']],
        [0, 0, 1],
    ], device=DEVICE).float()

    w2c_t = torch.from_numpy(cam['w2c']).float().to(DEVICE)

    with torch.no_grad():
        out, alpha, _ = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=w2c_t.unsqueeze(0),
            Ks=K_3x3.unsqueeze(0),
            width=RENDER_W, height=RENDER_H,
            packed=False,
        )

    img_np = out[0].cpu().numpy()
    img_np = np.clip(img_np, 0, 1)
    mean_val = img_np.mean()
    print(f"  View {idx+1}/{N_VIEWS} [{vi}] ({cam['name']}): mean={mean_val:.4f} "
          f"{'✅' if mean_val > 0.005 else '❌ BLACK'}")

    render_results.append((img_np, cam['name']))

# ============================================================
# 4. Also load ground truth for comparison
# ============================================================
print(f"\n{'='*60}")
print(f"Loading ground truth images for comparison...")

gt_images = {}
if IMAGE_DIR.exists():
    for fname in sorted(os.listdir(str(IMAGE_DIR)))[:N_VIEWS]:
        img_path = IMAGE_DIR / fname
        if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            gt = Image.open(str(img_path)).convert("RGB")
            gt_images[fname] = np.array(gt) / 255.0
    print(f"Loaded {len(gt_images)} GT images")

# ============================================================
# 5. Save multi-view grid
# ============================================================
print(f"\n{'='*60}")
print(f"Creating visualization grid...")

COLS = 3
ROWS = (N_VIEWS + COLS - 1) // COLS
cell_h, cell_w = RENDER_H, RENDER_W

grid = np.ones((ROWS * cell_h + 60, COLS * cell_w, 3), dtype=np.float32) * 0.1  # dark bg

# Draw title bar
title_bar = np.ones((40, COLS * cell_w, 3), dtype=np.float32) * 0.05
grid[:40, :] = title_bar

for i, (img_np, name) in enumerate(render_results):
    r, c = i // COLS, i % COLS
    y0 = 50 + r * cell_h
    y1 = y0 + cell_h
    x0 = c * cell_w
    x1 = x0 + cell_w
    grid[y0:y1, x0:x1] = img_np

# Save as PNG
out_grid_path = str(OUT_DIR / "final_model_multiview.png")
grid_uint8 = (np.clip(grid, 0, 1) * 255).astype(np.uint8)
Image.fromarray(grid_uint8).save(out_grid_path)
print(f"Saved multiview grid: {out_grid_path}")

# ============================================================
# 6. Save individual renders
# ============================================================
for i, (img_np, name) in enumerate(render_results):
    out_path = str(OUT_DIR / f"view_{i:02d}.png")
    img_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img_uint8).save(out_path)
    print(f"  Saved: {out_path}")

# ============================================================
# 7. 3D scatter plot of Gaussian centers
# ============================================================
print(f"\n{'='*60}")
print(f"Creating 3D point cloud scatter...")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(14, 6))

    # View 1: Front (XZ plane)
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.scatter(means_np[:, 0], means_np[:, 2], c=colors_np, s=1, alpha=0.6)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Z')
    ax1.set_title('Front View (XZ)')
    ax1.set_aspect('equal')

    # View 2: Top (XY plane)
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.scatter(means_np[:, 0], means_np[:, 1], c=colors_np, s=1, alpha=0.6)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_title('Top View (XY)')
    ax2.set_aspect('equal')

    # View 3: Side (YZ plane)
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.scatter(means_np[:, 1], means_np[:, 2], c=colors_np, s=1, alpha=0.6)
    ax3.set_xlabel('Y')
    ax3.set_ylabel('Z')
    ax3.set_title('Side View (YZ)')
    ax3.set_aspect('equal')

    fig.suptitle(f'3DGS Point Cloud — {N} Gaussians', fontsize=14, fontweight='bold')
    plt.tight_layout()

    scatter_path = str(OUT_DIR / "pointcloud_scatter.png")
    fig.savefig(scatter_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved scatter plot: {scatter_path}")

except Exception as e:
    print(f"Scatter plot skipped: {e}")

# ============================================================
# 8. Summary
# ============================================================
print(f"\n{'='*60}")
print(f"✅ Visualization complete!")
print(f"Output directory: {OUT_DIR}")
print(f"Files:")
for f in sorted(os.listdir(str(OUT_DIR))):
    fsize = os.path.getsize(str(OUT_DIR / f)) / 1024
    print(f"  {f} ({fsize:.1f} KB)")
