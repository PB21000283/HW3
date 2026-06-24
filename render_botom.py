#!/usr/bin/env python3
"""渲染 Object A 3DGS 模型的多视角结果"""
import os, struct, sys
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from PIL import Image

# COLMAP readers
def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return np.array(struct.unpack(endian_character + format_char_sequence, data))

def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        num_reg = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg):
            props = read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5])
            tvec = np.array(props[5:8])
            camera_id = props[8]
            image_name = ""
            while True:
                c = fid.read(1)
                if c == b"\x00" or not c:
                    break
                image_name += c.decode("ascii", errors="replace")
            n_pts = read_next_bytes(fid, 8, "Q")[0]
            if n_pts > 0:
                _ = read_next_bytes(fid, n_pts * 24, "ddq" * n_pts)
            images[image_id] = dict(id=image_id, qvec=qvec, tvec=tvec, camera_id=camera_id, name=image_name)
    return images

def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            props = read_next_bytes(fid, 24, "iiQQ")
            camera_id, model_id = props[0], props[1]
            width, height = props[2], props[3]
            num_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8,
                         6: 12, 7: 5, 8: 4, 9: 5, 10: 12}.get(model_id, 0)
            params = read_next_bytes(fid, num_params * 8, "d" * num_params)
            cameras[camera_id] = dict(id=camera_id, model_id=model_id,
                                      width=width, height=height, params=params)
    return cameras

def qvec2rotmat(qvec):
    return np.array([
        [1-2*qvec[2]**2-2*qvec[3]**2, 2*qvec[1]*qvec[2]-2*qvec[0]*qvec[3], 2*qvec[3]*qvec[1]+2*qvec[0]*qvec[2]],
        [2*qvec[1]*qvec[2]+2*qvec[0]*qvec[3], 1-2*qvec[1]**2-2*qvec[3]**2, 2*qvec[2]*qvec[3]-2*qvec[0]*qvec[1]],
        [2*qvec[3]*qvec[1]-2*qvec[0]*qvec[2], 2*qvec[2]*qvec[3]+2*qvec[0]*qvec[1], 1-2*qvec[1]**2-2*qvec[2]**2]])

# Paths
BASE = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3"
COLMAP_DIR = f"{BASE}/object_a_recon_v2/colmap_sparse"
IMAGE_DIR = f"{BASE}/object_a_recon_v2/images"
PLY_PATH = f"{BASE}/object_a_recon_v2/3dgs_output/model.ply"
OUT_DIR = f"{BASE}/object_a_recon_v2/renders"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda:1")
bg_color = torch.tensor([1.0, 1.0, 1.0], device=device)

# Load COLMAP
print("Loading COLMAP...")
cameras = read_cameras_binary(f"{COLMAP_DIR}/cameras.bin")
images_data = read_images_binary(f"{COLMAP_DIR}/images.bin")
print(f"  {len(images_data)} registered views")

# Build camera list
cam_list = []
for img_id in sorted(images_data.keys()):
    img = images_data[img_id]
    cam = cameras[img['camera_id']]
    R = qvec2rotmat(img['qvec'])
    t = img['tvec']
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    
    if cam['model_id'] == 1:  # PINHOLE
        fx, fy = cam['params'][0], cam['params'][1]
        cx, cy = cam['params'][2], cam['params'][3]
    else:
        fx = fy = cam['params'][0]
        cx, cy = cam['params'][1], cam['params'][2]
    
    cam_list.append({
        'w2c': w2c, 'fx': fx, 'fy': fy,
        'cx': cx, 'cy': cy,
        'W': cam['width'], 'H': cam['height'],
        'name': img['name'],
    })

# Load PLY
print("Loading PLY...")
ply = PlyData.read(PLY_PATH)
verts = ply['vertex']
N = len(verts)
print(f"  {N} gaussians")

means = torch.tensor(np.stack([verts['x'], verts['y'], verts['z']], axis=1), dtype=torch.float32, device=device)
colors = torch.tensor(np.stack([verts['red'], verts['green'], verts['blue']], axis=1), dtype=torch.float32, device=device) / 255.0
opacities = torch.tensor(verts['opacity'].copy(), dtype=torch.float32, device=device)
scales = torch.tensor(np.stack([verts[f'scale_{i}'].copy() for i in range(3)], axis=1), dtype=torch.float32, device=device)
quats = torch.tensor(np.stack([verts[f'rot_{i}'].copy() for i in range(4)], axis=1), dtype=torch.float32, device=device)
quats = F.normalize(quats, dim=-1)
scales = torch.clamp(scales, max=20.0)

# Render selected views
from gsplat.rendering import rasterization

n_views = len(cam_list)
step = max(1, n_views // 8)
view_indices = list(range(0, n_views, step))[:8]

print(f"\nRendering {len(view_indices)} views...")
images = []

for i, vi in enumerate(view_indices):
    cam = cam_list[vi]
    w2c = torch.from_numpy(cam['w2c']).float().unsqueeze(0).to(device)
    
    K = torch.tensor([
        [cam['fx'], 0, cam['cx']],
        [0, cam['fy'], cam['cy']],
        [0, 0, 1],
    ], device=device).float().unsqueeze(0)
    
    with torch.no_grad():
        render_colors, render_alphas, meta = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=w2c, Ks=K,
            width=cam['W'], height=cam['H'],
            packed=False, absgrad=False,
            backgrounds=bg_color.unsqueeze(0),
        )
    
    img = render_colors[0].cpu().numpy()
    img = (img.clip(0, 1) * 255).astype(np.uint8)
    images.append(img)
    
    alphas = render_alphas[0].cpu().numpy()
    n_visible = (alphas > 0.01).sum()
    print(f"  View {vi} ({cam['name']}): {cam['W']}x{cam['H']}, {n_visible}/{N} visible")

# Save individual renders
for i, img in enumerate(images):
    Image.fromarray(img).save(f"{OUT_DIR}/view_{i:02d}.png")

# Save grid
n_cols = 4
n_rows = (len(images) + n_cols - 1) // n_cols
max_h = max(img.shape[0] for img in images)
max_w = max(img.shape[1] for img in images)

grid = np.ones((n_rows * max_h, n_cols * max_w, 3), dtype=np.uint8) * 255
for i, img in enumerate(images):
    r, c = i // n_cols, i % n_cols
    h, w = img.shape[:2]
    grid[r*max_h:r*max_h+h, c*max_w:c*max_w+w] = img

grid_path = f"{OUT_DIR}/grid.png"
Image.fromarray(grid).save(grid_path)
print(f"\nSaved: {grid_path}")
print(f"Individual views: {OUT_DIR}/view_*.png")
