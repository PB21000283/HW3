#!/usr/bin/env python3
"""
用 COLMAP 真实位姿渲染 Object A 的 3DGS 模型
使用与训练相同的 camera 参数和坐标系
"""
import sys, os, struct
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from PIL import Image

# ============================================================
# COLMAP Reader (from train_3dgs_object_a.py)
# ============================================================
def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return np.array(struct.unpack(endian_character + format_char_sequence, data))

def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(fid, 24, "iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            width = camera_properties[2]
            height = camera_properties[3]
            num_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12,
                         7: 5, 8: 4, 9: 5, 10: 12}.get(model_id, 0)
            params = read_next_bytes(fid, num_params * 8, "d" * num_params)
            cameras[camera_id] = dict(id=camera_id, model_id=model_id,
                                      width=width, height=height, params=params)
    return cameras

def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(fid, 64, "idddddddi")
            image_id = binary_image_properties[0]
            qvec = np.array(binary_image_properties[1:5])
            tvec = np.array(binary_image_properties[5:8])
            camera_id = binary_image_properties[8]
            image_name = ""
            while True:
                current_char = fid.read(1)
                if current_char == b"\x00" or not current_char:
                    break
                image_name += current_char.decode("ascii", errors="replace")
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            x_y_id_s = read_next_bytes(fid, num_points2D * 24, "ddq" * num_points2D)
            xys = np.column_stack([x_y_id_s[0::3], x_y_id_s[1::3]])
            point3D_ids = np.array(x_y_id_s[2::3], dtype=np.int64)
            images[image_id] = dict(id=image_id, qvec=qvec, tvec=tvec,
                                    camera_id=camera_id, name=image_name,
                                    xys=xys, point3D_ids=point3D_ids)
    return images

def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2]])

# ============================================================
# Load COLMAP cameras
# ============================================================
COLMAP_DIR = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon/colmap_sparse/0"
cameras = read_cameras_binary(f"{COLMAP_DIR}/cameras.bin")
images = read_images_binary(f"{COLMAP_DIR}/images.bin")
print(f"Cameras: {len(cameras)}, Images: {len(images)}")

# Build camera list
cam_list = []
for img_id in sorted(images.keys()):
    img = images[img_id]
    cam = cameras[img['camera_id']]
    R = qvec2rotmat(img['qvec'])
    T = img['tvec'].reshape(3, 1)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = R
    c2w[:3, 3] = T.flatten()
    
    # Get intrinsics (PINHOLE: fx, fy, cx, cy)
    if cam['model_id'] in [0]:  # SIMPLE_PINHOLE
        fx = fy = cam['params'][0]
        cx, cy = cam['params'][1], cam['params'][2]
    elif cam['model_id'] in [1]:  # PINHOLE
        fx, fy = cam['params'][0], cam['params'][1]
        cx, cy = cam['params'][2], cam['params'][3]
    else:
        fx = fy = cam['params'][0]
        cx, cy = cam['width']/2, cam['height']/2
    
    cam_list.append({
        'c2w': c2w, 'fx': fx, 'fy': fy,
        'cx': cx, 'cy': cy,
        'orig_W': cam['width'], 'orig_H': cam['height'],
        'name': img['name']
    })

print(f"Loaded {len(cam_list)} views")
print(f"Sample: {cam_list[0]['name']}, fx={cam_list[0]['fx']:.1f}, WxH={cam_list[0]['orig_W']}x{cam_list[0]['orig_H']}")

# ============================================================
# Load PLY
# ============================================================
ply = PlyData.read("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon/3dgs_output/object_a_3dgs.ply")
verts = ply['vertex']
N = len(verts)
print(f"PLY points: {N}")

device = torch.device("cuda")

means = torch.tensor(np.stack([verts['x'], verts['y'], verts['z']], axis=1), 
                     dtype=torch.float32, device=device)
# RGB 0-255 -> 0-1
colors = torch.tensor(np.stack([verts['red'], verts['green'], verts['blue']], axis=1),
                      dtype=torch.float32, device=device) / 255.0
opacities = torch.tensor(verts['opacity'].copy(), dtype=torch.float32, device=device)  # PLY中已经是sigmoid后的值
scales = torch.tensor(np.stack([verts[f'scale_{i}'].copy() for i in range(3)], axis=1),
                      dtype=torch.float32, device=device)
quats = torch.tensor(np.stack([verts[f'rot_{i}'].copy() for i in range(4)], axis=1),
                     dtype=torch.float32, device=device)
quats = F.normalize(quats, dim=-1)

# Clamp large scales
scales = torch.clamp(scales, max=10.0)

print(f"Means: {means.shape}, center={means.mean(dim=0)}")
print(f"Colors: {colors.shape}, range=[{colors.min():.3f},{colors.max():.3f}]")
print(f"Opacities: range=[{opacities.min():.4f},{opacities.max():.4f}]")

# ============================================================
# Render selected views
# ============================================================
from gsplat.rendering import rasterization

RENDER_W, RENDER_H = 800, 800  # Consistent output size
VIEW_INDICES = list(range(0, len(cam_list), max(1, len(cam_list)//6)))[:6]  # 6 evenly spaced views

print(f"\nRendering {len(VIEW_INDICES)} views...")

render_results = []
for vi in VIEW_INDICES:
    cam = cam_list[vi]
    c2w = torch.from_numpy(cam['c2w']).float().to(device)
    w2c = torch.inverse(c2w).unsqueeze(0)  # [1, 4, 4]
    
    # Build K normalized to render resolution
    fx_n = cam['fx'] / cam['orig_W']
    fy_n = cam['fy'] / cam['orig_H']
    cx_n = cam['cx'] / cam['orig_W']
    cy_n = cam['cy'] / cam['orig_H']
    
    K = torch.tensor([
        [fx_n, 0, cx_n],
        [0, fy_n, cy_n],
        [0, 0, 1],
    ], device=device).float().unsqueeze(0)  # [1, 3, 3]
    
    with torch.no_grad():
        render_colors, render_alphas, meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=w2c,
            Ks=K,
            width=RENDER_W,
            height=RENDER_H,
            packed=False,
            render_mode="RGB",
            backgrounds=torch.tensor([[0.0, 0.0, 0.0]], device=device),
        )
    
    img = render_colors[0].cpu().numpy()  # [H, W, 3]
    img = (img.clip(0, 1) * 255).astype(np.uint8)
    render_results.append(img)
    
    n_visible = (render_alphas[0] > 0.01).sum().item()
    print(f"  View {vi} ({cam['name']}): {n_visible}/{N} visible, range=[{img.min()},{img.max()}]")

# ============================================================
# Save grid
# ============================================================
rows = 2
cols = 3
cell_h, cell_w = RENDER_H, RENDER_W
grid = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)

for i, img in enumerate(render_results):
    r, c = i // cols, i % cols
    grid[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w] = img

out_path = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/fusion_output/object_a_3dgs_colmap_views.png"
Image.fromarray(grid).save(out_path)
print(f"\nSaved: {out_path}")
print(f"Grid size: {grid.shape}")
