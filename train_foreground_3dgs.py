#!/usr/bin/env python3
"""从前景SfM点初始化3DGS，用masked loss训练 - 使用gsplat标准训练模式"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import pycolmap

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.optimizers import SelectiveAdam

BASE = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3"
COLMAP_DIR = f"{BASE}/object_a_recon_v2/colmap_sparse/1"
IMAGE_DIR = f"{BASE}/object_a_recon_v2/images"
MASK_DIR = f"{BASE}/object_a_recon_v2/masks"
OUT_DIR = f"{BASE}/object_a_recon_v2/3dgs_foreground_clean"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda:1")
BG_COLOR = torch.tensor([1.0, 1.0, 1.0], device=DEVICE)

C0 = 0.28209479177387814

# ============================================================
# Step 1: Load COLMAP and filter SfM points
# ============================================================
print("Step 1: Filtering COLMAP 3D points by distance from object center")
recon = pycolmap.Reconstruction(COLMAP_DIR)
OBJ_CENTER = np.array([0.72, 0.08, 6.96], dtype=np.float64)
RADIUS = 2.5

cams = {}
for img_id, img in recon.images.items():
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
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    cams[img_id] = {
        'w2c': torch.tensor(w2c, dtype=torch.float32),
        'K': torch.tensor(K, dtype=torch.float32),
        'W': int(cam_obj.width), 'H': int(cam_obj.height),
        'name': img.name,
    }

fg_points = []
fg_colors = []
for pt_id, pt in recon.points3D.items():
    xyz = np.array(pt.xyz, dtype=np.float64)
    if np.linalg.norm(xyz - OBJ_CENTER) < RADIUS:
        fg_points.append(xyz.astype(np.float32))
        fg_colors.append(np.array(pt.color, dtype=np.float32) / 255.0)

fg_points = np.array(fg_points, dtype=np.float32)
fg_colors = np.array(fg_colors, dtype=np.float32)
print(f"  {len(fg_points)} SfM points within {RADIUS} units")

# ============================================================
# Step 2: Initialize 3DGS params (following gsplat convention)
# ============================================================
print("\nStep 2: Initializing 3DGS")
np.random.seed(42)
n_dup = max(1, 3000 // max(len(fg_points), 1))
means_np = np.tile(fg_points, (n_dup, 1))
means_np += np.random.randn(*means_np.shape).astype(np.float32) * 0.003
colors_np = np.tile(fg_colors, (n_dup, 1))

# SH: degree 0 (1 coefficient, 1 channel = RGB). Store as (N, 1, 3)
# SH[0, :] = color / C0
sh0 = (colors_np / C0).astype(np.float32)  # (N, 3)
sh_features_np = sh0[:, None, :]  # (N, 1, 3)

from scipy.spatial import KDTree
tree = KDTree(means_np)
distances, _ = tree.query(means_np, k=2)
avg_dist = max(distances[:, 1].mean(), 0.01)
scales_np = np.full((len(means_np), 3), avg_dist * 1.5, dtype=np.float32)
quats_np = np.random.randn(len(means_np), 4).astype(np.float32)
quats_np = quats_np / np.linalg.norm(quats_np, axis=-1, keepdims=True)
opacities_np = np.full((len(means_np), 1), 0.1, dtype=np.float32)

N = len(means_np)
params = {
    'means': torch.nn.Parameter(torch.tensor(means_np, device=DEVICE)),
    'sh_features': torch.nn.Parameter(torch.tensor(sh_features_np, device=DEVICE)),
    'scales': torch.nn.Parameter(torch.tensor(np.log(scales_np.clip(min=1e-8)), device=DEVICE)),
    'quats': torch.nn.Parameter(torch.tensor(quats_np, device=DEVICE)),
    'opacities': torch.nn.Parameter(torch.tensor(np.log(opacities_np.clip(1e-8, 1-1e-8)), device=DEVICE)),
}
print(f"  {N} gaussians")

# ============================================================
# Step 3: Load training data
# ============================================================
print("\nStep 3: Loading training data")
masks_dict = {}
for img_id in cams:
    cam = cams[img_id]
    mask_name = os.path.splitext(cam['name'])[0] + "_mask.png"
    mask_path = os.path.join(MASK_DIR, mask_name)
    if os.path.exists(mask_path):
        mask_img = Image.open(mask_path).convert('L')
        mask = np.array(mask_img, dtype=np.float32) / 255.0
        if mask.shape[0] != cam['H'] or mask.shape[1] != cam['W']:
            mask_img = mask_img.resize((cam['W'], cam['H']), Image.LANCZOS)
            mask = np.array(mask_img, dtype=np.float32) / 255.0
        masks_dict[img_id] = torch.tensor(mask, device=DEVICE, dtype=torch.float32)

gt_images = {}
for img_id in cams:
    if img_id not in masks_dict:
        continue
    cam = cams[img_id]
    img_path = os.path.join(IMAGE_DIR, cam['name'])
    if os.path.exists(img_path):
        img = Image.open(img_path).convert('RGB')
        img = img.resize((cam['W'], cam['H']), Image.LANCZOS)
        gt_images[img_id] = torch.tensor(np.array(img, dtype=np.float32) / 255.0, device=DEVICE)

view_ids = sorted(gt_images.keys())
print(f"  {len(view_ids)} training views")

# ============================================================
# Step 4: Train
# ============================================================
print("\nStep 4: Training 15000 steps")

optimizer = SelectiveAdam([
    {'params': [params['means']], 'lr': 1.6e-4},
    {'params': [params['sh_features']], 'lr': 2.5e-3},
    {'params': [params['scales']], 'lr': 5e-3},
    {'params': [params['quats']], 'lr': 1e-3},
    {'params': [params['opacities']], 'lr': 5e-2},
], eps=1e-15, betas=(0.9, 0.999))

strategy = DefaultStrategy(
    prune_opa=0.005,
    grow_grad2d=0.0002,
    grow_scale3d=0.01,
    grow_scale2d=0.05,
    refine_every=100,
    refine_stop_iter=10000,
    reset_every=3000,
    pause_refine_after_reset=500,
)

strategy_state = strategy.initialize_state()

TOTAL_STEPS = 15000
pbar = tqdm(range(TOTAL_STEPS), desc="Training")
for step in pbar:
    img_id = np.random.choice(view_ids)
    gt = gt_images[img_id]
    mask = masks_dict[img_id]
    cam = cams[img_id]
    H, W = cam['H'], cam['W']
    
    means = params['means']
    quats = F.normalize(params['quats'], dim=-1)
    scales = torch.exp(params['scales']).clamp(max=50.0)
    opacities = torch.sigmoid(params['opacities']).squeeze(-1)
    colors = params['sh_features'][:, 0, :]
    
    render_colors, render_alphas, meta = rasterization(
        means=means, quats=quats, scales=scales,
        opacities=opacities, colors=colors,
        viewmats=cam['w2c'].unsqueeze(0).to(DEVICE),
        Ks=cam['K'].unsqueeze(0).to(DEVICE),
        width=W, height=H,
        packed=False, absgrad=True,
        backgrounds=BG_COLOR.unsqueeze(0),
    )
    
    render = render_colors[0]
    
    # Masked L1 loss
    diff = torch.abs(render - gt).mean(dim=-1)  # [H, W]
    loss = (diff * mask).sum() / (mask.sum() + 1e-8)
    
    optimizer.zero_grad()
    loss.backward()
    
    visibility = torch.ones(N, dtype=torch.bool, device=DEVICE)
    optimizer.step(visibility)
    
    strategy.step_pre_backward(params, None, strategy_state, step, meta)
    
    if step % 500 == 0:
        pbar.set_postfix(loss=f'{loss.item():.4f}', N=f'{N}')
    
    if (step + 1) % 5000 == 0:
        ckpt = {k: v.detach().cpu() for k, v in params.items()}
        torch.save(ckpt, f'{OUT_DIR}/ckpt_{step+1}.pt')

# ============================================================
# Step 5: Export PLY
# ============================================================
print("\nStep 5: Exporting PLY")
with torch.no_grad():
    means_np = params['means'].detach().cpu().numpy()
    sh = params['sh_features'].detach().cpu().numpy()
    op = torch.sigmoid(params['opacities']).detach().cpu().numpy().flatten()
    sc = torch.exp(params['scales']).detach().cpu().numpy()
    qu = F.normalize(params['quats'], dim=-1).detach().cpu().numpy()
    rgb = (sh[:, 0, :] * C0).clip(0, 1)

keep = op > 0.005
print(f"  Keeping {keep.sum()}/{N} gaussians (opacity > 0.005)")

from plyfile import PlyData, PlyElement
dtype = np.dtype([
    ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
    ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
    ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ('opacity', 'f4'),
    ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
    ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
])

N_out = keep.sum()
arr = np.zeros(N_out, dtype=dtype)
arr['x'], arr['y'], arr['z'] = means_np[keep, 0], means_np[keep, 1], means_np[keep, 2]
arr['red'] = (rgb[keep, 0] * 255).clip(0, 255).astype(np.uint8)
arr['green'] = (rgb[keep, 1] * 255).clip(0, 255).astype(np.uint8)
arr['blue'] = (rgb[keep, 2] * 255).clip(0, 255).astype(np.uint8)
arr['opacity'] = op[keep]
arr['scale_0'], arr['scale_1'], arr['scale_2'] = sc[keep, 0], sc[keep, 1], sc[keep, 2]
arr['rot_0'], arr['rot_1'], arr['rot_2'], arr['rot_3'] = qu[keep, 0], qu[keep, 1], qu[keep, 2], qu[keep, 3]

ply_path = f'{OUT_DIR}/model.ply'
PlyData([PlyElement.describe(arr, 'vertex')]).write(ply_path)
print(f"  Saved: {ply_path} ({N_out} gaussians)")
print(f"  XYZ: [{arr['x'].min():.2f},{arr['x'].max():.2f}] x [{arr['y'].min():.2f},{arr['y'].max():.2f}] x [{arr['z'].min():.2f},{arr['z'].max():.2f}]")
print(f"  Color: ({arr['red'].mean():.0f},{arr['green'].mean():.0f},{arr['blue'].mean():.0f})")
print("Done!")
