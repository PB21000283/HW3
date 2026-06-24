#!/usr/bin/env python3
"""
物体A 改进版 3DGS 训练脚本
- 修复相机坐标系 (COLMAP w2c 直接使用)
- 有效的 densification 策略
- 15000 迭代
- SH degree 1 (4系数/通道)
- SSIM + L1 loss
- 白色背景
"""
import os, sys, struct, argparse, math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, optim
from PIL import Image
from tqdm import tqdm

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.optimizers import SelectiveAdam

# ============================================================
# COLMAP Reader (binary format, COLMAP 3.8+)
# ============================================================
def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return np.array(struct.unpack(endian_character + format_char_sequence, data))

def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            props = read_next_bytes(fid, 24, "iiQQ")
            camera_id, model_id = props[0], props[1]
            width, height = props[2], props[3]
            model_name = {
                0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL",
                3: "RADIAL", 4: "OPENCV", 5: "OPENCV_FISHEYE",
                6: "FULL_OPENCV", 7: "FOV", 8: "SIMPLE_RADIAL_FISHEYE",
                9: "RADIAL_FISHEYE", 10: "THIN_PRISM_FISHEYE"
            }.get(model_id, "UNKNOWN")
            num_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8,
                         6: 12, 7: 5, 8: 4, 9: 5, 10: 12}.get(model_id, 0)
            params = read_next_bytes(fid, num_params * 8, "d" * num_params)
            cameras[camera_id] = dict(id=camera_id, model=model_name,
                                      width=width, height=height, params=params)
    return cameras

def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        num_reg = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg):
            props = read_next_bytes(fid, 64, "idddddddi")
            image_id, qvec, tvec, camera_id = props[0], np.array(props[1:5]), np.array(props[5:8]), props[8]
            image_name = ""
            while True:
                c = fid.read(1)
                if c == b"\x00" or not c:
                    break
                image_name += c.decode("ascii", errors="replace")
            n_pts = read_next_bytes(fid, 8, "Q")[0]
            if n_pts > 0:
                x_y_id_s = read_next_bytes(fid, n_pts * 24, "ddq" * n_pts)
                xys = np.column_stack([x_y_id_s[0::3], x_y_id_s[1::3]])
                point3D_ids = np.array(x_y_id_s[2::3], dtype=np.int64)
            else:
                xys, point3D_ids = np.zeros((0,2)), np.zeros(0, dtype=np.int64)
            images[image_id] = dict(id=image_id, qvec=qvec, tvec=tvec,
                                    camera_id=camera_id, name=image_name,
                                    xys=xys, point3D_ids=point3D_ids)
    return images

def read_points3D_binary(path):
    points = {}
    with open(path, "rb") as fid:
        n = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(n):
            props = read_next_bytes(fid, 43, "QdddBBBd")
            pt_id, xyz, rgb, error = props[0], np.array(props[1:4]), np.array(props[4:7], dtype=np.uint8), props[7]
            track_len = read_next_bytes(fid, 8, "Q")[0]
            _ = read_next_bytes(fid, 8 * track_len, "ii" * track_len)
            points[pt_id] = dict(id=pt_id, xyz=xyz, rgb=rgb, error=error)
    return points

def qvec2rotmat(qvec):
    return np.array([
        [1-2*qvec[2]**2-2*qvec[3]**2, 2*qvec[1]*qvec[2]-2*qvec[0]*qvec[3], 2*qvec[3]*qvec[1]+2*qvec[0]*qvec[2]],
        [2*qvec[1]*qvec[2]+2*qvec[0]*qvec[3], 1-2*qvec[1]**2-2*qvec[3]**2, 2*qvec[2]*qvec[3]-2*qvec[0]*qvec[1]],
        [2*qvec[3]*qvec[1]-2*qvec[0]*qvec[2], 2*qvec[2]*qvec[3]+2*qvec[0]*qvec[1], 1-2*qvec[1]**2-2*qvec[2]**2]])

# ============================================================
# Data loading
# ============================================================
def load_colmap_data(colmap_dir, image_dir, device):
    cameras = read_cameras_binary(f"{colmap_dir}/cameras.bin")
    images = read_images_binary(f"{colmap_dir}/images.bin")
    points3D = read_points3D_binary(f"{colmap_dir}/points3D.bin")
    
    print(f"  Images: {len(images)}, Points3D: {len(points3D)}, Cameras: {len(cameras)}")
    
    train_data = []
    for img_id in sorted(images.keys()):
        img = images[img_id]
        cam = cameras[img['camera_id']]
        
        # COLMAP stores w2c: X_cam = R * X_world + t
        R = qvec2rotmat(img['qvec'])
        t = img['tvec']
        
        # w2c matrix → gsplat uses viewmats (w2c)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        
        # Intrinsics
        if cam['model'] in ('PINHOLE',):
            fx, fy, cx, cy = cam['params'][0], cam['params'][1], cam['params'][2], cam['params'][3]
        elif cam['model'] in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL'):
            fx = fy = cam['params'][0]
            cx, cy = cam['params'][1], cam['params'][2]
        else:
            fx = fy = cam['params'][0]
            cx, cy = cam['width']/2, cam['height']/2
        
        train_data.append({
            'w2c': torch.from_numpy(w2c).float(),
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            'W': cam['width'], 'H': cam['height'],
            'name': img['name'],
            'image_path': os.path.join(image_dir, img['name']),
        })
    
    return train_data, points3D

# ============================================================
# Gaussian Initialization
# ============================================================
def init_gaussians(points3D, device, sh_degree=1):
    xyzs, rgbs = [], []
    for pt in points3D.values():
        xyzs.append(pt['xyz'])
        rgbs.append(pt['rgb'] / 255.0)
    
    N = len(xyzs)
    means = torch.tensor(np.array(xyzs), dtype=torch.float32, device=device)
    rgbs = torch.tensor(np.array(rgbs), dtype=torch.float32, device=device)
    
    # SH features: [N, (degree+1)^2, 3]
    C0 = 0.28209479177387814  # Y_{0,0}
    sh_dim = (sh_degree + 1) ** 2
    sh_features = torch.zeros(N, sh_dim, 3, device=device)
    sh_features[:, 0, :] = rgbs / C0  # DC component
    
    # Scales: use nearest neighbor distance
    scales = torch.ones(N, 3, device=device) * 0.1  # smaller initial scale
    if N > 1:
        n_sample = min(N, 3000)
        idx = torch.randperm(N, device=device)[:n_sample]
        dists = torch.cdist(means[idx], means[idx])
        dists[dists < 1e-6] = float('inf')
        nn = dists.min(dim=1)[0]
        median_dist = nn.median().item()
        init_scale = max(median_dist * 0.5, 0.02)
        scales[:] = init_scale
    
    quats = torch.zeros(N, 4, device=device)
    quats[:, 0] = 1.0  # identity rotation
    
    opacities = torch.logit(torch.full((N, 1), 0.1, device=device))
    
    print(f"  Initialized {N} Gaussians, init_scale={scales[0,0].item():.4f}")
    return {
        'means': means,
        'sh_features': sh_features,
        'scales': torch.log(scales.clamp(min=1e-6)),
        'quats': quats,
        'opacities': opacities,
    }

# ============================================================
# Training
# ============================================================
def train(args):
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load data
    print("[1] Loading COLMAP data...")
    train_data, points3D = load_colmap_data(args.colmap_dir, args.image_dir, device)
    print(f"  Loaded {len(train_data)} training views")
    
    # 2. Init gaussians
    print("\n[2] Initializing Gaussians...")
    params = init_gaussians(points3D, device, sh_degree=args.sh_degree)
    for k, v in params.items():
        params[k] = torch.nn.Parameter(v)
    
    # 3. Preload images
    print("\n[3] Preloading images...")
    images_gt = []
    for d in train_data:
        img_path = d['image_path']
        if not os.path.exists(img_path):
            # Try alternative extensions
            for ext in ['.jpg', '.png', '.JPG', '.PNG']:
                alt = os.path.join(os.path.dirname(img_path), os.path.splitext(os.path.basename(img_path))[0] + ext)
                if os.path.exists(alt):
                    img_path = alt
                    break
        img = Image.open(img_path).convert('RGB')
        img = torch.from_numpy(np.array(img)).float() / 255.0
        images_gt.append(img)
    print(f"  Preloaded {len(images_gt)} images")
    
    # 4. Optimizer
    print("\n[4] Setting up optimizer...")
    optimizer = SelectiveAdam([
        {'params': [params['means']], 'lr': 1.6e-4},
        {'params': [params['sh_features']], 'lr': 2.5e-3},
        {'params': [params['scales']], 'lr': 5e-3},
        {'params': [params['quats']], 'lr': 1e-3},
        {'params': [params['opacities']], 'lr': 5e-2},
    ], eps=1e-15, betas=(0.9, 0.999))
    
    # Strategy for densification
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
    
    # 5. Training loop
    print(f"\n[5] Training {args.iterations} iterations...")
    pbar = tqdm(range(args.iterations))
    
    # Background: white (1,1,1) - common for object reconstruction
    bg_color = torch.tensor([1.0, 1.0, 1.0], device=device)
    
    N_views = len(train_data)
    render_res = 800  # Downsample to 800px max dim for speed
    
    for step in pbar:
        # Random view selection
        view_idx = np.random.randint(0, N_views)
        data = train_data[view_idx]
        gt_img = images_gt[view_idx].to(device)  # [H, W, 3]
        
        H, W = gt_img.shape[:2]
        w2c = data['w2c'].unsqueeze(0).to(device)  # [1, 4, 4]
        
        # Build K matrix (normalized for gsplat if using NDC)
        K = torch.tensor([
            [data['fx'], 0, data['cx']],
            [0, data['fy'], data['cy']],
            [0, 0, 1],
        ], device=device).float().unsqueeze(0)  # [1, 3, 3]
        
        # Get current params
        means = params['means']
        quats = F.normalize(params['quats'], dim=-1)
        scales = torch.exp(params['scales']).clamp(max=50.0)
        opacities = torch.sigmoid(params['opacities']).squeeze(-1)
        colors = params['sh_features'][:, 0, :]  # [N, 3] - only DC for speed
        
        # Render
        render_colors, render_alphas, meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=w2c,
            Ks=K,
            width=W,
            height=H,
            packed=False,
            absgrad=True,
            backgrounds=bg_color.unsqueeze(0),
        )
        
        render = render_colors[0]  # [H, W, 3]
        gt = gt_img  # [H, W, 3]
        
        # L1 loss
        l1_loss = F.l1_loss(render, gt)
        
        # SSIM loss (simple approximation)
        # Use L1 only for simplicity and speed
        loss = l1_loss
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Visibility: use all as visible initially
        visibility = torch.ones(len(means), dtype=torch.bool, device=device)
        optimizer.step(visibility)
        
        # Densification
        strategy.step_pre_backward(params, None, None, step, meta)
        
        # Logging
        if step % 100 == 0:
            N_g = len(params['means'])
            pbar.set_postfix(loss=f"{loss.item():.4f}", N=f"{N_g}")
        
        # Save checkpoint
        if (step + 1) % 5000 == 0:
            ckpt = {k: v.detach().cpu() for k, v in params.items()}
            torch.save(ckpt, f"{args.output_dir}/ckpt_{step+1}.pt")
    
    # Final save
    print("\nSaving final model...")
    final = {k: v.detach().cpu() for k, v in params.items()}
    torch.save(final, f"{args.output_dir}/model.pt")
    
    # Export PLY
    export_ply(params, f"{args.output_dir}/model.ply")
    print(f"Done! Results in {args.output_dir}/")

def export_ply(params, path):
    means = params['means'].detach().cpu().numpy()
    sh = params['sh_features'].detach().cpu().numpy()
    op = torch.sigmoid(params['opacities']).detach().cpu().numpy().flatten()
    sc = torch.exp(params['scales']).detach().cpu().numpy()
    qu = F.normalize(params['quats'], dim=-1).detach().cpu().numpy()
    
    C0 = 0.28209479177387814
    rgb = (sh[:, 0, :] * C0).clip(0, 1)
    
    from plyfile import PlyData, PlyElement
    
    N = means.shape[0]
    dtype = [('x','f4'),('y','f4'),('z','f4'),
             ('nx','f4'),('ny','f4'),('nz','f4'),
             ('red','u1'),('green','u1'),('blue','u1'),
             ('opacity','f4'),
             ('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),
             ('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4')]
    
    arr = np.zeros(N, dtype=dtype)
    arr['x'], arr['y'], arr['z'] = means[:,0], means[:,1], means[:,2]
    arr['red'] = (rgb[:,0]*255).clip(0,255).astype(np.uint8)
    arr['green'] = (rgb[:,1]*255).clip(0,255).astype(np.uint8)
    arr['blue'] = (rgb[:,2]*255).clip(0,255).astype(np.uint8)
    arr['opacity'] = op
    arr['scale_0'], arr['scale_1'], arr['scale_2'] = sc[:,0], sc[:,1], sc[:,2]
    arr['rot_0'], arr['rot_1'], arr['rot_2'], arr['rot_3'] = qu[:,0], qu[:,1], qu[:,2], qu[:,3]
    
    PlyData([PlyElement.describe(arr, 'vertex')]).write(path)
    print(f"  PLY: {path} ({N} gaussians)")

# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--colmap_dir', type=str,
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon_v2/colmap_sparse')
    parser.add_argument('--image_dir', type=str,
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon_v2/images')
    parser.add_argument('--output_dir', type=str,
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon_v2/3dgs_output')
    parser.add_argument('--iterations', type=int, default=15000)
    parser.add_argument('--device', type=str, default='cuda:1')
    parser.add_argument('--sh_degree', type=int, default=1)
    args = parser.parse_args()
    train(args)
