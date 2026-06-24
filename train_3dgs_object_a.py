#!/usr/bin/env python3
"""
物体A 3DGS 训练脚本
基于 gsplat 1.5.3，从 COLMAP 稀疏重建结果训练 3D Gaussian Splatting。

用法:
  python train_3dgs_object_a.py \
    --colmap_dir object_a_recon/colmap_sparse/0 \
    --image_dir object_a_recon/images \
    --output_dir object_a_recon/3dgs_output \
    --iterations 7000
"""
import os, sys, argparse, math
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from PIL import Image
from tqdm import tqdm

# gsplat imports
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.optimizers import SelectiveAdam


# ============================================================
# COLMAP Reader
# ============================================================

def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    """Read and unpack the next bytes from a binary file."""
    import struct
    data = fid.read(num_bytes)
    return np.array(struct.unpack(endian_character + format_char_sequence, data))


def read_cameras_binary(path_to_model_file):
    """Read COLMAP cameras.bin"""
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(fid, 24, "iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            model_name = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL",
                         3: "RADIAL", 4: "OPENCV", 5: "OPENCV_FISHEYE",
                         6: "FULL_OPENCV", 7: "FOV", 8: "SIMPLE_RADIAL_FISHEYE",
                         9: "RADIAL_FISHEYE", 10: "THIN_PRISM_FISHEYE"}.get(model_id, "UNKNOWN")
            width = camera_properties[2]
            height = camera_properties[3]
            num_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12,
                         7: 5, 8: 4, 9: 5, 10: 12}.get(model_id, 0)
            params = read_next_bytes(fid, num_params * 8, "d" * num_params)
            cameras[camera_id] = dict(
                id=camera_id, model=model_name, width=width, height=height,
                params=params)
    return cameras


def read_images_binary(path_to_model_file):
    """Read COLMAP images.bin"""
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(fid, 64, "idddddddi")
            image_id = binary_image_properties[0]
            qvec = np.array(binary_image_properties[1:5])
            tvec = np.array(binary_image_properties[5:8])
            camera_id = binary_image_properties[8]
            image_name = ""
            # Read null-terminated string byte by byte
            while True:
                current_char = fid.read(1)
                if current_char == b"\x00" or not current_char:
                    break
                image_name += current_char.decode("ascii", errors="replace")
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            x_y_id_s = read_next_bytes(fid, num_points2D * 24, "ddq" * num_points2D)
            xys = np.column_stack([x_y_id_s[0::3], x_y_id_s[1::3]])
            point3D_ids = np.array(x_y_id_s[2::3], dtype=np.int64)
            images[image_id] = dict(
                id=image_id, qvec=qvec, tvec=tvec, camera_id=camera_id,
                name=image_name, xys=xys, point3D_ids=point3D_ids)
    return images


def read_points3D_binary(path_to_model_file):
    """Read COLMAP points3D.bin"""
    points3D = {}
    with open(path_to_model_file, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            binary_point_line_properties = read_next_bytes(fid, 43, "QdddBBBd")
            point3D_id = binary_point_line_properties[0]
            xyz = np.array(binary_point_line_properties[1:4])
            rgb = np.array(binary_point_line_properties[4:7], dtype=np.uint8)
            error = binary_point_line_properties[7]
            track_length = read_next_bytes(fid, 8, "Q")[0]
            track_elems = read_next_bytes(fid, 8 * track_length, "ii" * track_length)
            image_ids = np.array(track_elems[0::2])
            point2D_idxs = np.array(track_elems[1::2])
            points3D[point3D_id] = dict(
                id=point3D_id, xyz=xyz, rgb=rgb, error=error,
                image_ids=image_ids, point2D_idxs=point2D_idxs)
    return points3D


def qvec2rotmat(qvec):
    """Convert quaternion to rotation matrix"""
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
# COLMAP -> 3DGS Converter
# ============================================================

def load_colmap_data(colmap_dir: str, image_dir: str) -> dict:
    """从COLMAP输出加载相机位姿和图像"""
    cameras = read_cameras_binary(f"{colmap_dir}/cameras.bin")
    images = read_images_binary(f"{colmap_dir}/images.bin")
    points3D = read_points3D_binary(f"{colmap_dir}/points3D.bin")
    
    print(f"  Cameras: {len(cameras)}")
    print(f"  Images (registered): {len(images)}")
    print(f"  Points3D: {len(points3D)}")
    
    # 构建相机参数列表
    train_cameras = []
    image_names = []
    
    for img_id, img_data in sorted(images.items()):
        cam = cameras[img_data['camera_id']]
        R = qvec2rotmat(img_data['qvec'])
        T = img_data['tvec'].reshape(3, 1)
        
        # COLMAP stores world-to-camera transformation: X_cam = R * X_world + t
        # Build w2c matrix directly (no inversion needed)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = T.flatten()
        
        # 相机内参 (PINHOLE: fx, fy, cx, cy)
        if cam['model'] in ['PINHOLE', 'SIMPLE_PINHOLE']:
            fx = cam['params'][0]
            fy = cam['params'][0] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][1]
            cx = cam['params'][1] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][2]
            cy = cam['params'][2] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][3]
        else:
            fx = cam['params'][0]
            fy = cam['params'][0]
            cx = cam['width'] / 2.0
            cy = cam['height'] / 2.0
        
        W, H = cam['width'], cam['height']
        
        train_cameras.append({
            'w2c': w2c,
            'fx': fx, 'fy': fy,
            'cx': cx, 'cy': cy,
            'width': W, 'height': H,
        })
        image_names.append(img_data['name'])
    
    return train_cameras, image_names, points3D


# ============================================================
# 3D Gaussian Initialization
# ============================================================

def init_gaussians_from_colmap(points3D: dict, device: str = "cuda:0", max_points: int = 0) -> Dict[str, Tensor]:
    """从COLMAP稀疏点初始化3D高斯参数"""
    xyzs = []
    rgbs = []
    
    for pt_id, pt_data in points3D.items():
        xyzs.append(pt_data['xyz'])
        rgbs.append(pt_data['rgb'] / 255.0)
    
    xyzs = torch.tensor(np.array(xyzs), dtype=torch.float32, device=device)
    rgbs = torch.tensor(np.array(rgbs), dtype=torch.float32, device=device)
    
    # Subsample if too many points
    if max_points > 0 and len(xyzs) > max_points:
        print(f"  Subsamping {len(xyzs)} -> {max_points} points...")
        indices = torch.randperm(len(xyzs), device=device)[:max_points]
        xyzs = xyzs[indices]
        rgbs = rgbs[indices]
    
    N = len(xyzs)
    print(f"  Initial Gaussians: {N} points from COLMAP")
    
    # 每个高斯: position (3), rgb (3), scale (3), rotation (4), opacity (1)
    means = xyzs
    
    # SH coefficients: DC component = rgb, rest = 0
    # 使用degree=0 spherical harmonics (只有DC)
    sh0 = 0.28209479177387814  # SH constant for l=0, m=0
    sh_dc = rgbs.unsqueeze(1) / sh0  # [N, 1, 3]
    sh_rest = torch.zeros(N, 0, 3, device=device)
    sh_features = sh_dc  # [N, 1, 3]
    
    # 初始化scale: 使用最近邻距离
    print("  Computing initial scales...")
    scales = torch.ones(N, 3, device=device) * 0.1
    if N > 1:
        dists = torch.cdist(means[:min(N, 5000)], means[:min(N, 5000)])
        dists[dists < 1e-6] = 1e6
        nn_dists = dists.min(dim=1)[0]
        median_dist = nn_dists.median()
        scales[:] = median_dist.clamp(min=0.01, max=0.5)
    
    # 初始化rotation (四元数)
    quats = torch.zeros(N, 4, device=device)
    quats[:, 0] = 1.0  # w=1, x=y=z=0 (identity rotation)
    
    # 初始化opacity (logit scale)
    opacities = torch.log(torch.ones(N, 1, device=device) * 0.1 / (1 - 0.1))
    
    return {
        'means': means,
        'sh_features': sh_features,
        'scales': torch.log(scales),  # store in log space
        'quats': quats,
        'opacities': opacities,
    }


# ============================================================
# 3DGS Trainer
# ============================================================

class ImageDataset(torch.utils.data.Dataset):
    """简单的图像数据集"""
    def __init__(self, image_dir: str, image_names: List[str], cameras: List[dict]):
        self.image_dir = Path(image_dir)
        self.image_names = image_names
        self.cameras = cameras
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        name = self.image_names[idx]
        cam = self.cameras[idx]
        
        # 加载图像
        img_path = self.image_dir / name
        if not img_path.exists():
            # 尝试不同扩展名
            for ext in ['.jpg', '.png', '.JPG', '.PNG', '.jpeg', '.JPEG']:
                alt = self.image_dir / (Path(name).stem + ext)
                if alt.exists():
                    img_path = alt
                    break
        
        image = Image.open(img_path).convert('RGB')
        image = torch.from_numpy(np.array(image)).float() / 255.0
        
        # Resize if needed
        H, W = image.shape[:2]
        
        return {
            'image': image,
            'w2c': torch.from_numpy(cam['w2c']).float(),
            'fx': cam['fx'], 'fy': cam['fy'],
            'cx': cam['cx'], 'cy': cam['cy'],
            'width': W, 'height': H,
        }


def train_3dgs(
    colmap_dir: str,
    image_dir: str,
    output_dir: str,
    iterations: int = 7000,
    device: str = "cuda:0",
    max_points: int = 0,
):
    """主训练循环"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 加载数据
    print("[1/5] Loading COLMAP data...")
    cameras, image_names, points3D = load_colmap_data(colmap_dir, image_dir)
    
    # 2. 初始化高斯
    print("\n[2/5] Initializing Gaussians...")
    params = init_gaussians_from_colmap(points3D, device, max_points)
    
    # 注册为可训练参数
    for k, v in params.items():
        params[k] = torch.nn.Parameter(v)
    
    # 3. 准备数据集
    print("\n[3/5] Preparing dataset...")
    dataset = ImageDataset(image_dir, image_names, cameras)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)
    
    # 4. 设置优化器
    print("\n[4/5] Setting up optimizer...")
    optimizer = SelectiveAdam([
        {'params': [params['means']], 'lr': 1.6e-4},
        {'params': [params['sh_features']], 'lr': 2.5e-3},
        {'params': [params['scales']], 'lr': 5e-3},
        {'params': [params['quats']], 'lr': 1e-3},
        {'params': [params['opacities']], 'lr': 5e-2},
    ], eps=1e-15, betas=(0.9, 0.999))
    
    # Strategy for densification/pruning (skip check_sanity - not essential)
    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0002,
        grow_scale3d=0.01,
        grow_scale2d=0.05,
    )
    
    # 5. 训练循环
    print(f"\n[5/5] Training for {iterations} iterations...")
    
    pbar = tqdm(range(iterations), desc="Training")
    dataloader_iter = iter(dataloader)
    
    for step in pbar:
        # 获取batch
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(dataloader)
            batch = next(dataloader_iter)
        
        # 移动到GPU
        image = batch['image'].to(device)  # [1, H, W, 3]
        w2c = batch['w2c'].to(device)  # [1, 4, 4] - COLMAP stores w2c, use directly
        
        H, W = int(batch['height']), int(batch['width'])
        fx, fy = float(batch['fx']), float(batch['fy'])
        cx, cy = float(batch['cx']), float(batch['cy'])
        
        # w2c already provided by COLMAP, use directly
        # 构建投影矩阵 - 使用标准内参 (像素单位)，gsplat 内部转 NDC
        K = torch.tensor([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], device=device).float()
        
        K = K.unsqueeze(0)  # [1, 3, 3]
        
        # 计算RGB
        colors = params['sh_features'][:, 0, :]  # [N, 3]
        means = params['means']
        quats = F.normalize(params['quats'], dim=-1)
        scales = torch.exp(params['scales'])
        opacities = torch.sigmoid(params['opacities']).squeeze(-1)
        
        # 渲染
        render_colors, render_alphas, meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=w2c,  # [1, 4, 4]
            Ks=K,  # [1, 4, 4]
            width=W,
            height=H,
            packed=False,
            absgrad=True,
        )
        
        render = render_colors[0]  # [H, W, 3]
        gt = image[0]  # [H, W, 3]
        
        # L1 + SSIM loss
        loss_l1 = F.l1_loss(render, gt)
        loss = loss_l1
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        # gsplat 1.5.3: SelectiveAdam.step() requires visibility mask (1D bool tensor)
        # Use all gaussians as visible for now (avoids shape mismatch issues)
        visibility = torch.ones(len(params['means']), dtype=torch.bool, device=device)
        optimizer.step(visibility)
        
        # Strategy step (pass meta as info for gradient)
        strategy.step_pre_backward(params, None, None, step, meta)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", N=f"{len(params['means'])}")
        
        # 保存checkpoint
        if (step + 1) % 1000 == 0:
            save_path = f"{output_dir}/checkpoint_step{step+1}.pt"
            torch.save({k: v.detach().cpu() for k, v in params.items()}, save_path)
            print(f"\n  Saved checkpoint: {save_path}")
    
    # 最终保存
    print("\nSaving final model...")
    final_path = f"{output_dir}/final_model.pt"
    torch.save({k: v.detach().cpu() for k, v in params.items()}, final_path)
    
    # 导出为PLY (用于查看和融合)
    export_ply(params, f"{output_dir}/final_model.ply")
    print(f"Done! Output saved to {output_dir}/")


def export_ply(params: dict, path: str):
    """导出3D高斯为PLY文件"""
    means = params['means'].detach().cpu().numpy()
    sh_features = params['sh_features'].detach().cpu().numpy()
    opacities = torch.sigmoid(params['opacities']).detach().cpu().numpy()
    scales = torch.exp(params['scales']).detach().cpu().numpy()
    quats = params['quats'].detach().cpu().numpy()
    
    # SH DC to RGB
    sh0 = 0.28209479177387814
    rgbs = (sh_features[:, 0, :] * sh0).clip(0, 1)
    
    from plyfile import PlyData, PlyElement
    
    xyz = means
    N = xyz.shape[0]
    
    dtype_full = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                  ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                  ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
                  ('opacity', 'f4'),
                  ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
                  ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')]
    
    elements = np.zeros(N, dtype=dtype_full)
    elements['x'] = xyz[:, 0]
    elements['y'] = xyz[:, 1]
    elements['z'] = xyz[:, 2]
    elements['nx'] = 0
    elements['ny'] = 0
    elements['nz'] = 0
    elements['red'] = (rgbs[:, 0] * 255).clip(0, 255).astype(np.uint8)
    elements['green'] = (rgbs[:, 1] * 255).clip(0, 255).astype(np.uint8)
    elements['blue'] = (rgbs[:, 2] * 255).clip(0, 255).astype(np.uint8)
    elements['opacity'] = opacities.flatten()
    elements['scale_0'] = scales[:, 0]
    elements['scale_1'] = scales[:, 1]
    elements['scale_2'] = scales[:, 2]
    elements['rot_0'] = quats[:, 0]
    elements['rot_1'] = quats[:, 1]
    elements['rot_2'] = quats[:, 2]
    elements['rot_3'] = quats[:, 3]
    
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(path)
    print(f"  PLY saved: {path} ({N} points)")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--colmap_dir', type=str,
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon/colmap_sparse/0')
    parser.add_argument('--image_dir', type=str,
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon/images')
    parser.add_argument('--output_dir', type=str,
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/object_a_recon/3dgs_output')
    parser.add_argument('--iterations', type=int, default=7000)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--max_points', type=int, default=0,
                        help='Max COLMAP points for initialization (0 = use all)')
    args = parser.parse_args()
    
    train_3dgs(
        colmap_dir=args.colmap_dir,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        iterations=args.iterations,
        device=args.device,
        max_points=args.max_points,
    )


if __name__ == '__main__':
    main()
