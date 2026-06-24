#!/usr/bin/env python3
"""
基于 gsplat 的多视角漫游渲染器。
加载 PLY 文件，绕场景旋转一周渲染多帧图像。

用法:
  python flythrough_renderer.py \
    --ply merged_scene.ply \
    --out_dir flythrough_frames \
    --num_frames 180 \
    --radius 5.0 \
    --elevation 15.0 \
    --width 640 --height 480
"""

import os, sys, argparse, math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from plyfile import PlyData


def load_ply_to_gaussians(ply_path: str, device='cuda:0'):
    """加载 PLY 文件并转换为 gsplat 格式的张量
    
    处理两种格式的 PLY：
    1. 原始 3DGS PLY：scale 为 pre-exp，opacity 为 pre-sigmoid，f_dc 为 SH 系数
    2. 合成物体的 PLY：scale/opacity/color 已在目标空间
    """
    plydata = PlyData.read(ply_path)
    verts = plydata['vertex']
    
    # 位置 (N, 3)
    means3D = torch.tensor(np.stack([verts['x'], verts['y'], verts['z']], axis=-1),
                           dtype=torch.float32, device=device)
    
    N = means3D.shape[0]
    
    # 颜色：直接从 PLY 读取 red/green/blue (0-255 → 0-1)
    # 对于已经是 RGB 的合成物体，直接从 uchar 读取
    if 'red' in verts and 'green' in verts and 'blue' in verts:
        colors = torch.tensor(np.stack([verts['red'], verts['green'], verts['blue']], axis=-1),
                              dtype=torch.float32, device=device) / 255.0
    elif 'f_dc_0' in verts:
        colors_sh = torch.tensor(np.stack([verts['f_dc_0'], verts['f_dc_1'], verts['f_dc_2']], axis=-1),
                                  dtype=torch.float32, device=device)
        colors = 0.5 + colors_sh * SH_C0
    else:
        colors = torch.full((N, 3), 0.5, dtype=torch.float32, device=device)
    colors = colors.clamp(0.0, 1.0)
    
    # 不透明度：PLY 已经存的是 post-sigmoid 值（直接使用）
    if 'opacity' in verts:
        opacities = torch.tensor(verts['opacity'], dtype=torch.float32, device=device)
    else:
        opacities = torch.full((N,), 0.8, dtype=torch.float32, device=device)
    
    # NOTE: gsplat 要求 opacities shape 为 (N,)，NOT (N, 1)
    if opacities.dim() == 2:
        opacities = opacities.squeeze(-1)
    
    # 尺度：PLY 已存 post-exp 值，直接 clamp 避免过大
    if 'scale_0' in verts:
        scales = torch.tensor(np.stack([verts['scale_0'], verts['scale_1'], verts['scale_2']], axis=-1),
                              dtype=torch.float32, device=device)
        scales = torch.clamp(scales, max=10.0)
    else:
        scales = torch.full((N, 3), 0.03, dtype=torch.float32, device=device)
    
    # 旋转四元数 (N, 4)
    if 'rot_0' in verts:
        quats = torch.tensor(np.stack([verts['rot_0'], verts['rot_1'], verts['rot_2'], verts['rot_3']], axis=-1),
                             dtype=torch.float32, device=device)
    else:
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).repeat(N, 1)
    quats = F.normalize(quats, dim=-1)
    
    return means3D, colors, opacities, scales, quats


def compute_plane(center, lookat, up=(0, 0, 1)):
    """计算相机坐标系的基础向量 (right, up, view)"""
    view = lookat - center
    view = view / np.linalg.norm(view)
    right = np.cross(view, np.array(up))
    right = right / (np.linalg.norm(right) + 1e-10)
    new_up = np.cross(right, view)
    new_up = new_up / (np.linalg.norm(new_up) + 1e-10)
    return right, new_up, view


def make_intrinsics(fov_deg, width, height, device='cuda:0'):
    """计算相机内参"""
    focal = 0.5 * width / np.tan(0.5 * np.radians(fov_deg))
    K = torch.tensor([
        [focal, 0, width / 2],
        [0, focal, height / 2],
        [0, 0, 1]
    ], dtype=torch.float32, device=device)
    return K


def render_frame(means3D, colors, opacities, scales, quats,
                 cam_center, lookat, fov_deg, width, height, device='cuda:0'):
    """渲染单帧图像"""
    from gsplat.rendering import rasterization
    
    # 构建 viewmatrix (world-to-camera)
    right, up, view = compute_plane(cam_center, lookat)
    
    R = np.stack([right, up, -view], axis=1).T  # 3x3 rotation
    t = -R @ cam_center
    
    viewmat = torch.eye(4, dtype=torch.float32, device=device)
    viewmat[:3, :3] = torch.tensor(R, dtype=torch.float32, device=device)
    viewmat[:3, 3] = torch.tensor(t, dtype=torch.float32, device=device)
    
    K = make_intrinsics(fov_deg, width, height, device)
    
    # gsplat 需要 c2w 矩阵
    c2w = torch.linalg.inv(viewmat)
    c2w[:3, 3] = torch.tensor(cam_center, dtype=torch.float32, device=device)
    
    # 投影矩阵
    projmat = torch.eye(4, dtype=torch.float32, device=device)
    projmat[:3, :3] = K[:3, :3]
    
    try:
        render_colors, render_alphas, meta = rasterization(
            means=means3D,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat.unsqueeze(0),
            Ks=K.unsqueeze(0),
            width=width,
            height=height,
        )
        
        img = render_colors[0].detach().cpu().numpy()
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)
        return img
        
    except Exception as e:
        print(f"  Render error: {e}")
        return np.zeros((height, width, 3), dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ply', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='flythrough_frames')
    parser.add_argument('--num_frames', type=int, default=180)
    parser.add_argument('--radius', type=float, default=5.0)
    parser.add_argument('--elevation', type=float, default=15.0)  # degrees
    parser.add_argument('--fov', type=float, default=60.0)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Flythrough Renderer (gsplat)")
    print("="*60)
    
    # 加载高斯球
    print(f"\nLoading PLY: {args.ply}")
    means3D, colors, opacities, scales, quats = load_ply_to_gaussians(args.ply, args.device)
    print(f"  Gaussians: {len(means3D)}")
    centroid = means3D.mean(dim=0).cpu().numpy()
    print(f"  Centroid: {centroid}")
    
    # 相机围绕场景中心旋转
    lookat = centroid.copy()
    elevation_rad = np.radians(args.elevation)
    
    print(f"\nRendering {args.num_frames} frames...")
    
    for i in tqdm(range(args.num_frames)):
        angle = 2 * np.pi * i / args.num_frames
        
        cam_x = lookat[0] + args.radius * np.cos(angle)
        cam_y = lookat[1] + args.radius * np.sin(angle)
        cam_z = lookat[2] + args.radius * np.sin(elevation_rad)
        
        cam_center = np.array([cam_x, cam_y, cam_z])
        
        img = render_frame(
            means3D, colors, opacities, scales, quats,
            cam_center, lookat, args.fov, args.width, args.height, args.device
        )
        
        pil_img = Image.fromarray(img)
        pil_img.save(out_dir / f"frame_{i:04d}.png")
    
    print(f"\nDone! Frames saved to: {out_dir}")
    
    # 统计
    import glob
    png_files = sorted(glob.glob(str(out_dir / "frame_*.png")))
    print(f"  Total frames: {len(png_files)}")


if __name__ == "__main__":
    main()
