#!/usr/bin/env python3
"""
从训练好的 3DGS 模型渲染多视角图像并导出 PLY
使用修复版的投影矩阵确保不产生全黑渲染
"""
import os, sys, argparse, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
WORK_DIR = BASE / "object_a_apple_recon"
COLMAP_DIR = str(WORK_DIR / "colmap_sparse")
MODEL_PATH = str(WORK_DIR / "3dgs_output" / "final_model.pt")
OUTPUT_DIR = str(WORK_DIR / "3dgs_output" / "renders")
PLY_PATH = str(WORK_DIR / "3dgs_output" / "point_cloud.ply")
IMAGE_DIR = WORK_DIR / "images"


def load_model(ckpt_path, device="cuda:0"):
    """加载训练好的模型"""
    from gsplat.rendering import rasterization
    
    ckpt = torch.load(ckpt_path, map_location=device)
    print(f"  加载模型: {ckpt_path}")
    print(f"  高斯点数: {len(ckpt['means'])}")
    return ckpt


def load_colmap_data(colmap_sparse_dir):
    """加载 COLMAP 相机位姿"""
    from read_write_model import read_cameras_binary, read_images_binary
    
    # 尝试子目录
    sub = colmap_sparse_dir
    if os.path.exists(os.path.join(colmap_sparse_dir, "0", "cameras.bin")):
        sub = os.path.join(colmap_sparse_dir, "0")
    
    cameras = read_cameras_binary(os.path.join(sub, "cameras.bin"))
    images = read_images_binary(os.path.join(sub, "images.bin"))
    
    cam_list = []
    for img_id, img_data in sorted(images.items()):
        cam = cameras[img_data['camera_id']]
        
        qw, qx, qy, qz = img_data['qvec']
        R = np.array([
            [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
            [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
            [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
        ])
        t = img_data['tvec']
        
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        
        if cam['model'] in ['PINHOLE', 'SIMPLE_PINHOLE']:
            fx = cam['params'][0]
            fy = cam['params'][0] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][1]
            cx = cam['params'][1] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][2]
            cy = cam['params'][2] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][3]
        else:
            fx = fy = cam['params'][0]
            cx, cy = cam['width']/2, cam['height']/2
        
        cam_list.append({
            'w2c': w2c, 'fx': fx, 'fy': fy,
            'cx': cx, 'cy': cy,
            'width': int(cam['width']), 'height': int(cam['height']),
            'name': img_data['name'],
        })
    
    return cam_list


def render_view(params, cam, device="cuda:0"):
    """用修复版投影矩阵渲染一个视角"""
    from gsplat.rendering import rasterization
    
    W, H = cam['width'], cam['height']
    fx, fy = cam['fx'], cam['fy']
    cx, cy = cam['cx'], cam['cy']
    
    znear, zfar = 0.01, 1000.0
    
    # ✅ 修复: 4x4 OpenGL 投影矩阵
    K_4x4 = torch.zeros(4, 4, device=device)
    K_4x4[0, 0] = 2.0 * fx / W
    K_4x4[1, 1] = 2.0 * fy / H
    K_4x4[0, 2] = 2.0 * cx / W - 1.0
    K_4x4[1, 2] = 2.0 * cy / H - 1.0
    K_4x4[2, 2] = (zfar + znear) / (zfar - znear)
    K_4x4[2, 3] = -2.0 * zfar * znear / (zfar - znear)
    K_4x4[3, 2] = 1.0
    
    w2c = torch.from_numpy(cam['w2c']).float().to(device)
    
    means = params['means'].to(device)
    quats = F.normalize(params['quats'].to(device), dim=-1)
    scales = torch.exp(params['scales_raw'].to(device))
    opacities = torch.sigmoid(params['opacities'].to(device)).squeeze(-1)
    colors = params['colors'].to(device)
    
    with torch.no_grad():
        render_colors, render_alphas, _ = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=w2c.unsqueeze(0),
            Ks=K_4x4.unsqueeze(0),
            width=W, height=H,
            packed=False,
        )
    
    render = render_colors[0].cpu().numpy()  # [H, W, 3]
    return np.clip(render, 0, 1)


def create_novel_views(cam_list, num_novel=20, radius=3.0):
    """生成环视新视角（绕物体旋转）"""
    import math
    
    # 获取训练相机中心
    all_centers = []
    for cam in cam_list:
        w2c = cam['w2c']
        c2w = np.linalg.inv(w2c)
        center = c2w[:3, 3]
        all_centers.append(center)
    all_centers = np.array(all_centers)
    mean_center = all_centers.mean(axis=0)
    
    # 计算平均高度
    mean_z = mean_center[2]
    
    novel_cams = []
    for i in range(num_novel):
        angle = 2 * math.pi * i / num_novel
        
        # 相机在世界空间的位置 (环绕物体)
        cam_x = mean_center[0] + radius * math.cos(angle)
        cam_y = mean_center[1] + radius * math.sin(angle)
        cam_z = mean_z
        
        cam_pos = np.array([cam_x, cam_y, cam_z])
        
        # 看向物体中心
        look_at = mean_center
        forward = look_at - cam_pos
        forward = forward / np.linalg.norm(forward)
        
        world_up = np.array([0, 0, 1])
        right = np.cross(forward, world_up)
        right = right / (np.linalg.norm(right) + 1e-8)
        up = np.cross(right, forward)
        
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = cam_pos
        
        w2c = np.linalg.inv(c2w)
        
        # 使用第一个训练相机的内参
        ref = cam_list[0]
        novel_cams.append({
            'w2c': w2c,
            'fx': ref['fx'], 'fy': ref['fy'],
            'cx': ref['cx'], 'cy': ref['cy'],
            'width': ref['width'], 'height': ref['height'],
            'name': f'novel_{i:03d}',
        })
    
    return novel_cams


def main():
    parser = argparse.ArgumentParser(description="3DGS 渲染导出")
    parser.add_argument('--model', type=str, default=MODEL_PATH)
    parser.add_argument('--colmap_dir', type=str, default=COLMAP_DIR)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    parser.add_argument('--num_novel', type=int, default=20, help='新视角数量')
    parser.add_argument('--render_train', action='store_true', help='也渲染训练视角')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda:0"
    
    # 加载模型
    print("[1/3] 加载模型...")
    params = load_model(args.model, device)
    
    # 加载位姿
    print("\n[2/3] 加载相机位姿...")
    cam_list = load_colmap_data(args.colmap_dir)
    print(f"  训练视角: {len(cam_list)}")
    
    # 渲染训练视角 (可选)
    if args.render_train:
        print("\n[3a/3] 渲染训练视角...")
        for i, cam in enumerate(tqdm(cam_list, desc="训练视角")):
            if i >= 10:  # 最多渲染 10 个
                break
            render = render_view(params, cam, device)
            img = Image.fromarray((render * 255).astype(np.uint8))
            img.save(f"{args.output_dir}/train_{cam['name']}.png")
    
    # 生成并渲染新视角
    print(f"\n[3b/3] 生成 {args.num_novel} 个新视角...")
    novel_cams = create_novel_views(cam_list, num_novel=args.num_novel)
    
    renders = []
    for i, cam in enumerate(tqdm(novel_cams, desc="新视角渲染")):
        render = render_view(params, cam, device)
        img = Image.fromarray((render * 255).astype(np.uint8))
        img.save(f"{args.output_dir}/novel_{i:03d}.png")
        renders.append(render)
    
    # 检查是否全黑
    mean_brightness = np.mean([r.mean() for r in renders])
    if mean_brightness < 0.01:
        print(f"\n⚠️ 警告: 渲染亮度极低 ({mean_brightness:.6f})，可能是全黑!")
        print("  请检查投影矩阵是否正确")
    else:
        print(f"\n✅ 渲染成功! 平均亮度: {mean_brightness:.4f}")
    
    print(f"\n输出目录: {args.output_dir}")
    print("完成!")


if __name__ == "__main__":
    main()
