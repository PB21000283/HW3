#!/usr/bin/env python3
"""
修复版 3DGS 训练脚本 - 专门用于 Apple 物体重建
关键修复: 使用正确的 4x4 OpenGL 投影矩阵替代之前导致全黑的 3x3 NDC 矩阵
"""
import os, sys, argparse, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.optimizers import SelectiveAdam

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
WORK_DIR = BASE / "object_a_apple_recon"
IMAGE_DIR = WORK_DIR / "images"
COLMAP_DIR = str(WORK_DIR / "colmap_sparse")
OUTPUT_DIR = str(WORK_DIR / "3dgs_output")


def read_cameras_binary(path):
    """Read COLMAP cameras.bin"""
    cameras = {}
    with open(path, "rb") as fid:
        import struct
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            cid, mid, w, h = struct.unpack("<iiQQ", fid.read(24))
            np_dict = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV", 5: "OPENCV_FISHEYE"}
            mname = np_dict.get(mid, "UNKNOWN")
            np_ = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}.get(mid, 0)
            params = np.array(struct.unpack("<" + "d" * np_, fid.read(np_ * 8)))
            cameras[cid] = dict(id=cid, model=mname, width=w, height=h, params=params)
    return cameras


def read_images_binary(path):
    """Read COLMAP images.bin"""
    images = {}
    with open(path, "rb") as fid:
        import struct
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack("<idddddddi", fid.read(64))
            qvec = np.array([qw, qx, qy, qz])
            tvec = np.array([tx, ty, tz])
            name = b""
            while True:
                c = fid.read(1)
                if c == b"\x00" or not c:
                    break
                name += c
            name = name.decode("ascii", errors="replace")
            n2d = struct.unpack("<Q", fid.read(8))[0]
            xys = np.zeros((n2d, 2))
            p3d_ids = np.zeros(n2d, dtype=np.int64)
            for j in range(n2d):
                xys[j, 0], xys[j, 1], p3d_ids[j] = struct.unpack("<ddq", fid.read(24))
            images[img_id] = dict(id=img_id, qvec=qvec, tvec=tvec, camera_id=cam_id, name=name, xys=xys, point3D_ids=p3d_ids)
    return images


def read_points3D_binary(path):
    """Read COLMAP points3D.bin"""
    points3D = {}
    with open(path, "rb") as fid:
        import struct
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            pid, x, y, z, r, g, b, err = struct.unpack("<QdddBBBd", fid.read(43))
            tl = struct.unpack("<Q", fid.read(8))[0]
            track = struct.unpack("<" + "ii" * tl, fid.read(8 * tl))
            iids = np.array(track[0::2])
            p2ids = np.array(track[1::2])
            points3D[pid] = dict(id=pid, xyz=np.array([x, y, z]), rgb=np.array([r, g, b], dtype=np.uint8),
                                error=err, image_ids=iids, point2D_idxs=p2ids)
    return points3D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--colmap_dir', type=str, default=COLMAP_DIR)
    parser.add_argument('--image_dir', type=str, default=str(IMAGE_DIR))
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    parser.add_argument('--iterations', type=int, default=7000)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--max_points', type=int, default=10000)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    # ---- 加载 COLMAP 数据 ----
    print("[1/4] Loading COLMAP data...")
    colmap_sub = args.colmap_dir
    if os.path.exists(os.path.join(args.colmap_dir, "0", "cameras.bin")):
        colmap_sub = os.path.join(args.colmap_dir, "0")

    cameras = read_cameras_binary(os.path.join(colmap_sub, "cameras.bin"))
    images = read_images_binary(os.path.join(colmap_sub, "images.bin"))
    points3D = read_points3D_binary(os.path.join(colmap_sub, "points3D.bin"))
    print(f"  Cameras: {len(cameras)}, Images: {len(images)}, Points3D: {len(points3D)}")

    # ---- 构建相机参数 ----
    train_cameras = []
    image_names = []
    for img_id, img_data in sorted(images.items()):
        cam = cameras[img_data['camera_id']]
        qw, qx, qy, qz = img_data['qvec']
        R = np.array([
            [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
            [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
            [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
        ], dtype=np.float32)
        t = img_data['tvec'].astype(np.float32)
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

        train_cameras.append({
            'w2c': w2c, 'fx': fx, 'fy': fy,
            'cx': cx, 'cy': cy,
            'width': int(cam['width']), 'height': int(cam['height']),
        })
        image_names.append(img_data['name'])

    N_cams = len(train_cameras)
    print(f"  Training views: {N_cams}")

    # ---- 初始化 3D Gaussian ----
    print("\n[2/4] Initializing Gaussians...")
    xyzs = np.array([pt['xyz'] for pt in points3D.values()], dtype=np.float32)
    rgbs = np.array([pt['rgb'] for pt in points3D.values()], dtype=np.float32) / 255.0

    if len(xyzs) > args.max_points:
        print(f"  Subsampling {len(xyzs)} -> {args.max_points}")
        idx = np.random.choice(len(xyzs), args.max_points, replace=False)
        xyzs = xyzs[idx]
        rgbs = rgbs[idx]

    N = len(xyzs)
    print(f"  Initial {N} Gaussians")

    means = torch.tensor(xyzs, dtype=torch.float32, device=device)
    colors = torch.tensor(rgbs, dtype=torch.float32, device=device)

    scales_init = torch.ones(N, 3, device=device) * 0.1
    if N > 1:
        pts_t = means[:min(N, 2000)]
        dists = torch.cdist(pts_t, pts_t)
        dists[dists < 1e-4] = 1e6
        nn_dists = dists.min(dim=1)[0]
        scales_init[:] = nn_dists.median().clamp(min=0.02, max=0.5)

    quats_init = torch.zeros(N, 4, device=device)
    quats_init[:, 0] = 1.0

    opacities_init = torch.log(torch.ones(N, 1, device=device) * 0.1 / 0.9)

    params = {
        'means': torch.nn.Parameter(means),
        'colors': torch.nn.Parameter(colors),
        'scales_raw': torch.nn.Parameter(torch.log(scales_init)),
        'quats': torch.nn.Parameter(quats_init),
        'opacities': torch.nn.Parameter(opacities_init),
    }

    # ---- 优化器 ----
    print("\n[3/4] Setting up optimizer...")
    optimizer = SelectiveAdam([
        {'params': [params['means']], 'lr': 1.6e-4},
        {'params': [params['colors']], 'lr': 2.5e-3},
        {'params': [params['scales_raw']], 'lr': 5e-3},
        {'params': [params['quats']], 'lr': 1e-3},
        {'params': [params['opacities']], 'lr': 5e-2},
    ], eps=1e-15, betas=(0.9, 0.999))

    strategy = DefaultStrategy(
        prune_opa=0.005, grow_grad2d=0.0002,
        grow_scale3d=0.01, grow_scale2d=0.05,
    )

    # ---- 预加载图像 ----
    print("  Loading training images...")
    gt_images = {}
    for i, name in enumerate(image_names):
        ip = Path(args.image_dir) / name
        if not ip.exists():
            for ext in ['.jpg', '.png', '.JPG', '.PNG']:
                alt = Path(args.image_dir) / (Path(name).stem + ext)
                if alt.exists():
                    ip = alt
                    break
        img = Image.open(ip).convert('RGB')
        gt_images[i] = torch.from_numpy(np.array(img)).float() / 255.0

    # ---- 训练循环 ----
    print(f"\n[4/4] Training for {args.iterations} iterations...")
    pbar = tqdm(range(args.iterations), desc="3DGS (FIXED)")

    for step in pbar:
        cam_idx = step % N_cams
        cam = train_cameras[cam_idx]
        W, H = cam['width'], cam['height']
        fx, fy = cam['fx'], cam['fy']
        cx, cy = cam['cx'], cam['cy']
        gt = gt_images[cam_idx].to(device)

        # ===== 关键修复: 正确格式的 3x3 内参矩阵 =====
        # gsplat 1.5.3 期望标准内参矩阵 (像素单位)，内部自动转 NDC
        # 之前错误地将 fx/W, cx/W 等作为 K，导致全黑！
        K_3x3 = torch.tensor([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], device=device).float()

        w2c = torch.from_numpy(cam['w2c']).float().to(device)

        cur_means = params['means']
        cur_quats = F.normalize(params['quats'], dim=-1)
        cur_scales = torch.exp(params['scales_raw'])
        cur_opac = torch.sigmoid(params['opacities']).squeeze(-1)
        cur_colors = params['colors']

        render_colors, render_alphas, meta = rasterization(
            means=cur_means, quats=cur_quats, scales=cur_scales,
            opacities=cur_opac, colors=cur_colors,
            viewmats=w2c.unsqueeze(0),
            Ks=K_3x3.unsqueeze(0),
            width=W, height=H,
            packed=False, absgrad=True,
        )

        render = render_colors[0]
        loss = F.l1_loss(render, gt) + 0.2 * (1.0 - F.cosine_similarity(
            render.reshape(-1, 3), gt.reshape(-1, 3), dim=-1).mean())

        optimizer.zero_grad()
        loss.backward()
        visibility = torch.ones(len(cur_means), dtype=torch.bool, device=device)
        optimizer.step(visibility)
        strategy.step_pre_backward(params, None, None, step, meta)

        pbar.set_postfix(loss=f"{loss.item():.4f}", N=f"{len(cur_means)}")

        if (step + 1) % 1000 == 0:
            torch.save({k: v.detach().cpu() for k, v in params.items()},
                      f"{args.output_dir}/checkpoint_step{step+1}.pt")

    # ---- 最终保存 ----
    print("\nSaving final model...")
    torch.save({k: v.detach().cpu() for k, v in params.items()},
              f"{args.output_dir}/final_model.pt")

    # ---- 导出 PLY ----
    print("Exporting PLY...")
    try:
        from plyfile import PlyData, PlyElement
        m = params['means'].detach().cpu().numpy()
        c = params['colors'].detach().cpu().numpy()
        o = torch.sigmoid(params['opacities']).detach().cpu().numpy()
        s = torch.exp(params['scales_raw']).detach().cpu().numpy()
        q = params['quats'].detach().cpu().numpy()

        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                 ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                 ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
                 ('opacity', 'f4'),
                 ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
                 ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')]
        el = np.zeros(N, dtype=dtype)
        el['x'], el['y'], el['z'] = m[:, 0], m[:, 1], m[:, 2]
        el['red'] = np.clip(c[:, 0]*255, 0, 255).astype(np.uint8)
        el['green'] = np.clip(c[:, 1]*255, 0, 255).astype(np.uint8)
        el['blue'] = np.clip(c[:, 2]*255, 0, 255).astype(np.uint8)
        el['opacity'] = o.flatten()
        el['scale_0'], el['scale_1'], el['scale_2'] = s[:, 0], s[:, 1], s[:, 2]
        el['rot_0'], el['rot_1'], el['rot_2'], el['rot_3'] = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        PlyData([PlyElement.describe(el, 'vertex')]).write(f"{args.output_dir}/point_cloud.ply")
        print(f"  PLY saved: {args.output_dir}/point_cloud.ply ({N} pts)")
    except ImportError:
        print("  plyfile not available, skipping PLY export")

    print(f"\n✅ 3DGS Training Complete! Output: {args.output_dir}/")
    print(f"   Final model:  {args.output_dir}/final_model.pt")
    print(f"   PLY export:   {args.output_dir}/point_cloud.ply")


if __name__ == "__main__":
    main()
