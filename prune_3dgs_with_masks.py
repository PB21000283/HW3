#!/usr/bin/env python3
"""
从预训练3DGS模型出发，利用mask做微调+高斯修剪，只保留前景物体。
思路：
1. 加载预训练model.ply
2. 用masked loss微调5000步（背景高斯收不到梯度，逐渐淡化）
3. 渲染所有训练视角，统计每个高斯对mask区域的贡献
4. 移除贡献为0的高斯（纯背景高斯）
5. 保存纯前景模型
"""
import os, sys, math, time
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation
import cv2

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
DEVICE = torch.device("cuda:1")

# Paths
PLY_PATH = BASE / "object_a_recon_v2/3dgs_output/model.ply"
COLMAP_DIR = BASE / "object_a_recon_v2/colmap_sparse/1"
MASK_DIR = BASE / "object_a_recon_v2/masks"
OUT_PLY = BASE / "object_a_recon_v2/3dgs_output_foreground/model.ply"
OUT_PLY.parent.mkdir(parents=True, exist_ok=True)

W, H = 1280, 720  # Render resolution (downsample from 1280x720 for speed if needed)

def load_colmap_data():
    """Load COLMAP sparse reconstruction using pycolmap."""
    import pycolmap
    recon = pycolmap.Reconstruction(str(COLMAP_DIR))
    
    views = []
    for iid, img in recon.images.items():
        cam = recon.cameras[img.camera_id]
        # Simple radial model: params = [f, cx, cy, k1]
        f, cx, cy = cam.params[0], cam.params[1], cam.params[2]
        
        # Scale intrinsics to render resolution
        scale_x = W / cam.width
        scale_y = H / cam.height
        fx = f * scale_x
        fy = f * scale_y
        cx_s = cx * scale_x
        cy_s = cy * scale_y
        
        K = torch.tensor([[fx, 0, cx_s], [0, fy, cy_s], [0, 0, 1]], dtype=torch.float32)
        
        # Camera pose: world-to-camera matrix from pycolmap
        # Image.cam_from_world gives 3x4 matrix [R|t]
        c2w = torch.tensor(img.cam_from_world().matrix(), dtype=torch.float32)  # 3x4
        # Convert to 4x4
        R = c2w[:3, :3]
        t = c2w[:3, 3]
        
        # world-to-camera: inverse of camera-to-world
        w2c = torch.eye(4, dtype=torch.float32)
        w2c[:3, :3] = R.T
        w2c[:3, 3] = -R.T @ t
        
        # Load mask
        mask_path = MASK_DIR / f"{img.name}.png"
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), 0)
            mask = cv2.resize(mask, (W, H))
            mask_t = torch.tensor(mask > 127, dtype=torch.float32, device=DEVICE)
        else:
            mask_t = torch.ones(H, W, device=DEVICE)
        
        views.append({
            'name': img.name,
            'K': K.to(DEVICE),
            'w2c': w2c.to(DEVICE),
            'mask': mask_t,
        })
    
    return views


def load_ply():
    """Load 3DGS model from PLY file."""
    ply = PlyData.read(str(PLY_PATH))
    v = ply['vertex']
    
    xyz = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEVICE)
    rgb = torch.tensor(np.stack([v['red'], v['green'], v['blue']], -1), dtype=torch.float32, device=DEVICE) / 255.0
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    sc = torch.tensor(np.stack([v[f'scale_{i}'] for i in range(3)], -1), dtype=torch.float32, device=DEVICE)
    ro = torch.tensor(np.stack([v[f'rot_{i}'] for i in range(4)], -1), dtype=torch.float32, device=DEVICE)
    ro = F.normalize(ro, dim=-1)
    
    return xyz, rgb, op, sc, ro


def save_ply(path, xyz, rgb, op, sc, ro):
    """Save 3DGS model to PLY."""
    xyz_np = xyz.cpu().numpy()
    rgb_np = (rgb.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    op_np = op.cpu().numpy()
    sc_np = sc.cpu().numpy()
    ro_np = ro.cpu().numpy()
    
    n = len(xyz_np)
    dt = np.empty(n, [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
    ])
    dt['x'] = xyz_np[:, 0]; dt['y'] = xyz_np[:, 1]; dt['z'] = xyz_np[:, 2]
    dt['nx'] = 0; dt['ny'] = 0; dt['nz'] = 0
    dt['red'] = rgb_np[:, 0]; dt['green'] = rgb_np[:, 1]; dt['blue'] = rgb_np[:, 2]
    dt['opacity'] = op_np
    dt['scale_0'] = sc_np[:, 0]; dt['scale_1'] = sc_np[:, 1]; dt['scale_2'] = sc_np[:, 2]
    dt['rot_0'] = ro_np[:, 0]; dt['rot_1'] = ro_np[:, 1]; dt['rot_2'] = ro_np[:, 2]; dt['rot_3'] = ro_np[:, 3]
    
    PlyData([PlyElement.describe(dt, 'vertex')]).write(str(path))
    print(f"  Saved: {path} ({n} gaussians)")


def main():
    from gsplat.rendering import rasterization
    
    print("=" * 60)
    print("3DGS Foreground Extraction via Mask Fine-tuning + Pruning")
    print("=" * 60)
    
    # Load data
    print("\n[1] Loading COLMAP views and masks...")
    views = load_colmap_data()
    print(f"  Loaded {len(views)} views with masks")
    
    print("\n[2] Loading pre-trained 3DGS model...")
    xyz, rgb, op, sc, ro = load_ply()
    n_total = len(xyz)
    print(f"  Loaded {n_total} gaussians")
    print(f"  XYZ: [{xyz[:,0].min():.1f},{xyz[:,0].max():.1f}] x [{xyz[:,1].min():.1f},{xyz[:,1].max():.1f}] x [{xyz[:,2].min():.1f},{xyz[:,2].max():.1f}]")
    
    # Phase 1: Fine-tune with masked loss
    print(f"\n[3] Fine-tuning with masked loss (5000 iters)...")
    
    # Enable gradients for fine-tuning
    xyz = xyz.clone().detach().requires_grad_(True)
    rgb = rgb.clone().detach().requires_grad_(True)
    op = op.clone().detach().requires_grad_(True)
    sc = sc.clone().detach().requires_grad_(True)
    ro = ro.clone().detach().requires_grad_(True)
    
    params = [xyz, rgb, op, sc, ro]
    optimizer = torch.optim.Adam(params, lr=0.0005)
    
    bg_color = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
    
    for it in range(5000):
        # Pick a random view
        view = views[it % len(views)]
        K = view['K']
        w2c = view['w2c']
        mask = view['mask']
        
        # Render
        rc, al, _ = rasterization(
            means=xyz,
            quats=ro,
            scales=torch.exp(sc),
            opacities=torch.sigmoid(op),
            colors=torch.sigmoid(rgb),
            viewmats=w2c[None],
            Ks=K[None],
            width=W, height=H,
            packed=False,
            sh_degree=None,
            backgrounds=bg_color[None, None, None, :],
        )
        
        rendered = rc[0]  # [H, W, 3]
        alpha = al[0, ..., 0]  # [H, W]
        
        # Load ground truth image
        gt_path = BASE / "object_a_recon_v2/images" / view['name']
        if gt_path.exists():
            gt = cv2.imread(str(gt_path))
            gt = cv2.resize(gt, (W, H))
            gt_t = torch.tensor(gt[..., ::-1] / 255.0, dtype=torch.float32, device=DEVICE)  # BGR->RGB
        else:
            gt_t = rendered.detach()
        
        # L1 + SSIM loss, masked
        diff = rendered - gt_t
        l1 = (diff.abs() * mask[..., None]).mean()
        
        # Simple SSIM approximation using masked L2
        l2 = (diff.pow(2) * mask[..., None]).mean()
        
        # Alpha regularization: encourage alpha in mask region, discourage outside
        alpha_mask_in = (alpha * mask).mean()
        alpha_mask_out = (alpha * (1 - mask)).mean()
        
        loss = l1 + 0.2 * l2 - 0.01 * alpha_mask_in + 0.05 * alpha_mask_out
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if it % 500 == 0:
            with torch.no_grad():
                sig_op = torch.sigmoid(op)
                print(f"  iter {it:5d} | loss={loss.item():.4f} | "
                      f"α_in={alpha_mask_in.item():.4f} α_out={alpha_mask_out.item():.4f} | "
                      f"op_mean={sig_op.mean().item():.4f}")
    
    # Phase 2: Render all views and accumulate contribution
    print(f"\n[4] Accumulating per-gaussian contributions across {len(views)} views...")
    
    with torch.no_grad():
        contributions = torch.zeros(n_total, device=DEVICE)
        
        for vi, view in enumerate(views):
            K = view['K']
            w2c = view['w2c']
            mask = view['mask']
            
            rc, al, info = rasterization(
                means=xyz,
                quats=ro,
                scales=torch.exp(sc),
                opacities=torch.sigmoid(op),
                colors=torch.sigmoid(rgb),
                viewmats=w2c[None],
                Ks=K[None],
                width=W, height=H,
                packed=False,
                sh_degree=None,
                backgrounds=bg_color[None, None, None, :],
            )
            
            alpha = al[0, ..., 0]  # [H, W]
            mask_alpha = alpha * mask  # Alpha in mask region
            
            # Each gaussian contributes where its projected alpha > 0 in mask
            # We approximate by checking if the gaussian's center projects into mask
            # More accurate: check if any pixel with alpha from this gaussian is in mask
            # For simplicity: check if the gaussian's projected center is in mask area
            
            # Actually, we iterate per-gaussian by rendering each alone
            # But that's slow. Instead use the fact that the final alpha contains contributions
            # Conservative approach: mark gaussians whose center projects near mask
            
            # Project all centers to this view
            means_homo = torch.cat([xyz, torch.ones(n_total, 1, device=DEVICE)], dim=-1)
            cam_coords = means_homo @ w2c.T  # [N, 4]
            z = cam_coords[:, 2]
            
            # Project to image
            pts_img = cam_coords[:, :3] @ K.T  # [N, 3]
            px = pts_img[:, 0] / (pts_img[:, 2] + 1e-8)
            py = pts_img[:, 1] / (pts_img[:, 2] + 1e-8)
            
            in_view = (z > 0.1) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            
            # Check if in mask
            px_l = px.long().clamp(0, W-1)
            py_l = py.long().clamp(0, H-1)
            in_mask = in_view & (mask[py_l, px_l] > 0.5)
            
            contributions += in_mask.float()
            
            if vi % 30 == 0:
                print(f"  view {vi+1}/{len(views)} | in_mask={in_mask.sum().item()}")
    
    # Phase 3: Prune gaussians with zero contribution
    print(f"\n[5] Pruning gaussians...")
    
    min_views = max(1, len(views) * 0.1)  # Must be visible in at least 10% of views
    keep = contributions > min_views
    
    print(f"  Contributions: min={contributions.min().item():.0f} max={contributions.max().item():.0f} mean={contributions.mean().item():.1f}")
    print(f"  Threshold: > {min_views:.0f} views")
    print(f"  Keeping: {keep.sum().item()} / {n_total} gaussians")
    
    # Show contribution distribution
    contrib_np = contributions.cpu().numpy()
    for pct in [50, 75, 90, 95]:
        print(f"  P{pct}: {np.percentile(contrib_np[contrib_np>0], pct):.0f} views")
    
    xyz_pruned = xyz[keep].detach()
    rgb_pruned = torch.sigmoid(rgb[keep]).detach()
    op_pruned = torch.sigmoid(op[keep]).detach()
    sc_pruned = torch.exp(sc[keep]).detach()
    ro_pruned = F.normalize(ro[keep].detach(), dim=-1)
    
    print(f"\n  Pruned model:")
    print(f"  XYZ: [{xyz_pruned[:,0].min():.1f},{xyz_pruned[:,0].max():.1f}] x [{xyz_pruned[:,1].min():.1f},{xyz_pruned[:,1].max():.1f}] x [{xyz_pruned[:,2].min():.1f},{xyz_pruned[:,2].max():.1f}]")
    print(f"  RGB mean: ({rgb_pruned[:,0].mean():.3f},{rgb_pruned[:,1].mean():.3f},{rgb_pruned[:,2].mean():.3f})")
    
    save_ply(OUT_PLY, xyz_pruned, rgb_pruned, op_pruned, sc_pruned, ro_pruned)
    
    print(f"\n✅ Done! Foreground model saved to {OUT_PLY}")


if __name__ == "__main__":
    main()
