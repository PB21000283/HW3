#!/usr/bin/env python3
"""
简化版：从预训练3DGS模型出发，用mask做中心投影可见性投票，保留前景高斯。
原理：对每张训练图，把所有高斯的3D中心投影到图像上，检查是否落在mask区域内。
在足够多视角中落在mask内的高斯保留为前景。
"""
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from plyfile import PlyData, PlyElement
import cv2

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
DEVICE = torch.device("cuda:1")

PLY_PATH = BASE / "object_a_recon_v2/3dgs_output/model.ply"
COLMAP_DIR = BASE / "object_a_recon_v2/colmap_sparse/1"
MASK_DIR = BASE / "object_a_recon_v2/masks"
OUT_PLY = BASE / "object_a_recon_v2/3dgs_output_foreground/model.ply"
OUT_PLY.parent.mkdir(parents=True, exist_ok=True)

W, H = 1280, 720

def load_model():
    """Load 3DGS model. All values are already activated."""
    ply = PlyData.read(str(PLY_PATH))
    v = ply['vertex']
    
    xyz = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEVICE)
    rgb = torch.tensor(np.stack([v['red'], v['green'], v['blue']], -1), dtype=torch.float32, device=DEVICE) / 255.0
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    sc = torch.tensor(np.stack([v[f'scale_{i}'] for i in range(3)], -1), dtype=torch.float32, device=DEVICE)
    ro = torch.tensor(np.stack([v[f'rot_{i}'] for i in range(4)], -1), dtype=torch.float32, device=DEVICE)
    ro = F.normalize(ro, dim=-1)
    
    return xyz, rgb, op, sc, ro


def load_views():
    """Load COLMAP camera poses and masks."""
    import pycolmap
    recon = pycolmap.Reconstruction(str(COLMAP_DIR))
    
    views = []
    for iid, img in recon.images.items():
        cam = recon.cameras[img.camera_id]
        f, cx, cy = cam.params[0], cam.params[1], cam.params[2]
        
        # Scale to render resolution
        sx = W / cam.width
        sy = H / cam.height
        
        K = torch.tensor([
            [f*sx, 0, cx*sx],
            [0, f*sy, cy*sy],
            [0, 0, 1]
        ], dtype=torch.float32, device=DEVICE)
        
        # Camera-to-world → world-to-camera
        c2w = torch.tensor(img.cam_from_world().matrix(), dtype=torch.float32)
        R = c2w[:3, :3]
        t = c2w[:3, 3]
        
        w2c = torch.eye(4, device=DEVICE)
        w2c[:3, :3] = R.T
        w2c[:3, 3] = -R.T @ t
        
        # Mask
        mask_path = MASK_DIR / f"{img.name}.png"
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), 0)
            mask = cv2.resize(mask, (W, H))
            mask_t = torch.tensor(mask > 127, dtype=torch.float32, device=DEVICE)
        else:
            mask_t = torch.ones(H, W, device=DEVICE)
        
        views.append({'name': img.name, 'K': K, 'w2c': w2c, 'mask': mask_t})
    
    return views


def save_ply(path, xyz, rgb, op, sc, ro):
    """Save foreground PLY."""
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
    print("=" * 60)
    print("3DGS Foreground Extraction via Mask Visibility Voting")
    print("=" * 60)
    
    # Load
    print("\n[1] Loading model...")
    xyz, rgb, op, sc, ro = load_model()
    n_total = len(xyz)
    print(f"  {n_total} gaussians")
    
    print("\n[2] Loading views and masks...")
    views = load_views()
    print(f"  {len(views)} views")
    
    # Vote: project each gaussian center, check if in mask
    print(f"\n[3] Voting across {len(views)} views...")
    contributions = torch.zeros(n_total, device=DEVICE)
    
    for vi, view in enumerate(views):
        w2c = view['w2c']
        K = view['K']
        mask = view['mask']
        
        # Project centers to camera
        ones = torch.ones(n_total, 1, device=DEVICE)
        means_h = torch.cat([xyz, ones], dim=-1)  # [N, 4]
        cam = means_h @ w2c.T  # [N, 4]
        z = cam[:, 2]
        
        # Project to image
        img_pts = cam[:, :3] @ K.T  # [N, 3]
        px = img_pts[:, 0] / (img_pts[:, 2] + 1e-8)
        py = img_pts[:, 1] / (img_pts[:, 2] + 1e-8)
        
        in_front = z > 0.1
        in_frame = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        in_view = in_front & in_frame
        
        # Check mask at projected locations
        px_l = px.long().clamp(0, W-1)
        py_l = py.long().clamp(0, H-1)
        in_mask = in_view & (mask[py_l, px_l] > 0.5)
        
        contributions += in_mask.float()
        
        if vi % 30 == 0:
            print(f"  view {vi+1:3d}/{len(views)} | in_mask={in_mask.sum().item()}")
    
    # Prune
    print(f"\n[4] Pruning...")
    min_views = max(1, len(views) * 0.15)  # 15% of views
    keep = contributions >= min_views
    
    print(f"  Contribution stats: min={contributions.min():.0f} max={contributions.max():.0f} mean={contributions.mean():.1f}")
    print(f"  Threshold: >= {min_views:.0f} views")
    print(f"  Keeping: {keep.sum().item()} / {n_total}")
    
    contrib_np = contributions.cpu().numpy()
    for p in [50, 75, 90, 95]:
        vals = contrib_np[contrib_np > 0]
        if len(vals) > 0:
            print(f"  P{p} of positive: {np.percentile(vals, p):.0f} views")
    
    xyz_f = xyz[keep]
    rgb_f = rgb[keep]
    op_f = op[keep]
    sc_f = sc[keep]
    ro_f = ro[keep]
    
    print(f"\n  Foreground model:")
    print(f"  XYZ: [{xyz_f[:,0].min():.1f},{xyz_f[:,0].max():.1f}] x [{xyz_f[:,1].min():.1f},{xyz_f[:,1].max():.1f}] x [{xyz_f[:,2].min():.1f},{xyz_f[:,2].max():.1f}]")
    print(f"  Size: {max(xyz_f.max(0).values - xyz_f.min(0).values):.1f}")
    print(f"  RGB mean: ({rgb_f[:,0].mean():.3f},{rgb_f[:,1].mean():.3f},{rgb_f[:,2].mean():.3f})")
    print(f"  Opacity mean: {op_f.mean():.4f}")
    
    save_ply(OUT_PLY, xyz_f, rgb_f, op_f, sc_f, ro_f)
    print("\n✅ Done!")


if __name__ == "__main__":
    main()
