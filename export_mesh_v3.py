#!/usr/bin/env python3
"""
从 threestudio checkpoint 中导出 mesh (v3 - 修复版)。
关键修复: 支持 "auto" 阈值，添加密度场调试输出。

用法:
  python export_mesh_v3.py \
    --config outputs/dreamfusion-sd/.../configs/parsed.yaml \
    --ckpt outputs/dreamfusion-sd/.../ckpts/last.ckpt \
    --out exported_meshes/donut.obj \
    --threshold auto
"""
import os, sys, argparse
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
THREESTUDIO_DIR = os.path.join(SCRIPT_DIR, "threestudio")
sys.path.insert(0, THREESTUDIO_DIR)
os.chdir(THREESTUDIO_DIR)

from omegaconf import OmegaConf


def load_system_parsed(parsed_config_path: str, ckpt_path: str, device: str = "cuda:0"):
    """使用已解析的 parsed.yaml 和 checkpoint 重建 system"""
    import threestudio
    
    cfg = OmegaConf.load(parsed_config_path)
    system = threestudio.find(cfg.system_type)(cfg.system)
    
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if 'state_dict' in ckpt:
        system.load_state_dict(ckpt['state_dict'], strict=False)
    else:
        system.load_state_dict(ckpt, strict=False)
    
    system = system.to(device)
    system.eval()
    return system, cfg


def debug_density(geometry, bbox, n_samples=20000):
    """采样密度场，输出统计信息"""
    print(f"\n  [Debug] Sampling density at {n_samples} random points in bbox {bbox.cpu().numpy()}...")
    with torch.no_grad():
        # 在 bbox 中随机采样
        points = bbox[0] + torch.rand(n_samples, 3, device=geometry.device) * (bbox[1] - bbox[0])
        density = geometry.forward_density(points)
        d = density.cpu().numpy().flatten()
        
        print(f"  Density stats: min={d.min():.6f}, max={d.max():.4f}, mean={d.mean():.4f}, median={np.median(d):.4f}")
        print(f"  Density > 0.01: {np.mean(d > 0.01)*100:.1f}%")
        print(f"  Density > 1.0:   {np.mean(d > 1.0)*100:.1f}%")
        print(f"  Density > 5.0:   {np.mean(d > 5.0)*100:.1f}%")
        print(f"  Density > 10.0:  {np.mean(d > 10.0)*100:.1f}%")
        print(f"  Density > 20.0:  {np.mean(d > 20.0)*100:.1f}%")
        
        # 对于 auto 阈值，只考虑 > eps 的值
        pos_mask = d > 1e-5
        if pos_mask.sum() > 0:
            auto_threshold = d[pos_mask].mean()
            print(f"  Auto threshold (mean of positive): {auto_threshold:.4f}")
            return float(auto_threshold)
        else:
            print(f"  All densities <= 1e-5!")
            return 0.0


def extract_mesh(system, resolution: int = 128, threshold=None):
    """
    使用 threestudio 内置的 isosurface 方法提取 mesh。
    threshold: float 或 "auto"
    """
    from threestudio.models.mesh import Mesh
    
    geometry = system.geometry
    bbox = geometry.bbox
    
    print(f"  Bounding box: {bbox.cpu().numpy()}")
    print(f"  Resolution: {resolution}")
    print(f"  Threshold: {threshold}")
    
    # 先用调试模式检测密度场
    if threshold is None or threshold == "auto":
        auto_val = debug_density(geometry, bbox)
        if auto_val == 0.0:
            print("  WARNING: All densities are near zero. Mesh will likely be empty.")
        if threshold == "auto":
            threshold = auto_val
    else:
        debug_density(geometry, bbox)
    
    # 保存原始配置
    original_threshold = geometry.cfg.isosurface_threshold
    original_resolution = geometry.cfg.isosurface_resolution
    original_coarse = geometry.cfg.isosurface_coarse_to_fine
    
    geometry.cfg.isosurface_threshold = float(threshold)
    geometry.cfg.isosurface_resolution = resolution
    geometry.cfg.isosurface_coarse_to_fine = False
    
    try:
        geometry._initilize_isosurface_helper()
        
        print("  Running marching tetrahedra...")
        mesh: Mesh = geometry._isosurface(bbox)
        
        verts = mesh.v_pos.detach().cpu().numpy()
        faces = mesh.t_pos_idx.detach().cpu().numpy()
        
        print(f"  Mesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")
        return verts, faces
    finally:
        geometry.cfg.isosurface_threshold = original_threshold
        geometry.cfg.isosurface_resolution = original_resolution
        geometry.cfg.isosurface_coarse_to_fine = original_coarse


def save_mesh(verts, faces, out_path: str):
    """保存 mesh 为 OBJ 和点云"""
    import trimesh
    
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else '.', exist_ok=True)
    
    if len(verts) == 0:
        print(f"  ERROR: 0 vertices! Cannot save mesh.")
        return None
    
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    obj_path = out_path if out_path.endswith('.obj') else out_path + '.obj'
    mesh.export(obj_path)
    print(f"  OBJ saved: {obj_path} ({len(verts)} vertices, {len(faces)} faces)")
    
    # 点云
    pcd_path = out_path.rsplit('.', 1)[0] + '_pcd.ply'
    n_pts = min(100000, len(verts))
    if n_pts > 0:
        idx = np.random.choice(len(verts), n_pts, replace=False)
        pcd = trimesh.PointCloud(vertices=verts[idx])
        pcd.colors = np.ones((n_pts, 4), dtype=np.uint8) * 200
        pcd.colors[:, 3] = 255
        pcd.export(pcd_path)
        print(f"  PointCloud saved: {pcd_path} ({n_pts} points)")
    
    return obj_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='parsed.yaml config path')
    parser.add_argument('--ckpt', type=str, required=True, help='checkpoint path')
    parser.add_argument('--out', type=str, default='exported_meshes/output.obj')
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--threshold', type=str, default='auto', help='float or "auto"')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()
    
    # 解析 threshold
    try:
        threshold = float(args.threshold)
    except ValueError:
        threshold = args.threshold  # "auto"
    
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Output: {args.out}")
    print(f"Threshold: {threshold}")
    
    print("\n[1/3] Loading system from checkpoint...")
    system, cfg = load_system_parsed(args.config, args.ckpt, args.device)
    print(f"  System loaded: {type(system).__name__}")
    print(f"  Geometry: {type(system.geometry).__name__}")
    
    print("\n[2/3] Extracting mesh via marching tetrahedra...")
    verts, faces = extract_mesh(system, args.resolution, threshold)
    
    print("\n[3/3] Saving mesh...")
    save_mesh(verts, faces, args.out)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
