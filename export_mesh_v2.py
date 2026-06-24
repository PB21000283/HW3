#!/usr/bin/env python3
"""
从 threestudio checkpoint 中导出 mesh。
使用 threestudio 内置的 MarchingTetrahedra isosurface 方法。
不需要 nvdiffrast。

用法:
  cd threestudio && python ../export_mesh_v2.py \
    --config configs/dreamfusion-cup.yaml \
    --ckpt outputs/dreamfusion-cup/.../ckpts/last.ckpt \
    --out exported_meshes/cup.obj
"""
import os, sys, argparse
import numpy as np
import torch

# 设置 threestudio 路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
THREESTUDIO_DIR = os.path.join(SCRIPT_DIR, "threestudio")
sys.path.insert(0, THREESTUDIO_DIR)
os.chdir(THREESTUDIO_DIR)

import threestudio
from threestudio.utils.config import load_config
from omegaconf import OmegaConf


def load_system_from_ckpt(config_path: str, ckpt_path: str, device: str = "cuda:0"):
    """从config和checkpoint重建threestudio system"""
    # 加载配置
    cfg = load_config(config_path)
    
    # 创建system
    system = threestudio.find(cfg.system_type)(cfg.system)
    
    # 加载checkpoint
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if 'state_dict' in ckpt:
        system.load_state_dict(ckpt['state_dict'], strict=False)
    else:
        system.load_state_dict(ckpt, strict=False)
    
    system = system.to(device)
    system.eval()
    
    return system, cfg


def extract_mesh(system, resolution: int = 128, threshold: float = 25.0):
    """
    使用 threestudio 内置的 isosurface 方法提取 mesh。
    """
    from threestudio.models.isosurface import MarchingTetrahedraHelper
    from threestudio.models.mesh import Mesh
    
    geometry = system.geometry
    bbox = geometry.bbox  # [2, 3]
    
    print(f"  Bounding box: {bbox.cpu().numpy()}")
    print(f"  Resolution: {resolution}")
    print(f"  Threshold: {threshold}")
    
    # 临时修改 isosurface 配置以绕过 coarse_to_fine
    original_threshold = geometry.cfg.isosurface_threshold
    original_resolution = geometry.cfg.isosurface_resolution
    original_coarse = geometry.cfg.isosurface_coarse_to_fine
    
    geometry.cfg.isosurface_threshold = threshold
    geometry.cfg.isosurface_resolution = resolution
    geometry.cfg.isosurface_coarse_to_fine = False
    
    try:
        # 初始化 marching tetrahedra helper
        geometry._initilize_isosurface_helper()
        
        # 提取 mesh
        print("  Running marching tetrahedra...")
        mesh: Mesh = geometry._isosurface(bbox)
        
        verts = mesh.v_pos.detach().cpu().numpy()
        faces = mesh.t_pos_idx.detach().cpu().numpy()
        
        print(f"  Mesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")
        
        return verts, faces
    finally:
        # 恢复原配置
        geometry.cfg.isosurface_threshold = original_threshold
        geometry.cfg.isosurface_resolution = original_resolution
        geometry.cfg.isosurface_coarse_to_fine = original_coarse


def save_mesh(verts, faces, out_path: str):
    """保存 mesh 为 OBJ 和点云"""
    import trimesh
    
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else '.', exist_ok=True)
    
    # OBJ
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    obj_path = out_path if out_path.endswith('.obj') else out_path + '.obj'
    mesh.export(obj_path)
    print(f"  OBJ saved: {obj_path}")
    print(f"    Vertices: {len(verts)}, Faces: {len(faces)}")
    
    # 点云 (用于 3DGS 融合)
    pcd_path = out_path.rsplit('.', 1)[0] + '_pcd.ply'
    n_pts = min(100000, len(verts))
    idx = np.random.choice(len(verts), n_pts, replace=False)
    pcd = trimesh.PointCloud(vertices=verts[idx])
    # 添加颜色 (从albedo采样)
    pcd.colors = np.ones((n_pts, 4), dtype=np.uint8) * 200
    pcd.colors[:, 3] = 255
    pcd.export(pcd_path)
    print(f"  PointCloud saved: {pcd_path} ({n_pts} points)")
    
    return obj_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--out', type=str, default='exported_meshes/output.obj')
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--threshold', type=float, default=25.0)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()
    
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Output: {args.out}")
    
    # 加载 system
    print("\n[1/3] Loading system from checkpoint...")
    system, cfg = load_system_from_ckpt(args.config, args.ckpt, args.device)
    print(f"  System loaded: {type(system).__name__}")
    print(f"  Geometry: {type(system.geometry).__name__}")
    
    # 提取 mesh
    print("\n[2/3] Extracting mesh via marching tetrahedra...")
    verts, faces = extract_mesh(system, args.resolution, args.threshold)
    
    # 保存
    print("\n[3/3] Saving mesh...")
    save_mesh(verts, faces, args.out)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
