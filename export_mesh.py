#!/usr/bin/env python3
"""
从 threestudio DreamFusion/Zero123 checkpoint 中提取 mesh。
使用 marching cubes 从 implicit-volume geometry 导出 OBJ。

用法:
  python export_mesh.py --ckpt <path> --out <path> [--resolution 256] [--threshold 10.0]
"""
import os, sys, argparse
import numpy as np
import torch
import trimesh
from skimage import measure
from tqdm import tqdm

# threestudio 路径
THREESTUDIO_DIR = "/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/threestudio"
sys.path.insert(0, THREESTUDIO_DIR)


def contract_to_unisphere(points, bbox, unbounded=False):
    """Pseudo-contract to unisphere (for bounded volumes, identity)"""
    return points


def extract_geometry_from_ckpt(ckpt_path, device='cpu'):
    """从checkpoint中提取geometry的state_dict和配置信息"""
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt['state_dict']
    
    # 提取geometry相关的键
    geo_sd = {}
    for k, v in sd.items():
        if k.startswith('geometry.'):
            geo_sd[k[len('geometry.'):]] = v
    
    # 检测encoding类型和参数
    n_levels = 0
    n_features_per_level = 0
    base_resolution = 16
    per_level_scale = 1.447269237440378
    log2_hashmap_size = 19
    n_input_dims = 3
    start_level = 0
    
    for k, v in geo_sd.items():
        if 'hash_tables' in k:
            # 格式: encoding.encoding.encoding.hash_tables.N
            parts = k.split('.')
            idx = int(parts[-1])
            n_levels = max(n_levels, idx + 1)
            # 从shape推算 n_features_per_level
            if v.dim() >= 2:
                n_features_per_level = v.shape[1]
    
    # 检测density_network架构
    density_layers = []
    for k in sorted(geo_sd.keys()):
        if k.startswith('density_network.layers.') and k.endswith('.weight'):
            density_layers.append(geo_sd[k].shape[0])
    
    print(f"  Geometry info:")
    print(f"    Encoding: {n_levels} levels, {n_features_per_level} features/level")
    print(f"    Density MLP: {density_layers}")
    print(f"    bbox: {geo_sd.get('bbox', 'default').shape if 'bbox' in geo_sd else 'default'}")
    
    return geo_sd, {
        'n_levels': n_levels,
        'n_features_per_level': max(n_features_per_level, 2),
        'base_resolution': base_resolution,
        'per_level_scale': per_level_scale,
        'log2_hashmap_size': log2_hashmap_size,
        'n_input_dims': n_input_dims,
        'density_layers': density_layers,
    }


def build_hash_grid_encoding(geo_sd, info):
    """构建HashGrid编码器"""
    try:
        import tinycudann as tcnn
    except ImportError:
        print("  WARNING: tinycudann not available, using PyTorch fallback")
        return None
    
    encoding_config = {
        "otype": "HashGrid",
        "n_levels": info['n_levels'],
        "n_features_per_level": info['n_features_per_level'],
        "base_resolution": info['base_resolution'],
        "per_level_scale": info['per_level_scale'],
        "log2_hashmap_size": info['log2_hashmap_size'],
    }
    
    # Check if progressive encoding
    if info['n_levels'] == 16 and 'encoding.encoding.encoding.hash_tables' in str(geo_sd.keys()):
        encoding_config['otype'] = 'HashGrid'
    
    encoding = tcnn.Encoding(
        n_input_dims=info['n_input_dims'],
        encoding_config=encoding_config,
    )
    
    # Load weights
    encoding_state = {}
    for k, v in geo_sd.items():
        if 'hash_tables' in k:
            # tcnn params are named 'params'
            idx = int(k.split('.')[-1])
            encoding_state[f'params.{idx}'] = v
    
    encoding.load_state_dict(encoding_state)
    return encoding


def custom_hash_encode(points, geo_sd, info):
    """
    用纯PyTorch实现HashGrid encoding的前向传播。
    兼容ProgressiveBandHashGrid (start_level可以跳过前面的levels)
    """
    n_levels = info['n_levels']
    n_features = info['n_features_per_level']
    base_res = info['base_resolution']
    per_level_scale = info['per_level_scale']
    log2_hashmap = info['log2_hashmap_size']
    T = 2 ** log2_hashmap
    
    N = points.shape[0]
    device = points.device
    dtype = points.dtype
    
    # 获取hash tables
    hash_tables = []
    for i in range(n_levels):
        key = f'encoding.encoding.encoding.hash_tables.{i}'
        if key in geo_sd:
            hash_tables.append(geo_sd[key].to(device))
        else:
            # 对于progressive encoding，某些level可能不存在
            break
    
    if len(hash_tables) == 0:
        # 尝试另一种key格式
        for i in range(n_levels):
            found = False
            for k in geo_sd:
                if f'hash_tables.{i}' in k:
                    hash_tables.append(geo_sd[k].to(device))
                    found = True
                    break
            if not found:
                break
    
    actual_n_levels = len(hash_tables)
    if actual_n_levels == 0:
        raise ValueError("No hash tables found in state dict")
    
    # 对每个level计算hash encoding
    outputs = []
    
    for l in range(actual_n_levels):
        resolution = int(base_res * (per_level_scale ** l))
        hash_table = hash_tables[l]  # [T, n_features]
        
        # 计算voxel坐标
        scaled = points * resolution
        voxel_min = torch.floor(scaled).to(torch.int64)
        
        # Simple hash (使用XOR)
        primes = torch.tensor([1, 2654435761, 805459861], dtype=torch.int64, device=device)
        hash_idx = (voxel_min[:, 0].to(torch.int64) * primes[0] ^
                    voxel_min[:, 1].to(torch.int64) * primes[1] ^
                    voxel_min[:, 2].to(torch.int64) * primes[2])
        hash_idx = hash_idx.abs() % T
        
        features = hash_table[hash_idx]
        outputs.append(features)
    
    return torch.cat(outputs, dim=-1)


def build_density_network(geo_sd, info):
    """构建density MLP"""
    layers = info['density_layers']
    net = torch.nn.Sequential()
    
    # Input: encoding features -> hidden layers -> 1 (density)
    mlp_keys = sorted([k for k in geo_sd.keys() if k.startswith('density_network.layers.') and k.endswith('.weight')])
    
    for i, key in enumerate(mlp_keys):
        weight = geo_sd[key]
        bias_key = key.replace('.weight', '.bias')
        bias = geo_sd.get(bias_key, torch.zeros(weight.shape[0]))
        
        linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
        linear.weight.data = weight
        linear.bias.data = bias
        net.add_module(f'linear_{i}', linear)
        
        if i < len(mlp_keys) - 1:
            net.add_module(f'relu_{i}', torch.nn.ReLU())
    
    return net


def extract_mesh_from_density(
    geo_sd, info, 
    resolution=256, 
    threshold=10.0,
    bbox_size=2.0,
    device='cpu',
    batch_size=65536
):
    """
    通过marching cubes提取mesh
    """
    print(f"  Building density field on {resolution}^3 grid...")
    
    # Create 3D grid
    x = torch.linspace(-bbox_size, bbox_size, resolution, device=device)
    y = torch.linspace(-bbox_size, bbox_size, resolution, device=device)
    z = torch.linspace(-bbox_size, bbox_size, resolution, device=device)
    
    xx, yy, zz = torch.meshgrid(x, y, z, indexing='ij')
    points = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=-1)  # [N, 3]
    
    # Build density network
    density_net = build_density_network(geo_sd, info).to(device)
    density_net.eval()
    
    # Compute density in batches
    densities = []
    n_points = points.shape[0]
    actual_n_levels = sum(1 for k in geo_sd if 'hash_tables' in k and '.0' not in k.split('.')[-2:-1])
    
    n_feat = actual_n_levels * info['n_features_per_level']
    
    for i in tqdm(range(0, n_points, batch_size), desc="  Computing density"):
        batch = points[i:i+batch_size]
        
        # Hash encoding
        features = custom_hash_encode(batch, geo_sd, info)  # [B, n_feat]
        
        # Density MLP
        with torch.no_grad():
            density = density_net(features)  # [B, 1]
        
        densities.append(density.cpu())
    
    densities = torch.cat(densities, dim=0).reshape(resolution, resolution, resolution).numpy()
    
    print(f"  Density range: [{densities.min():.2f}, {densities.max():.2f}]")
    print(f"  Running marching cubes with threshold={threshold}...")
    
    # Marching cubes via skimage
    verts, faces, normals, values = measure.marching_cubes(
        densities, 
        level=threshold,
        spacing=(2*bbox_size/resolution, 2*bbox_size/resolution, 2*bbox_size/resolution)
    )
    
    # Shift to center
    verts -= bbox_size
    
    print(f"  Mesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")
    
    return verts, faces


def export_glb_pcl(verts, faces, out_path):
    """通过trimesh导出OBJ和GLB格式，同时从mesh采样点云"""
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    
    # 导出OBJ
    obj_path = out_path.rsplit('.', 1)[0] + '.obj'
    mesh.export(obj_path)
    print(f"  OBJ saved: {obj_path} ({verts.shape[0]} verts, {faces.shape[0]} faces)")
    
    # 导出GLB (用于Blender)
    glb_path = out_path.rsplit('.', 1)[0] + '.glb'
    mesh.export(glb_path)
    print(f"  GLB saved: {glb_path}")
    
    # 导出点云 (用于后续3DGS融合)
    pcd_path = out_path.rsplit('.', 1)[0] + '_pcd.ply'
    n_samples = 100000
    if len(verts) > n_samples:
        idx = np.random.choice(len(verts), n_samples, replace=False)
    else:
        idx = np.arange(len(verts))
    pcd = trimesh.PointCloud(vertices=verts[idx])
    pcd.export(pcd_path)
    print(f"  PointCloud saved: {pcd_path} ({len(idx)} points)")
    
    return obj_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, 
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/threestudio/outputs/dreamfusion-cup/a_ceramic_coffee_cup@20260620-011340/ckpts/last.ckpt')
    parser.add_argument('--out', type=str,
                        default='/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3/threestudio/outputs/exported_meshes/cup.obj')
    parser.add_argument('--resolution', type=int, default=256)
    parser.add_argument('--threshold', type=float, default=10.0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--bbox', type=float, default=2.0)
    args = parser.parse_args()
    
    print(f"Extracting mesh from: {args.ckpt}")
    print(f"Output: {args.out}")
    
    # Step 1: Load geometry
    print("\n[1/4] Loading checkpoint...")
    geo_sd, info = extract_geometry_from_ckpt(args.ckpt, args.device)
    
    # Step 2: Extract mesh
    print("\n[2/4] Extracting mesh via marching cubes...")
    verts, faces = extract_mesh_from_density(
        geo_sd, info,
        resolution=args.resolution,
        threshold=args.threshold,
        bbox_size=args.bbox,
        device=args.device
    )
    
    # Step 3: Export
    print("\n[3/4] Exporting mesh...")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    export_glb_pcl(verts, faces, args.out)
    
    print("\n[4/4] Done!")


if __name__ == '__main__':
    main()
