#!/usr/bin/env python3
"""
多策略空间过滤：从 Object A 3DGS 模型中提取杯子，去除背景高斯。

策略:
1. 密度过滤 - 杯子区域高斯密集，背景稀疏
2. 距离过滤 - 基于不透明度加权中心的距离
3. 尺度过滤 - 背景高斯往往尺度更大
4. Y轴过滤 - 杯子在桌面上方，地面/桌面以下的是背景
5. 组合评分 - 综合以上指标的加权得分
"""
import numpy as np
from plyfile import PlyData, PlyElement
from sklearn.neighbors import NearestNeighbors
from pathlib import Path
import os

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
SRC = BASE / "object_a_recon_v2/3dgs_output/model.ply"
OUT_DIR = BASE / "object_a_recon_v2/filtered"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("Object A Gaussian Filter — Extract Cup Only")
print("=" * 60)

# Load model
ply = PlyData.read(str(SRC))
v = ply['vertex']
xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
rgb = np.stack([v['red'], v['green'], v['blue']], -1).astype(np.float32) / 255.0
op = np.array(v['opacity'].copy(), np.float32)
sc = np.stack([v[f'scale_{i}'] for i in range(3)], -1).astype(np.float32)
ro = np.stack([v[f'rot_{i}'] for i in range(4)], -1).astype(np.float32)
ro = ro / np.linalg.norm(ro, axis=-1, keepdims=True)
N = len(xyz)
print(f"\nTotal gaussians: {N}")

# ── 1. Density score ──────────────────────────────────────
print("\n[1] Computing local density...")
nn = NearestNeighbors(radius=2.0)
nn.fit(xyz)
neighbors = nn.radius_neighbors(xyz, radius=2.0, return_distance=False)
density = np.array([len(n) for n in neighbors], dtype=np.float32)
# Normalize to [0,1]
density_score = np.clip(density / density.max(), 0, 1)

print(f"  Density: min={density.min():.0f} max={density.max():.0f} mean={density.mean():.1f}")
print(f"  Percentiles: P50={np.percentile(density,50):.0f} P75={np.percentile(density,75):.0f} P90={np.percentile(density,90):.0f}")

# ── 2. Distance score (from opacity-weighted center) ─────
print("\n[2] Computing distance from op-weighted center...")
w = op / op.sum()
center_w = (xyz * w[:, None]).sum(0)
dists = np.linalg.norm(xyz - center_w, axis=1)
# Inverted: closer = higher score
dist_score = 1.0 - np.clip(dists / np.percentile(dists, 95), 0, 1)

print(f"  Op-weighted center: ({center_w[0]:.2f}, {center_w[1]:.2f}, {center_w[2]:.2f})")
print(f"  Distance: min={dists.min():.2f} max={dists.max():.2f} median={np.median(dists):.2f}")

# ── 3. Scale score ────────────────────────────────────────
print("\n[3] Computing scale score...")
max_scales = np.max(sc, axis=1)
# Inverted: smaller = higher score (cup gaussians should be small/detailed)
scale_score = 1.0 - np.clip(max_scales / np.percentile(max_scales, 90), 0, 1)

print(f"  Max scale: min={max_scales.min():.4f} max={max_scales.max():.2f} median={np.median(max_scales):.4f}")

# ── 4. Y-axis score (cup should be above desk) ────────────
print("\n[4] Computing vertical (Y) score...")
# In COLMAP coordinate system, Y is typically up
# Cup should be in the upper portion relative to the scene
y_vals = xyz[:, 1]
y_center = center_w[1]
# Score = how close to the Y-center of high-density region
y_deviation = np.abs(y_vals - y_center)
y_score = 1.0 - np.clip(y_deviation / np.percentile(y_deviation, 90), 0, 1)

print(f"  Y range: [{y_vals.min():.2f}, {y_vals.max():.2f}]")
print(f"  Op-weighted Y center: {y_center:.2f}")

# ── 5. Opacity score ──────────────────────────────────────
print("\n[5] Computing opacity score...")
op_score = np.clip(op * 2.0, 0, 1)  # Boost opacity contribution

# ── Combined score ────────────────────────────────────────
print("\n[6] Computing combined scores...")
# Weight the strategies (density is most important for object isolation)
weights = {
    'density': 0.35,
    'dist':    0.25,
    'scale':   0.15,
    'y':       0.10,
    'opacity': 0.15,
}

combined = (weights['density'] * density_score + 
            weights['dist'] * dist_score + 
            weights['scale'] * scale_score + 
            weights['y'] * y_score + 
            weights['opacity'] * op_score)

print(f"  Combined score: min={combined.min():.4f} max={combined.max():.4f} mean={combined.mean():.4f}")
print(f"  Percentiles: P50={np.percentile(combined,50):.4f} P75={np.percentile(combined,75):.4f} P90={np.percentile(combined,90):.4f}")

# ── Generate multiple filtered versions ───────────────────
print("\n" + "=" * 60)
print("Generating filtered versions...")
print("=" * 60)

def save_ply(xyz_f, rgb_f, op_f, sc_f, ro_f, name):
    path = OUT_DIR / name
    N = len(xyz_f)
    
    dt = np.empty(N, [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
    ])
    dt['x'] = xyz_f[:,0]; dt['y'] = xyz_f[:,1]; dt['z'] = xyz_f[:,2]
    dt['red'] = (rgb_f[:,0]*255).clip(0,255).astype(np.uint8)
    dt['green'] = (rgb_f[:,1]*255).clip(0,255).astype(np.uint8)
    dt['blue'] = (rgb_f[:,2]*255).clip(0,255).astype(np.uint8)
    dt['opacity'] = op_f
    dt['scale_0'] = sc_f[:,0]; dt['scale_1'] = sc_f[:,1]; dt['scale_2'] = sc_f[:,2]
    dt['rot_0'] = ro_f[:,0]; dt['rot_1'] = ro_f[:,1]; dt['rot_2'] = ro_f[:,2]; dt['rot_3'] = ro_f[:,3]
    
    PlyData([PlyElement.describe(dt, 'vertex')]).write(str(path))
    
    ext = xyz_f.max(0) - xyz_f.min(0)
    print(f"  {name}: {N} gaussians | center=({xyz_f[:,0].mean():.1f},{xyz_f[:,1].mean():.1f},{xyz_f[:,2].mean():.1f}) | extent=({ext[0]:.1f},{ext[1]:.1f},{ext[2]:.1f})")
    return N

# Version 1: Strict - only top 20% combined score
thresh = np.percentile(combined, 80)
mask = combined >= thresh
n1 = save_ply(xyz[mask], rgb[mask], op[mask], sc[mask], ro[mask], "filtered_strict.ply")

# Version 2: Medium - top 40%
thresh = np.percentile(combined, 60)
mask = combined >= thresh
n2 = save_ply(xyz[mask], rgb[mask], op[mask], sc[mask], ro[mask], "filtered_medium.ply")

# Version 3: Loose - top 60%
thresh = np.percentile(combined, 40)
mask = combined >= thresh
n3 = save_ply(xyz[mask], rgb[mask], op[mask], sc[mask], ro[mask], "filtered_loose.ply")

# Version 4: Density only - high density cluster
thresh = np.percentile(density, 90)
mask = density >= thresh
n4 = save_ply(xyz[mask], rgb[mask], op[mask], sc[mask], ro[mask], "filtered_density_p90.ply")

# Version 5: Density + distance
cd = density_score * 0.6 + dist_score * 0.4
thresh = np.percentile(cd, 70)
mask = cd >= thresh
n5 = save_ply(xyz[mask], rgb[mask], op[mask], sc[mask], ro[mask], "filtered_density_dist.ply")

# Version 6: Very strict - top 10%
thresh = np.percentile(combined, 90)
mask = combined >= thresh
n6 = save_ply(xyz[mask], rgb[mask], op[mask], sc[mask], ro[mask], "filtered_very_strict.ply")

# Version 7: Medium-strict (P75)
thresh = np.percentile(combined, 75)
mask = combined >= thresh
n7 = save_ply(xyz[mask], rgb[mask], op[mask], sc[mask], ro[mask], "filtered_p75.ply")

print(f"\n  ✓ All versions saved to {OUT_DIR}/")
print(f"  Filter counts: strict={n1}, med={n2}, loose={n3}, density_p90={n4}, density_dist={n5}, very_strict={n6}, p75={n7}")
print(f"  Original: {N}")
