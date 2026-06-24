#!/usr/bin/env python3
"""
将真实重建的 Object A (botom) 3DGS 模型插入 Mip-NeRF 360 Garden 场景
- 加载 Object A 的 model.ply (2637 gaussians, RGB [0,255])
- 加载 Garden 的 final_model.ply (20000 gaussians)
- 对 Object A 做 normalize + 定位 + 缩放，放置在花园地面上
- 两遍渲染：先渲染花园，再渲染物体，合成最终画面
- 生成飞越视频
"""

import os, sys, math, struct
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from plyfile import PlyData, PlyElement
import cv2

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

# ── Paths ───────────────────────────────────────────────────
# Try different filtered versions:
# filtered_density_p90.ply: 264 gaussians, extent 1.9x2.1x1.9 (tightest cup cluster)
# filtered_density_dist.ply: 791 gaussians, extent 4.9x5.2x8.8 (cup + nearby desk)
# filtered_medium.ply: 1055 gaussians, extent 15.6x6.4x10.9
FILTER_VERSION = "fg_clean"  # trained from scratch on foreground SfM points
OBJ_A_PLY  = BASE / f"object_a_recon_v2/3dgs_foreground_clean/model.ply"
GARDEN_PLY = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"   # 20000 gaussians

MERGED_PLY = OUT / f"merged_{FILTER_VERSION}.ply"
FRAMES_DIR = OUT / f"frames_{FILTER_VERSION}"
VIDEO_OUT  = OUT / f"roaming_{FILTER_VERSION}.mp4"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

# ── Render params ───────────────────────────────────────────
W, H = 1280, 720
FPS = 24
DURATION = 12   # 12 seconds
NF = FPS * DURATION
DEVICE = torch.device("cuda:1")
BG_COLOR = np.array([0.55, 0.52, 0.38], np.float32)  # warm beige

# ── Object A placement in garden ───────────────────────────
# Garden ground ~Z=-2.1, center around [0, 1.8, 1.6]
OBJ_POS = np.array([0.0, -1.0, -2.1], np.float32)  # x, y, z in garden coords
OBJ_SCALE_FACTOR = 3.0  # scale factor (larger = bigger object in scene)

# Camera flythrough: orbit around a lookat point
LOOKAT = np.array([0.0, 0.0, -2.0], np.float32)  # look at the object area

# ── COLMAP readers (for garden camera info) ────────────────
def read_next_bytes(fid, n, fmt):
    return np.array(struct.unpack('<' + fmt, fid.read(n)))

def read_garden_cameras():
    """Read garden cameras to understand scene bounds."""
    im_path = str(BASE / "360_v2/garden/sparse/0/images.bin")
    cam_path = str(BASE / "360_v2/garden/sparse/0/cameras.bin")
    
    cameras = {}
    with open(cam_path, 'rb') as f:
        n = read_next_bytes(f, 8, 'Q')[0]
        for _ in range(n):
            cid = int(read_next_bytes(f, 4, 'I')[0])
            model = int(read_next_bytes(f, 4, 'I')[0])
            w = int(read_next_bytes(f, 8, 'Q')[0])
            h = int(read_next_bytes(f, 8, 'Q')[0])
            nparams = {0:3, 1:4, 2:4, 3:5, 4:8, 5:8, 6:12, 7:5, 8:4, 9:5, 10:12}.get(model, 4)
            params = read_next_bytes(f, nparams*8, 'd'*nparams)
            cameras[cid] = dict(w=w, h=h, params=params, model=model)
    
    return cameras


def qvec2rotmat(q):
    return np.array([
        [1-2*q[2]**2-2*q[3]**2, 2*q[1]*q[2]-2*q[0]*q[3], 2*q[3]*q[1]+2*q[0]*q[2]],
        [2*q[1]*q[2]+2*q[0]*q[3], 1-2*q[1]**2-2*q[3]**2, 2*q[2]*q[3]-2*q[0]*q[1]],
        [2*q[3]*q[1]-2*q[0]*q[2], 2*q[2]*q[3]+2*q[0]*q[1], 1-2*q[1]**2-2*q[2]**2]
    ])


# ── Load Object A ──────────────────────────────────────────
def load_object_a():
    """Load Object A (botom) 3DGS model."""
    ply = PlyData.read(str(OBJ_A_PLY))
    v = ply['vertex']
    
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    rgb = np.stack([v['red'], v['green'], v['blue']], -1).astype(np.float32) / 255.0  # [0,255] → [0,1]
    op = np.array(v['opacity'].copy(), np.float32)
    sc = np.stack([v[f'scale_{i}'] for i in range(3)], -1).astype(np.float32)
    ro = np.stack([v[f'rot_{i}'] for i in range(4)], -1).astype(np.float32)
    
    # Normalize rots
    ro = ro / np.linalg.norm(ro, axis=-1, keepdims=True)
    
    n = len(xyz)
    print(f"  Object A: {n} gaussians")
    print(f"    XYZ: [{xyz[:,0].min():.2f},{xyz[:,0].max():.2f}] x "
          f"[{xyz[:,1].min():.2f},{xyz[:,1].max():.2f}] x "
          f"[{xyz[:,2].min():.2f},{xyz[:,2].max():.2f}]")
    print(f"    Center: {xyz.mean(0)}")
    print(f"    RGB: [{rgb.min():.3f}, {rgb.max():.3f}], mean={rgb.mean():.3f}")
    print(f"    Opacity: [{op.min():.4f}, {op.max():.4f}], mean={op.mean():.4f}")
    print(f"    Scales: mean={sc.mean():.4f}, max={sc.max():.4f}")
    
    # Boost opacity for better visibility
    op = np.clip(op * 3.0, 0, 1)
    print(f"    Opacity boosted: mean={op.mean():.4f}")
    
    # Stronger brightness boost for dark model
    rgb = np.clip(rgb * 2.5, 0, 1)
    print(f"    RGB boosted: mean={rgb.mean():.3f}")
    
    return xyz, rgb, op, sc, ro


def normalize_object(xyz, rgb, op, sc, ro, target_pos, target_scale):
    """Center object at origin, scale, then translate to target position."""
    # Center at origin
    center = xyz.mean(axis=0)
    xyz_c = xyz - center
    
    # Compute current size and scale
    current_size = max(xyz_c.max(axis=0) - xyz_c.min(axis=0))
    if current_size < 1e-6:
        current_size = 1.0
    
    scale_factor = target_scale / current_size
    xyz_s = xyz_c * scale_factor
    
    # Move to target position
    xyz_f = xyz_s + target_pos[None]
    sc_f = sc * scale_factor
    
    print(f"    Object normalized: size {current_size:.2f} → {target_scale:.2f}")
    print(f"    Positioned at: {target_pos}")
    print(f"    Final XYZ: [{xyz_f[:,0].min():.2f},{xyz_f[:,0].max():.2f}] x "
          f"[{xyz_f[:,1].min():.2f},{xyz_f[:,1].max():.2f}] x "
          f"[{xyz_f[:,2].min():.2f},{xyz_f[:,2].max():.2f}]")
    
    return xyz_f, rgb, op, sc_f, ro


# ── Load Garden ────────────────────────────────────────────
def load_garden():
    """Load Mip-NeRF 360 Garden 3DGS model."""
    ply = PlyData.read(str(GARDEN_PLY))
    v = ply['vertex']
    
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    
    # Garden RGB is already [0,1] or [0,255]? Check
    r_raw = np.array(v['red'], np.float32)
    g_raw = np.array(v['green'], np.float32)
    b_raw = np.array(v['blue'], np.float32)
    
    # Detect if RGB is [0,255] or [0,1]
    if r_raw.max() > 1.0:
        print("  Garden RGB detected as [0,255], normalizing...")
        r = r_raw / 255.0
        g = g_raw / 255.0
        b = b_raw / 255.0
    else:
        r = r_raw
        g = g_raw
        b = b_raw
    
    # Brighten garden (tends to be dark in renders)
    r = np.clip(r * 1.6, 0, 1)
    g = np.clip(g * 1.9, 0, 1)
    b = np.clip(b * 1.4, 0, 1)
    
    fdc = np.stack([r, g, b], -1).astype(np.float32)
    
    op = np.array(v['opacity'].copy(), np.float32)
    # Boost garden opacity for better rendering
    op = np.clip(op * 4.5, 0, 1)
    
    sc = np.stack([v[f'scale_{i}'] for i in range(3)], -1).astype(np.float32)
    ro = np.stack([v[f'rot_{i}'] for i in range(4)], -1).astype(np.float32)
    ro = ro / np.linalg.norm(ro, axis=-1, keepdims=True)
    
    # Filter extreme scales
    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.0003)
    
    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians kept")
    print(f"    XYZ: [{xyz[keep,0].min():.1f},{xyz[keep,0].max():.1f}] x "
          f"[{xyz[keep,1].min():.1f},{xyz[keep,1].max():.1f}] x "
          f"[{xyz[keep,2].min():.1f},{xyz[keep,2].max():.1f}]")
    print(f"    RGB: mean=({r[keep].mean():.3f},{g[keep].mean():.3f},{b[keep].mean():.3f})")
    print(f"    Opacity: mean={op[keep].mean():.4f}")
    
    return xyz[keep], fdc[keep], op[keep], sc[keep], ro[keep]


# ── Merge and save PLY ─────────────────────────────────────
def save_merged_ply(path, parts):
    """parts: list of (xyz, fdc, op, sc, ro) tuples."""
    ax = np.concatenate([p[0] for p in parts], 0)
    af = np.concatenate([p[1] for p in parts], 0)
    ao = np.concatenate([p[2] for p in parts], 0)
    as_ = np.concatenate([p[3] for p in parts], 0)
    ar = np.concatenate([p[4] for p in parts], 0)
    
    dt = np.empty(len(ax), [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
    ])
    dt['x'] = ax[:, 0]; dt['y'] = ax[:, 1]; dt['z'] = ax[:, 2]
    dt['f_dc_0'] = af[:, 0]; dt['f_dc_1'] = af[:, 1]; dt['f_dc_2'] = af[:, 2]
    dt['opacity'] = ao
    dt['scale_0'] = as_[:, 0]; dt['scale_1'] = as_[:, 1]; dt['scale_2'] = as_[:, 2]
    dt['rot_0'] = ar[:, 0]; dt['rot_1'] = ar[:, 1]; dt['rot_2'] = ar[:, 2]; dt['rot_3'] = ar[:, 3]
    
    PlyData([PlyElement.describe(dt, 'vertex')]).write(str(path))
    print(f"  Merged PLY saved: {path} ({len(ax)} gaussians)")


def look_at(camera_pos, look_at_point):
    """Compute world-to-camera matrix."""
    forward = look_at_point - camera_pos
    forward = forward / np.linalg.norm(forward)
    
    # right = cross(world_up, forward)
    right = np.cross(np.array([0, 0, 1]), forward)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        right = np.array([1, 0, 0])
    else:
        right = right / right_norm
    
    up = np.cross(forward, right)
    
    w2c = np.eye(4, dtype=np.float32)
    w2c[0, :3] = right
    w2c[1, :3] = up
    w2c[2, :3] = forward
    w2c[0, 3] = -np.dot(right, camera_pos)
    w2c[1, 3] = -np.dot(up, camera_pos)
    w2c[2, 3] = -np.dot(forward, camera_pos)
    
    return w2c


# ── Merge ──────────────────────────────────────────────────
def merge():
    print("=" * 60)
    print("Stage 1: Merge Object A into Garden")
    print("=" * 60)
    
    # Load assets
    print("\n[1] Loading Object A...")
    obj_xyz, obj_rgb, obj_op, obj_sc, obj_ro = load_object_a()
    
    print("\n[2] Loading Garden...")
    gar_xyz, gar_rgb, gar_op, gar_sc, gar_ro = load_garden()
    
    # Normalize and position Object A
    print("\n[3] Positioning Object A in garden...")
    obj_xyz, obj_rgb, obj_op, obj_sc, obj_ro = normalize_object(
        obj_xyz, obj_rgb, obj_op, obj_sc, obj_ro,
        target_pos=OBJ_POS,
        target_scale=OBJ_SCALE_FACTOR
    )
    
    # Save merged PLY
    print("\n[4] Saving merged PLY...")
    parts = [
        (gar_xyz, gar_rgb, gar_op, gar_sc, gar_ro),  # garden
        (obj_xyz, obj_rgb, obj_op, obj_sc, obj_ro),  # object A
    ]
    save_merged_ply(MERGED_PLY, parts)
    
    total = len(gar_xyz) + len(obj_xyz)
    print(f"\n  Total gaussians: {total} (Garden: {len(gar_xyz)}, Object A: {len(obj_xyz)})")
    
    return obj_xyz  # for mask computation


# ── Render ─────────────────────────────────────────────────
def render():
    print("\n" + "=" * 60)
    print("Stage 2: Render Flythrough Video")
    print("=" * 60)
    
    from gsplat.rendering import rasterization
    
    # Load merged PLY
    ply = PlyData.read(str(MERGED_PLY))
    v = ply['vertex']
    
    means = torch.tensor(np.stack([v['x'], v['y'], v['z']], -1), dtype=torch.float32, device=DEVICE)
    fdc = torch.tensor(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1), dtype=torch.float32, device=DEVICE)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEVICE)
    sc = torch.tensor(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1), dtype=torch.float32, device=DEVICE)
    qu = torch.tensor(np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1), dtype=torch.float32, device=DEVICE)
    qu = F.normalize(qu, dim=-1)
    
    # Split into garden and object by proximity to OBJ_POS
    xyz_np = means.cpu().numpy()
    dist_to_obj = np.linalg.norm(xyz_np - OBJ_POS[None], axis=-1)
    
    # Object A is within 3 units of placement position
    obj_mask_np = dist_to_obj < 3.0
    garden_mask_np = ~obj_mask_np
    
    garden_idx = torch.tensor(garden_mask_np, device=DEVICE)
    obj_idx = torch.tensor(obj_mask_np, device=DEVICE)
    
    n_garden = garden_idx.sum().item()
    n_obj = obj_idx.sum().item()
    print(f"  Split: Garden {n_garden} gaussians, Object A {n_obj} gaussians")
    
    # Camera intrinsics
    fov = 55.0
    focal = 0.5 * H / math.tan(math.radians(fov) / 2)
    K = torch.tensor([
        [focal, 0, W / 2],
        [0, focal, H / 2],
        [0, 0, 1]
    ], dtype=torch.float32, device=DEVICE)
    
    bg_tensor = torch.tensor(BG_COLOR, dtype=torch.float32, device=DEVICE)
    
    print(f"\n  Rendering {NF} frames ({FPS} fps, {DURATION}s)...")
    
    for i in range(NF):
        t = i / NF
        
        # Camera orbit around object
        angle = 2 * math.pi * t * 1.3
        radius = 4.5 + 1.5 * math.sin(math.pi * t)
        height = 4.0 + 1.5 * math.sin(2 * math.pi * t * 0.3)
        
        cx = LOOKAT[0] + radius * math.cos(angle)
        cy = LOOKAT[1] + 1.5 + radius * math.sin(angle) * 0.4
        cz = LOOKAT[2] + height
        
        cam_pos = np.array([cx, cy, cz], dtype=np.float32)
        w2c = look_at(cam_pos, LOOKAT)
        w2c_t = torch.tensor(w2c, dtype=torch.float32, device=DEVICE)
        
        with torch.no_grad():
            # Pass 1: Render garden
            if n_garden > 0:
                rc_g, al_g, _ = rasterization(
                    means=means[garden_idx],
                    quats=qu[garden_idx],
                    scales=sc[garden_idx],
                    opacities=op[garden_idx],
                    colors=fdc[garden_idx].clamp(0, 5),
                    viewmats=w2c_t[None],
                    Ks=K[None],
                    width=W, height=H,
                    packed=False,
                    sh_degree=None,
                )
                garden_img = rc_g[0].cpu().numpy()           # [H, W, 3]
                garden_alpha = al_g[0, ..., 0].cpu().numpy()  # [H, W]
            else:
                garden_img = np.zeros((H, W, 3), np.float32)
                garden_alpha = np.zeros((H, W), np.float32)
            
            # Pass 2: Render Object A
            if n_obj > 0:
                rc_o, al_o, _ = rasterization(
                    means=means[obj_idx],
                    quats=qu[obj_idx],
                    scales=sc[obj_idx],
                    opacities=op[obj_idx],
                    colors=fdc[obj_idx].clamp(0, 5),
                    viewmats=w2c_t[None],
                    Ks=K[None],
                    width=W, height=H,
                    packed=False,
                    sh_degree=None,
                )
                obj_img = rc_o[0].cpu().numpy()              # [H, W, 3]
                obj_alpha = al_o[0, ..., 0].cpu().numpy()     # [H, W]
            else:
                obj_img = np.zeros((H, W, 3), np.float32)
                obj_alpha = np.zeros((H, W), np.float32)
        
        # Composite: background → garden → object
        # Step 1: garden over background
        bg_layer = BG_COLOR * (1 - garden_alpha[..., None])
        garden_over_bg = garden_img + bg_layer
        
        # Step 2: object over garden
        composite = obj_img + garden_over_bg * (1 - obj_alpha[..., None])
        
        # Post-processing
        composite = np.clip(composite, 0, 1)
        composite = np.power(composite, 0.75)  # gamma
        composite = np.clip(composite * 1.06, 0, 1)
        
        # Convert to BGR uint8 for cv2 (need copy for contiguous memory)
        img = (composite * 255).astype(np.uint8)[:, :, ::-1].copy()  # RGB → BGR
        
        # Draw HUD
        draw_hud(img, i, NF, cam_pos, n_obj > 0 and obj_alpha.max() > 0.01)
        
        cv2.imwrite(str(FRAMES_DIR / f"frame_{i:04d}.png"), img)
        
        if i % 60 == 0 or i == NF - 1:
            obj_vis = obj_alpha.max() > 0.01
            print(f"  {i+1}/{NF} | angle={math.degrees(angle)%360:.0f}° | "
                  f"garden_α={garden_alpha.mean():.4f} | obj_vis={obj_vis} "
                  f"obj_α={obj_alpha.mean():.4f} obj_max={obj_alpha.max():.4f}")
    
    # ── Encode video ──
    print(f"\n  Encoding video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(VIDEO_OUT), fourcc, FPS, (W, H))
    
    for i in range(NF):
        frame = cv2.imread(str(FRAMES_DIR / f"frame_{i:04d}.png"))
        if frame is not None:
            writer.write(frame)
    writer.release()
    
    size_mb = VIDEO_OUT.stat().st_size / (1024 * 1024) if VIDEO_OUT.exists() else 0
    print(f"\n  ✅ Video saved: {VIDEO_OUT} ({size_mb:.1f} MB)")
    print(f"     {NF} frames, {FPS} fps, {W}x{H}")
    
    # Quick validation
    cap = cv2.VideoCapture(str(VIDEO_OUT))
    ret, frame = cap.read()
    if ret:
        print(f"     Frame check: mean={frame.mean():.1f}, max={frame.max()}")
    cap.release()


def draw_hud(img, frame_idx, total_frames, cam_pos, obj_visible):
    """Draw overlay text and progress bar."""
    # Title bar
    cv2.rectangle(img, (0, 0), (W, 38), (30, 30, 30), -1)
    
    title = "3DGS Object Insertion — Real Object A in Mip-NeRF 360 Garden"
    cv2.putText(img, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Progress bar
    bar_x, bar_y = W - 180, 10
    bar_w, bar_h = 160, 6
    t = frame_idx / total_frames
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + int(bar_w * t), bar_y + bar_h), 
                 (80, 200, 80), -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)
    
    # Frame counter
    cv2.putText(img, f"{frame_idx+1}/{total_frames}", (W - 180, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 200, 200), 1, cv2.LINE_AA)
    
    # Bottom bar
    cv2.rectangle(img, (0, H - 25), (W, H), (20, 20, 20), -1)
    
    status_color = (80, 220, 80) if obj_visible else (200, 120, 80)
    status_text = "Object A: VISIBLE" if obj_visible else "Object A: hidden/behind"
    
    cv2.putText(img, f"Object A (Real 3DGS) | Cam: ({cam_pos[0]:.1f},{cam_pos[1]:.1f},{cam_pos[2]:.1f})",
                (10, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.30, status_color, 1, cv2.LINE_AA)


# ── Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Object A → Garden Scene Insertion Pipeline")
    print("=" * 60)
    
    # Stage 1: Merge
    merge()
    
    # Stage 2: Render
    render()
    
    print("\n✅ Done!")
