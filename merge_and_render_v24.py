#!/usr/bin/env python3
"""
v24: 距离法分离 + 大幅提高Garden opacity(×4.5) + 添加背景底色
- 距离法: 距物体中心<1.5→object, else→garden（解决v23 16%花园错分）
- Garden: opacity×4.5 (median 0.085→0.38), 颜色适度提亮
- Objects: 直接RGB, 高opacity
- 底色层: 浅灰白底(dc8c5c)让半透明花园有基底可见
- 后处理: gamma 0.75 + 1.06 boost
"""
import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output_v2/final_model.ply"
MERGED_PLY = OUT / "merged_v24.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v24.mp4"
FRAMES_DIR = OUT / "frames_v24"

W, H = 1280, 720
NF = 24 * 12

OBJ_CENTER = np.array([0.0, -2.0, -0.5], np.float32)
APPLE_C = OBJ_CENTER + [-2.5, 0, 0]
DONUT_C = OBJ_CENTER + [2.5, 0, 0]
CUP_C = OBJ_CENTER

def apple(n=2500):
    phi, theta = np.random.uniform(0, np.pi, n), np.random.uniform(0, 2*np.pi, n)
    r = 0.7
    xyz = np.stack([r*np.sin(phi)*np.cos(theta), r*np.sin(phi)*np.sin(theta), r*np.cos(phi)*0.85], -1).astype(np.float32)
    fdc = np.stack([np.random.uniform(0.82, 0.98, n), np.random.uniform(0.02, 0.14, n), np.random.uniform(0.01, 0.09, n)], -1)
    op = np.random.uniform(0.72, 0.90, n).astype(np.float32)
    sc = np.random.uniform(0.06, 0.12, (n,3)).astype(np.float32)
    return xyz, fdc, op, sc, np.tile([1.,0,0,0], (n,1))

def donut(n=3500):
    phi, theta = np.random.uniform(0, 2*np.pi, n), np.random.uniform(0, 2*np.pi, n)
    R, r = 0.8, 0.25; tr=(R-r)/2; rr=(R+r)/2
    xyz = np.stack([(rr+tr*np.cos(phi))*np.cos(theta), (rr+tr*np.cos(phi))*np.sin(theta), tr*np.sin(phi)], -1).astype(np.float32)
    fdc = np.stack([np.random.uniform(0.68, 0.90, n), np.random.uniform(0.38, 0.58, n), np.random.uniform(0.08, 0.20, n)], -1)
    top = xyz[:,2] > tr*0.3; fdc[top,0] = np.clip(fdc[top,0]+0.10, 0, 1)
    op = np.random.uniform(0.72, 0.90, n).astype(np.float32)
    sc = np.random.uniform(0.05, 0.10, (n,3)).astype(np.float32)
    return xyz, fdc, op, sc, np.tile([1.,0,0,0], (n,1))

def cup(n=3000):
    h, r = 1.0, 0.4
    nb, nbo, nt = int(n*0.55), int(n*0.12), int(n*0.12); nh = n-nb-nbo-nt
    th, bz = np.random.uniform(0, 2*np.pi, nb), np.random.uniform(0, h, nb)
    srf = np.random.choice([1,0], nb, p=[0.7,0.3]).astype(bool)
    rr_ = np.where(srf, r, np.random.uniform(0, r*0.7, nb))
    bx, by = rr_*np.cos(th), rr_*np.sin(th)
    thb, rb_ = np.random.uniform(0, 2*np.pi, nbo), np.random.uniform(0, r*0.9, nbo)
    bbx, bby, bbz = rb_*np.cos(thb), rb_*np.sin(thb), np.zeros(nbo)
    tht, rt_ = np.random.uniform(0, 2*np.pi, nt), np.random.uniform(r*0.9, r*1.02, nt)
    rmx, rmy, rmz = rt_*np.cos(tht), rt_*np.sin(tht), np.full(nt, h)
    thh = np.random.uniform(-np.pi/2, np.pi/2, nh)
    hx, hy, hz = r*1.4*np.cos(thh)+r*0.9, np.zeros(nh), np.random.uniform(h*0.3, h*0.7, nh)
    xyz = np.stack([np.concatenate([bx,bbx,rmx,hx]), np.concatenate([by,bby,rmy,hy]), np.concatenate([bz,bbz,rmz,hz])], -1).astype(np.float32)
    xyz -= xyz.mean(0)
    fdc = np.stack([np.random.uniform(0.78, 0.95, n), np.random.uniform(0.75, 0.92, n), np.random.uniform(0.72, 0.90, n)], -1)
    op = np.random.uniform(0.68, 0.85, n).astype(np.float32)
    sc = np.random.uniform(0.04, 0.08, (n,3)).astype(np.float32)
    return xyz, fdc, op, sc, np.tile([1.,0,0,0], (n,1))

def load_garden():
    """
    新花园模型: uint8 RGB → float, 提亮 + 大幅提高opacity
    opacity×4.5: median从0.085→0.38, mean从0.211→0.95
    75%的高斯球原本opacity<0.1, 现在会大幅增强可见性
    """
    ply = PlyData.read(str(GARDEN_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)

    r = np.array(v['red'], np.float32) / 255.0
    g = np.array(v['green'], np.float32) / 255.0
    b = np.array(v['blue'], np.float32) / 255.0

    # 适度提亮 (opacity×4.5后不需要太高亮度)
    BRIGHT_R, BRIGHT_G, BRIGHT_B = 1.6, 1.9, 1.4
    fdc_r = np.clip(r * BRIGHT_R, 0, 1)
    fdc_g = np.clip(g * BRIGHT_G, 0, 1)
    fdc_b = np.clip(b * BRIGHT_B, 0, 1)
    fdc = np.stack([fdc_r, fdc_g, fdc_b], -1).astype(np.float32)

    # 大幅提高opacity
    OP_MULT = 4.5
    op = np.clip(op_raw * OP_MULT, 0, 1)

    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.0003)

    print(f"  Garden (v2 model): {keep.sum()}/{len(xyz)} kept, {len(xyz)} total")
    print(f"  Original RGB: R[{r[keep].min():.2f},{r[keep].max():.2f}] mean={r[keep].mean():.3f} "
          f"G[{g[keep].min():.2f},{g[keep].max():.2f}] mean={g[keep].mean():.3f} "
          f"B[{b[keep].min():.2f},{b[keep].max():.2f}] mean={b[keep].mean():.3f}")
    print(f"  Brightened:   R mean={fdc_r[keep].mean():.3f} G mean={fdc_g[keep].mean():.3f} B mean={fdc_b[keep].mean():.3f}")
    print(f"  Opacity: raw mean={op_raw[keep].mean():.3f} median={np.median(op_raw[keep]):.4f} → "
          f"×{OP_MULT} → mean={op[keep].mean():.3f} median={np.median(op[keep]):.4f}")
    return xyz[keep], fdc[keep], op[keep], sc[keep], ro[keep]

def save_ply(path, parts):
    ax = np.concatenate([p[0] for p in parts], 0)
    af = np.concatenate([p[1] for p in parts], 0)
    ao = np.concatenate([p[2] for p in parts], 0)
    as_ = np.concatenate([p[3] for p in parts], 0)
    ar = np.concatenate([p[4] for p in parts], 0)
    dt = np.empty(len(ax), [('x','f4'),('y','f4'),('z','f4'),('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),
        ('opacity','f4'),('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4')])
    dt['x']=ax[:,0]; dt['y']=ax[:,1]; dt['z']=ax[:,2]
    dt['f_dc_0']=af[:,0]; dt['f_dc_1']=af[:,1]; dt['f_dc_2']=af[:,2]
    dt['opacity']=ao; dt['scale_0']=as_[:,0]; dt['scale_1']=as_[:,1]; dt['scale_2']=as_[:,2]
    dt['rot_0']=ar[:,0]; dt['rot_1']=ar[:,1]; dt['rot_2']=ar[:,2]; dt['rot_3']=ar[:,3]
    PlyData([PlyElement.describe(dt,'vertex')]).write(str(path))

def merge():
    print("="*60)
    print("v24: 距离法分离 + opacity×4.5 + 背景底色")
    print("="*60)
    parts = [load_garden()]
    a = apple(); a[0][:] += APPLE_C; parts.append(a)
    d = donut(); d[0][:] += DONUT_C; parts.append(d)
    c = cup();   c[0][:] += CUP_C; parts.append(c)
    save_ply(MERGED_PLY, parts)

def look_at(cam, look):
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    r = np.cross([0,0,1], fwd); r /= np.linalg.norm(r)+1e-8
    u = np.cross(fwd, r)
    m = np.eye(4); m[0,:3]=r; m[1,:3]=u; m[2,:3]=fwd
    m[0,3]=-np.dot(r,cam); m[1,3]=-np.dot(u,cam); m[2,3]=-np.dot(fwd,cam)
    return m

def render():
    print("\n"+"="*60)
    print("Rendering v24 (distance separation + high opacity + bg color)")
    print("="*60)
    import torch; from gsplat.rendering import rasterization
    DEV = torch.device("cuda:0")

    ply = PlyData.read(str(MERGED_PLY)); v = ply['vertex']
    means = torch.tensor(np.stack([v['x'],v['y'],v['z']],-1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']],-1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'],v['scale_1'],v['scale_2']],-1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']],-1), dtype=torch.float32, device=DEV)

    # 距离法分离: 距物体中心 < 1.5 → object
    xyz_cpu = means.cpu().numpy()
    ac, dc, cc = APPLE_C[None], DONUT_C[None], CUP_C[None]
    d_apple = np.linalg.norm(xyz_cpu - ac, axis=-1)
    d_donut = np.linalg.norm(xyz_cpu - dc, axis=-1)
    d_cup = np.linalg.norm(xyz_cpu - cc, axis=-1)
    min_d = np.minimum(np.minimum(d_apple, d_donut), d_cup)
    obj_mask_np = min_d < 1.5
    garden_mask_np = ~obj_mask_np

    garden_idx = torch.tensor(garden_mask_np, device=DEV)
    obj_idx = torch.tensor(obj_mask_np, device=DEV)

    print(f"  Garden: {garden_idx.sum().item()} gaussians, op mean={op[garden_idx].mean():.3f}")
    print(f"  Objects: {obj_idx.sum().item()} gaussians, op mean={op[obj_idx].mean():.3f}")

    fov = 55.0; focal = 0.5*H/math.tan(math.radians(fov)/2)
    K = torch.tensor([[focal,0,W/2],[0,focal,H/2],[0,0,1]], dtype=torch.float32, device=DEV)

    # 浅灰绿底色 (暖色调泥土色)
    BG_COLOR = np.array([0.55, 0.52, 0.38], np.float32)

    LOOKAT = OBJ_CENTER
    FRAMES_DIR.mkdir(exist_ok=True)

    for i in range(NF):
        t = i / NF
        angle = 2*math.pi*t*1.3
        radius = 3.5 + 1.5*math.sin(math.pi*t)
        height = 2.5 + 2.0*math.sin(2*math.pi*t*0.3)

        cx = LOOKAT[0] + radius*math.cos(angle)
        cy = LOOKAT[1] + radius*math.sin(angle)*0.35
        cz = LOOKAT[2] + height

        cam = np.array([cx, cy, cz], np.float32)
        vm = look_at(cam, LOOKAT)
        vm_t = torch.tensor(vm, dtype=torch.float32, device=DEV)

        # Pass 1: Garden only
        rc_g, al_g, _ = rasterization(
            means=means[garden_idx], quats=qu[garden_idx],
            scales=sc[garden_idx], opacities=op[garden_idx],
            colors=fdc[garden_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        garden_img = rc_g[0].cpu().numpy()
        garden_mask = al_g[0, ..., 0].cpu().numpy()

        # Pass 2: Objects only
        rc_o, al_o, _ = rasterization(
            means=means[obj_idx], quats=qu[obj_idx],
            scales=sc[obj_idx], opacities=op[obj_idx],
            colors=fdc[obj_idx].clamp(0, 5),
            viewmats=vm_t[None], Ks=K[None],
            width=W, height=H, packed=False, sh_degree=None)
        obj_img = rc_o[0].cpu().numpy()
        obj_mask = al_o[0, ..., 0].cpu().numpy()

        # 合成: 底色 → 花园 → 物体
        # 底色层: 被花园alpha遮蔽
        bg_layer = BG_COLOR * (1 - garden_mask[..., None])
        garden_over_bg = garden_img + bg_layer

        # 物体叠加在花园之上
        composite = obj_img + garden_over_bg * (1 - obj_mask[..., None])

        # 后处理
        composite = np.clip(composite, 0, 1)
        composite = np.power(composite, 0.75)       # gamma提亮
        composite = np.clip(composite * 1.06, 0, 1)  # 全局微调

        img = (composite*255).astype(np.uint8)[:,:,::-1]
        import cv2; cv2.imwrite(str(FRAMES_DIR/f"frame_{i:04d}.png"), img)

        if i%24==0:
            elev = math.degrees(math.atan2(cz-LOOKAT[2], math.sqrt((cx-LOOKAT[0])**2+(cy-LOOKAT[1])**2)))
            print(f"  {i+1}/{NF} θ={math.degrees(angle)%360:.0f}° elev={elev:.0f}° "
                  f"garden_α={al_g[0].mean():.3f} obj_α={al_o[0].mean():.3f} "
                  f"garden_rgb={garden_img.mean():.3f} obj_rgb={obj_img.mean():.3f}")

    import cv2
    w = cv2.VideoWriter(str(VIDEO_OUT), cv2.VideoWriter_fourcc(*'mp4v'), 24, (W,H))
    for i in range(NF):
        f = cv2.imread(str(FRAMES_DIR/f"frame_{i:04d}.png"))
        if f is not None: w.write(f)
    w.release()
    print(f"\n  Video: {VIDEO_OUT} ({VIDEO_OUT.stat().st_size/1024/1024:.1f} MB)")

if __name__ == "__main__":
    merge(); render(); print("\nDone!")
