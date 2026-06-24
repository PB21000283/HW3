#!/usr/bin/env python3
"""
v10: 超大物体(1-2m) + 高饱和色 + 最高opacity + 浅景深(靠近物体)
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
MERGED_PLY = OUT / "merged_v10.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v10.mp4"
FRAMES_DIR = OUT / "frames_v10"

W, H = 1280, 720
FPS = 24
NF = 12 * FPS
TEMP = 2.5  # sigmoid temperature

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

# ============================================================
# 超大物体 (1-2米直径)
# ============================================================

def make_big_apple(n=3000):
    """大红色球体 ~1.5m 直径"""
    phi = np.random.uniform(0, np.pi, n); theta = np.random.uniform(0, 2*np.pi, n)
    r = 0.8  # 0.8m radius = 1.6m diameter
    xyz = np.stack([r*np.sin(phi)*np.cos(theta), r*np.sin(phi)*np.sin(theta), r*np.cos(phi)*0.85], -1).astype(np.float32)
    # 非常饱和的红色
    fdc = np.stack([np.random.uniform(0.9, 1.0, n), np.random.uniform(0.0, 0.1, n), np.random.uniform(0.0, 0.05, n)], -1)
    op = np.full(n, 1.0, np.float32)  # 最高opacity
    sc = np.full((n,3), 0.08, np.float32)  # 较大gaussian scale
    ro = np.tile([1,0,0,0], (n,1)).astype(np.float32)
    return xyz, fdc, op, sc, ro

def make_big_donut(n=4000):
    """大金色甜甜圈 ~2m 直径"""
    phi = np.random.uniform(0, 2*np.pi, n); theta = np.random.uniform(0, 2*np.pi, n)
    or_=1.0; ir=0.35; tr=(or_-ir)/2; rr=(or_+ir)/2
    xyz = np.stack([(rr+tr*np.cos(phi))*np.cos(theta), (rr+tr*np.cos(phi))*np.sin(theta), tr*np.sin(phi)], -1).astype(np.float32)
    fdc = np.stack([np.random.uniform(0.7,0.9,n), np.random.uniform(0.4,0.6,n), np.random.uniform(0.1,0.25,n)], -1)
    top = xyz[:,2] > tr*0.2; fdc[top,0] = np.clip(fdc[top,0]+0.15,0,1)
    return xyz, fdc, np.full(n, 1.0, np.float32), np.full((n,3), 0.06, np.float32), np.tile([1,0,0,0], (n,1))

def make_big_cup(n=3500):
    """大白色杯 ~1.2m 高"""
    h=1.2; r=0.5
    nb, nbo, nt = int(n*0.55), int(n*0.12), int(n*0.12); nh = n-nb-nbo-nt
    th = np.random.uniform(0, 2*np.pi, nb); bz = np.random.uniform(0, h, nb)
    srf = np.random.choice([1,0], nb, p=[0.7,0.3]).astype(bool)
    rr_ = np.where(srf, r, np.random.uniform(0, r*0.7, nb))
    bx, by = rr_*np.cos(th), rr_*np.sin(th)
    thb = np.random.uniform(0, 2*np.pi, nbo); rb_ = np.random.uniform(0, r*0.9, nbo)
    bbx, bby, bbz = rb_*np.cos(thb), rb_*np.sin(thb), np.zeros(nbo)
    tht = np.random.uniform(0, 2*np.pi, nt); rt_ = np.random.uniform(r*0.9, r*1.02, nt)
    rmx, rmy, rmz = rt_*np.cos(tht), rt_*np.sin(tht), np.full(nt, h)
    thh = np.random.uniform(-np.pi/2, np.pi/2, nh)
    hx = r*1.4*np.cos(thh)+r*0.9; hy = np.zeros(nh); hz = np.random.uniform(h*0.3, h*0.7, nh)
    xyz = np.stack([np.concatenate([bx,bbx,rmx,hx]), np.concatenate([by,bby,rmy,hy]), np.concatenate([bz,bbz,rmz,hz])], -1).astype(np.float32)
    xyz -= xyz.mean(0)
    fdc = np.stack([np.random.uniform(0.92,1.0,n), np.random.uniform(0.88,0.98,n), np.random.uniform(0.80,0.92,n)], -1)
    return xyz, fdc, np.full(n, 1.0, np.float32), np.full((n,3), 0.05, np.float32), np.tile([1,0,0,0], (n,1))


def load_garden():
    ply = PlyData.read(str(GARDEN_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], -1).astype(np.float32)
    fdc = np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], -1).astype(np.float32)
    op = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], -1).astype(np.float32)
    fdc = sigmoid(fdc * TEMP)
    # 只保留中等尺寸的高斯球（过滤巨大的天空/远景球）
    sn = np.max(sc, axis=-1)  # max scale per dimension
    keep = sn < 500  # 过滤scale>500的（那些是天空/极大远景）
    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians (filtered huge sky gaussians)")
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
    dt['f_dc_0']=np.clip(af[:,0],0,1); dt['f_dc_1']=np.clip(af[:,1],0,1); dt['f_dc_2']=np.clip(af[:,2],0,1)
    dt['opacity']=ao; dt['scale_0']=as_[:,0]; dt['scale_1']=as_[:,1]; dt['scale_2']=as_[:,2]
    dt['rot_0']=ar[:,0]; dt['rot_1']=ar[:,1]; dt['rot_2']=ar[:,2]; dt['rot_3']=ar[:,3]
    PlyData([PlyElement.describe(dt,'vertex')]).write(str(path))
    print(f"\nSaved: {path} ({len(ax)} Gaussians, {os.path.getsize(str(path))/1024:.0f} KB)")

def merge():
    print("="*60)
    print("v10: 超大物体 (1-2m) + 过滤 garden 巨大远景高斯球")
    print("="*60)
    parts = [load_garden()]
    # 物体放在Y=-4 (在garden前方稀疏区), X分散开
    CENTER = np.array([0.0, -4.0, -1.0], np.float32)
    
    ax, af, ao, as_, ar = make_big_apple(); ax += CENTER + [-4, 0, 0]
    parts.append((ax, af, ao, as_, ar))
    dx, df, do_, ds, dr = make_big_donut(); dx += CENTER + [4, 0, 0]
    parts.append((dx, df, do_, ds, dr))
    cx, cf, co, cs, cr = make_big_cup(); cx += CENTER
    parts.append((cx, cf, co, cs, cr))
    
    save_ply(MERGED_PLY, parts)

def look_at(cam, look):
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    up = np.array([0,0,1], np.float32)
    r = np.cross(up, fwd); r /= np.linalg.norm(r) + 1e-8
    u = np.cross(fwd, r)
    m = np.eye(4, dtype=np.float32)
    m[0,:3]=r; m[1,:3]=u; m[2,:3]=fwd
    m[0,3]=-np.dot(r,cam); m[1,3]=-np.dot(u,cam); m[2,3]=-np.dot(fwd,cam)
    return m

def render():
    print("\n"+"="*60)
    print("Rendering v10")
    print("="*60)
    import torch; from gsplat.rendering import rasterization
    DEV = torch.device("cuda:0")
    
    ply = PlyData.read(str(MERGED_PLY)); v = ply['vertex']
    n = len(v['x'])
    means = torch.tensor(np.stack([v['x'],v['y'],v['z']],-1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']],-1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'],v['scale_1'],v['scale_2']],-1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']],-1), dtype=torch.float32, device=DEV)
    
    colors = fdc.clamp(1e-6, 1)
    
    fov = 65.0; focal = 0.5*H/math.tan(math.radians(fov)/2)
    K = torch.tensor([[focal,0,W/2],[0,focal,H/2],[0,0,1]], dtype=torch.float32, device=DEV)
    
    # 注视三个物体的中心
    LOOKAT = np.array([0.0, -4.0, -1.0], np.float32)
    
    FRAMES_DIR.mkdir(exist_ok=True)
    
    for i in range(NF):
        t = i / NF
        angle = 2*math.pi*t*1.0  # 慢速旋转
        radius = 8.0 + 2.0*math.sin(math.pi*t*0.4)  # 6-10m 距离（物体1-2m直径，占画面~10-20%）
        height = 2.0 + 1.5*math.sin(2*math.pi*t*0.25)
        
        cam_x = LOOKAT[0] + radius*math.cos(angle)
        cam_y = LOOKAT[1] + radius*math.sin(angle)*0.5
        cam_z = LOOKAT[2] + height
        
        # 限制cam_y < -1 (摄像机在物体前方)
        cam_y = min(cam_y, -1.5)
        
        cam = np.array([cam_x, cam_y, cam_z], np.float32)
        vm = look_at(cam, LOOKAT)
        vm_t = torch.tensor(vm, dtype=torch.float32, device=DEV)
        
        rc, al, _ = rasterization(means=means, quats=qu, scales=sc, opacities=op,
                                   colors=colors, viewmats=vm_t[None], Ks=K[None],
                                   width=W, height=H, packed=False, sh_degree=None)
        
        img = rc[0].cpu().numpy(); img = np.clip(img,0,1)
        img = (img*255).astype(np.uint8)[:,:,::-1]
        import cv2; cv2.imwrite(str(FRAMES_DIR/f"frame_{i:04d}.png"), img)
        
        if i%24==0:
            print(f"  {i+1}/{NF} θ={math.degrees(angle)%360:.0f}° α={al[0].mean():.3f} rgb={rc[0].mean():.3f}")
    
    import cv2
    w = cv2.VideoWriter(str(VIDEO_OUT), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W,H))
    for i in range(NF):
        f = cv2.imread(str(FRAMES_DIR/f"frame_{i:04d}.png"))
        if f is not None: w.write(f)
    w.release()
    print(f"\n  Video: {VIDEO_OUT} ({VIDEO_OUT.stat().st_size/1024/1024:.1f} MB)")

if __name__ == "__main__":
    merge(); render(); print("\nDone!")
