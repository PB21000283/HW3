#!/usr/bin/env python3
"""
v11: 近距离(3-5m) + 大物体(2-3m) + 花园半透明
"""

import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
MERGED_PLY = OUT / "merged_v11.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v11.mp4"
FRAMES_DIR = OUT / "frames_v11"

W, H = 1280, 720
FPS, DUR = 24, 12
NF = FPS * DUR

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def make_big_apple(n=3000):
    phi = np.random.uniform(0, np.pi, n); theta = np.random.uniform(0, 2*np.pi, n)
    r = 1.2  # 1.2m radius
    xyz = np.stack([r*np.sin(phi)*np.cos(theta), r*np.sin(phi)*np.sin(theta), r*np.cos(phi)*0.85], -1).astype(np.float32)
    fdc = np.stack([np.ones(n)*0.95, np.random.uniform(0,0.08,n), np.random.uniform(0,0.05,n)], -1)
    return xyz, fdc, np.ones(n, np.float32), np.full((n,3), 0.12, np.float32), np.tile([1.,0,0,0], (n,1))

def make_big_donut(n=4000):
    phi = np.random.uniform(0, 2*np.pi, n); theta = np.random.uniform(0, 2*np.pi, n)
    or_=1.5; ir=0.5; tr=(or_-ir)/2; rr=(or_+ir)/2
    xyz = np.stack([(rr+tr*np.cos(phi))*np.cos(theta), (rr+tr*np.cos(phi))*np.sin(theta), tr*np.sin(phi)], -1).astype(np.float32)
    fdc = np.stack([np.random.uniform(0.75,0.95,n), np.random.uniform(0.45,0.65,n), np.random.uniform(0.10,0.25,n)], -1)
    top = xyz[:,2] > tr*0.3; fdc[top,0] = np.clip(fdc[top,0]+0.15,0,1)
    return xyz, fdc, np.ones(n, np.float32), np.full((n,3), 0.08, np.float32), np.tile([1.,0,0,0], (n,1))

def make_big_cup(n=3500):
    h, r = 1.5, 0.7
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
    fdc = np.stack([np.full(n, 0.95), np.full(n, 0.90), np.random.uniform(0.80, 0.90, n)], -1)
    return xyz, fdc, np.ones(n, np.float32), np.full((n,3), 0.07, np.float32), np.tile([1.,0,0,0], (n,1))


def load_garden():
    ply = PlyData.read(str(GARDEN_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    fdc = np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']], -1).astype(np.float32)
    op = np.array(v['opacity'], np.float32)
    sc_ = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)
    fdc = sigmoid(fdc * 2.5)
    op = op * 0.4  # ★ 关键修复：降低花园opacity到40%，让物体更突出
    # 过滤尺度>200的高斯球
    sn = np.max(sc_, -1)
    keep = (sn < 200) & (op > 0.01)
    print(f"  Garden: {keep.sum()}/{len(xyz)} gaussians (opacity reduced to 40%, scale<200)")
    return xyz[keep], fdc[keep], op[keep], sc_[keep], ro[keep]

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

def merge():
    print("="*60)
    print("v11: 近距离 + 大物体 + 花园半透明")
    print("="*60)
    parts = [load_garden()]
    C = np.array([0.0, -5.0, -1.0], np.float32)  # 物体更靠前 Y=-5
    
    ax = make_big_apple(); ax[0][:] += C + [-5, 0, 0]; parts.append(ax)
    dx = make_big_donut(); dx[0][:] += C + [5, 0, 0]; parts.append(dx)
    cx = make_big_cup(); cx[0][:] += C; parts.append(cx)
    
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
    print("Rendering v11")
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
    
    fov = 55.0; focal = 0.5*H/math.tan(math.radians(fov)/2)
    K = torch.tensor([[focal,0,W/2],[0,focal,H/2],[0,0,1]], dtype=torch.float32, device=DEV)
    
    LOOKAT = np.array([0.0, -5.0, -1.0], np.float32)
    FRAMES_DIR.mkdir(exist_ok=True)
    
    for i in range(NF):
        t = i / NF
        angle = 2*math.pi*t*1.2
        radius = 3.5 + 2.0*math.sin(math.pi*t*0.5)  # 1.5-5.5m
        height = 2.0 + 1.5*math.sin(2*math.pi*t*0.25)
        
        cx = LOOKAT[0] + radius*math.cos(angle)
        cy = LOOKAT[1] + radius*math.sin(angle)*0.6
        cz = LOOKAT[2] + height
        cy = min(cy, -2)  # keep camera in front
        
        cam = np.array([cx, cy, cz], np.float32)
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
