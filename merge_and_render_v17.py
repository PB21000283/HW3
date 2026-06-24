#!/usr/bin/env python3
"""
v17: 修复SH颜色转换——Garden f_dc值范围[-0.5,1]，gsplat通过SH_C0*0.282渲染后偏暗
方案: 将garden的f_dc放大3倍，保持原始纹理，同时用100%原始opacity
物体保持高opacity在Y=-2前方
"""
import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
MERGED_PLY = OUT / "merged_v17.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v17.mp4"
FRAMES_DIR = OUT / "frames_v17"

W, H = 1280, 720
NF = 24 * 12
SH_C0 = 0.28209479177387814

def apple(n=2500):
    phi, theta = np.random.uniform(0, np.pi, n), np.random.uniform(0, 2*np.pi, n)
    r = 0.7
    xyz = np.stack([r*np.sin(phi)*np.cos(theta), r*np.sin(phi)*np.sin(theta), r*np.cos(phi)*0.85], -1).astype(np.float32)
    # 鲜艳红苹果: target_rgb在渲染后约0.7-0.85, 需要f_dc = target_rgb / SH_C0
    target_r = np.random.uniform(0.75, 0.90, n)
    target_g = np.random.uniform(0.05, 0.15, n)
    target_b = np.random.uniform(0.02, 0.10, n)
    fdc = np.stack([target_r, target_g, target_b], -1) / SH_C0
    op = np.random.uniform(0.60, 0.85, n).astype(np.float32)
    sc = np.random.uniform(0.06, 0.12, (n,3)).astype(np.float32)
    return xyz, fdc, op, sc, np.tile([1.,0,0,0], (n,1))

def donut(n=3500):
    phi, theta = np.random.uniform(0, 2*np.pi, n), np.random.uniform(0, 2*np.pi, n)
    R, r = 0.8, 0.25; tr=(R-r)/2; rr=(R+r)/2
    xyz = np.stack([(rr+tr*np.cos(phi))*np.cos(theta), (rr+tr*np.cos(phi))*np.sin(theta), tr*np.sin(phi)], -1).astype(np.float32)
    # 金棕色甜甜圈
    target_r = np.random.uniform(0.65, 0.88, n)
    target_g = np.random.uniform(0.35, 0.55, n)
    target_b = np.random.uniform(0.06, 0.18, n)
    fdc = np.stack([target_r, target_g, target_b], -1) / SH_C0
    top = xyz[:,2] > tr*0.3; fdc[top,0] = np.clip(fdc[top,0] + 0.10/SH_C0, 0, 10)
    op = np.random.uniform(0.55, 0.78, n).astype(np.float32)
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
    # 白瓷杯
    target_r = np.random.uniform(0.70, 0.85, n)
    target_g = np.random.uniform(0.68, 0.83, n)
    target_b = np.random.uniform(0.65, 0.80, n)
    fdc = np.stack([target_r, target_g, target_b], -1) / SH_C0
    op = np.random.uniform(0.50, 0.72, n).astype(np.float32)
    sc = np.random.uniform(0.04, 0.08, (n,3)).astype(np.float32)
    return xyz, fdc, op, sc, np.tile([1.,0,0,0], (n,1))

def load_garden():
    """保留原始SH系数，乘以亮度因子"""
    ply = PlyData.read(str(GARDEN_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    op_raw = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)
    
    # 原始SH DC系数，放大3倍提亮（gsplat渲染时乘SH_C0=0.282）
    # 原始range约[-0.5,1.0] → 放大后[-1.5,3.0] → 渲染RGB约[-0.42,0.85] 
    BRIGHTNESS = 3.0
    fdc0 = np.array(v['f_dc_0'], np.float32) * BRIGHTNESS
    fdc1 = np.array(v['f_dc_1'], np.float32) * BRIGHTNESS
    fdc2 = np.array(v['f_dc_2'], np.float32) * BRIGHTNESS
    fdc = np.stack([fdc0, fdc1, fdc2], -1)
    
    # 100%原始不透明度
    op = op_raw
    
    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.0005)
    print(f"  Garden (原始SH×{BRIGHTNESS}): {keep.sum()}/{len(xyz)} kept")
    print(f"  Garden fdc: R[{fdc[keep,0].min():.2f},{fdc[keep,0].max():.2f}] "
          f"G[{fdc[keep,1].min():.2f},{fdc[keep,1].max():.2f}] "
          f"B[{fdc[keep,2].min():.2f},{fdc[keep,2].max():.2f}]")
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
    print("v17: Garden原始SH×3.0 + 物体SH除以SH_C0 + 原始opacity")
    print("="*60)
    parts = [load_garden()]
    center = np.array([0.0, -2.0, -0.5], np.float32)
    
    a = apple(); a[0][:] += center + [-2.5, 0, 0]; parts.append(a)
    d = donut(); d[0][:] += center + [2.5, 0, 0]; parts.append(d)
    c = cup();   c[0][:] += center; parts.append(c)
    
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
    print("Rendering v17")
    print("="*60)
    import torch; from gsplat.rendering import rasterization
    DEV = torch.device("cuda:0")
    
    ply = PlyData.read(str(MERGED_PLY)); v = ply['vertex']
    means = torch.tensor(np.stack([v['x'],v['y'],v['z']],-1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']],-1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'],v['scale_1'],v['scale_2']],-1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']],-1), dtype=torch.float32, device=DEV)
    # 直接使用fdc作为颜色(SH degree 0), gsplat会乘SH_C0
    colors = fdc
    
    fov = 55.0; focal = 0.5*H/math.tan(math.radians(fov)/2)
    K = torch.tensor([[focal,0,W/2],[0,focal,H/2],[0,0,1]], dtype=torch.float32, device=DEV)
    
    LOOKAT = np.array([0.0, -2.0, -0.5], np.float32)
    FRAMES_DIR.mkdir(exist_ok=True)
    
    for i in range(NF):
        t = i / NF
        angle = 2*math.pi*t*1.3
        radius = 4.5 + 2.0*math.sin(math.pi*t)
        height = 1.5*math.sin(2*math.pi*t*0.35)
        
        cx = LOOKAT[0] + radius*math.cos(angle)
        cy = LOOKAT[1] + radius*math.sin(angle)*0.6
        cz = LOOKAT[2] + height
        cy = min(cy, -3.5)
        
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
    w = cv2.VideoWriter(str(VIDEO_OUT), cv2.VideoWriter_fourcc(*'mp4v'), 24, (W,H))
    for i in range(NF):
        f = cv2.imread(str(FRAMES_DIR/f"frame_{i:04d}.png"))
        if f is not None: w.write(f)
    w.release()
    print(f"\n  Video: {VIDEO_OUT} ({VIDEO_OUT.stat().st_size/1024/1024:.1f} MB)")

if __name__ == "__main__":
    merge(); render(); print("\nDone!")
