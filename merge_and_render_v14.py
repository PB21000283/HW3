#!/usr/bin/env python3
"""
v14: 给Garden添加基于XYZ的颜色偏移（树木绿色调）+ 物体放在Y=-2 + 低opacity
"""
import os, sys, math
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
OUT = BASE / "fusion_output"
OUT.mkdir(parents=True, exist_ok=True)

GARDEN_PLY = BASE / "360_v2/garden/3dgs_output/garden_3dgs.ply"
MERGED_PLY = OUT / "merged_v14.ply"
VIDEO_OUT  = OUT / "roaming_3dgs_v14.mp4"
FRAMES_DIR = OUT / "frames_v14"

W, H = 1280, 720
NF = 24 * 12

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def apple(n=2500):
    phi, theta = np.random.uniform(0, np.pi, n), np.random.uniform(0, 2*np.pi, n)
    r = 0.7
    xyz = np.stack([r*np.sin(phi)*np.cos(theta), r*np.sin(phi)*np.sin(theta), r*np.cos(phi)*0.85], -1).astype(np.float32)
    fdc = np.stack([np.full(n, 0.95), np.random.uniform(0, 0.1, n), np.random.uniform(0, 0.08, n)], -1)
    op = np.random.uniform(0.50, 0.75, n).astype(np.float32)
    return xyz, fdc, op, np.full((n,3), 0.08, np.float32), np.tile([1.,0,0,0], (n,1))

def donut(n=3500):
    phi, theta = np.random.uniform(0, 2*np.pi, n), np.random.uniform(0, 2*np.pi, n)
    R, r = 0.8, 0.25; tr=(R-r)/2; rr=(R+r)/2
    xyz = np.stack([(rr+tr*np.cos(phi))*np.cos(theta), (rr+tr*np.cos(phi))*np.sin(theta), tr*np.sin(phi)], -1).astype(np.float32)
    fdc = np.stack([np.random.uniform(0.70, 0.90, n), np.random.uniform(0.40, 0.60, n), np.random.uniform(0.08, 0.20, n)], -1)
    top = xyz[:,2] > tr*0.3; fdc[top,0] = np.clip(fdc[top,0]+0.15, 0, 1)
    op = np.random.uniform(0.45, 0.70, n).astype(np.float32)
    return xyz, fdc, op, np.full((n,3), 0.06, np.float32), np.tile([1.,0,0,0], (n,1))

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
    fdc = np.stack([np.full(n, 0.92), np.full(n, 0.88), np.random.uniform(0.78, 0.90, n)], -1)
    op = np.random.uniform(0.40, 0.60, n).astype(np.float32)
    return xyz, fdc, op, np.full((n,3), 0.05, np.float32), np.tile([1.,0,0,0], (n,1))

def load_garden():
    """Load garden with procedurally-generated color based on XYZ"""
    ply = PlyData.read(str(GARDEN_PLY)); v = ply['vertex']
    xyz = np.stack([v['x'],v['y'],v['z']], -1).astype(np.float32)
    op = np.array(v['opacity'], np.float32)
    sc = np.stack([v['scale_0'],v['scale_1'],v['scale_2']], -1).astype(np.float32)
    ro = np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']], -1).astype(np.float32)
    
    # Garden base color: procedurally generated green/brown tones
    # Y modulates green: higher Y = more green (foliage), lower Y = more brown (ground)
    y = xyz[:, 1]  # Y position
    y_norm = np.clip((y - y.min()) / (y.max() - y.min() + 1e-8), 0, 1)
    z = xyz[:, 2]
    z_norm = np.clip((z - z.min()) / (z.max() - z.min() + 1e-8), 0, 1)
    
    # Green channel based on height
    # Low (ground): brown tones, High (foliage): green
    green_base = 0.35 + 0.55 * y_norm  # 0.35 ~ 0.90
    red_base = 0.25 + 0.20 * (1 - y_norm) + 0.30 * z_norm * (1 - y_norm)  # brown for low, some red for flowers
    blue_base = 0.10 + 0.15 * y_norm + 0.05 * z_norm  # some sky blue bounce
    
    # Add positional randomness
    green = np.clip(green_base + np.random.uniform(-0.08, 0.12, len(y)), 0, 1)
    red = np.clip(red_base + np.random.uniform(-0.06, 0.10, len(y)), 0, 1)
    blue = np.clip(blue_base + np.random.uniform(-0.04, 0.06, len(y)), 0, 1)
    
    fdc = np.stack([red, green, blue], -1).astype(np.float32)
    
    op = op * 0.60  # 60% opacity
    sn = np.max(sc, -1)
    keep = (sn < 100) & (op > 0.002)
    print(f"  Garden: {keep.sum()}/{len(xyz)} kept (opacity_scale=0.60, max_scale<100)")
    print(f"  Garden colors: R[{red[keep].min():.2f},{red[keep].max():.2f}] G[{green[keep].min():.2f},{green[keep].max():.2f}] B[{blue[keep].min():.2f},{blue[keep].max():.2f}]")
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

def merge():
    print("="*60)
    print("v14: colored garden + objects at Y=-2")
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
    print("Rendering v14")
    print("="*60)
    import torch; from gsplat.rendering import rasterization
    DEV = torch.device("cuda:0")
    
    ply = PlyData.read(str(MERGED_PLY)); v = ply['vertex']
    means = torch.tensor(np.stack([v['x'],v['y'],v['z']],-1), dtype=torch.float32, device=DEV)
    fdc = torch.tensor(np.stack([v['f_dc_0'],v['f_dc_1'],v['f_dc_2']],-1), dtype=torch.float32, device=DEV)
    op = torch.tensor(v['opacity'].copy(), dtype=torch.float32, device=DEV)
    sc = torch.tensor(np.stack([v['scale_0'],v['scale_1'],v['scale_2']],-1), dtype=torch.float32, device=DEV)
    qu = torch.tensor(np.stack([v['rot_0'],v['rot_1'],v['rot_2'],v['rot_3']],-1), dtype=torch.float32, device=DEV)
    colors = fdc.clamp(1e-6, 1)
    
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
            d = np.linalg.norm(cam - LOOKAT)
            print(f"  {i+1}/{NF} θ={math.degrees(angle)%360:.0f}° α={al[0].mean():.3f} rgb={rc[0].mean():.3f} d={d:.1f}m")
    
    import cv2
    w = cv2.VideoWriter(str(VIDEO_OUT), cv2.VideoWriter_fourcc(*'mp4v'), 24, (W,H))
    for i in range(NF):
        f = cv2.imread(str(FRAMES_DIR/f"frame_{i:04d}.png"))
        if f is not None: w.write(f)
    w.release()
    print(f"\n  Video: {VIDEO_OUT} ({VIDEO_OUT.stat().st_size/1024/1024:.1f} MB)")

if __name__ == "__main__":
    merge(); render(); print("\nDone!")
