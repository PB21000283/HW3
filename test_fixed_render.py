#!/usr/bin/env python3
"""Quick test: render from old checkpoint with FIXED projection matrix"""
import numpy as np, torch, torch.nn.functional as F, struct, os
from pathlib import Path
from PIL import Image
from gsplat.rendering import rasterization

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
CKPT = BASE / "object_a_recon/3dgs_output/checkpoint_step7000.pt"
IMAGE_DIR = BASE / "object_a_recon/images"
COLMAP_DIR = BASE / "object_a_recon/colmap_sparse/0"
OUT_DIR = BASE / "object_a_recon/3dgs_output/renders_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

device = "cuda:0"

# Load checkpoint
print(f"Loading: {CKPT}")
ckpt = torch.load(CKPT, map_location=device)
print(f"Keys: {list(ckpt.keys())}")
for k, v in ckpt.items():
    print(f"  {k}: shape={v.shape}, dtype={v.dtype}")

# Handle the old format (sh_features) vs new (colors)
if 'colors' not in ckpt and 'sh_features' in ckpt:
    sh_features = ckpt['sh_features']
    sh0 = 0.28209479177387814
    ckpt['colors'] = sh_features[:, 0, :]  # Only DC component

N = len(ckpt['means'])
print(f"\nGaussians: {N}")

# Load one camera for test
def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            cid, mid, w, h = struct.unpack("<iiQQ", fid.read(24))
            md = {0:"SIMPLE_PINHOLE",1:"PINHOLE",2:"SIMPLE_RADIAL",3:"RADIAL",4:"OPENCV",5:"OPENCV_FISHEYE"}
            mname = md.get(mid, "UNKNOWN")
            np_ = {0:3,1:4,2:4,3:5,4:8,5:8}.get(mid,0)
            params = np.array(struct.unpack("<"+"d"*np_, fid.read(np_*8)))
            cameras[cid] = dict(id=cid, model=mname, width=w, height=h, params=params)
    return cameras

def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        num = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack("<idddddddi", fid.read(64))
            qvec = np.array([qw, qx, qy, qz])
            tvec = np.array([tx, ty, tz])
            name = b""
            while True:
                c = fid.read(1)
                if c == b"\x00" or not c: break
                name += c
            name = name.decode("ascii", errors="replace")
            n2d = struct.unpack("<Q", fid.read(8))[0]
            xys = np.zeros((n2d,2))
            p3d = np.zeros(n2d, dtype=np.int64)
            for j in range(n2d):
                xys[j,0], xys[j,1], p3d[j] = struct.unpack("<ddq", fid.read(24))
            images[img_id] = dict(id=img_id, qvec=qvec, tvec=tvec, camera_id=cam_id, name=name, xys=xys, point3D_ids=p3d)
    return images

cameras = read_cameras_binary(str(COLMAP_DIR / "cameras.bin"))
images = read_images_binary(str(COLMAP_DIR / "images.bin"))

# Pick first 3 cameras
img_list = sorted(images.items())[:3]
print(f"\nTest rendering {len(img_list)} views...")

for i, (img_id, img_data) in enumerate(img_list):
    cam = cameras[img_data['camera_id']]
    
    # Build w2c
    qw, qx, qy, qz = img_data['qvec']
    R = np.array([
        [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
        [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
        [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
    ], dtype=np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3,:3] = R
    w2c[:3,3] = img_data['tvec'].astype(np.float32)
    
    if cam['model'] in ['PINHOLE','SIMPLE_PINHOLE']:
        fx = cam['params'][0]
        fy = cam['params'][0] if cam['model']=='SIMPLE_PINHOLE' else cam['params'][1]
        cx = cam['params'][1] if cam['model']=='SIMPLE_PINHOLE' else cam['params'][2]
        cy = cam['params'][2] if cam['model']=='SIMPLE_PINHOLE' else cam['params'][3]
    else:
        fx=fy=cam['params'][0]; cx=cam['width']/2; cy=cam['height']/2
    
    W, H = int(cam['width']), int(cam['height'])
    
    # ✅ FIXED: 4x4 OpenGL projection matrix
    znear, zfar = 0.01, 1000.0
    K_4x4 = torch.zeros(4,4, device=device)
    K_4x4[0,0] = 2.0*fx/W
    K_4x4[1,1] = 2.0*fy/H
    K_4x4[0,2] = 2.0*cx/W - 1.0
    K_4x4[1,2] = 2.0*cy/H - 1.0
    K_4x4[2,2] = (zfar+znear)/(zfar-znear)
    K_4x4[2,3] = -2.0*zfar*znear/(zfar-znear)
    K_4x4[3,2] = 1.0
    
    w2c_t = torch.from_numpy(w2c).float().to(device)
    
    means = ckpt['means'].to(device)
    quats = F.normalize(ckpt['quats'].to(device) if 'quats' in ckpt else 
                         torch.cat([torch.ones(N,1,device=device), torch.zeros(N,3,device=device)], dim=1), dim=-1)
    scales = torch.exp(ckpt['scales_raw'].to(device)) if 'scales_raw' in ckpt else torch.exp(ckpt['scales'].to(device))
    opac = torch.sigmoid(ckpt['opacities'].to(device)).squeeze(-1)
    colors = ckpt['colors'].to(device)
    
    with torch.no_grad():
        render_c, render_a, _ = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opac, colors=colors,
            viewmats=w2c_t.unsqueeze(0),
            Ks=K_4x4.unsqueeze(0),
            width=W, height=H,
            packed=False,
        )
    
    img_np = render_c[0].cpu().numpy()
    img_np = np.clip(img_np, 0, 1)
    
    mean_val = img_np.mean()
    print(f"  View {i} ({img_data['name']}): mean={mean_val:.6f} - {'✅ OK' if mean_val > 0.01 else '❌ BLACK'}")
    
    # Save
    pil_img = Image.fromarray((img_np * 255).astype(np.uint8))
    pil_img.save(str(OUT_DIR / f"test_render_{i}.png"))

print(f"\nRenders saved to: {OUT_DIR}/")
