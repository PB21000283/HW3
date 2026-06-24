#!/usr/bin/env python3
"""
Apple 物体完整 Pipeline v4: 视频提取帧 -> COLMAP SfM -> 3DGS 训练 -> 渲染导出
修复了之前"全黑渲染"的问题 (投影矩阵错误)
"""
import os, sys, glob, sqlite3, argparse
from pathlib import Path
import subprocess

BASE = Path("/cpfs01/projects-HDD/cfff-afe2df89e32e_HDD/gwk_44019/UKB_Blood/HW3")
VIDEO_DIR = BASE / "apple_video"
VIDEO_FILE = list(VIDEO_DIR.glob("*.mp4"))[0] if list(VIDEO_DIR.glob("*.mp4")) else None

WORK_DIR = BASE / "object_a_apple_recon"
IMAGE_DIR = WORK_DIR / "images"
DB_PATH = str(WORK_DIR / "database.db")
COLMAP_DIR = str(WORK_DIR / "colmap_sparse")
OUTPUT_DIR = str(WORK_DIR / "3dgs_output")

# =====================================================
# Step 1: Extract frames from video
# =====================================================
def extract_frames(video_path: Path, output_dir: Path, fps: int = 3, max_frames: int = 200):
    """从视频抽帧 (使用 OpenCV)"""
    import cv2
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 清空旧图
    for f in output_dir.glob("*"):
        f.unlink()
    
    print(f"[1/6] 从视频提取帧: {video_path}")
    print(f"     FPS={fps}, max_frames={max_frames}")
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(1, int(video_fps / fps))
    
    print(f"     视频 FPS: {video_fps:.1f}, 总帧数: {total_frames}, 间隔: {interval}")
    
    frame_idx = 0
    saved = 0
    while saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % interval == 0:
            out_path = output_dir / f"frame_{saved:04d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved += 1
        
        frame_idx += 1
    
    cap.release()
    print(f"     ✅ 提取了 {saved} 帧")
    return saved


# =====================================================
# Step 2: COLMAP Feature Extraction
# =====================================================
def run_colmap_feature_extraction():
    """运行 COLMAP 特征提取"""
    import pycolmap
    
    print(f"\n[2/6] COLMAP 特征提取...")
    
    sift_options = pycolmap.SiftExtractionOptions()
    sift_options.max_image_size = 2000
    sift_options.first_octave = -1  # 放大图像提高特征点数量
    
    # 使用单个相机模式
    pycolmap.extract_features(
        database_path=DB_PATH,
        image_path=str(IMAGE_DIR),
        camera_mode=pycolmap.CameraMode.SINGLE,
        sift_options=sift_options,
    )
    
    # 检查结果
    conn = sqlite3.connect(DB_PATH)
    n_kps = conn.execute("SELECT COUNT(*) FROM keypoints").fetchone()[0]
    conn.close()
    print(f"     ✅ 特征点: {n_kps}")


# =====================================================
# Step 3: COLMAP Feature Matching
# =====================================================
def run_colmap_matching():
    """运行特征匹配"""
    import pycolmap
    
    print(f"\n[3/6] COLMAP 特征匹配...")
    
    # 使用穷举匹配 (图片数量少时最佳)
    match_options = pycolmap.SiftMatchingOptions()
    match_options.max_num_matches = 32768
    match_options.max_ratio = 0.8
    match_options.max_distance = 0.7
    
    pycolmap.match_exhaustive(
        database_path=DB_PATH,
        sift_options=match_options,
    )
    
    conn = sqlite3.connect(DB_PATH)
    n_matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    n_two_view = conn.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
    conn.close()
    print(f"     ✅ 匹配: {n_matches}, 两视图几何: {n_two_view}")


# =====================================================
# Step 4: COLMAP SfM (Incremental Mapping)
# =====================================================
def run_colmap_sfm():
    """运行增量式 SfM"""
    import pycolmap
    
    print(f"\n[4/6] COLMAP SfM 重建...")
    
    # 清理旧输出
    import shutil
    if os.path.exists(COLMAP_DIR):
        shutil.rmtree(COLMAP_DIR)
    os.makedirs(COLMAP_DIR, exist_ok=True)
    
    # 尝试多种参数
    for min_matches in [15, 10, 5, 3]:
        print(f"  尝试 min_num_matches={min_matches}...")
        
        mapper_opt = pycolmap.IncrementalPipelineOptions()
        mapper_opt.min_num_matches = min_matches
        mapper_opt.min_model_size = 3
        mapper_opt.multiple_models = False
        mapper_opt.init_num_trials = 500
        mapper_opt.mapper.init_min_num_inliers = max(10, min_matches * 2)
        mapper_opt.mapper.abs_pose_min_num_inliers = max(8, min_matches * 2)
        mapper_opt.mapper.abs_pose_min_inlier_ratio = 0.1
        mapper_opt.mapper.ba_local_num_images = 4
        mapper_opt.mapper.max_num_models = 1
        
        reconstructions = pycolmap.incremental_mapping(
            DB_PATH, str(IMAGE_DIR), COLMAP_DIR, options=mapper_opt
        )
        
        if len(reconstructions) > 0:
            rec = reconstructions[0]
            n_imgs = len(rec.images)
            n_pts = len(rec.points3D)
            
            if n_imgs >= 5 and n_pts >= 10:
                print(f"     ✅ 重建成功! {n_imgs} 图像注册, {n_pts} 三维点")
                rec.write(COLMAP_DIR)
                return rec
            else:
                print(f"     ⚠️ 重建点数太少 ({n_imgs} img, {n_pts} pts)，重试...")
    
    raise RuntimeError("COLMAP SfM 失败，所有参数都无法重建")


# =====================================================
# Step 5: 3DGS Training (FIXED - Correct projection matrix)
# =====================================================
def train_3dgs_fixed():
    """训练 3DGS，修复了投影矩阵黑渲染问题"""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy
    from gsplat.optimizers import SelectiveAdam
    
    print(f"\n[5/6] 3DGS 训练 (修复版)...")
    
    device = "cuda:0"
    
    # ---- 加载 COLMAP 数据 ----
    from read_write_model import read_cameras_binary, read_images_binary, read_points3D_binary
    
    # 尝试多个路径
    colmap_sub = COLMAP_DIR
    # 检查是否有子目录 0
    if os.path.exists(os.path.join(COLMAP_DIR, "0", "cameras.bin")):
        colmap_sub = os.path.join(COLMAP_DIR, "0")
    
    cameras = read_cameras_binary(os.path.join(colmap_sub, "cameras.bin"))
    images = read_images_binary(os.path.join(colmap_sub, "images.bin"))
    points3D = read_points3D_binary(os.path.join(colmap_sub, "points3D.bin"))
    
    print(f"  Cameras: {len(cameras)}, Images: {len(images)}, Points3D: {len(points3D)}")
    
    # ---- 构建相机参数 ----
    train_cameras = []
    image_names = []
    
    for img_id, img_data in sorted(images.items()):
        cam = cameras[img_data['camera_id']]
        
        # COLMAP quaternion -> world_to_camera (w2c)
        qw, qx, qy, qz = img_data['qvec']
        R = np.array([
            [1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
            [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
            [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]
        ])
        t = img_data['tvec']
        
        # world to camera 矩阵 (gsplat 需要的 viewmats)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        
        # 相机内参
        if cam['model'] in ['PINHOLE', 'SIMPLE_PINHOLE']:
            fx = cam['params'][0]
            fy = cam['params'][0] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][1]
            cx = cam['params'][1] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][2]
            cy = cam['params'][2] if cam['model'] == 'SIMPLE_PINHOLE' else cam['params'][3]
        else:
            fx = fy = cam['params'][0]
            cx, cy = cam['width']/2, cam['height']/2
        
        train_cameras.append({
            'w2c': w2c, 'fx': fx, 'fy': fy,
            'cx': cx, 'cy': cy,
            'width': int(cam['width']), 'height': int(cam['height']),
        })
        image_names.append(img_data['name'])
    
    N_cams = len(train_cameras)
    print(f"  训练视角: {N_cams}")
    
    # ---- 初始化 3D Gaussian ----
    xyzs = np.array([pt['xyz'] for pt in points3D.values()])
    rgbs = np.array([pt['rgb'] for pt in points3D.values()]) / 255.0
    
    # 子采样
    max_pts = 10000
    if len(xyzs) > max_pts:
        print(f"  子采样 {len(xyzs)} -> {max_pts} 点")
        idx = np.random.choice(len(xyzs), max_pts, replace=False)
        xyzs = xyzs[idx]
        rgbs = rgbs[idx]
    
    N = len(xyzs)
    print(f"  初始化 {N} 个高斯")
    
    means = torch.tensor(xyzs, dtype=torch.float32, device=device)
    colors = torch.tensor(rgbs, dtype=torch.float32, device=device)
    
    # 初始 scale
    scales = torch.ones(N, 3, device=device) * 0.1
    if N > 1:
        pts_t = means[:min(N, 2000)]
        dists = torch.cdist(pts_t, pts_t)
        dists[dists < 1e-4] = 1e6
        nn_dists = dists.min(dim=1)[0]
        median_dist = nn_dists.median()
        scales[:] = median_dist.clamp(min=0.02, max=0.5)
    
    # 初始 quaternion (identity)
    quats = torch.zeros(N, 4, device=device)
    quats[:, 0] = 1.0
    
    # 初始 opacity
    opacities = torch.log(torch.ones(N, 1, device=device) * 0.1 / 0.9)
    
    # 注册为可训练参数
    params = {
        'means': torch.nn.Parameter(means),
        'colors': torch.nn.Parameter(colors),
        'scales_raw': torch.nn.Parameter(torch.log(scales)),
        'quats': torch.nn.Parameter(quats),
        'opacities': torch.nn.Parameter(opacities),
    }
    
    # ---- 优化器 ----
    optimizer = SelectiveAdam([
        {'params': [params['means']], 'lr': 1.6e-4},
        {'params': [params['colors']], 'lr': 2.5e-3},
        {'params': [params['scales_raw']], 'lr': 5e-3},
        {'params': [params['quats']], 'lr': 1e-3},
        {'params': [params['opacities']], 'lr': 5e-2},
    ], eps=1e-15, betas=(0.9, 0.999))
    
    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0002,
        grow_scale3d=0.01,
        grow_scale2d=0.05,
    )
    
    # ---- 预加载图像 ----
    print("  加载训练图像...")
    gt_images = {}
    for i, name in enumerate(image_names):
        img_path = IMAGE_DIR / name
        if not img_path.exists():
            for ext in ['.jpg', '.png', '.JPG', '.PNG']:
                alt = IMAGE_DIR / (Path(name).stem + ext)
                if alt.exists():
                    img_path = alt
                    break
        img = Image.open(img_path).convert('RGB')
        img = torch.from_numpy(np.array(img)).float() / 255.0
        gt_images[i] = img
    
    # ---- 训练 ----
    iterations = 7000
    print(f"  训练 {iterations} 轮...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    pbar = tqdm(range(iterations), desc="3DGS Training")
    
    for step in pbar:
        # 随机选视角
        cam_idx = step % N_cams
        cam = train_cameras[cam_idx]
        
        W, H = cam['width'], cam['height']
        fx, fy = cam['fx'], cam['fy']
        cx, cy = cam['cx'], cam['cy']
        
        gt = gt_images[cam_idx].to(device)
        
        # ----- 关键修复: 构建正确的 4x4 OpenGL 投影矩阵 -----
        # 之前用 3x3 NDC 矩阵导致全黑渲染！
        znear, zfar = 0.01, 1000.0
        
        K_4x4 = torch.zeros(4, 4, device=device)
        K_4x4[0, 0] = 2.0 * fx / W
        K_4x4[1, 1] = 2.0 * fy / H
        K_4x4[0, 2] = 2.0 * cx / W - 1.0
        K_4x4[1, 2] = 2.0 * cy / H - 1.0
        K_4x4[2, 2] = (zfar + znear) / (zfar - znear)
        K_4x4[2, 3] = -2.0 * zfar * znear / (zfar - znear)
        K_4x4[3, 2] = 1.0
        # --------------------------------------------------
        
        w2c = torch.from_numpy(cam['w2c']).float().to(device)
        
        # 获取参数
        cur_means = params['means']
        cur_quats = F.normalize(params['quats'], dim=-1)
        cur_scales = torch.exp(params['scales_raw'])
        cur_opac = torch.sigmoid(params['opacities']).squeeze(-1)
        cur_colors = params['colors']
        
        # 前向渲染
        render_colors, render_alphas, meta = rasterization(
            means=cur_means,
            quats=cur_quats,
            scales=cur_scales,
            opacities=cur_opac,
            colors=cur_colors,
            viewmats=w2c.unsqueeze(0),  # [1, 4, 4]
            Ks=K_4x4.unsqueeze(0),      # ✅ [1, 4, 4] OpenGL 投影矩阵
            width=W, height=H,
            packed=False,
            absgrad=True,
        )
        
        render = render_colors[0]  # [H, W, 3]
        
        loss = F.l1_loss(render, gt) + 0.2 * (1.0 - F.cosine_similarity(
            render.reshape(-1, 3), gt.reshape(-1, 3), dim=-1).mean())
        
        optimizer.zero_grad()
        loss.backward()
        visibility = torch.ones(len(cur_means), dtype=torch.bool, device=device)
        optimizer.step(visibility)
        
        # 增删策略
        strategy.step_pre_backward(params, None, None, step, meta)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", N=f"{len(cur_means)}")
        
        # 保存 checkpoint
        if (step + 1) % 1000 == 0:
            ckpt = {k: v.detach().cpu() for k, v in params.items()}
            torch.save(ckpt, f"{OUTPUT_DIR}/checkpoint_step{step+1}.pt")
    
    # 最终保存
    print("\n  保存最终模型...")
    ckpt = {k: v.detach().cpu() for k, v in params.items()}
    torch.save(ckpt, f"{OUTPUT_DIR}/final_model.pt")
    
    # 导出 PLY
    export_ply_fixed(params, f"{OUTPUT_DIR}/point_cloud.ply")
    print(f"  ✅ 3DGS 训练完成! {OUTPUT_DIR}/")
    return params


# =====================================================
# PLY Export
# =====================================================
def export_ply_fixed(params, path):
    """导出 PLY (修复版)"""
    from plyfile import PlyData, PlyElement
    
    means = params['means'].detach().cpu().numpy()
    colors = params['colors'].detach().cpu().numpy()
    opacities = torch.sigmoid(params['opacities']).detach().cpu().numpy()
    scales = torch.exp(params['scales_raw']).detach().cpu().numpy()
    quats = params['quats'].detach().cpu().numpy()
    
    N = means.shape[0]
    
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
             ('opacity', 'f4'),
             ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
             ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')]
    
    elements = np.zeros(N, dtype=dtype)
    elements['x'] = means[:, 0]
    elements['y'] = means[:, 1]
    elements['z'] = means[:, 2]
    elements['red'] = np.clip(colors[:, 0] * 255, 0, 255).astype(np.uint8)
    elements['green'] = np.clip(colors[:, 1] * 255, 0, 255).astype(np.uint8)
    elements['blue'] = np.clip(colors[:, 2] * 255, 0, 255).astype(np.uint8)
    elements['opacity'] = opacities.flatten()
    elements['scale_0'] = scales[:, 0]
    elements['scale_1'] = scales[:, 1]
    elements['scale_2'] = scales[:, 2]
    elements['rot_0'] = quats[:, 0]
    elements['rot_1'] = quats[:, 1]
    elements['rot_2'] = quats[:, 2]
    elements['rot_3'] = quats[:, 3]
    
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(path)
    print(f"  PLY 已保存: {path} ({N} 点)")


# =====================================================
# Helper: Copy read_write_model.py to local
# =====================================================
def ensure_read_write_model():
    """确保有 COLMAP binary reader"""
    target = WORK_DIR / "read_write_model.py"
    if target.exists():
        return
    
    # 从 gsplat 或其他地方复制
    import importlib
    try:
        spec = importlib.util.find_spec('gsplat')
        if spec and spec.origin:
            gsplat_dir = Path(spec.origin).parent.parent
            src = gsplat_dir / "scripts" / "datasets" / "read_write_model.py"
            if src.exists():
                import shutil
                shutil.copy(src, target)
                print(f"  复制 read_write_model.py from gsplat")
                return
    except:
        pass
    
    # 直接写入
    content = '''# Simplified COLMAP binary reader
import numpy as np, struct, os
from collections import namedtuple

CameraModel = namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
Camera = namedtuple("Camera", ["id", "model", "width", "height", "params"])
BaseImage = namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
Point3D = namedtuple("Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"])

CAMERA_MODELS = {
    0: CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
    1: CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
    2: CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
    3: CameraModel(model_id=3, model_name="RADIAL", num_params=5),
    4: CameraModel(model_id=4, model_name="OPENCV", num_params=8),
    5: CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),
}

def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return np.array(struct.unpack(endian_character + format_char_sequence, data))

def read_cameras_binary(path_to_model_file):
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(fid, 24, "iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            model_name = CAMERA_MODELS[model_id].model_name if model_id in CAMERA_MODELS else "UNKNOWN"
            num_params = CAMERA_MODELS[model_id].num_params if model_id in CAMERA_MODELS else 0
            width = camera_properties[2]
            height = camera_properties[3]
            params = read_next_bytes(fid, num_params * 8, "d" * num_params)
            cameras[camera_id] = dict(id=camera_id, model=model_name, width=width, height=height, params=params)
    return cameras

def read_images_binary(path_to_model_file):
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(fid, 64, "idddddddi")
            image_id = binary_image_properties[0]
            qvec = np.array(binary_image_properties[1:5])
            tvec = np.array(binary_image_properties[5:8])
            camera_id = binary_image_properties[8]
            image_name = ""
            while True:
                current_char = fid.read(1)
                if current_char == b"\\x00" or not current_char:
                    break
                image_name += current_char.decode("ascii", errors="replace")
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            x_y_id_s = read_next_bytes(fid, num_points2D * 24, "ddq" * num_points2D)
            xys = np.column_stack([x_y_id_s[0::3], x_y_id_s[1::3]])
            point3D_ids = np.array(x_y_id_s[2::3], dtype=np.int64)
            images[image_id] = dict(id=image_id, qvec=qvec, tvec=tvec, camera_id=camera_id, name=image_name, xys=xys, point3D_ids=point3D_ids)
    return images

def read_points3D_binary(path_to_model_file):
    points3D = {}
    with open(path_to_model_file, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            binary_point_line_properties = read_next_bytes(fid, 43, "QdddBBBd")
            point3D_id = binary_point_line_properties[0]
            xyz = np.array(binary_point_line_properties[1:4])
            rgb = np.array(binary_point_line_properties[4:7], dtype=np.uint8)
            error = binary_point_line_properties[7]
            track_length = read_next_bytes(fid, 8, "Q")[0]
            track_elems = read_next_bytes(fid, 8 * track_length, "ii" * track_length)
            image_ids = np.array(track_elems[0::2])
            point2D_idxs = np.array(track_elems[1::2])
            points3D[point3D_id] = dict(id=point3D_id, xyz=xyz, rgb=rgb, error=error, image_ids=image_ids, point2D_idxs=point2D_idxs)
    return points3D
'''
    with open(target, 'w') as f:
        f.write(content)
    print(f"  创建 read_write_model.py")


# =====================================================
# Main Pipeline
# =====================================================
def main():
    parser = argparse.ArgumentParser(description="Apple 3DGS Pipeline v4 (Fixed)")
    parser.add_argument('--skip_extract', action='store_true', help='跳过视频抽帧')
    parser.add_argument('--skip_colmap', action='store_true', help='跳过 COLMAP')
    parser.add_argument('--skip_3dgs', action='store_true', help='跳过 3DGS 训练')
    parser.add_argument('--fps', type=int, default=3, help='视频抽帧 FPS')
    parser.add_argument('--max_frames', type=int, default=200, help='最大帧数')
    args = parser.parse_args()
    
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    
    # 确保存在 read_write_model.py
    ensure_read_write_model()
    sys.path.insert(0, str(WORK_DIR))
    global read_cameras_binary, read_images_binary, read_points3D_binary
    from read_write_model import read_cameras_binary, read_images_binary, read_points3D_binary
    
    # Step 1-2: Extract + COLMAP
    if not args.skip_extract:
        if VIDEO_FILE is None:
            print("❌ 未找到视频文件!")
            sys.exit(1)
        
        n = extract_frames(VIDEO_FILE, IMAGE_DIR, fps=args.fps, max_frames=args.max_frames)
        if n < 3:
            print(f"❌ 帧数太少 ({n})，需要至少 3 帧!")
            sys.exit(1)
    
    if not args.skip_colmap:
        run_colmap_feature_extraction()
        run_colmap_matching()
        run_colmap_sfm()
    
    # Step 3: 3DGS Training
    if not args.skip_3dgs:
        train_3dgs_fixed()
    
    print("\n" + "="*60)
    print("✅ Pipeline v4 完成!")
    print(f"   COLMAP 输出: {COLMAP_DIR}")
    print(f"   3DGS 输出:   {OUTPUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
