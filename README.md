# HW3: 基于 3DGS 与 AIGC 的多源资产生成与真实场景融合

全链路 3D 视觉项目：从真实世界多视角重建、AIGC文本/单图生成，到统一场景融合渲染。

## 项目概述

三种不同的技术路径生成三个独立3D物体模型，统一插入Garden场景中实现360度漫游渲染。

| 组件 | 技术路线 | 输入 | 训练步数 | 最终高斯球数 |
|------|----------|------|----------|-------------|
| 物体A | COLMAP + 3DGS | 环绕视频(148张) | 3,000 | 988 |
| 物体B | DreamFusion (SDS) | 文本: "a glazed donut" | 1,522 | 50,000 PCD |
| 物体C | Zero123 | 单张照片 | 549 | 50,000 PCD |
| 背景 | Garden 3DGS | Mip-NeRF 360 (185张) | 15,000 | 20,000 |

## 文件结构

```
HW3/
├── README.md                 # 本文件
├── .gitignore                # Git忽略规则
├── report/                   # LaTeX技术报告
│   ├── main.tex
│   └── figures/
├── technical_report.md       # 技术报告(Markdown)
├── *.py                      # 核心脚本
├── results/                  # 最终结果 (不上传GitHub)
│   ├── report.pdf            # 编译好的报告PDF
│   ├── ply_models/           # 最终PLY模型文件
│   ├── videos/               # 漫游视频
│   ├── weights/              # 模型权重 (上传Google Drive)
│   └── report_figures/       # 报告图片
```

## 核心脚本说明

| 脚本 | 功能 |
|------|------|
| `train_3dgs_object_a.py` | 训练物体A的3DGS模型 |
| `run_colmap_a_v2.py` | COLMAP稀疏重建 |
| `prune_3dgs_with_masks.py` | 前景/背景分离 |
| `scene_fusion_pipeline.py` | 场景融合管线 |
| `merge_and_render_v36.py` | 融合渲染 (最终版) |
| `flythrough_renderer.py` | 漫游视频渲染 |
| `export_mesh_v3.py` | threestudio模型导出 |
| `render_3dgs_video.py` | 3DGS视频渲染 |

## 最终结果

- **融合场景PLY**: `results/ply_models/merged_scene_v36.ply` (3.3 MB, 60,000高斯球)
- **漫游视频**: `results/videos/roaming_final_v36.mp4` (4.7 MB, 1280×720, 15s, 24fps)
- **技术报告**: `results/report.pdf`

## 权重下载

模型权重托管在 Google Drive: [链接待更新]

| 模型 | 文件 | 大小 |
|------|------|------|
| Donut DreamFusion | `donut_dreamfusion.ckpt` | 193 MB |
| Apple Zero123 | `apple_zero123.ckpt` | 13 MB |
| Garden 3DGS | `garden_3dgs.pt` | 1.1 MB |
| 物体A 3DGS | `object_a_3dgs.pt` | 239 KB |

## 依赖环境

- Python 3.10+
- gsplat (3D Gaussian Splatting)
- COLMAP (SfM)
- threestudio (DreamFusion / Zero123)
- PyTorch, CUDA

## 参考资料

- Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering", SIGGRAPH 2023
- Poole et al., "DreamFusion: Text-to-3D using 2D Diffusion", ICLR 2023
- Liu et al., "Zero-1-to-3: Zero-shot One Image to 3D Object", ICCV 2023
- Barron et al., "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields", CVPR 2022
