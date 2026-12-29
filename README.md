# PCB 电路板缺陷检测与 ONNX 轻量化部署系统

基于 **YOLOv8n + ONNX Runtime** 的轻量级 PCB 工业表面缺陷检测与跨平台推理最小闭环工程。  
核心设计：**云端 GPU 高效训练 + 零 PyTorch 依赖的纯 OpenCV/NumPy ONNX 推理管线**，所有预处理（`letterbox`）、张量排布（`NCHW`）与后处理（`NMS` + 坐标反变换）均可 **1:1 直接映射至 C++ / TensorRT 边缘端代码**。

---

## 1. 检测效果展示（纯 OpenCV + ONNX Runtime 推理输出）

| 缺孔 (`missing_hole`) | 短路 (`short`) | 开路 (`open_circuit`) |
| :---: | :---: | :---: |
| ![missing_hole](assets/results/det_missing_hole.jpg) | ![short](assets/results/det_short.jpg) | ![open_circuit](assets/results/det_open_circuit.jpg) |

---

## 2. 实验指标（PKU-Market-PCB 验证集）

- **数据集规模**：693 张高分辨率 PCB 图像（约 `3034×1586`），共 2,953 个缺陷标注框，按 `8:2` 固定随机种子（`seed=42`）划分为训练集 **555 张**、验证集 **138 张（584 个缺陷实例）**。
- **训练配置**：`YOLOv8n`（3.13M 参数，8.6 GFLOPs），`imgsz=640`，`epochs=100`，`batch=16`，`AdamW`。

### 各类别精度明细
| 缺陷类别 | 英文标识 | 验证集实例数 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **整体平均** | **`all`** | **584** | **93.0%** | **86.0%** | **91.2%** | **46.7%** |
| 缺孔 | `missing_hole` | 168 | 99.6% | 99.4% | **100.0%** | 57.6% |
| 短路 | `short` | 76 | 98.6% | 95.6% | **96.9%** | 47.8% |
| 开路 | `open_circuit` | 89 | 89.4% | 85.4% | **90.6%** | 44.3% |
| 余铜 | `spurious_copper` | 122 | 92.3% | 83.6% | **90.6%** | 45.6% |
| 鼠咬 | `mouse_bite` | 79 | 92.8% | 81.0% | **88.2%** | 45.1% |
| 杂铜/毛刺 | `spur` | 50 | 85.5% | 70.7% | **81.2%** | 39.6% |

### 训练收敛曲线与 PR 曲线
| 训练损失与 mAP 收敛曲线 | Precision-Recall 曲线 |
| :---: | :---: |
| ![results](assets/metrics/results.svg) | ![pr_curve](assets/metrics/BoxPR_curve.svg) |

---

## 3. ONNX 轻量化导出与工程加速对比

在多核服务器或边缘芯片上，ONNX Runtime 默认开启全核线程池容易引发严重的线程争抢（Thread Contention）。本项目在 `scripts/infer_onnx.py` 中启用了 `ORT_ENABLE_ALL` 图算子融合并将 `intra_op_num_threads` 约束为 `4`，在纯 CPU 上实现了 **6.8 倍实时提速**：

| 模型格式 | 推理后端 | 权重体积 | 输入尺寸 | 平均延迟 (ms) | 中位延迟 (ms) | 吞吐率 (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `best.pt` | PyTorch CUDA (`RTX 4090 D`) | 6.21 MB | `640×640` | 0.90 ms | - | ~1111 FPS |
| `best.onnx` | ONNX Runtime CPU（默认线程） | 12.11 MB | `640×640` | 205.20 ms | 195.51 ms | 4.9 FPS |
| **`best.onnx`** | **ONNX Runtime CPU（`ORT_ENABLE_ALL` + 4 线程）** | **12.11 MB** | **`640×640`** | **30.21 ms** | **29.90 ms** | **33.1 FPS** |

### C++ 部署张量接口契约（Opset 12，静态 Shape，已算子简化 `262 -> 234` 节点）
- **输入张量 (`images`)**：`float32 [1, 3, 640, 640]`，`RGB` 通道，`0.0 ~ 1.0` 归一化，`letterbox` 灰边填充 `(114, 114, 114)`。
- **输出张量 (`output0`)**：`float32 [1, 10, 8400]`，转置为 `[8400, 10]` 后每行格式为 `[cx, cy, w, h, score_cls0, ..., score_cls5]`。

---

## 4. 目录结构

```text
├── assets/
│   ├── metrics/            # 训练收敛曲线 (SVG)、PR/F1 曲线、混淆矩阵与 results.csv
│   ├── results/            # ONNX Runtime 纯 OpenCV 推理可视化结果图
│   └── samples/            # 附带测试样图（克隆仓库后可直接测推理）
├── configs/
│   └── pcb.yaml            # 数据集类别定义
├── scripts/
│   ├── check_env.py        # 环境与 GPU 自检脚本
│   ├── download_data.py    # 国内镜像双通道断点续传下载脚本
│   ├── prepare_data.py     # Pascal VOC / YOLO 格式自动转换与 8:2 划分
│   ├── train.py            # YOLOv8n 基线训练入口
│   ├── export_onnx.py      # 导出静态 ONNX、算子简化与张量形状校验
│   └── infer_onnx.py       # 纯 OpenCV+NumPy ONNX 推理与延迟基准测试
├── weights/                # 存放从 GitHub Releases (v1.0.0) 下载的 best.onnx / best.pt
├── requirements.txt
└── README.md
```

---

## 5. 快速复现指南

### A. 仅运行本地 ONNX 推理与测速（无需 PyTorch / 无需 GPU）

由于仓库 `.gitignore` 忽略了权重文件，克隆仓库后请先从 [GitHub Releases (`v1.0.0`)](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/tag/v1.0.0) 下载模型权重放入 `weights/` 目录：
- [`best.onnx`](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/download/v1.0.0/best.onnx)（约 12.1 MB，本地推理必需）
- [`best.pt`](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/download/v1.0.0/best.pt)（约 6.2 MB，如需重新导出 ONNX 或微调训练）

```bash
# 1. 下载 ONNX 权重（Windows PowerShell / Linux / macOS 通用）
curl -L -o weights/best.onnx https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/download/v1.0.0/best.onnx

# 2. 安装轻量推理依赖并运行
pip install onnxruntime opencv-python numpy
python scripts/infer_onnx.py \
  --model weights/best.onnx \
  --image assets/samples/sample_missing_hole.jpg \
  --save outputs/result.jpg \
  --threads 4
```

### B. 从零复现云端训练与 ONNX 导出
```bash
pip install -r requirements.txt
python scripts/check_env.py
python scripts/download_data.py --out /root/autodl-tmp/raw_pcb --workers 4
python scripts/prepare_data.py --src /root/autodl-tmp/raw_pcb --dst datasets/pcb --val-ratio 0.2
python scripts/train.py --epochs 100 --batch 16 --imgsz 640
python scripts/export_onnx.py --weights weights/best.pt --imgsz 640
```

---

## 6. 后续工程演进路线
- [x] 完成 PKU-Market-PCB 数据管线、YOLOv8n 基线训练与评估（`mAP@0.5 = 91.2%`）
- [x] 完成 Opset 12 ONNX 导出及脱离 PyTorch 的纯 OpenCV/NumPy 推理闭环（CPU `30.2 ms / 33.1 FPS`）
- [ ] 基于 `ONNX Runtime C++ API` + `OpenCV C++` 1:1 移植 `scripts/infer_onnx.py`（`CMake` 构建）
- [ ] 引入 `FP16` / `INT8` 量化与边缘板卡（Jetson / RK3588）实测对比
