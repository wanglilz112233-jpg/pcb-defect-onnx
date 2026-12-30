# PCB 电路板缺陷检测与 C++17 ONNX 轻量化部署系统 (v2.0)

[![C++ ONNX Runtime Build & Smoke Test](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/actions/workflows/cpp-build.yml/badge.svg)](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/actions/workflows/cpp-build.yml)
[![Release v2.0.0](https://img.shields.io/github/v/release/wanglilz112233-jpg/pcb-defect-onnx)](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/tag/v2.0.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wanglilz112233-jpg/pcb-defect-onnx/blob/main/notebooks/colab_train_v2_ablation.ipynb)

基于 **YOLOv8n + ONNX Runtime (Python & C++17)** 的工业 PCB 表面微小缺陷检测与跨平台边缘部署闭环工程。  
核心演进（**v1.0 → v2.0**）：
1. **云端 GPU 基线训练 + 静态 ONNX 算子简化导出**（`PKU-Market-PCB` 整图直推基线 `mAP@0.5 = 91.3%`）；
2. **高清大图滑窗切片与“训练-推理尺度失配”实证分析 + 原生 `640×640` 离线切片重训**（在完全相同的 **138 张 `3034×1586` 完整原图统考口径**下，将整板 `mAP@0.5` 从 **`91.3%` 提升至 `96.4%`**，`Recall` 从 `87.5%` 提升至 `96.2%`）；
3. **轻量化架构 `YOLOv8n-P2-Lite + NWD Loss` 初步实验与双数据集验证**（新增 `160×160` `P2` 特征头并裁剪 `P5` 层，**ONNX 体积 `12.11 MB → 4.19 MB`**；在 PKU 上 `spur` 与 `mAP@0.5:0.95` 略有提升但整体 `mAP@0.5` 略低于切片基线，在 `DeepPCB` 上全面弱于基线——**目前尚不能证明该改进有效**，见第 4 节分析）；
4. **零 Python/PyTorch 依赖的原生 C++17 独立可执行程序 (`pcb_infer.exe`)**（动态兼容 `8,400` 与 `33,600` 锚框模型，与 Python 端达到 **0 像素坐标误差 / 0.000 置信度误差**，GitHub Actions 全自动编译发版）。

---

## 1. 检测效果展示

| 缺孔 (`missing_hole`) | 短路 (`short`) | 开路 (`open_circuit`) |
| :---: | :---: | :---: |
| ![missing_hole](assets/results/det_missing_hole.jpg) | ![short](assets/results/det_short.jpg) | ![open_circuit](assets/results/det_open_circuit.jpg) |

---

## 2. 基线实验指标（PKU-Market-PCB 验证集）

- **数据集规模**：693 张高分辨率 PCB 图像（`3034×1586`），共 2,953 个缺陷标注框，按 `8:2` 固定随机种子（`seed=42`）划分为训练集 **555 张**、验证集 **138 张（584 个缺陷实例）**。
- **训练配置**：`YOLOv8n`（3.13M 参数，8.6 GFLOPs），`imgsz=640`，`epochs=100`，`batch=16`，`AdamW`。

| 缺陷类别 | 英文标识 | 验证集实例数 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **整体平均** | **`all`** | **584** | **93.0%** | **86.0%** | **91.2%** | **46.7%** |
| 缺孔 | `missing_hole` | 168 | 99.6% | 99.4% | **100.0%** | 57.6% |
| 短路 | `short` | 76 | 98.6% | 95.6% | **96.9%** | 47.8% |
| 开路 | `open_circuit` | 89 | 89.4% | 85.4% | **90.6%** | 44.3% |
| 余铜 | `spurious_copper` | 122 | 92.3% | 83.6% | **90.6%** | 45.6% |
| 鼠咬 | `mouse_bite` | 79 | 92.8% | 81.0% | **88.2%** | 45.1% |
| 杂铜/毛刺 | `spur` | 50 | 85.5% | 70.7% | **81.2%** | 39.6% |

| 训练损失与 mAP 收敛曲线 | Precision-Recall 曲线 |
| :---: | :---: |
| ![results](assets/metrics/results.svg) | ![pr_curve](assets/metrics/BoxPR_curve.svg) |

---

## 3. v2.0 高清大图滑窗切片与“尺度失配”对照实验

从基线指标可见，`3034×1586` 高清原图直接压缩至 `640×640`（缩放比 `0.211`）时，细小毛刺（`spur`）与鼠咬（`mouse_bite`）特征严重受损。但在引入 SAHI（Slicing Aided Hyper Inference）滑窗切片时，我们通过对照实验揭示了一个极易被忽视的工业落地陷阱——**训练-推理尺度与长宽比双重失配（Scale & Aspect-Ratio Mismatch）**：

![v2_slicing_comparison](assets/results/v2_slicing_comparison.jpg)

### 三组推理策略实测对比（`3034×1586` 测试样图，本地 CPU 4 线程）

| 推理策略 | 窗口尺寸与重叠率 | 推理窗口数 | CPU 中位延迟 | 检出框数（真阳性 / 误报） | 真实缺陷平均置信度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1) v1.0 整图直推基线** (`--mode full`) | `3034×1586` 整图 | `1` | **22.07 ms** | `3`（**3 真 / 0 误报**） | `0.755` (`0.774, 0.774, 0.716`) |
| **2) 盲目小块切片** (`--mode tile`) | `640×640`, `overlap=0.20` | `18` | 408.09 ms | `19`（**0 真 / 19 误报**） | 失效（大量误报正常走线） |
| **3) v2.0 保长宽比多尺度融合** (`--mode fusion`) | 全图 + `2048×1080` (`2×2`, `overlap=0.25`) | `5` | **111.86 ms** | `3`（**3 真 / 0 误报**） | **`0.830`** (`0.868, 0.815, 0.808`, **+7.5%**) |

### 现象机理分析与工程对策
1. **为什么盲目切 `640×640` 会引发误报风暴？**  
   基线模型在整张 `3034×1586` 图像（`letterbox` 后有效区域为 `640×335`，上下带灰边）上训练，焊盘直径仅约 `12 px`。若推理时直接输入 `640×640` 原生裁剪块，局部铜线宽度被突然放大 **4.7 倍** 且长宽比变为 `1:1`，完全超出卷积核训练时的感受野尺度分布，导致正常焊盘与走线被误判为 `short` / `spurious_copper`。
2. **不重训权重下的最优解（`scripts/infer_sliced_onnx.py`）**：  
   采用与原图同长宽比（`~1.9:1`）的 `2048×1080` `2×2` 重叠滑窗联合全图推理（共 5 窗口），在保持 `letterbox` 几何分布一致的同时提供约 `1.5×` 局部细节增益；并设计 **按类别全局 NMS (`IoU >= 0.45`) + 小框包含率抑制 (`IoS >= 0.75`)**，彻底消除切缝边缘半截残框。
3. **原生小切片重训支持（`scripts/slice_dataset.py`）**：  
   若需彻底释放 `640×640` 原生分辨率对亚毫米级毛刺（`spur`）的检出上限，仓库配套提供了离线训练集切块脚本（支持边缘截断框面积比过滤 `--min-area-ratio 0.35` 与纯背景铜线负样本控比采样 `--neg-ratio 0.15`）。

---

## 4. 原生 `640×640` 切片重训、`P2-Lite + NWD` 轻量化改进与双数据集实测

针对整图压缩导致亚毫米级毛刺（`spur`）与鼠咬（`mouse_bite`）漏检的核心痛点，我们进一步完成了**离线 `640×640` 切片重训**，并设计了面向微小缺陷的 **`YOLOv8n-P2-Lite + NWD Loss`** 轻量化改进方案：
- **增细节 + 砍冗余 (`configs/yolov8n_p2_lite.yaml`)**：新增 `stride=4` (`160×160`) 的 `P2` 浅层特征融合头保留铜线边缘微米级毛刺纹理；同时针对 PCB 表面不存在超大目标的先验，直接裁剪占原网 60% 以上参数量的 `P5/32` (`20×20`, 1024 通道) 重型分支，使 **ONNX 模型体积从 `12.11 MB` 压缩至 `4.19 MB`（减少 `65.4%` 参数存储开销）**；
- **微小目标损失 (`NWD Loss`)**：引入像素级归一化高斯 Wasserstein 距离与 `CIoU` 混合回归损失（`alpha=0.5, C=12.8 px`），缓解数像素级微小框在微弱偏移下 `IoU` 梯度骤降的问题。

### A. 数据集 1：`PKU-Market-PCB` 138 张完整原图（`3034×1586`）同口径统考对比
> **严格公平评测口径（`scripts/eval_full_board.py`）**：所有切片重训模型均**不在碎片验证集上自评**，而是统一回到原始未切片的 **138 张 `3034×1586` 完整验证集（584 个真框）** 上执行 `640×640` (`overlap=0.25`) 滑窗推理 + 全局 `NMS/IoS` 回拼算分（完整明细见 [`ablation_full_board_report.md`](assets/metrics/ablation_full_board_report.md)）：

| 模型与训练/推理方案 | ONNX 体积 | Precision | Recall | **mAP@0.5 (`all`)** | **mAP@0.5:0.95** | `spur` (毛刺) mAP@0.5 | `mouse_bite` mAP@0.5 | `open_circuit` mAP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline**: v1.0 整图直缩 `640` (`YOLOv8n`) | `12.11 MB` | 93.8% | 87.5% | `91.3%` | `45.7%` | `82.5%` | `85.4%` | `91.2%` |
| **Exp 1**: 原生 `640×640` 切片重训 (`YOLOv8n`) | `12.11 MB` | **97.0%** | **96.2%** | **`96.4%`** (+5.1%) | `52.7%` (+7.0%) | `92.6%` (+10.1%) | **`98.2%`** (+12.8%) | `99.2%` |
| **Exp 4**: 原生 `640×640` 切片 + **`P2-Lite + NWD`** | **`4.19 MB` (-65.4%)** | 95.2% | 95.7% | **`95.9%`** (+4.6%) | **`53.6%` (+7.9%)** | **`94.2%` (+11.7%)** | `96.6%` (+11.2%) | **`99.3%`** |

### B. 颈部 `Grad-CAM` 与局部 ROI 特写对比（`.pt` 反向传播梯度加权）
在这张样图上，切片 `YOLOv8n` 在顶边多报了 1 个低分框（`0.28`），`P2-Lite + NWD` 没有。ROI 特写里右列热力集中在缺孔焊盘上；但**整板热力图 (b) 右列在大片背景铜箔上也有强响应，且有明显的滑窗分块痕迹**，不能解读为“注意力更集中”。单张样图也不具统计意义，仅供定性参考：

![fig_gradcam_ablation](assets/results/fig_gradcam_ablation.jpg)

### C. 数据集 2：`DeepPCB`（线阵工业相机二值化图像，官方 `1,000 训练 / 500 测试`）跨模态泛化验证
为验证轻量化架构在不同成像传感器下的泛化能力，我们在 **DeepPCB** 官方 500 张测试集（共 **3,140 个真实缺陷框**）上进行同口径评测：

| 数据集与模型方案 | ONNX 体积 | Precision | Recall | **mAP@0.5 (`all`)** | `open` | `short` | `mousebite` | `spur` | `copper` | `pin_hole` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeepPCB`: `YOLOv8n` Baseline | `12.11 MB` | **95.4%** | **94.5%** | **`97.2%`** | 98.1% | 92.5% | 98.1% | 97.4% | 99.1% | 97.8% |
| `DeepPCB`: **`YOLOv8n-P2-Lite + NWD`** | **`4.19 MB` (-65.4%)** | 94.8% | 93.1% | **`96.5%`** | 97.5% | 91.4% | 97.0% | 96.9% | 97.9% | **`98.4%`** |

> **如实结论（当前证据能支持什么、不能支持什么）**
> - **能支持**：原生 `640×640` 切片重训在同一份 138 张整图上把 `mAP@0.5` 从 `91.3%` 提到 `96.4%`、`Recall` 从 `87.5%` 提到 `96.2%`，幅度大、各类一致，是目前最可靠的改进。
> - **不能支持**：`P2-Lite + NWD` 的有效性。PKU 上它的整体 `mAP@0.5` 反而比切片基线低 `0.5%`；`spur +1.6%` 只对应 50 个实例（不到 1 个框的差异）；`DeepPCB` 上 `mAP@0.5` 低 `0.7%`、`mAP@0.5:0.95` 低 **`5.2%`**。每组只跑了 1 次、未做多种子重复，也未跑单变量消融（`+P2-Lite only` / `+NWD only`），无法区分两个模块各自的作用。
> - **体积 vs 速度**：`P2-Lite` 存储体积降 `65.4%`，但因增加了 `160×160` 高分特征卷积，推理反而更慢（L4 整板 `193.6 ms` vs `163.5 ms`；本机 CPU `C++ 1118 ms` vs `498 ms`）。

---

## 5. C++17 独立部署与逐像素精度对齐校验

为满足工业产线工控机**零 Python / 零 PyTorch 依赖**的部署要求，`cpp/` 目录使用标准 **C++17 + OpenCV + ONNX Runtime C++ API** 完整实现了单图与滑窗融合两套推理管线（`CMake` 构建，支持 Windows MSVC 与 Linux GCC）。

### Python vs C++17 跨语言精度与本地 CPU 性能对比

| 推理语言与后端 | 运行模式 | 端到端中位耗时 (CPU 4 线程) | 吞吐帧率 | 检出框 1 (`conf` / `bbox`) | 检出框 2 (`conf` / `bbox`) | 检出框 3 (`conf` / `bbox`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (`onnxruntime`) | `full` (1 窗口) | **22.07 ms** | 45.3 FPS | `0.774` `[2083,576,2133,626]` | `0.774` `[2641,474,2700,537]` | `0.716` `[1339,737,1398,798]` |
| **C++17 (`pcb_infer.exe`)** | `full` (1 窗口) | **25.57 ms** | **39.1 FPS** | `0.774` `[2083,576,2133,626]` | `0.774` `[2641,474,2700,537]` | `0.716` `[1339,737,1398,798]` |
| Python (`onnxruntime`, `best.onnx`) | `fusion` (5 窗口) | **111.86 ms** | 8.9 FPS | `0.868` `[2644,478,2696,532]` | `0.815` `[1339,742,1394,800]` | `0.808` `[2079,577,2134,625]` |
| **C++17 (`pcb_infer.exe`, `best.onnx`)** | `fusion` (5 窗口) | **128.34 ms** | **7.8 FPS** | `0.868` `[2644,478,2696,532]` | `0.815` `[1339,742,1394,800]` | `0.808` `[2079,577,2134,625]` |
| Python (`onnxruntime`, `P2-Lite+NWD 4.19MB`) | `tile 640` (18 窗口) | **946.60 ms** | 1.1 FPS | `0.852` `[1335,738,1397,804]` | `0.820` `[2072,571,2139,629]` | `0.817` `[2642,474,2702,537]` |
| **C++17 (`pcb_infer.exe`, `P2-Lite+NWD 4.19MB`)** | `tile 640` (18 窗口) | **1117.66 ms** | **1.0 FPS** | `0.852` `[1335,738,1397,804]` | `0.820` `[2072,571,2139,629]` | `0.817` `[2642,474,2702,537]` |

> **对齐结论**：无论是在 `8,400` 锚框的原版模型，还是在 `33,600` 锚框、18 个 `640×640` 滑窗拼接（单张大图累计解码 **604,800 个候选锚框**）的 `P2-Lite + NWD` 轻量化模型上，C++17 可执行程序检出的类别、置信度（**误差 `0.000`**）及边界框像素坐标（**误差 `0 px`**）与 Python 端均 **100% 严格一致**。

### 张量接口契约（Opset 12，静态 Shape）
- **输入张量 (`images`)**：`float32 [1, 3, 640, 640]`，`RGB` 通道，`0.0 ~ 1.0` 归一化，`letterbox` 灰边填充 `(114, 114, 114)`。
- **输出张量 (`output0`)**：原版架构为 `float32 [1, 10, 8400]`，`P2-Lite` 架构为 `float32 [1, 10, 33600]`（C++ 端动态解析通道与锚框维度，无需改代码直接通用）。

---

## 6. 目录结构

```text
├── .github/workflows/
│   └── cpp-build.yml       # GitHub Actions: 自动编译 Windows C++ 可执行包并执行双模式冒烟测试
├── assets/
│   ├── metrics/            # 训练收敛曲线 (SVG)、PR/F1 曲线、混淆矩阵与 results.csv
│   ├── results/            # 推理可视化结果图与 v2_slicing_comparison.jpg 尺度对照实验图
│   └── samples/            # 附带 3034x1586 高清测试样图（克隆仓库后可直接测推理）
├── configs/
│   ├── pcb.yaml                 # PKU-Market-PCB (面阵彩色 3034x1586) 6 类缺陷配置
│   ├── deeppcb.yaml             # DeepPCB (线阵二值 640x640, 1000/500 官方划分) 第 2 基准数据集配置
│   ├── yolov8n_p2.yaml          # 四检测头 (P2..P5) 高分辨率小目标网络配置
│   └── yolov8n_p2_lite.yaml     # 轻量化 P2..P4 微小缺陷专用配置（新增 160x160 P2 头 + 裁剪冗余 P5，减参 ~65%）
├── cpp/
│   ├── CMakeLists.txt           # 跨平台 C++17 CMake 构建脚本（自动拷贝 Windows 运行时 DLL）
│   └── src/main.cpp             # 零 Python 依赖的 C++17 ONNX Runtime 单图/滑窗融合推理引擎
├── notebooks/
│   └── colab_train_v2_ablation.ipynb # Google Colab 免费 T4 一键防断连重训、双数据集验证与 Grad-CAM 工作流
├── scripts/
│   ├── check_env.py             # 环境与 GPU 自检脚本
│   ├── download_data.py         # 海外 Colab (HuggingFace 直连) + 国内双源自适应高速下载脚本
│   ├── prepare_data.py          # PKU-Market-PCB 格式自动转换与 8:2 划分
│   ├── prepare_deeppcb.py       # DeepPCB 官方仓库一键拉取与 1000/500 标准 YOLO 转换脚本
│   ├── slice_dataset.py         # 高清大图训练集离线 640x640 滑窗切块与负样本控比脚本
│   ├── train.py                 # 支持 Google Drive 断点续训及 P2-Lite / NWD Loss 切换的训练入口
│   ├── eval_full_board.py       # 支持 PKU 整图滑窗回拼与 DeepPCB 双预设的公平 mAP 评测器
│   ├── paper_visualize.py       # 论文级对比配图生成器 (.pt 真实 Grad-CAM / .onnx 共享色标响应图 + ROI 局部特写)
│   ├── export_onnx.py           # 导出静态 ONNX、算子简化与张量形状校验
│   ├── infer_onnx.py            # 纯 OpenCV+NumPy 单图 ONNX 推理基线脚本
│   └── infer_sliced_onnx.py     # 保长宽比多尺度滑窗融合推理与三联对照实验脚本
├── weights/                # 存放从 GitHub Releases 下载的 best.onnx / best.pt
├── requirements.txt
└── README.md
```

---

## 7. 快速复现指南

### A. 直接运行免安装 Windows C++ 可执行程序（无需安装 Python / VS / OpenCV）

前往 [GitHub Releases (`v2.0.0`)](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/tag/v2.0.0) 下载 `pcb_infer_win64.zip` 与 `best.onnx`：

```powershell
# 1. 下载模型权重与免安装 C++ 绿色包（Windows PowerShell）
mkdir -Force weights, cpp\dist | Out-Null
curl.exe -L -o weights\best.onnx https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/download/v2.0.0/best.onnx
curl.exe -L -o cpp\dist\pcb_infer_win64.zip https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/download/v2.0.0/pcb_infer_win64.zip
Expand-Archive -Path cpp\dist\pcb_infer_win64.zip -DestinationPath cpp\dist -Force

# 2. 运行 C++ 单图极速模式 (~39 FPS)
cpp\dist\pcb_infer.exe --model weights\best.onnx --image assets\samples\sample_missing_hole.jpg --mode full --save outputs\cpp_full.jpg --threads 4

# 3. 运行 C++ 全图+2048x1080 滑窗融合高置信度模式
cpp\dist\pcb_infer.exe --model weights\best.onnx --image assets\samples\sample_missing_hole.jpg --mode fusion --tile-w 2048 --tile-h 1080 --overlap 0.25 --save outputs\cpp_fusion.jpg --threads 4
```

### B. 运行 Python 滑窗融合推理与尺度失配对照实验（无需 PyTorch / GPU）

```bash
pip install onnxruntime opencv-python-headless numpy

# 运行保长宽比滑窗融合推理
python scripts/infer_sliced_onnx.py \
  --model weights/best.onnx \
  --image assets/samples/sample_missing_hole.jpg \
  --mode fusion \
  --save outputs/v2_fusion.jpg

# 一键复现三组尺度对照实验并生成对比大图
python scripts/infer_sliced_onnx.py \
  --model weights/best.onnx \
  --image assets/samples/sample_missing_hole.jpg \
  --compare-out assets/results/v2_slicing_comparison.jpg
```

### C. 从源码自行编译 C++ 推理引擎（CMake）

```bash
cmake -B cpp/build -S cpp -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime \
  -DOpenCV_DIR=/path/to/opencv/build
cmake --build cpp/build --config Release --parallel
```

### D. Google Colab 免费 T4 零成本切片重训与 `P2-Lite + NWD` 消融实验

点击仓库顶部的 **[Open in Colab](https://colab.research.google.com/github/wanglilz112233-jpg/pcb-defect-onnx/blob/main/notebooks/colab_train_v2_ablation.ipynb)** 徽章即可一键打开完整防断连工作流：
1. **本地 SSD 极速切块 + Google Drive 实时断点续训**：数据集高速拉取至 `/content/` 本地 SSD 并切分为原生 `640×640` 子图，训练存档实时写入 Google Drive，断连重连后通过 `--auto-resume` 自动从 `last.pt` 无缝续训；
2. **四组可插拔消融实验矩阵**（专攻 `spur` 与 `mouse_bite` 微小缺陷）：
   - `Exp1`: `YOLOv8n` 原生 `640×640` 切片重训（`--arch baseline --loss ciou`，消除尺度失配误报）
   - `Exp2`: `+ P2-Lite` 轻量化高分头（`--arch p2_lite --loss ciou`，新增 `160×160` 浅层特征头并裁剪冗余 `P5` 层，减参约 **65%**）
   - `Exp3`: `+ NWD Loss` 微小目标损失（`--arch baseline --loss nwd`，归一化高斯 Wasserstein 距离混合损失）
   - `Exp4`: `+ P2-Lite + NWD Loss` 完整改进模型（`--arch p2_lite --loss nwd`）
3. **138 张完整大图同口径公平统考（`scripts/eval_full_board.py`）**：所有切片训练模型均回到原始 138 张 `3034×1586` 未切片验证集（584 个真框）上执行 `640×640` 滑窗回拼评测，输出严谨可对比的论文 Markdown 指标表，导出的静态 ONNX 可直接无缝接入 `cpp/dist/pcb_infer.exe`（动态兼容 `8,400` 与 `33,600` 锚框输出）；
4. **第 2 基准数据集 `DeepPCB` 泛化验证（`scripts/prepare_deeppcb.py`）**：在 Colab Notebook 第 8~10 步一键拉取官方 `DeepPCB`（1,500 张 `640×640` 线阵相机二值化图像，严格遵循官方 `trainval=1,000 / test=500` 划分并自动剔除 `_temp.jpg` 无缺陷模板），验证模型跨传感器模态的泛化性能；
5. **论文级热力图与 ROI 局部特写对比配图（`scripts/paper_visualize.py`）**：传入 `.pt` 权重时自动挂载反向传播梯度钩子绘制颈部 **真实 Grad-CAM**，传入 `.onnx` 权重时绘制共享色标归一化 **检测头置信度响应图**，并自动截取高分/差异缺陷生成局部放大特写：

![v2_paper_heatmap_comparison](assets/results/v2_paper_heatmap_comparison.jpg)

```bash
# 本地零 PyTorch 生成共享色标响应图 + ROI 局部特写对比图
python scripts/paper_visualize.py \
  --image assets/samples/sample_missing_hole.jpg \
  --model-a weights/best.onnx --mode-a full --label-a "Baseline: Full-Image 640" \
  --model-b weights/best.onnx --mode-b fusion --label-b "Ours: Aspect-Preserving Fusion" \
  --out assets/results/v2_paper_heatmap_comparison.jpg
```

---

## 8. 工程与科研演进路线
- [x] **v1.0**：完成 PKU-Market-PCB 数据管线、YOLOv8n 基线训练（`mAP@0.5 = 91.2%`）与纯 CPU ONNX 推理加速（`4 线程` 提速 `6.8×`）
- [x] **v2.0**：完成高清大图保长宽比滑窗融合推理（`NMS + IoS`）、训练-推理尺度失配对照实验及离线切块脚本
- [x] **v2.0**：完成零 Python 依赖的 **C++17 (`OpenCV + ONNX Runtime C++`)** 独立部署与 GitHub Actions 自动编译发版（与 Python 逐像素 `0` 误差对齐）
- [x] **v2.1**：完成原生 `640×640` 切片重训（整图统考 `mAP@0.5` **`91.3% → 96.4%`**）、`DeepPCB` 双数据集管线、`Grad-CAM` 可视化；`P2-Lite + NWD` 已跑通但尚未证明有效
- [ ] **下一步**：补齐单变量消融（`+P2-Lite only` / `+NWD only`）、每组 3 个随机种子取均值±标准差、确认 NWD 补丁在当前 Ultralytics 版本下确实生效，再决定改进方向
