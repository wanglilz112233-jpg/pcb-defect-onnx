# PCB 电路板缺陷检测与 C++17 ONNX 轻量化部署系统 (v3.0)

[![C++ ONNX Runtime Build & Smoke Test](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/actions/workflows/cpp-build.yml/badge.svg)](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/actions/workflows/cpp-build.yml)
[![Release v3.0.0](https://img.shields.io/github/v/release/wanglilz112233-jpg/pcb-defect-onnx)](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/tag/v3.0.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wanglilz112233-jpg/pcb-defect-onnx/blob/main/notebooks/colab_step2_ablation_v3.ipynb)

基于 **YOLOv8n + ONNX Runtime (Python & C++17)** 的工业 PCB 表面微小缺陷检测与跨平台边缘部署闭环工程。  
核心演进（**v1.0 → v3.0**）：
1. **云端 GPU 基线训练 + 静态 ONNX 算子简化导出**（`PKU-Market-PCB` 整图直推基线 `mAP@0.5 = 91.3%`）；
2. **高清大图滑窗切片与“训练-推理尺度失配”实证分析 + 原生 `640×640` 离线切片重训**（在完全相同的 **138 张 `3034×1586` 完整原图统考口径**下，将整板 `mAP@0.5` 从 **`91.3%` 提升至 `96.4%` (`seed=0`)**，`Recall` 从 `87.5%` 提升至 `96.2%`）；
3. **主模型确定为纯结构轻量化架构 `Exp 2 (SPD-PConv-SlimP5 + CIoU)`，并完成 Phase A 3 种子稳健性、现代轻量 YOLO 横向 SOTA 对比与三组件内部阶梯拆解消融**：针对 v2 探索版 `P2-Lite` 增加第 4 检测头导致锚框暴涨至 `33,600`、CPU 耗时翻倍的瓶颈，设计 **Space-to-Depth (`SPD`) 无损 `P2` 细节折叠注入 + `C2f_PConv` 部分卷积颈部 + 通道减半 `Slim-P5`**（保持 `8,400` 极速锚框，**ONNX 体积压缩 `40.7%`：`12.11 MB → 7.18 MB`**，本机 4 线程 Python ORT 18 窗耗时降低 `12.4%`、C++17 单窗耗时降低 `11.5%`（`26.45 → 23.41 ms`）、18 窗耗时降低 `9.9%`（`486.00 → 437.82 ms`））。在 `PKU-Market-PCB` 138 张原图 18 窗统考的 3 种子重复实验中，主模型 `Exp 2` 达到 **`mAP@0.5 = 98.12 ± 0.52%`（相对 `YOLOv8n` `+2.37%`）、`mAP@0.5:0.95 = 54.30 ± 0.25%`（`+2.91%`）**，在体积、精度与定位上全面超越 `YOLOv5nu / v8n / v9t / v10n / 11n`（注：`YOLOv10n` 本机 4T CPU 延迟更快）；`Scale-NWD` 因在彩色 `PKU` 整体掉点已降级为边界条件与二值 `DeepPCB` 退化补偿分析；
4. **零 Python/PyTorch 依赖的原生 C++17 独立可执行程序 (`pcb_infer.exe`)**（动态兼容 `8,400` 与 `33,600` 锚框模型，与 Python 端达到**取整后坐标与三位小数置信度一致**，GitHub Actions 全自动编译发版）。

---

## 1. 检测效果展示

| 缺孔 (`missing_hole`) | 短路 (`short`) | 开路 (`open_circuit`) |
| :---: | :---: | :---: |
| ![missing_hole](assets/results/det_missing_hole.jpg) | ![short](assets/results/det_short.jpg) | ![open_circuit](assets/results/det_open_circuit.jpg) |

---

## 2. 基线实验指标（PKU-Market-PCB 验证集）

- **数据集规模**：693 张高分辨率 PCB 图像（`3034×1586`），共 2,953 个缺陷标注框，按 `8:2` 固定随机种子（`seed=42`）划分为训练集 **555 张**、验证集 **138 张（584 个缺陷实例）**。
- **训练配置**：`YOLOv8n`（3.13M 参数，8.6 GFLOPs），`imgsz=640`，`epochs=100`，`batch=16`，`optimizer=auto`（与 `args.yaml` 一致）。

| 缺陷类别 | 英文标识 | 验证集实例数 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **整体平均** | **`all`** | **584** | **93.0%** | **86.0%** | **91.2%** | **46.7%** |
| 缺孔 | `missing_hole` | 168 | 99.6% | 99.4% | **100.0%** | 57.6% |
| 短路 | `short` | 76 | 98.6% | 95.6% | **96.9%** | 47.8% |
| 开路 | `open_circuit` | 89 | 89.4% | 85.4% | **90.6%** | 44.3% |
| 余铜 | `spurious_copper` | 122 | 92.3% | 83.6% | **90.6%** | 45.6% |
| 鼠咬 | `mouse_bite` | 79 | 92.8% | 81.0% | **88.2%** | 45.1% |
| 杂铜/毛刺 | `spur` | 50 | 85.5% | 70.7% | **81.2%** | 39.6% |

> *口径注*：本节表格为 Ultralytics 训练期 `val` 评测口径（`mAP@0.5 = 91.2%`、`mAP@0.5:0.95 = 46.7%`）；后续第 3–4 节统一改用 `scripts/eval_full_board.py` 整板同口径评测（同一权重实测 `mAP@0.5 = 91.3%`、`mAP@0.5:0.95 = 45.7%`）。

| 训练损失与 mAP 收敛曲线 | Precision-Recall 曲线 |
| :---: | :---: |
| ![results](assets/metrics/results.svg) | ![pr_curve](assets/metrics/BoxPR_curve.svg) |

---

## 3. v2.0 高清大图滑窗切片与“尺度失配”对照实验

从基线指标可见，`3034×1586` 高清原图直接压缩至 `640×640`（缩放比 `0.211`）时，细小毛刺（`spur`）与鼠咬（`mouse_bite`）特征严重受损。但在引入 SAHI（Slicing Aided Hyper Inference）滑窗切片时，我们通过对照实验揭示了一个极易被忽视的工业落地陷阱——**训练-推理尺度与长宽比双重失配（Scale & Aspect-Ratio Mismatch）**：

![v2_slicing_comparison](assets/results/v2_slicing_comparison.jpg)

### 三组推理策略实测对比（`sample_missing_hole.jpg`, `3034×1586`, 本机 Python ORT CPU 4 线程）

| 推理策略 | 窗口尺寸与重叠率 | 推理窗口数 | CPU 中位延迟 | 检出框数（真阳性 / 误报） | 真实缺陷平均置信度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1) v1.0 整图直推基线** (`--mode full`) | `3034×1586` 整图 | `1` | **22.07 ms** | `3`（**3 真 / 0 误报**） | `0.755` (`0.774, 0.774, 0.716`) |
| **2) 盲目小块切片** (`--mode tile`) | `640×640`, `overlap=0.20` | `18` | 408.09 ms | `19`（**0 真 / 19 误报**） | 失效（大量误报正常走线） |
| **3) v2.0 保长宽比多尺度融合** (`--mode fusion`) | 全图 + `2048×1080` (`2×2`, `overlap=0.25`) | `5` | **111.86 ms** | `3`（**3 真 / 0 误报**） | **`0.830`** (`0.868, 0.815, 0.808`, **+7.5%**) |

### 现象机理分析与工程对策
1. **为什么盲目切 `640×640` 会引发误报风暴？**  
   基线模型在整张 `3034×1586` 图像（`letterbox` 后有效区域为 `640×335`，上下带灰边）上训练，焊盘直径仅约 `12 px`。若推理时直接输入 `640×640` 原生裁剪块，局部铜线宽度被突然放大 **4.7 倍** 且长宽比变为 `1:1`，完全超出卷积核训练时的感受野尺度分布，导致正常焊盘与走线被误判为 `short` / `spurious_copper`。
2. **不重训权重下的当前方案（`scripts/infer_sliced_onnx.py`）**：  
   采用与原图同长宽比（`~1.9:1`）的 `2048×1080` `2×2` 重叠滑窗联合全图推理（共 5 窗口），在保持 `letterbox` 几何分布一致的同时提供约 `1.5×` 局部细节增益；并设计 **按类别全局 NMS (`IoU >= 0.45`) + 小框包含率抑制 (`IoS >= 0.75`)**，有效抑制切缝边缘半截残框。
3. **原生小切片重训支持（`scripts/slice_dataset.py`）**：  
   若需彻底释放 `640×640` 原生分辨率对亚毫米级毛刺（`spur`）的检出上限，仓库配套提供了离线训练集切块脚本（支持边缘截断框面积比过滤 `--min-area-ratio 0.35` 与纯背景铜线负样本控比采样 `--neg-ratio 0.15`）。

---

## 4. 原生 `640×640` 切片重训、从 `P2-Lite` 到 `Exp 2 (SPD-PConv-SlimP5 + CIoU)` 的演进与双数据集 $2 \times 2$ 正交消融

针对整图压缩导致亚毫米级毛刺（`spur`）与鼠咬（`mouse_bite`）漏检的痛点，我们在完成**离线 `640×640` 切片重训**的基础上，经历了从 **v2 探索方案（`P2-Lite`）负向瓶颈诊断** 到 **`Exp 2 (SPD-PConv-SlimP5 + CIoU)` 无损轻量化架构** 的严谨迭代：

1. **v2 探索复盘（为什么直接加 `160×160` `P2` 检测头并全砍 `P5` 走不通？）**：  
   在 `configs/yolov8n_p2_lite.yaml` 中新增 `160×160` 检测头虽然将模型体积压至 `4.19 MB`，但单窗锚框从 `8,400` 暴涨至 `33,600`（整板 18 滑窗需解码 `604,800` 个候选框），导致本机 C++ CPU 延迟从 `486 ms` 恶化至 `1118 ms`；同时彻底砍掉 `P5` 导致 `DeepPCB` 上紧致定位 `mAP@0.5:0.95` 下滑 `5.2%`（详见 [`ablation_full_board_report.md`](assets/metrics/ablation_full_board_report.md)）。
2. **`Exp 2` 结构重构（`configs/yolov8n_spd_pconv.yaml` + `scripts/custom_modules.py`）**：
   - **无损 `SPD` 浅层细节折叠注入**：利用 Space-to-Depth 将主干 `160×160` `P2` 特征 **零像素丢失** 地空间折叠为 `80×80` 注入 `P3` 三尺度汇聚层，检测头严格保持 `[P3, P4, P5]` **`8,400` 个极速锚框**；
   - **FasterNet 部分卷积颈部 (`C2f_PConv`) + 瘦身版 `Slim-P5`**：颈部仅对 `1/4` 通道做 `3×3` 空间卷积（其余 `3/4` 直通），并将 `P5/32` 通道减半（`1024 → 512`），在保留长跨度走线大感受野的同时，将 **ONNX 体积压缩 `40.7%`（`12.11 MB → 7.18 MB`）** 且显著降低 CPU 访存耗时；
   - **边界条件与跨模态补偿分析（`Scale-NWD` 降级为消融分析，不作为核心主模块）**：按目标像素面积指数衰减高斯 Wasserstein 距离权重（`alpha=0.35, C=12.8, tau=24.0`）；3 种子实测证实其在彩色 `PKU` 上整体掉点，仅用于分析二值化 `DeepPCB` 上结构裁剪后的定位退化与补偿边界。

### A. Phase A 多种子稳健性、横向 SOTA 对比与内部拆解消融（`PKU-Market-PCB` 138 张原图 18 窗统考）
> **严格同口径统考（`scripts/eval_full_board.py`）**：统一在 138 张 `3034×1586` 完整原图（584 框）上执行 `640×640 (overlap=0.25)` 18 窗回拼，样本标准差 `ddof=1`；本机 CPU 延迟统一为固定 **4 线程 Python ONNX Runtime (`CPUExecutionProvider`)** 实测中位耗时（完整报告见 [`outputs/phase_a_summary_report.md`](outputs/phase_a_summary_report.md) 与 [`outputs/local_cpu_benchmark_4t.json`](outputs/local_cpu_benchmark_4t.json)）。

#### 1) 关键组与强竞争对手 3 种子正面对比（`seed = 0, 42, 123`）

| 模型 / 实验组 | ONNX 体积 | 本机 4T CPU (Python ORT, 1窗/18窗) | `Precision` (%) | `Recall` (%) | **`mAP@0.5` (%)** | **`mAP@0.5:0.95` (%)** | `spur` AP@0.5 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp 1`: YOLOv8n + CIoU (切片基线) | `12.11 MB` | `20.80 / 459.99 ms` | 95.67 ± 1.43 | 96.85 ± 0.56 | `95.75 ± 0.79` | `51.39 ± 1.20` | 92.58 ± 3.68 |
| `YOLOv9t` + CIoU | `8.20 MB` | `22.09 / 490.96 ms` | 95.11 ± 0.53 | 97.60 ± 0.71 | `96.77 ± 1.01` | `52.91 ± 1.84` | 95.10 ± 0.69 |
| `YOLOv10n` + CIoU | `8.87 MB` | **`15.68 / 375.35 ms`** | 96.63 ± 0.73 | 97.56 ± 0.45 | `97.52 ± 0.37` | `53.65 ± 0.34` | 95.39 ± 2.03 |
| `Exp 4`: SPD-PConv-SlimP5 + Scale-NWD (边界对照) | `7.18 MB` | `17.82 / 413.37 ms` | 95.67 ± 0.52 | 97.09 ± 0.85 | `95.83 ± 1.31` | `52.85 ± 1.37` | 93.05 ± 4.20 |
| **`Exp 2`: SPD-PConv-SlimP5 + CIoU (Ours Main)`** | **`7.18 MB`** | `17.14 / 403.03 ms` | **`97.14 ± 0.60`** | **`98.21 ± 0.57`** | **`98.12 ± 0.52`** | **`54.30 ± 0.25`** | **`97.60 ± 1.25`** |

> *透明披露*：`Exp 2` 主表 `seed=123` 采用单一 L4 完整跑满 100 轮的 `s123_clean`（`98.41% / 54.02%`）；原始旧档 `s123` 因宿舍断电在 T4 跑至 29 轮中断、次日切 L4 续训后提前早停（`94.85% / 52.24%`），若纳入该跨硬件中断旧档则 3 种子均值为 `96.93 ± 1.87%` / `53.71 ± 1.27%`，两版原始 JSON 均完整归档保留。另：`YOLOv5nu` (`10.20 MB`, `16.13/379.70 ms`, `seed=0`: `93.32% / 50.19%`) 与 `YOLO11n` (`10.09 MB`, `16.34/386.56 ms`, `seed=0`: `96.00% / 52.73%`) 详见汇总报告。

#### 2) `Exp 2` 内部三组件阶梯拆解消融（`PKU-Market-PCB, seed=0`）

| 拆解阶梯配置 | ONNX 体积 | 本机 4T CPU (Python ORT, 1窗/18窗) | `mAP@0.5` (%) | `mAP@0.5:0.95` (%) | `spur` AP@0.5 (%) | `spurious_copper` AP@0.5 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 0: YOLOv8n Baseline (`P5=1024`) | `12.11 MB` | `20.80 / 459.99 ms` | `96.36` | `52.72` | `92.61` | `90.94` |
| Step 1: `+SPD Only` (`C2f`, `P5=1024`) | `12.21 MB` | `19.86 / 720.63 ms` | `95.82` | `53.37` | `95.05` | `86.03` |
| Step 2: `+SPD + PConv` (`P5=1024`) | `12.01 MB` | `34.51 / 710.63 ms` | `97.64` | **`55.27`** | **`99.45`** | `88.68` |
| **Step 3: `+SPD + PConv + Slim-P5` (`Exp 2` 主模型)** | **`7.18 MB`** | **`17.14 / 403.03 ms`** | **`98.44`** | `54.48` | `96.66` | **`96.65`** |

### B. 双数据集 $2 \times 2$ 正交消融与 `DeepPCB` 退化边界分析（`seed=0`）
> `DeepPCB` 全部跑满 100 轮（经历最后 10 轮 `close_mosaic` 精修）并在官方 **500 张测试原图（3,140 个真框）** 上同口径评测（完整明细见 [`v3_step2_ablation_report.md`](assets/metrics/v3_step2_ablation_report.md) 与 [`v3_deeppcb_full100_report.md`](assets/metrics/v3_deeppcb_full100_report.md)）。**注**：`Exp 2` 在二值化 `DeepPCB` 上高阈值定位 `mAP@0.5:0.95` 较基线回落 `6.7%`（`76.6% → 69.9%`），如实定性为彩色纹理域专用轻量化结构，不宣称跨模态通用泛化：

| 实验组与消融配置 | ONNX 体积 | 本机 C++ CPU (`640`单窗 / 18窗) | **PKU** Precision / Recall | **PKU mAP@0.5** / **50:95** | **PKU `spur`** AP@0.5 (`50:95`) | **DeepPCB mAP@0.5** / **50:95** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1.0 整图直缩基线** (`YOLOv8n`, 1窗) | `12.11 MB` | `25.57 ms` (整图直缩) | 93.8% / 87.5% | `91.3%` / `45.7%` | `82.5%` (`39.9%`) | — |
| **v2 探索版** (`切片 + P2-Lite + NWD`, 33600框) | **`4.19 MB`** | `1117.66 ms` (18窗慢 2.3×) | 95.2% / 95.7% | `95.9%` / `53.6%` | `94.2%` (`46.9%`) | `96.5%` / `71.4%` |
| **`Exp 1` (切片基线)**: `YOLOv8n + CIoU` | `12.11 MB` | `26.45 ms` / `486.00 ms` | 97.0% / 96.2% | `96.4%` / `52.7%` | `92.6%` (`45.3%`) | **`97.2%`** / **`76.6%`** |
| **`Exp 2` (主模型)**: **`SPD-PConv-SlimP5 + CIoU`** | **`7.18 MB` (-40.7%)** | **`23.41 ms`** / **`437.82 ms`** | **`97.8%` / `98.0%`** | **`98.4%` (+2.0%)** / **`54.5%`** | `96.7%` (`44.1%`) | `96.5%` / `69.9%` |
| **`Exp 3` (损失消融)**: `YOLOv8n + Scale-NWD` | `12.11 MB` | `~26.4 ms` / `476.95 ms` | 95.1% / 96.4% | `94.8%` / `52.6%` | `91.8%` (`44.4%`) | `96.9%` / `75.0%` |
| **`Exp 4` (边界对照)**: **`SPD-PConv-SlimP5 + Scale-NWD`** | **`7.18 MB` (-40.7%)** | `23.68 ms` / `460.27 ms` | 95.2% / 97.9% | `96.9%` / `53.9%` | **`97.2%` (`48.6%`)** | `96.6%` / `74.0%` |

### C. `PKU-Market-PCB` 分缺陷类别指标明细对比（138 张原图 / 584 个真框，`seed=0`）

| 模型方案 | `missing_hole` (168) | `mouse_bite` (79) | `open_circuit` (89) | `short` (76) | `spur` (50) | `spurious_copper` (122) | **整体 `mAP@0.5` / `50:95`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Exp 1`**: `YOLOv8n` 切片基线 (`12.11 MB`) | 97.8% | 98.2% | **99.2%** | **99.4%** | 92.6% | 90.9% | `96.4%` / `52.7%` |
| **`Exp 2` (主模型)**: **`SPD-PConv-SlimP5 + CIoU`** (`7.18 MB`) | **99.5%** (R=100%) | 99.3% (R=100%) | **99.2%** | 99.3% | 96.7% | **`96.65%` (+5.7%)** | **`98.4%` / `54.5%`** |
| **`Exp 4` (边界对照)**: **`SPD-PConv-SlimP5 + Scale-NWD`** (`7.18 MB`) | **99.5%** (R=100%) | **99.4%** (R=99.9%) | 97.3% | 95.5% | **`97.2%` (+4.6%)** | 92.3% | `96.9%` / `53.9%` |

### D. 颈部 `Grad-CAM` 与局部 ROI 特写定性参考（`.pt` 反向传播梯度加权）
> **历史定性参考（v2 阶段旧图）**：下图为 v2 探索阶段 `YOLOv8n (Sliced-640)` vs `P2-Lite + NWD` 的颈部 Grad-CAM 历史对比图，**非当前主模型 `Exp 2 (SPD-PConv-SlimP5 + CIoU)`**（计划寒假基于 `Exp 2` `.pt` 权重重绘替换；滑窗拼接边界在整板热力图中可见分块响应痕迹，定量结论严格以上表全集评测为准）：

![fig_gradcam_ablation](assets/results/fig_gradcam_ablation.jpg)

> **如实结论（$2 \times 2$ 正交消融证实了什么、跨模态权衡在哪里）**
> - **核心突破（纯结构轻量化 `Exp 2 (SPD-PConv-SlimP5 + CIoU)` 帕累托严格占优）**：在真实工业高清彩图 `PKU-Market-PCB` 上，仅替换 `SPD-PConv-SlimP5`（保持原生 `CIoU`）即可同时实现 **体积降 `40.7%`（`12.11 → 7.18 MB`）**、**本机 C++17 CPU 单窗耗时降低 `11.5%`（`26.45 → 23.41 ms`）、整板 18 窗耗时降低 `9.9%`（`486.00 → 437.82 ms`）** 与 **精度大幅跃升（3 种子 `mAP@0.5 = 98.12 ± 0.52%`、`mAP@0.5:0.95 = 54.30 ± 0.25%`；`seed=0` 单次 `mAP@0.5` 从 `96.4%` 提至 `98.4%`、`mAP@0.5:0.95` 从 `52.7%` 提至 `54.5%`、`spurious_copper` 暴涨 `+5.7%`）**，彻底攻克了 v2 `P2-Lite` 减参却降速掉点的难题。
> - **`Scale-NWD` 的模态相关性与双刃剑耦合效应**：
>   1. 单独给满容量 `YOLOv8n` 加 `Scale-NWD`（`Exp 3`）并无正收益（PKU `-1.6%`），说明对 `CIoU + DFL` 梯度已充足的中大框混入高斯距离会放松边界对齐；
>   2. 与通道裁剪后的 `SPD-SlimP5` 结合时（`Exp 4`）：在彩色 `PKU` 上仅于 `seed=0` 单次实验中将毛刺 `spur` 测得 `AP@0.5 = 97.2%`（`AP@0.5:0.95 = 48.6%`）并消除样图顶边低分误报，但在 3 种子重复实验中其 `spur AP@0.5` 均值回落至 **`93.05 ± 4.20%`**（方差显著偏大），整体 `mAP@0.5` 为 `95.83 ± 1.31%`，均明显低于纯结构主模型 `Exp 2`（3 种子整体 `mAP@0.5 = 98.12 ± 0.52%`、**`spur AP@0.5 = 97.60 ± 1.25%` 为全场最高**）；而在缺乏灰度纹理梯度的二值图像 **`DeepPCB`** 上，纯结构裁剪 `Exp 2` 会使高阈值紧致定位 `mAP@0.5:0.95` 跌至 `69.9%`，**引入 `Scale-NWD`（`Exp 4`）则将其大幅拉回 `+4.1%` 至 `74.0%`**（6 类全面回升，且在 Colab GPU `CUDAExecutionProvider` 上 `DeepPCB 640×640` 单图评测耗时 `9.38 ms`，注：非本机 CPU 耗时）。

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
| Python (`onnxruntime`, `Exp 2: SPD-PConv-SlimP5 + CIoU, 7.18MB`) | `tile 640` (18 窗口) | **400.00 ms** | 2.5 FPS | `0.795` `[2640,473,2702,537]` | `0.786` `[2073,571,2141,630]` | `0.769` `[1336,738,1397,802]` |
| **C++17 (`pcb_infer.exe`, `Exp 2: SPD-PConv-SlimP5 + CIoU, 7.18MB`)** | `tile 640` (18 窗口) | **437.82 ms** | **2.3 FPS** | `0.795` `[2640,473,2702,537]` | `0.786` `[2073,571,2141,630]` | `0.769` `[1336,738,1397,802]` |
| Python (`onnxruntime`, `Exp 4: SPD-PConv-SlimP5 + Scale-NWD, 7.18MB`) | `tile 640` (18 窗口) | **420.73 ms** | 2.4 FPS | `0.862` `[2075,571,2141,628]` | `0.813` `[1337,738,1398,803]` | `0.812` `[2642,476,2702,536]` |
| **C++17 (`pcb_infer.exe`, `Exp 4: SPD-PConv-SlimP5 + Scale-NWD, 7.18MB`)** | `tile 640` (18 窗口) | **460.27 ms** | **2.2 FPS** | `0.862` `[2075,571,2141,628]` | `0.813` `[1337,738,1398,803]` | `0.812` `[2642,476,2702,536]` |
| Python (`onnxruntime`, `v2 P2-Lite+NWD 4.19MB`) | `tile 640` (18 窗口) | 946.60 ms | 1.1 FPS | `0.852` `[1335,738,1397,804]` | `0.820` `[2072,571,2139,629]` | `0.817` `[2642,474,2702,537]` |
| **C++17 (`pcb_infer.exe`, `v2 P2-Lite+NWD 4.19MB`)** | `tile 640` (18 窗口) | 1117.66 ms | 1.0 FPS | `0.852` `[1335,738,1397,804]` | `0.820` `[2072,571,2139,629]` | `0.817` `[2642,474,2702,537]` |

> **对齐与提速结论**：无论是在 `8,400` 锚框的原版与 **`Exp 2 (SPD-PConv-SlimP5 + CIoU)`（单窗 C++ 中位延迟 `23.41 ms`，按平均耗时换算 `42.4 FPS`、按中位数换算约 `42.7 FPS`；18 窗整板 `437.82 ms`，比 v2 `P2-Lite` 快 `2.55×`）** 上，还是在 `33,600` 锚框的 `P2-Lite` 模型上，C++17 可执行程序检出的类别、**取整后坐标与三位小数置信度**与 Python 端均保持一致。
> **测速批次说明**：上表 Python 18 窗耗时（`400.00 ms` / `420.73 ms`）为 `infer_sliced_onnx.py` 与 `pcb_infer.exe` 配对对齐测速批次（`iou=0.45, ios=0.75`）；统一封盘基准 `outputs/local_cpu_benchmark_4t.json`（`iou=0.55, ios=0.80, runs=20`）中位耗时为 `403.03 ms`（`Exp 2`）与 `413.37 ms`（`Exp 4`）。

### 张量接口契约（Opset 12，静态 Shape）
- **输入张量 (`images`)**：`float32 [1, 3, 640, 640]`，`RGB` 通道，`0.0 ~ 1.0` 归一化，`letterbox` 灰边填充 `(114, 114, 114)`。
- **输出张量 (`output0`)**：原版与 **`Exp 2 (SPD-PConv-SlimP5 + CIoU)`** 均为 `float32 [1, 10, 8400]`，`v2 P2-Lite` 为 `float32 [1, 10, 33600]`（C++ 端动态解析通道与锚框维度，无需改代码直接通用）。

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
│   ├── yolov8n_spd_pconv.yaml   # Exp 2 主模型轻量化配置 (SPD 无损 P2 折叠 + C2f_PConv + Slim-P5, 7.18 MB, 8400 锚框)
│   ├── yolov8n_p2.yaml          # 四检测头 (P2..P5) 高分辨率小目标网络配置
│   └── yolov8n_p2_lite.yaml     # v2 探索配置 (160x160 P2 头 + 裁剪 P5, 33600 锚框对照)
├── cpp/
│   ├── CMakeLists.txt           # 跨平台 C++17 CMake 构建脚本（自动拷贝 Windows 运行时 DLL）
│   └── src/main.cpp             # 零 Python 依赖的 C++17 ONNX Runtime 单图/滑窗融合推理引擎
├── notebooks/
│   ├── colab_step1_verify_v3.ipynb      # 早期组合 Exp 4 (SPD-PConv-SlimP5 + Scale-NWD) 双数据集验证（后经 2×2 消融降级为边界对照）
│   ├── colab_step1a_deeppcb_full100.ipynb # DeepPCB 满 100 轮 close_mosaic 公平对齐验证
│   ├── colab_step2_ablation_v3.ipynb    # v3 双数据集 2x2 正交单变量消融实验总表一键复现
│   └── colab_train_v2_ablation.ipynb    # v2 离线切片重训、P2-Lite 对照实验与 Grad-CAM 工作流
├── scripts/
│   ├── check_env.py             # 环境与 GPU 自检脚本
│   ├── custom_modules.py        # FasterNet PConv / C2f_PConv 模块实现与 Ultralytics 运行时注册器
│   ├── download_data.py         # 海外 Colab (HuggingFace 直连) + 国内双源自适应高速下载脚本
│   ├── prepare_data.py          # PKU-Market-PCB 格式自动转换与 8:2 划分
│   ├── prepare_deeppcb.py       # DeepPCB 官方仓库一键拉取与 1000/500 标准 YOLO 转换脚本
│   ├── slice_dataset.py         # 高清大图训练集离线 640x640 滑窗切块与负样本控比脚本
│   ├── train.py                 # 支持 Google Drive 断点续训、--patience 控制及 spd_pconv / scale_nwd 切换入口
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

前往 [GitHub Releases (`v3.0.0`)](https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/tag/v3.0.0) 下载 `pcb_infer_win64.zip` 与主模型 `best_v3_arch_only_pku.onnx`（`7.18 MB`）：

```powershell
# 1. 下载 Exp 2 主模型权重与免安装 C++ 绿色包（Windows PowerShell）
mkdir -Force weights, cpp\dist | Out-Null
curl.exe -L -o weights\best_v3_arch_only_pku.onnx https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/download/v3.0.0/best_v3_arch_only_pku.onnx
curl.exe -L -o cpp\dist\pcb_infer_win64.zip https://github.com/wanglilz112233-jpg/pcb-defect-onnx/releases/download/v3.0.0/pcb_infer_win64.zip
Expand-Archive -Path cpp\dist\pcb_infer_win64.zip -DestinationPath cpp\dist -Force

# 2. 运行 C++ 18 窗滑窗整板检测主模式（推荐，适配切片训练的 Exp 2 主模型）
cpp\dist\pcb_infer.exe --model weights\best_v3_arch_only_pku.onnx --image assets\samples\sample_missing_hole.jpg --mode tile --tile-w 640 --tile-h 640 --overlap 0.25 --save outputs\cpp_tile640.jpg --threads 4

# 3. 运行 C++ 单窗极速模式（单窗 640×640，中位 23.41 ms）
cpp\dist\pcb_infer.exe --model weights\best_v3_arch_only_pku.onnx --image assets\samples\sample_missing_hole.jpg --mode full --save outputs\cpp_full.jpg --threads 4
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

### D. Google Colab 防断连切片重训与 v3 双数据集 $2 \times 2$ 正交消融实验

点击仓库顶部的 **[Open in Colab](https://colab.research.google.com/github/wanglilz112233-jpg/pcb-defect-onnx/blob/main/notebooks/colab_step2_ablation_v3.ipynb)** 徽章即可一键打开完整防断连工作流：
1. **本地 SSD 极速切块 + Google Drive 实时断点续训**：数据集高速拉取至 `/content/` 本地 SSD 并切分为原生 `640×640` 子图，训练存档实时写入 Google Drive，断连重连后通过 `--auto-resume` 自动从 `last.pt` 无缝续训；
2. **双数据集 $2 \times 2$ 正交单变量消融实验矩阵**（通过 `--arch` 与 `--loss` 自由正交组合）：
   - `Exp1 (Baseline)`: `YOLOv8n` 原生 `640×640` 切片重训（`--arch baseline --loss ciou`）
   - `Exp 2 (主模型)`: **`SPD-PConv-SlimP5 + CIoU` 无损轻量化架构**（`--arch spd_pconv --loss ciou`，保持 `8,400` 锚框，ONNX 减体积 **40.7%**、PKU 3 种子整图 `mAP@0.5 = 98.12 ± 0.52%` / `mAP@0.5:0.95 = 54.30 ± 0.25%`；`seed=0` 单次 `98.44% / 54.48%`）
   - `Exp 3 (损失消融)`: `YOLOv8n + Scale-NWD` 尺度自适应回归损失（`--arch baseline --loss scale_nwd`）
   - `Exp 4 (边界对照)`: `SPD-PConv-SlimP5 + Scale-NWD`（`--arch spd_pconv --loss scale_nwd`，仅作消融与边界对照）
3. **138 张完整大图同口径公平统考（`scripts/eval_full_board.py`）**：所有切片训练模型均回到原始 138 张 `3034×1586` 未切片验证集（584 个真框）上执行 `640×640` 滑窗回拼评测，输出严谨可对比的论文 Markdown 指标表，导出的静态 ONNX 可直接无缝接入 `cpp/dist/pcb_infer.exe`（动态兼容 `8,400` 与 `33,600` 锚框输出）；
4. **第 2 基准数据集 `DeepPCB` 泛化验证（`scripts/prepare_deeppcb.py`）**：在 Colab Notebook 第 8~10 步一键拉取官方 `DeepPCB`（1,500 张 `640×640` 线阵相机二值化图像，严格遵循官方 `trainval=1,000 / test=500` 划分并自动剔除 `_temp.jpg` 无缺陷模板），验证模型跨传感器模态的泛化性能；
5. **论文级热力图与 ROI 局部特写对比配图（`scripts/paper_visualize.py`）**：传入 `.pt` 权重时自动挂载反向传播梯度钩子绘制颈部 **真实 Grad-CAM**，传入 `.onnx` 权重时绘制共享色标归一化 **检测头置信度响应图**，并自动截取高分/差异缺陷生成局部放大特写：

> *注*：下图为 `v2.0` 不重训阶段保长宽比融合的定性响应对比示例图（非 `Exp 2` 主模型）。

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
- [x] **v2.0**：完成零 Python 依赖的 **C++17 (`OpenCV + ONNX Runtime C++`)** 独立部署与 GitHub Actions 自动编译发版（与 Python 端取整后坐标及三位小数置信度一致）
- [x] **v2.1**：完成原生 `640×640` 切片重训（整图统考 `mAP@0.5` **`91.3% → 96.4%` (`seed=0`)**）、`DeepPCB` 双数据集管线、`Grad-CAM` 可视化，并如实定位 `P2-Lite` 锚框激增降速与掉点瓶颈
- [x] **v3.0**：完成 **`Exp 2 (SPD-PConv-SlimP5 + CIoU)` 主模型**的 Phase A 3 种子稳健性验证、现代轻量 YOLO 横向 SOTA 对比、内部三组件阶梯拆解消融及双数据集边界分析（[`outputs/phase_a_summary_report.md`](outputs/phase_a_summary_report.md)）
- [ ] **下一步**：实验数据正式封盘，按流水线推进文献检索建库、论文大纲、出版级矢量图与英文成稿

---

## 9. 数据集引用与开源协议 (References & License)

### 数据集原始出处
- **PKU-Market-PCB**：Weibo Huang, Peng Wei, *"A PCB Dataset for Defects Detection and Classification"*, arXiv:1901.08204, 2019 (Open Lab on Human Robot Interaction, Peking University).  
  项目页 / 原始发布：<https://robotics.pkusz.edu.cn/resources/dataset/>
- **DeepPCB**：Sanli Tang, Fan He, Xiaolin Huang, Jie Yang, *"Online PCB Defect Detector on a New PCB Defect Dataset"*, arXiv:1902.06197, 2019.  
  官方仓库：<https://github.com/tangsanli5201/DeepPCB>

### 开源协议
- 本仓库代码采用 **[MIT License](LICENSE)** 开源；第三方数据集与预训练权重的版权及使用许可均归各自原始发布方所有。
