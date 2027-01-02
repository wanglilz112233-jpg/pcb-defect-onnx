# PCB 微小缺陷检测本地演示程序（PySide6 + ONNX Runtime）

面向工业视觉 / 算法工程实习面试设计的**零联网、零 PyTorch 依赖**桌面演示骨架。直接加载本项目已封盘的 **`Exp 2` 主模型 ONNX（`7.18 MB`）**，在普通 CPU 上完成高清大图滑窗切片检测、统计看板展示、批量文件夹汇总与 CSV 报告导出。

---

## 1. 技术选型说明：为什么选 Python + PySide6（而非 Gradio）？

| 对比维度 | **Python + PySide6（本程序采用）** | Gradio |
| :--- | :--- | :--- |
| **完全离线可靠性** | **100% 本地原生桌面应用**，不依赖浏览器、端口、外网 CDN 或本地 HTTP 服务，断网工控机/面试现场稳定运行 | 需启动本地 Web Server 并经浏览器渲染，偶发端口冲突或离线资源加载异常 |
| **工业软件形态** | 贴合产线 **AOI 视觉检测上位机**标准布局：支持原生拖拽单图/文件夹、左右双图对比、实时统计看板与逐行切换批量汇总表 | 偏表单式 Web Demo，多图批量表格联动与双视图布局受限 |
| **多线程与扩展性** | `QThread` 原生后台推理不卡顿 UI，未来可直接对接工业相机 SDK 或替换为仓库中的 `cpp/dist/pcb_infer.exe` | 偏轻量原型，不适合直接演进为桌面上位机 |

---

## 2. 目录结构

```text
demo/
├── app.py              # 程序入口（支持交互式 GUI 与 --auto-demo 自动化验证截图）
├── engine.py           # 本地离线 ONNX 推理引擎（Exp 2 7.18 MB，滑窗 + Global NMS + IoS）
├── ui_mainwindow.py    # PySide6 主界面（拖拽、双视图、统计看板、批量汇总表）
├── exporter.py         # Excel 友好型 CSV 报告导出（UTF-8-SIG，含汇总与逐框明细）
├── requirements.txt    # 极简依赖清单
├── README.md           # 本说明文档
├── samples/            # 3 张离线示例图（完整 3034x1586 缺孔板、缺陷局部区、无缺陷良品区）
└── screenshots/        # 3 张示例图真实跑通界面截图与导出 CSV 样本
```

---

## 3. 快速运行方法

### （1）安装依赖（复用项目 `.venv` 或新建 Python 3.10+ 环境）

```bash
pip install -r demo/requirements.txt
# 若项目使用 uv 虚拟环境：
uv pip install --python .venv/Scripts/python.exe -r demo/requirements.txt
```

### （2）启动交互式桌面演示（默认自动加载 `weights/best_v3_arch_only_pku.onnx`）

```bash
python demo/app.py
```

可选参数：
```bash
python demo/app.py --model weights/best_v3_arch_only_pku.onnx --threads 4 --conf 0.55
```

### （3）交互操作流程
1. **单图检测**：点击「选择单张图片」或直接将任意 PCB 图片拖入窗口，左右并排显示原图与带框检测结果，右侧即时展示单图耗时、缺陷类别、置信度与像素框坐标；
2. **批量文件夹模式**：点击「批量检测文件夹」或直接将整个文件夹（例如 `demo/samples/`）拖入窗口，后台线程逐张推理，底部生成批量汇总表，点击任意行可即时切换上方预览；
3. **导出 CSV 报告**：点击「导出 CSV 报告」，输出 UTF-8-SIG 编码 CSV（包含全局缺陷率统计、逐图汇总表及逐框明细），Windows Excel 双击直接打开无乱码。

### （4）一键复现 3 张示例图批量跑通与截图

```bash
python demo/app.py --auto-demo demo/samples --screenshot-dir demo/screenshots
```

---

## 4. 主模型封盘指标与适用边界披露

本演示程序默认加载 **`Exp 2 (YOLOv8n + SPD-PConv-SlimP5 + CIoU)`** 主模型静态 ONNX（`7.18 MB`，输入 `[1, 3, 640, 640]`，输出 `[1, 10, 8400]`）：

- **PKU-Market-PCB（138 张 `3034×1586` 完整原图 18 窗统一回拼，3 种子 `seed = 0, 42, 123`，`ddof=1`）**：
  - **`mAP@0.5 = 98.12 ± 0.52%`**（较 `YOLOv8n` 切片基线 `+2.37%`，3/3 种子全胜）
  - **`mAP@0.5:0.95 = 54.30 ± 0.25%`**（较基线 `+2.91%`）
  - **ONNX 体积**：**`7.18 MB`**（较原版 `12.11 MB` 压缩 `40.7%`）
  - **本机固定 4 线程 CPU 实测**：Python ORT 单窗 `17.14 ms` / 18 窗 `403.03 ms`；C++17 `pcb_infer.exe` 单窗 `23.41 ms`（耗时降低 `11.5%`）/ 18 窗 `437.82 ms`（耗时降低 `9.9%`）。
- **边界与诚实披露（面试/汇报必须如实说明）**：
  1. **二值化 `DeepPCB` 低于基线**：在纯黑白无纹理的 `DeepPCB`（500 张官方测试图，单种子）上，`Exp 2` 的 `mAP@0.5 = 96.5%`、`mAP@0.5:0.95 = 69.9%`，低于 `YOLOv8n` 基线（`97.2% / 76.6%`）。本模型定性为**面向高清彩色纹理 PCB 的轻量化检测架构**，不宣称跨模态通用；
  2. **`Scale-NWD` 仅作消融分析**：3 种子实测在彩色 `PKU` 上整体掉点（`95.83 ± 1.31%`），未纳入本主模型；
  3. **横向速度披露**：`YOLOv10n` 在本机 4T CPU 延迟更快（`375.35` vs `403.03 ms`），但本模型在体积（`7.18` vs `8.87 MB`）与 3 种子精度（`98.12%` vs `97.52%`）上占优；
  4. **`seed=123` 干净重训披露**：主表采用单一 L4 完整跑满 100 轮的 `s123_clean`（`98.41% / 54.02%`）；旧跨硬件中断早停档（`94.85% / 52.24%`，纳入后 3 种子为 `96.93 ± 1.87% / 53.71 ± 1.27%`）已完整归档留存。

---

## 5. 3 张示例图实测跑通截图

| 1. 完整高清板（`3034×1586`, 18 窗滑窗, NG 检出 3 处缺孔） | 2. 缺陷局部区（`1280×960`, 6 窗滑窗, NG 检出 2 处缺孔） | 3. 正常走线良品区（`1280×960`, OK 零误报 + 批量汇总） |
| :---: | :---: | :---: |
| ![demo_01](screenshots/demo_01_01_full_board_missing_hole.png) | ![demo_02](screenshots/demo_02_02_roi_defect_area.png) | ![demo_03](screenshots/demo_03_03_roi_normal_ok.png) |
