# PCB 电路板缺陷检测与 ONNX 轻量化部署系统

基于 **YOLOv8n + ONNX Runtime** 的轻量级 PCB 表面缺陷检测最小闭环工程。
特点：**云端 GPU 训练 + 脱离 PyTorch 的纯 OpenCV/NumPy ONNX 推理**，方便后续 1:1 迁移至 C++ / TensorRT 边缘部署。

## 支持的 6 类缺陷（PKU-Market-PCB）
- `missing_hole`（缺孔）
- `mouse_bite`（鼠咬）
- `open_circuit`（开路）
- `short`（短路）
- `spur`（杂铜/毛刺）
- `spurious_copper`（余铜）

## 目录结构
```text
├── configs/
│   └── pcb.yaml            # 数据集类别与路径配置
├── scripts/
│   ├── check_env.py        # 环境与 GPU 自检
│   ├── download_data.py    # 国内镜像一键下载 PKU-Market-PCB 数据集
│   ├── prepare_data.py     # 原始 VOC/YOLO 数据整理与 8:2 划分
│   ├── train.py            # YOLOv8n 基线训练
│   ├── export_onnx.py      # 导出 ONNX 并校验输入/输出张量
│   └── infer_onnx.py       # 纯 OpenCV+NumPy ONNX 推理与测速
├── requirements.txt
└── README.md
```

## 快速运行流程

### 1. 环境自检（云端 Linux）
```bash
pip install -r requirements.txt
python scripts/check_env.py
```

### 2. 数据集整理
```bash
python scripts/prepare_data.py --src /root/autodl-tmp/raw_pcb --dst datasets/pcb --val-ratio 0.2
```

### 3. 基线训练（云端 GPU）
```bash
python scripts/train.py --epochs 100 --batch 16 --imgsz 640
```

### 4. 导出 ONNX
```bash
python scripts/export_onnx.py --weights weights/best.pt --imgsz 640
```

### 5. ONNX 推理与测速（无需 PyTorch）
```bash
python scripts/infer_onnx.py --model weights/best.onnx --image sample.jpg --save outputs/result.jpg
```

## 实验结果（待 12.29–12.30 填入）

| 模型 | 输入尺寸 | 权重大小 | mAP@0.5 | mAP@0.5:0.95 | 平均耗时 (ms) | FPS | 运行环境 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| YOLOv8n (PyTorch) | 640×640 | - | - | - | - | - | AutoDL GPU |
| YOLOv8n (ONNX) | 640×640 | - | - | - | - | - | CPU / GPU |

## 后续路线
- [ ] 使用 ONNX Runtime C++ API 1:1 复刻 `scripts/infer_onnx.py`
- [ ] 探索 FP16 / INT8 量化与 TensorRT 引擎加速
- [ ] 接入边缘设备（如 Jetson / RK3588）或桌面 GUI 质检工具
