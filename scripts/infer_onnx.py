"""
纯 OpenCV + NumPy + ONNX Runtime 推理与测速脚本 (infer_onnx.py)
设计目的：
  完全不依赖 PyTorch 和 ultralytics！
  每一个函数（letterbox / preprocess / postprocess / draw_boxes）
  以后都可以 1:1 逐行翻译成 C++（OpenCV + ONNX Runtime C++ API）。

运行示例（本地电脑 CPU 就能跑！）：
  python scripts/infer_onnx.py --model weights/best.onnx --image test.jpg --save outputs/result.jpg
  # 顺便测速（默认预热 5 次，测速 20 次）：
  python scripts/infer_onnx.py --model weights/best.onnx --image test.jpg --warmup 5 --runs 20
"""

import argparse
import os
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]

COLORS = [
    (0, 0, 255),     # 红
    (0, 165, 255),   # 橙
    (0, 255, 255),   # 黄
    (255, 0, 255),   # 紫
    (255, 255, 0),   # 青
    (0, 255, 0),     # 绿
]


def letterbox(image: np.ndarray, new_size: int = 640, pad_color=(114, 114, 114)):
    """
    等比例缩放图片并填充灰边（防止拉伸变形导致缺陷失真）。
    返回：缩放后的图片、缩放比例 ratio、左右/上下填充像素 (dw, dh)。
    """
    h, w = image.shape[:2]
    ratio = min(new_size / w, new_size / h)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw = (new_size - new_w) / 2.0
    dh = (new_size - new_h) / 2.0

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)
    return padded, ratio, (left, top)


def preprocess(image: np.ndarray, imgsz: int = 640):
    """预处理：letterbox -> BGR转RGB -> 归一化到0~1 -> HWC转CHW -> 增加batch维。"""
    padded, ratio, (pad_w, pad_h) = letterbox(image, new_size=imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))     # (H, W, C) -> (C, H, W)
    tensor = np.expand_dims(tensor, axis=0)      # (1, 3, H, W)
    return np.ascontiguousarray(tensor), ratio, (pad_w, pad_h)


def postprocess(
    output: np.ndarray,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
):
    """
    后处理 YOLOv8 ONNX 输出：
      output 形状通常是 [1, 4 + num_classes, 8400]
      每列包含：[cx, cy, w, h, cls0_score, cls1_score, ...]
    """
    preds = np.squeeze(output, axis=0).T   # -> [8400, 4 + num_classes]
    boxes_xywh = preds[:, :4]
    scores_all = preds[:, 4:]

    class_ids = np.argmax(scores_all, axis=1)
    confidences = scores_all[np.arange(len(scores_all)), class_ids]

    # 1. 置信度过滤
    mask = confidences >= conf_thres
    boxes_xywh = boxes_xywh[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]
    if len(boxes_xywh) == 0:
        return []

    # 2. 转成 NMS 需要的 [x, y, w, h]（左上角坐标）
    pad_w, pad_h = pad
    orig_h, orig_w = orig_shape
    x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_w) / ratio
    y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_h) / ratio
    w = boxes_xywh[:, 2] / ratio
    h = boxes_xywh[:, 3] / ratio

    x1 = np.clip(x1, 0, orig_w)
    y1 = np.clip(y1, 0, orig_h)
    boxes_for_nms = np.stack([x1, y1, w, h], axis=1).tolist()

    # 3. 非极大值抑制（NMS）：去除重叠的重复框
    indices = cv2.dnn.NMSBoxes(boxes_for_nms, confidences.tolist(), conf_thres, iou_thres)
    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            bx, by, bw, bh = boxes_for_nms[i]
            x2 = min(orig_w, bx + bw)
            y2 = min(orig_h, by + bh)
            results.append({
                "class_id": int(class_ids[i]),
                "label": CLASSES[int(class_ids[i])] if int(class_ids[i]) < len(CLASSES) else str(class_ids[i]),
                "confidence": float(confidences[i]),
                "bbox": [int(bx), int(by), int(x2), int(y2)],
            })
    return results


def draw_boxes(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """在原图上画检测框和标签。"""
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cid = det["class_id"]
        color = COLORS[cid % len(COLORS)]
        text = f"{det['label']} {det['confidence']:.2f}"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 4, ty), color, -1)
        cv2.putText(canvas, text, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="纯 OpenCV+NumPy 的 YOLOv8 ONNX 推理与测速")
    parser.add_argument("--model", type=str, default="weights/best.onnx", help="ONNX 模型路径")
    parser.add_argument("--image", type=str, required=True, help="待检测图片路径")
    parser.add_argument("--save", type=str, default="outputs/result.jpg", help="结果图保存路径")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--warmup", type=int, default=5, help="预热次数")
    parser.add_argument("--runs", type=int, default=20, help="测速循环次数")
    parser.add_argument("--threads", type=int, default=4, help="CPU 推理线程数（限制为 4 可避免多核线程争抢）")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {args.image}")

    # 配置 ONNX Runtime 图优化与线程数（工程落地关键细节：防止多核机器线程过度竞争导致延迟飙升）
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = max(1, min(args.threads, os.cpu_count() or 4))
    sess_opts.inter_op_num_threads = 1

    # 自动选择推理后端（有 GPU 就用 CUDA，没有就用 CPU）
    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    session = ort.InferenceSession(args.model, sess_options=sess_opts, providers=providers)
    input_name = session.get_inputs()[0].name

    # 预处理
    blob, ratio, pad = preprocess(image, imgsz=args.imgsz)

    # 预热
    for _ in range(args.warmup):
        session.run(None, {input_name: blob})

    # 测速
    latencies_ms = []
    outputs = None
    for _ in range(args.runs):
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: blob})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies_ms))
    med_ms = float(np.median(latencies_ms))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    # 后处理与画框
    detections = postprocess(outputs[0], image.shape[:2], ratio, pad, args.conf, args.iou)
    vis = draw_boxes(image, detections)

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), vis)

    print("=" * 55)
    print(f"推理后端 : {session.get_providers()[0]}")
    print(f"平均耗时 : {avg_ms:.2f} ms (中位数 {med_ms:.2f} ms | ~{fps:.1f} FPS)")
    print(f"检出缺陷 : {len(detections)} 处")
    for d in detections:
        print(f"  - {d['label']:<16} conf={d['confidence']:.3f}  bbox={d['bbox']}")
    print(f"结果已存 : {save_path.resolve()}")
    print("=" * 55)


if __name__ == "__main__":
    main()
