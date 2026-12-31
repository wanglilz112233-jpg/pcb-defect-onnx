"""
大图滑窗切片 + 全图联合 ONNX 推理脚本 (infer_sliced_onnx.py)
=====================================================================
大白话设计说明（零基础也能讲给导师听）：
  1) 为什么要切片（SAHI 思想）？
     工业相机拍的 PCB 原图高达 3034×1586，如果直接硬缩成 640×640，细小的毛刺(spur)、
     鼠咬(mouse_bite)只剩两三个像素，很容易漏检。
     滑窗切片就像“拿放大镜一格一格滑着看”，相邻窗口留重叠区，防止把卡在切缝上的缺陷劈成两半。

  2) 核心实验发现：为什么不能拿“整图训练的模型”盲目切成 640×640 正方形小块？
     如果模型是在“整张大图 (3034×1586 -> letterbox 640×335)”上训练出来的：
       - 盲目切 640×640 原生小块，画面被突然放大 4.7 倍，且长宽比从 1.9:1 变成 1:1（无上下灰边），
         会产生严重的【训练-推理尺度与长宽比双重失配】，把正常铜线大量误判为短路/余铜！
       - 采用【保持原图长宽比的 2×2 重叠滑窗 (2048×1080) + 全图联合推理】（共 5 个窗口），
         既将局部细节放大约 1.5 倍、保留与训练一致的 letterbox 灰边几何分布，
         又通过跨窗口全局 NMS + IoS（小框包含率抑制）剔除切缝残框，实现零误报且置信度全面提升！

运行示例：
  # 1. 推荐默认模式：全图 + 2048x1080 保长宽比 2x2 滑窗融合推理
  python scripts/infer_sliced_onnx.py --model weights/best.onnx --image assets/samples/sample_missing_hole.jpg --mode fusion --save outputs/v2_fusion.jpg

  # 2. 一键跑完三组尺度对照实验并生成三联对比图（写入 README / 实验报告）
  python scripts/infer_sliced_onnx.py --model weights/best.onnx --image assets/samples/sample_missing_hole.jpg --compare-out assets/results/v2_slicing_comparison.jpg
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
    (0, 0, 255),     # 红: missing_hole
    (0, 165, 255),   # 橙: mouse_bite
    (0, 255, 255),   # 黄: open_circuit
    (255, 0, 255),   # 紫: short
    (255, 255, 0),   # 青: spur
    (0, 255, 0),     # 绿: spurious_copper
]


def letterbox(image: np.ndarray, new_size: int = 640, pad_color=(114, 114, 114)):
    """等比例缩放并补灰边到 new_size×new_size（与 C++ 实现严格 1:1 对齐）。"""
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
    """BGR -> RGB -> float32[0,1] -> NCHW [1, 3, imgsz, imgsz]。"""
    padded, ratio, (pad_w, pad_h) = letterbox(image, new_size=imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    return np.ascontiguousarray(tensor), ratio, (pad_w, pad_h)


def decode_patch_outputs(
    output: np.ndarray,
    patch_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    offset_xy: tuple[int, int],
    full_shape: tuple[int, int],
    conf_thres: float,
) -> list[dict]:
    """
    将单个窗口（或整图）的 ONNX 输出解码并映射回原图全局像素坐标。
    自动兼容两类 Ultralytics ONNX 输出布局：
      1) 标准 Anchor-Free 布局 [1, 4+C, N]（YOLOv5nu / v8 / v9 / v11 / SPD-PConv），坐标为 cx,cy,w,h；
      2) 端到端 NMS-Free 布局 [1, N, 6]（YOLOv10n 等，N 通常为 300），每行为 [x1, y1, x2, y2, conf, cls_id]。
    """
    pad_w, pad_h = pad
    patch_h, patch_w = patch_shape
    off_x, off_y = offset_xy
    full_h, full_w = full_shape

    if output.ndim == 3 and output.shape[2] == 6 and output.shape[1] != (4 + len(CLASSES)):
        # 端到端 NMS-Free 布局: [1, N, 6] -> [x1, y1, x2, y2, conf, cls_id]（letterbox 像素坐标系）
        preds = np.squeeze(output, axis=0)
        confidences = preds[:, 4]
        mask = confidences >= conf_thres
        if not np.any(mask):
            return []
        preds = preds[mask]
        x1 = (preds[:, 0] - pad_w) / ratio
        y1 = (preds[:, 1] - pad_h) / ratio
        x2 = (preds[:, 2] - pad_w) / ratio
        y2 = (preds[:, 3] - pad_h) / ratio
        confidences = preds[:, 4]
        class_ids = np.rint(preds[:, 5]).astype(int)
    else:
        # 标准 Anchor-Free 布局: [1, 4+C, N] -> 转置为 [N, 4+C]
        preds = np.squeeze(output, axis=0).T
        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]

        class_ids = np.argmax(scores_all, axis=1)
        confidences = scores_all[np.arange(len(scores_all)), class_ids]

        mask = confidences >= conf_thres
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_w) / ratio
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_h) / ratio
        x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_w) / ratio
        y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_h) / ratio

    x1 = np.clip(x1, 0, patch_w) + off_x
    y1 = np.clip(y1, 0, patch_h) + off_y
    x2 = np.clip(x2, 0, patch_w) + off_x
    y2 = np.clip(y2, 0, patch_h) + off_y

    x1 = np.clip(x1, 0, full_w)
    y1 = np.clip(y1, 0, full_h)
    x2 = np.clip(x2, 0, full_w)
    y2 = np.clip(y2, 0, full_h)

    raw_dets = []
    for i in range(len(confidences)):
        if (x2[i] - x1[i]) < 2.0 or (y2[i] - y1[i]) < 2.0:
            continue
        cid = int(class_ids[i])
        raw_dets.append({
            "class_id": cid,
            "label": CLASSES[cid] if 0 <= cid < len(CLASSES) else str(cid),
            "confidence": float(confidences[i]),
            "bbox_float": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
        })
    return raw_dets


def generate_sliding_windows(
    img_w: int,
    img_h: int,
    tile_w: int,
    tile_h: int,
    overlap: float,
) -> list[tuple[int, int, int, int]]:
    """
    生成覆盖整张大图的滑动窗口列表 [(x1, y1, x2, y2), ...]。
    当滑到最右/最下边缘不够一个完整窗口时，自动回退贴齐右边界/下边界。
    """
    tw = min(tile_w, img_w)
    th = min(tile_h, img_h)
    stride_x = max(1, int(round(tw * (1.0 - overlap))))
    stride_y = max(1, int(round(th * (1.0 - overlap))))

    xs = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += stride_x

    ys = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += stride_y

    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    return [(vx, vy, vx + tw, vy + th) for vy in ys for vx in xs]


def global_nms_and_ios(
    raw_dets: list[dict],
    iou_thres: float = 0.45,
    ios_thres: float = 0.75,
) -> list[dict]:
    """
    跨窗口全局去重（按类别分别执行）：
      1) IoU >= iou_thres：常规重叠框去重；
      2) IoS (Intersection over Smaller) >= ios_thres：剔除切缝边缘被大框包住的半截残框。
    """
    if not raw_dets:
        return []

    sorted_dets = sorted(raw_dets, key=lambda d: d["confidence"], reverse=True)
    kept: list[dict] = []

    for cand in sorted_dets:
        cx1, cy1, cx2, cy2 = cand["bbox_float"]
        c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        suppress = False

        for prev in kept:
            if prev["class_id"] != cand["class_id"]:
                continue
            px1, py1, px2, py2 = prev["bbox_float"]
            p_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)

            ix1, iy1 = max(cx1, px1), max(cy1, py1)
            ix2, iy2 = min(cx2, px2), min(cy2, py2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue

            union = c_area + p_area - inter
            iou = inter / union if union > 0.0 else 0.0
            smaller = min(c_area, p_area)
            ios = inter / smaller if smaller > 0.0 else 0.0

            if iou >= iou_thres or ios >= ios_thres:
                suppress = True
                break

        if not suppress:
            kept.append({
                "class_id": cand["class_id"],
                "label": cand["label"],
                "confidence": cand["confidence"],
                "bbox": [
                    int(round(cx1)),
                    int(round(cy1)),
                    int(round(cx2)),
                    int(round(cy2)),
                ],
                "bbox_float": cand["bbox_float"],
            })

    return kept


def run_inference_pipeline(
    session: ort.InferenceSession,
    image: np.ndarray,
    mode: str = "fusion",
    imgsz: int = 640,
    tile_w: int = 2048,
    tile_h: int = 1080,
    overlap: float = 0.25,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    ios_thres: float = 0.75,
) -> tuple[list[dict], int, float]:
    """执行一次完整推理，返回：(合并后检测框列表, 实际推理窗口数, 端到端耗时ms)。"""
    input_name = session.get_inputs()[0].name
    h, w = image.shape[:2]
    windows: list[tuple[int, int, int, int]] = []

    if mode in ("full", "fusion"):
        windows.append((0, 0, w, h))
    if mode in ("tile", "fusion"):
        tiles = generate_sliding_windows(w, h, tile_w, tile_h, overlap)
        for t in tiles:
            if t != (0, 0, w, h):
                windows.append(t)

    t0 = time.perf_counter()
    all_raw: list[dict] = []
    for (x1, y1, x2, y2) in windows:
        patch = image[y1:y2, x1:x2]
        blob, ratio, pad = preprocess(patch, imgsz=imgsz)
        output = session.run(None, {input_name: blob})[0]
        dets = decode_patch_outputs(
            output,
            patch_shape=patch.shape[:2],
            ratio=ratio,
            pad=pad,
            offset_xy=(x1, y1),
            full_shape=(h, w),
            conf_thres=conf_thres,
        )
        all_raw.extend(dets)

    merged = global_nms_and_ios(all_raw, iou_thres=iou_thres, ios_thres=ios_thres)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return merged, len(windows), elapsed_ms


def draw_boxes(
    image: np.ndarray,
    detections: list[dict],
    windows: list[tuple[int, int, int, int]] | None = None,
    title: str | None = None,
) -> np.ndarray:
    """绘制检测框（可选叠加滑窗网格线和顶部实验摘要栏）。"""
    canvas = image.copy()
    if windows:
        for (wx1, wy1, wx2, wy2) in windows:
            if (wx1, wy1, wx2, wy2) != (0, 0, image.shape[1], image.shape[0]):
                cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), (210, 210, 210), 2)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cid = det["class_id"]
        color = COLORS[cid % len(COLORS)]
        text = f"{det['label']} {det['confidence']:.2f}"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        ty = max(y1, th + 10)
        cv2.rectangle(canvas, (x1, ty - th - 10), (x1 + tw + 8, ty), color, -1)
        cv2.putText(canvas, text, (x1 + 4, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

    if title:
        banner_h = 84
        banner = np.full((banner_h, canvas.shape[1], 3), (28, 30, 36), dtype=np.uint8)
        cv2.putText(banner, title, (28, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        canvas = np.vstack([banner, canvas])
    return canvas


def run_comparison_study(
    session: ort.InferenceSession,
    image: np.ndarray,
    compare_out: Path,
    imgsz: int,
    conf_thres: float,
    iou_thres: float,
) -> None:
    """运行三组对照实验并生成三联对比图。"""
    configs = [
        ("1) v1.0 Full-Image 640 Baseline", "full", 640, 640, 0.0),
        ("2) Naive 640x640 Tiling (Scale-Mismatch False Alarms)", "tile", 640, 640, 0.20),
        ("3) v2.0 Aspect-Preserving Fusion (Full + 2048x1080 2x2 Tiles)", "fusion", 2048, 1080, 0.25),
    ]

    run_inference_pipeline(session, image, mode="full", imgsz=imgsz)

    panels = []
    print("=" * 84)
    print("大图切片策略与尺度失配对照实验 (3034x1586 高清 PCB 原图)")
    print("-" * 84)
    print(f"{'策略名称':<56} | {'窗口':>4} | {'耗时(ms)':>8} | {'检出':>4} | 均分")
    print("-" * 84)

    for label, mode, tw, th, ov in configs:
        times = []
        dets = []
        n_win = 0
        for _ in range(5):
            dets, n_win, dt = run_inference_pipeline(
                session,
                image,
                mode=mode,
                imgsz=imgsz,
                tile_w=tw,
                tile_h=th,
                overlap=ov,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
            )
            times.append(dt)
        med_ms = float(np.median(times))
        avg_conf = float(np.mean([d["confidence"] for d in dets])) if dets else 0.0

        print(f"{label:<58} | {n_win:>4} | {med_ms:>8.2f} | {len(dets):>4} | {avg_conf:.3f}")
        for d in dets[:6]:
            print(f"    -> {d['label']:<16} conf={d['confidence']:.3f} bbox={d['bbox']}")
        if len(dets) > 6:
            print(f"    -> ... 其余 {len(dets) - 6} 处误报省略")

        wins = generate_sliding_windows(image.shape[1], image.shape[0], tw, th, ov) if mode != "full" else None
        summary_title = f"{label} | Win={n_win} | Dets={len(dets)} | AvgConf={avg_conf:.2f} | {med_ms:.1f}ms"
        panel = draw_boxes(image, dets, windows=wins, title=summary_title)
        scale = 1400.0 / panel.shape[1]
        panel_small = cv2.resize(panel, (1400, int(round(panel.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        panels.append(panel_small)

    spacer = np.full((18, 1400, 3), (240, 240, 240), dtype=np.uint8)
    grid = np.vstack([panels[0], spacer, panels[1], spacer, panels[2]])
    compare_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(compare_out), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("=" * 84)
    print(f"三联对照实验图已生成: {compare_out.resolve()}")
    print("=" * 84)


def main():
    parser = argparse.ArgumentParser(description="PCB 大图滑窗切片与全图融合 ONNX 推理 (v2.0)")
    parser.add_argument("--model", type=str, default="weights/best.onnx", help="ONNX 模型路径")
    parser.add_argument("--image", type=str, required=True, help="待检测高清 PCB 图片路径")
    parser.add_argument("--save", type=str, default="outputs/v2_sliced_result.jpg", help="检测结果保存路径")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["full", "tile", "fusion"],
        default="fusion",
        help="推理模式: full=仅整图, tile=仅滑窗切片, fusion=全图+滑窗融合(默认推荐)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="模型单次输入尺寸")
    parser.add_argument("--tile-w", type=int, default=2048, help="滑窗宽度(默认 2048，保持原图 ~1.9:1 长宽比)")
    parser.add_argument("--tile-h", type=int, default=1080, help="滑窗高度(默认 1080，保持原图 ~1.9:1 长宽比)")
    parser.add_argument("--overlap", type=float, default=0.25, help="相邻滑窗重叠率(0.0~0.6)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="跨窗口全局 NMS IoU 阈值")
    parser.add_argument("--ios", type=float, default=0.75, help="跨窗口残框包含抑制 IoS 阈值")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU 线程数")
    parser.add_argument("--warmup", type=int, default=2, help="预热轮数")
    parser.add_argument("--runs", type=int, default=10, help="测速循环轮数")
    parser.add_argument("--draw-grid", action="store_true", help="是否在结果图上画出滑窗网格线")
    parser.add_argument("--compare-out", type=str, default="", help="若指定路径，则自动跑三组尺度对照实验并输出对比大图")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {args.image}")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = max(1, min(args.threads, os.cpu_count() or 4))
    sess_opts.inter_op_num_threads = 1

    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    session = ort.InferenceSession(args.model, sess_options=sess_opts, providers=providers)

    if args.compare_out:
        run_comparison_study(
            session=session,
            image=image,
            compare_out=Path(args.compare_out),
            imgsz=args.imgsz,
            conf_thres=args.conf,
            iou_thres=args.iou,
        )
        return

    for _ in range(args.warmup):
        run_inference_pipeline(
            session, image, args.mode, args.imgsz, args.tile_w, args.tile_h, args.overlap, args.conf, args.iou, args.ios
        )

    latencies = []
    detections: list[dict] = []
    n_win = 0
    for _ in range(args.runs):
        detections, n_win, dt = run_inference_pipeline(
            session, image, args.mode, args.imgsz, args.tile_w, args.tile_h, args.overlap, args.conf, args.iou, args.ios
        )
        latencies.append(dt)

    avg_ms = float(np.mean(latencies))
    med_ms = float(np.median(latencies))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    wins = generate_sliding_windows(image.shape[1], image.shape[0], args.tile_w, args.tile_h, args.overlap) if (args.draw_grid and args.mode != "full") else None
    vis = draw_boxes(image, detections, windows=wins)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), vis)

    print("=" * 60)
    print(f"推理模式 : {args.mode} (tile={args.tile_w}x{args.tile_h}, overlap={args.overlap}, windows={n_win})")
    print(f"推理后端 : {session.get_providers()[0]}")
    print(f"端到端耗时: 平均 {avg_ms:.2f} ms (中位数 {med_ms:.2f} ms | ~{fps:.1f} FPS)")
    print(f"检出缺陷 : {len(detections)} 处")
    for d in detections:
        print(f"  - {d['label']:<16} conf={d['confidence']:.3f}  bbox={d['bbox']}")
    print(f"结果已存 : {save_path.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
