"""
整图同口径滑窗回拼 mAP 公平评测脚本 (eval_full_board.py)
=====================================================================
为什么写 SCI 论文必须用这个脚本算分？
  当模型在 640×640 离线切片训练集 (datasets/pcb_sliced) 上训练后，YOLO 训练日志里自带的 val mAP
  是在“切片子图验证集”上算的（重叠区真框被重复计数，且 85% 纯背景块被抽样丢弃）。
  直接拿“子图 mAP”和原版“138 张完整大图 mAP (91.2%)”比大小属于评测口径不一致，审稿人绝不认可！

本脚本严格保证 100% 公平同口径：
  1) 固定以原始未切片验证集 (datasets/pcb/images/val 共 138 张 3034×1586 原图、584 个真框) 为唯一考卷；
  2) 对每张原图执行指定推理策略：
     - --mode full   : 整图直缩 640 (复现 v1.0 基线)
     - --mode tile   : 640×640 滑窗切片推理 + 全局 NMS/IoS 坐标回拼 (评测切片重训模型 best_sliced640.onnx)
     - --mode fusion : 全图 + 2048×1080 保长宽比滑窗融合 (评测 v2.0 免重训多尺度融合)
  3) 按 COCO / Ultralytics 标准 101 点插值积分计算每一类的 Precision、Recall、mAP@0.5 与 mAP@0.5:0.95，
     直接输出可粘贴进论文 / README 的 Markdown 表格！

运行示例：
  # 评测原生 640×640 切片重训导出的 ONNX 模型（在 138 张完整大图上滑窗切 640 回拼算分）
  python scripts/eval_full_board.py --model weights/best_sliced640.onnx --val-dir /content/datasets/pcb --mode tile --tile-w 640 --tile-h 640 --overlap 0.25
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

# 复用 infer_sliced_onnx.py 中经过 C++ 逐像素对齐校验的核心算子
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer_sliced_onnx import CLASSES, run_inference_pipeline  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

CLASS_PRESETS = {
    "pku": ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"],
    "deeppcb": ["open", "short", "mousebite", "spur", "copper", "pin_hole"],
}


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """读取原图 YOLO 标签并转为 [N, 5] float64 数组: [cls_id, x1, y1, x2, y2]。"""
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float64)
    rows = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = [float(x) for x in parts[1:]]
        w_px, h_px = bw * img_w, bh * img_h
        x1 = cx * img_w - w_px * 0.5
        y1 = cy * img_h - h_px * 0.5
        rows.append([cid, x1, y1, x1 + w_px, y1 + h_px])
    return np.array(rows, dtype=np.float64) if rows else np.zeros((0, 5), dtype=np.float64)


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """计算两组框 [N, 4] 与 [M, 4] (x1, y1, x2, y2) 的 IoU 矩阵 [N, M]。"""
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])

    ix1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    iy1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    ix2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    iy2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def match_predictions(
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_thresholds: np.ndarray,
) -> np.ndarray:
    """
    对单张图像的预测框（已按置信度降序排列）与真值框在 10 个 IoU 阈值 [0.50..0.95] 下执行贪心一对一匹配。
    返回 bool 矩阵 correct [num_preds, 10]。
    """
    n_pred = len(pred_boxes)
    n_iou = len(iou_thresholds)
    correct = np.zeros((n_pred, n_iou), dtype=bool)
    if n_pred == 0 or len(gt_boxes) == 0:
        return correct

    ious = box_iou_matrix(pred_boxes, gt_boxes)
    # 仅允许同类别匹配
    same_cls = pred_cls[:, None] == gt_cls[None, :]
    ious = np.where(same_cls, ious, 0.0)

    for t_idx, thr in enumerate(iou_thresholds):
        matched_gt = set()
        for p_idx in range(n_pred):
            best_g = -1
            best_iou = thr
            for g_idx in range(len(gt_boxes)):
                if g_idx in matched_gt:
                    continue
                val = ious[p_idx, g_idx]
                if val >= best_iou:
                    best_iou = val
                    best_g = g_idx
            if best_g >= 0:
                matched_gt.add(best_g)
                correct[p_idx, t_idx] = True
    return correct


def compute_ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO / Ultralytics 标准 101 点包络插值积分计算单阈值 AP（兼容 NumPy 1.x 与 2.x）。"""
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [recall[-1] + 1e-3]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    y = np.interp(x, mrec, mpre, right=0.0)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(y, x))


def evaluate_dataset_metrics(
    all_correct: np.ndarray,
    all_conf: np.ndarray,
    all_pred_cls: np.ndarray,
    all_gt_cls: np.ndarray,
    num_classes: int,
) -> dict:
    """汇总全集预测结果，按 Ultralytics 标准口径计算各类别及总体 P / R / mAP@0.5 / mAP@0.5:0.95。"""
    iou_thrs = np.linspace(0.50, 0.95, 10)
    order = np.argsort(-all_conf)
    all_correct = all_correct[order]
    all_conf = all_conf[order]
    all_pred_cls = all_pred_cls[order]

    conf_grid = np.linspace(0.0, 1.0, 1000)
    p_curves = np.zeros((num_classes, 1000), dtype=np.float64)
    r_curves = np.zeros((num_classes, 1000), dtype=np.float64)
    ap_matrix = np.zeros((num_classes, len(iou_thrs)), dtype=np.float64)
    gt_counts = np.zeros(num_classes, dtype=int)
    valid_cls_mask = np.zeros(num_classes, dtype=bool)

    for c in range(num_classes):
        n_gt = int(np.sum(all_gt_cls == c))
        gt_counts[c] = n_gt
        if n_gt == 0:
            continue
        valid_cls_mask[c] = True

        c_mask = all_pred_cls == c
        n_p = int(np.sum(c_mask))
        if n_p == 0:
            continue

        tp = np.cumsum(all_correct[c_mask], axis=0).astype(np.float64)
        fp = np.cumsum(~all_correct[c_mask], axis=0).astype(np.float64)
        rec = tp / (n_gt + 1e-16)
        pre = tp / (tp + fp + 1e-16)

        for j in range(len(iou_thrs)):
            ap_matrix[c, j] = compute_ap_101(rec[:, j], pre[:, j])

        # 在 conf_grid 上插值得到 IoU=0.5 时的 P(conf), R(conf) 曲线，用于选取全局最大 F1 阈值
        c_conf = all_conf[c_mask]
        p_curves[c] = np.interp(-conf_grid, -c_conf, pre[:, 0], left=1.0)
        r_curves[c] = np.interp(-conf_grid, -c_conf, rec[:, 0], left=0.0)

    valid_idx = np.where(valid_cls_mask)[0]
    if len(valid_idx) == 0:
        raise RuntimeError("验证集中没有任何有效真值标注框，请检查 --val-dir 路径！")

    f1_curves = 2.0 * p_curves[valid_idx] * r_curves[valid_idx] / (p_curves[valid_idx] + r_curves[valid_idx] + 1e-16)
    best_i = int(np.argmax(np.mean(f1_curves, axis=0)))

    per_class = []
    for c in range(num_classes):
        per_class.append({
            "class_id": c,
            "name": CLASSES[c],
            "instances": int(gt_counts[c]),
            "precision": float(p_curves[c, best_i]) if valid_cls_mask[c] else 0.0,
            "recall": float(r_curves[c, best_i]) if valid_cls_mask[c] else 0.0,
            "map50": float(ap_matrix[c, 0]),
            "map50_95": float(np.mean(ap_matrix[c])),
        })

    return {
        "best_conf": float(conf_grid[best_i]),
        "total_instances": int(np.sum(gt_counts)),
        "precision": float(np.mean(p_curves[valid_idx, best_i])),
        "recall": float(np.mean(r_curves[valid_idx, best_i])),
        "map50": float(np.mean(ap_matrix[valid_idx, 0])),
        "map50_95": float(np.mean(ap_matrix[valid_idx])),
        "per_class": per_class,
    }


def format_markdown_report(title: str, metrics: dict, num_images: int, avg_ms: float) -> str:
    """生成可直接粘入论文 / README 的 Markdown 实验结果表。"""
    lines = [
        f"### {title}",
        f"- 评测基准：**{num_images} 张完整原图**（共 **{metrics['total_instances']}** 个真实缺陷框） | "
        f"最佳 F1 置信度阈值：`{metrics['best_conf']:.3f}` | 单张整图平均耗时：`{avg_ms:.2f} ms`",
        "",
        "| 缺陷类别 | 实例数 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **`all (整体平均)`** | **{metrics['total_instances']}** | "
        f"**{metrics['precision']*100:.1f}%** | **{metrics['recall']*100:.1f}%** | "
        f"**{metrics['map50']*100:.1f}%** | **{metrics['map50_95']*100:.1f}%** |",
    ]
    for item in metrics["per_class"]:
        if item["instances"] == 0:
            continue
        lines.append(
            f"| `{item['name']}` | {item['instances']} | "
            f"{item['precision']*100:.1f}% | {item['recall']*100:.1f}% | "
            f"{item['map50']*100:.1f}% | {item['map50_95']*100:.1f}% |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="整图同口径滑窗回拼 mAP@0.5 / mAP@0.5:0.95 公平评测器")
    parser.add_argument("--model", type=str, required=True, help="待评测的 ONNX 模型路径")
    parser.add_argument("--val-dir", type=Path, default=Path("datasets/pcb"), help="包含 images/val 与 labels/val 的完整原图数据集根目录")
    parser.add_argument("--split", type=str, default="val", help="评测划分名 (默认 val)")
    parser.add_argument("--mode", type=str, choices=["full", "tile", "fusion"], default="tile", help="整图推理策略")
    parser.add_argument("--imgsz", type=int, default=640, help="模型输入尺寸")
    parser.add_argument("--tile-w", type=int, default=640, help="滑窗宽度(评测 640 切片重训模型时用 640)")
    parser.add_argument("--tile-h", type=int, default=640, help="滑窗高度(评测 640 切片重训模型时用 640)")
    parser.add_argument("--overlap", type=float, default=0.25, help="滑窗重叠率(默认 0.25)")
    parser.add_argument("--eval-conf", type=float, default=0.001, help="PR 曲线积分最低置信度阈值(标准 mAP 评测需设 0.001)")
    parser.add_argument("--iou", type=float, default=0.55, help="跨窗口全局 NMS IoU 阈值")
    parser.add_argument("--ios", type=float, default=0.80, help="跨窗口残框包含抑制 IoS 阈值")
    parser.add_argument("--threads", type=int, default=4, help="CPU 推理线程数")
    parser.add_argument("--title", type=str, default="", help="Markdown 报告标题")
    parser.add_argument("--save-md", type=str, default="", help="可选：将 Markdown 结果表保存至指定文件")
    parser.add_argument("--save-json", type=str, default="", help="可选：将结构化评测结果保存至 JSON 文件")
    parser.add_argument(
        "--preset",
        type=str,
        choices=sorted(CLASS_PRESETS.keys()),
        default="pku",
        help="类别名预设: pku=PKU-Market-PCB(默认), deeppcb=DeepPCB (只影响报告里的类别名)",
    )
    args = parser.parse_args()

    global CLASSES
    CLASSES = CLASS_PRESETS[args.preset]

    img_dir = args.val_dir / "images" / args.split
    lbl_dir = args.val_dir / "labels" / args.split
    if not img_dir.exists():
        raise FileNotFoundError(f"未找到验证集图片目录: {img_dir.resolve()}")

    img_paths = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not img_paths:
        raise RuntimeError(f"目录 {img_dir} 下没有找到图片文件！")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = max(1, min(args.threads, os.cpu_count() or 4))
    sess_opts.inter_op_num_threads = 1

    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    session = ort.InferenceSession(args.model, sess_options=sess_opts, providers=providers)

    iou_thrs = np.linspace(0.50, 0.95, 10)
    correct_list = []
    conf_list = []
    pcls_list = []
    gcls_list = []
    latencies = []

    print(
        f"开始整图公平评测: model={args.model} | backend={session.get_providers()[0]} | "
        f"images={len(img_paths)} | mode={args.mode} ({args.tile_w}x{args.tile_h}, ov={args.overlap})",
        flush=True,
    )

    for idx, img_path in enumerate(img_paths, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        gt_cls = gt[:, 0].astype(int) if len(gt) else np.zeros(0, dtype=int)
        gt_boxes = gt[:, 1:5] if len(gt) else np.zeros((0, 4), dtype=np.float64)

        dets, _, dt_ms = run_inference_pipeline(
            session=session,
            image=img,
            mode=args.mode,
            imgsz=args.imgsz,
            tile_w=args.tile_w,
            tile_h=args.tile_h,
            overlap=args.overlap,
            conf_thres=args.eval_conf,
            iou_thres=args.iou,
            ios_thres=args.ios,
        )
        latencies.append(dt_ms)

        if dets:
            # 限制单张整图最多前 300 个预测框（与 COCO 标准 maxDets=300 一致）
            dets = sorted(dets, key=lambda d: d["confidence"], reverse=True)[:300]
            p_boxes = np.array([d["bbox_float"] for d in dets], dtype=np.float64)
            p_conf = np.array([d["confidence"] for d in dets], dtype=np.float64)
            p_cls = np.array([d["class_id"] for d in dets], dtype=int)
            corr = match_predictions(p_boxes, p_cls, gt_boxes, gt_cls, iou_thrs)
            correct_list.append(corr)
            conf_list.append(p_conf)
            pcls_list.append(p_cls)

        if len(gt_cls):
            gcls_list.append(gt_cls)

        if idx % 25 == 0 or idx == len(img_paths):
            print(f"  评测进度: {idx}/{len(img_paths)} 张原图 | 当前均耗 {np.mean(latencies):.1f} ms/张", flush=True)

    all_correct = np.concatenate(correct_list, axis=0) if correct_list else np.zeros((0, 10), dtype=bool)
    all_conf = np.concatenate(conf_list, axis=0) if conf_list else np.zeros(0, dtype=np.float64)
    all_pcls = np.concatenate(pcls_list, axis=0) if pcls_list else np.zeros(0, dtype=int)
    all_gcls = np.concatenate(gcls_list, axis=0) if gcls_list else np.zeros(0, dtype=int)

    metrics = evaluate_dataset_metrics(all_correct, all_conf, all_pcls, all_gcls, len(CLASSES))
    title = args.title or f"{Path(args.model).name} ({args.mode} {args.tile_w}x{args.tile_h})"
    report_md = format_markdown_report(title, metrics, len(img_paths), float(np.mean(latencies)))

    print("\n" + report_md + "\n", flush=True)
    if args.save_md:
        out_md = Path(args.save_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        with out_md.open("a", encoding="utf-8") as f:
            f.write(report_md + "\n\n")
        print(f"评测报告已追加保存至: {out_md.resolve()}", flush=True)

    if args.save_json:
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        model_path = Path(args.model)
        payload = {
            "title": title,
            "model": str(model_path),
            "model_name": model_path.name,
            "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 4) if model_path.exists() else None,
            "backend": session.get_providers()[0],
            "preset": args.preset,
            "split": args.split,
            "mode": args.mode,
            "imgsz": args.imgsz,
            "tile_w": args.tile_w,
            "tile_h": args.tile_h,
            "overlap": args.overlap,
            "eval_conf": args.eval_conf,
            "iou": args.iou,
            "ios": args.ios,
            "num_images": len(img_paths),
            "avg_ms_eval_env": round(float(np.mean(latencies)), 3) if latencies else None,
            "metrics": metrics,
        }
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结构化 JSON 结果已保存至: {out_json.resolve()}", flush=True)


if __name__ == "__main__":
    main()
