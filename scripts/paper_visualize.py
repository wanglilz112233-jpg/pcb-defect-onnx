"""
SCI 论文级特征响应热力图 (Grad-CAM / FPN-CAM) 与局部放大对比拼图生成脚本 (paper_visualize.py)
=================================================================================================
大白话说明（为什么 SCI 二区/三区论文必放这张图？）：
  审稿人看表格数字往往觉得枯燥，最喜欢在实验章节看到两类“一眼看懂你的改进真有用”的科研配图：
    1) 特征注意力热力图 (Grad-CAM / Multi-Scale FPN Activation Map)：
       直观展示原版模型在细小毛刺/缺孔上响应发散或对正常铜线乱发亮（误报），
       而改进策略/改进模型（如保长宽比融合或 P2-Lite + NWD）把高热红斑死死聚拢在真实微小缺陷中心！
    2) 局部 ROI 放大错例对比图 (Zoomed-in Defect Callouts)：
       因为 3034×1586 整张电路板缩印在 A4 论文页面上缺陷太小看不清，必须把关键缺陷区域抠出来放大（倍数按实际像素计算并标在图上），
       并排对比【方案 A (Baseline)】与【方案 B (Ours)】的检测框紧密度、置信度与漏检/误报差异。

双后端自适应支持：
  - 若传入 `.pt` 权重（Colab GPU/CPU 装有 PyTorch + Ultralytics）：
    自动挂载反向传播钩子提取检测头前多层颈部特征图，计算严格梯度加权 **Layer Grad-CAM**！
  - 若传入 `.onnx` 权重（本地 Windows 无 PyTorch 环境）：
    ONNX 推理拿不到梯度，所以这里画的【不是 Grad-CAM】，而是检测头输出的“类别置信度响应图”：
    按锚框数反解各层网格（兼容 8400 锚框 P3..P5、33600 锚框 P2..P4、34000 锚框 P2..P5），
    取每个网格位置的最高类别分数并用余弦羽化窗口拼接滑窗。写论文时请如实称为 confidence response map。

运行示例：
  # 1. 本地零 PyTorch 直接生成“基线 vs 改进方案”论文级热力图 + ROI 局部放大对比大图
  python scripts/paper_visualize.py \
    --image assets/samples/sample_missing_hole.jpg \
    --model-a weights/best.onnx --mode-a full --label-a "Baseline (Full-640)" \
    --model-b weights/best.onnx --mode-b fusion --label-b "Ours (v2.0 Aspect-Preserving Fusion)" \
    --out assets/results/v2_paper_heatmap_comparison.jpg

  # 2. Colab 训完后对比“原版 YOLOv8n vs 轻量化 YOLOv8n-P2-Lite + NWD” (支持 .pt Grad-CAM 或 .onnx)
  python scripts/paper_visualize.py \
    --image assets/samples/sample_missing_hole.jpg \
    --model-a weights/best_sliced640.pt --mode-a tile --tile-w-a 640 --tile-h-a 640 --label-a "YOLOv8n (Sliced-640)" \
    --model-b weights/best_p2_lite_nwd_sliced640.pt --mode-b tile --tile-w-b 640 --tile-h-b 640 --label-b "Ours (P2-Lite + NWD)" \
    --out outputs/sci_gradcam_ablation.jpg
"""

import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer_sliced_onnx import (  # noqa: E402
    CLASSES,
    COLORS,
    decode_patch_outputs,
    generate_sliding_windows,
    global_nms_and_ios,
    preprocess,
)


def infer_pyramid_grids(num_anchors: int, imgsz: int = 640) -> list[tuple[int, int]]:
    """根据 YOLOv8 输出锚框总数自动反推各特征金字塔层空间网格尺寸 [(H_l, W_l), ...]。"""
    s4, s8, s16, s32 = imgsz // 4, imgsz // 8, imgsz // 16, imgsz // 32
    candidates = [
        [(s8, s8), (s16, s16), (s32, s32)],            # 标准 P3, P4, P5 -> 8400 (@640)
        [(s4, s4), (s8, s8), (s16, s16)],              # P2-Lite P2, P3, P4 -> 33600 (@640)
        [(s4, s4), (s8, s8), (s16, s16), (s32, s32)],  # 四头 P2, P3, P4, P5 -> 34000 (@640)
    ]
    for grids in candidates:
        if sum(h * w for h, w in grids) == num_anchors:
            return grids
    side = int(round(np.sqrt(num_anchors)))
    return [(side, max(1, num_anchors // max(1, side)))]


def unletterbox_heatmap(cam_square: np.ndarray, patch_h: int, patch_w: int, ratio: float, pad: tuple[int, int]) -> np.ndarray:
    """将 640×640 letterbox 空间内的热力图精确裁剪去灰边并还原至原窗口 (patch_h, patch_w) 尺寸。"""
    pad_l, pad_t = pad
    valid_w = max(1, int(round(patch_w * ratio)))
    valid_h = max(1, int(round(patch_h * ratio)))
    y2 = min(cam_square.shape[0], pad_t + valid_h)
    x2 = min(cam_square.shape[1], pad_l + valid_w)
    cropped = cam_square[pad_t:y2, pad_l:x2]
    if cropped.size == 0:
        return np.zeros((patch_h, patch_w), dtype=np.float32)
    return cv2.resize(cropped, (patch_w, patch_h), interpolation=cv2.INTER_CUBIC)


def build_feather_weight(h: int, w: int) -> np.ndarray:
    """生成二维余弦羽化权重窗，消除多滑窗热力图拼接时的硬边界接缝。"""
    wy = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * np.pi, h, dtype=np.float32))
    wx = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * np.pi, w, dtype=np.float32))
    weight = np.outer(wy, wx)
    return np.clip(weight, 0.05, 1.0)


def compute_onnx_patch_cam(output: np.ndarray, imgsz: int = 640) -> np.ndarray:
    """
    从单次 ONNX 输出 [1, 4+C, N] 提取多尺度特征金字塔空间激活图 (640×640)：
    还原每一层 FPN (如 P2/P3/P4/P5) 的二维空间响应并进行高斯平滑融合。
    """
    preds = np.squeeze(output, axis=0)  # [4+C, N]
    scores_max = np.max(preds[4:, :], axis=0).astype(np.float32)  # [N]
    grids = infer_pyramid_grids(len(scores_max), imgsz=imgsz)

    fused = np.zeros((imgsz, imgsz), dtype=np.float32)
    offset = 0
    for (gh, gw) in grids:
        count = gh * gw
        level_flat = scores_max[offset : offset + count]
        offset += count
        if len(level_flat) != count:
            continue
        level_map = level_flat.reshape((gh, gw))
        # 非线性幂次突出高置信前景响应、抑制底噪，并上采样到输入分辨率
        level_up = cv2.resize(np.power(np.clip(level_map, 0.0, 1.0), 0.75), (imgsz, imgsz), interpolation=cv2.INTER_CUBIC)
        fused = np.maximum(fused, level_up)

    # 适度高斯核平滑，匹配感受野空间连续分布
    fused = cv2.GaussianBlur(fused, (31, 31), 0)
    return fused


def compute_pt_patch_gradcam(pt_model, patch_bgr: np.ndarray, imgsz: int = 640) -> tuple[np.ndarray, list[dict]]:
    """
    当提供 PyTorch `.pt` 权重时，挂载反向传播钩子提取 Detect 头输入的多尺度颈部特征图，
    计算真实梯度加权 Layer Grad-CAM！
    """
    import torch

    blob, ratio, pad = preprocess(patch_bgr, imgsz=imgsz)
    device = next(pt_model.model.parameters()).device
    x = torch.from_numpy(blob).to(device=device, dtype=torch.float32)
    x.requires_grad_(True)

    pt_model.model.eval()
    detect_module = pt_model.model.model[-1]
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(module, inp, out):
        for feat in inp[0] if isinstance(inp[0], (list, tuple)) else inp:
            if torch.is_tensor(feat):
                feat.retain_grad()
                activations.append(feat)

    handle = detect_module.register_forward_hook(fwd_hook)
    try:
        raw_out = pt_model.model(x)
        pred_tensor = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out  # [1, 4+C, N]
        cls_scores = pred_tensor[0, 4:, :]  # [C, N]
        max_per_anchor, _ = cls_scores.max(dim=0)
        topk_vals, _ = torch.topk(max_per_anchor, k=min(25, max_per_anchor.numel()))
        scalar_target = topk_vals.sum()

        pt_model.model.zero_grad()
        scalar_target.backward()

        cam_640 = np.zeros((imgsz, imgsz), dtype=np.float32)
        for act in activations:
            grad = act.grad
            act_np = act.detach().cpu().numpy()[0]  # [C, H, W]
            if grad is not None and float(grad.abs().sum()) > 1e-12:
                grad_np = grad.detach().cpu().numpy()[0]
                weights = np.mean(grad_np, axis=(1, 2), keepdims=True)
                cam = np.maximum(0.0, np.sum(weights * act_np, axis=0))
            else:
                # 若无梯度则回退至通道能量均值 (Eigen/Energy-CAM)
                cam = np.mean(np.maximum(0.0, act_np), axis=0)
            if cam.max() > 1e-8:
                cam = cam / cam.max()
            cam_up = cv2.resize(cam.astype(np.float32), (imgsz, imgsz), interpolation=cv2.INTER_CUBIC)
            cam_640 = np.maximum(cam_640, cam_up)

        cam_640 = cv2.GaussianBlur(cam_640, (25, 25), 0)
        out_np = pred_tensor.detach().cpu().numpy()
    finally:
        handle.remove()

    patch_h, patch_w = patch_bgr.shape[:2]
    cam_patch = unletterbox_heatmap(cam_640, patch_h, patch_w, ratio, pad)
    dets = decode_patch_outputs(out_np, (patch_h, patch_w), ratio, pad, (0, 0), (patch_h, patch_w), conf_thres=0.25)
    return cam_patch, dets


def run_visual_analysis(
    model_path: str,
    image: np.ndarray,
    mode: str = "fusion",
    imgsz: int = 640,
    tile_w: int = 2048,
    tile_h: int = 1080,
    overlap: float = 0.25,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    ios_thres: float = 0.75,
) -> tuple[list[dict], np.ndarray]:
    """
    统一执行单套模型/策略的推理与全图热力图生成（自动判断 .pt Grad-CAM 或 .onnx FPN-CAM）。
    返回：(合并后检测框列表, 归一化到 [0,1] 的全图热力图 float32[H, W])。
    """
    h, w = image.shape[:2]
    windows: list[tuple[int, int, int, int]] = []
    if mode in ("full", "fusion"):
        windows.append((0, 0, w, h))
    if mode in ("tile", "fusion"):
        for t in generate_sliding_windows(w, h, tile_w, tile_h, overlap):
            if t != (0, 0, w, h):
                windows.append(t)

    is_pt = model_path.lower().endswith(".pt")
    pt_model = None
    ort_sess = None
    in_name = ""

    if is_pt:
        try:
            from custom_modules import register_custom_modules

            register_custom_modules()
        except Exception:
            pass
        from ultralytics import YOLO

        pt_model = YOLO(model_path)
    else:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 4))
        ort_sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        in_name = ort_sess.get_inputs()[0].name

    cam_accum = np.zeros((h, w), dtype=np.float32)
    weight_accum = np.zeros((h, w), dtype=np.float32)
    all_raw: list[dict] = []

    for (x1, y1, x2, y2) in windows:
        patch = image[y1:y2, x1:x2]
        ph, pw = patch.shape[:2]
        is_full_win = (x1 == 0 and y1 == 0 and x2 == w and y2 == h)
        w_mask = np.ones((ph, pw), dtype=np.float32) * (0.45 if (mode == "fusion" and is_full_win) else 1.0)
        if not is_full_win:
            w_mask = build_feather_weight(ph, pw)

        if is_pt:
            cam_patch, local_dets = compute_pt_patch_gradcam(pt_model, patch, imgsz=imgsz)
            for d in local_dets:
                bx1, by1, bx2, by2 = d["bbox_float"]
                d["bbox_float"] = [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1]
                if d["confidence"] >= conf_thres:
                    all_raw.append(d)
        else:
            blob, ratio, pad = preprocess(patch, imgsz=imgsz)
            out = ort_sess.run(None, {in_name: blob})[0]
            cam_sq = compute_onnx_patch_cam(out, imgsz=imgsz)
            cam_patch = unletterbox_heatmap(cam_sq, ph, pw, ratio, pad)
            dets = decode_patch_outputs(out, (ph, pw), ratio, pad, (x1, y1), (h, w), conf_thres=conf_thres)
            all_raw.extend(dets)

        cam_accum[y1:y2, x1:x2] += cam_patch * w_mask
        weight_accum[y1:y2, x1:x2] += w_mask

    # 返回未归一化的原始响应，由调用方对两组结果做“共享色标”归一化，保证左右两列颜色可直接对比
    cam_full = cam_accum / np.maximum(weight_accum, 1e-6)
    merged_dets = global_nms_and_ios(all_raw, iou_thres=iou_thres, ios_thres=ios_thres)
    return merged_dets, cam_full


def shared_normalize(cam_a: np.ndarray, cam_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """两组热力图使用同一组 (下限, 上限) 归一化到 [0,1]，避免各自拉伸造成的视觉误导。"""
    lo = float(min(np.percentile(cam_a, 5), np.percentile(cam_b, 5)))
    hi = float(max(cam_a.max(), cam_b.max()))
    if hi - lo <= 1e-6:
        return np.zeros_like(cam_a), np.zeros_like(cam_b)
    return (
        np.clip((cam_a - lo) / (hi - lo), 0.0, 1.0),
        np.clip((cam_b - lo) / (hi - lo), 0.0, 1.0),
    )


def overlay_heatmap(image: np.ndarray, cam_norm: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """将 [0,1] 热力图映射为经典科研 JET 伪彩并与原图融合（低响应背景保持干净暗调以凸显高热核）。"""
    heat_u8 = np.uint8(255.0 * cam_norm)
    jet = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    # 动态透明度：高激活区高饱和伪彩，零激活背景保持清晰原图纹理
    dyn_alpha = (alpha * (0.28 + 0.72 * cam_norm))[..., None].astype(np.float32)
    blended = image.astype(np.float32) * (1.0 - dyn_alpha) + jet.astype(np.float32) * dyn_alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def select_roi_centers(dets_a: list[dict], dets_b: list[dict], img_w: int, img_h: int, max_rois: int = 3) -> list[tuple[int, int]]:
    """
    自动挑选最具代表性的局部放大锚点（优先选高置信改进框或两方案存在差异的缺陷位置），
    确保各个 ROI 互不重叠地覆盖不同缺陷点。
    """
    pool = sorted(dets_b, key=lambda d: d["confidence"], reverse=True) + sorted(
        dets_a, key=lambda d: d["confidence"], reverse=True
    )
    centers: list[tuple[int, int]] = []
    min_dist = min(img_w, img_h) * 0.14

    for d in pool:
        x1, y1, x2, y2 = d["bbox"]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if all(np.hypot(cx - px, cy - py) >= min_dist for (px, py) in centers):
            centers.append((cx, cy))
        if len(centers) >= max_rois:
            break

    if not centers:
        centers.append((img_w // 2, img_h // 2))
    return centers


def render_annotated_board(
    image: np.ndarray,
    dets: list[dict],
    roi_boxes: list[tuple[int, int, int, int]],
) -> np.ndarray:
    """在整图上绘制检测框及编号 ROI 虚线/黄色定位框 (#1, #2, #3)。"""
    canvas = image.copy()
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        color = COLORS[d["class_id"] % len(COLORS)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        txt = f"{d['label']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        ty = max(y1, th + 10)
        cv2.rectangle(canvas, (x1, ty - th - 10), (x1 + tw + 8, ty), color, -1)
        cv2.putText(canvas, txt, (x1 + 4, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)

    for idx, (rx1, ry1, rx2, ry2) in enumerate(roi_boxes, 1):
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 230, 255), 4)
        tag = f"ROI #{idx}"
        cv2.rectangle(canvas, (rx1, max(0, ry1 - 40)), (rx1 + 145, ry1), (0, 230, 255), -1)
        cv2.putText(canvas, tag, (rx1 + 8, max(28, ry1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    return canvas


def heat_title_for(model_path: str) -> str:
    """热力图标题随后端如实标注：.pt 为真实梯度 Grad-CAM；.onnx 无梯度，仅为检测头类别置信度响应图。"""
    if model_path.lower().endswith(".pt"):
        return "(b) Grad-CAM on Neck Features (gradient-weighted)"
    return "(b) Class-Confidence Response Map (detection head, no gradient)"


def draw_roi_crop(
    image: np.ndarray,
    dets: list[dict],
    roi: tuple[int, int, int, int],
    out_side: int,
) -> np.ndarray:
    """截取 ROI 并放大到 out_side，再在放大后的画布上画框与短标签（避免长标签被裁掉）。"""
    rx1, ry1, rx2, ry2 = roi
    crop = cv2.resize(image[ry1:ry2, rx1:rx2], (out_side, out_side), interpolation=cv2.INTER_CUBIC)
    sx = out_side / float(rx2 - rx1)
    sy = out_side / float(ry2 - ry1)
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        if x2 < rx1 or x1 > rx2 or y2 < ry1 or y1 > ry2:
            continue
        cx1 = int(round((x1 - rx1) * sx))
        cy1 = int(round((y1 - ry1) * sy))
        cx2 = int(round((x2 - rx1) * sx))
        cy2 = int(round((y2 - ry1) * sy))
        color = COLORS[d["class_id"] % len(COLORS)]
        cv2.rectangle(crop, (cx1, cy1), (cx2, cy2), color, 2)
        txt = f"{d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(cy1, th + 6)
        cv2.rectangle(crop, (cx1, ty - th - 6), (cx1 + tw + 6, ty), color, -1)
        cv2.putText(crop, txt, (cx1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return crop


def compose_publication_figure(
    image: np.ndarray,
    label_a: str,
    dets_a: list[dict],
    cam_a: np.ndarray,
    heat_title_a: str,
    label_b: str,
    dets_b: list[dict],
    cam_b: np.ndarray,
    heat_title_b: str,
    roi_side: int = 200,
) -> np.ndarray:
    """
    排版生成论文级双列对比图（白底）：
      (a) 整板检测结果 + ROI 编号框
      (b) 热力图（标题按后端如实标注）
      (c) ROI 局部放大：每个 ROI 上为检测、下为热力图；放大倍数按实际像素计算后标注
    """
    h, w = image.shape[:2]
    centers = select_roi_centers(dets_a, dets_b, w, h, max_rois=3)
    side = int(min(roi_side, w, h))
    half = side // 2

    roi_boxes = []
    for (cx, cy) in centers:
        rx1 = max(0, min(w - side, cx - half))
        ry1 = max(0, min(h - side, cy - half))
        roi_boxes.append((rx1, ry1, rx1 + side, ry1 + side))

    col_w = 920
    col_h = int(round(col_w * (h / w)))
    panel_scale = col_w / float(w)

    n_rois = len(roi_boxes)
    gap = 12
    card_w = (col_w - gap * (n_rois - 1)) // n_rois
    # 相对 (a) 面板的真实放大倍数 = ROI 显示边长 / (ROI 原图边长 * 面板缩放比)
    mag_vs_panel = card_w / (side * panel_scale)
    mag_vs_native = card_w / float(side)

    def build_column(title: str, dets: list[dict], cam: np.ndarray, heat_title: str) -> np.ndarray:
        det_board = render_annotated_board(image, dets, roi_boxes)
        heat_board = overlay_heatmap(image, cam, alpha=0.52)
        for (rx1, ry1, rx2, ry2) in roi_boxes:
            cv2.rectangle(heat_board, (rx1, ry1), (rx2, ry2), (255, 255, 255), 3)

        det_small = cv2.resize(det_board, (col_w, col_h), interpolation=cv2.INTER_AREA)
        heat_small = cv2.resize(heat_board, (col_w, col_h), interpolation=cv2.INTER_AREA)

        avg_c = float(np.mean([d["confidence"] for d in dets])) if dets else 0.0
        header = np.full((66, col_w, 3), (245, 247, 250), dtype=np.uint8)
        cv2.putText(header, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (20, 24, 32), 2, cv2.LINE_AA)
        sub = f"Detections: {len(dets)}  |  Mean Confidence: {avg_c:.3f}"
        cv2.putText(header, sub, (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (70, 80, 95), 1, cv2.LINE_AA)

        def caption(text: str, hgt: int = 34) -> np.ndarray:
            bar = np.full((hgt, col_w, 3), (255, 255, 255), dtype=np.uint8)
            cv2.putText(bar, text, (14, hgt - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (40, 40, 40), 1, cv2.LINE_AA)
            return bar

        cap1 = caption("(a) Full-Board Detection & ROI Locations")
        cap2 = caption(heat_title)
        cap3 = caption(
            f"(c) ROI close-ups: x{mag_vs_panel:.1f} vs. panel (a), x{mag_vs_native:.2f} vs. native pixels"
            "  [top: detection | bottom: response]",
            hgt=36,
        )

        heat_full = overlay_heatmap(image, cam, alpha=0.55)
        strip_h = 26 + card_w + 6 + card_w
        roi_strip = np.full((strip_h, col_w, 3), (255, 255, 255), dtype=np.uint8)
        for r_i, roi in enumerate(roi_boxes):
            x0 = r_i * (card_w + gap)
            crop_det = draw_roi_crop(image, dets, roi, card_w)
            rx1, ry1, rx2, ry2 = roi
            crop_cam = cv2.resize(heat_full[ry1:ry2, rx1:rx2], (card_w, card_w), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(crop_det, (0, 0), (card_w - 1, card_w - 1), (0, 200, 240), 2)
            cv2.rectangle(crop_cam, (0, 0), (card_w - 1, card_w - 1), (180, 180, 180), 1)
            cv2.putText(roi_strip, f"ROI #{r_i + 1}", (x0 + 4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (30, 30, 30), 1, cv2.LINE_AA)
            roi_strip[26 : 26 + card_w, x0 : x0 + card_w] = crop_det
            roi_strip[26 + card_w + 6 : 26 + 2 * card_w + 6, x0 : x0 + card_w] = crop_cam

        sep = np.full((10, col_w, 3), (255, 255, 255), dtype=np.uint8)
        return np.vstack([header, cap1, det_small, sep, cap2, heat_small, sep, cap3, roi_strip])

    col_left = build_column(label_a, dets_a, cam_a, heat_title_a)
    col_right = build_column(label_b, dets_b, cam_b, heat_title_b)

    total_h = col_left.shape[0]
    cbar_panel = np.full((total_h, 76, 3), (255, 255, 255), dtype=np.uint8)
    bar_h = min(360, total_h - 140)
    bar_y0 = (total_h - bar_h) // 2
    grad_1d = np.linspace(255, 0, bar_h, dtype=np.uint8)[:, None]
    bar_img = cv2.applyColorMap(np.repeat(grad_1d, 22, axis=1), cv2.COLORMAP_JET)
    cbar_panel[bar_y0 : bar_y0 + bar_h, 14:36] = bar_img
    cv2.rectangle(cbar_panel, (14, bar_y0), (35, bar_y0 + bar_h - 1), (60, 60, 60), 1)
    cv2.putText(cbar_panel, "1.0", (40, bar_y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(cbar_panel, "0.5", (40, bar_y0 + bar_h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(cbar_panel, "0.0", (40, bar_y0 + bar_h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(cbar_panel, "norm.", (8, bar_y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)

    mid_div = np.full((total_h, 24, 3), (255, 255, 255), dtype=np.uint8)
    cv2.line(mid_div, (12, 16), (12, total_h - 16), (215, 220, 228), 2)

    inner = np.hstack([col_left, mid_div, col_right, cbar_panel])
    return cv2.copyMakeBorder(inner, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main():
    parser = argparse.ArgumentParser(description="生成论文级热力图 (.pt=Grad-CAM / .onnx=置信度响应图) 与 ROI 局部放大对比图")
    parser.add_argument("--image", type=str, required=True, help="待可视化分析的 PCB 原图路径")
    parser.add_argument("--model-a", type=str, default="weights/best.onnx", help="对比组 A 权重 (.pt 或 .onnx)")
    parser.add_argument("--mode-a", type=str, choices=["full", "tile", "fusion"], default="full", help="对比组 A 推理策略")
    parser.add_argument("--tile-w-a", type=int, default=640, help="对比组 A 滑窗宽")
    parser.add_argument("--tile-h-a", type=int, default=640, help="对比组 A 滑窗高")
    parser.add_argument("--label-a", type=str, default="Baseline: Full-Image 640 (YOLOv8n)", help="对比组 A 标题")

    parser.add_argument("--model-b", type=str, default="weights/best.onnx", help="改进组 B 权重 (.pt 或 .onnx)")
    parser.add_argument("--mode-b", type=str, choices=["full", "tile", "fusion"], default="fusion", help="改进组 B 推理策略")
    parser.add_argument("--tile-w-b", type=int, default=2048, help="改进组 B 滑窗宽")
    parser.add_argument("--tile-h-b", type=int, default=1080, help="改进组 B 滑窗高")
    parser.add_argument("--label-b", type=str, default="Ours: Aspect-Preserving Multi-Scale Fusion", help="改进组 B 标题")

    parser.add_argument("--overlap", type=float, default=0.25, help="滑窗重叠率")
    parser.add_argument("--conf", type=float, default=0.25, help="检测框显示置信度阈值")
    parser.add_argument("--roi-side", type=int, default=200, help="ROI 局部放大区域在原图上的边长(像素)")
    parser.add_argument("--out", type=str, default="assets/results/v2_paper_heatmap_comparison.jpg", help="输出高清论文配图路径")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {args.image}")

    print(f"[1/2] 正在提取对比组 A ({args.label_a}) 检测结果与特征激活热力图...", flush=True)
    dets_a, cam_a = run_visual_analysis(
        model_path=args.model_a,
        image=image,
        mode=args.mode_a,
        tile_w=args.tile_w_a,
        tile_h=args.tile_h_a,
        overlap=args.overlap,
        conf_thres=args.conf,
    )

    print(f"[2/2] 正在提取改进组 B ({args.label_b}) 检测结果与特征激活热力图...", flush=True)
    dets_b, cam_b = run_visual_analysis(
        model_path=args.model_b,
        image=image,
        mode=args.mode_b,
        tile_w=args.tile_w_b,
        tile_h=args.tile_h_b,
        overlap=args.overlap,
        conf_thres=args.conf,
    )

    if args.model_a.lower().endswith(".pt") != args.model_b.lower().endswith(".pt"):
        print("警告：A/B 两组一个是 .pt (Grad-CAM)、一个是 .onnx (置信度响应图)，两种热力图含义不同，不建议放同一张论文图里对比！", flush=True)
    cam_a, cam_b = shared_normalize(cam_a, cam_b)

    fig = compose_publication_figure(
        image,
        args.label_a, dets_a, cam_a, heat_title_for(args.model_a),
        args.label_b, dets_b, cam_b, heat_title_for(args.model_b),
        roi_side=args.roi_side,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), fig, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print("=" * 70)
    print(f"论文级对比可视化大图已生成: {out_path.resolve()} (分辨率: {fig.shape[1]}x{fig.shape[0]})")
    print(f"  - {args.label_a}: 检出 {len(dets_a)} 处")
    print(f"  - {args.label_b}: 检出 {len(dets_b)} 处")
    print("=" * 70)


if __name__ == "__main__":
    main()
