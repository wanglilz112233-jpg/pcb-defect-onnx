"""
PCB 缺陷检测离线推理引擎 (demo/engine.py)
=====================================================================
封装 Exp 2 主模型 (YOLOv8n + SPD-PConv-SlimP5 + CIoU, 7.18 MB ONNX) 的本地
CPU 离线推理链路，与仓库 scripts/infer_sliced_onnx.py 及 cpp/src/main.cpp
保持完全一致的预处理、滑窗切片、坐标还原、Global NMS 与 IoS 去重逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Iterable

import cv2
import numpy as np
import onnxruntime as ort

CLASSES: list[str] = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]

CLASS_CN: dict[str, str] = {
    "missing_hole": "缺孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "开路",
    "short": "短路",
    "spur": "杂铜/毛刺",
    "spurious_copper": "余铜",
}

# BGR 配色（与主仓库保持一致）
COLORS_BGR: list[tuple[int, int, int]] = [
    (0, 0, 255),      # missing_hole: 红
    (0, 165, 255),    # mouse_bite: 橙
    (0, 220, 220),    # open_circuit: 黄
    (255, 0, 255),    # short: 紫
    (220, 220, 0),    # spur: 青
    (0, 200, 0),      # spurious_copper: 绿
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Detection:
    class_id: int
    label: str
    label_cn: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def bbox_int(self) -> tuple[int, int, int, int]:
        return (int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2)))


@dataclass
class ImageInferenceResult:
    image_path: Path
    width: int
    height: int
    num_tiles: int
    elapsed_ms: float
    detections: list[Detection] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)

    @property
    def is_defective(self) -> bool:
        return len(self.detections) > 0

    @property
    def status_text(self) -> str:
        return "NG (检出缺陷)" if self.is_defective else "OK (良品)"


def resolve_default_model_path() -> Path:
    """自动定位仓库中的 Exp 2 主模型 ONNX (7.18 MB)。"""
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "weights" / "best_v3_arch_only_pku.onnx",
        repo_root / "weights" / "phase_a" / "pku_exp2_spd_pconv_ciou_s42.onnx",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def imread_unicode(path: Path) -> np.ndarray | None:
    """兼容 Windows 中文路径的图像读取。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def letterbox(image: np.ndarray, new_size: int = 640, pad_color: tuple[int, int, int] = (114, 114, 114)):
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
    padded, ratio, (pad_w, pad_h) = letterbox(image, new_size=imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    return np.ascontiguousarray(tensor), ratio, (pad_w, pad_h)


def generate_tiles(full_w: int, full_h: int, tile_w: int = 640, tile_h: int = 640, overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """生成带重叠的滑窗坐标 (x1, y1, x2, y2)；若原图不大于窗口则直接整图单窗。"""
    if full_w <= tile_w and full_h <= tile_h:
        return [(0, 0, full_w, full_h)]

    step_x = max(1, int(round(tile_w * (1.0 - overlap))))
    step_y = max(1, int(round(tile_h * (1.0 - overlap))))

    def axis_starts(total: int, win: int, step: int) -> list[int]:
        if total <= win:
            return [0]
        starts = list(range(0, total - win + 1, step))
        if starts[-1] + win < total:
            starts.append(total - win)
        return starts

    xs = axis_starts(full_w, tile_w, step_x)
    ys = axis_starts(full_h, tile_h, step_y)
    windows: list[tuple[int, int, int, int]] = []
    for y in ys:
        for x in xs:
            windows.append((x, y, min(x + tile_w, full_w), min(y + tile_h, full_h)))
    return windows


def _iou_and_ios(a: Detection, b: Detection) -> tuple[float, float]:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0.0 else 0.0
    ios = inter / min_area if min_area > 0.0 else 0.0
    return iou, ios


def global_nms_and_ios(raw_dets: list[Detection], iou_thres: float = 0.45, ios_thres: float = 0.75) -> list[Detection]:
    """按类别执行全局 NMS 与切缝残框包含率抑制 (IoS)。"""
    kept: list[Detection] = []
    by_class: dict[int, list[Detection]] = {}
    for d in raw_dets:
        by_class.setdefault(d.class_id, []).append(d)

    for cls_dets in by_class.values():
        cls_dets.sort(key=lambda x: x.confidence, reverse=True)
        selected: list[Detection] = []
        for cand in cls_dets:
            suppressed = False
            for prev in selected:
                iou, ios = _iou_and_ios(prev, cand)
                if iou >= iou_thres or ios >= ios_thres:
                    suppressed = True
                    break
            if not suppressed:
                selected.append(cand)
        kept.extend(selected)

    kept.sort(key=lambda x: x.confidence, reverse=True)
    return kept


def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """在图像上绘制检测框、类别与置信度（线宽自适应原图分辨率）。"""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    scale = max(1.0, min(w, h) / 900.0)
    thickness = max(2, int(round(2.5 * scale)))
    font_scale = max(0.55, 0.75 * scale)
    font_thick = max(1, int(round(2.0 * scale)))

    for det in detections:
        x1, y1, x2, y2 = det.bbox_int()
        color = COLORS_BGR[det.class_id % len(COLORS_BGR)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        text = f"{det.label} {det.confidence:.3f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + baseline), color, -1)
        cv2.putText(vis, text, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)
    return vis


class PCBOnnxEngine:
    """本地离线 ONNX Runtime CPU 推理引擎。"""

    def __init__(self, model_path: Path | None = None, threads: int = 4, imgsz: int = 640):
        self.model_path = Path(model_path) if model_path else resolve_default_model_path()
        if not self.model_path.exists():
            raise FileNotFoundError(f"未找到 Exp 2 ONNX 模型文件: {self.model_path}")

        self.threads = threads
        self.imgsz = imgsz
        self.size_mb = self.model_path.stat().st_size / (1024 * 1024)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_shape = list(self.session.get_outputs()[0].shape)

    def _decode_patch(
        self,
        output: np.ndarray,
        ratio: float,
        pad: tuple[int, int],
        offset_xy: tuple[int, int],
        full_w: int,
        full_h: int,
        conf_thres: float,
    ) -> list[Detection]:
        pad_w, pad_h = pad
        off_x, off_y = offset_xy
        preds = np.squeeze(output, axis=0).T  # [8400, 4 + 6]
        boxes = preds[:, :4]
        scores = preds[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(scores)), class_ids]

        mask = confs >= conf_thres
        if not np.any(mask):
            return []

        boxes = boxes[mask]
        class_ids = class_ids[mask]
        confs = confs[mask]

        x1 = (boxes[:, 0] - boxes[:, 2] / 2.0 - pad_w) / ratio + off_x
        y1 = (boxes[:, 1] - boxes[:, 3] / 2.0 - pad_h) / ratio + off_y
        x2 = (boxes[:, 0] + boxes[:, 2] / 2.0 - pad_w) / ratio + off_x
        y2 = (boxes[:, 1] + boxes[:, 3] / 2.0 - pad_h) / ratio + off_y

        x1 = np.clip(x1, 0, full_w)
        y1 = np.clip(y1, 0, full_h)
        x2 = np.clip(x2, 0, full_w)
        y2 = np.clip(y2, 0, full_h)

        dets: list[Detection] = []
        for i in range(len(confs)):
            cid = int(class_ids[i])
            if 0 <= cid < len(CLASSES):
                label = CLASSES[cid]
                dets.append(
                    Detection(
                        class_id=cid,
                        label=label,
                        label_cn=CLASS_CN[label],
                        confidence=float(confs[i]),
                        x1=float(x1[i]),
                        y1=float(y1[i]),
                        x2=float(x2[i]),
                        y2=float(y2[i]),
                    )
                )
        return dets

    def infer_image(
        self,
        image_path: Path,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        ios_thres: float = 0.75,
        overlap: float = 0.25,
    ) -> tuple[ImageInferenceResult, np.ndarray, np.ndarray]:
        """对单张图片执行完整推理，返回 (结果对象, 原图BGR, 绘制框图BGR)。"""
        image_bgr = imread_unicode(image_path)
        if image_bgr is None:
            raise ValueError(f"无法读取图片: {image_path}")

        full_h, full_w = image_bgr.shape[:2]
        windows = generate_tiles(full_w, full_h, tile_w=self.imgsz, tile_h=self.imgsz, overlap=overlap)

        t0 = time.perf_counter()
        raw_dets: list[Detection] = []
        for x1, y1, x2, y2 in windows:
            patch = image_bgr[y1:y2, x1:x2]
            tensor, ratio, pad = preprocess(patch, imgsz=self.imgsz)
            out = self.session.run(None, {self.input_name: tensor})[0]
            raw_dets.extend(self._decode_patch(out, ratio, pad, (x1, y1), full_w, full_h, conf_thres))

        final_dets = global_nms_and_ios(raw_dets, iou_thres=iou_thres, ios_thres=ios_thres)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        counts = {c: 0 for c in CLASSES}
        for d in final_dets:
            counts[d.label] += 1

        vis_bgr = draw_detections(image_bgr, final_dets)
        res = ImageInferenceResult(
            image_path=image_path,
            width=full_w,
            height=full_h,
            num_tiles=len(windows),
            elapsed_ms=elapsed_ms,
            detections=final_dets,
            class_counts=counts,
        )
        return res, image_bgr, vis_bgr


def list_images_in_folder(folder: Path) -> list[Path]:
    """扫描文件夹下所有支持格式的图片（按文件名排序）。"""
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    files.sort(key=lambda p: p.name.lower())
    return files


def summarize_batch(results: Iterable[ImageInferenceResult]) -> dict:
    """汇总批量推理统计：总图数、不良图数、缺陷率、各类别总数与平均耗时。"""
    res_list = list(results)
    total_images = len(res_list)
    defective_images = sum(1 for r in res_list if r.is_defective)
    defect_rate = (defective_images / total_images * 100.0) if total_images > 0 else 0.0
    class_totals = {c: 0 for c in CLASSES}
    total_boxes = 0
    total_ms = 0.0
    for r in res_list:
        total_ms += r.elapsed_ms
        total_boxes += len(r.detections)
        for c, v in r.class_counts.items():
            class_totals[c] += v
    avg_ms = (total_ms / total_images) if total_images > 0 else 0.0
    return {
        "total_images": total_images,
        "defective_images": defective_images,
        "ok_images": total_images - defective_images,
        "defect_rate_pct": defect_rate,
        "total_boxes": total_boxes,
        "avg_ms": avg_ms,
        "class_totals": class_totals,
    }
