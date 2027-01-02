"""
CSV 报告导出模块 (demo/exporter.py)
=====================================================================
导出 UTF-8-SIG (带 BOM) 编码的 CSV 报告，确保 Windows Excel 直接双击打开无中文乱码。
包含两类信息：
  1) 批量汇总区（每张图的判定、缺陷总数、各类别计数、单图耗时）；
  2) 逐框检测明细（图片名、缺陷类别、置信度、像素坐标）。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from engine import CLASSES, CLASS_CN, ImageInferenceResult, summarize_batch


def export_results_to_csv(results: Sequence[ImageInferenceResult], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_batch(results)

    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)

        # 1. 全局统计摘要
        writer.writerow(["=== PCB 缺陷检测汇总统计 ==="])
        writer.writerow(["检测图片总数", "不良品图数(NG)", "良品图数(OK)", "缺陷率(%)", "检出缺陷总数", "单图平均耗时(ms)"])
        writer.writerow([
            summary["total_images"],
            summary["defective_images"],
            summary["ok_images"],
            f"{summary['defect_rate_pct']:.2f}",
            summary["total_boxes"],
            f"{summary['avg_ms']:.2f}",
        ])
        writer.writerow([])

        # 2. 按图片汇总表
        writer.writerow(["=== 逐图汇总表 ==="])
        header = ["文件名", "分辨率", "滑窗数", "判定", "缺陷总数", "单图耗时(ms)"] + [
            f"{c}({CLASS_CN[c]})" for c in CLASSES
        ]
        writer.writerow(header)
        for r in results:
            row = [
                r.image_path.name,
                f"{r.width}x{r.height}",
                r.num_tiles,
                "NG" if r.is_defective else "OK",
                len(r.detections),
                f"{r.elapsed_ms:.2f}",
            ] + [r.class_counts.get(c, 0) for c in CLASSES]
            writer.writerow(row)
        writer.writerow([])

        # 3. 逐框检测明细
        writer.writerow(["=== 逐框检测明细 ==="])
        writer.writerow(["文件名", "缺陷类别(EN)", "缺陷类别(CN)", "置信度", "x1", "y1", "x2", "y2"])
        for r in results:
            for d in r.detections:
                x1, y1, x2, y2 = d.bbox_int()
                writer.writerow([r.image_path.name, d.label, d.label_cn, f"{d.confidence:.4f}", x1, y1, x2, y2])

    return out_path
