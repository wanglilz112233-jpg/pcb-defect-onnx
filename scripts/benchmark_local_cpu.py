"""
本机固定 4 线程 ONNX CPU 延迟统一基准测试脚本 (benchmark_local_cpu.py)
=====================================================================
确保所有模型（含 YOLOv5nu / v8n / v9t / v10n / 11n / Exp 2 / Exp 4）均在同一台本机、
固定 4 线程、同一种运行方式（Python ONNX Runtime CPUExecutionProvider）下测得：
  1) 单窗 640x640 中位延迟（warmup=10, runs=100）；
  2) PKU 3034x1586 整板 18 窗滑窗回拼中位延迟（warmup=3, runs=20）。
结果保存为结构化 JSON，供 summarize_phase_a.py 合入论文表格，严禁使用 Colab 耗时填表。
"""

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer_sliced_onnx import preprocess, run_inference_pipeline  # noqa: E402


def bench_model(
    model_path: Path,
    sample_img: np.ndarray,
    threads: int,
    single_warmup: int,
    single_runs: int,
    full_warmup: int,
    full_runs: int,
) -> dict:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    input_name = session.get_inputs()[0].name
    tile_crop = sample_img[:640, :640]
    tensor, _, _ = preprocess(tile_crop, imgsz=640)

    # 1) 单窗 640x640 推理中位耗时
    for _ in range(single_warmup):
        session.run(None, {input_name: tensor})
    single_ms = []
    for _ in range(single_runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: tensor})
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2) 整板 18 窗滑窗回拼端到端中位耗时
    for _ in range(full_warmup):
        run_inference_pipeline(
            session=session,
            image=sample_img,
            mode="tile",
            imgsz=640,
            tile_w=640,
            tile_h=640,
            overlap=0.25,
            conf_thres=0.25,
            iou_thres=0.55,
            ios_thres=0.80,
        )
    full_ms = []
    n_tiles = 0
    for _ in range(full_runs):
        _, n_tiles, dt_ms = run_inference_pipeline(
            session=session,
            image=sample_img,
            mode="tile",
            imgsz=640,
            tile_w=640,
            tile_h=640,
            overlap=0.25,
            conf_thres=0.25,
            iou_thres=0.55,
            ios_thres=0.80,
        )
        full_ms.append(dt_ms)

    return {
        "model_path": str(model_path),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 4),
        "output_shape": list(session.get_outputs()[0].shape),
        "threads": threads,
        "num_tiles": n_tiles,
        "single_tile_median_ms": round(float(np.median(single_ms)), 3),
        "single_tile_p95_ms": round(float(np.percentile(single_ms, 95)), 3),
        "full18_median_ms": round(float(np.median(full_ms)), 3),
        "full18_p95_ms": round(float(np.percentile(full_ms, 95)), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="本机固定 4 线程 ONNX CPU 延迟基准测试")
    parser.add_argument("--models", type=str, nargs="+", required=True, help="模型列表，格式 key=path/to/model.onnx")
    parser.add_argument("--image", type=Path, default=Path("assets/samples/sample_missing_hole.jpg"), help="3034x1586 测试原图")
    parser.add_argument("--threads", type=int, default=4, help="固定 CPU 线程数（默认 4）")
    parser.add_argument("--single-warmup", type=int, default=10)
    parser.add_argument("--single-runs", type=int, default=100)
    parser.add_argument("--full-warmup", type=int, default=3)
    parser.add_argument("--full-runs", type=int, default=20)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/local_cpu_benchmark.json"))
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        raise FileNotFoundError(f"无法读取测试图像: {args.image}")

    results = {
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "threads": args.threads,
            "onnxruntime_version": ort.__version__,
            "image_shape": list(img.shape),
        },
        "models": {},
    }

    for spec in args.models:
        if "=" not in spec:
            raise ValueError(f"参数格式应为 key=path.onnx，实际收到: {spec}")
        key, path_str = spec.split("=", 1)
        mpath = Path(path_str)
        if not mpath.exists():
            raise FileNotFoundError(f"找不到模型文件: {mpath}")
        print(f"正在测速 [{key}] -> {mpath.name} (threads={args.threads}) ...", flush=True)
        res = bench_model(
            mpath, img, args.threads,
            args.single_warmup, args.single_runs,
            args.full_warmup, args.full_runs,
        )
        results["models"][key] = res
        print(
            f"  结果: 体积={res['size_mb']:.2f} MB | 单窗中位={res['single_tile_median_ms']:.2f} ms | "
            f"{res['num_tiles']}窗整板中位={res['full18_median_ms']:.2f} ms | 输出={res['output_shape']}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"本机 CPU 测速结果已保存至: {args.out_json.resolve()}")


if __name__ == "__main__":
    main()
