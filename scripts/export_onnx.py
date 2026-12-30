"""
ONNX 模型导出与校验脚本 (export_onnx.py)
用途：
  1) 把训练好的 PyTorch 权重 (.pt) 转换成跨平台标准格式 (.onnx)
  2) 用 onnx.checker 检查模型结构是否合法（方便后续 C++ / TensorRT 零报错加载）

运行方式：
  python scripts/export_onnx.py --weights weights/best.pt --imgsz 640
"""

import argparse
from pathlib import Path
import shutil
import sys

import onnx
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from custom_modules import register_custom_modules  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="导出 YOLOv8n 为 ONNX 并校验")
    parser.add_argument("--weights", type=str, default="weights/best.pt", help="训练好的 .pt 权重路径")
    parser.add_argument("--imgsz", type=int, default=640, help="导出输入尺寸（需与推理一致）")
    parser.add_argument("--opset", type=int, default=12, help="ONNX 算子集版本（12 兼容性最稳）")
    parser.add_argument("--out", type=str, default="weights/best.onnx", help="目标 ONNX 文件路径")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"找不到权重文件: {weights_path}")

    register_custom_modules()
    print(f"正在加载模型: {weights_path}")
    model = YOLO(str(weights_path))

    # 导出静态输入形状的 ONNX（最利于后续 C++ ONNX Runtime 和 TensorRT 优化）
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,   # 自动简化冗余算子，推理更快
            dynamic=False,   # 固定 batch=1, 3x640x640
        )
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != out_path.resolve():
        shutil.copy2(exported_path, out_path)

    # 校验 ONNX 结构并打印输入/输出张量形状（写 C++ 时必须知道这俩尺寸！）
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print("=" * 55)
    print("ONNX 导出并校验通过！")
    print(f"文件路径 : {out_path.resolve()} ({size_mb:.2f} MB)")
    for inp in onnx_model.graph.input:
        dims = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
        print(f"输入张量 : {inp.name}  shape={dims}")
    for out in onnx_model.graph.output:
        dims = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
        print(f"输出张量 : {out.name}  shape={dims}")
    print("=" * 55)


if __name__ == "__main__":
    main()
