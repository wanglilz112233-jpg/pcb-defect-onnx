"""
环境自检脚本 (check_env.py)
用途：在开始训练或推理前，快速检查 Python、PyTorch、显卡(CUDA)、ONNX 等库是否正常。
运行方式：python scripts/check_env.py
"""

import platform
import sys


def check_module(name: str):
    """尝试导入指定库并返回版本号，未安装则返回 None。"""
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "已安装（无版本号）")
    except ImportError:
        return None


def main():
    print("=" * 55)
    print("PCB 缺陷检测项目 — 环境自检报告")
    print("=" * 55)
    print(f"操作系统 : {platform.system()} {platform.release()}")
    print(f"Python   : {sys.version.split()[0]} ({sys.executable})")
    print("-" * 55)

    # 检查核心依赖
    packages = [
        ("torch", "PyTorch（训练框架）"),
        ("ultralytics", "Ultralytics（YOLOv8）"),
        ("cv2", "OpenCV（图像处理）"),
        ("numpy", "NumPy（矩阵计算）"),
        ("onnx", "ONNX（模型标准格式）"),
        ("onnxruntime", "ONNX Runtime（轻量推理引擎）"),
        ("yaml", "PyYAML（配置文件读取）"),
    ]
    for pkg, desc in packages:
        ver = check_module(pkg)
        status = f"OK  v{ver}" if ver else "缺失 (未安装)"
        print(f"{desc:<28} : {status}")

    print("-" * 55)
    # 检查 GPU（CUDA）是否可用
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"GPU 状态 : 可用！{gpu_name} ({vram_gb:.1f} GB)")
            print(f"CUDA 版本: {torch.version.cuda}")
        else:
            print("GPU 状态 : 当前不可用（仅 CPU 模式；本地跑 ONNX 演示没问题，训练请去云端 GPU）")
    except ImportError:
        print("GPU 状态 : 未安装 PyTorch，跳过检查")

    print("=" * 55)


if __name__ == "__main__":
    main()
