"""
数据集一键下载脚本 (download_data.py)
用途：在 AutoDL 等国内云服务器上，通过国内高速镜像自动下载 PKU-Market-PCB 数据集，无需手动找网盘。
运行方式：
  python scripts/download_data.py --out /root/autodl-tmp/raw_pcb
"""

import argparse
import os
from pathlib import Path

# 默认使用国内 HuggingFace 镜像站，AutoDL 上无需开启学术加速即可高速下载
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

REPO_ID = "KeenForgeAI/PKU-Market-PCB-corrected"


def download_via_hf_mirror(target_dir: Path) -> bool:
    """优先使用轻量级的 huggingface_hub + hf-mirror 国内镜像下载。"""
    try:
        from huggingface_hub import snapshot_download

        print(f"正在通过国内镜像 (hf-mirror.com) 下载数据集: {REPO_ID}")
        print(f"保存位置: {target_dir.resolve()}")
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=str(target_dir),
            resume_download=True,
        )
        return True
    except Exception as exc:
        print(f"[提示] hf-mirror 下载未成功 ({exc})，尝试备用方案 ModelScope...")
        return False


def download_via_modelscope(target_dir: Path) -> bool:
    """备用方案：通过阿里魔搭社区 (ModelScope) 下载。"""
    try:
        from modelscope.hub.snapshot_download import snapshot_download as ms_download

        print(f"正在通过魔搭社区 (ModelScope) 下载数据集: {REPO_ID}")
        ms_download(
            model_id=REPO_ID,
            repo_type="dataset",
            local_dir=str(target_dir),
        )
        return True
    except Exception as exc:
        print(f"[错误] ModelScope 下载失败: {exc}")
        print("如果未安装 modelscope，可执行: pip install modelscope 后重试。")
        return False


def main():
    parser = argparse.ArgumentParser(description="一键高速下载 PKU-Market-PCB 数据集")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/root/autodl-tmp/raw_pcb"),
        help="原始数据集下载保存目录（AutoDL 建议放数据盘 /root/autodl-tmp/ 下）",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    ok = download_via_hf_mirror(args.out) or download_via_modelscope(args.out)
    if not ok:
        raise SystemExit(1)

    print("=" * 55)
    print("数据集下载完成！")
    print(f"下一步请运行数据整理脚本：\n  python scripts/prepare_data.py --src {args.out} --dst datasets/pcb")
    print("=" * 55)


if __name__ == "__main__":
    main()
